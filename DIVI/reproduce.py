"""Independent DIVI Algorithm 1 and conditioned diffusion benchmark."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
REFERENCE_DIR = ROOT / "upstream" / "baselines" / "mcmc"
DT = 0.01


def mlp(dim, depth, activation):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(dim if not layers else 128, 128), activation()))
    return nn.Sequential(*layers, nn.Linear(128, dim))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = mlp(100, 2, nn.ReLU)
        self.raw_var = nn.Parameter(torch.full((100,), math.log(math.expm1(0.01725))))

    def conditional_mean(self, count):
        options = dict(device=self.raw_var.device, dtype=self.raw_var.dtype)
        return self.mean(torch.rand(count, 100, **options))

    def variance(self):
        return nn.functional.softplus(self.raw_var).clamp_min(1e-4)

    def sample(self, count):
        mean = self.conditional_mean(count)
        std = self.variance().sqrt()
        noise = torch.randn_like(mean)
        return mean + std * noise, -noise / std


def observations():
    rng = torch.Generator().manual_seed(2022)
    innovations = torch.randn(100, 1, generator=rng)
    path = []
    current = torch.zeros(1)
    for innovation in innovations:
        current = current + 10 * current * (1 - current.square()) * DT + innovation * math.sqrt(DT)
        path.append(current)
    path = torch.cat(path)
    return path, path[4::5] + 0.1 * torch.randn(1, 20, generator=rng).flatten()


def log_joint(path, observed, drift):
    left = path[:, :-1]
    correction = 10 * DT * left * (1 - left.square())
    if drift == "code":
        correction = correction / (1 + left.square())
    residual = path - nn.functional.pad(left + correction, (1, 0))
    likelihood_residual = path[:, 4::5] - observed
    return -0.5 * (residual.square().sum(1) / DT + likelihood_residual.square().sum(1) / 0.01)


@torch.no_grad()
def elm(samples, reference):
    """Mean log density under separate Scott-bandwidth Gaussian KDEs."""
    bandwidth = (samples.std(dim=0) * len(samples) ** -0.2).clamp_min(1e-6)
    coordinates = samples.T.contiguous()
    scores = []
    for dim in range(samples.shape[1]):
        total = []
        for query in reference[:, dim].split(32):
            log_kernel = (query[:, None] - coordinates[dim]).div_(bandwidth[dim])
            log_kernel.square_().mul_(-0.5)
            total.append(log_kernel.logsumexp(1))
        scores.append(torch.cat(total).mean() - bandwidth[dim].log()
                      - math.log(len(samples)) - 0.5 * math.log(2 * math.pi))
    return torch.stack(scores).sum().item()


def audit():
    torch.manual_seed(0)
    score = mlp(1, 3, nn.SiLU)
    optimizer = torch.optim.Adam(score.parameters(), lr=0.002)
    std = 0.65

    def mixture(n):
        mean = 2 * torch.randint(0, 2, (n, 1)) - 1
        z = mean + std * torch.randn(n, 1)
        return z, -(z - mean) / std**2

    z, _ = mixture(8192)
    z.requires_grad_(True)
    exact = torch.autograd.grad(
        (-0.5 * ((z - torch.tensor([-1, 1])) / std).square()).logsumexp(1).sum(), z
    )[0]
    before = (score(z) - exact).square().mean().item()
    for _ in range(800):
        x, conditional = mixture(512)
        optimizer.zero_grad()
        (score(x) - conditional).square().mean().backward()
        optimizer.step()
    after = (score(z) - exact).square().mean().item()
    assert after < 0.12 and after < before / 10, (before, after)
    x = torch.randn(3, 100, dtype=torch.float64) * 0.4
    x.requires_grad_(True)
    y = observations()[1].double()
    direction = torch.randn_like(x)
    errors = {}
    for drift in ("paper", "code"):
        gradient = torch.autograd.grad(log_joint(x, y, drift).sum(), x)[0]
        delta = 1e-5
        finite = (log_joint(x + delta * direction, y, drift)
                  - log_joint(x - delta * direction, y, drift)) / (2 * delta)
        errors[drift] = ((gradient * direction).sum(1) - finite).abs().max().item()
        assert errors[drift] < 1e-6, errors
        if drift == "paper":
            torch.testing.assert_close(paper_score(x, y), gradient, atol=1e-10, rtol=1e-10)
    assert abs(elm(torch.tensor([[-1.0], [1.0]]), torch.zeros(1, 1))
               - (-0.5 / (2**0.5 * 2**-0.2)**2
                  - math.log(2**0.5 * 2**-0.2) - 0.5 * math.log(2 * math.pi))) < 1e-6
    mu = torch.tensor(0.3, requires_grad=True)
    log_var = torch.tensor(-0.4, requires_grad=True)
    noise = torch.tensor([-1.0, 1.0])
    std_q = (log_var / 2).exp()
    samples = mu + std_q * noise
    score_gap = (-samples + noise / std_q).detach()
    estimate = torch.autograd.grad((samples * score_gap).mean(), (mu, log_var))
    exact_gradient = torch.autograd.grad(
        -0.5 * (mu.square() + log_var.exp() - 1 - log_var), (mu, log_var)
    )
    gradient_error = max((estimate_i - exact_i).abs().item()
                         for estimate_i, exact_i in zip(estimate, exact_gradient))
    assert gradient_error < 1e-6, gradient_error
    print(json.dumps(dict(mixture_mse_before=before, mixture_mse_after=after,
                          drift_derivative_errors=errors, kde_check="passed",
                          analytic_elbo_gradient_max_error=gradient_error)), flush=True)


def ksivi_loss(gen, y, drift, temperature):
    left, left_conditional = gen.sample(128)
    right, right_conditional = gen.sample(128)
    left_score, right_score = torch.autograd.grad(
        log_joint(left, y, drift).sum() + log_joint(right, y, drift).sum(),
        (left, right), create_graph=True,
    )
    left_gap = temperature * left_score - left_conditional
    right_gap = temperature * right_score - right_conditional
    distances = (left.square().sum(1)[:, None] + right.square().sum(1)[None, :]
                 - 2 * left @ right.T).clamp_min(0)
    bandwidth_sq = (0.5 * distances.median() / math.log(129)).clamp_min(1e-12)
    return ((left_gap @ right_gap.T) * torch.exp(-distances / (2 * bandwidth_sq))).mean()


def sivi_loss(gen, observed, drift, temperature):
    """SIVI lower bound with one generating and 4,096 shared auxiliary components."""
    variance = gen.variance()
    mean = gen.conditional_mean(128)
    std = variance.sqrt()
    noise = torch.randn_like(mean)
    z = mean + std * noise
    whitened_z = z / std
    auxiliary = gen.conditional_mean(4096) / std
    distances = (whitened_z.square().sum(1)[:, None] + auxiliary.square().sum(1)[None, :]
                 - 2 * whitened_z @ auxiliary.T).clamp_min(0)
    component_logits = torch.cat((-0.5 * noise.square().sum(1, keepdim=True),
                                  -0.5 * distances), dim=1)
    log_mixture = component_logits.logsumexp(1) - math.log(component_logits.shape[1])
    log_mixture = log_mixture - 0.5 * variance.log().sum()
    return (log_mixture - temperature * log_joint(z, observed, drift)).mean()


def load_draws(path, device):
    payload = torch.load(path, weights_only=True, map_location=device)
    return payload["samples"] if isinstance(payload, dict) else payload


@torch.no_grad()
def paper_score(z, observed):
    left = z[:, :-1]
    residual = z - nn.functional.pad(left + 10 * DT * left * (1 - left.square()), (1, 0))
    score = -residual / DT
    score[:, :-1] += residual[:, 1:] * (1 + 10 * DT * (1 - 3 * left.square())) / DT
    score[:, 4::5] -= (z[:, 4::5] - observed) / 0.01
    return score


def paper_reference_path(args):
    return args.reference_file or ROOT / "references" / "paper-sgld.pt"


@torch.no_grad()
def generate_reference(args):
    device = torch.device(args.device)
    path = paper_reference_path(args)
    if path.exists():
        raise FileExistsError(f"{path} already exists. Select a new --reference-file.")
    _, observed = observations()
    y = observed.to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.zeros(2 * args.chains, 100, device=device)
    noise_scale = math.sqrt(args.sgld_step_size)
    model_draws = []
    start = time.perf_counter()
    for iteration in range(1, args.burn_in + args.retained * args.thin + 1):
        z += 0.5 * args.sgld_step_size * paper_score(z, y)
        z += noise_scale * torch.randn(z.shape, device=device, generator=rng)
        if iteration > args.burn_in and (iteration - args.burn_in) % args.thin == 0:
            model_draws.append(z[args.chains:].cpu().clone())
        if iteration % 10000 == 0 or iteration == args.burn_in + args.retained * args.thin:
            if not z.isfinite().all():
                raise FloatingPointError(f"Non-finite SGLD chains at step {iteration}")
            print(f"sgld_step={iteration}", flush=True)
    metadata = dict(drift="paper", observation_seed=2022, seed=args.seed, chains_per_bank=args.chains,
                    burn_in=args.burn_in, retained=args.retained, thinning=args.thin,
                    step_size=args.sgld_step_size, device=args.device, torch=str(torch.__version__))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(metadata=metadata, observations=observed, reference=z[:args.chains].cpu(),
                    samples=torch.cat(model_draws)), temporary)
    temporary.replace(path)
    print(json.dumps(dict(metadata, reference_draws=args.chains,
                          model_draws=args.chains * args.retained,
                          seconds=time.perf_counter() - start)), flush=True)


def load_reference(args, include_model=False):
    if args.drift == "code":
        reference = load_draws(REFERENCE_DIR / "Langevin_post.pt", args.device)
        model = load_draws(REFERENCE_DIR / "Langevin_post_sgld_100k.pt", args.device) if include_model else None
        return reference, model, dict(drift="code", source="released SGLD draws")
    path = paper_reference_path(args)
    if not path.is_file():
        raise FileNotFoundError(f"Missing cubic SGLD reference at {path}. Run --generate-reference first.")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    metadata = payload["metadata"]
    if metadata.get("drift") != "paper" or not torch.equal(payload["observations"], observations()[1]):
        raise ValueError("SGLD reference must match the paper drift and benchmark observations")
    model = payload["samples"].to(args.device) if include_model else None
    return payload["reference"].to(args.device), model, metadata


def reference_elm(args):
    reference, baseline, metadata = load_reference(args, include_model=True)
    baseline = baseline[:args.samples]
    return dict(sgld_elm=elm(baseline, reference), sgld_model_draws=len(baseline),
                reference_draws=len(reference), reference_metadata=metadata)


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    _, y = observations()
    y = y.to(device)
    reference, _, reference_metadata = load_reference(args)
    if reference.ndim != 2 or reference.shape[1] != 100 or len(reference) < 2:
        raise ValueError(f"Expected at least two reference paths of length 100, got {reference.shape}")
    gen = Generator().to(device)
    score = mlp(100, 3, nn.SiLU).to(device)
    inner = torch.optim.Adam(score.parameters(), lr=0.001)
    outer = torch.optim.Adam(gen.parameters(), lr=0.001)
    ksivi = args.method == "ksivi"
    schedule = torch.optim.lr_scheduler.StepLR(
        outer, step_size=10000 if ksivi else 1000, gamma=0.9 if ksivi else 0.7
    )

    def fit_score(batch_size):
        with torch.no_grad():
            z, conditional_score = gen.sample(batch_size)
        inner.zero_grad()
        loss = (score(z) - conditional_score).square().mean()
        loss.backward()
        inner.step()
        return loss.detach()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    sync()
    start = time.perf_counter()
    for _ in range(args.warmup):
        fit_score(8192)
    sync()
    warmup_seconds = time.perf_counter() - start
    print(f"warmup_seconds={warmup_seconds:.3f}", flush=True)
    for step in range(args.steps):
        outer.zero_grad()
        temperature = 0.1 + 0.9 * min(step / (50000 if ksivi else 5000), 1)
        if args.method != "divi":
            objective = ksivi_loss if ksivi else sivi_loss
            loss = objective(gen, y, args.drift, temperature)
            loss.backward()
        else:
            for _ in range(5):
                loss = fit_score(2048)
            z, _ = gen.sample(128)
            target_gradient = torch.autograd.grad(log_joint(z, y, args.drift).sum(), z)[0]
            with torch.no_grad():
                direction = temperature * target_gradient - score(z)
            z.backward(-direction / z.shape[0])
        outer.step()
        schedule.step()
        if (step + 1) % 1000 == 0 or step + 1 == args.steps:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite score loss at iteration {step + 1}")
            metric = "dsm_mse" if args.method == "divi" else "objective"
            print(f"step={step+1} {metric}={loss.item():.6f}", flush=True)
    sync()
    train_seconds = time.perf_counter() - start
    torch.manual_seed(args.seed + 10_000)
    with torch.no_grad():
        samples = torch.cat([gen.sample(min(4096, args.samples - n))[0]
                             for n in range(0, args.samples, 4096)])
    result = dict(method=args.method, seed=args.seed, device=args.device, torch=torch.__version__,
                  threads=torch.get_num_threads(), drift=args.drift, warmup=args.warmup,
                  steps=args.steps, samples=args.samples, reference_draws=len(reference),
                  reference_metadata=reference_metadata,
                  warmup_seconds=warmup_seconds, training_seconds=train_seconds,
                  elm=elm(samples, reference))
    if args.reference_score:
        result.update(reference_elm(args))
    reference_label = f"-{paper_reference_path(args).stem}" if args.drift == "paper" else ""
    output = ROOT / "results" / f"{args.method}-{args.drift}-{args.seed}-{args.warmup}-{args.steps}-{args.samples}{reference_label}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--generate-reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", choices=("paper", "code"), default="paper")
    parser.add_argument("--method", choices=("divi", "ksivi", "sivi"), default="divi")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--reference-score", action="store_true")
    parser.add_argument("--reference-file", type=Path)
    parser.add_argument("--chains", type=int, default=1000, help="Independent chains per SGLD draw bank")
    parser.add_argument("--burn-in", type=int, default=100000)
    parser.add_argument("--retained", type=int, default=100, help="Stored draws per KDE chain")
    parser.add_argument("--thin", type=int, default=20)
    parser.add_argument("--sgld-step-size", type=float, default=1e-4)
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = 2000 if args.method == "divi" else 0
    if args.steps is None:
        args.steps = 100000 if args.method == "ksivi" else 10000
    if args.method != "divi" and args.warmup:
        parser.error("Only DIVI uses a score-network warmup")
    if args.threads < 1 or args.steps < 1 or args.warmup < 0 or args.samples < 2:
        parser.error("Require positive threads and steps, nonnegative warmup, and at least two samples")
    if args.drift == "code" and (args.generate_reference or args.reference_file):
        parser.error("The code benchmark uses the released SGLD draws")
    if (args.chains < 2 or args.burn_in < 0 or args.retained < 1 or args.thin < 1
            or not math.isfinite(args.sgld_step_size) or args.sgld_step_size <= 0):
        parser.error("Invalid SGLD settings")
    torch.set_num_threads(args.threads)
    print(vars(args), flush=True)
    if args.audit:
        audit()
    elif args.reference_only:
        print(json.dumps(reference_elm(args), indent=2), flush=True)
    elif args.generate_reference:
        generate_reference(args)
    else:
        train(args)
