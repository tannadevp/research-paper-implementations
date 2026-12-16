"""Run the pinned authors' Table 2 trainers with the shared ELM evaluator."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf
import torch

from reproduce import ROOT, REFERENCE_DIR, elm, load_draws

UPSTREAM = ROOT / "upstream"
REVISION = "2b9ff359fe1e251742ca0d7d5784b4ba4fd1fb7f"


def diagnose_hmc(runner, checkpoint, device):
    runner.vi_model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    runner.vi_model.eval()
    torch.manual_seed(1042)
    epsilon, z = runner.vi_model.sampling(128)
    results = []
    for step_size in (0.2, 0.02, 0.005):
        torch.manual_seed(2042)
        _, draws, acceptance = runner.sample_epsilon_hmc(
            z, epsilon, num_samples=5, burn_in_steps=5,
            step_size=step_size, leapfrog_steps=5,
        )
        movement = (draws - epsilon[:, None]).norm(dim=-1).mean().item()
        results.append(dict(step_size=step_size, acceptance=acceptance, mean_movement=movement))
    runner.writer.close()
    print(json.dumps(dict(sample_seed=1042, transition_seed=2042, batch=128,
                          score_checks=results), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("divi", "ksivi", "sivi", "aisivi", "uivi"))
    parser.add_argument("--steps", type=int, help="Override the released iteration budget")
    parser.add_argument("--warmup", type=int, help="DIVI/AISIVI pilot override")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-hmc", type=Path, metavar="CHECKPOINT",
                      help="Check UIVI reverse-HMC acceptance without training")
    mode.add_argument("--evaluate-checkpoint", type=Path, metavar="CHECKPOINT",
                      help="Compute ELM for saved weights without retraining")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 100000 if args.method == "ksivi" else 10000
    if args.diagnose_hmc:
        if args.method != "uivi" or not args.diagnose_hmc.is_file():
            parser.error("HMC diagnostics require UIVI and an existing checkpoint")
        args.diagnose_hmc = args.diagnose_hmc.resolve()
    if args.evaluate_checkpoint:
        if not args.evaluate_checkpoint.is_file():
            parser.error("Evaluation requires an existing checkpoint")
        args.evaluate_checkpoint = args.evaluate_checkpoint.resolve()
    if min(args.steps, args.threads) < 1 or args.samples < 2:
        parser.error("Require positive steps and threads and at least two model draws")
    uses_warmup = args.method in ("divi", "aisivi")
    if args.warmup is not None and (not uses_warmup or args.warmup < 0):
        parser.error("Warmup override must be nonnegative and applies only to DIVI and AISIVI")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print(vars(args), flush=True)

    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={UPSTREAM.as_posix()}",
         "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        parser.error(f"Expected upstream commit {REVISION}, got {revision}")
    os.chdir(UPSTREAM)
    sys.path.insert(0, str(UPSTREAM))
    from runner.runners import Runners

    config_path = f"configs/{args.method}_Langevin_post.yaml"
    config = OmegaConf.load(config_path)
    config.config_path = config_path
    config.seed = args.seed
    config.device = args.device
    config.use_cuda = args.device == "cuda"
    config.train.epochs = args.steps
    config.train.log.metric_log_freq = 0
    config.train.log.loss_log_freq = min(100, args.steps)
    config.train.sample.freq = args.steps + 1
    config.train.plot.freq = args.steps + 1
    config.train.checkpoint.enabled = False
    config.output = {"results_dir": str(ROOT / "upstream-runs"),
                     "tb_dir": str(ROOT / "upstream-runs" / "tensorboard")}
    runner_type = Runners[args.method.upper()]
    runner = runner_type(config=config)
    if args.diagnose_hmc:
        diagnose_hmc(runner, args.diagnose_hmc, args.device)
        return
    if args.warmup is not None:
        runner.warmup_epochs = args.warmup
        runner.warmup_cfg.epochs = args.warmup
        runner.warmup_enabled = args.warmup > 0
    warmup = runner.warmup_epochs if uses_warmup else 0
    runner.log_config()

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    if args.evaluate_checkpoint:
        runner.vi_model.load_state_dict(torch.load(
            args.evaluate_checkpoint, weights_only=True, map_location=args.device
        ))
        runner.writer.close()
        training_seconds = None
    else:
        synchronize()
        start = time.perf_counter()
        runner.learn()
        synchronize()
        training_seconds = time.perf_counter() - start
        torch.save(runner.vi_model.state_dict(), Path(runner.save_path) / "final_vi.pt")
    print(f"Evaluating ELM with {args.samples:,} draws and 1,000 reference paths", flush=True)
    torch.manual_seed(args.seed + 10_000)
    runner.vi_model.eval()
    with torch.no_grad():
        samples = torch.cat([runner.vi_model.sampling(min(4096, args.samples - offset))[1]
                             for offset in range(0, args.samples, 4096)])
    if not samples.isfinite().all():
        raise FloatingPointError("Non-finite posterior samples")
    reference = load_draws(REFERENCE_DIR / "Langevin_post.pt", args.device)
    result = dict(vars(args), evaluate_checkpoint=bool(args.evaluate_checkpoint),
                  warmup=warmup, drift="code", implementation="upstream",
                  upstream_revision=REVISION, torch=str(torch.__version__),
                  reference_draws=len(reference), training_seconds=training_seconds,
                  elm=elm(samples, reference))
    tag = f"{args.method}-code-{args.seed}-{warmup}-{args.steps}-{args.samples}-{args.device}"
    if args.evaluate_checkpoint:
        tag += "-reeval"
    output = ROOT / "results" / f"{tag}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
