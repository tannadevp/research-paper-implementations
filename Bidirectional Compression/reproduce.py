#Reproduce the low-noise, zero-compute row of Figure 5.

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dry_run import audit as dry_audit, objective, sgd_step


D = 300
HESSIAN = np.repeat([1., .01], D // 2)
TARGET = 1e-4
METHODS = ("Synchronous SGD", "Inkheart SGD", "M4")
BUDGETS = {50: 450, 100: 450, 300: 225}
INKHEART = {50: (1., 100), 100: (.5, 50), 300: (1., 50)}
M4 = {50: (2., 100), 100: (2., 100), 300: (2., 50)}


def compress(vectors, k, rng):
    #Independent, uniform Rand-K masks without replacement in each row.
    d = vectors.shape[1]
    if k == d:
        return vectors
    indices = np.argpartition(rng.random(vectors.shape), k - 1, axis=1)[:, :k]
    sparse = np.zeros_like(vectors)
    np.put_along_axis(sparse, indices,
                      np.take_along_axis(vectors, indices, axis=1) * (d / k), axis=1)
    return sparse


def inkheart_step(x, local, diagonal, noise, rate, sync, compress_up, compress_down):
    g = compress_up(local * diagonal + noise).mean(axis=0)
    updated = x - rate * g
    workers = np.broadcast_to(updated, local.shape).copy() if sync else (
        local + compress_down(np.broadcast_to(updated - x, local.shape)))
    return updated, workers


def m4_step(x, local, shadow, v, g, diagonal, noise, rate, eta, sync, refresh,
            compress_up, compress_down):
    updated = x - rate * g
    shadow = np.broadcast_to(updated, shadow.shape).copy() if sync else (
        shadow + compress_down(np.broadcast_to(updated - x, shadow.shape)))
    local = (1 - eta) * local + eta * shadow
    next_v = (1 - eta) * v + eta * (local * diagonal + noise)
    g = next_v.mean(axis=0) if refresh else g + compress_up(next_v - v).mean(axis=0)
    return updated, local, shadow, next_v, g


def audit_steps():
    dry_audit()
    rng = np.random.default_rng(41)
    sample = np.tile(np.arange(1., 9.), (16, 1))
    compressed = compress(sample, 3, rng)
    np.testing.assert_array_equal(np.count_nonzero(compressed, axis=1), 3)
    np.testing.assert_allclose((compressed * 3 / 8)[compressed != 0], sample[compressed != 0])
    np.testing.assert_array_equal(compress(sample, 8, rng), sample)

    x = np.array([2., 4.])
    local = np.stack([x, x])
    diagonal = np.array([1., .5])
    noise = np.zeros_like(local)

    def up(v):
        return v * [2., 0.]

    def down(v):
        return v * [0., 2.]

    updated, workers = inkheart_step(x, local, diagonal, noise, .5, False, up, down)
    np.testing.assert_allclose(updated, [0., 4.])
    np.testing.assert_allclose(workers, [[2., 4.], [2., 4.]])
    updated, workers = inkheart_step(x, local, diagonal, noise, .5, True, up, down)
    np.testing.assert_allclose(workers, [updated, updated])

    v = local * diagonal
    updated, workers, shadow, next_v, g = m4_step(
        x, local, local, v, v.mean(axis=0), diagonal, noise, .5, .5, False, False, up, down)
    np.testing.assert_allclose(updated, [1., 3.])
    np.testing.assert_allclose(shadow, [[2., 2.], [2., 2.]])
    np.testing.assert_allclose(workers, [[2., 3.], [2., 3.]])
    np.testing.assert_allclose(next_v, [[2., 1.75], [2., 1.75]])
    np.testing.assert_allclose(g, [2., 2.])
    updated, workers, shadow, next_v, g = m4_step(
        x, local, local, v, v.mean(axis=0), diagonal, noise, .5, .5, True, True, up, down)
    np.testing.assert_allclose(shadow, [updated, updated])
    np.testing.assert_allclose(workers, [[1.5, 3.5], [1.5, 3.5]])
    np.testing.assert_allclose(g, [1.75, 1.875])
    print("PASS: Rand-K support and scaling, Inkheart branches, M4 branches and momentum.",
          flush=True)


def initial_point(start, low_start, shape):
    blocks = np.repeat([start, start if low_start is None else low_start], D // 2)
    if shape == "uniform":
        profile = np.random.default_rng(1405).uniform(size=(2, D // 2))
        profile /= np.sqrt(np.mean(profile**2, axis=1, keepdims=True))
        blocks *= profile.ravel()
    return blocks


def simulate(method, n, seed, start, low_start, ink_probability, m4_initial_upload,
             start_shape="constant"):
    gradient, up_rng, down_rng, sync_rng, refresh_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence([seed, n]).spawn(5)
    ]
    x = initial_point(start, low_start, start_shape)
    local = np.broadcast_to(x, (n, D)).copy()
    shadow = local.copy()
    budget = BUDGETS[n] * D
    tick = D if method == "M4" and m4_initial_upload else 0
    if method == "M4":
        initial_rng = np.random.default_rng(np.random.SeedSequence([seed, n, 1]))
        v = local * HESSIAN + initial_rng.normal(0, .001, local.shape)
        g = v.mean(axis=0)
        rate, k = M4[n]
    elif method == "Inkheart SGD":
        rate, k = INKHEART[n]
    else:
        rate, k = 1., D

    def up(vectors):
        return compress(vectors, k, up_rng)

    def down(vectors):
        return compress(vectors, k, down_rng)

    history = [(0, 0, objective(x, HESSIAN), 0, 0)]
    while tick < budget:
        if method == "Synchronous SGD":
            upload, download = D, D
        elif method == "Inkheart SGD":
            p = k / D if ink_probability is None else ink_probability
            sync = sync_rng.random() < p
            upload, download = k, D if sync else k
        else:
            sync = sync_rng.random() < k / D
            refresh = refresh_rng.random() < k / D
            upload, download = (D if refresh else k), (D if sync else k)
        cost = upload + download
        if tick + cost > budget:
            break
        noise = gradient.normal(0, .001, local.shape)
        if method == "Synchronous SGD":
            x = sgd_step(x, HESSIAN, noise, rate)
        elif method == "Inkheart SGD":
            x, local = inkheart_step(x, local, HESSIAN, noise, rate, sync, up, down)
        else:
            x, local, shadow, v, g = m4_step(x, local, shadow, v, g, HESSIAN, noise,
                                              rate, .6, sync, refresh, up, down)
        tick += cost
        gap = objective(x, HESSIAN)
        if not np.isfinite(gap):
            raise FloatingPointError(f"Non-finite objective in {method}, n={n}, seed={seed}")
        history.append((len(history), tick, gap, upload, download))
    return history


def aggregate(out, results, workers):
    curve_rows, endpoints = [], []
    fig, axes = plt.subplots(1, len(workers), figsize=(4.4 * len(workers), 3.8), squeeze=False,
                             layout="constrained")
    for n, ax in zip(workers, axes[0]):
        times = np.arange(BUDGETS[n] + 1)
        for method in METHODS:
            trials = results[n, method]
            aligned = []
            first_hits = []
            for history in trials:
                ticks = np.array([r[1] for r in history])
                gaps = np.array([r[2] for r in history])
                online = np.searchsorted(ticks, times * D, side="right") - 1
                aligned.append(gaps[online])
                hit = np.flatnonzero(gaps <= TARGET)
                if hit.size:
                    first_hits.append(ticks[hit[0]] / D)
            mean = np.mean(aligned, axis=0)
            se = (np.std(aligned, axis=0, ddof=1) / np.sqrt(len(trials))
                  if len(trials) > 1 else np.zeros_like(mean))
            ax.semilogy(times, mean, label=method)
            ax.fill_between(times, np.maximum(mean - se, np.finfo(float).tiny), mean + se,
                            alpha=.15)
            curve_rows.extend((n, method, t, m, error) for t, m, error in zip(times, mean, se))
            hit = np.flatnonzero(mean <= TARGET)
            mean_hit = int(times[hit[0]]) if hit.size else None
            median_hit = float(np.median(first_hits)) if first_hits else None
            endpoints.append(dict(workers=n, method=method, budget=BUDGETS[n],
                                  gap=float(mean[-1]), se=float(se[-1]), trials=len(trials),
                                  reached_target=len(first_hits), mean_curve_crossing=mean_hit,
                                  median_crossing_among_hits=median_hit))
        ax.axhline(TARGET, color="gray", linestyle="--", linewidth=1)
        ax.set(title=f"{n} workers", xlabel="Simulated seconds", ylabel="Objective gap")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "curves.png", dpi=170)
    plt.close(fig)
    with (out / "mean_curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("workers", "method", "simulated_seconds", "mean", "se"))
        writer.writerows(curve_rows)
    (out / "summary.json").write_text(json.dumps(endpoints, indent=2) + "\n", encoding="utf-8")
    for result in endpoints:
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=BUDGETS, nargs="+", default=list(BUDGETS))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--start", type=float, default=1.)
    parser.add_argument("--low-start", type=float, help="Override the start in the low-curvature block.")
    parser.add_argument("--start-shape", choices=("constant", "uniform"), default="constant",
                        help="Vary coordinates while preserving each block's starting norm.")
    parser.add_argument("--ink-probability", type=float, help="Override the default K/d.")
    parser.add_argument("--free-m4-initial-upload", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.trials < 1 or args.seed < 0 or not np.isfinite(args.start)
            or (args.low_start is not None and not np.isfinite(args.low_start))):
        parser.error("Use positive trials, a nonnegative seed, and a finite start.")
    if len(set(args.workers)) != len(args.workers):
        parser.error("Each worker count may appear only once.")
    if args.ink_probability is not None and not 0 < args.ink_probability <= 1:
        parser.error("Inkheart synchronization probability must be in (0, 1].")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = vars(args).copy()
    settings.pop("output")
    settings.update(dimension=D, small_eigenvalue=.01, component_noise_sd=.001,
                    h=0, kappa=1/D, tau=1/D, m4_eta=.6, batch=1, m4_initial_batch=1,
                    budgets=BUDGETS, inkheart=INKHEART, m4=M4, baseline_step=1.,
                    python=platform.python_version(), numpy=np.__version__,
                    matplotlib=matplotlib.__version__)
    (args.output / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(settings), flush=True)
    audit_steps()
    results = {}
    with (args.output / "trajectories.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("workers", "method", "seed", "round", "time_ticks", "objective_gap",
                         "upload_values", "download_values"))
        for n in args.workers:
            for method in METHODS:
                trials = []
                for i in range(args.trials):
                    seed = args.seed + i
                    history = simulate(method, n, seed, args.start, args.low_start, args.ink_probability,
                                       not args.free_m4_initial_upload, args.start_shape)
                    writer.writerows((n, method, seed, *row) for row in history)
                    stream.flush()
                    trials.append(history)
                    print(f"{n} workers, {method}, seed {seed}: {len(history)-1} steps, "
                          f"terminal gap {history[-1][2]:.6g}", flush=True)
                results[n, method] = trials
    aggregate(args.output, results, args.workers)
    print("PASS: simulation and artifact generation completed.", flush=True)


if __name__ == "__main__":
    main()
