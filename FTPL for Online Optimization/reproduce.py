"""Reproduce Section 5, Figure 1(a-e), on a CPU."""

import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import sys
import traceback
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("FTL", "FTPL", "AdaFTPL")
PROBABILITIES = (0, .25, .5, .75, 1)
DEPENDENCIES = (
    "numpy", "matplotlib", "contourpy", "cycler", "fonttools", "kiwisolver",
    "packaging", "pillow", "pyparsing", "python-dateutil",
)


def box_minimum(a, b, half_width):
    """Minimize a*x^2+b*x coordinatewise, with a zero tie-break on flat losses."""
    vertex = np.divide(-b, 2 * a, out=np.zeros_like(b), where=a > 0)
    endpoint = -np.sign(b) * half_width
    endpoint = np.where((a < 0) & (b == 0), half_width, endpoint)
    return np.where(a > 0, np.clip(vertex, -half_width, half_width), endpoint)


def l1_curvature(a, method="exact"):
    """For positive diagonal Hessian H, min_{||v||_1=1} v^T H v = 1/sum(1/H)."""
    if method == "lower-bound":
        return np.maximum(0., 2 * a.min(axis=1) / a.shape[1])
    reciprocal = np.divide(1., 2 * a, out=np.zeros_like(a), where=a > 0)
    return np.divide(1., reciprocal.sum(axis=1), out=np.zeros(len(a)),
                     where=np.all(a > 0, axis=1))


def adaptive_scale(curvature, dimension, width, floor, constant):
    """Globally minimize Eq. (8) over its breakpoint intervals for each prefix."""
    scale = np.full(len(curvature), floor)
    a = constant * dimension**2 * width
    b = dimension * width
    for t in range(1, len(scale)):
        breaks = np.sort(a * curvature[:t] / 2)
        # The j lowest breakpoints contribute a/rho. The rest contribute a/break.
        j = np.arange(t + 1)
        lower = np.maximum(np.r_[0., breaks], floor)
        upper = np.r_[breaks, np.inf]
        feasible = upper >= lower
        candidates = np.clip(np.sqrt(a * j[feasible] / b),
                             lower[feasible], upper[feasible])
        # Skip zero breakpoints when constructing suffix sums (their intervals
        # are infeasible because floor > 0).
        outer = np.divide(a, breaks, out=np.zeros_like(breaks), where=breaks > 0)
        suffix = np.r_[np.cumsum(outer[::-1])[::-1], 0.]
        values = a * j[feasible] / candidates + b * candidates + suffix[feasible]
        scale[t] = candidates[np.argmin(values)]
    np.testing.assert_array_less(-1e-10, np.diff(scale))
    return scale


def audit_oracle():
    a = np.array([2., 2., -2., -2., 0., 0., 0.])
    b = np.array([.5, -20., .5, 0., 4., -4., 0.])
    x = box_minimum(a, b, .5)
    np.testing.assert_array_equal(x, [-.125, .5, -.5, .5, -.5, .5, 0.])
    grid = np.linspace(-.5, .5, 4001)[:, None]
    np.testing.assert_array_less(a * x**2 + b * x - 1e-12,
                                (a * grid**2 + b * grid).min(axis=0))
    curvature = np.array([0., .02, .06, .04, .12, 0.])
    scale = adaptive_scale(curvature, 2, 1., 1., 125.)
    for t, rho in enumerate(scale):
        grid = np.r_[rho, np.geomspace(1, 100, 5001)]
        history = curvature[:t]
        inverse = np.divide(2., history, out=np.full(t, np.inf), where=history > 0)
        objective = np.minimum(500. / grid[:, None], inverse).sum(axis=1) + 2 * grid
        np.testing.assert_allclose(objective[0], objective.min(), rtol=1e-12)


def audit_hindsight(weights, centers, action, half_width):
    """Enumerate feasible candidates independently and score in raw loss form."""
    a = weights.sum(axis=0)
    weighted_center = (weights * centers).sum(axis=0)
    stationary = np.divide(weighted_center, a, out=np.zeros_like(a), where=a != 0)
    endpoints = np.full_like(a, half_width)
    candidates = np.stack([-endpoints, endpoints, np.clip(stationary, -half_width, half_width)])
    losses = (weights * (candidates[:, None] - centers)**2).sum(axis=1)
    direct = float(losses.min(axis=0).sum())
    chosen = float((weights * (action - centers)**2).sum())
    np.testing.assert_allclose(chosen, direct, atol=1e-9, rtol=1e-12)
    return direct


def run_trial(args, probability, trial, horizons, diagnostic_writers=None):
    dimension = 10
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, trial]))
    signs = np.where(rng.random(args.rounds) < probability, 1., -1.)
    weights = signs[:, None] * rng.uniform(0, .5 / args.width, (args.rounds, dimension))
    half_width = args.width / 2
    centers = rng.uniform(-half_width, half_width, weights.shape)
    noise = rng.exponential(size=weights.shape)
    quadratic = np.cumsum(weights, axis=0)
    linear = np.cumsum(-2 * weights * centers, axis=0)
    past_a = np.vstack([np.zeros(dimension), quadratic[:-1]])
    past_b = np.vstack([np.zeros(dimension), linear[:-1]])
    hindsight = box_minimum(quadratic, linear, half_width)
    constant = np.cumsum((weights * centers**2).sum(axis=1))
    best = (quadratic * hindsight**2 + linear * hindsight).sum(axis=1) + constant
    curvature = l1_curvature(quadratic, args.curvature)
    scale = adaptive_scale(curvature, dimension, args.width, args.floor, args.schedule_constant)
    ftl = box_minimum(past_a, past_b, half_width)
    adaptive = box_minimum(past_a, past_b - scale[:, None] * noise, half_width)
    ftl_loss = np.cumsum((weights * (ftl - centers)**2).sum(axis=1))
    adaptive_loss = np.cumsum((weights * (adaptive - centers)**2).sum(axis=1))
    if diagnostic_writers is not None:
        trace, events = diagnostic_writers
        # This constant-scale control isolates the cost of departures from the floor.
        floor_action = box_minimum(past_a, past_b - args.floor * noise, half_width)
        floor_loss = np.cumsum((weights * (floor_action - centers)**2).sum(axis=1))
        first_positive = np.flatnonzero(curvature > 0)
        first_jump = np.flatnonzero(scale > args.floor + 1e-9)
        jump = int(first_jump[0]) if len(first_jump) else len(scale)
        np.testing.assert_allclose(adaptive_loss[:jump], floor_loss[:jump], rtol=0, atol=1e-12)
        events.writerow((probability, trial, int(first_positive[0]) + 1 if len(first_positive) else None,
                         jump + 1 if jump < len(scale) else None, int(np.count_nonzero(curvature <= 0)),
                         scale[-1], adaptive_loss[-1] - best[-1], floor_loss[-1] - best[-1],
                         adaptive_loss[-1] - floor_loss[-1]))
        for horizon in horizons:
            index = horizon - 1
            trace.writerow((probability, trial, horizon, curvature[index], scale[index],
                            adaptive_loss[index] - best[index], floor_loss[index] - best[index]))
    rows = []
    max_audit_error = 0.
    for horizon in horizons:
        index = horizon - 1
        fixed = box_minimum(past_a[:horizon],
                            past_b[:horizon] - math.sqrt(horizon) * noise[:horizon],
                            half_width)
        fixed_loss = float((weights[:horizon] * (fixed - centers[:horizon])**2).sum())
        direct = audit_hindsight(weights[:horizon], centers[:horizon],
                                 hindsight[index], half_width)
        max_audit_error = max(max_audit_error, abs(direct - best[index]))
        np.testing.assert_allclose(best[index], direct, rtol=1e-12, atol=1e-9)
        for method, loss in zip(METHODS, (ftl_loss[index], fixed_loss, adaptive_loss[index])):
            rows.append((probability, trial, horizon, method, loss, direct, loss - direct,
                         scale[index] if method == "AdaFTPL" else None))
    regrets = [row[6] for row in rows[-3:]]
    print(f"p={probability:g} trial={trial} T={horizons[-1]} "
          f"regret (FTL, FTPL, AdaFTPL)={np.round(regrets, 4).tolist()} "
          f"rho_final={scale[-1]:.6g} max_audit_error={max_audit_error:.3g}", flush=True)
    return rows


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(out, raw, horizons, probabilities, repeats):
    data = np.array([row[6] for row in raw]).reshape(
        len(probabilities), repeats, len(horizons), len(METHODS))
    means = data.mean(axis=1)
    p10, medians, p90 = np.quantile(data, (.1, .5, .9), axis=1)
    stds = data.std(axis=1, ddof=1) if repeats > 1 else np.full_like(means, np.nan)
    fig, axes = plt.subplots(1, len(probabilities), figsize=(3.45 * len(probabilities), 3.6),
                             squeeze=False, layout="constrained")
    summary = []
    comparisons = []
    for i, probability in enumerate(probabilities):
        ax = axes[0, i]
        for j, method in enumerate(METHODS):
            line, = ax.plot(horizons, means[i, :, j], label=method)
            se = stds[i, :, j] / math.sqrt(repeats)
            if repeats > 1:
                ax.fill_between(horizons, means[i, :, j] - se, means[i, :, j] + se,
                                color=line.get_color(), alpha=.14)
            summary.extend((probability, h, method, m, s, e, q10, median, q90)
                           for h, m, s, e, q10, median, q90 in zip(
                               horizons, means[i, :, j], stds[i, :, j], se,
                               p10[i, :, j], medians[i, :, j], p90[i, :, j]))
        paired = data[i, :, :, 1] - data[i, :, :, 2]
        se = (paired.std(axis=0, ddof=1) / math.sqrt(repeats) if repeats > 1
              else np.full(len(horizons), np.nan))
        comparisons.extend((probability, h, delta, error)
                           for h, delta, error in zip(horizons, paired.mean(axis=0), se))
        ax.set(title=f"p+ = {probability:g}", xlabel="Horizon T")
        ax.grid(alpha=.2)
        print(f"p={probability:g} endpoint mean={means[i, -1].round(4).tolist()} "
              f"SE={(stds[i, -1] / math.sqrt(repeats)).round(4).tolist()} "
              f"paired FTPL - AdaFTPL={paired[:, -1].mean():.4f} SE={se[-1]:.4f}")
    axes[0, 0].set_ylabel("Mean cumulative regret")
    axes[0, -1].legend(frameon=False)
    fig.savefig(out / "mean_regret.png", dpi=180)
    plt.close(fig)
    write_csv(out / "mean_regret.csv",
              ("p_plus", "horizon", "method", "mean", "sd", "se", "p10", "median", "p90"),
              summary)
    write_csv(out / "paired_differences.csv", ("p_plus", "horizon", "mean_ftpl_minus_ada", "se"),
              comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--width", type=float, default=1.)
    parser.add_argument("--floor", type=float, default=1.)
    parser.add_argument("--schedule-constant", type=float, default=125.,
                        help="Eq. (8) multiplier (125 in the paper)")
    parser.add_argument("--curvature", choices=("exact", "lower-bound"), default="exact",
                        help="Use the exact L1 modulus or the valid bound 2*min(A)/d")
    parser.add_argument("--p-plus", nargs="+", type=float, default=PROBABILITIES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-scale", action="store_true",
                        help="Record curvature, scale jumps and a paired fixed-floor diagnostic")
    args = parser.parse_args()
    if min(args.rounds, args.step, args.repeats) < 1 or args.seed < 0:
        parser.error("rounds, step and repeats must be positive and seed nonnegative")
    if not all(math.isfinite(x) and x > 0 for x in (args.width, args.floor, args.schedule_constant)):
        parser.error("width, floor and schedule constant must be positive and finite")
    if not all(0 <= p <= 1 for p in args.p_plus):
        parser.error("each p-plus must be between 0 and 1")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or Path(__file__).parent / "runs" / timestamp
    out.mkdir(parents=True, exist_ok=False)
    horizons = sorted({1, args.rounds, *range(args.step, args.rounds + 1, args.step)})
    failed = False
    with (out / "run.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                config = vars(args).copy()
                config.pop("output")
                config.update(timestamp_utc=timestamp, dimension=10, horizons=horizons,
                              python=platform.python_version(), platform=platform.system(),
                              machine=platform.machine(),
                              packages={dep: version(dep) for dep in DEPENDENCIES})
                (out / "config.json").write_text(json.dumps(config, indent=2) + "\n",
                                                 encoding="utf-8")
                print(json.dumps(config))
                audit_oracle()
                print("Box oracle and scale minimization checks passed.", flush=True)
                with ExitStack() as stack:
                    stream = stack.enter_context((out / "trial_regret.csv").open("w", newline="", encoding="utf-8"))
                    writer = csv.writer(stream)
                    writer.writerow(("p_plus", "trial", "horizon", "method", "online_loss",
                                     "best_fixed_loss", "regret", "ada_scale"))
                    raw = []
                    diagnostic_writers = None
                    if args.trace_scale:
                        trace = csv.writer(stack.enter_context((out / "scale_trace.csv").open("w", newline="", encoding="utf-8")))
                        events = csv.writer(stack.enter_context((out / "scale_events.csv").open("w", newline="", encoding="utf-8")))
                        trace.writerow(("p_plus", "trial", "horizon", "cumulative_curvature", "scale",
                                        "ada_regret", "floor_control_regret"))
                        events.writerow(("p_plus", "trial", "first_positive_curvature_round", "first_scale_jump_round",
                                         "nonpositive_curvature_rounds", "final_scale", "ada_regret",
                                         "floor_control_regret", "ada_minus_floor"))
                        diagnostic_writers = (trace, events)
                    for p in args.p_plus:
                        for trial in range(args.repeats):
                            rows = run_trial(args, p, trial, horizons, diagnostic_writers)
                            writer.writerows(rows)
                            stream.flush()
                            raw.extend(rows)
                summarize(out, raw, horizons, args.p_plus, args.repeats)
                print("PASS: all hindsight audits and artifact generation completed.")
            except Exception:
                details = traceback.format_exc()
                for path, label in ((Path(__file__).parent, "<project>"),
                                    (Path(sys.base_prefix), "<python>"),
                                    (Path.home(), "<home>")):
                    details = details.replace(str(path), label)
                print(details, end="")
                failed = True
    print(f"{'FAILED' if failed else 'Completed'}: {out / 'run.log'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
