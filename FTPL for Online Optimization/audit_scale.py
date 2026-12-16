"""Summarize the paired scale controls and compare to digitized Figure 1(d,e)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("FTL", "FTPL", "AdaFTPL")
COLORS = {"FTL": "#365f91", "FTPL": "#ad5e22", "AdaFTPL": "#406a53"}


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def estimate(values):
    data = np.asarray(values, dtype=float)
    n = len(data)
    return dict(n=n, mean=float(data.mean()), se=float(data.std(ddof=1) / np.sqrt(n)) if n > 1 else None)


def read_curves(path, metric):
    curves = {}
    for row in read(path):
        key = float(row["p_plus"]), row["method"]
        curves.setdefault(key, []).append((float(row["horizon"]), float(row[metric])))
    return {key: np.asarray(points) for key, points in curves.items()}


def paired_endpoints(run, baseline, paper):
    def endpoints(folder):
        return {(float(row["p_plus"]), int(row["trial"]), row["method"]): row
                for row in read(folder / "trial_regret.csv") if int(row["horizon"]) == 3000}

    fresh, low = endpoints(run), endpoints(baseline)
    for key in low:
        method = key[-1]
        np.testing.assert_equal(float(fresh[key]["best_fixed_loss"]), float(low[key]["best_fixed_loss"]))
        if method != "AdaFTPL":
            np.testing.assert_equal(float(fresh[key]["regret"]), float(low[key]["regret"]))

    results = {}
    rng = np.random.default_rng(860214)
    for p in sorted({key[0] for key in fresh}):
        trials = sorted(key[1] for key in fresh if key[0] == p and key[2] == "FTPL")
        regret = {method: np.array([float(fresh[p, t, method]["regret"]) for t in trials])
                  for method in METHODS}
        fixed_minus_ada = regret["FTPL"] - regret["AdaFTPL"]
        group = {"regret": {method: estimate(value) for method, value in regret.items()},
                 "fixed_minus_ada": estimate(fixed_minus_ada)}
        events = [row for row in read(run / "scale_events.csv") if float(row["p_plus"]) == p]
        jumped = [row for row in events if row["first_scale_jump_round"]]
        stayed = [row for row in events if not row["first_scale_jump_round"]]
        boot = rng.integers(len(trials), size=(50000, 10))
        group["scale"] = dict(jumped=len(jumped), at_floor=len(stayed),
                              paired_ada_minus_fixed_floor=estimate([row["ada_minus_floor"] for row in events]),
                              first_jump_median_round=float(np.median([int(row["first_scale_jump_round"]) for row in jumped])) if jumped else None)
        for label, rows in (("jumped", jumped), ("at_floor", stayed)):
            if rows:
                group["scale"][label + "_regret"] = estimate([row["ada_regret"] for row in rows])
        if (p, trials[0], "AdaFTPL") in low:
            group["floor_1_regret"] = estimate([low[p, t, "AdaFTPL"]["regret"] for t in trials])
            group["paired_regret_change_floor_1_to_11_5"] = estimate(
                regret["AdaFTPL"] - np.array([float(low[p, t, "AdaFTPL"]["regret"]) for t in trials])
            )
        if (p, "AdaFTPL") in paper:
            group["paper_read_off"] = {method: float(paper[p, method][-1, 1]) for method in METHODS}
            claim_gap = group["paper_read_off"]["FTPL"] - group["paper_read_off"]["AdaFTPL"]
            bootstrap_gaps = fixed_minus_ada[boot].mean(axis=1)
            group["ten_trial_bootstrap"] = dict(
                resamples=len(boot), paper_fixed_minus_ada=claim_gap,
                probability_of_gap_at_least_as_large=float(np.mean(bootstrap_gaps >= claim_gap)),
                gap_middle_95_percent=list(np.quantile(bootstrap_gaps, [.025, .975])),
            )
        results[str(p)] = group
    return results


def plot_curves(run, paper, output):
    curves = read_curves(run / "mean_regret.csv", "mean")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for p, ax in zip((.75, 1.), axes):
        for method in METHODS:
            for lines, style, description in ((curves, "-", "200 fresh trials"), (paper, "--", "Figure 1 read-off")):
                x, y = lines[p, method].T
                ax.plot(x, y, style, color=COLORS[method], label=f"{method} · {description}")
        ax.set(title=f"p₊ = {p:g}", xlabel="Horizon", ylabel="Mean regret")
        ax.grid(alpha=.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(output / "paper-comparison.png", dpi=170)
    plt.close(fig)


def plot_scale(run, output):
    trace = read(run / "scale_trace.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), layout="constrained")
    for p, (curvature_ax, scale_ax, regret_ax) in zip((.75, 1.), axes):
        rows = [row for row in trace if float(row["p_plus"]) == p]
        rounds = sorted({int(row["horizon"]) for row in rows})
        by_round = [[row for row in rows if int(row["horizon"]) == t] for t in rounds]
        curvature_ax.plot(rounds, [np.mean([float(r["cumulative_curvature"]) for r in rr]) for rr in by_round],
                          color="#365f91", label="Mean cumulative curvature")
        curvature_ax.set(title=f"p₊ = {p:g} · cumulative curvature", ylabel="Strong-convexity modulus")
        scale_ax.plot(rounds, [np.mean([float(r["scale"]) for r in rr]) for rr in by_round],
                      color="#406a53", label="Mean scale")
        scale_ax.plot(rounds, [np.quantile([float(r["scale"]) for r in rr], .9) for rr in by_round],
                      color="#406a53", ls="--", label="90th percentile")
        scale_ax.axhline(11.5, color="#ad5e22", ls=":", label="Floor 11.5")
        scale_ax.set(title=f"p₊ = {p:g} · perturbation scale", ylabel="Scale")
        scale_ax.legend(frameon=False, fontsize=8)
        for field, color, label in (("ada_regret", "#406a53", "Eq. (8)"),
                                    ("floor_control_regret", "#ad5e22", "Fixed-floor control")):
            regret_ax.plot(rounds, [np.mean([float(r[field]) for r in rr]) for rr in by_round],
                           color=color, label=label)
        regret_ax.set(title=f"p₊ = {p:g} · regret", ylabel="Mean regret")
        regret_ax.legend(frameon=False, fontsize=8)
        for ax in (curvature_ax, scale_ax, regret_ax):
            ax.set_xlabel("Round")
            ax.grid(alpha=.18)
    fig.savefig(output / "curvature-and-scale.png", dpi=170)
    plt.close(fig)


def audit_width():
    def matching_rows(name):
        return {(row["trial"], row["horizon"], row["method"]): row
                for row in read(ROOT / "runs" / name / "trial_regret.csv") if float(row["p_plus"]) == 1.0}
    unit, double = matching_rows("figure1"), matching_rows("width-2")
    observed = np.array([float(double[key]["regret"]) for key in double])
    expected = 2 * np.array([float(unit[key]["regret"]) for key in double])
    np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=1e-10)
    return dict(comparisons=len(double), max_abs_regret_error=float(np.max(np.abs(observed - expected))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "fresh-all-panels-11p5")
    parser.add_argument("--matched", type=Path, default=ROOT / "runs" / "matched-fresh-floor-1")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "scale-jump-audit")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paper = read_curves(ROOT / "assets" / "paper-figure-1d-e-read-offs.csv", "regret")
    summary = paired_endpoints(args.run, args.matched, paper)
    summary["width_invariance"] = audit_width()
    plot_curves(args.run, paper, args.output)
    plot_scale(args.run, args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
