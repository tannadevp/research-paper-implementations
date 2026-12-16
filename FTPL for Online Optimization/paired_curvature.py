"""Compare matched exact and lower-bound curvature runs."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduce import write_csv


ROOT = Path(__file__).resolve().parent
LABELS = {"exact": "Exact ℓ₁ modulus", "lower-bound": "ℓ₁ lower bound"}


def load_trials(mode):
    path = ROOT / "runs" / f"paired-curvature-{mode}" / "trial_regret.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            (float(row["p_plus"]), int(row["trial"]), int(row["horizon"]), row["method"]):
            (float(row["online_loss"]), float(row["best_fixed_loss"]), float(row["regret"]),
             float(row["ada_scale"]) if row["ada_scale"] else None)
            for row in csv.DictReader(stream)
        }


def main():
    configs = []
    for mode in LABELS:
        path = ROOT / "runs" / f"paired-curvature-{mode}" / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.pop("curvature") != mode:
            raise ValueError(f"Unexpected curvature setting in {path}.")
        config.pop("timestamp_utc")
        configs.append(config)
    if configs[0] != configs[1] or configs[0]["floor"] != 1:
        raise ValueError("The paired runs must share a configuration with floor 1.")
    exact, lower = (load_trials(mode) for mode in LABELS)
    expected = {
        (p, trial, horizon, method)
        for p in (.75, 1.) for trial in range(100)
        for horizon in (1, *range(100, 3001, 100))
        for method in ("FTL", "FTPL", "AdaFTPL")
    }
    if exact.keys() != expected or lower.keys() != expected:
        raise ValueError("The paired runs are incomplete or their trial keys differ.")
    for key in expected:
        if exact[key][1] != lower[key][1] or (key[-1] != "AdaFTPL" and exact[key] != lower[key]):
            raise ValueError(f"The shared comparator or baseline changed at {key}.")
    print("Verified identical FTL, FTPL, and hindsight losses across the paired runs.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    endpoint_rows = []
    paired_rows = []
    horizons = (1, *range(100, 3001, 100))
    for ax, p in zip(axes, (.75, 1.)):
        baseline = np.array([[exact[p, i, h, "FTPL"][2] for i in range(100)] for h in horizons])
        ax.plot(horizons, baseline.mean(axis=1), color="#a4401a", label="Fixed-scale FTPL mean")
        ada_curves = []
        for mode, trials, color in zip(LABELS, (exact, lower), ("#157365", "#5269a0")):
            data = np.array([[trials[p, i, h, "AdaFTPL"][2] for i in range(100)] for h in horizons])
            ada_curves.append(data)
            p10, median, p90 = np.quantile(data, (.1, .5, .9), axis=1)
            mean = data.mean(axis=1)
            ax.fill_between(horizons, p10, p90, color=color, alpha=.15)
            ax.plot(horizons, mean, color=color, label=f"{LABELS[mode]} mean")
            ax.plot(horizons, median, color=color, linestyle="--", label=f"{LABELS[mode]} median")
            above_floor = sum(trials[p, i, 3000, "AdaFTPL"][3] > 1 for i in range(100))
            endpoint_rows.append((p, mode, baseline[-1].mean(), mean[-1], median[-1],
                                  p10[-1], p90[-1], above_floor, 100))
        delta = ada_curves[1] - ada_curves[0]
        for horizon, differences in zip(horizons, delta):
            paired_rows.append((p, horizon, differences.mean(),
                                differences.std(ddof=1) / np.sqrt(100)))
        ax.set(title=f"p₊ = {p:g}", xlabel="Horizon", ylabel="Cumulative regret")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "assets" / "paired-curvature.png", dpi=160)
    plt.close(fig)
    write_csv(ROOT / "runs" / "paired-curvature-endpoints.csv",
              ("p_plus", "curvature", "ftpl_mean", "ada_mean", "ada_median",
               "ada_p10", "ada_p90", "trials_above_floor", "trials"), endpoint_rows)
    write_csv(ROOT / "runs" / "paired-curvature-differences.csv",
              ("p_plus", "horizon", "mean_lower_bound_minus_exact", "paired_se"), paired_rows)
    for row in endpoint_rows:
        print(row)


if __name__ == "__main__":
    main()
