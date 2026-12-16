"""Endpoint test: does the curvature definition explain the Figure 1(d,e) gap?"""
import argparse
import math

import numpy as np

from reproduce import adaptive_scale, box_minimum, l1_curvature, write_csv

PAPER = {0.75: (236.65, 119.16), 1.0: (257.02, 66.52)}  # (FTPL, AdaFTPL) read-offs
VARIANTS = (("exact", 1.0), ("l2", 1.0), ("exact", 11.5), ("l2", 11.5))
T, D, DIM = 3000, 1.0, 10


def trial(seed, i, p):
    # Same random draw order as reproduce.run_trial.
    rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
    signs = np.where(rng.random(T) < p, 1.0, -1.0)
    w = signs[:, None] * rng.uniform(0, 0.5 / D, (T, DIM))
    c = rng.uniform(-D / 2, D / 2, w.shape)
    noise = rng.exponential(size=w.shape)
    A = np.cumsum(w, axis=0)
    B = np.cumsum(-2 * w * c, axis=0)
    past_a = np.vstack([np.zeros(DIM), A[:-1]])
    past_b = np.vstack([np.zeros(DIM), B[:-1]])
    x = box_minimum(A[-1], B[-1], D / 2)
    best = (w * (x - c) ** 2).sum()

    def regret(scale):
        action = box_minimum(past_a, past_b - scale * noise, D / 2)
        return (w * (action - c) ** 2).sum() - best

    out = [regret(math.sqrt(T))]
    for kind, floor in VARIANTS:
        curv = l1_curvature(A) if kind == "exact" else np.maximum(0.0, 2 * A.min(axis=1))
        out.append(regret(adaptive_scale(curv, DIM, D, floor, 125.0)[:, None]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    rows = []
    for p in (0.75, 1.0):
        data = np.array([trial(args.seed, i, p) for i in range(args.repeats)])
        names = ["FTPL"] + [f"Ada {k} r={f:g}" for k, f in VARIANTS]
        print(f"\np+={p:g}  paper: FTPL {PAPER[p][0]}, AdaFTPL {PAPER[p][1]}")
        for j, name in enumerate(names):
            mean = data[:, j].mean()
            se = data[:, j].std(ddof=1) / math.sqrt(args.repeats)
            med = np.median(data[:, j])
            print(f"  {name:<20} mean {mean:8.2f} +/- {se:5.2f}   median {med:8.2f}", flush=True)
            rows.append((p, name, mean, se, med, args.repeats, args.seed))
    write_csv(__import__("pathlib").Path("curvature_diagnosis.csv"),
              ("p_plus", "variant", "mean", "se", "median", "trials", "seed"), rows)


if __name__ == "__main__":
    main()
