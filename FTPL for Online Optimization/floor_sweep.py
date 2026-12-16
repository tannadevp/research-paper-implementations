"""Does any noise floor r give both Figure 1(d) and 1(e)? Keep next to the other two scripts.

Usage: python floor_sweep.py 0.75    then    python floor_sweep.py 1
"""
import sys

import numpy as np

import diagnose_curvature as d
from reproduce import write_csv
from pathlib import Path

FLOORS = (0.1, 1.0, 5.0, 11.5, 20.0, 35.0, 55.0)
TRIALS, SEED = 100, 20261216

p = float(sys.argv[1])
d.VARIANTS = tuple(("exact", r) for r in FLOORS)
data = np.array([d.trial(SEED, i, p) for i in range(TRIALS)])
target = d.PAPER[p][1]
picks = np.random.default_rng(1).integers(TRIALS, size=(100000, 10))
rows = []
print(f"p+={p:g}, paper AdaFTPL={target}, FTPL mean={data[:, 0].mean():.2f}")
for j, r in enumerate(FLOORS, start=1):
    means = data[:, j][picks].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    mean = data[:, j].mean()
    se = data[:, j].std(ddof=1) / np.sqrt(TRIALS)
    print(f"r={r:<5g} mean {mean:7.2f} +/- {se:5.2f}   95% of 10-run means {lo:7.2f} to {hi:7.2f}")
    rows.append((p, r, mean, se, lo, hi))
write_csv(Path(f"floor_sweep_p{p:g}.csv"), ("p_plus", "floor", "mean", "se", "lo10", "hi10"), rows)
