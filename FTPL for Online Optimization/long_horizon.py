"""Does regret grow like sqrt(T)? Run horizons up to 30,000.  Usage: python long_horizon.py"""
import math
from multiprocessing import Pool

import numpy as np

from reproduce import adaptive_scale, box_minimum, l1_curvature, write_csv
from pathlib import Path

H = (300, 1000, 3000, 10000, 30000)
TRIALS, SEED, FLOORS = 20, 20261218, (1.0, 11.5)


def fast_scale(curv, floor, a=12500.0, b=10.0):
    """Same minimisation as reproduce.adaptive_scale, keeping breakpoints sorted."""
    n = len(curv)
    scale, br = np.full(n, floor), np.empty(n)
    for t in range(1, n):
        new = a * curv[t - 1] / 2
        i = br[:t - 1].searchsorted(new)
        br[i + 1:t] = br[i:t - 1].copy()
        br[i] = new
        s = br[:t]
        lower = np.maximum(np.concatenate(([0.0], s)), floor)
        upper = np.concatenate((s, [np.inf]))
        ok = upper >= lower
        j = np.arange(t + 1)[ok]
        cand = np.clip(np.sqrt(a * j / b), lower[ok], upper[ok])
        k = s.searchsorted(0, side="right")
        suffix = np.zeros(t + 1)
        suffix[k:t] = np.cumsum((a / s[k:])[::-1])[::-1]
        scale[t] = cand[np.argmin(a * j / cand + b * cand + suffix[ok])]
    return scale


def trial(job):
    p, i = job
    T = H[-1]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
    w = np.where(rng.random(T) < p, 1.0, -1.0)[:, None] * rng.uniform(0, 0.5, (T, 10))
    c = rng.uniform(-0.5, 0.5, w.shape)
    z = rng.exponential(size=w.shape)
    A, B = np.cumsum(w, axis=0), np.cumsum(-2 * w * c, axis=0)
    a = np.vstack([np.zeros(10), A[:-1]])
    b = np.vstack([np.zeros(10), B[:-1]])

    def total(x, h):
        return (w[:h] * (x - c[:h]) ** 2).sum()

    best = [total(box_minimum(A[h - 1], B[h - 1], 0.5), h) for h in H]
    out = {"FTL": [total(box_minimum(a[:h], b[:h], 0.5), h) for h in H],
           "FTPL": [total(box_minimum(a[:h], b[:h] - math.sqrt(h) * z[:h], 0.5), h) for h in H]}
    curv = l1_curvature(A)
    for r in FLOORS:
        rho = fast_scale(curv, r)
        if i == 0:  # check against the original solver
            np.testing.assert_allclose(rho[:1500], adaptive_scale(curv[:1500], 10, 1.0, r, 125.0))
        x = box_minimum(a, b - rho[:, None] * z, 0.5)
        out[f"AdaFTPL r={r:g}"] = [total(x[:h], h) for h in H]
    return {k: np.array(v) - best for k, v in out.items()}


if __name__ == "__main__":
    rows = []
    with Pool() as pool:
        for p in (0.75, 1.0):
            res = pool.map(trial, [(p, i) for i in range(TRIALS)])
            print(f"\np+={p:g}   T = {H}", flush=True)
            for name in res[0]:
                x = np.array([r[name] for r in res])
                mean, se = x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(TRIALS)
                slope = np.polyfit(np.log(H), np.log(np.maximum(mean, 1e-9)), 1)[0]
                print(f"  {name:<15}", " ".join(f"{m:8.2f}" for m in mean), f"  log-log slope {slope:.2f}")
                print(f"  {'  std err':<15}", " ".join(f"{s:8.2f}" for s in se), flush=True)
                rows += [(p, name, h, m, s) for h, m, s in zip(H, mean, se)]
    write_csv(Path("long_horizon.csv"), ("p_plus", "method", "horizon", "mean", "se"), rows)
