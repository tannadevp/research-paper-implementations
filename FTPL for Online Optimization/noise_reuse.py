"""One perturbation draw per run (as in the paper's proof) instead of one per round."""
import math
import numpy as np
from reproduce import adaptive_scale, box_minimum, l1_curvature

T, N = 3000, 200
PAPER = {0.75: 119.16, 1.0: 66.52}
for p, target in PAPER.items():
    out = []
    for i in range(N):
        rng = np.random.default_rng(np.random.SeedSequence([20261217, i]))
        w = np.where(rng.random(T) < p, 1.0, -1.0)[:, None] * rng.uniform(0, 0.5, (T, 10))
        c = rng.uniform(-0.5, 0.5, w.shape)
        z = rng.exponential(size=10)
        A, B = np.cumsum(w, axis=0), np.cumsum(-2 * w * c, axis=0)
        a = np.vstack([np.zeros(10), A[:-1]])
        b = np.vstack([np.zeros(10), B[:-1]])
        best = (w * (box_minimum(A[-1], B[-1], 0.5) - c) ** 2).sum()

        def regret(scale):
            return (w * (box_minimum(a, b - scale * z, 0.5) - c) ** 2).sum() - best

        curv = l1_curvature(A)
        out.append([regret(math.sqrt(T))] + [regret(adaptive_scale(curv, 10, 1.0, r, 125.0)[:, None])
                                            for r in (1.0, 11.5)])
    x = np.array(out)
    pick = np.random.default_rng(1).integers(N, size=(100000, 10))
    for j, name in enumerate(("FTPL", "Ada r=1", "Ada r=11.5")):
        m = x[:, j][pick].mean(axis=1)
        print(f"p+={p:g} {name:<10} mean {x[:, j].mean():7.2f} +/- {x[:, j].std(ddof=1) / math.sqrt(N):5.2f}"
              f"  10-run means <= paper Ada {target}: {100 * (m <= target).mean():.2f}%", flush=True)
