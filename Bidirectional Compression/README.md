---
title: Reproducing Bidirectional Compression
sdk: static
app_file: index.html
tags:
  - neurips
  - reproducibility
---

# Reproducing bidirectional compression

Begunov and Tyurin, arXiv **2605.07795v2**. The [hackathon claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) targets the low-noise, zero-compute row of [Figure 5](https://arxiv.org/html/2605.07795v2#A8.SS1), for 50, 100, and 300 simulated workers. The reported comparison is whether both compressed methods approach an objective gap of 10⁻⁴ and beat tuned synchronous SGD by at least an order of magnitude at equal simulated time.

## Final verdict

**Verified for the equal-time advantage in the target row of Figure 5.** With the calibrated start, both compressed methods reached 10⁻⁴ at least once in all eight seeds at each worker count. At the common endpoints, the synchronous SGD mean gap was at least 58 times the mean gap of either compressed method. The all-ones runs also reproduced the threshold advantage.

The exact trajectories and crossing times only partially matched. The largest discrepancy was M4 at 300 workers, with a first mean crossing at 180 simulated seconds versus about 149 in the paper. The reported advantage applies to this synthetic, low-noise benchmark and its simulated communication clock.

[Interactive report](index.html) · [Machine-readable results](results.json) · [Environment lock](uv.lock)

## Open artifact

**Equal-time simulator for compressed distributed optimizers.** I packaged the CPU simulator as a tool for comparing synchronous SGD, Inkheart SGD, and M4 on the same synthetic quadratic. It records how many coordinates each update sends in both directions, so another researcher can inspect which communication costs drive the convergence comparison.

After installing [the pinned dependencies](requirements.txt) with Python 3.11, run a one-seed comparison and audit from the repository root:

```bash
python reproduce.py --workers 50 --trials 1 --output runs/open-artifact-example
python audit_results.py runs/open-artifact-example
```

The runner writes the configuration, per-update trajectories, mean curves, threshold summaries, and a plot. The independent audit checks the message counts and the synchronous baseline against its analytical expected loss. Use a fresh output path for another run. Select 50, 100, or 300 workers and vary the seed, initial point, or Inkheart full-sync probability. To compare accounting conventions on the same saved updates, run `python clock_replay.py runs/open-artifact-example runs/open-artifact-clocks`.

The tool uses a 300-dimensional homogeneous synthetic quadratic and a simulated communication clock. It requires no dataset download or GPU. Its results describe this benchmark and cost model. [Runner](reproduce.py) · [Audit](audit_results.py) · [Recorded pilot output](runs/pilot-50/) · [Interactive report](index.html)

## Reproduced on CPU

The recorded environment was CPython 3.11.0 on Windows x64, NumPy 2.4.6 and Matplotlib 3.11.2. The simulation uses synthetic data and runs locally. All times along the x-axis are simulated.

To replay the machine-readable result with the locked environment:

```powershell
uv sync --locked --python 3.11.0
uv run --locked python reproduce.py --trials 8 --seed 260507795 --start 0.5931197766879941 --low-start 0.6151203076251974 --output runs/replay-figure-calibrated
```

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
& $python dry_run.py --output runs/local-dry
& $python reproduce.py --workers 50 --trials 1 --output runs/local-pilot
& $python reproduce.py --trials 8 --output runs/local-primary
& $python reproduce.py --trials 5 --start 0.7071067811865476 --output runs/local-scale
& $python reproduce.py --trials 4 --ink-probability 0.05 --output runs/local-ink-sync
& $python reproduce.py --trials 8 --seed 260507795 --start 0.5931197766879941 --low-start 0.6151203076251974 --output runs/local-calibrated
& $python audit_results.py runs/local-primary runs/local-calibrated
& $python -m http.server 8000
```

Open `http://localhost:8000` to compare the runs and the digitized paper curves. Each run saves the configuration, every completed update, mean curves, a PNG, and threshold summaries. The archived runs also include the full command output. Use a new output directory when rerunning.

## Implementation and timing

The two blocks of 150 coordinates have Hessian entries of 1 and 0.01. Every worker gets an independent Gaussian perturbation with componentwise standard deviation 0.001. The metric is the global quadratic objective minus its minimum of zero. The step sizes, Rand-K sizes, and M4's momentum of 0.6 follow the top-row legends. Inkheart uses a single gradient and a single compression in each direction per iteration. M4 uses batch size one and an initial batch of one.

For Inkheart, I used a shared full-sync coin with probability K/d, extending the paper's analysis choice of full-sync probability equal to the downlink coordinate budget divided by dimension. Section H.1 does not give the experimental probability. For M4, I used independent shared broadcast and gradient-refresh coins, each with probability K/d as specified by Theorem 3.4 for Rand-K. The simulator counts actual transmitted coordinates on each leg. It charges one simulated second for M4's initial full gradient upload and starts the post-initialization updates after that charge. For all methods a completed update is visible at its recorded timestamp.

The compression masks are independent across workers and iterations. For matched worker counts and seeds, methods share the per-iteration Gaussian draws through separate random streams for noise, compression, and synchronization. M4 also uses a separate stream for its initial gradient. Each seed starts all workers at the same point.

## Comparing with the figure

`figure5_reference.csv` contains numerical read-offs from the original PDF's vector curves, calibrated to the linear time and log-objective ticks. These are plotted coordinates, with no access to the authors' raw runs. Re-extract them with `python read_figure.py paper6.pdf figure5_reference.csv` using PyMuPDF 2.2. The main experiment dependencies do not require PyMuPDF.

The all-ones baseline starts at 75.75, whereas all paper curves start near 26.67. The paper does not state the starting vector in Appendix H.1. For a separate sensitivity run, we used the paper's first two 50-worker baseline points to infer the initial energy by block. After 20 noiseless step-size-one updates the high-curvature block vanishes, and the low-curvature energy has been multiplied by 0.99⁴⁰. Matching those two points gives constant block entries of approximately 0.59312 and 0.61512. That recovers the inferred block energies while leaving the authors' actual coordinate distribution unknown. All three methods use the same calibrated start and fresh seeds.

## Numerical results

**The equal-time advantage reproduced under the documented simulation settings.** In both the all-ones and figure-calibrated eight-seed runs, both compressed methods crossed 10⁻⁴ at least once in all eight seeds at each worker count. Synchronous SGD never crossed the threshold within the corresponding budgets. At the common endpoints, the calibrated synchronous baseline was at least **58× higher** than either compressed method in every panel. This supports the order-of-magnitude claim for this synthetic, low-noise setting.

| Workers | Equal-time budget | Baseline gap, paper / calibrated run | Inkheart gap, paper / calibrated run | M4 gap, paper / calibrated run |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 450 s | 0.00352 / 0.00308 | 0.0000494 / 0.0000232 | 0.0000789 / 0.0000530 |
| 100 | 450 s | 0.00356 / 0.00308 | 0.0000491 / 0.0000277 | 0.0000231 / 0.0000256 |
| 300 | 225 s | 0.02946 / 0.02987 | 0.0000450 / 0.0000396 | 0.0001025 / 0.0000829 |

The paper values are interpolated between vector vertices on the log scale. My values use the last completed update per seed at the specified time. The calibrated baseline ends within roughly 14% of the plot at 50 and 100 workers and 2% at 300. Its start was inferred from the figure, so this is a calibrated comparison. The 100- and 300-worker baseline endpoints and all compressed trajectories were outside the calibration.

| Workers | Inkheart first mean crossing, paper / primary / calibrated | M4 first mean crossing, paper / primary / calibrated |
| ---: | ---: | ---: |
| 50 | 404 / 403 / 357 s | 291 / 275 / 246 s |
| 100 | 402 / 424 / 383 s | 280 / 249 / 226 s |
| 300 | 204 / 214 / 187 s | 149 / 165 / 180 s |

My reproduced mean crossing is the first integer second with across-seed mean gap at or below 10⁻⁴. It is separate from the per-seed first-hit statistic and does not imply that a trajectory stays below the target. The figure's M4 curves cross earlier than the rough “about 400 seconds” description for 50 and 100 workers. The digitized plot supplies the more precise comparison. Exact timing and individual trajectories did not match throughout.

At Inkheart full-sync probability 0.05, only two of four seeds first reached 10⁻⁴ within budget at each of 50 and 300 workers. The 300-worker endpoint average was dominated by a large finite objective value. I retain all of those trajectories and logs. This is evidence of sensitivity to the synchronization choice, not evidence that the authors used that choice. The experiment studies a quadratic with a fixed Hessian and negligible gradient-compute cost. It does not measure network wall time or test the general theoretical scaling bounds.

The [independent audit](results-audit.log) checked **94,874** recorded update costs and matched the synchronous endpoints against the expected noisy quadratic trajectory. 

## Timing-convention check

I replayed the exact same figure-calibrated trajectories using three clocks. The realized clock adds the actual sent coordinates. The expected clock charges (K+p(d-K)) for a leg that replaces a compressed message with a full refresh with probability (p). The exploratory charged-refresh clock budgets (K+pd) for that leg, treating refresh as an extra charge. M4's initial upload is included in all three clocks.

The figure's vector vertices are regularly spaced. Assuming one plotted point every 20 updates, the spacing agrees with the charged-refresh clock for the two compressed methods. The sampling interval is inferred from the plot and synchronous SGD timing. This is a testable reconstruction of the horizontal axis, with no confirmation that the authors used it.

| Workers | Method | Paper (s) | Realized (s) | Expected (s) | Charged refresh (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 50 | Inkheart | 404.2 | 356.7 | 359.1 | 404.0 |
| 50 | M4 | 290.6 | 245.7 | 247.7 | 297.0 |
| 100 | Inkheart | 401.6 | 382.5 | 376.8 | 399.0 |
| 100 | M4 | 279.6 | 225.7 | 224.3 | 269.0 |
| 300 | Inkheart | 203.8 | 187.0 | 188.4 | 199.5 |
| 300 | M4 | 148.6 | 180.0 | 170.3 | 185.7 |

Crossings use the precise completion events on each clock. The comparison stops at the last whole second supported by all saved trials and clocks for a worker count. The charged-refresh convention brought five of six crossings closer. The realized cost remains the primary comparison because it follows the actual message branches. [Clock replay output](runs/clock-replay/crossings.csv)

```powershell
py -3.11 clock_replay.py runs/figure-calibrated runs/clock-replay
```

## Starting-vector shape check

I varied the coordinates within each curvature block using a single uniform random profile, then normalized each block to the same energy as the constant-block start. Both starts give initial objective 26.66811. The matched run shares seeds, gradients' noise draws, compression masks, and synchronization coins with the calibrated run. The Inkheart mean crossed one second earlier at 50 workers. The other five compressed-method crossings were unchanged to the reported whole second. All eight trials still hit the target for both methods at every worker count. The check adds **29,377** independently audited update costs. It tests one alternative coordinate distribution while leaving the original vector unknown.

```powershell
py -3.11 reproduce.py --trials 8 --seed 260507795 --start 0.5931197766879941 --low-start 0.6151203076251974 --start-shape uniform --output runs/local-shape
py -3.11 audit_results.py runs/local-shape
```

## Run inventory

| Run | Purpose |
| --- | --- |
| `dry-run` | Hand checks and a three-seed synchronous baseline |
| `pilot-50` | One seed at 50 workers with all three methods |
| `primary` | Eight seeds at each worker count using all ones |
| `initialization-sensitivity` | Five seeds at each worker count with all coordinates scaled to 1/√2 |
| `ink-sync-sensitivity` | Four matched seeds at each worker count with Inkheart full sync probability 0.05 |
| `figure-calibrated` | Eight fresh seeds at each worker count using figure-inferred block energies |
| `initialization-shape` | Eight matched seeds with the same block energies and varied coordinates |
| `clock-replay` | Three timing conventions applied to saved calibrated updates |


## Dry-run details

Appendix H.1 specifies a 300-coordinate quadratic with Hessian entries 1 and 0.01 in equal blocks, Gaussian gradient noise with standard deviation 0.001, and step size 1 for the 50-worker synchronous baseline. The optimum is zero. With gradient computation time set to zero, a synchronous round takes two simulated seconds because it transmits 300 values in each direction at 1/300 seconds per value. The three dry-run trials used an all-ones start and a fixed seed, both chosen for this audit.

```powershell
py -3.11 dry_run.py --output runs/another-dry-run
```

The recorded environment was CPython 3.11.0 and NumPy 2.4.6. See [configuration](runs/dry-run/config.json), [trajectory CSV](runs/dry-run/baseline.csv), and [audit log](dry-run.log).

## What passed

- A two-worker update agreed with a hand calculation.
- The mean of all six possible two-coordinate Rand-K outputs exactly recovered the four-coordinate input within floating-point precision.
- The full-vector timing agreed with the paper's per-round cost formula.
- All 225 noiseless SGD steps agreed with the closed-form diagonal-quadratic trajectory.

The three noisy trials averaged a loss gap of **0.00817** at 450 simulated seconds. The paper's plot puts the baseline near **0.004**. The dry run uses an all-ones initialization as an audit fixture. See the separate figure-calibrated comparison above for the effect of adjusting the starting block energies.
