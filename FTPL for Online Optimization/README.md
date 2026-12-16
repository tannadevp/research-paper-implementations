---
title: Curvature-Adaptive FTPL Reproduction
sdk: static
app_file: index.html
tags:
  - neurips
  - reproducibility
---

# Curvature-Adaptive FTPL for Online Optimization

Independent CPU reproduction of Figure 1(a–e) of [arXiv:2606.02948](https://arxiv.org/abs/2606.02948). The [hackathon claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) gives approximate read-offs of 65 for AdaFTPL and 255 for fixed-scale FTPL at 3,000 rounds with all losses strongly convex.

## Run the experiment

The recorded environment used CPython 3.11.0 on Windows x64. The experiment needs no GPU, cloud account, downloads of experiment data, or credits. In PowerShell from this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

The script creates a fresh directory under `runs/`. Each completed run writes configuration and package versions, raw trial values, aggregate curves, paired differences, and a figure. `run.log` captures progress, checks, and exceptions. Failed and smoke runs are retained. The full reproduction is in `runs/figure1/`.

## Method and regret audit

- Each trial generates 3,000 signed diagonal quadratic losses in 10 dimensions. The five probabilities of a positive sign are 0, .25, .50, .75 and 1. There are 10 trials per setting. The curves include every integer horizon from 1 through 3,000.
- FTL, fixed-scale FTPL and AdaFTPL choose their round-(t) actions from the first (t-1) losses. FTPL keeps its scale at `sqrt(T)` for every round of each horizon-(T) run. AdaFTPL uses Eq. (8), comparing the constrained minima of every feasible breakpoint interval. It uses the exact cumulative strong-convexity modulus in the L1 norm, given by the reciprocal sum of the inverse diagonal Hessian entries when they are all positive and zero otherwise.
- For every coordinate, the exact box oracle clips the stationary point for positive quadratic coefficients and chooses an endpoint for concave or nonconstant linear objectives. A flat objective returns the center. Both perturbed algorithms use fresh independent Exp(1) coordinates each round and share those draws to support paired comparisons.
- Each horizon compares cumulative online loss with the loss of one fixed box-constrained action over all rounds through that horizon. A separate audit enumerates endpoints and a feasible stationary candidate per coordinate, scores them directly in the original per-round loss expression, and checks both the oracle action and the expanded-polynomial value. The raw CSV stores both loss terms and their difference.
- The paper gives the symbolic box width `D` and the condition `r > 0` for the starting noise floor. It does not report numerical values for these or the random seeds in the simulation section. The primary run uses `D=1`, `r=1`, `L=1`, and seed `20261206`. Horizons share sequence prefixes within a trial. The run also shares the underlying random draws across the five sign probabilities. Each method sees the same losses at a given setting.
- Sensitivity runs retain 3,000 rounds and 10 trials at `p+=1`, evaluating every 25th horizon plus horizon 1. They vary the floor or the box width individually.

## Interactive explainer

Serve the folder with `py -3.11 -m http.server 8000` and open `http://localhost:8000`. The explainer reads the saved mean-regret CSV. Its probability selector shows how the curvature of the loss sequence changes the three curves. The horizon slider exposes each method's mean regret and standard error at that point.

## Results and verdict

**The fixed-scale baseline and the qualitative finding at `p+=1` reproduced.** Fixed-scale FTPL reached 254.36 in the primary run, close to the figure’s approximate 255. AdaFTPL had lower regret and a flatter curve. Its primary endpoint was 7.61, compared with about 65 in the figure. The sensitivity runs show how the unreported noise floor affects this numerical comparison.

Mean regret ± one standard error across 10 trials at horizon 3,000:

| Positive-curvature probability | FTL | Fixed-scale FTPL | AdaFTPL |
| ---: | ---: | ---: | ---: |
| 0 | 39.45 ± 3.40 | 45.44 ± 6.37 | 45.65 ± 6.68 |
| .25 | 35.40 ± 1.70 | 44.46 ± 4.13 | 46.82 ± 5.23 |
| .50 | 48.47 ± 2.75 | 51.63 ± 7.12 | 52.66 ± 7.51 |
| .75 | 5.37 ± 0.48 | 234.66 ± 1.44 | 204.00 ± 58.33 |
| 1 | 2.58 ± 0.06 | 254.36 ± 1.32 | 7.61 ± 0.13 |
| Figure 1(e), approximate | — | 255 | 65 |

The paired fixed-minus-adaptive endpoint differences at `p+=0, .25, .50` were −0.21, −2.36 and −1.02, with standard errors of 1.19, 2.69 and 1.31. This is consistent with similar regret at those settings. Ten trials and no preset equivalence margin leave the strength of that similarity unresolved. At `.75`, the adaptive endpoint is variable across seeds, and our curve does not recover the separation visible in Figure 1(d).

At `p+=1`, AdaFTPL moved from 7.20 to 7.39 to 7.61 at horizons 750, 1,500 and 3,000. Fixed-scale FTPL moved from 117.84 to 174.03 to 254.36. These finite-horizon observations show a flatter adaptive curve. They do not establish asymptotic rates.

| Setting at `p+=1` | Fixed-scale FTPL | AdaFTPL |
| --- | ---: | ---: |
| `D=1, r=.1` | 254.36 | 3.54 |
| `D=1, r=1` (primary) | 254.36 | 7.61 |
| `D=1, r=10` | 254.36 | 50.82 |
| `D=2, r=1` | 508.71 | 15.21 |

The full run passed all 150,000 independent comparator checks. The largest absolute discrepancy between the expanded and directly scored comparator losses was approximately 5.91 × 10⁻¹². The preprocessing failure in `runs/smoke/run.log` was a dependency-metadata check for a package the runtime did not need. The successful rerun is in `runs/smoke-verified/`.

## Follow-up: calibrating the noise floor

The original run remains the primary result. After seeing the floor sensitivity and the figure's approximate target, we tried `r=13` with the original seed, then held it fixed for two fresh seed batches. All runs used `D=1` and reached 3,000 rounds on CPU.

| Run directory | Trials per setting | Fixed-scale FTPL at `p+=1` | AdaFTPL at `p+=1` |
| --- | ---: | ---: | ---: |
| `calibration-floor-13` | 10 | 254.36 ± 1.32 | 65.28 ± 0.64 |
| `heldout-primary` (`r=1`) | 10 | 258.49 ± 1.06 | 24.15 ± 16.69 |
| `heldout-floor-13` | 10 | 258.49 ± 1.06 | 76.84 ± 10.85 |
| `precision-floor-13` | 50 | 255.00 ± 0.72 | 71.55 ± 3.59 |

Values are means ± one standard error. The calibrated endpoint was close on the original trials. Fresh trials exposed sensitivity to early curvature as well as the floor. In trial 5 of seed batch `260602948`, the first cumulative strong-convexity modulus was approximately 0.00149 even though all losses were strongly convex. Equation (8) raised the scale to 35.355 in round two under either floor. It stayed there through round 3,000 and regret was 174.39. In the 50-trial batch, 47 trials ended at scale 13 and the other three ended at 35.355, with regrets from 166.98 to 175.00. All were included in the mean.

The 50-trial median was 65.02. At `r=13`, the 47 trials that ended at scale 13 averaged 65.23. The schedule starts at the floor and is nondecreasing, so in those trials it stayed at 13 throughout. The three scale-jump trials averaged 170.66. The figure targets a **mean**, so 71.55 is the relevant 50-trial result. The median and subgroup means describe why a small batch can land near 65.

There is a direct explanation for the first-round trigger. At round two, Equation (8) has just one history term. With `L=D=1` and `d=10`, the branch proportional to the inverse scale has an unconstrained optimum at `sqrt(1250) ≈ 35.36`. A sufficiently small first curvature makes that branch preferable to staying at the floor, and the nondecreasing schedule prevents a later return to the floor. This behavior is present in the stated schedule and does not require a hindsight-scoring error.

The held-out run across all five panels still showed little separation at `p+=.75`: AdaFTPL averaged 231.08 versus 237.73 for fixed-scale FTPL. Report the baseline match, adaptive curve flattening, calibration procedure, and fresh-run mean with all trials included. The full quantitative verdict remains **inconclusive**. The sensitivity result establishes a reproducibility limitation under the reported simulation details. It does not establish that the authors' run or their theoretical guarantee was wrong.

## Paired curvature sensitivity

The two runs below use the same 100 trial seeds per setting, loss sequences, and perturbations. We fix (D=L=r=1), (d=10), and the paper's schedule constant, and record horizon 1 and then every 100 rounds through 3,000. The only change is the curvature fed to AdaFTPL. For positive diagonal quadratic coefficients (A_i), we compare the exact ℓ₁ modulus (1 / sum_i 1/(2A_i)) with the valid lower bound (2min_i A_i/d). Both use zero if the cumulative loss has a nonpositive diagonal coefficient. The lower bound supplies less curvature to the adaptive schedule when the coefficients differ.

```powershell
py -3.11 reproduce.py --p-plus 0.75 1 --step 100 --repeats 100 --seed 20261208 --curvature exact --output runs/paired-curvature-exact
py -3.11 reproduce.py --p-plus 0.75 1 --step 100 --repeats 100 --seed 20261208 --curvature lower-bound --output runs/paired-curvature-lower-bound
py -3.11 paired_curvature.py
```

The comparison script verifies that FTL, fixed-scale FTPL, and the hindsight comparator agree across paired trials. It writes the endpoint summary, the paired differences by horizon, and a plot with both means, medians, and 10th–90th percentile bands. These bands describe variability across trials. The paired standard error in the differences CSV describes uncertainty in the mean difference.

| p₊ | Curvature input | AdaFTPL mean | AdaFTPL median | 10th–90th percentile | Trials above floor |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.75 | Exact | 235.17 | 261.80 | 8.86–442.43 | 71/100 |
| 0.75 | Lower bound | 259.30 | 281.81 | 9.15–457.95 | 79/100 |
| 1 | Exact | 12.69 | 7.27 | 6.72–7.94 | 3/100 |
| 1 | Lower bound | 47.35 | 7.43 | 6.84–169.76 | 24/100 |

At 3,000 rounds, the paired change from the exact modulus to the lower bound was **+24.13 ± 4.18** at p₊ = 0.75 and **+34.65 ± 6.79** at p₊ = 1 (mean ± paired standard error). Fixed-scale FTPL averaged 235.64 and 255.04, respectively, under both curvature settings. The lower bound increased the number of high-scale trials, especially at p₊ = 1, where the medians stayed close. Neither curvature choice with r = 1 recovered both disputed parts of the figure. The quantitative verdict remains inconclusive.

## Fresh check at a floor of 11.5

We chose a single follow-up floor before seeing the fresh trials. As a rough guide, linearly interpolating between the earlier exact-modulus means of 12.69 at r = 1 (100 trials) and 71.55 at r = 13 (50 trials) puts the target of 65 near r = 11.7. We rounded to 11.5. The interpolation is a calibration choice based on different batches, and it does not assume that regret is linear in the floor. We kept the exact curvature, box width, and paper's schedule constant fixed.

```powershell
py -3.11 reproduce.py --p-plus 0.75 1 --step 100 --repeats 100 --seed 20261209 --floor 11.5 --output runs/fresh-floor-11p5
py -3.11 reproduce.py --p-plus 0.75 --step 3000 --repeats 100 --seed 20261208 --floor 11.5 --output runs/matched-floor-11p5-p075
```

The first run checks the calibrated floor on fresh trials at both probabilities. The second isolates the effect of raising the floor at p₊ = 0.75 by reusing the exact-modulus comparison batch at the endpoint.

| Fresh trials at T = 3,000 | Fixed-scale FTPL | AdaFTPL | FTPL / AdaFTPL |
| --- | ---: | ---: | ---: |
| p₊ = 1 | 254.81 ± 0.36 | 62.73 ± 2.14 | 4.06× |
| p₊ = 0.75 | 235.44 ± 0.57 | 258.13 ± 15.38 | 0.91× |

The approximate 65 versus 255 comparison now reproduces on fresh trials under a documented, calibrated floor. At p₊ = 1 the observed AdaFTPL median was 58.29 and 4 of 100 scales rose above the floor. At p₊ = 0.75, 74 of 100 did so. This checks portability across random draws with r fixed after calibration. The paper's original floor and the discrepancy at p₊ = 0.75 remain unresolved.

On the matched p₊ = 0.75 trials, raising the floor from 1 to 11.5 increased mean AdaFTPL regret from **235.17 to 249.29**, a paired change of **+14.12 ± 2.24**. Fixed-scale FTPL stayed at **235.64**, with identical baseline and hindsight values in each trial. The final adaptive scale was unchanged in 71 of the 100 trials and higher in the other 29. A higher floor narrows the feasible set in Equation (8). The smallest minimizing scale can only stay the same or increase for the same curvature history, so raising the floor cannot undo the high-scale behavior we observe at p₊ = 0.75.

## Fresh all-panel validation and scale-jump audit

Figure 1(d–e) was read from the vector paths in the supplied PDF. The first and last curve vertices set the horizontal scale from 1 through 3,000 rounds. The plotted ticks at regret 0 and 50 set the vertical scale. The [saved read-offs](assets/paper-figure-1d-e-read-offs.csv) give these approximate endpoints.

| Panel | FTL | Fixed-scale FTPL | AdaFTPL |
| --- | ---: | ---: | ---: |
| p₊ = 0.75 | 6.19 | 236.65 | 119.16 |
| p₊ = 1 | 3.17 | 257.02 | 66.52 |

Seed 20261214 was held out from the earlier floor selection. The validation retains the calibrated floor 11.5, exact curvature, width 1, and Theorem 2 constant 125 across all five probabilities, with 200 trials at each probability. A matched run changes only the floor to 1 at p₊ = 0.75 and p₊ = 1.

The optional trace records the first positive cumulative curvature, the first scale increase, and the count of nonpositive-curvature prefixes. A constant-floor control uses the same losses and perturbations. Its difference from AdaFTPL measures the contribution of departures from the floor within each trial. The audit checks that the FTL and fixed-scale FTPL results and the hindsight comparator agree across paired floors.

```powershell
py -3.11 reproduce.py --p-plus 0 0.25 0.5 0.75 1 --step 100 --repeats 200 --seed 20261214 --floor 11.5 --trace-scale --output runs/fresh-all-panels-11p5
py -3.11 reproduce.py --p-plus 0.75 1 --step 100 --repeats 200 --seed 20261214 --floor 1 --trace-scale --output runs/matched-fresh-floor-1
py -3.11 audit_scale.py
```

<!-- results:start -->
## Fresh validation: 200 trials, T = 3,000, r = 11.5 (calibrated)

| p₊ | FTL | FTPL | AdaFTPL | FTPL − AdaFTPL (paired) |
| --- | --- | --- | --- | --- |
| 0 | 37.33 ± 0.61 | 35.38 ± 1.13 | 35.05 ± 1.16 | 0.32 ± 0.41 |
| 0.25 | 37.09 ± 0.59 | 34.81 ± 1.07 | 34.67 ± 1.13 | 0.14 ± 0.38 |
| 0.5 | 43.32 ± 0.61 | 44.01 ± 1.39 | 43.84 ± 1.48 | 0.17 ± 0.44 |
| 0.75 | 5.64 ± 0.09 | 235.94 ± 0.44 | 249.41 ± 10.45 | -13.46 ± 10.52 |
| 1 | 2.59 ± 0.01 | 255.22 ± 0.26 | 62.20 ± 1.49 | 193.02 ± 1.47 |

## Could the paper’s 10-run average be chance?

| p₊ | Paper gap | Our middle 95% of 10-trial gaps | Share of 10-trial gaps ≥ paper |
| --- | --- | --- | --- |
| 0.75 | 117.49 | -105.06 to 77.70 | 0.17% |
| 1 | 190.50 | 174.58 to 198.67 | 69.90% |

## Does the curvature definition explain the gap? (l2 is outside the paper’s Eq. 2)

| p₊ | Variant | Mean ± SE | Median |
| --- | --- | --- | --- |
| 0.75 | FTPL | 235.72 ± 0.40 | 236.48 |
| 0.75 | Ada exact r=1 | 245.78 ± 11.85 | 258.55 |
| 0.75 | Ada l2 r=1 | 244.83 ± 11.79 | 258.55 |
| 0.75 | Ada exact r=11.5 | 259.01 ± 10.57 | 258.48 |
| 0.75 | Ada l2 r=11.5 | 257.54 ± 10.54 | 258.48 |
| 1 | FTPL | 254.89 ± 0.29 | 254.93 |
| 1 | Ada exact r=1 | 12.29 ± 1.97 | 7.40 |
| 1 | Ada l2 r=1 | 11.45 ± 1.79 | 7.40 |
| 1 | Ada exact r=11.5 | 62.31 ± 1.47 | 58.45 |
| 1 | Ada l2 r=11.5 | 61.18 ± 1.24 | 58.45 |

Verdict: partial reproduction; full Figure 1 comparison inconclusive. The floor r is not reported in the paper; r = 11.5 was calibrated to the p₊ = 1 target, so the match there is not independent confirmation. Read the p₊ = 0.75 result from the tables above.
<!-- results:end -->
## Submission checklist

- [x] End-to-end script and pinned environment
- [x] CPU run logs, raw trials, aggregate results and hindsight audit
- [x] Local interactive explainer
- [ ] Entrant-written explanation for the Explainer README, covering which concept they found confusing, why they chose it and how the Space explains it
- [ ] Review and redact the project agent trace, then publish it as a Hugging Face Hub dataset
- [ ] Publish the artifacts in one public Space for arXiv:2606.02948
- [ ] Entrant writes their own takeaway and submits the Space, trace, verdict and Explainer entry
