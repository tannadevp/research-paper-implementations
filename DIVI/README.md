# DIVI conditioned diffusion reproduction

I test the Table 2 claim for the 100-dimensional conditioned diffusion posterior from [Denoising Implicit Variational Inference](https://arxiv.org/abs/2610.24509). The [hackathon claim list](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) asks whether DIVI scores highest among the variational methods, comes closest to SGLD, and has the shortest end-to-end training time.

| Method | Paper ELM, mean ± SE | Training seconds | VI iterations |
| --- | ---: | ---: | ---: |
| SGLD reference | 75.316 ± 0.00 | — | — |
| SIVI | 58.309 ± 0.11 | 368 | 10,000 |
| UIVI | 21.866 ± 0.23 | 756 | 10,000 |
| AISIVI | 74.687 ± 0.03 | 736 | 10,000 |
| KSIVI | 74.808 ± 0.04 | 948 | 100,000 |
| DIVI | 75.162 ± 0.02 | 335 | 10,000 |

## Implementation

In Algorithm 1, the generator samples a Gaussian conditional on uniform mixing noise. The score network takes only the resulting sample and learns to predict its conditional Gaussian score. Averaging that conditional score over the latent mixing variable given the sample yields the marginal score. The generator update uses a fresh batch and backpropagates the difference between the target and estimated marginal scores through the sampled path. The score difference is held fixed during this update.

The independent DIVI implementation uses five score updates before each outer update, following Algorithm 1. It uses the paper's warmup, batch sizes and training length by default, with the released generator architecture, Adam and StepLR. The released runner updates the score network after the generator update and initializes a separate warmup optimizer. I carry the score optimizer's Adam state into main training. The KSIVI comparison uses independently drawn batches, a Gaussian median-heuristic kernel and the released annealing and learning-rate schedule. It optimizes the kernel-weighted product of two target-minus-conditional-score gaps. SIVI optimizes the semi-implicit lower bound with 4,096 auxiliary mixture components plus the component that generated each draw.

ELM fits one Gaussian KDE per coordinate with Scott bandwidth and evaluates all 1,000 released SGLD reference draws. The reported score averages across reference paths and sums across 100 coordinates. The density fit uses 100,000 draws at full scale. Marginal KDE agreement leaves dependence across coordinates unmeasured.

## Two posterior definitions

Section 6.2 and Equation 6 use the drift 10x(1-x²). The released target in [models/target_models.py](https://github.com/VincentWangzt/DIVI/blob/2b9ff359fe1e251742ca0d7d5784b4ba4fd1fb7f/models/target_models.py#L1258) divides that drift by 1+x² in posterior inference, while retaining cubic drift to generate the observed path. At x=2, the one-step drift increment over 0.01 is -0.6 in the paper and -0.12 in the code. These define different transition densities.

The default `--drift paper` uses the cubic posterior and requires its own generated SGLD draws. The `--drift code` option selects the released target and its released SGLD draws. The historical 200-step paper-drift row below used the released reference as a cross-target sensitivity check. The paper uses 100,000 model draws for Table 2, and the released training YAML uses 50,000 for its periodic ELM metric.

### Matched cubic benchmark

Generate the reference once, then use the same file for all methods:

```powershell
python -u reproduce.py --generate-reference --threads 4
python -u reproduce.py --reference-only --threads 4
python -u reproduce.py --threads 4
python -u reproduce.py --method ksivi --threads 4
```

The cubic sampler uses the full posterior score with the published step size of 0.0001. It uses 1,000 chains for the evaluation paths and a separate bank of 1,000 chains for the reference KDE. Both banks start at zero and use 100,000 burn-in steps. The KDE bank then stores 100 draws per chain, 20 steps apart. The file records the sampler settings and the actual observations. This is an approximate reference. Check its stability across sampler seeds and step sizes before drawing a conclusion about the full-budget ranking.

The CPU smoke test used 32 chains per bank, 4,000 burn-in steps, 32 evaluation paths and 320 KDE draws. The analytic sampler score matched autograd. DIVI and KSIVI both completed 40 training steps and evaluated against the matched cubic paths. The smoke-test ELMs were 41.20576 for DIVI, −10026.27148 for KSIVI, and 68.58237 for the independent SGLD draw bank. These runs exercise the pipeline while both training schedules are still annealing. The default-budget cubic reference and full-budget cubic training runs are pending.

## Reproduce

From this directory, using CPython 3.14.5 on Windows and PowerShell:

```powershell
git clone https://github.com/VincentWangzt/DIVI.git upstream
git -C upstream checkout 2b9ff359fe1e251742ca0d7d5784b4ba4fd1fb7f
uv pip install --target .deps --index-strategy unsafe-best-match -r requirements.txt
$env:PYTHONPATH=(Resolve-Path .deps).Path
python -u reproduce.py --audit
python -u reproduce.py --reference-only --drift code --threads 4
python -u reproduce.py --drift code --warmup 40 --steps 200 --samples 4000 --reference-score
python -u reproduce.py --method ksivi --drift code --steps 200 --samples 4000
python -u reproduce.py --method sivi --drift code --steps 200 --samples 4000
python -u reproduce.py --drift code --threads 4 --reference-score
python -u reproduce.py --method ksivi --drift code --threads 4
python -u reproduce.py --method sivi --drift code --threads 4
```

Reference SHA-256 hashes:

- Langevin_post.pt: 6ae55689fb29932f108e21f37b254666d827fbc0d4eeb6d99e4f9831726d3a78
- Langevin_post_sgld_100k.pt: 5212308a7374ab1138c38c0bf1cb74a175b37df9689666c9ab2d97319c725e1f

## Run evidence

See the JSON records in results/ and the full console logs in logs/. Failed attempts to fetch the source inside the sandbox, import PyTorch before installation finished, and load the SGLD model draws as a bare tensor are preserved. The SGLD model file wraps draws in a dictionary. The loader now accepts both formats.

The first full DIVI launch was stopped during warmup after the dry run exposed the reference file format. The first full SIVI launch was stopped after its header showed the KSIVI default of 100,000 iterations. Its retry uses SIVI's 10,000 iterations. Both launch logs are retained.

The CPU timing includes score warmup where relevant and excludes ELM evaluation. Full runs share the local machine. These timings should not be used to verify the paper's wall-clock claim.

## CPU dry runs

All rows below use seed 42 and the same 1,000 released SGLD reference draws. Variational and SGLD KDEs in the dry runs use 4,000 model draws. The paper-scale scores in Table 2 use 100,000 model draws.

| Method and target | Warmup | VI iterations | ELM | Training seconds |
| --- | ---: | ---: | ---: | ---: |
| DIVI, released target | 40 | 200 | 66.42404 | 66.212 |
| DIVI, paper target scored against released reference | 40 | 200 | 64.51584 | 70.483 |
| KSIVI, released target | 0 | 200 | -11658.99121 | 6.615 |
| SIVI, released target | 0 | 200 | 61.84619 | 27.288 |
| SGLD released draws | — | — | 75.13170 | — |

The DIVI dry runs consumed 2% of the main training schedule and 2% of score warmup. The SIVI dry run consumed 2% of its main schedule, and the KSIVI dry run consumed 0.2%. All three methods are still annealing at these checkpoints. Their early ELM values leave the final ranking unresolved. The logged denoising MSE measures error against the conditional score, whose variance changes during training. The mixture audit measures error against the known marginal score directly.

The analytic mixture check reduced held-out score MSE from 1.34667158 to 0.00510466. The directional derivative error was at most 7.51e-8 for the paper target and 1.35e-7 for the released target. The hand-calculated two-kernel ELM check passed. The plug-in update with a known Gaussian score matched the analytic Gaussian ELBO gradient for the mean and log variance to the precision of the test.

At the full evaluation budget, scoring the released 100,000 SGLD model draws on the 1,000 released reference draws gives **75.3162613**, which rounds to the paper's **75.316**. This verifies the reference evaluator using the released samples. The samples were reused from the authors' repository.

## Full-budget results

| Method | Paper ELM | Local ELM | Local minus paper | Local CPU training seconds |
| --- | ---: | ---: | ---: | ---: |
| SGLD, released draws | 75.316 | 75.31626 | +0.00026 | — |
| DIVI, seed 42 | 75.162 | 75.20509 | +0.04309 | 2735.231 |
| KSIVI, seed 42 | 74.808 | 75.01473 | +0.20673 | 3571.378 |
| SIVI, seed 42 | 58.309 | 57.89116 | −0.41784 | 770.281 |
| UIVI, seed 42, authors' runner | 21.866 | 20.17755 | −1.68845 | 2804.133 |
| AISIVI, authors' runner on Colab CUDA | 74.687 | 74.74316 | +0.05616 | 1729.384 |

DIVI, SIVI, and UIVI each used 10,000 training steps. KSIVI used 100,000. Each used 100,000 model draws for the KDE. DIVI also used the 2,000-step score warmup, which took 295.019 seconds. The reported paper error bars are standard errors across seeds. The local runs give one estimate per completed method.

## Verdict

**The single-seed result supports the headline ELM and the ordering among all five full-budget variational runs. The full claim remains inconclusive.** DIVI leads KSIVI by 0.19036 ELM locally, compared with 0.354 in Table 2, and falls 0.11117 below the released SGLD reference. The released UIVI runner scored 20.17755 versus 21.866 in the paper. AISIVI scored 74.74316 on Colab CUDA. The five methods have the same seed-42 ELM ordering as Table 2. Across-seed estimates and isolated timings remain outstanding. The two drift definitions are a documented discrepancy between the paper and code. The short cross-target comparison does not establish the cubic posterior's full-budget result.

## Released AISIVI and UIVI runners

I use the authors' pinned AISIVI and UIVI implementations here. Both use the released posterior, seed 42, the shared KDE evaluator, and the released training YAML. The wrapper disables periodic plots, sample dumps and metrics, times training including AISIVI warmup, saves the final variational model and then runs ELM. Skipping interim evaluation can change the sequence of random draws consumed during training, so the seed is reproducible within this wrapper. The CPU environment is pinned in requirements-upstream-cpu.txt.

```powershell
uv pip install --target .deps --index-strategy unsafe-best-match -r requirements-upstream-cpu.txt
$env:PYTHONPATH=(Resolve-Path .deps).Path
$env:MPLBACKEND='Agg'
python -u run_upstream.py aisivi --steps 20 --warmup 20 --samples 1000
python -u run_upstream.py uivi --steps 20 --samples 1000
python -u run_upstream.py aisivi --steps 100 --samples 4000
python -u run_upstream.py uivi
python -u run_upstream.py aisivi
```

| CPU pilot | Warmup | Main steps | Model draws | ELM | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| AISIVI, four threads | 20 | 20 | 1,000 | −3138.33594 | 64.407 |
| AISIVI, eight threads | 5 | 8 | 500 | −10606.48047 | 23.858 |
| UIVI, four threads | 0 | 20 | 1,000 | −4358.80664 | 4.225 |
| AISIVI, published warmup | 2,000 | 100 | 4,000 | 60.56538 | 768.536 |
| AISIVI, Colab CUDA | 20 | 20 | 1,000 | ?2957.17529 | 4.947 |

Both pilots completed. The AISIVI pilots project roughly eight hours for its 10,000 main updates on this CPU, and the early ELMs do not test Table 2. The Colab notebook baselines_colab.ipynb uses the released full AISIVI settings, including its 2,000-step warmup, 16-layer RealNVP flow and 256 importance samples. It saves logs and ELM records to Drive. The notebook checks for CUDA and does not silently fall back to CPU.

The Colab notebook also supports UIVI and an optional sequence of DIVI, KSIVI, and SIVI reruns on the same GPU. Run those serially for a local timing comparison. The upstream runner defaults to 100,000 steps for KSIVI and 10,000 for the other methods. The historical local timings above came from overlapping CPU work.

For a fresh controlled comparison, open [the Table 2 campaign notebook](table2_colab.ipynb) in a Colab GPU runtime. Run the setup and seed-42 block first. Each method uses its released iteration and warmup budgets and a shared ELM evaluator. The notebook logs the GPU identity, environment, pinned revision and reference hash, then saves each result to a new Drive folder as soon as it finishes. The summary reports means, standard errors and paired DIVI gaps using completed five-method blocks. The extra cell runs seeds 43–51 to match the paper's count of ten independent runs. A new runtime starts a new campaign.

The UIVI pilot and all 10,000 updates of the full-budget CPU run reported zero HMC acceptance and zero movement from the initial mixing draws. The released sampler takes unconstrained leapfrog steps, then scores proposals under a uniform mixing prior supported on the 100-dimensional unit cube. Proposals outside that support have zero posterior density. The acceptance diagnostic gives a concrete check on whether the reverse sampler moves under the released settings. See [the full-run audit](logs/uivi-full-hmc-acceptance.log).

UIVI starts each reverse chain from the mixing draw that generated its path. Conditional on that path, the starting draw already has the reverse-conditional law. When the chain stays there, all five recorded reverse samples repeat the starting draw and supply no additional variance reduction. Acceptance alone cannot establish bias or predict the final ELM.

Holding the 20-step pilot checkpoint, 128 variational paths, and random seeds fixed, I also reran the reverse HMC sampler at three step sizes. Acceptance was 0% at the released 0.2 and at 0.02, and 13.20% at 0.005. Mean movement from the starting mixing draw was 0, 0, and 0.18873 respectively. This was a sampler-only diagnostic. The full UIVI run keeps the released 0.2 setting.

To replay the diagnostic, pass the pilot's saved `final_vi.pt` to `python -u run_upstream.py uivi --diagnose-hmc PATH_TO_FINAL_VI`. See [the replay log](logs/uivi-hmc-replay.log).

The Colab [full result](results/aisivi-code-42-2000-10000-100000-cuda.json) and [pilot result](results/aisivi-code-42-20-20-1000-cuda.json) report PyTorch 2.14.1+cu130. The supplied records contain no GPU model or console log. The full run includes 2,000 warmup steps, 10,000 main steps and the 100,000-draw ELM evaluation. Its training time cannot be compared directly to the CPU measurements.
