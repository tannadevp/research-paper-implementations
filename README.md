# Reseach Paper Implementations

I reproduce selected figures and tables from machine learning papers to see which findings hold up and which depend on implementation choices. Each project includes a browser report, code, saved results, and instructions for rerunning the experiments.

## Experiments

| Project | Paper | Report |
| --- | --- | --- |
| [Curvature-Adaptive FTPL](./FTPL%20for%20Online%20Optimization/) | [Figure 1](https://arxiv.org/abs/2606.02948) | [Explore regret curves](https://tannadevp.github.io/research-paper-implementations/FTPL%20for%20Online%20Optimization/) |
| [Bidirectional Compression](./Bidirectional%20Compression/) | [Figure 5](https://arxiv.org/abs/2605.07795v2) | [Compare optimizers](https://tannadevp.github.io/research-paper-implementations/Bidirectional%20Compression/) |
| [Denoising Implicit Variational Inference](./DIVI/) | [Table 2](https://arxiv.org/abs/2610.24509) | [Review the benchmark](https://tannadevp.github.io/research-paper-implementations/DIVI/) |

## What I found

**FTPL.**  
With all losses strongly convex, fixed-scale FTPL reached 254.36 regret after 3,000 rounds, close to the paper’s approximate 255. AdaFTPL reached 7.61 versus roughly 65 in the figure. The adaptive curve was flatter, but its endpoint depended on a noise floor the paper leaves unspecified.

**Bidirectional Compression.**  
In the low-noise simulation with 50, 100, and 300 workers, both compressed methods outperformed synchronous SGD. At equal simulated time, SGD’s mean objective gap was at least 58 times as large in the calibrated runs. The exact convergence times differed from the paper.

**DIVI.**  
On the 100-dimensional conditioned diffusion benchmark, seed 42 reproduced the ranking of all five variational methods, with DIVI first. Confirming the full claim requires more seeds and isolated timing runs.

## License

[MIT](./LICENSE)

