# Adaptive Matrix-Free Bayesian Inference for Transformers via Joint Predictive Covariance Diagnostics

Research pilot extending [neural last-layer Laplace](../neural_laplace/README.md) to all parameters of a small Vision Transformer. Includes PyTorch exact HVP and GGN, real MNIST/Fashion-MNIST/CIFAR-10, a genuine incremental Krylov stopping rule, ELLA core-equation and Faller-Martin oracle baselines, and a shared dual diagnostic that addresses the observed CG overhead. [English manuscript](paper.md) · [Mathematical derivations](derivations.md) · [Code](study.py) · [Tests](test_study.py).

## Reproduce

Python 3.12, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, NumPy 2.5.4, SciPy 1.17.0. Install dependencies, then run from repository root:

```bash
python -m pip install -r statistics/transformer_bayes/requirements.txt
python -m unittest discover -s statistics/transformer_bayes -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python statistics/transformer_bayes/study.py --seeds 0 1 --train 1200 --test 256 --curvature 12 --epochs 15 --budget 96
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python statistics/transformer_bayes/study.py --seeds 0 1 --train 1200 --test 256 --curvature 12 --epochs 15 --budget 96 --diagnostic dual --tag dual
python statistics/transformer_bayes/analyze.py
```

The CPU-specific wheels can alternatively be installed from the official PyTorch CPU wheel index. The dataset loader downloads official torchvision archives. The CIFAR-10 archive used here was downloaded from a [mirror](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) and checked against torchvision's expected MD5 `c58f30108f718f92721af3b95e74349a`. No data are committed. CUDA users may pass `--device cuda`; CUDA allocated peak is logged for the Krylov loops, but no GPU was available in the recorded run.

## Actual experiment scope

Six dataset/seed configurations, two hidden attention heads and one Transformer block (12 hidden dimensions, 16 patches, 1,834 grayscale or 2,218 RGB parameters), all parameters included in linearized inference. Train on 1,200 randomly selected training samples for 15 epochs, test on 256 official held-out test samples. Curvature uses 12 training observations rescaled by 100. Two calibration and two stopping images are separately held out from training; 12 additional validation images are used for the Faller-Martin subspace. The 96-step study has 60 main method rows, plus 30 dual replay rows (including repeated baselines); 16 earlier 32-step pilot rows are retained. Four numerical tests pass, including actual Transformer automatic differentiation, GGN against dense factor, dual/CG checks, and both literature-linked core formulas.

## Key findings

| Dataset | Adaptive rank / budget | Held-out covariance error | CG adaptive build time | Dual adaptive build time |
|---|---:|---:|---:|---:|
| MNIST | 64 / 96 | 3.17% | 12.14 s | 0.92 s |
| Fashion-MNIST | 64 / 96 | 6.90% | 13.07 s | 0.91 s |
| CIFAR-10 | 64 / 96 | 6.51% | 9.33 s | 0.86 s |

These are two-seed means on a CPU pilot, not state-of-the-art benchmark scores. Both diagnostic methods stop at 64 steps for every configuration. The shared output-space diagnostic matches the explicit sketch reference within numerical precision and avoids thousands of separate CG products. It requires a small dense 120-by-120 kernel, so the demonstrated speedup is conditional on a small curvature sketch. The calibrated tail is nearly identical to prior-tail at rank 64; its added value is not demonstrated in this setting. Full sketched Laplace NLL is worse than MAP on all three datasets. See the manuscript for matched-rank baselines, limits and negative results.

![Comparison](comparison.svg)

## Results and reproducibility assets

- [Main raw results](results.csv) · [main Krylov traces](krylov.csv)
- [Dual replay raw results](results_dual.csv) · [dual Krylov traces](krylov_dual.csv)
- [Aggregated results](summary.csv)
- [Exploratory 32-step results](results_budget32.csv) · [32-step traces](krylov_budget32.csv). This earlier pilot used the first seed, 64 test samples and just two Faller validation images; its test scores are not directly comparable to the main study.

The work is an empirical, research-oriented pilot and a manuscript draft, not a peer-reviewed paper or certification of originality. Independently reproduce and explain the methods and results before using the work in a graduate application.
