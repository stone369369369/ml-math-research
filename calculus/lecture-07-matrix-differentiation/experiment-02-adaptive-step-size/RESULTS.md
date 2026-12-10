# Measured experimental results

CPU run: 8 independent draws, NumPy 2.3.5, PyTorch 2.10.0+cpu, seed 42. The reference is analytic FP64 for the exponential matrix and FP64 automatic differentiation for attention. All values are measured, not hypothetical.

| Model | Precision | Fixed h=1e-4 median | Adaptive median | Richardson median |
|---|---|---:|---:|---:|
| Matrix exp | FP64 | 2.50703e-11 | 2.52218e-12 | 1.23982e-12 |
| Matrix exp | FP32 | 1.72351e-4 | 1.51367e-6 | 9.78439e-7 |
| Attention | FP64 | 1.97750e-10 | 2.76273e-12 | 7.85876e-12 |
| Attention | FP32 | 1.45268e-4 | 3.03832e-6 | 1.70096e-6 |
| Attention | BF16 autocast | 6.11923e-2 | 9.14707e-3 | 1.12518e-2 |

Worst absolute errors across the eight draws:

| Model | Precision | Fixed | Adaptive | Richardson |
|---|---|---:|---:|---:|
| Matrix exp | FP64 | 5.21658e-11 | 4.38521e-12 | 2.49462e-12 |
| Matrix exp | FP32 | 7.48391e-4 | 4.27363e-6 | 2.82890e-6 |
| Attention | FP64 | 6.55225e-10 | 2.01774e-11 | 1.54088e-11 |
| Attention | FP32 | 7.45819e-4 | 1.42820e-5 | 9.36637e-6 |
| Attention | BF16 autocast | 5.46107e-1 | 7.15250e-2 | 7.50467e-2 |

## Automatic differentiation and curvature

- Maximum absolute elementwise analytic-gradient vs PyTorch discrepancy: 3.469446951953614e-18.
- Maximum analytic HVP vs PyTorch HVP Euclidean discrepancy: 0.0 (observed equality at this precision, not a general exactness claim).
- Attention HVP central-gradient difference at h=1e-4 vs autodiff HVP: median Euclidean error 1.1075623747415646e-9; maximum 1.1445826437704657e-7.

## Interpretation

The adaptive method improves the median relative to the common fixed baseline in all five settings. For matrix FP32 the median improvement is approximately 114-fold; attention FP32 improves about 48-fold. Richardson further improves matrix FP32 and attention FP32, but raises the median error in FP64 attention and mixed BF16 attention relative to adaptive central differences. Higher formal order does not guarantee lower finite-precision error. The BF16 autocast objective introduces quantization and discrepancies from the FP64 reference, so these errors are not pure derivative truncation errors.

These results concern numerical checking, not optimization convergence or actual Transformer training. The adaptive grid costs 34 forward evaluations per direction vs two for a standalone fixed step. A budget-matched comparison and dtype-optimized fixed baselines are necessary next steps.

## Visualization and reproducibility

Run python study.py to regenerate results.json (including every trial and selected step) and error_curves.svg (log-log step/error curves for the first draw). The plotted zero-error floor is 1e-18 for visualization only.
