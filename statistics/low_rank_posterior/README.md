# Scalable Bayesian Uncertainty Estimation via Low-Rank Hessian Approximations

A reproducible research extension of the [posterior uncertainty study](../posterior_uncertainty/README.md). The proposed pilot compares truncation-based Laplace approximations and a CG-calibrated scalar covariance tail. It investigates a specific research hypothesis, not a claim of novelty or demonstrated deep-network scaling.

## Reproduce

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python statistics/low_rank_posterior/study.py
python -m unittest discover -s statistics/low_rank_posterior -v
python statistics/low_rank_posterior/plot.py
```

NumPy, SciPy and Matplotlib are required. The study generates the full per-dataset `raw.csv` and published `summary.csv`. [Derivations](derivations.md) · [Study](study.py) · [Tests](test_study.py) · [Results](summary.csv).

## Hypotheses and protocol

1. Leading curvature modes preserve more directional uncertainty than diagonal approximations in spiked feature distributions, but prior-only residual covariance can strongly overestimate variance in diffuse spectra.
2. Estimating a scalar residual covariance from a small set of unlabeled CG variance queries can reduce held-out query error without storing a dense Hessian.
3. Separately validated representation rank may dramatically reduce storage, but calibration overhead can outweigh runtime benefits for a small query batch.

Fit Bayesian logistic MAP (proper isotropic Gaussian prior, precision 2) by L-BFGS, sharing weights across every covariance approximation. Synthetic features have either a diffuse standard normal spectrum or eight spiked, randomly rotated directions plus isotropic noise. Teacher weights are random with variance 1/d. For d=128 and 512, train on 256 observations and test on 256 independent observations, six seeds per setting; dense Cholesky gives the Gaussian Laplace reference. For d=2048, n=512, three seeds per structure, use preconditioned CG reference (rtol=1e-9) on 24 held-out queries, without constructing a dense Hessian. Separate 12 calibration and 12 rank-selection inputs have no labels. Lanczos (SciPy ARPACK eigsh, tolerance 1e-8) computes the top 32 likelihood curvature eigenpairs by HVP; candidate ranks 4,8,16,32 reuse that basis. Compare diagonal precision, prior-tail low rank, diagonal-residual low rank, and calibrated covariance tail. Select smallest rank whose held-out validation variance error is <=10%; fall back to rank 32 and flag failure. No test outcomes tune rank or tail.

All 510 method evaluations across 30 datasets completed; five tests passed (HVP/CG, Woodbury, full-rank recovery and exact-spectrum upper bound, predictive moment sanity, calibrated-tail recovery on isotropic residual). Environment: NumPy 2.3.5, SciPy 1.17.0, single-threaded CPU BLAS. Full/CG are Gaussian Laplace references, not exact Bayesian posterior references.

## Results

### Held-out latent variance relative absolute error

| d | Structure | Diagonal | Prior-tail k=32 | Diagonal residual k=32 | Calibrated adaptive | Mean selected k |
|---:|---|---:|---:|---:|---:|---:|
| 128 | Spiked | 45.87% | 63.63% | 3.24% | 3.91% | 8 |
| 128 | Diffuse | 56.21% | 396.90% | 23.76% | 9.78% | 8.67 |
| 512 | Spiked | 58.41% | 28.08% | 17.44% | 2.11% | 8 |
| 512 | Diffuse | 58.53% | 46.29% | 46.62% | 3.24% | 4 |
| 2048 | Spiked | 60.92% | 17.71% | 25.48% | 0.85% | 8 |
| 2048 | Diffuse | 50.87% | 23.30% | 46.48% | 0.94% | 4 |

The calibrated policy met its validation threshold on all 30 datasets. Its average held-out error varies; these averages do not guarantee every query or unseen distribution meets the threshold. The prior-tail failure in d=128 diffuse illustrates that low-rank precision truncation may substantially overestimate uncertainty. The diagonal baseline can underestimate uncertainty because inverse diagonal precision is not the diagonal inverse.

### Resource tradeoff, d=512 (spiked)

| Method | Compact covariance representation | Mean CPU setup/query time | Mean HVP count |
|---|---:|---:|---:|
| Dense Cholesky | 2,097,152 bytes | 0.0177 s | 0 |
| Diagonal | 4,096 bytes | 0.0001 s | 0 |
| Prior-tail rank 32 | 143,360 bytes | 0.0136 s | 128.8 |
| Calibrated adaptive | 32,840 bytes | 0.1468 s | 2349.8 |

Adaptive calibrated representation is about 64x smaller than dense Cholesky but slower for this query batch. At d=2048 spiked, selected rank 8 stores 131,144 bytes, versus a hypothetical dense 33,554,432-byte factor (about 256x compact representation reduction); it is NOT a measured peak RAM/VRAM reduction. The matrix-free calibrated policy takes about 1.27 s including diagnostics, versus 1.19 s for the 24-query CG reference. This negative timing result is important: query amortization, not just rank, determines practical benefit. Timings include the maximum-rank Lanczos basis and query work; adaptive includes all candidate queries and selection CG, calibrated includes calibration CG. Fixed-rank rows charge the same shared maximum-rank basis, so they are not independent rank-specific build benchmarks. Curvature diagonal setup, MAP fitting, data generation and predictive quadrature are excluded. HVP counts exclude dense matrix construction and are not a cross-method FLOP comparison.

### Predictive fidelity versus test risk

For d=512 diffuse, full-reference NLL is 0.6926; adaptive calibrated NLL is 0.6925 with mean absolute predicted probability difference 0.0016. For d=128 diffuse, prior-tail rank 32 NLL is 0.6906 versus full-reference 0.8393, despite nearly 397% latent variance error. A spuriously diffuse posterior can shrink predictions toward 0.5 and improve held-out scores without representing the reference covariance accurately. ECE uses ten equal-count bins; stress-set ECE is particularly noisy at only 24 examples. Brier, epistemic MAE and signed variance errors are in the summary.

![Variance error across ranks](comparison.svg)

## Limitations and future research

The scalar tail fits the query distribution and cannot represent anisotropic discarded covariance. Synthetic Gaussian inputs, small seed counts and the shared isotropic prior limit generalization. The leading basis is fully computed before choosing rank; the current policy saves representation storage, NOT Lanczos setup work. CG diagnostics increase compute; future work should measure amortization break-even across query counts, use iterative stopping on Ritz residuals and held-out CG probes, compare trace estimators and blockwise tails, and test out-of-distribution inputs. The logistic d=2048 experiment is a matrix-free scaling pilot, not a Transformer result. For neural networks, implement HVPs via autodiff and investigate PSD generalized Gauss-Newton or Fisher approximations, last-layer and low-rank parameter subsets, calibration and actual peak-memory profiling. Establish novelty against literature before claiming an original method; independently reproduce and extend the study for graduate applications.
