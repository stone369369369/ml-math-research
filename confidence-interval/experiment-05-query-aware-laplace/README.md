# Experiment 05 — Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

## Research objective

Study whether a validation-query-fitted scalar posterior covariance tail reduces latent-logit variance approximation error at a fixed spectral rank. The pilot uses frozen synthetic-sequence Transformer encoders and Bayesian logistic heads.

## Research files

| File | Purpose |
|---|---|
| [Mathematical derivations](theory/detailed_derivation.md) | Ten mathematical perspectives, proofs, intermediate calculations, examples, NumPy/PyTorch snippets |
| [Research report](reports/research_report.md) | English academic manuscript with hypotheses, methodology, results, descriptive statistics and discussion |
| [results_summary.csv](results_summary.csv) | Preserved fixed-rank means and sample SDs across five seeds |
| [run.py](run.py) | Reproducible Transformer and matrix-free benchmark |
| [requirements.txt](requirements.txt) | Python dependencies |

## Principal findings

| Method / rank | ID mean relative variance error | Shift mean relative variance error |
|---|---:|---:|
| PriorTail / 4 | 390.7743% | 291.7979% |
| TraceTail / 4 | 335.0143% | 260.3072% |
| QueryTail / 4 | 18.4029% | 13.4105% |
| QueryTail / 16 | 0.4488% | 0.4997% |

Five seeds; 33 Bayesian parameters. The error is relative to the dense Laplace latent variance, not classification error. CG setup requires additional curvature products. No claim of general speed superiority.

## Reproduction

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python run.py
```

The script generates results.csv with 160 seed-level rows. In generated CSV, query_validation_error and selected_rank refer to the query-tail candidate even in baseline rows. The existing results_summary.csv contains rounded means and between-seed sample SDs, expressed as fractions. This revision preserves source and data and does not rerun the benchmark. New educational verification snippets are not executed. Full-network inference, real-image datasets and calibration remain future work.

## Research integrity

Mathematical examples are separate from measured results. The report explicitly distinguishes theoretical guarantees, descriptive evidence and proposed extensions. No claim of novelty or peer review.
