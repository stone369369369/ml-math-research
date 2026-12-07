# Experiment 04 — Curvature-Based Bayesian Inference and Laplace Approximation in Neural Networks

[Detailed derivations](theory/detailed_derivation.md) | [English research report](reports/research_report.md) | [Executed seed-level metrics](results.csv)

Run from this directory:
```sh
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python run.py
python plot.py
```
Executed CPU pilot on synthetic sequences, three seeds, MLP and Transformer encoders. Exact Hessian and HVP checks passed. Bayesian inference is conditional on frozen features and restricted to a 17-parameter head. Low-rank uses dense eigendecomposition, not a scalability benchmark. Archived CSV is rounded to seven significant digits and excludes condition number and MAP gradient diagnostic columns; run.py regenerates full precision and both diagnostics. Plot script supplied but not executed. No claim of novel or peer-reviewed research.
