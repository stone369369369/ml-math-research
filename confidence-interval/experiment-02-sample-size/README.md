# Experiment 02 — Sample Size and Finite-Sample Coverage Analysis

Classical statistical replication and graduate research preparation, following Experiment 01.

- [Detailed mathematics](theory/detailed_derivation.md)
- [Research report](reports/research_report.md)
- [Actual numerical results](results/coverage.csv)

Run from this directory:
```sh
pip install numpy matplotlib torch
python run_experiment.py > results/reproduced.csv
python torch_verify.py
python plot_results.py
```
The archived table was computed by exact binomial summation and inverse-CDF Monte Carlo using 20,000 replicates per setting, seed 20261207 and a 32-bit LCG. The Python implementation mirrors that design; floating-point rounding may differ. The Python scripts, PyTorch checks and plots have not been executed in this delivery. Logistic and Transformer extensions are theoretical/proposed, not measured outcomes.
