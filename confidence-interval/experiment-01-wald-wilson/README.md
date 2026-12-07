# Experiment 01: Wald versus Wilson confidence intervals
2026-12-07. A reproducible finite-sample Bernoulli coverage study.

- [Detailed mathematical derivation](theory/detailed_derivation.md)
- [Research report](reports/research_report.md)
- [Observed numerical results](results/coverage_results.csv)

From this directory run `pip install -r ../requirements.txt`, then `python run_experiment.py > results/coverage_results.csv` and `python plot_results.py`. Run `python -m pytest tests` for the supplied tests. Exact enumeration and simulation were executed on 12 configurations; the packaged tests and plot script have not been executed. The comparison is a classical statistical replication, not a claim of novel methodology.
