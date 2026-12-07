# Lecture 05 — Confidence Intervals
Date: 2026-12-07

## Finite-Sample Coverage and Curvature-Based Uncertainty Estimation in Machine Learning
Research question: when do nominal 95% intervals actually attain 95% repeated-sampling coverage?

Four levels: definitions and examples; mathematical derivations; NumPy implementation and PyTorch verification; reproducible experiments and research hypotheses.

Run from this directory:
```sh
pip install -r requirements.txt
python -m pytest tests
python -m experiments.coverage_experiment
python -m experiments.sample_size_experiment
python -m experiments.feature_correlation
python -m experiments.ablation_study
```
See theory/ for derivations and reports/research_protocol.md for hypotheses and limitations. This is an initial research scaffold; experiments and tests have not yet been executed. No empirical conclusions are claimed.
