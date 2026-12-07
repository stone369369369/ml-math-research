# Experiment 05 — Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

- [Detailed derivations](theory/detailed_derivation.md)
- [English research report](reports/research_report.md)
- [Executed aggregate metrics](results_summary.csv)

Run Python 3 with NumPy, SciPy and PyTorch: OPENBLAS_NUM_THREADS=1 python run.py. Generates 160 seed-level records in results.csv. The archived summary contains rounded means and sample standard deviations. In generated CSV query_validation_error and selected_rank refer to the query-tail candidate even in baseline rows. This is a synthetic last-layer pilot, not a full-network or real-image study; no claims of novelty or speed superiority.