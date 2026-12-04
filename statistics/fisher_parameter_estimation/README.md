# Adaptive Matrix-Free Parameter Estimation for Transformers via Joint Fisher Information and Predictive Uncertainty Diagnostics

An executed CPU research pilot connecting [MLE](../mle/README.md), [MAP](../map_estimation/README.md), Fisher geometry, observed Hessian spectra, inexact second-order optimization and [Transformer Bayesian inference](../transformer_bayes/README.md). All 189 parameters of a small two-head attention model are included. This study extends the earlier posterior-inference work to the optimization stage rather than claiming a new posterior approximation.

[English manuscript](paper.md) | [Mathematical derivations](derivations.md) | [Implementation](study.py) | [Tests](test_study.py) | [Raw results (gzip CSV)](results.csv.gz)

## Reproduce
From this directory, using Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu (the recorded environment):
```bash
python -m pip install -r requirements.txt
python -m unittest -v test_study
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python study.py --seeds 0 1 2 --epochs 16
python analyze.py results.csv
# Alternatively summarize the archived measured results without retraining:
python analyze.py results.csv.gz
```
CPU is sufficient. For other supported Python/PyTorch platforms, versions and runtimes may differ. No external dataset is downloaded.

## Measured findings
- 3 independent seeds, 5 optimization methods, 5 predictive variants, 2 test distributions; 150 rows. Each seed uses 96 training samples, 4 disjoint unlabeled query inputs and 32 test samples per distribution.
- Joint training averages 131.67 Fisher products vs 68.33 for residual-only (92.7% more), without a consistent NLL advantage. All 16 updates were accepted for each optimizer/seed.
- Certified inference averages 259.8 products per 64 queries, saving 11.7% vs fixed-4 and 27.0% vs fixed-8, with mean relative variance error 9.636e-6 against dense regularized Fisher solves. All 960 certified queries met the final bound criterion.
- Observed Hessian minimum Ritz value is negative in 10/15 trained model configurations. The regularized model Fisher is SPD by construction.
- All five numerical unit tests passed. [Test record](test_record.md).

![Measured operation counts](comparison.svg)

This is an exploratory synthetic pilot with finite-iteration MAP candidates, not a converged or exact Bayesian Transformer, not a full reproduction of the cited papers, and not evidence of state-of-the-art performance. The joint training result is negative; the posterior solver result is promising only in this setting. Independently rerun and explain the study, and do not infer originality from the title.

## Data schema
Each result row records seed, optimizer, posterior method and test split. Training metrics repeat across posterior/split rows. Inference product counts are totals for both test splits (64 queries) and repeat on the two split rows. Deduplicate by seed+optimizer for training metrics and seed+optimizer+posterior for inference counts; average split-specific metrics separately. Dense reference computation and Adam do not use Fisher products, but zero product counts are not zero computation. CPU timings exclude posterior evaluation and are not equal-work comparisons.

## Next steps
Use the stronger Galerkin bound derived in the manuscript, share Krylov work across right-hand sides, compare at matched measured cost, add larger real-data classification tasks and independent seeds, and report uncertainty intervals. Full multi-dataset replication and novelty assessment remain future work.
