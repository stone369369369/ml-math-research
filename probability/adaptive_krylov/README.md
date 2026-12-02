# Adaptive Krylov Budget and Curvature-Aware Line Search for Transformer Optimization

This study addresses the previous residual-cap experiment's conservative learning rates. Rather than treating uncertain Ritz values as certified spectral bounds, allocate a finite HVP budget adaptively and let same-minibatch Armijo backtracking accept or reject AdamW-direction steps.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m probability.adaptive_krylov.study --data-dir /path/to/data --download
python -m unittest discover -s tests -v
```

The data format and sources match the [previous study](../uncertainty_curvature/README.md). With existing data, omit `--download`. The default experiment runs 80 updates per method across five methods, two depths, two datasets and three paired seeds. `--steps` changes the budget and overwrites generated results. Metrics use the original official 10,000-image test sets.

| Study | Intervention |
|---|---|
| Exact-spectrum verification | Fixed-depth vs adaptive Krylov with same maximum HVP budget |
| Preconditioned curvature | Symmetric $P^{1/2}HP^{1/2}$ matrix-free operator |
| Optimization controls | AdamW at .003 and .012, line search only, fixed Krylov + line search, adaptive Krylov + line search |
| Depth | One vs three Transformer blocks, four heads per block |
| Computational cost | HVP count, line-search forward evaluations, wall-clock time and test metrics |

- [Mathematical derivations](derivations.md)
- [English report](report.md)
- [Implementation](study.py), [unit tests](../../tests/test_adaptive_krylov.py)
- [Raw budget measurements](budget_raw.csv), [training records](training_raw.csv), [summary](summary.json)

![Exact-Hessian budget comparison](exact_budget.svg)

![Training comparisons](comparison.svg)

This is an exploratory heuristic and ablation study, not a claim of a novel optimizer or an unconditional stochastic convergence theorem.
