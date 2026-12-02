# Diagnostic-Driven Curvature Scheduling and Trust-Region Optimization for Transformers

This experiment treats estimated extreme Hessian eigenvalues as diagnostics, not hard learning-rate limits. It evaluates a directional trust-region method that adapts the frequency of curvature measurements from observed Taylor-model error, and compares it with AdamW and compact matrix-preconditioned baselines.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m probability.diagnostic_trust.study --data-dir /path/to/data --download
python -m unittest discover -s tests -v
```

Use `--workers 6` for parallel runs (resource-dependent; timing is then subject to contention), `--epochs 1` for the reference full pass through the 54,000-image training split, `--depth 4`, and `--batch-size 256`. Existing data caches need no download. Higher epoch counts are supported but are distinct experimental budgets.

| Study | Intervention |
|---|---|
| Trust region | Directional quadratic step and actual/predicted reduction ratio |
| Taylor error | Exact current-batch directional HVP at diagnostic checkpoints, stale directional proxy between checkpoints |
| Diagnostic scheduling | Fixed 20-update interval vs error-triggered intervals 5–40 |
| Preconditioning | AdamW .003/.012, Armijo-only, matrix Shampoo-style graft, token-factor K-FAC-style graft |
| Full-epoch training | Four blocks, four heads per block, MNIST and Fashion-MNIST |

- [Mathematical derivations](derivations.md)
- [Research report](report.md)
- [Implementation](study.py), [tests](../../tests/test_diagnostic_trust.py)
- [Raw measurements](raw.csv), [summary](summary.json)

![Optimizer comparison](comparison.svg)

![Taylor diagnostics](diagnostics.svg)

The matrix baselines reproduce the specified factor operations with norm grafting and simplified damping; they are not full reproductions of the original Shampoo/K-FAC optimizer configurations. The trust method is a restricted one-dimensional, stochastic trust-region heuristic, not a full-dimensional globally convergent trust-region solver.
