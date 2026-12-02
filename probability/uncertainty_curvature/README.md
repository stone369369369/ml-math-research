# Uncertainty-Aware Curvature-Adaptive Optimization for Transformer Models

This extension investigates estimation error in matrix-free Hessian diagnostics and a residual-and-probe-spread learning-rate cap. It compares the proposed heuristic with nominal Ritz capping, fixed SGD and AdamW on real MNIST and Fashion-MNIST images.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m probability.uncertainty_curvature.study --data-dir /path/to/data --download
python -m unittest discover -s tests -v
```

The download option retrieves public gzip IDX files from the linked official mirrors; files are cached in the supplied directory, not committed to Git. For an existing dataset cache, omit `--download`. The default is 120 optimization steps per run. `--steps` changes the experimental budget and overwrites generated results, so retain the reference run before experimenting.

| Study | Design |
|---|---|
| Probe count and depth | Exact 161-parameter Hessian; 1, 3, 8 probes; depths 4, 8, 16; 12 random repeats |
| Residual diagnostics | Actual Ritz-vector residual and empirical probe spread; exact-error and coverage comparison |
| Optimization | SGD, AdamW, nominal Ritz cap, residual/spread cap; three paired seeds per dataset |
| Real data | 28×28 MNIST and Fashion-MNIST; full official 10,000-image test sets |
| Theory | Residual theorem, stochastic trace error, local nonconvex descent conditions and counterexample |

- [Mathematical derivations](derivations.md)
- [English research report](report.md)
- [Implementation](study.py), [tests](../../tests/test_uncertainty_curvature.py)
- [Probe measurements](probe_raw.csv), [training measurements](training_raw.csv), [summary](summary.json)
- [Source dataset checksums](data_sha256.txt)

![Probe uncertainty](probe_uncertainty.svg)

![Training comparison](training.svg)

This is a pilot, not a proven new optimizer. Ritz residuals and probe spread are uncertainty diagnostics, not reliable universal upper confidence bounds on the largest Hessian eigenvalue.
