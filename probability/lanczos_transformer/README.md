# Hessian-Vector Products, Lanczos Spectral Estimation, and Training Dynamics in Multi-Head Transformers

This study extends the [exact small-model Hessian experiment](../transformer_geometry/README.md) to matrix-free curvature estimates on real handwritten digit images.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m probability.lanczos_transformer.study
python -m probability.lanczos_transformer.study --mean-pool
python -m unittest discover -s tests -v
```

The first command after installation runs the position-preserving readout study; `--mean-pool` reproduces the exploratory pooling failure. The data are bundled with scikit-learn (`load_digits`), and no GPU or network data download is needed.

- [Derivations and research hypotheses](derivations.md)
- [Report and replication scope](report.md)
- [Implementation](study.py), [tests](../../tests/test_lanczos_transformer.py)
- [Exact Hessian verification](exact_check.json), [raw measurements](raw.csv), [summary](summary.json), [SLQ quadrature nodes and weights](slq_nodes.json)
- [Mean-pooling exploratory results](pilot_mean/summary.json)

![Training dynamics](dynamics.svg)

![Smoothed SLQ spectral densities](density.svg)

The work reproduces the core matrix-free spectral estimation procedure of prior literature on new models and data. It does not reproduce the published ImageNet-scale experimental settings or claim a novel optimizer.
