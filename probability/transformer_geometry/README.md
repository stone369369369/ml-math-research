# Feature Redundancy, Predictive Calibration, and Hessian Spectra in Transformer Models

This study extends the [Bernoulli Naive Bayes experiments](../dependence/README.md) to a nonlinear attention model. It distinguishes redundant input tokens from redundant readout representations and the convex frozen-head Hessian from the generally indefinite end-to-end Hessian.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m probability.transformer_geometry.study
python -m unittest discover -s tests -v
```

The model is a small bidirectional Transformer classifier: one attention head, four-dimensional embeddings, position identities, residual connections, non-affine LayerNorm, a tanh feed-forward sublayer, mean pooling and a binary readout. There are 161 trainable parameters, permitting exact full-network Hessians. The dataset is synthetic and requires no downloads or GPU.

| Experiment | Intervention | Measurements |
|---|---|---|
| 1 | Uniform vs selective token repetition, frozen model | Attention mass/entropy, effective rank, accuracy, NLL, ECE |
| 2 | Additive repetition of frozen readout features | NLL, ECE, temperature vs normalized evidence |
| 3 | Compensated duplicated readout with identical predictions | Exact Hessian nullity, ridge eigenvalue shifts |
| 4 | Train baseline vs selective repetition | Matched validation learning curves and held-out performance |
| 5 | End-to-end Hessian before and after training | All 161 signed eigenvalues per run |

- [Mathematical derivations](derivations.md)
- [English research report](report.md)
- [Source](study.py), [tests](../../tests/test_transformer_geometry.py)
- [Raw metrics](raw.csv), [summary](summary.json), [full eigenvalues](spectra.json)

![Experimental comparison](comparison.svg)

![Full signed Hessian spectra](spectra.svg)

These are synthetic, controlled pilot observations; they are not a claim of a new Transformer architecture, nor evidence about causal LLMs at production scale.
