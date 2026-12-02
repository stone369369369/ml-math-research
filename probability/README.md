# Probability to Learning Algorithms

**Diagnostic-driven trust-region extension:** [Trust-region model error, curvature scheduling and optimizer comparisons](diagnostic_trust/README.md).

**Adaptive Krylov extension:** [Adaptive Krylov Budget and Curvature-Aware Line Search](adaptive_krylov/README.md) — exact budget verification, preconditioned Hessians, stochastic Armijo and shallow/deep vision Transformers.

**Uncertainty-aware curvature study:** [Probe count, Ritz residuals and adaptive optimization on MNIST and Fashion-MNIST](uncertainty_curvature/README.md).

**Matrix-free spectral extension:** [HVP, Lanczos and multi-head Transformer training dynamics on handwritten digits](lanczos_transformer/README.md).

**Transformer extension:** [Feature Redundancy, Predictive Calibration, and Hessian Spectra in Transformer Models](transformer_geometry/README.md) — controlled token and readout duplication, attention diagnostics, temperature scaling and exact full-network Hessians.

**Extended study:** [Feature Dependence, Predictive Calibration, and Hessian Geometry in Bernoulli Naive Bayes](dependence/README.md) — five controlled experiments with 20 paired seeds, small-sample bias/variance, temperature scaling, learned evidence weights and Hessian spectra.

This study begins with probability distributions and ends with gradient-based learning. The emphasis is on being able to derive the objective and differentiate it by hand before using automatic differentiation. All experiments use locally generated data; no GPU or external dataset is required.

| Study | Mathematics | Controlled comparison |
|---|---|---|
| Bernoulli Naive Bayes | Conditional probability, Bayes rule, log likelihood | Duplicated vs independent evidence |
| Logistic regression | Bernoulli MLE, cross-entropy, gradient, Hessian | Unregularized vs ridge |
| Mini Transformer | Categorical likelihood, causal attention, softmax Jacobian, layer normalization | Causal attention vs disabled attention |
| Gaussian VAE | Gaussian density, Jensen inequality, ELBO, KL divergence | beta = 0.1 vs 1 |
| REINFORCE / PPO | Expectation, score function, importance ratios | One-pass REINFORCE, clipped and unclipped four-pass surrogates |

## Reproduce from repository root

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m probability.experiments
```

- [NumPy implementations](numpy_models.py): explicit derivatives for each trainable parameter.
- [PyTorch implementations](torch_models.py): independent tensor expressions and autograd.
- [Experiments](experiments.py): matching seeds, initialization and batches; both backends train independently using their own gradients.
- [Mathematical derivations](derivations.md): notation, equations, and gradient derivations.
- [Pilot report](report.md): measured results, assumptions, hypotheses and limitations.
- [Raw metrics](results/metrics.json), [backend consistency](results/backend_check.json), [figure](results/comparison.svg).
- [Tests](../tests/test_probability.py): numerical central differences, autograd parity, causal masking and Hessian correctness.

## Study questions

1. Why can duplicated evidence leave classification accuracy unchanged but worsen log loss?
2. Derive the gradient and Hessian without using a library. Explain why ridge regularization raises the smallest Hessian eigenvalue at fixed parameters.
3. Derive the softmax Jacobian and the layer normalization derivative; explain why causal masking prevents future-token leakage.
4. Derive the Gaussian KL in closed form, and explain what changes if the decoder variance is learned.
5. Derive the score-function identity and explain when likelihood ratios are needed. Why does clipping not guarantee a bound on KL?

These are controlled pilot studies, not claims of novel research. Repeat them independently, investigate discrepancies, and extend the hypotheses before presenting research conclusions.
