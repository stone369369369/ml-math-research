# Jacobian-Aware Normalizing Flows for Accurate and Efficient Variational Posterior Inference

**基于 Jacobian 变量代换的归一化流与高效变分后验推断研究**

Research portfolio | Variational inference, probabilistic machine learning, numerical optimization

**Research question.** Under limited optimization resources, when does a tractable invertible transformation provide a more accurate variational posterior than a Gaussian family, and when is its additional computational cost unjustified?

This is a reproducible, controlled research study of established normalizing-flow methods, not a claim to have invented RealNVP or a peer-reviewed paper. The theoretical analysis establishes the density correction and the expressivity/cost trade-off; the empirical analysis tests them on three known, normalized, two-dimensional distributions across three random seeds.

## Read the study

- [Research report (EN, with Chinese explanations)](research_report.md): all ten mathematical and research standards, derivations, proofs, worked examples, empirical interpretation, limitations, and references.
- [NumPy implementation](numpy_checks.py): analytic, finite-difference Jacobian, inverse transform, and density.
- [PyTorch experiment](experiment.py): exact log-determinant, inverse density, automatic differentiation verification, six variational families/configurations, three targets and three seeds.
- [Verification results](results/verification.json), [per-run/checkpoint metrics](results/metrics.csv), [aggregate statistics and environment](results/summary.json).

## Reproduce

From this directory, with Python 3.10+:

```bash
python -m pip install -r requirements.txt
python numpy_checks.py
python experiment.py
```

Default: CPU, one PyTorch thread, float64, 350 updates, 256 samples/update, 8,192 independent-of-training evaluation samples per seed, seeds 11/22/33. Running the experiment overwrites the result CSV/JSON and PNG figures. Timings depend on hardware. A quick smoke test can use `python experiment.py --steps 10 --eval-samples 256 --seeds 11`; it is not comparable with the committed benchmark.

## Results at a glance

![Posterior samples](figures/posterior_samples.png)

![Convergence against optimization steps](figures/convergence.png)

![Training cost and reverse KL](figures/cost_accuracy.png)

See the report and raw metrics for both reverse and forward KL; forward KL is a diagnostic for missing modes, not the optimized objective. Samples shown are from seed 11, not the best-performing seed. The cost plot is descriptive and is not a controlled equal-clock-time experiment.

## Scope

Completed: two-dimensional exact-density benchmarks, mathematical verification, three-seed training, and empirical accuracy–cost analysis. Proposed follow-up: amortized flow-VAE experiments, higher-dimensional Bayesian regression, equal-wall-clock comparisons, and Transformer uncertainty calibration. No unexecuted experiments are reported as results.
