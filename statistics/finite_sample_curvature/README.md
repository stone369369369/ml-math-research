# Finite-Sample Coverage and Curvature-Based Uncertainty Estimation in Machine Learning

## Abstract

This reproducible pilot investigates whether local curvature delivers reliable uncertainty and whether curvature-scaled steps improve training stability. It combines exact binomial calculations with 72 independently seeded synthetic experiments on logistic regression, a two-hidden-unit Bayesian neural network (local Laplace approximation), and a five-parameter Transformer-style attention model. Results show substantial Wald undercoverage near boundaries, condition-dependent covariance approximation errors, and a trade-off between local curvature stabilization and computational cost. No claim of publication-level novelty or large-model generalization is made.

## Reproduce

```bash
python -m pip install numpy scipy
python study.py
# Optional independent differentiation check:
python -m pip install torch
python torch_check.py
```

- [Detailed mathematical derivations](DERIVATIONS.md)
- [Executable experiment](study.py)
- [Optional PyTorch verification](torch_check.py)
- [Exact coverage and derivative results](coverage.json)
- Raw trials: [logistic](logistic.json), [BNN](bnn.json), [attention](transformer.json).

The executable regenerates a combined `results.json`. The archived trial files retain each seed, model spectrum, calibration metrics, parameter SDs, coverage, and 26-point optimization traces. NumPy/SciPy execution finished successfully; analytic logistic derivatives matched central differences with maximum gradient error 1.12e-10 and Hessian error 4.50e-7. PyTorch was not installed in the execution environment, so the optional autograd check is supplied but not claimed as executed.

## Hypotheses and protocol

H1: Wilson improves boundary coverage relative to Wald. H2: discarding Hessian correlations or adding damping alters the probability-interval width and coverage. H3: curvature-adaptive gradient descent reduces objective increases relative to a fixed step. H4: validation-only temperature scaling improves held-out calibration. These are exploratory hypotheses, not preregistered tests.

Exact binomial coverage is computed for five sample sizes (10, 30, 100, 500, 1000) and six probabilities (.01, .05, .1, .5, .9, .99). For each model and n=40 or 200, use 12 independent random seeds, 200 validation and 400 test observations, and data from the corresponding known probability model. Fit BFGS on total negative log likelihood (logistic) or Gaussian-prior MAP (neural models, prior precision 1). Approximate full Hessians by finite differences; accept local Laplace only when the minimum eigendirection exceeds 1e-6 and gradient norm is below 1e-3. Draw 600 posterior samples per method with common random numbers. Compare full inverse, precision diagonal, and damping=1. Identical training initializations and step budgets compare fixed GD and curvature GD. All 72 trials passed the curvature/stationarity gate. Synthetic data only; the attention block is not a full encoder.

## Findings

For n=10 and p=.01, exact 95% nominal Wald coverage is 9.55%, versus 90.44% for Wilson. Wilson remains below nominal at this grid point. Expected widths are .0361 and .2882 respectively; greater coverage is not free.

Mean coverage of the true latent probability across 12 independent trials (not coverage of future class labels):

| Model | n | Full | Damped | Diagonal | Full width | Median Hessian condition |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 40 | .9510 | .8502 | .8740 | .4336 | 3.18 |
| Logistic | 200 | .9025 | .8906 | .8698 | .1918 | 2.19 |
| BNN | 40 | 1.0000 | .9969 | .9983 | .6495 | 30.23 |
| BNN | 200 | .9965 | .9879 | .9869 | .4221 | 65.21 |
| Attention | 40 | .9827 | .9727 | .9890 | .4132 | 15.69 |
| Attention | 200 | .9650 | .9665 | .9825 | .2463 | 44.54 |

The full logistic approximation is not consistently calibrated even though its curvature is well-conditioned. BNN coverage approaches one with wide intervals; this is conservative, not automatically desirable. Damping and diagonal approximation affect coverage differently across models; there is no uniform improvement. Logistic marginal parameter coverage (intercept, first slope, second slope) is (12/12, 11/12, 11/12) at n=40 and (10/12, 12/12, 11/12) at n=200. Neural weights are not identifiable in the same sense, so only local SDs and function-space coverage are reported.

| Model | n | Point NLL | Full predictive NLL | Temp-scaled NLL | Point ECE | Scaled ECE | Fixed GD increases | Curvature GD increases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | 40 | .6157 | .5907 | .5707 | .0959 | .0718 | 0 | 0 |
| Logistic | 200 | .5501 | .5497 | .5481 | .0649 | .0628 | 0 | 0 |
| BNN | 40 | .5984 | .6012 | .5942 | .0724 | .0681 | 23 | 0 |
| BNN | 200 | .5756 | .5771 | .5746 | .0595 | .0567 | 0 | 0 |
| Attention | 40 | .5671 | .5750 | .5645 | .0777 | .0755 | 0 | 0 |
| Attention | 200 | .5496 | .5531 | .5491 | .0702 | .0668 | 0 | 0 |

Temperature scaling improved mean held-out NLL and ECE in all six settings. Posterior averaging did not uniformly improve NLL. Curvature GD eliminated 23 objective increases in the n=40 BNN setting, but its n=200 BNN mean final objective was 113.755 versus 113.561 for fixed GD. This is a negative result against uniform optimization superiority. Curvature calculations are more expensive; compare wall-clock or Hessian-vector-product budgets before claiming efficiency.

## Limitations and next experiments

Only 12 independent fits per setting; the 400 test points within each fit share its estimated parameters and cannot be treated as independent replicates for significance tests. The next study should use at least 100 seeds and bootstrap **trial-level** paired differences, report confidence intervals on those differences, sweep prior strength and damping, and test full Transformer encoders on independent real datasets. Validate neural posterior fidelity against MCMC on the tiny models before scaling to matrix-free HVP/Lanczos. Add a line-search control and compare at equal wall-clock cost. None of those proposed extensions were run here.

## References

- Brown, Cai & DasGupta (2001), *Interval Estimation for a Binomial Proportion*, https://doi.org/10.1214/ss/1009213286.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, https://proceedings.mlr.press/v70/guo17a.html.


## Bernoulli confidence interval benchmark

[Comparative analysis of Fisher information, Hessian geometry and bootstrap resampling](confidence_interval_benchmark/README.md): 30 scenarios, 10,000 repetitions each, exact binomial coverage, detailed mathematical derivations and numerical tests.


## Next research stages

[Seven-stage roadmap: multivariate logistic regression to Transformer uncertainty](RESEARCH_ROADMAP.md).
