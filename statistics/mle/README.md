# Maximum Likelihood Estimation: From Probability to Curvature

A reproducible statistical learning study covering analytical estimation, binary classification, first- and second-order differentiation, and Monte Carlo validation. This is a foundational study, not a claim of novel or peer-reviewed research.

## Reproduce

From the repository root, using Python 3.11+:

```bash
python -m pip install -r requirements.txt
python statistics/mle/study.py
python -m unittest discover -s statistics/mle -v
```

NumPy is required; PyTorch is required to run the independent autograd test. All observations are synthetic; no downloads or GPU are needed.

## Four levels

| Level | Competency | Evidence |
|---|---|---|
| 1 | Mathematical understanding | Probability versus likelihood, worked examples |
| 2 | Mathematical derivation | Bernoulli, Gaussian, BCE, gradient, Hessian |
| 3 | Algorithm implementation | NumPy training and finite differences; PyTorch autograd test |
| 4 | Research and innovation | Monte Carlo study, limitations and proposed extensions |

- [Mathematical derivations](derivations.md)
- [Implementation](study.py) and [numerical tests](test_study.py)
- [Experiment data](results.json)
- **[Lecture 1 problem set: 12 classic problems across the four levels (English · 中文)](exercises/README.md)**

## Research question and protocol

Does the mean squared error of the Bernoulli MLE scale inversely with sample size, and do the analytical logistic derivatives agree with numerical differentiation?

For independent Bernoulli observations, the estimator is unbiased and its theoretical MSE is $p(1-p)/n$. Vary the true probability over 0.1, 0.5, 0.7 and sample size over 10, 100, 1,000, 10,000. For each setting generate 10,000 independent binomial counts with seed 42. Compare empirical bias, variance and MSE with theory; estimate Monte Carlo standard error from the squared errors. The binomial draw is exactly the distribution of the sum of independent Bernoulli variables.

## Measured results

| n | Empirical MSE (p=0.7) | Theory |
|---:|---:|---:|
| 10 | 0.021620 | 0.021000 |
| 100 | 0.00211622 | 0.00210000 |
| 1,000 | 0.000209222 | 0.000210000 |
| 10,000 | 0.0000212333 | 0.0000210000 |

All 12 measured MSE values fall within five estimated Monte Carlo standard errors of their theoretical values. This supports the expected $1/n$ relationship in the tested settings; it is not a proof beyond the independent Bernoulli model.

The nonseparable logistic example reduces average training NLL from 0.693147 to 0.650672, with final gradient norm approximately $6.58\times10^{-17}$ and Hessian eigenvalues approximately 0.070718, 0.220949, 0.250000. The full-rank augmented design includes an intercept. Repeated covariates with conflicting labels ensure a finite optimum; this avoids misleading convergence claims for separable data.

## Verification status

The recorded run used NumPy 2.3.5. Four tests passed (closed-form estimates, central finite differences at nonzero parameters, optimization/stability, Monte Carlo agreement). The independent PyTorch test is included but was skipped because PyTorch was unavailable in the execution environment. Re-run it with PyTorch installed before claiming autograd agreement. The tests compare the full gradient and Hessian at both zero and nonzero parameter vectors.

## Limitations and next research steps

The experiment assumes a correctly specified independent data-generating model and uses a small synthetic classification example. It does not measure generalization to real data or establish a new optimization method. Extend it by comparing MLE and Beta-prior MAP under small samples, varying feature correlation and inspecting Hessian condition numbers, and evaluating held-out NLL and Brier score under multiple seeds. Report uncertainty and negative results, and independently reproduce and explain each derivation before including the project in a graduate application.
