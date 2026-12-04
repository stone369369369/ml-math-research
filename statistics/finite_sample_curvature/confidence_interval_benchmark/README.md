# Comparative Analysis of Confidence Interval Estimation through Fisher Information, Hessian Geometry and Bootstrap Resampling

## Abstract

This reproducible finite-sample study compares 95% intervals for a Bernoulli probability across five sample sizes and six true probabilities. It combines 300,000 independent outer trials, 300 million inner bootstrap draws, and exact binomial enumeration. The observed-Hessian interval in probability coordinates is algebraically identical to Wald; the logit-coordinate version is included as a sensitivity analysis. Wilson offers the best grid-average coverage and worst-case coverage among the tested rules, although it is not uniformly nominal. This is a benchmark of established estimators, not a claim of a novel estimator.

## Research questions and protocol

1. Does local inverse-Fisher or inverse-Hessian uncertainty retain nominal coverage in finite samples? Hypothesis: undercoverage occurs near rare-event boundaries.
2. Does score inversion improve coverage at the cost of wider intervals? Hypothesis: Wilson reduces boundary failure.
3. Does percentile resampling solve missing-support failure? Hypothesis: no, even with infinitely many resamples.
4. Does nonlinear reparameterization change curvature intervals? Hypothesis: finite-sample intervals differ although their first-order asymptotics agree.

Fixed seed 20261204; n = 10, 30, 100, 500, 1000; p = .01, .05, .1, .5, .9, .99; R = 10,000 per cell; B = 1,000 independently per outer replicate. All methods share the same outer samples. Intervals are closed and bounded in [0,1]. Bootstrap quantiles use the inverse empirical CDF, with an exact conditional-binomial reference to separate finite-B variation from finite-n behavior. The logit-Hessian boundary convention is degenerate; it is not a regular finite logit MLE. Exact enumeration is only applied to deterministic rules. Coverage Monte Carlo SE is included in the CSV.

See [derivations](DERIVATIONS.md), [code](study.py), [tests](test_study.py), and [all 180 results](results.csv).

## Results

| Method | Mean coverage | Worst cell coverage | Mean width |
|---|---:|---:|---:|
| Wald | 0.759497 | 0.0930 | 0.105127 |
| Wilson | 0.946650 | 0.9011 | 0.147062 |
| Bootstrap, B=1000 | 0.786440 | 0.0932 | 0.106433 |
| Bootstrap, exact conditional quantiles | 0.787990 | 0.0932 | 0.107116 |
| Hessian, probability coordinates | 0.759497 | 0.0930 | 0.105127 |
| Hessian, logit coordinates | 0.769140 | 0.0000 | 0.118617 |

These are unweighted summaries of the 30 specified grid cells, not performance under a distribution of real-world probabilities. Maximum absolute Monte Carlo versus exact coverage discrepancy across deterministic cells was 0.008194, consistent with inspecting many correlated cells rather than a single confidence statement.

At n=10, p=.01 the exact probability of observing all failures or all successes is 0.904382. Exact coverage is 0.095504 for Wald/Hessian, 0.095616 for ideal percentile bootstrap and 0.904382 for Wilson. The logit Hessian variant has zero exact coverage here: even its interval for the smallest interior estimate misses .01. The Monte Carlo results reproduce this rare-event failure. Wilson is far better in this cell but still falls short of .95. At n=1000, p=.01, exact coverage rises to .926955 for Wald, .963536 for Wilson, .964409 for ideal bootstrap, and .963536 for logit Hessian. Larger n improves support but does not guarantee exact 95% coverage because of discretization.

## Discussion and limitations

The key algebraic finding is equality of probability-coordinate Hessian and Wald; reporting them as independent evidence would double-count the same estimator. The apparent precision of short Wald/bootstrap intervals is misleading when they collapse. More bootstrap draws cannot recover outcomes absent from the empirical distribution. Wilson trades additional width for much better finite-sample behavior. The logit transformation does not automatically fix separation or boundary degeneracy. Exact enumeration avoids overinterpreting simulation noise and highlights discreteness. These results agree qualitatively with the known coverage issues discussed by Brown, Cai and DasGupta.

Limitations: independent, correctly specified binary observations only; a sparse parameter grid; no simultaneous inference; one random seed; no covariate-dependent logistic model or neural-network experiment. The result does not establish uniform superiority or neural-network uncertainty calibration. Future research can compare likelihood-ratio intervals, exact Clopper–Pearson and Jeffreys methods, then extend to regularized multivariate logistic regression using Hessian spectra and sandwich covariance. Such extensions need new experiments rather than extrapolating from this benchmark.

## Reproduce

Python 3.11+, NumPy and SciPy. Run `python study.py` to regenerate results.csv; run `python -m unittest -v test_study.py` for deterministic validation. The experiment used NumPy 2.3.5 and SciPy 1.17.0. No external datasets are required.

## Reference

Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval Estimation for a Binomial Proportion. *Statistical Science*, 16(2), 101–133. https://doi.org/10.1214/ss/1009213286
