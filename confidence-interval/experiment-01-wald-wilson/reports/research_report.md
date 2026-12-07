# Experiment 01 — Finite-Sample Coverage of Wald and Wilson Confidence Intervals for a Bernoulli Proportion

## Abstract

This study examines whether nominal 95% confidence intervals for a Bernoulli probability achieve their intended coverage under finite samples. We compare the plug-in Wald interval with the Wilson score interval using exact binomial enumeration and paired Monte Carlo estimates (10,000 draws per configuration). Across 12 prespecified combinations of sample size and probability, the mean absolute deviation from nominal coverage is 0.15940 for Wald and 0.01572 for Wilson. At n=10 and p=0.02, exact coverage is 0.18290 and 0.98382 respectively. Wilson improves coverage across the selected boundary cases but is not uniformly conservative. The results illustrate a trade-off between interval width and coverage and provide a baseline for subsequent research on curvature-based uncertainty estimation. This is a classical methodological replication, not a new estimator.

## 1. Introduction

Point estimates alone cannot describe sampling uncertainty. For a fixed classification model, a test accuracy estimate is a sample proportion; the same statistical problem occurs in reliability studies and binary event prediction. The commonly used Wald interval estimates its variance at the observed proportion. At zero or all successes, this variance collapses to zero, even when the true probability is interior. Wilson instead inverts a score test that evaluates the variance at each candidate probability.

### Research questions and hypotheses

- RQ1: How severe is the coverage deficit at small n and near the probability boundary?
- RQ2: Does Wilson reduce absolute coverage error, and at what width cost?
- RQ3: Does paired Monte Carlo simulation agree with exact enumeration up to sampling variability?

H1: Wald undercovers in the selected rare-event settings. H2: Wilson has lower average absolute coverage error over the declared grid, but not necessarily smaller width or better coverage in every cell. H3: Monte Carlo deviations are consistent in magnitude with their simulation standard errors. These are descriptive hypotheses, not formal tests of universal superiority.

## 2. Mathematical methodology

Let independent Bernoulli variables have success probability $p$, with count $K$ and proportion $q=K/n$. The full derivations, including the likelihood, derivatives, score, Fisher information, quadratic discriminant and worked calculations, are in [Mathematical foundations](../theory/detailed_derivation.md).

$$
\ell(p)=K\log p+(n-K)\log(1-p).
$$

$$
\ell'(p)=\frac{K-np}{p(1-p)},\qquad
\ell''(p)=-\frac K{p^2}-\frac{n-K}{(1-p)^2}.
$$

The MLE is $q$, with sampling variance $p(1-p)/n$. The Wald method replaces the unknown probability in this variance with $q$:

$$
[L_W,U_W]=q\pm z\sqrt{\frac{q(1-q)}n}.
$$

Wilson retains candidate probabilities satisfying the score-test inequality:

$$
n(q-p)^2\le z^2p(1-p).
$$

Collecting coefficients gives

$$
(n+z^2)p^2-(2nq+z^2)p+nq^2\le0.
$$

The roots define the Wilson interval:

$$
[L_S,U_S]=\frac{q+z^2/(2n)\pm z\sqrt{q(1-q)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

Neither formula guarantees 95% coverage in every finite-sample setting. For fixed interior p, both are asymptotically justified under the independent Bernoulli model.

## 3. Experimental protocol

| Item | Setting |
|---|---|
| Data generation | Independent binomial counts |
| Sample sizes | 10, 30, 100, 500 |
| True probabilities | 0.02, 0.10, 0.50 |
| Nominal confidence | 95% |
| Replications per configuration | 10,000 |
| Random seed | 20261207 |
| Comparison | Shared counts for Wald and Wilson |
| Wald endpoint policy | Unclipped |
| Wilson endpoint policy | Restricted to [0,1] for floating-point stability |
| Implementation | NumPy and SciPy |

There are 12 configurations and 24 method/configuration rows. Exact coverage and exact expected interval width use the complete binomial probability mass, while simulation estimates coverage using the shared random counts. The archived CSV is retained unchanged.

### 3.1 Evaluation metrics

For method m define the coverage indicator $A_m(k;p)=\mathbf{1}\{L_m(k)\le p\le U_m(k)\}$.

$$
C_m(n,p)=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}A_m(k;p).
$$

$$
W_m(n,p)=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}[U_m(k)-L_m(k)].
$$

$$
\hat C_m=\frac1R\sum_{r=1}^R A_m(K_r;p),\qquad
\widehat{MCSE}_m=\sqrt{\frac{\hat C_m(1-\hat C_m)}R}.
$$

Coverage error is $|C_m-0.95|$. The grid average weights the 12 configurations equally; it is not a population-weighted or universal risk. MCSE measures simulation noise, not the error of exact enumeration. Because the two methods share counts, inferential comparisons of their Monte Carlo coverage would require paired differences.

## 4. Results

The following table reproduces the archived [coverage_results.csv](../results/coverage_results.csv), with rounded display values. Width is the exact expected width, not a Monte Carlo average.

| n | p | Method | Exact coverage | MC coverage | MCSE | Expected width |
|---:|---:|---|---:|---:|---:|---:|
| 10 | 0.02 | Wald | 0.182897 | 0.1729 | 0.003782 | 0.070095 |
| 10 | 0.02 | Wilson | 0.983822 | 0.9859 | 0.001179 | 0.298544 |
| 10 | 0.1 | Wald | 0.649687 | 0.6530 | 0.004760 | 0.280513 |
| 10 | 0.1 | Wilson | 0.929809 | 0.9315 | 0.002526 | 0.369290 |
| 10 | 0.5 | Wald | 0.890625 | 0.8829 | 0.003215 | 0.585584 |
| 10 | 0.5 | Wilson | 0.978516 | 0.9761 | 0.001527 | 0.506608 |
| 30 | 0.02 | Wald | 0.454215 | 0.4553 | 0.004980 | 0.065301 |
| 30 | 0.02 | Wilson | 0.978282 | 0.9786 | 0.001447 | 0.139751 |
| 30 | 0.1 | Wald | 0.808521 | 0.8090 | 0.003931 | 0.201359 |
| 30 | 0.1 | Wilson | 0.974173 | 0.9742 | 0.001585 | 0.214980 |
| 30 | 0.5 | Wald | 0.957226 | 0.9596 | 0.001969 | 0.351715 |
| 30 | 0.5 | Wilson | 0.957226 | 0.9596 | 0.001969 | 0.331823 |
| 100 | 0.02 | Wald | 0.866448 | 0.8701 | 0.003362 | 0.049175 |
| 100 | 0.02 | Wilson | 0.949170 | 0.9488 | 0.002204 | 0.062532 |
| 100 | 0.1 | Wald | 0.932416 | 0.9281 | 0.002583 | 0.115891 |
| 100 | 0.1 | Wilson | 0.936398 | 0.9312 | 0.002531 | 0.117689 |
| 100 | 0.5 | Wald | 0.943112 | 0.9456 | 0.002268 | 0.195009 |
| 100 | 0.5 | Wilson | 0.943112 | 0.9456 | 0.002268 | 0.191404 |
| 500 | 0.02 | Wald | 0.928180 | 0.9275 | 0.002593 | 0.024214 |
| 500 | 0.02 | Wilson | 0.964446 | 0.9648 | 0.001843 | 0.025239 |
| 500 | 0.1 | Wald | 0.942689 | 0.9435 | 0.002309 | 0.052444 |
| 500 | 0.1 | Wilson | 0.956314 | 0.9557 | 0.002058 | 0.052602 |
| 500 | 0.5 | Wald | 0.945631 | 0.9463 | 0.002254 | 0.087564 |
| 500 | 0.5 | Wilson | 0.945631 | 0.9463 | 0.002254 | 0.087231 |

### 4.1 Aggregate descriptive results

| Metric (12 cells per method) | Wald | Wilson |
|---|---:|---:|
| Mean absolute coverage error | 0.159400 | 0.015722 |
| Mean expected width | 0.173239 | 0.199808 |
| Minimum exact coverage | 0.182897 | 0.929809 |
| Maximum exact coverage | 0.957226 | 0.983822 |
| Cells below nominal coverage | 11 | 5 |
| Maximum absolute MC-minus-exact discrepancy in estimated MCSE units | 2.644 | 2.054 |

These descriptive summaries were recalculated from the archived CSV. Wilson reduces average absolute coverage error by approximately 90.1% on this grid, while increasing mean expected width by approximately 15.3%. Neither percentage generalizes beyond these chosen cells.

### 4.2 Boundary mechanism: exact calculation

At n=10 and p=0.02, the probability of zero successes is

$$
P(K=0)=(1-0.02)^{10}=0.8170728069.
$$

Wald returns [0,0] for this outcome. Wilson returns approximately [0,0.2775], which includes p. Enumerating the accepted counts gives

$$
C_W=\sum_{k=1}^3\binom{10}{k}(0.02)^k(0.98)^{10-k}=0.18289669,
$$

$$
C_S=(0.98)^{10}+10(0.02)(0.98)^9=0.98382236.
$$

The gain is approximately 80.09 percentage points. The expected width increases from 0.070095 to 0.298544. The narrower Wald interval is therefore misleading as a reliability measure in this case.

### 4.3 Sample size and nonmonotonic coverage

At p=0.02, Wald coverage rises from 0.182897 at n=10 to 0.928180 at n=500. Wilson remains much closer to nominal coverage in these settings, but its n=100 coverage is 0.949170 while its n=500 coverage is 0.964446. The discreteness of the binomial count produces nonmonotonic behavior; a monotonic convergence claim is not supported.

At p=0.10 and n=10, Wilson covers only 0.929809. At p=0.50 and n=30, 100 and 500, the methods have identical exact coverage, but Wilson is narrower. Thus width and coverage should be analyzed jointly.

### 4.4 Monte Carlo agreement

For n=10, p=0.02, Wald's simulation estimate is 0.1729 versus exact coverage 0.18289669. The difference divided by the archived estimated MCSE is approximately -2.64. Across 24 comparisons, such a discrepancy is plausible and does not alone identify a simulation defect. The largest absolute standardized discrepancies for both methods are shown above. No simultaneous confidence statement or formal goodness-of-fit test is claimed.

## 5. Interpretation and controlled comparison

The main controlled comparison changes only the interval construction: plug-in variance versus candidate-parameter variance and score inversion. Both methods receive the same counts, confidence level and data-generating mechanism. This is a comparison of established methods, not a novel algorithm or an executed component-wise ablation study.

A future ablation can separate the influence of endpoint clipping from score inversion by adding clipped Wald. For an interior true p, clipping an interval to [0,1] cannot change whether it contains p; it can change width. A dense probability grid and additional intervals (Clopper–Pearson, Jeffreys and Agresti–Coull) would strengthen the comparison. These extensions are proposed, not reported as completed.

## 6. Machine learning relevance

For a fixed classifier and iid test examples, correctness indicators follow a Bernoulli model. Wilson intervals can summarize uncertainty about marginal test accuracy. They do not quantify model training variability, dataset shift, adaptive test reuse, or dependence among examples.

The Fisher information of the full Bernoulli sample is

$$
I_n(p)=\frac n{p(1-p)},\qquad I_n(p)^{-1}=\frac{p(1-p)}n.
$$

This motivates the subsequent logistic-regression investigation of Hessian-based covariance. For a correctly specified regular logistic model with summed negative log likelihood, the inverse observed Hessian approximates coefficient sampling covariance. Singular curvature, model misspecification and finite-sample separation require additional treatment. No Transformer or neural-network experiments are claimed here.

## 7. Reproducibility and limitations

From the experiment directory:


```bash
pip install -r ../requirements.txt
python run_experiment.py > results/reproduced_coverage.csv
python -m pytest tests
python plot_results.py
```


The existing source and archived results are preserved. This report revision recomputes descriptive summaries from the stored numerical results; the original simulation, packaged tests and plotting script were not independently rerun during this revision. Dependency versions are not pinned in this report, and exact random reproducibility can depend on library versions. The grid contains only 12 configurations and excludes exact boundary probabilities, dependent data and real-world model evaluation. No broad ranking of intervals or novel method claim is justified.

## 8. Conclusion

The results demonstrate that the conventional Wald interval can severely underestimate uncertainty for rare events and small samples. Wilson score inversion substantially improves coverage reliability on the examined grid, but does not ensure exact nominal coverage and can have wider expected intervals. Exact enumeration provides a useful benchmark for Monte Carlo simulation and for subsequent finite-sample uncertainty studies in logistic regression.

## References

1. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22, 209–212.
2. Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval estimation for a binomial proportion. Statistical Science, 16, 101–133.
