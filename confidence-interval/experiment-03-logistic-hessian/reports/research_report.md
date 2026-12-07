# Finite-sample uncertainty and curvature in logistic regression

## Design
A paired factorial simulation: n=100,300,1000; d=2,10,50; rho=0,.5,.95; 300 replicates per cell. Seed 20261207. Equicorrelated Gaussian predictors with no intercept, beta=(.7,-.7,0,...), Bernoulli outcomes. Compare unpenalized Newton MLE and MAP with unit Gaussian prior precision. Stable summed BCE, Armijo line search, no explicit inverse for Newton steps. Wald marginal intervals and inverse posterior curvature Laplace intervals are assessed by repeated sampling against fixed truth; joint ellipsoids use chi-square threshold. Report averages over coordinates, first coefficient separately, widths, MSE, eigenvalue minimum, condition number and dataset-level Monte Carlo SE. Failures are explicitly counted; coverage treating failed fits as misses is separate from conditional coverage. Numerical fit checks do not certify separation.

## Executed findings
For n=100,d=2,rho=0, MLE mean minimum eigenvalue 13.29153, condition 1.58863, width .99327, marginal coverage .95167. At rho=.95 these become 1.15122, 41.00128, 2.63936, .97167. With n=1000,rho=0, minimum eigenvalue 144.0034 and width .30143. This supports increased absolute information with sample size and impaired precision under correlation.

At n=100,d=50,rho=0, only 37/300 MLE fits pass checks; conditional average coverage .93027 and failure-as-miss .11473. MAP succeeds 300/300, marginal coverage .93333, width 1.59527 versus conditional MLE width 5.69268. Comparisons of conditional widths use different subsets and cannot be interpreted as paired effects. At rho=.95 the same high-dimensional MAP configuration has coverage .99740, not evidence of nominal calibration. At n=300,d=50,rho=0, MLE average marginal coverage .92047 but first nonzero coefficient coverage .81667; pooled coverage masks heterogeneity. At n=1000,d=50,rho=0 these are .93973 and .88333. Joint ellipsoids can overcover; for n=300,d=50,rho=0 both methods have empirical joint coverage 1.0.

## Limitations and next steps
300 replicates rather than the previously proposed 1000; parametric bootstrap not yet run. Correlation changes signal variance because beta is fixed, so correlation effects are not isolated from logit signal strength. Repeat with matched signal variance and dense truth; assess nonzero and zero coefficients separately; use independent seeds, bootstrap and profile likelihood, formal separation checks, and sandwich sampling covariance for penalized estimates. Mean condition numbers can be dominated by near-singular fits. Laplace posterior credible intervals are not automatically frequentist confidence intervals. No Transformer results claimed. This is a reproducible statistical pilot.

## Reading
McCullagh and Nelder (1989), Generalized Linear Models.
van der Vaart (1998), Asymptotic Statistics.
Albert and Anderson (1984), On the existence of maximum likelihood estimates in logistic regression models, Biometrika.
