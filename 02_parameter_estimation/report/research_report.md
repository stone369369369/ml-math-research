# Prior Sensitivity and Statistical Efficiency in Bernoulli Parameter Estimation

## Abstract
This study specifies a reproducible comparison of MLE, fixed Beta-MAP shrinkage, validation-selected shrinkage, pooled MLE and an oracle. It separates analytical risk from empirical Monte Carlo estimates. Empirical results are pending execution.

## Mathematical foundations
For K~Binomial(n,p), the estimator (K+lambda*m)/(n+lambda) has risk [n*p*(1-p)+lambda^2*(m-p)^2]/(n+lambda)^2. See the theory directory for the derivation. Fixed shrinkage trades bias against variance.

## Hypotheses
A well-centered prior can improve small-sample risk. Strong mismatched priors may increase risk. Validation selection may mitigate mismatch, but selection noise can offset gains.

## Method
Use 10,000 independent trials per setting, seed 42, six sample sizes and five true probabilities and prior centers. Compare eight fixed strengths, independent validation selection by Brier score, a truth-dependent oracle and pooled MLE. The validation method consumes n additional observations; pooled MLE controls for this extra budget. Oracle is not a deployable baseline.

## Evaluation
Report bias, variance, MSE, Monte Carlo standard error, and theoretical risk for fixed strengths. Compare paired squared errors for formal comparisons in follow-up work. The generated figure shows approximate pointwise Monte Carlo confidence intervals, not simultaneous intervals.

## Results
Pending execution. Do not infer superiority from the study design. Compare observed fixed-strength risks with theory before interpreting adaptive performance.

## Limitations
Synthetic iid Bernoulli data, scalar parameter, fixed candidate grid, no distribution shift, no multi-seed empirical confirmation yet. The validation selector is a baseline, not an established novel method. Fisher information in this scalar model does not establish uncertainty calibration in neural networks.

## Future work
Reproduce James–Stein shrinkage in its multivariate normal setting, then investigate Fisher-vector products and calibrated matrix-free posterior approximations. These are proposed extensions, not completed experiments.

## References
- James and Stein (1961), Estimation with Quadratic Loss.
- Amari (1998), Natural Gradient Works Efficiently in Learning.
- Martens (2020), New Insights and Perspectives on the Natural Gradient Method.
