# A Comparative Study of Wald and Wilson Confidence Intervals under Finite-Sample Bernoulli Distributions

## Abstract
Exact binomial enumeration and paired Monte Carlo simulation compare nominal 95% confidence intervals over 12 configurations. Wald exhibits severe undercoverage near the boundary, while Wilson improves coverage in the examined boundary cases without guaranteeing nominal coverage.

## Methods
Sample sizes 10, 30, 100, 500; probabilities .02, .1, .5; 10,000 independent binomial draws per configuration with seed 20261207. Both methods use identical draws within a configuration. Wald endpoints are not clipped; Wilson is constrained to [0,1]. Exact coverage and expected width sum over all possible binomial counts. Monte Carlo standard errors quantify simulation noise, not error in exact coverage.

## Results
At n=10, p=.02, exact coverage is .18289669 (Wald) versus .98382236 (Wilson); simulation gives .1729 and .9859. The Wald simulation differs from exact by about 2.64 estimated Monte Carlo standard errors, plausible across multiple comparisons. Expected widths are .07009538 and .29854373. At n=500, p=.02 exact coverage rises to .92818030 and .96444649, with widths .02421373 and .02523934. At n=10,p=.1 Wilson coverage is .92980917, demonstrating undercoverage despite improvement over Wald. At n=500,p=.5 both methods have exact coverage .94563098. See the CSV for all 24 method/configuration rows.

## Discussion
When n=10,p=.02, P(K=0)=.98^10=.8170728. Wald collapses at zero; Wilson upper endpoint is approximately .2775. Wider intervals can improve coverage but width alone is not evidence of quality. Discrete binomial outcomes cause nonmonotonic coverage. These results are a classical replication, not a novel estimator.

## Limitations and future research
Only 12 configurations, independent Bernoulli trials, no real-world data, no multiplicity adjustment, no neural network experiments. A fixed classifier on independent identically distributed test examples may be assessed with binomial accuracy intervals; dependent observations and model selection require different treatment. Future work: dense probability grid, exact and alternative intervals, logistic coefficient coverage, Fisher information and Hessian geometry. The packaged tests and plotting script are supplied but not executed in this upload.

## Reference
Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22, 209–212.
