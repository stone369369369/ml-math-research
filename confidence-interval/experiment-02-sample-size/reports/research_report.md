# Sample size, coverage and information geometry

## Abstract
We compare nominal 95% Wald and Wilson intervals for Bernoulli probabilities across seven sample sizes and three true probabilities. Exact binomial enumeration and 20,000 Monte Carlo replicates per setting quantify finite-sample coverage and expected width. Results show extreme Wald undercoverage for rare events and nonmonotonic coverage for both methods.

## Design
n=10,20,50,100,200,500,1000; p=.02,.1,.5; 21 settings, 420,000 sampled binomial counts, paired interval evaluations. Both intervals clipped to [0,1]. Seed 20261207; inverse CDF with 32-bit LCG. Exact enumeration is the primary result; Monte Carlo is a secondary numerical check. The LCG is a simple reproducibility device, not a high-quality independent replication.

## Findings
At p=.02,n=10, exact Wald coverage=.1828967, Wilson=.9838224, expected widths=.05503 and .29854. At n=100, coverage=.8664485 and .9491696; at n=1000, .9497474 and .9466773. Thus Wilson is not uniformly closer to nominal. At p=.5,n=20, both cover .9586105; n=50 both cover .9350914, disproving monotonic improvement. At p=.02,n=10, Monte Carlo coverage=.18435 and .9821. All 42 interval-setting rows are archived.
The rare-event zero-count probability explains the Wald failure. Width reduction is not evidence of calibration. Information grows linearly with n for fixed p, but relative precision depends on np.

## Proposed next experiment
Simulate logistic regression with n=100,300,1000 and d=2,10,50, Gaussian correlated features with rho=0,.5,.95, fixed beta scaled to maintain moderate logits. Across 1000 independent datasets compare observed-information intervals, parametric bootstrap, and ridge/Laplace intervals (distinguish posterior from frequentist interpretation). Report marginal and simultaneous coverage, interval widths, Hessian minimum eigenvalues, condition numbers, convergence/separation rates, and Monte Carlo uncertainty. Report failures unconditionally as well as conditional on convergence; do not silently discard them. For Transformer extension use fixed parameter directions or identifiable predictive functionals, HVP/Lanczos, calibration and held-out NLL; compare against diagonal and low-rank baselines. These experiments have not yet been run.

## Limitations
Only three fixed probabilities and seven sample sizes; no claim of universal dominance. Exact coverage is discrete. Fixed-dimensional regularity does not imply valid neural-network asymptotics. The Python and PyTorch scripts are supplied but not executed here. This is a replication/pilot, not a novel or peer-reviewed finding.

## Reading
Wilson (1927), Probable Inference, the Law of Succession, and Statistical Inference, JASA.
Brown, Cai and DasGupta (2001), Interval Estimation for a Binomial Proportion, Statistical Science.
van der Vaart (1998), Asymptotic Statistics.
