> **Updated executed study:** See [full-study/README.md](full-study/README.md) for verified experimental results, raw data, PyTorch checks, MLP/Transformer experiments, ablations and figures. Its executed results supersede the preliminary numerical table and execution-status statements below.

# Bias–Variance Decomposition and Prior-Sensitive Adaptive Regularization for Statistical Learning

## Abstract
We study Gaussian mean estimation under prior misspecification, deriving exact frequentist risk and an oracle regularization strength. A seeded Monte Carlo pilot (20,000 repetitions per sample size) examines the tradeoff between variance reduction and prior-induced bias. Adaptive and curvature-aware extensions are proposed but not empirically validated here.

## Theory
Let X_i ~ N(theta, sigma²), with a Gaussian prior centered at mu and precision 1/tau². Define k = sigma²/tau² and d = mu-theta. The negative log posterior, up to constants, is L(t) = sum_i (X_i-t)²/(2 sigma²) + (t-mu)²/(2 tau²). Its gradient is (n(t-xbar)+k(t-mu))/sigma² and Hessian is (n+k)/sigma². Setting the gradient to zero gives t_MAP = (n*xbar+k*mu)/(n+k).
Writing E[(t-theta)²] as E[(t-E[t]+E[t]-theta)²] eliminates the cross term, yielding bias² + variance.
Bias = k*d/(n+k); variance = n*sigma²/(n+k)²; risk R = (k²*d²+n*sigma²)/(n+k)².
R' = 2n(k*d²-sigma²)/(n+k)³; R'' = 2n((n-2k)*d²+3*sigma²)/(n+k)^4.
For d != 0, the unique global minimum over k >= 0 is k*=sigma²/d², by the derivative sign. For d=0 risk decreases monotonically. The oracle is not deployable because theta is unknown.

## Pilot results
True theta=2, noise SD=3, seed=42. Empirical MSE, rounded:

| n | prior error | MLE | MAP k=10 | oracle MAP |
|---:|---:|---:|---:|---:|
|10|1|0.89827|0.47343|0.47207|
|10|4|0.89827|4.22002|0.84960|
|50|1|0.17686|0.15108|0.15074|
|50|4|0.17686|0.56919|0.17508|
|200|1|0.04563|0.04392|0.04388|
|200|4|0.04563|0.07870|0.04557|

The same training draws are reused across estimators. These are simulated parameter risks, not real-world generalization benchmarks. For an independent Gaussian observation, predictive squared-error risk adds irreducible noise sigma².

## RQ1–RQ7
1. Sample size: MLE risk sigma²/n decreases; fixed-strength MAP bias shrinks as n grows.
2. Bias can be beneficial: modest shrinkage reduces variance enough to offset squared bias.
3. Misspecified priors can substantially increase risk, as the pilot demonstrates.
4. Oracle prior strength exists under the specified model.
5. Proposed plug-in heuristic: estimate d² by (xbar-mu)²-s²/n, clip to a positive floor, then use k=s²/d². This correction is unbiased before clipping, but its inverse is not; independent validation and tuning are needed.
6. In fixed-design linear regression with X^T X=Q diag(s_j) Q^T, ridge toward mu has coordinate risk (k² d_j²+sigma² s_j)/(s_j+k)², where d_j is the projected prior error. Direction-specific oracle strengths equal sigma²/d_j² for s_j>0. Scalar Hessian information alone cannot identify prior error. Hessian eigenvalues describe data curvature, not necessarily prior reliability.
7. Proposed extension: compare AdamW, fixed prior-centered L2, validation-tuned L2 and adaptive regularization on small Transformers with controlled prior corruption. Estimate Hessian spectral summaries using HVP/Lanczos. Compare held-out NLL, calibration, compute and multiple seeds. This extension is not yet implemented.

## Experimental protocol for follow-up
Use independent training/validation/test sets, paired random seeds, at least 10 seeds for neural experiments, report confidence intervals and compute budgets. Ablate noise correction, clipping, curvature and prior sensitivity. Avoid tuning on test data. Distinguish oracle from implementable methods.

## Reproduce
Python 3 with numpy, matplotlib and torch. Run python experiment.py to generate results.csv and risk.png and check derivatives with automatic differentiation. The Monte Carlo pilot was executed; the uploaded full script and its PyTorch checks have not yet been independently executed.

## Background reading
- James and Stein (1961), Estimation with Quadratic Loss.
- Bishop (2006), Pattern Recognition and Machine Learning.
- Hastie, Tibshirani and Friedman (2009), The Elements of Statistical Learning.
- Pearlmutter (1994), Fast Exact Multiplication by the Hessian.

## Limitations
The Gaussian model assumes independent observations and known noise variance for the oracle. No novelty or superiority over established empirical Bayes methods is claimed. The adaptive heuristic, multivariate experiments and Transformer study require further empirical work.
