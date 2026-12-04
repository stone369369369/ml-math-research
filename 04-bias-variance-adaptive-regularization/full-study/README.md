# Bias–Variance Decomposition and Prior-Sensitive Adaptive Regularization for Statistical Learning

## Abstract
This executed synthetic study investigates prior-centered shrinkage in Gaussian mean estimation, anisotropic Gaussian regression, and small neural models. We derive exact scalar and directional oracle risks, verify derivatives with PyTorch, and compare fixed, adaptive scalar, and spectral penalties. Across 200 neural fine-tuning runs (10 seeds, 2 architectures, 2 prior perturbations, 5 methods), adaptive scalar regularization lowers held-out NLL relative to selected fixed and AdamW baselines for the Transformer. Spectral correction does not improve over scalar adaptation. These results are exploratory, not evidence of general superiority or novelty.

## Mathematical derivations
For any square-integrable estimator T, E[(T-theta)^2] = Var(T) + (E[T]-theta)^2; the cross term vanishes because E[T-E[T]]=0. Independent Gaussian observations with known variance sigma^2 and a Gaussian prior N(mu,tau^2) give negative log posterior L(t) = sum_i (x_i-t)^2/(2 sigma^2)+(t-mu)^2/(2 tau^2). Put k=sigma^2/tau^2. Gradient is [n(t-xbar)+k(t-mu)]/sigma^2; Hessian is (n+k)/sigma^2 > 0. Setting the gradient to zero gives T=(n*xbar+k*mu)/(n+k). With d=mu-theta, bias=k*d/(n+k), variance=n*sigma^2/(n+k)^2, risk R=(k^2*d^2+n*sigma^2)/(n+k)^2. R'=2n(k*d^2-sigma^2)/(n+k)^3 and R''=2n((n-2k)*d^2+3*sigma^2)/(n+k)^4. The sign change proves the global minimum over fixed k >= 0 is k*=sigma^2/d^2 for d != 0; for d=0 the infimum is at infinite k. This is a fixed-strength oracle, not a lower bound over all data-dependent estimators. Prediction risk for a new independent Gaussian observation adds sigma^2.

For full-rank fixed-design Gaussian regression, diagonalize X^T X=Q diag(s_j) Q^T. OLS coordinates are independent normals with variance sigma^2/s_j. Prior-centered directional ridge gives (s_j*OLS_j+k_j*mu_j)/(s_j+k_j), with risk (k_j^2*d_j^2+sigma^2*s_j)/(s_j+k_j)^2 and oracle k_j=sigma^2/d_j^2. Curvature describes sampling variance but cannot identify prior error alone.

## Adaptive algorithms
Scalar: estimate d^2 by (xbar-mu)^2-s^2/n, clip to s^2/(100n), use k=s^2/dhat^2. The untruncated correction is unbiased; the clipped reciprocal is not. Regression: replace s^2/n by known 1/s_j in each coordinate; clip to .05/s_j; compare pooled and directional error estimates, and no-correction ablations.

Neural: use BCE mean loss plus 0.5*(w-mu)^T P (w-mu) for the eight-dimensional head while training all parameters. With pilot features Z and probabilities p, exact conditional head Hessian H=Z^T diag(p(1-p)) Z/n. Eigensystem H=Q diag(h) Q^T. Estimate local inverse-curvature scale v_j=1/(n max(h_j,.01)); projected displacement g=Q^T(w_pilot-mu); d_j^2=max(g_j^2-v_j,.05); weights clip(1/(n*d_j^2),.001,.3); P=Q diag(weights) Q^T. Scalar pools g^2 and v before clipping. No-correction omits v subtraction. These local scales are heuristics, not exact sampling variances for nonlinear joint training. P is computed once after warm-up.

## Experimental design
Scalar: theta=2, n=10,50,200, sigma=1,3, d=0,1,4, 20,000 paired Monte Carlo draws per n/noise cell, seed 42, five methods. Regression: 12 eigendirections, eigenvalues geometrically spaced .5 to 100, noise variance 1, alternating prior errors d and .1 (d=.2 or 2), 20,000 replicates, seed 43. Simulating OLS sufficient statistics is equivalent to the stated fixed-design Gaussian model.

Neural: 10 seeds 0–9; independent synthetic source/train/test splits 512/64/1024; six-token sequences, 12-token vocabulary, stochastic binary labels based on parity and token interactions. MLP and one-layer two-head Transformer, embedding dimension 8. Source training 60 steps, perturb source head by norm 0 or 2, shared pilot 10 steps, then fine-tune all parameters 35 steps with AdamW lr .015. Baselines: AdamW weight decay .01, fixed prior penalty .05, adaptive scalar, spectral, no-correction. Prior-centered methods use AdamW with zero weight decay. Fixed hyperparameters are illustrative, not validation-tuned. The independent test set is used for evaluation, not selection. Metrics: parameter MSE, bias, variance, Monte Carlo SE; held-out NLL, Brier, accuracy; paired t intervals over 10 seeds, exploratory and unadjusted.

## Executed results
Scalar n=10 sigma=3: MLE 0.902601; fixed MAP MSE 0.225650/0.476875/4.230547 for d=0/1/4; adaptive 0.334883/0.819422/1.107490; oracle 0/0.475626/0.855390. Adaptation reduces severe prior misspecification damage compared with fixed, but can underperform MLE. These fresh results supersede the unverified preliminary numerical table in the parent README; they use a wider noise grid and a different RNG sequence.

![Scalar risk](scalar_risk.svg)

Regression MSE (small/large error): OLS .436840/.437773; fixed .125750/.357172; oracle .018622/.208240; pooled adaptive .041763/.333343; spectral .161513/.394117; no-correction .213766/.368238. Pooling is better than directional estimates in this setup.

![Ridge risk](ridge_risk.svg)

Transformer NLL (unperturbed/perturbed): AdamW 1.282279/1.421028; fixed 1.231728/1.361300; adaptive 1.081616/1.226676; spectral 1.081617/1.226864; no-correction 1.083806/1.224225. Spectral minus fixed paired NLL contrasts: -.150111 (95% CI [-.224098,-.076123]) and -.134436 ([-.208587,-.060285]). MLP contrasts -.020315 ([-.055564,.014933]) and -.014310 ([-.041578,.012958]). MLP intervals include zero. Spectral and adaptive scalar are nearly identical, consistent with clipping saturation; no-correction is competitive. The experiment does not establish curvature as the causal driver. Prior-centered methods differ from AdamW in weight decay and penalty center; baseline tuning is needed.

![Transformer NLL](transformer_nll.svg)

## RQ1–RQ7
1. Analytic variance falls as n increases; scalar.csv includes all sample and noise levels.
2. Shrinkage trades bias for variance.
3. Inaccurate priors can sharply increase risk.
4. A fixed-strength oracle exists under the specified assumptions.
5. Data-sensitive rules help in some settings but are not uniformly superior.
6. Directional shrinkage is mathematically motivated but empirically inferior to pooling in this simulated regression.
7. Head-level spectral penalty is feasible in jointly trained MLP and Transformer; no clear added benefit over scalar adaptation.

## Limitations and follow-up
Synthetic data only, two tiny models, fixed hyperparameters, one corruption direction per seed, no independent validation tuning, no external benchmark, no timing comparison, no full-network Hessian or Lanczos implementation. This is not a paper replication; it tests classical shrinkage with a heuristic extension. Future work: tuned L2/AdamW, validation, more corruption/noise conditions, pooled hierarchical estimates, saturation frequency and compute overhead, full-network HVP/Lanczos, calibration error, external sequence datasets. No claim of peer review or novelty.

## Reproduce
Tested with NumPy 2.3.5, PyTorch 2.10.0+cpu, matplotlib 3.10.8. Run:
```bash
pip install -r requirements.txt
python full_study.py
python analyze.py
```
The study asserts bias-variance equality, verifies scalar risk gradient/Hessian and exact head Hessian by autograd, and writes three raw CSV files. Analysis writes summaries, paired confidence intervals and figures. All experiments and analysis were executed successfully. Floating-point results may vary by platform.

## References
- Hoerl & Kennard (1970), Ridge Regression: Biased Estimation for Nonorthogonal Problems. https://doi.org/10.1080/00401706.1970.10488634
- James & Stein (1961), Estimation with Quadratic Loss. Proceedings of the Fourth Berkeley Symposium.
- Pearlmutter (1994), Fast Exact Multiplication by the Hessian. https://doi.org/10.1162/neco.1994.6.1.147
- Vaswani et al. (2017), Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Loshchilov & Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
