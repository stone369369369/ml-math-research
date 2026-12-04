# Uncertainty-Aware Adaptive Regularization for Transformers via Joint Hessian and Gradient Covariance Diagnostics

## Status
Exploratory pilot, not a validated novel method or publication-ready result. All results in `results.csv` were produced by `experiment.py` on CPU using PyTorch 2.10.0 and NumPy. The study uses synthetic data and five paired seeds. No hyperparameter search or external test benchmark was performed.

## Research materials
- [Detailed mathematical derivations](DERIVATIONS.md): cross-entropy Hessian, sandwich covariance, matrix-free HVP, Lanczos, gradient covariance, adaptive penalty, SGD covariance and complexity.
- [Full experimental protocol and statistical analysis](EXPERIMENTS.md): all hyperparameters, random seeds, architecture, metric equations and paired comparisons.
- [Experiment source](experiment.py) · [All 25 raw results](results.csv) · [Numerical verification](verification.txt) · [Dependencies](requirements.txt).

## Run
```bash
python -m pip install -r requirements.txt
python experiment.py
```
The script writes `results.csv` and `verification.txt`. It reports mean and sample standard deviation over seeds. The supplied CSV contains all 25 runs.

## Mathematical formulation
For iid samples, define the population objective R(theta) = E[ell(theta; Z)], its stationary point theta*, H = Hessian R(theta*) and C = Cov(grad ell(theta*; Z)). A first-order expansion of the empirical score gives

    0 = grad R_n(theta*) + H (theta_hat - theta*) + o_p(n^(-1/2))
    sqrt(n)(theta_hat - theta*) = -H^(-1) sqrt(n) grad R_n(theta*) + o_p(1).

Under standard fixed-dimensional M-estimation regularity conditions (including nonsingular H and finite gradient covariance), the limiting covariance is H^(-1) C H^(-T); the estimator covariance is approximately this expression divided by n. This is not the stationary covariance of constant-step SGD. For a locally quadratic objective, independent noise and a stable update matrix A = I - eta H, the latter satisfies P = A P A^T + eta^2 C_B, where C_B is the batch gradient covariance. Neither interpretation directly guarantees predictive calibration.

The implementation estimates positive Ritz pairs with 12 Lanczos HVPs on a fixed training objective. It retains at most four largest positive Ritz values. U is the orthonormal projected basis, Lambda the corresponding Ritz diagonal. With 16 independent, with-replacement microbatches of size eight, compute projected gradients z_b = U^T g_b and their sample covariance C_U. The damped projected surrogate is S_U = (Lambda + 0.1 I)^(-1) C_U (Lambda + 0.1 I)^(-1). Because C_U is computed from batch means, it estimates batch noise rather than full-data estimator covariance. The method uses only diag(S_U); this is not a full covariance penalty and is not a Bayesian posterior. Negative and unresolved low-curvature directions are excluded. The projected approximation may miss important uncertainty directions.

For anchor theta_0 (shared eight-epoch warm-up), use loss L + (rho/2) sum_j w_j [u_j^T(theta-theta_0)]^2. Normalize positive weights to mean one (with epsilon = 1e-12). Weights are fixed between diagnostics and detached. The penalty gradient is rho U diag(w) U^T(theta-theta_0), and its Hessian is rho U diag(w) U^T. rho = 0.15. Five arms use no penalty, equal weights in the Ritz subspace, inverse squared damped curvature, projected noise variance, and their product, respectively. The equal-weight arm is isotropic only within the selected subspace, not full-parameter L2. The diagnostics are refreshed every eight epochs. The regularizer is a heuristic anchoring prior, not a derived optimal penalty.

## Research questions
Does joint weighting improve OOD NLL compared with equal, curvature-only and noise-only weighting? Does it improve Brier score and calibration without an unacceptable ID accuracy tradeoff? Does a projected covariance score predict true estimator dispersion across bootstrap refits? The last question is not tested here.

## Experiment design
A one-block single-head Transformer (embedding dimension 8, feed-forward dimension 16, learned position embeddings, residuals, LayerNorm and mean-pooling classifier) receives four binary tokens. The first predicts the binary label with probability 0.8; the second predicts it with probability 0.95 during training and ID testing, but 0.5 in OOD testing. The other two tokens are independent noise. Each seed has 192 training examples and two separately sampled 2,000-example test sets. The five arms share training data, warm-up weights and minibatch permutations. After warm-up each arm trains for 24 epochs with AdamW (zero weight decay), learning rate .005 and batch size 32. No validation-based selection was performed. All methods and hyperparameters were chosen for this exploratory pilot rather than preregistered. Metrics are accuracy, NLL, binary Brier score, and ten-bin top-label ECE.

## Results (mean +/- sample SD across five seeds)
| Method | ID accuracy | OOD accuracy | OOD NLL | OOD Brier | OOD ECE |
|---|---:|---:|---:|---:|---:|
| None | .9489 +/- .0119 | .5051 +/- .0233 | 1.2934 +/- .1399 | .3881 +/- .0255 | .4062 +/- .0339 |
| Equal subspace | .9293 +/- .0182 | .5435 +/- .0376 | 1.1512 +/- .1368 | .3495 +/- .0249 | .3546 +/- .0377 |
| Hessian only | .9372 +/- .0239 | .5299 +/- .0422 | 1.1515 +/- .0800 | .3497 +/- .0256 | .3541 +/- .0512 |
| Noise only | .9489 +/- .0119 | .5051 +/- .0233 | 1.2397 +/- .1292 | .3743 +/- .0224 | .3924 +/- .0288 |
| Joint | .9340 +/- .0232 | .5385 +/- .0509 | 1.0969 +/- .1623 | .3382 +/- .0387 | .3495 +/- .0411 |

Joint weighting achieved the lowest average OOD NLL, Brier and ECE, but equal subspace weighting achieved the highest mean OOD accuracy. Joint minus equal OOD NLL was -0.05426; exploratory paired t interval at 95% was [-0.15021, 0.04170] (n=5). It crosses zero. Joint weighting improved NLL in three of five paired runs. ID accuracy decreased relative to the unregularized baseline. These findings do not establish superiority or robust OOD learning; all OOD accuracies remain near chance.

## Numerical checks
The analytic two-dimensional sandwich covariance was [[.25,.3],[.3,16]]. A 100,000-draw Gaussian perturbation simulation gave relative Frobenius error .001508. The analytic quadratic HVP check had zero maximum absolute error; three-dimensional Lanczos eigenvalue error was 8.88e-16; a full Transformer HVP had relative centered finite-difference error 1.32e-10. These checks validate limited numerical components, not the statistical assumptions for Transformer parameters.

## Limitations and next experiments
1. Validate covariance with bootstrap refits around an identifiable stationary solution and compare with damped sandwich estimates; separate batch noise, sampling covariance and SGD stationary covariance.
2. Add true full-space L2/AdamW, random subspace, static diagnostics and full projected covariance penalty baselines. Compare at equal compute and regularization budgets and report wall-clock overhead and Ritz residuals.
3. Compare positive curvature approximations such as generalized Gauss-Newton with exact Hessian. Use shifted linear solves or stochastic probes to examine near-null directions. Check sensitivity to damping, ranks, microbatch count and refresh frequency. Weight clipping or shrinkage may be helpful but remains untested.
4. Use independent validation data for selection, held-out benchmarks (e.g., MNIST/Fashion-MNIST patch Transformers), multiple shift strengths, and at least 20 paired seeds if feasible. Report confidence intervals and failures, not only best results.
5. Review prior work on uncertainty-aware regularization, anisotropic priors, spectral optimization and calibration before claiming originality. The warm-up anchor may already encode spurious features, and regularization can preserve those errors.

## References
- Ghorbani, Krishnan & Xiao (2019), An Investigation into Neural Net Optimization via Hessian Eigenvalue Density. ICML. https://proceedings.mlr.press/v97/ghorbani19b.html
- Mandt, Hoffman & Blei (2017), Stochastic Gradient Descent as Approximate Bayesian Inference. JMLR. https://jmlr.org/papers/v18/17-214.html
- University of Washington STAT 581, Chapter 3: M-estimation and the maximum likelihood estimator. https://faculty.washington.edu/yenchic/26A_stat581/Lec3_Mest.html
