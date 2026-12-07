# Query-aware tail correction for conditional Transformer Laplace inference

## Abstract
We test a scalar complement covariance fitted to validation-query CG reference variances. Five independently trained synthetic-sequence Transformer encoders are frozen and a 33-parameter Bayesian logistic head is fitted. Matrix-free Lanczos and Hutchinson estimates form candidate low-rank approximations; dense inverse serves only as a small-model oracle. Query-tail correction reduces predictive latent variance error at fixed rank, but adds substantial setup cost.

## Design
Seeds 7,17,27,37,47. Four-token, two-feature Gaussian sequences, logit=1.5*x[0,0]*x[1,1]+x[2,0]-.7*x[3,1]. Shift adds 1.5 to every feature. One 32-dimensional Transformer encoder layer, four attention heads, feedforward 64, fixed random position vectors, mean pooling. Train 60 Adam full-batch steps on 400 samples; fit separate MAP head on 300 samples, alpha=1, BFGS. 40 independent ID validation queries, 500 ID and 500 shifted test queries. 24 Lanczos steps, 32 Hutchinson probes, ranks 2,4,8,12,16. Compare diagonal precision, prior-tail, trace-tail, and query-tail. CG reference checked against dense inverse with rtol 1e-7. Metric mean absolute relative latent variance error per seed; aggregate mean and sample SD across five seeds. No predictive NLL or calibration metrics measured.

## Results
See results_summary.csv. Rank 4 ID errors: prior 3.907743, trace 3.350143, query .184029; shift 2.917979,2.603072,.134105. Rank 16 query errors .004488 and .004997. Adaptive ranks 12,12,12,12,8; mean ID .032353, shifted .046865. Two shifted seeds exceed .05. Trace-tail sometimes worsens prior-tail, notably rank 16; noisy residual trace and mismatched arithmetic average are plausible explanations, not isolated causal findings. Validation CG setup uses 1078–1381 products per seed, vs 24 Lanczos and 32 trace probes. These costs must not be ignored. No wall-clock or break-even claim. Dense inverse was only a reference; synthetic experiments not a scalability benchmark.

## Limitations
Five seeds, synthetic sequences only, frozen encoder, 33-dimensional head, same validation set for fitting and rank selection; no MNIST/Fashion-MNIST runs, full-network posterior, real-world calibration, or formal novelty claim. Query errors measure approximation to Laplace, not posterior truth. Compare independent validation split, exact posterior reference, projected trace probes, preconditioned CG, alternative tail parameterizations, and cost-matched baselines next.

## Related work
Spantini et al. (2015), Optimal Low-rank Approximations of Bayesian Linear Inverse Problems, https://doi.org/10.1137/140977308.
Spantini et al. (2017), Goal-Oriented Optimal Approximations of Bayesian Linear Inverse Problems, https://doi.org/10.1137/16M1082123. Goal-oriented covariance approximation predates this pilot.
Daxberger et al. (2021), Bayesian Deep Learning via Subnetwork Inference, https://proceedings.mlr.press/v139/daxberger21a.html.
Hutchinson (1989), A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.
