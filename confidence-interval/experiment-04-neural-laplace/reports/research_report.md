# Conditional neural Laplace: curvature fidelity and predictive calibration

## Design
Three seeds (7,17,27), two encoders (MLP and one-layer two-head Transformer), 600 representation-training samples, 300 disjoint head-fitting samples, 1000 ID and 1000 shifted test samples per seed. Synthetic four-token sequences with two features each; true logit=1.5*x[0,0]*x[1,1]+x[2,0]-.7*x[3,1]. Shift adds 1.5 to input coordinates, retaining conditional label mechanism. Train encoder and initial head for 100 full-batch Adam steps, freeze encoder, refit a 17-parameter logistic head by BFGS with unit Gaussian prior precision. Compare MAP, diagonal precision, full curvature, rank-4 and rank-8 plus prior approximations. 512 shared Gaussian draws per model; ten-bin positive-class ECE. All results are descriptive three-seed means. Analytic Hessian, autograd Hessian, analytic HVP, dense HVP and central differences passed assertions for all six fits.

## Executed results
Model/split/method, NLL, Brier, ECE, mean epistemic probability variance, relative covariance Frobenius error:
|Model|Split|Method|NLL|Brier|ECE|Var(p)|Cov error|
|---|---|---|---:|---:|---:|---:|---:|
|MLP|ID|MAP|.58853|.20065|.04525|0|1|
|MLP|ID|Diagonal|.58718|.20041|.04860|.01030|.90759|
|MLP|ID|Full|.58738|.20042|.04873|.00818|0|
|MLP|ID|LowRank4|.58642|.20027|.04319|.04145|1.55080|
|MLP|ID|LowRank8|.58665|.20030|.04787|.01417|1.04301|
|MLP|Shift|MAP|.59371|.20473|.21175|0|1|
|MLP|Shift|Diagonal|.59667|.20571|.22332|.01112|.90759|
|MLP|Shift|Full|.58977|.20332|.21743|.00945|0|
|MLP|Shift|LowRank4|.58150|.20001|.22626|.04090|1.55080|
|MLP|Shift|LowRank8|.58609|.20202|.21722|.01645|1.04301|
|Transformer|ID|MAP|.62093|.21531|.04839|0|1|
|Transformer|ID|Diagonal|.62014|.21521|.04232|.01083|.93350|
|Transformer|ID|Full|.61954|.21494|.04712|.00802|0|
|Transformer|ID|LowRank4|.61858|.21473|.04409|.03048|1.29464|
|Transformer|ID|LowRank8|.61913|.21482|.04714|.01322|.84830|
|Transformer|Shift|MAP|.46387|.14957|.11764|0|1|
|Transformer|Shift|Diagonal|.46858|.15126|.13036|.01453|.93350|
|Transformer|Shift|Full|.46598|.15019|.12697|.01171|0|
|Transformer|Shift|LowRank4|.47827|.15457|.13809|.04172|1.29464|
|Transformer|Shift|LowRank8|.46999|.15167|.12517|.02080|.84830|

## Interpretation
Rank-4 inflates epistemic variance relative to full; rank-8 reduces covariance error. Better covariance fidelity does not always improve NLL. Shifted Transformer MAP has lower NLL and ECE than all tested Laplace variants, a negative result. Shift changes class difficulty and prevalence, so comparing ID and shifted NLL alone is not evidence of robustness. Full covariance is a local Gaussian reference, not ground-truth posterior. No significance claims with three seeds.

## Proposed research
Investigate query-aware tail correction: for precision eigenvalues omitted by the rank-k approximation, use a positive tail precision tau estimated by independent HVP probes, replacing prior-only covariance in the complement by (alpha+tau)^-1. Select rank/tau on separate validation data; compare query variance errors against full reference on small models and CG solves on larger ones. Include HMC or quadrature checks for posterior fidelity in small heads, prior sensitivity, repeated seeds, temperature scaling, matched covariate shifts, and real datasets. Not executed here; novelty not established.

## References
MacKay (1992), Bayesian Interpolation, Neural Computation.
Ritter, Botev and Barber (2018), A Scalable Laplace Approximation for Neural Networks, ICLR.
Daxberger et al. (2021), Laplace Redux: Effortless Bayesian Deep Learning, NeurIPS.
Guo et al. (2017), On Calibration of Modern Neural Networks, ICML.
