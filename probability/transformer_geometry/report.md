# Research report

## Abstract

Feature duplication induces overconfidence in an additive probability model. In an attention model, uniform duplication instead cancels under softmax normalization when exact replicas share position identity. This work tests the distinction using a small Transformer classifier. Selective duplication alters attention mass, pooling and predictive calibration; repeated linear readout evidence recovers the additive failure mode. Exact frozen-head Hessians exhibit null directions under redundancy, while full-network Hessians exhibit negative curvature both before and after training. The pilot illustrates why the convex geometry of Naive Bayes or logistic readout does not transfer directly to end-to-end Transformer optimization.

## Design

Five paired seeds (11, 22, 33, 44, 55). Each seed contains 1,800 binary sequences, generated from six conditionally independent observations with class-conditional probabilities .5 ± [.12, .18, .22, .25, .30, .33]. The first feature is intentionally the least informative. Data are split into 600 training, 400 validation/calibration and 800 test observations. The 161-parameter one-block, one-head classifier uses shared position identities for replicas, no dropout, no causal mask and mean pooling. Adam uses 120 minibatch updates (64 examples, learning rate .025), with paired initialization and training indices. Validation curves are sampled every 20 steps, with no early stopping. Temperature uses only validation logits and a fixed positive grid; unmodified test labels are used only for reporting. Metrics include top-label 10-bin ECE. Error bars are standard deviations across seeds, not confidence intervals.

## Experiment 1 — token multiplicity and attention

The base model is frozen and evaluated with repeated tokens. Uniform duplication preserves position identities, all original tokens and their values. Selective duplication replicates only the first feature while keeping all others once.

| Intervention | Multiplicity | Accuracy | NLL | ECE | First-key attention mass |
|---|---:|---:|---:|---:|---:|
| Uniform | 1 | .88550 | .26286 | .02608 | .11540 |
| Uniform | 8 | .88550 | .26286 | .02608 | .11540 |
| Selective | 2 | .85800 | .32957 | .04509 | .20148 |
| Selective | 4 | .72275 | .57965 | .17098 | .32233 |
| Selective | 8 | .64075 | .88054 | .29465 | .46447 |

The uniform invariance agrees with the exact softmax proof. Mean raw attention entropy increases from 1.33216 to 3.41160 when multiplying sequence length by eight, exactly as predicted by adding log(8), while grouped entropy stays fixed. Selective repetition of the least informative token shifts grouped mass and reduces accuracy, with mean confidence rising to .93540 despite correctness falling to .64075. Attention and pooling effects are confounded in this intervention; a future study should hold query pooling fixed while changing only key/value multiplicities.

## Experiment 2 — frozen readout redundancy and calibration

Replicate the learned representation and readout coefficients; keep the intercept fixed. Compare raw logits, a temperature fitted on independent calibration data, and an exact multiplicity-normalized readout.

| Readout copies | Raw NLL | Raw ECE | Temperature NLL | Temperature ECE | Normalized NLL |
|---:|---:|---:|---:|---:|---:|
| 1 | .26286 | .02608 | .26045 | .02041 | .26286 |
| 2 | .32247 | .05458 | .26003 | .01879 | .26286 |
| 4 | .53716 | .06766 | .26058 | .01886 | .26286 |
| 8 | .99318 | .07413 | .26108 | .01863 | .26286 |

The learned mean temperature rises from .90294 to 7.30741, broadly tracking multiplicity. Raw accuracy stays near .885; slight changes are possible because the intercept is not scaled. Temperature preserves hard decisions exactly for each variant. Normalizing each weight block by multiplicity is an exact structural control rather than an estimated calibration parameter.

## Experiment 3 — frozen-head Hessian geometry

Compute analytical Hessians at equal predictions in augmented readout spaces (divide weights by multiplicity, leaving bias unchanged). All spectra are positive semidefinite within tolerance. For 1, 2, 4, 8 copies, the dimensions are 5, 9, 17, 33 and the mean number of numerically zero eigenvalues is 1, 5, 13, 29 respectively. The initial null direction follows from non-affine LayerNorm; the other directions are created by exact replication. Adding ridge .01 or .1 shifts the minimum eigenvalue to that value and makes all augmented readout Hessians positive definite. This is a fixed-point calculation with ridge applied to the intercept as well as weights, not an experiment that trains a regularized network.

## Experiment 4 — matched training under redundancy

Train from matched initialization with either normal tokens or fourfold selective reproduction of the first token. Validation NLL after 40 steps is .31872 (base) vs .39263 (selective). After 120 steps it is .24820 vs .25330. Held-out accuracy is .88550 vs .88475, NLL .26286 vs .27815, ECE .02608 vs .05689. Under this training regime the model adapts to repeated inputs and nearly recovers baseline accuracy, but probability quality remains weaker on average. This is not a convergence theorem: only one optimizer and learning rate, a short schedule and five initializations are examined.

## Experiment 5 — exact end-to-end Hessian spectra

For the first 32 validation samples, calculate the full 161×161 Hessian at initialization and after training. The same validation subset is used within each paired comparison. Every eigenvalue is recorded, sorted and plotted on a signed logarithmic scale. Eigenvalues within $10^{-8}\max(1,\max|\lambda|)$ are classified as numerically zero.

| Input | Stage | Mean minimum eigenvalue | Mean maximum eigenvalue | Mean negative count | Mean near-zero count |
|---|---|---:|---:|---:|---:|
| Base | Initial | -.66315 | 1.08486 | 66.6 | 26 |
| Base | Trained | -.77714 | 1.81415 | 67.2 | 26 |
| Selective | Initial | -.70395 | 1.03165 | 67.8 | 26 |
| Selective | Trained | -.63293 | 8.69617 | 66.4 | 26 |

Full Hessians are indefinite, unlike the frozen-head Hessians. Mean maximum eigenvalue is higher after selective training, but its between-seed standard deviation is 9.03, so the result is noisy. Negative eigenvalue counts do not demonstrate a clear directional redundancy effect, and training does not ensure a positive semidefinite Hessian on a small validation subset. The loss is not at a proven stationary point, and these spectra are parameterization-dependent. They do not establish that the optimizer was unstable or that a particular learning-rate threshold was crossed.

![Full spectra](spectra.svg)

## Verification and limitations

Nineteen repository tests pass, including three additional tests for exact uniform duplication invariance, frozen-head analytic Hessian/autograd parity with duplicate null space and ridge shifts, and directional finite difference of the full-network Hessian. Raw metrics, ordered eigenvalues and seed statistics are available, enabling independent reproduction.

The study is limited to a synthetic binary classification task, one attention head, shared position identities, no causal masking, one schedule and five seeds. Temperature evaluation should be repeated on diverse data. The model is not a generative LLM. A next study should separate key/value from query duplication, compare positional embeddings and attention masks, use wider multi-head models and measure Hessian-vector products and Lanczos spectra on larger held-out samples. More repetitions, explicitly reported paired uncertainty intervals and independent task families are needed before general claims.

## Background reading

- Vaswani et al., *Attention Is All You Need* (2017), arXiv:1706.03762.
- Guo et al., *On Calibration of Modern Neural Networks* (2017), arXiv:1706.04599.
- Martens, *New Insights and Perspectives on the Natural Gradient Method* (2020), JMLR.
- Goodfellow, Bengio and Courville, *Deep Learning* (2016), optimization chapters.
