# Research report: matrix-free Hessian spectra and Transformer training

## Scope and replication

The previous experiments calculated a 161-by-161 dense Hessian. This extension implements the core numerical method used in Ghorbani, Krishnan and Xiao, *An Investigation into Neural Net Optimization via Hessian Eigenvalue Density* (ICML 2019), and the top-eigenvalue, trace and density diagnostics described in Yao et al., *PyHessian* (2020). It is a methodological reproduction on different architecture and data, not a reproduction of the papers' original ImageNet/CIFAR experiments or an implementation of every PyHessian feature. The mathematical derivations and known-matrix tests are independent of the empirical results.

## Hypotheses and controls

- H1: increasing Lanczos depth improves the extreme Ritz approximations for the exact small-model Hessian; trace error with fixed probes does not necessarily shrink.
- H2: positive and negative curvature evolve during SGD, but a fixed small training subset may not represent the entire objective.
- H3: a periodically curvature-capped learning rate may improve a large fixed-rate baseline; compare with both fixed and conservative rates. This is an independently proposed experimental heuristic, not a claim of global novelty or a proof of stability.

## Exact verification

Use the previous 161-parameter Transformer, eight synthetic samples, and an identical fixed loss for dense and matrix-free differentiation. Relative HVP error is 2.97e-16. Exact maximum and minimum eigenvalues are 1.151361 and -0.761988. At depths 4, 8, 16 the largest Ritz estimates are 1.141169, 1.151361, 1.151361 and smallest estimates -0.755854, -0.761092, -0.761988. This supports H1 for this matrix. The exact trace is 0.003663 but six-probe trace estimate is -0.392396 at all depths; the latter agrees with the same-probe Hutchinson computation, not with exact trace. The near-zero exact trace makes relative trace error misleading. This is an important negative result: increasing Krylov depth cannot remove stochastic probe error.

## Real-data protocol

Use scikit-learn's bundled `load_digits`, 1,797 real 8×8 handwritten digit images representing ten classes (UCI Optical Recognition of Handwritten Digits subset). Inputs are divided by 16. For each seed use a stratified 60/20/20 train/validation/test split. The Transformer has four attention heads of dimension four, one block, GELU MLP and 16 patch position embeddings. All methods share initialization, minibatch indices, a fixed 64-example training probe subset and SLQ random probes within each seed. Each run performs 200 SGD updates with minibatches of 64. Every 50 updates perform 3 independent normalized Rademacher starts, each with 16 Lanczos iterations; all methods pay the same diagnostic cost. An additional HVP per probe validates the trace's first moment. No test labels control the curvature cap. Report mean and sample standard deviation across seeds, not confidence intervals. The three splits overlap, and they do not represent three independent datasets.

### Exploratory pooling failure

The initial mean-pooled architecture (2,730 parameters; seeds 11/22/33) trained poorly under the initial learning rates .4 and .05. Test mean accuracy was .1463 (fixed .4), .1139 (conservative .05), and .1787 (curvature cap). These runs are preserved in `pilot_mean/`. After observing this exploratory result the readout was changed to flatten position-preserving features. An initial attempt to retain .4 for the wider readout failed during the eigensolver after training updates, so the final ceiling was reduced to .05 and conservative rate to .005. The second-stage split seeds 44/55/66 are different, but both stages use the same dataset; this is exploratory model development, not a preregistered confirmatory experiment. Because the architecture, rates and splits changed together, no causal claim that flattening alone explains the improvement is justified.

## Main results — position-preserving readout

The final model has 5,130 parameters (about 32 times the previous exact-Hessian study). A dense float64 Hessian would require about 210.5 MB of array storage alone; a 16-vector float64 Lanczos basis requires about 0.66 MB, excluding graph, model, other working arrays and data. No peak-memory or wall-clock superiority is claimed.

| SGD method | Test accuracy (mean ± SD) | Test NLL | Test ECE |
|---|---:|---:|---:|
| Fixed .05 | .95185 ± .01530 | .17474 | .06101 |
| Conservative .005 | .86389 ± .02927 | .93338 | .41778 |
| Curvature-capped | .95185 ± .01253 | .19456 | .07221 |

The cap matches mean accuracy of the fixed-rate baseline but does not improve NLL or ECE. H3 is not supported for these reported metrics; the conservative rate is worse at the matched update budget, which may reflect undertraining. The cap initially reduces mean rate to .02335, then .03758 at step 50 and .05 by step 100. It incurs extra curvature work if deployed without matched diagnostics in the baselines. This pilot provides no evidence it is a better general-purpose optimizer.

### Curvature dynamics

| Method | Step | Mean largest Ritz value | Mean smallest Ritz value | Validation NLL |
|---|---:|---:|---:|---:|
| All | 0 | 42.993 | -7.138 | 2.402 |
| Fixed | 50 | 16.166 | -1.740 | .398 |
| Fixed | 200 | 10.161 | -1.286 | .165 |
| Conservative | 200 | 28.263 | -2.655 | .925 |
| Cap | 50 | 27.070 | -2.610 | .808 |
| Cap | 200 | 11.229 | -1.441 | .183 |

These measurements establish changing estimated curvature on the fixed probe objectives, not the full-data Hessian. All methods have negative extremal Ritz values after 200 steps. The average diagnostic eta × largest Ritz is 2.150 initially for the fixed method, yet training succeeds; the local positive-quadratic bound is not a global convergence theorem. The cap keeps the diagnostic at or under one at measurement points by construction, and the rate reported at step 200 is diagnostic only (no subsequent update). The approximate negative mass varies substantially and can be sensitive to nodes close to zero. The density figures use one seed and method-specific Gaussian bandwidth, so compare shapes cautiously and use raw weighted nodes for numeric analysis.

![Dynamics](dynamics.svg)

## Verification and next steps

All 23 repository tests pass locally. Four new tests check exact HVP on an indefinite quadratic, exact quadrature/trace for a known signed diagonal matrix, early Krylov breakdown, and symmetry of the multi-head HVP operator. The real dataset is small and there are only three runs per method, so there is no statistical claim of superiority. The probe size, Lanczos depth and update interval are fixed, and the experiment does not use the full training Hessian. Next steps: compare deeper Krylov bases and more probes, use held-out architectures and datasets, report paired intervals and actual HVP timing/peak memory, and evaluate an adaptive variant with uncertainty-aware spectral estimates and independent validation of hyperparameters. Add full paper-specific architecture/dataset reproduction before claiming replication of published empirical findings.

## Background and sources

- Pearlmutter, *Fast Exact Multiplication by the Hessian* (Neural Computation, 1994), DOI: 10.1162/neco.1994.6.1.147.
- Ghorbani, Krishnan and Xiao (2019), [ICML paper](https://proceedings.mlr.press/v97/ghorbani19b.html).
- Yao et al. (2020), [PyHessian](https://arxiv.org/abs/1912.07145).
- [scikit-learn load_digits documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- Vaswani et al., *Attention Is All You Need* (2017), arXiv:1706.03762.
