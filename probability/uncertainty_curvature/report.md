# Uncertainty-aware curvature: probe error and real-data optimization

## Abstract

We examine Lanczos estimation error and propose an experimental learning-rate cap that inflates the maximum Ritz value using the measured residual and between-probe dispersion. Exact-Hessian verification finds that Krylov depth improves extremal eigenvalue estimates, while more probes reduce trace error. The proxy sometimes fails to exceed the exact maximum, and a zero-residual counterexample rules out a universal guarantee. Multi-head Transformer experiments on MNIST and Fashion-MNIST do not support the hypothesis that the residual-spread cap improves short-budget predictive performance over fixed SGD or AdamW.

## Experimental protocol

The small exact-Hessian experiment uses the prior 161-parameter Transformer, a fixed 16-sample synthetic objective, 12 independent probe seeds, depths 4/8/16 and nested 1/3/8 probe subsets; compare directly with the exact dense eigenvalues. For each dataset, use all 60,000 original training images to form a seeded 54,000-image training pool and 6,000-image holdout; 2,000 of the holdout are used for logged validation. Evaluate the complete official 10,000-image test set, without using it for fitting. Both datasets contain grayscale 28×28 images and ten classes. Source gzip files were downloaded from CVDF's MNIST mirror and the official Fashion-MNIST repository; SHA-256 checksums are included. The 5,850-parameter Transformer uses sixteen 7×7 patches, four attention heads, residuals, LayerNorm, GELU and a flattened readout. There are three paired seeds (71–73), identical initializations and training indices for each method within seed, 120 updates, minibatches of 64, fixed curvature probe batch of 32 training images. Thus each run sees 7,680 training draws, not all 54,000 examples in a complete epoch. At steps 0, 60 and 120 the three depth-eight probes are evaluated using the same HVP budget for all methods. The last learning rate is diagnostic only. AdamW uses lr .003 and weight decay .01; fixed SGD uses .05 without momentum; both caps use ceiling .05 and coefficient one. There is no hyperparameter search. Timings include training, diagnostics and validation but exclude final test evaluation; single-thread CPU. All figures are descriptive, not significance tests.

## Experiment 1: random probes versus Krylov depth

Mean absolute errors across 12 repeats:

| Depth | Probes | Largest eigenvalue error | Trace error | Empirical proxy coverage |
|---:|---:|---:|---:|---:|
| 4 | 1 | .03195427 | .61361 | 11/12 |
| 4 | 3 | .00193890 | .41362 | 12/12 |
| 4 | 8 | .00024145 | .18877 | 12/12 |
| 8 | 1 | .00000011 | .61361 | 12/12 |
| 8 | 3 | <1e-8 | .41362 | 12/12 |
| 8 | 8 | <1e-8 | .18877 | 12/12 |
| 16 | 1 | <1e-8 | .61361 | 12/12 |
| 16 | 3 | <1e-8 | .41362 | 12/12 |
| 16 | 8 | <1e-8 | .18877 | 12/12 |

Extremal errors shrink with depth in this particular matrix; fixed-probe trace error is unchanged. More probes reduce average absolute trace error substantially. These observations support H1 for this example. The probe samples for different counts are nested, not independent experimental groups. Three-probe and eight-probe coverage in this small example must not be interpreted as a confidence level on other matrices. The one-probe failure and the diagonal matrix counterexample show that a small residual or empirical inflation does not certify the largest eigenvalue.

## Experiment 2: optimization on real image data

Mean across three seeds, evaluated on the official test sets:

| Dataset | Method | Accuracy | NLL | ECE |
|---|---|---:|---:|---:|
| MNIST | SGD | .87537 | .45302 | .09571 |
| MNIST | AdamW | .89923 | .35458 | .05607 |
| MNIST | Ritz cap | .83833 | .64284 | .18119 |
| MNIST | Residual-spread cap | .83440 | .65973 | .18748 |
| Fashion-MNIST | SGD | .76540 | .64175 | .02740 |
| Fashion-MNIST | AdamW | .80033 | .55795 | .01431 |
| Fashion-MNIST | Ritz cap | .74350 | .72730 | .07111 |
| Fashion-MNIST | Residual-spread cap | .74247 | .73387 | .07710 |

AdamW has the highest mean accuracy and lowest mean NLL and ECE on both datasets under the stated short budget. The residual-spread cap slightly worsens results relative to nominal capping. It begins at roughly .0188 instead of .0192 on MNIST and .0184 instead of .0191 on Fashion-MNIST. At step 60 its mean rates are .02838 and .02718 respectively. Smaller rates may slow progress in a short budget; no instability reduction was established by these experiments. H3 is not supported. Estimated maximum curvature changes across updates, but the fixed probe subset is not the full training Hessian. Diagnostic wall time averages roughly .4–.5 seconds per run in this environment; the comparisons match update and diagnostic budgets, not necessarily deployment cost. For AdamW and fixed SGD curvature evaluation is observational only.

## Interpretation and limitations

The distinction between nearest-eigenvalue residual and global spectral-edge uncertainty matters. More probes can improve the observed maximum but are not a substitute for a certified upper bound or robust step acceptance rule. The heuristic is conservative at the same checkpoint; evolving trajectories may differ, so do not interpret across-method rates as a controlled single-parameter causal intervention. The study uses one exact Hessian, small models, one curvature subset per run, three seeds, and one short training budget. ECE uses ten confidence bins and is only an empirical estimate. The test sets are shared across seeds, so seed variation is not independent dataset replication. Future experiments should vary the probe subset, Krylov depth and interval, add adaptive probe allocation and line-search recovery, compare full epochs and wall-time-matched optimizers, and validate across larger Transformer architectures. The proposed method is an independent experiment, not a claim of global novelty or a published theoretical guarantee.

## Verification and references

All 27 repository unit tests passed, including four new tests for Ritz residual and trace, the counterexample proving the proxy is not an upper bound, rate ordering/probe standard error and 28×28 model shape.

- Ghorbani, Krishnan & Xiao, [An Investigation into Neural Net Optimization via Hessian Eigenvalue Density](https://proceedings.mlr.press/v97/ghorbani19b.html), ICML 2019.
- Yao et al., [PyHessian](https://arxiv.org/abs/1912.07145), 2020.
- Saad, *Numerical Methods for Large Eigenvalue Problems*, 2nd ed., 2011.
- Loshchilov & Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), ICLR 2019.
- [MNIST mirror](https://github.com/cvdfoundation/mnist), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
