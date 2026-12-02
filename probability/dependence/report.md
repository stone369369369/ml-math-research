# Research report

## Abstract

This work examines how feature dependence affects predictive calibration and the curvature of weighted Bernoulli Naive Bayes. Across 20 paired synthetic-data seeds, duplicating evidence increases test negative log likelihood (NLL) without materially changing accuracy. Conditional mutual information is useful for quantifying dependence, but the observed calibration error is not monotone throughout the noise sweep. Increasing training size improves parameter estimates while leaving structural overcounting unresolved. Temperature scaling nearly reverses exact duplication; a discriminatively fitted weighted classifier performs better in NLL on noisy copies, with an ECE trade-off. Exact duplicates create singular Hessians, and irrelevant evidence can also cause poor conditioning. These observations motivate more extensive studies under model misspecification.

## Methods

For every seed (0–19), generate 6,000 observations with balanced Bernoulli labels in expectation, six conditionally independent binary features, and class-conditional probabilities .25 or .75. Fit NB on the first 1,000 observations unless otherwise specified; use observations 1,000–2,999 exclusively for calibration, and 3,000–5,999 for test metrics. Small-sample experiments use prefixes of length 20, 100, 1,000 and the same separate test set. All variants share the original observations and noise uniforms within a seed. NB uses symmetric add-one feature and class-prior smoothing. Accuracy, stable NLL, binary Brier score, mean confidence and 10-bin top-label ECE are recorded. All reported means use 20 seeds; error bars are seed standard deviations, not confidence intervals. The scalar estimation study independently draws 1,000 binomial counts per seed and sample size, and compares empirical MSE with exact moments.

## Experiment 1: feature multiplicity

| Copies | Accuracy | NLL | ECE |
|---:|---:|---:|---:|
| 1 | .89628 | .22596 | .01111 |
| 2 | .89627 | .28405 | .04267 |
| 4 | .89667 | .47080 | .05540 |
| 8 | .89682 | .86217 | .06788 |
| 16 | .89695 | 1.66324 | .08163 |

The predicted class is almost unchanged, whereas NLL increases more than sevenfold. Even with repeated features, the true posterior remains unchanged; the class likelihood instead counts the same evidence repeatedly. Small accuracy differences are possible because estimated priors are not exactly equal. The exact expected-loss proof assumes equal priors and correct original likelihoods.

## Experiment 2: conditional mutual information

| Flip probability | NLL | ECE |
|---:|---:|---:|
| 0 | .28405 | .04267 |
| .05 | .28765 | .04592 |
| .10 | .28885 | .04762 |
| .20 | .27735 | .04057 |
| .30 | .25635 | .02552 |
| .40 | .23627 | .02339 |
| .50 | .22666 | .01225 |

The CMI falls with flip probability, but the ECE initially rises before declining. Thus a globally monotone relationship is not supported. While copies are redundant conditioned on originals, disagreements can change decisions and confidence bins. CMI is calculated analytically, not estimated from the finite sample. The study only examines one specific dependency structure.

## Experiment 3: finite data and smoothing

| Training n | Independent NLL | Fourfold duplicate NLL | Noisy-copy NLL |
|---:|---:|---:|---:|
| 20 | .29133 | .63845 | .37053 |
| 100 | .24360 | .54293 | .31376 |
| 1000 | .22596 | .47080 | .28885 |

Increasing sample size reduces prediction loss in each variant, yet the duplication gap persists. In the separate scalar Bernoulli study at true probability .75 and n=20, measured MSE is .00927 (MLE), .00818 (add-one), .01109 (add-five), compared with exact MSE .009375, .008264, .011111 respectively. Smoothing reduces variance while adding bias; excessive shrinkage toward .5 can worsen MSE. More seeds and alternative true probabilities would test sensitivity to this prior assumption.

## Experiment 4: weighted NB and temperature scaling

Temperature is selected by validation NLL on a fixed log-spaced grid .125–16; weighted evidence is optimized by damped Newton with fixed ridge .01, fixed NB intercept, and unconstrained coefficients. Neither uses test labels. The oracle uses only the known original features and is an intentionally privileged reference, not a general automatic feature-selection method.

| Features | Raw NB NLL | Temperature NLL | Weighted NLL | Original-only NLL |
|---|---:|---:|---:|---:|
| Independent | .22596 | .22622 | .22989 | .22596 |
| Duplicate | .47080 | .22616 | .22649 | .22596 |
| Noisy copies | .28885 | .24749 | .23114 | .22596 |

The fitted temperature for fourfold duplicates averages 4.0647, near the theoretical factor four. For noisy copies, weighted NB improves NLL relative to temperature (0.23114 vs 0.24749), but ECE is higher (.02469 vs .01098). For initially independent features neither procedure improves mean NLL on test. This illustrates additional parameter-estimation cost and the distinction between NLL and finite-bin calibration error. Weighting allows selective attenuation, but no universal superiority follows. A future study should tune regularization using nested validation and compare constrained weights and isotonic calibration.

## Experiment 5: spectrum and regularization

Measure the Hessian at zero weights, zero intercept and the same held-out design in each condition; the Hessian at that point does not depend on labels, so this is a descriptive geometry analysis, not fitting or tuning. The spectrum for exact duplicated columns has rank 6 in dimension 12, and is singular. Ridge .01 raises the smallest eigenvalue to .01; mean condition number becomes 136.68; ridge .1 yields 14.57. At flip probability .1, the unregularized mean condition number is 26.89. At .5, it becomes very large (mean about 1.27 million, with substantial between-seed variation), because the copy evidence is nearly uninformative even though its conditional dependence vanishes. Ridge .1 reduces it to about 7.78. Thus dependence alone is insufficient to explain conditioning. Rank is computed with a relative numerical threshold; singular condition numbers are stored as null. The design is not standardized and the result concerns fixed-point rather than fitted-model geometry.

## Verification

Six new automated tests check the conditional-information endpoints, exact evidence-duplication correction, NumPy gradient/Hessian versus independent PyTorch autograd, central differences, rank/eigenvalue shifts, and temperature scaling/gradient. All 16 repository tests passed locally with Python 3.12, NumPy 2.3.5, PyTorch 2.15.0 CPU. Raw data and seed-standard deviations are included; regeneration requires no downloaded data.

## Limitations and next questions

The study uses synthetic binary features, a known data-generating process, a fixed calibration size and a single regularization value for weighted fitting. ECE depends on bin definitions and sampling noise; NLL, Brier and ECE should be interpreted together. Further work should include multiple correlation structures, class imbalance, held-out real tabular datasets, reliability plots with uncertainty bands, and comparison under distribution shift. The same mathematical distinction between redundant evidence and poorly conditioned directions can motivate a separate, independently designed study for Transformer representations, rather than claiming these results automatically generalize to deep networks.

## Background reading

- Bishop, *Pattern Recognition and Machine Learning* (2006), Bayesian estimation and classification.
- Cover and Thomas, *Elements of Information Theory*, 2nd ed. (2006), mutual information.
- Guo et al., *On Calibration of Modern Neural Networks* (2017), arXiv:1706.04599.
- Niculescu-Mizil and Caruana, *Predicting Good Probabilities with Supervised Learning* (2005).
