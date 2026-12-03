# Maximum A Posteriori Estimation: Prior Sensitivity, Regularization and Generalization

A reproducible extension of the [MLE study](../mle/README.md), investigating when posterior-mode estimation improves finite-sample estimation and held-out prediction, and when prior misspecification hurts. This is a controlled foundational experiment, not a claim of novelty.

## Reproduce

From the root of the repository:

```bash
python -m pip install -r requirements.txt
python statistics/map_estimation/study.py
python -m unittest discover -s statistics/map_estimation -v
python statistics/map_estimation/plot.py
```

The first command for the study regenerates both published CSV tables, the summary JSON and `raw_logistic.json` (all individual seed-level measurements). No downloads or GPU are needed. The optional PyTorch test independently checks automatic differentiation.

- [Derivations and worked examples](derivations.md)
- [Implementation](study.py), [tests](test_study.py), [plotting](plot.py)
- [Full parameter results](parameter_results.csv), [logistic summary](logistic_summary.csv)

## Research questions and hypotheses

1. Under finite samples, can shrinkage reduce estimation variance enough to offset bias?
2. How does a deliberately misspecified prior alter MSE?
3. Does Gaussian-prior MAP improve held-out NLL and Brier score in logistic regression, particularly with correlated features?
4. Can excessive prior precision hurt generalization even while improving curvature conditioning?

## Experimental protocol

**Parameter risk.** Bernoulli truth $p=0.7$ and Gaussian mean truth $\mu=2$ (known noise variance 4). Vary n = 5, 20, 100, 1000; prior strength s = 0, 2, 10, 50; three prior centers per distribution (matched, moderately mismatched, substantially mismatched). For each n and distribution draw 20,000 independent sufficient statistics with seed 42 and reuse them across priors. Compare empirical bias/variance/MSE with exact risk; report paired MSE differences, Monte Carlo standard errors. Truth-matched priors are oracle diagnostic controls, not deployable prior choices.

**Prediction.** Generate eight unit-variance Gaussian features, with population pairwise correlation $\rho\in\{0,0.9\}$, and binary outcomes from a fixed logistic teacher with noisy outcomes. Train on n = 60, 200, 1000 and independently generate 2,000 test examples per replicate. Across 40 seeds, compare prior precision $\alpha\in\{0,0.1,1,10,100\}$ on identical training/test sets within each condition. All methods use the same Newton/backtracking solver and unpenalized intercept. Report unpenalized train/test NLL, test Brier, accuracy, parameter MSE and the median penalized objective Hessian condition number. A fit is numerically converged when the per-example gradient infinity norm is below 1e-8 and smallest objective-Hessian eigenvalue exceeds 1e-7; this is a diagnostic, not a proof of finite existence. Paired test NLL differences are MAP minus MLE; standard errors are across replicate differences. The precision grid is fixed, not tuned on held-out outcomes.

## Results

### 1. Prior sensitivity (n=5, strength=10)

| Distribution | MLE MSE | Matched MAP MSE | Strongly mismatched MAP MSE |
|---|---:|---:|---:|
| Bernoulli | 0.041976 | 0.004664 | 0.115835 |
| Gaussian mean | 0.794133 | 0.088237 | 1.863264 |

All 96 parameter settings agree with analytical MSE within five estimated Monte Carlo standard errors. Matched-prior MAP reduces variance; incorrect centers introduce systematic bias. Increasing the strength to 50 further increases risk for the strongly mismatched priors (Bernoulli 0.206981, Gaussian 3.311325).

### 2. Held-out generalization (alpha=10 vs MLE)

| Correlation | n | MLE NLL | MAP NLL | Paired difference ± SE |
|---:|---:|---:|---:|---:|
| 0.0 | 60 | 0.733909 | 0.656155 | -0.077754 ± 0.013602 |
| 0.0 | 200 | 0.633146 | 0.626645 | -0.006501 ± 0.001733 |
| 0.0 | 1000 | 0.612252 | 0.611826 | -0.000426 ± 0.000162 |
| 0.9 | 60 | 0.787076 | 0.698299 | -0.088777 ± 0.010707 |
| 0.9 | 200 | 0.694287 | 0.677896 | -0.016391 ± 0.001856 |
| 0.9 | 1000 | 0.668824 | 0.668112 | -0.000712 ± 0.000229 |

For n=60 and rho=0.9, the median objective-Hessian condition number falls from 148.12 to 10.05, parameter MSE from 1.0100 to 0.0997 and test Brier from 0.2776 to 0.2515. Train NLL increases from 0.5797 to 0.6363 while test NLL falls, consistent with a regularization benefit. For n=1000 and rho=0.9, precision 100 improves the condition number further (14.78) but worsens test NLL (0.672413 vs MLE 0.668824). Thus better conditioning does not guarantee better predictive risk. All 1,200 fits meet the numerical convergence diagnostic.

![Prior sensitivity and generalization](comparison.svg)

## Interpretation and limitations

Evidence is consistent with the bias-variance tradeoff, with larger predictive gains in the small-sample correlated settings. This does not establish MAP dominance in other data-generating distributions. True prior centers are known only in simulation; the logistic prior is zero-centered, not truth-centered. The same prior precision corresponds to an average-loss L2 coefficient alpha/n, so the grid intentionally studies fixed priors rather than fixed per-example penalties. Penalized and unpenalized objective Hessians differ; curvature improvements include the direct effect of the penalty. The synthetic conditional model is correctly specified, has eight features and no distribution shift. Standard errors are descriptive and do not account for multiplicity or hyperparameter selection; no significance or causal claim beyond the designed intervention is made.

## Verification and next steps

Four tests passed under NumPy 2.3.5: analytical estimates, finite-difference gradient/Hessian, optimizer convergence, Monte Carlo risk. PyTorch test is included but was skipped because PyTorch was unavailable; it must be executed independently before claiming agreement. Next: use validation-only hyperparameter selection, compare Laplace posterior intervals against bootstrap, introduce model misspecification and distribution shift, and replicate on public datasets. Derive the research hypotheses and independently reproduce the results before using them as evidence of graduate research ability.
