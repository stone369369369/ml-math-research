# Lecture 1 problem set: Maximum Likelihood Estimation · 第一课习题集

Twelve classic MLE problems with full solutions, organised by the four competency levels. Every answer is recomputed in code and checked independently.

- **Problems and solutions:** [English](problems.md) · [中文](problems_zh.md)
- **Levels 1–3 code:** [`solutions.py`](solutions.py) → [`results_levels_1_3.json`](results_levels_1_3.json)
- **Level 4 studies:** [`research.py`](research.py) → `r*.csv`, `r*.svg`, [`results_level_4.json`](results_level_4.json)
- **Tests:** [`test_exercises.py`](test_exercises.py)

| Level | Competency | Problems | Evidence |
|---|---|---|---|
| 1 | Mathematical understanding | Likelihood ≠ probability; Poisson and invariance; Uniform boundary maximum | Exact values and Monte Carlo checks |
| 2 | Mathematical derivation | Gaussian bias proof; Exponential bias and Fisher information; least squares as MLE | Full derivations, Monte Carlo checks |
| 3 | Algorithm implementation | Newton/IRLS logistic regression; EM for a Gaussian mixture; Gamma MLE with hand-written digamma | NumPy from scratch; checked against finite differences, SciPy, scikit-learn and PyTorch autograd |
| 4 | Research and innovation | Implicit bias on separable data (reproduces Soudry et al. 2018); kurtosis-dependent optimal variance divisor; sandwich vs. inverse-Fisher intervals | Hypotheses, 5 seeds, ablations, negative results |

## Reproduce

From the repository root (CPU only, about one minute in total):

```bash
python -m pip install -r requirements.txt
python statistics/mle/exercises/solutions.py
python statistics/mle/exercises/research.py
python -m unittest discover -s statistics/mle/exercises -v
```

## Verification status

The recorded run used NumPy 2.5.3, SciPy 1.18.1 and scikit-learn 1.9.1: 12 tests passed. The 3 PyTorch autograd tests (logistic gradient and Hessian, EM stationarity, digamma) were **skipped** because PyTorch was not installed in the execution environment. Run them with PyTorch installed before claiming autograd agreement.

## Key findings (Level 4)

1. **Separable logistic regression.** No finite MLE exists. Plain gradient descent's direction approaches the hard-margin SVM ($1-\cos$ falls from $2.4\times10^{-4}$ to $4.9\times10^{-5}$), and $\|w_t\|$ grows roughly like $\log t$ (slope $2.70\pm0.18$ vs. predicted $2.96$). Any L2 penalty stops the growth.
2. **Optimal variance divisor.** $D^*=(n^2-2n+3+(n-1)\kappa)/n$: $n+1$ for Gaussian data, about $n$ (the MLE) for uniform data, and well above $n+1$ for heavy tails. Monte Carlo agrees in all 12 settings. Dividing by $n-1$ always had the worst MSE.
3. **Misspecification.** Inverse-Fisher intervals cover 83.5% instead of 95% when the data are over-dispersed. Sandwich intervals reach 95% at $n=1000$ but under-cover at $n=20$ (≈92–93%), even when the model is correct.

These are teaching-scale pilot studies on synthetic data, not peer-reviewed findings.
