# Optimization Benchmark

**Reproducible technical report | Synthetic experiments**

## Research question
How does learning rate interact with stochastic optimization on an anisotropic least-squares objective?

## Mathematical derivation
First-order Taylor expansion gives $L(\theta+d)\approx L(\theta)+g^Td$. Taking $d=-\eta g$ gives a local decrease of $\eta\|g\|^2$ when the step is sufficiently small. For batch index set B, $g_t=X_B^T(X_B\theta_t-y_B)/|B|$ is an unbiased estimate of the full gradient under uniform sampling with replacement.

SGD: $\theta_{t+1}=\theta_t-\eta g_t$.

Momentum (EMA convention): $m_t=0.9m_{t-1}+0.1g_t$, $\theta_{t+1}=\theta_t-\eta m_t$.

Adam: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Bias corrections divide by $1-\beta_1^t$ and $1-\beta_2^t$. Update with $\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ elementwise.

For deterministic GD on a positive-definite quadratic with Hessian H, the error recurrence is $e_{t+1}=(I-\eta H)e_t$. Diagonalizing H shows convergence iff $0<\eta<2/\lambda_{max}$; this does not assert the same bound for noisy SGD or Adam.

## Experimental protocol
Use 512 samples and two features scaled by 1 and sqrt(30), respectively. Run 800 updates with batch size 32, zero initialization, five paired seeds, and learning rates 0.002, 0.02, 0.05. Compare objective gap above the exact least-squares optimum. Plot median and interquartile band at 0.02; report endpoint statistics for the entire grid. All methods use identical data and batch streams per seed.

## Interpretation and limitations
Inspect the grid rather than asserting that one algorithm universally wins. Constant learning rates may leave a stochastic noise floor. EMA momentum and PyTorch's classical momentum differ by scaling, so the PyTorch smoke test is not an exact benchmark replication. Larger datasets, tuning budgets, and wall-clock comparisons would be needed for broader claims.

## Observed results

At learning rate 0.02, median final gaps are 1.65e-04 (SGD), 1.10e-04 (Momentum), and 1.83e-05 (Adam). The smallest observed grid endpoint median is 1.83e-05 for Adam lr=0.02. This is a descriptive comparison, not a statistical superiority claim.

![Experiment figure](../results/optimizers.png)

```json
{
  "SGD lr=0.002": {
    "median_final_gap": 0.07847839480276372,
    "final_gap_iqr": [
      0.0724380629086129,
      0.08673614484094803
    ]
  },
  "SGD lr=0.02": {
    "median_final_gap": 0.00016455658903438176,
    "final_gap_iqr": [
      4.849133233054796e-05,
      0.00020102497044420867
    ]
  },
  "SGD lr=0.05": {
    "median_final_gap": 0.00019558698753410764,
    "final_gap_iqr": [
      0.00016820552536930475,
      0.0007807478593988976
    ]
  },
  "Momentum lr=0.002": {
    "median_final_gap": 0.07650061063524913,
    "final_gap_iqr": [
      0.07038223412030957,
      0.08478460834115828
    ]
  },
  "Momentum lr=0.02": {
    "median_final_gap": 0.00010996072743986278,
    "final_gap_iqr": [
      5.04854390718807e-05,
      0.0001275689009141677
    ]
  },
  "Momentum lr=0.05": {
    "median_final_gap": 2.4079761940734232e-05,
    "final_gap_iqr": [
      2.040992553189319e-05,
      0.000302701090558459
    ]
  },
  "Adam lr=0.002": {
    "median_final_gap": 0.4350059039090534,
    "final_gap_iqr": [
      0.42712989439942867,
      0.4691070238906062
    ]
  },
  "Adam lr=0.02": {
    "median_final_gap": 1.826522056754855e-05,
    "final_gap_iqr": [
      1.3479121017319698e-05,
      2.282647474711498e-05
    ]
  },
  "Adam lr=0.05": {
    "median_final_gap": 0.0001693153204839759,
    "final_gap_iqr": [
      0.00013335368435010708,
      0.0002266222443074173
    ]
  }
}
```

## Reproduction

Run `python run_all.py` from the repository root; the corresponding module is `projects/optimizers.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.
