# Finite-Difference Gradient Checking and Trust-Region Prediction Error: Theory and Controlled Experiments on the Truncation–Rounding Trade-off

*Study report, Lecture 6 of the ml-math-research curriculum. Not peer-reviewed. Chinese companion report with full derivations: [README.md](README.md).*

## Abstract

Two everyday tools of machine learning research rest on the same mathematical object. Gradient checking compares backpropagation against finite differences. Trust-region methods accept or reject steps by comparing a quadratic model with the true objective. Both rely on a local Taylor model and on how fast its error grows.

We derive the truncation error of forward, central and second-order differences. Under the IEEE rounding model we derive the total error bound and the minimising step size, $h^\star \propto u^{1/2}, u^{1/3}, u^{1/4}$. We prove an exact integral identity for the prediction error of a quadratic model, which implies $|E_2(p)| \le L\lVert p\rVert^3/6$ under an $L$-Lipschitz Hessian. Combined with the Cauchy decrease bound, this gives $|1-\rho| \le L\Delta^2/(3\lVert g\rVert)$.

Controlled experiments confirm each rate:

- **Finite differences.** The empirical orders are 1.006 for the forward difference and 2.000 for the central and second-order differences.
- **Quadratic model.** The prediction error has order 3.000.
- **Trust-region ratio.** $|1-\rho|$ has order 2.005 in $\Delta$.
- **Tightness of the bound.** The worst-case total error bound overestimates the measured optimum by a factor of 4–35.
- **ReLU gradient checking.** Across 300 random initialisations of a two-layer ReLU network, the check fails in every case where some pre-activation lies within the step $h$ of the kink. No tanh network fails.
- **Trust-region solvers.** On Rosenbrock, an exact-subproblem trust-region method converges in 25 iterations and a Cauchy-point method in 19 490. The Cauchy-point method does so with median $\rho = 1.000$. A ratio near one certifies the model, not the step.

All analytic derivatives are independently verified with PyTorch autograd in float64.

## 1. Introduction

A gradient check that fails is usually read as a bug in backpropagation. A trust-region step with $\rho \approx 1$ is usually read as a good step. Both readings rest on Taylor's theorem with assumptions that are easy to violate. The function may not be smooth on $[x-h, x+h]$. Floating-point cancellation may dominate the difference quotient. Or the model may be accurate only because the step is short.

We make these assumptions explicit, give quantitative bounds, and test each bound in small, fully reproducible experiments.

The paper asks four questions:

- **RQ1.** How well do the truncation orders and optimal-step formulas predict measured error in float64 and float32?
- **RQ2.** When does a correct gradient fail a finite-difference check, and what role do activation kinks play?
- **RQ3.** Do the quadratic-model error and the trust-region ratio follow the predicted $O(\lVert p\rVert^3)$ and $O(\Delta^2)$ rates?
- **RQ4.** Is $\rho\approx1$ informative about the quality of an optimisation step?

## 2. Notation

| Symbol | Meaning |
|---|---|
| $u$ | Unit roundoff: $2^{-53}$ in float64, $2^{-24}$ in float32 |
| $F$ | Bound on $\lvert f\rvert$ near $x$ |
| $M_k$ | Bound on $\lvert f^{(k)}\rvert$ |
| $D_h^+,\ D_h^0,\ D_h^2$ | Forward, central and second-order differences |
| $m_2(p)$ | Quadratic model $f(x)+g^\top p+\tfrac12 p^\top Bp$ |
| $E_2(p)$ | Model error $f(x+p)-m_2(p)$ |
| $\rho$ | Ratio $(f(x)-f(x+p))/(m_2(0)-m_2(p))$ |
| $L$ | Lipschitz constant of $\nabla^2 f$ |

## 3. Theory

Full proofs are in Section 5 of the companion report. We state the results here.

**Theorem 1 (Taylor, integral remainder).**

$$R_n(h)=\frac{1}{n!}\int_0^h (h-s)^n f^{(n+1)}(x+s)\,ds=\frac{f^{(n+1)}(\xi)}{(n+1)!}h^{n+1}.$$

The proof is by induction with integration by parts, followed by the weighted mean-value theorem.

**Theorem 2 (truncation).**

$$\lvert D_h^+f-f'\rvert\le \tfrac{M_2}{2}h, \qquad \lvert D_h^0f-f'\rvert\le\tfrac{M_3}{6}h^2, \qquad \lvert D_h^2f-f''\rvert\le\tfrac{M_4}{12}h^2.$$

**Theorem 3 (total error and optimal step).** Assume $\hat f=f(1+\delta)$ with $\lvert\delta\rvert\le u$, and that $x\pm h$ is exactly representable. Then:

| Scheme | Total error bound | Optimal step $h^\star$ | Minimal error $E^\star$ |
|---|---|---|---|
| Forward | $\tfrac{M_2}{2}h+\tfrac{2uF}{h}$ | $2\sqrt{uF/M_2}$ | $2\sqrt{uFM_2}$ |
| Central | $\tfrac{M_3}{6}h^2+\tfrac{uF}{h}$ | $(3uF/M_3)^{1/3}$ | $\tfrac{M_3}{2}h^{\star 2}$ |
| Second-order | $\tfrac{M_4}{12}h^2+\tfrac{4uF}{h^2}$ | $(48uF/M_4)^{1/4}$ | $2\sqrt{M_4uF/3}$ |

**Theorem 4 (gradient check).** For $f:\mathbb{R}^d\to\mathbb{R}$,

$$\lVert g_{\text{num}}-\nabla f\rVert_2\le\sqrt d\left(\frac{M_3h^2}{6}+\frac{uF}{h}\right).$$

A relative error far above this bound therefore indicates either a wrong analytic gradient or a violated smoothness assumption on $[x-h,x+h]$.

**Theorem 5 (quadratic-model error).** With $B=\nabla^2 f(x)$,

$$f(x+p)-m_2(p)=\int_0^1(1-t)\,p^\top\big[\nabla^2f(x+tp)-\nabla^2f(x)\big]p\,dt.$$

Hence, if $\nabla^2 f$ is $L$-Lipschitz, $\lvert E_2(p)\rvert\le \tfrac{L}{6}\lVert p\rVert^3$. For a general $B$ there is an additional term $\tfrac12\lVert\nabla^2f(x)-B\rVert\,\lVert p\rVert^2$.

**Theorem 6 (Cauchy decrease).**

$$m_2(0)-m_2(p_C)\ge\tfrac12\lVert g\rVert\min\!\left(\Delta,\ \lVert g\rVert/\lVert B\rVert\right).$$

**Corollary 7.** Since $\rho-1=-E_2(p)/\text{pred}$, for $\Delta\le\lVert g\rVert/\lVert B\rVert$ we have

$$\lvert 1-\rho\rvert\le\frac{L}{3\lVert g\rVert}\Delta^2.$$

## 4. Experimental setup

All runs use NumPy 2.5.3 and PyTorch 2.15.0 (CPU), with fixed seeds and float64 unless stated otherwise.

- **E1. Error versus step.** We evaluate $f=e^x$ at $x=1$ on 321 log-spaced steps $h\in[10^{-16},1]$, in float64 and float32. Each step is rounded so that $x\pm h$ is exact.
- **E2. MLP gradient checking.** The network has 4 inputs, 8 hidden units, 3 classes and 67 parameters. We train it with softmax cross-entropy on $n=16$ synthetic points, using tanh or ReLU activations. We check one fixed initialisation over $h\in[10^{-10},10^{-1}]$, and 300 random initialisations at $h=10^{-3}$ and $h=10^{-5}$.
- **E3. Local-model error.** We take the Rosenbrock function at $x=(-1.2,1)$. We measure $\lvert E_1\rvert$ and $\lvert E_2\rvert$ along a random unit direction, and $\lvert1-\rho\rvert$ for exact trust-region steps with $\Delta\in[10^{-4},1]$.
- **E4. Trust-region optimisation.** This is Nocedal & Wright Algorithm 4.1 with $\Delta_0=1$, $\Delta_{\max}=10$, $\eta=0.1$ and stopping criterion $\lVert g\rVert<10^{-8}$. We compare an exact eigen-decomposition subproblem solver with the Cauchy point.

## 5. Results

**RQ1: error orders and optimal step (E1).** In the truncation-dominated window $h\in[10^{-3},10^{-1}]$, the fitted log–log slopes are 1.006 (forward), 2.000 (central) and 2.000 (second-order). In the rounding-dominated window $h\in[10^{-14},10^{-11}]$ they are −0.947 and −0.880, against a predicted −1.

| float64 | $h^\star$ predicted | $h^\star$ measured | $E^\star$ bound | $E^\star$ measured |
|---|---|---|---|---|
| Forward | $2.11\times10^{-8}$ | $3.55\times10^{-9}$ | $5.73\times10^{-8}$ | $1.61\times10^{-9}$ |
| Central | $6.93\times10^{-6}$ | $2.24\times10^{-6}$ | $6.53\times10^{-11}$ | $5.84\times10^{-12}$ |
| Second-order | $2.70\times10^{-4}$ | $1.58\times10^{-4}$ | $3.31\times10^{-8}$ | $8.91\times10^{-9}$ |

The bound is conservative by a factor of 4–35, because it adds rounding errors of the same sign. The measured optimal steps are 0.17–0.63 times the predicted ones. In float32 the best central-difference error is $2.06\times10^{-6}$, five orders of magnitude worse than in float64.

**RQ2: false failures of gradient checks (E2).**

| Activation | $h$ | Median $r$ | Max $r$ | Fraction with $r>10^{-6}$ |
|---|---|---|---|---|
| tanh | $10^{-3}$ | $1.98\times10^{-7}$ | $4.98\times10^{-7}$ | 0% |
| tanh | $10^{-5}$ | $4.63\times10^{-11}$ | $9.92\times10^{-11}$ | 0% |
| ReLU | $10^{-3}$ | $4.70\times10^{-8}$ | $4.03\times10^{-2}$ | 13.0% |
| ReLU | $10^{-5}$ | $3.41\times10^{-11}$ | $8.71\times10^{-11}$ | 0% |

For ReLU at $h=10^{-3}$, 11.7% of initialisations have $\min\lvert A_1\rvert<h$, and all of them fail. Among the rest, 1.5% fail. These residual failures occur because perturbing $W_1$ moves a pre-activation by $h\lvert x_{ij}\rvert$, not by $h$. The analytic gradient is correct throughout: it matches autograd to $2.7\times10^{-17}$.

For the fixed initialisation, the kink distance is $8.57\times10^{-3}$. The ReLU error jumps from about $10^{-7}$ to $6.2\times10^{-4}$ once $h$ exceeds that distance.

**RQ3: model-error rates (E3).** The fitted slopes are 1.999 for $\lvert E_1\rvert$, 3.000 for $\lvert E_2\rvert$ and 2.005 for $\lvert1-\rho\rvert$, matching Theorem 5 and Corollary 7. For $\Delta>0.15$, $\lvert1-\rho\rvert$ decreases. There the exact step becomes the interior Newton step, $\lVert p\rVert<\Delta$, and the corollary no longer applies.

**RQ4: is $\rho\approx1$ informative? (E4).**

| Subproblem solver | Iterations | Rejected steps | Final $f$ | Median $\rho$ | Fraction with $\rho>0.75$ |
|---|---|---|---|---|---|
| Exact | 25 | 3 | $3.4\times10^{-19}$ | 1.006 | 76% |
| Cauchy point | 19 490 | 2 | $7.9\times10^{-17}$ | 1.000 | 99.98% |

The Cauchy-point method has an almost perfect model fit at every step, yet needs 780 times more iterations. Its steps are steepest-descent steps that zig-zag across the curved valley. The exact method rejects three steps, with $\rho=-0.43, -0.71, 0.06$. In its final six iterations, $f$ falls from $4.1\times10^{-3}$ to $3.4\times10^{-19}$, consistent with quadratic convergence of interior Newton steps.

**Verification.** In float64, autograd reproduces the analytic logistic gradient to $1.2\times10^{-16}$, the logistic Hessian to $3.6\times10^{-16}$, and the MLP backpropagation to at most $10^{-16}$. The integral identity of Theorem 5 holds to $2\times10^{-15}$, using a 20-node Gauss–Legendre rule. All 23 checks pass with tolerances derived from Theorems 2–3, and 14 unit tests cover Theorems 1–7.

## 6. Discussion

The experiments support two practical rules.

1. **Run gradient checks in float64 with a central difference and $h\approx10^{-5}$.** For non-smooth networks, check the distance to the nearest kink, or switch to a smooth activation during the check.
2. **Treat $\rho$ as a certificate of the model, not a measure of progress.** A short step makes any smooth model accurate (Corollary 7). Step quality must be judged by the decrease achieved per iteration.

## 7. Limitations

- **Idealised rounding model.** We assume relative error $u$ per function evaluation. Real losses that sum over many samples have larger, correlated errors.
- **Small experiments.** The experiments are two-dimensional or use 67 parameters. The kink frequency observed in E2 does not extrapolate to wide networks, where some pre-activation lies within $h$ with probability approaching one.
- **Non-scalable subproblem solver.** The exact solver costs $O(d^3)$ and handles the "hard case" only approximately. We did not study Steihaug-CG or Lanczos solvers.
- **Excluded settings.** We do not cover stochastic layers (dropout, batch normalisation in training mode), reduced precision (fp16, bf16), complex-step differentiation or Richardson extrapolation.

## 8. Reproducibility

The full Chinese derivations, worked examples and code-to-formula tables are in [README.md](README.md). The code is in `code/` and the raw numbers are in `results.json`. Every figure and table is regenerated by `code/experiments.py` in about 3 seconds on a CPU.

## References

- J. Nocedal and S. J. Wright. *Numerical Optimization*, 2nd ed. Springer, 2006. Chapters 4 and 8.
- N. J. Higham. *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM, 2002.
- A. R. Conn, N. I. M. Gould and Ph. L. Toint. *Trust-Region Methods*. SIAM, 2000.
- A. G. Baydin, B. A. Pearlmutter, A. A. Radul and J. M. Siskind. Automatic differentiation in machine learning: a survey. *JMLR* 18(153), 2018.
