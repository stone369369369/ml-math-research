# Experiment 06 — Budget-Aware Matrix-Free Bayesian Inference

## Mathematical research chapter

This chapter follows ten complementary mathematical research perspectives. It distinguishes exact-arithmetic proofs, worked examples, executed synthetic experiments, and proposed neural-network extensions.

## Perspective 1 — Mathematical Definition

### 1.1 Bayesian inference and the local Gaussian posterior

Given a dataset $D$ and model parameters $\theta$, Bayes' theorem states

$$
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}.
$$

Assume an isotropic Gaussian prior with precision $\alpha>0$:

$$
p(\theta)=\left(\frac{\alpha}{2\pi}\right)^{d/2}
\exp\left(-\frac{\alpha}{2}\theta^T\theta\right).
$$

Take negative logarithms and discard terms independent of $\theta$:

$$
\begin{aligned}
F(\theta)
&=-\log p(\theta\mid D)+C\\
&=-\log p(D\mid\theta)-\log p(\theta)+C'\\
&=J(\theta)+\frac{\alpha}{2}\theta^T\theta+C''.
\end{aligned}
$$

The MAP estimate minimizes this objective. At a stationary MAP, second-order Taylor expansion gives

$$
F(\theta_{\mathrm{MAP}}+\delta)\approx
F(\theta_{\mathrm{MAP}})+\frac12\delta^TH\delta.
$$

For positive definite posterior curvature $H$, the corresponding Laplace approximation is

$$
p(\theta\mid D)\approx\mathcal N(\theta_{\mathrm{MAP}},H^{-1}).
$$

For an approximate positive semidefinite likelihood curvature $G$, define $H=G+\alpha I$. For a fixed predictive gradient $g$, the target is the local linearized latent variance:

$$
s_*^2=g^TH^{-1}g.
$$

### 1.2 Budget-aware objective

A general research objective is to minimize predictive error subject to a curvature-product budget:

$$
\min_{k,M,\{t_i\}} E_{\mathrm{val}}(k,M,\{t_i\})
\quad\text{subject to}\quad C_{\mathrm{HVP}}\le B.
$$

The current numerical experiment evaluates adaptive CG and PCG solve budgets only, not the entire joint optimization.

## Perspective 2 — Symbol Explanation

| Symbol | Meaning | Dimension |
|---|---|---|
| $n$ | Number of training observations | Scalar |
| $d$ | Parameter dimension | Scalar |
| $\theta$ | Parameter vector | $d\times1$ |
| $X$ | Training feature matrix | $n\times d$ |
| $p$ | Predicted probabilities | $n\times1$ |
| $G$ | Likelihood curvature or PSD approximation | $d\times d$ |
| $\alpha$ | Prior precision / certified spectral floor | Scalar |
| $H$ | Posterior precision | $d\times d$ |
| $g$ | Fixed predictive gradient / right-hand side | $d\times1$ |
| $u_{\ast}$ | Exact solution of the linear system | $d\times1$ |
| $u_t$ | Approximate solution at iteration t | $d\times1$ |
| $r_t$ | Linear system residual | $d\times1$ |
| $L_t,U_t$ | Lower and upper variance bounds | Scalar |
| $M$ | SPD preconditioner (in PCG) | $d\times d$ |
| $z_t$ | Preconditioned residual | $d\times1$ |
| $p_t$ | PCG search direction | $d\times1$ |
| $\eta_t,\beta_t$ | PCG recurrence coefficients | Scalar |
| $k,m$ | Retained spectral rank, Krylov iterations | Integers |
| $\epsilon$ | Relative variance error tolerance | Scalar |
| $B$ | Maximum computation budget | Integer |

The letter M also denotes the number of validation queries in the joint budget discussion; the context distinguishes it from the preconditioner. The probability vector p is different from a PCG search direction.

## Perspective 3 — Step-by-Step Mathematical Derivation

### 3.1 From BCE to matrix-free posterior curvature

For an individual Bernoulli observation with $z_i=x_i^T\theta$ and $p_i=\sigma(z_i)$,

$$
J_i=-y_i\log p_i-(1-y_i)\log(1-p_i).
$$

Differentiate with respect to the predicted probability:

$$
\begin{aligned}
\frac{\partial J_i}{\partial p_i}
&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\\
&=\frac{-y_i(1-p_i)+(1-y_i)p_i}{p_i(1-p_i)}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}.
\end{aligned}
$$

The sigmoid derivative follows directly:

$$
\begin{aligned}
\frac{dp_i}{dz_i}
&=\frac{e^{-z_i}}{(1+e^{-z_i})^2}\\
&=p_i(1-p_i).
\end{aligned}
$$

Because $\partial z_i/\partial\theta_j=x_{ij}$, multiply the three chain-rule terms:

$$
\begin{aligned}
\frac{\partial J_i}{\partial\theta_j}
&=\frac{\partial J_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}
\frac{\partial z_i}{\partial\theta_j}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}p_i(1-p_i)x_{ij}\\
&=(p_i-y_i)x_{ij}.
\end{aligned}
$$

Sum over examples and add the prior derivative:

$$
\frac{\partial F}{\partial\theta_j}
=\sum_i(p_i-y_i)x_{ij}+\alpha\theta_j.
$$

Differentiate with respect to another coordinate:

$$
\begin{aligned}
H_{j\ell}
&=\sum_i x_{ij}\frac{\partial p_i}{\partial\theta_\ell}
+\alpha\delta_{j\ell}\\
&=\sum_i x_{ij}p_i(1-p_i)x_{i\ell}+\alpha\delta_{j\ell}.
\end{aligned}
$$

Let $w_i=p_i(1-p_i)$ and $W=\operatorname{diag}(w)$. In matrix form,

$$
\boxed{H=X^TWX+\alpha I.}
$$

Associativity gives

$$
\begin{aligned}
Hv&=(X^TWX+\alpha I)v\\
&=X^TW(Xv)+\alpha v\\
&=\boxed{X^T(w\odot(Xv))+\alpha v}.
\end{aligned}
$$

No dense Hessian is required for this frozen logistic head. The executed experiment uses synthetic SPD operators rather than a trained neural model.

### 3.2 PCG derivation
#### Symmetric transformation Symmetric transformation
Let $M$ be SPD. Set $u=M^{-1/2}z$. Multiplying $Hu=g$ by $M^{-1/2}$ yields

$$
M^{-1/2}HM^{-1/2}z=M^{-1/2}g.
$$

The transformed matrix $\widetilde H$ is SPD because

$$
v^T\widetilde Hv=(M^{-1/2}v)^TH(M^{-1/2}v)>0.
$$

CG on this system induces PCG without explicitly constructing the square root. The transformed residual is $\widetilde r=M^{-1/2}r$ and its squared norm is

$$
\widetilde r^T\widetilde r=r^TM^{-1}r=r^Tz_t,\quad z_t=M^{-1}r_t.
$$

#### Recurrence Recurrence derivation
Minimize $f(u)=u^THu/2-g^Tu$. Along direction $p_t$,

$$
f(u_t+\eta p_t)=f(u_t)-\eta p_t^Tr_t+\frac{\eta^2}{2}p_t^THp_t.
$$

Differentiating and applying transformed CG orthogonality, $p_t^Tr_t=r_t^Tz_t$, yields

$$
\eta_t=\frac{r_t^Tz_t}{p_t^THp_t}.
$$

Then

$$
u_{t+1}=u_t+\eta_tp_t,\qquad r_{t+1}=r_t-\eta_tHp_t.
$$

Apply the preconditioner and transformed CG norm ratio:

$$
z_{t+1}=M^{-1}r_{t+1},\qquad
\beta_t=\frac{r_{t+1}^Tz_{t+1}}{r_t^Tz_t}.
$$

$$
p_{t+1}=z_{t+1}+\beta_tp_t.

$$
Initialize $u_0=0$, $r_0=g$, $z_0=M^{-1}r_0$, $p_0=z_0$. Ordinary CG is recovered with $M=I$.



### 3.3 Deriving the conjugate coefficient explicitly

The next direction must satisfy $p_{t+1}^THp_t=0$. Substitute $p_{t+1}=z_{t+1}+\beta_tp_t$:

$$

0=z_{t+1}^THp_t+\beta_tp_t^THp_t.

$$

The residual recurrence implies

$$

Hp_t=\frac{r_t-r_{t+1}}{\eta_t}.

$$

In exact PCG, $z_{t+1}^Tr_t=0$ by orthogonality in the transformed CG system. Therefore,

$$

\begin{aligned}
\beta_t
&=-\frac{z_{t+1}^THp_t}{p_t^THp_t}\\
&=-\frac{z_{t+1}^T(r_t-r_{t+1})}{\eta_tp_t^THp_t}\\
&=\frac{r_{t+1}^Tz_{t+1}}{r_t^Tz_t}.
\end{aligned}

$$

### 3.4 Convergence bound

The standard CG energy-norm bound applies to the transformed matrix:
$$

\|u_t-u_*\|_H\le2\left(\frac{\sqrt{\kappa(\widetilde H)}-1}{\sqrt{\kappa(\widetilde H)}+1}\right)^t\|u_0-u_*\|_H.

$$
Jacobi preconditioning is inexpensive if the diagonal is available, but it need not improve every matrix. In a general neural network its diagonal estimation has a nonzero cost.

## Perspective 4 — Intermediate Calculations

### 4.1 Matrix-free product: every multiplication

Take $X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}$, $w=(1/4,1/4,1/4)^T$, $v=(2,-1)^T$ and $\alpha=1$.

$$

Xv=\begin{bmatrix}2\\1\\0\end{bmatrix}.

$$

$$

w\odot(Xv)=\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}.

$$

$$

X^T(w\odot(Xv))=
\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}
\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}
=\begin{bmatrix}3/4\\1/4\end{bmatrix}.

$$

$$

Hv=\begin{bmatrix}3/4\\1/4\end{bmatrix}
+\begin{bmatrix}2\\-1\end{bmatrix}
=\boxed{\begin{bmatrix}11/4\\-3/4\end{bmatrix}}.

$$

### 4.2 First Jacobi PCG iteration

For the previous $H$, choose
$$

M=\operatorname{diag}(4,3),\quad z_0=M^{-1}g=(1/4,2/3)^T.

$$
$$
r_0^Tz_0=1/4+4/3=19/12,\qquad
Hp_0=(5/3,9/4)^T.
$$

$$
p_0^THp_0=5/12+3/2=23/12,\qquad \eta_0=19/23.

$$
$$
u_1=\frac{19}{23}\begin{bmatrix}1/4\\2/3\end{bmatrix}
=\begin{bmatrix}19/92\\38/69\end{bmatrix}.
$$

$$
r_1=g-\frac{19}{23}\begin{bmatrix}5/3\\9/4\end{bmatrix}
=\begin{bmatrix}-26/69\\13/92\end{bmatrix}.

$$
The next step uses $z_1=M^{-1}r_1$, followed by the norm-ratio recurrence. In exact arithmetic, CG/PCG terminates in at most $d$ iterations; finite precision may require more.


## Perspective 5 — Mathematical Proof

### 5.1 Positive definiteness

For $v\ne0$,

$$

v^THv=v^TGv+\alpha v^Tv\ge\alpha\|v\|^2>0.

$$

### 5.2 Certified predictive variance theorem

Given an approximate solution $u_t$, define the residual $r_t=g-Hu_t$. Then
$$

r_t=Hu_*-Hu_t=H(u_*-u_t),

$$
so
$$

u_*-u_t=H^{-1}r_t.

$$
Define the quadratic lower estimator
$$

L_t=2g^Tu_t-u_t^THu_t.

$$
Expanding the error and using $g=Hu_*$ yields
$$

\begin{aligned}
s_*^2-L_t
&=u_*^THu_*-2u_*^THu_t+u_t^THu_t\\
&=(u_*-u_t)^TH(u_*-u_t)\\
&=r_t^TH^{-1}r_t.
\end{aligned}

$$
Since the eigenvalues of $H$ are at least $\alpha$, the eigenvalues of $H^{-1}$ are at most $1/\alpha$. Consequently,
$$

0\le r_t^TH^{-1}r_t\le\frac{\|r_t\|^2}{\alpha}.

$$
Therefore
$$

\boxed{L_t\le s_*^2\le U_t=L_t+\frac{\|r_t\|^2}{\alpha}.}

$$
For $L_t>0$,
$$

\frac{s_*^2-L_t}{s_*^2}
\le\frac{U_t-L_t}{L_t}.

$$
A sufficient relative-error stopping rule is
$$

\boxed{\|r_t\|^2/(\alpha L_t)\le\epsilon.}

$$
This is an exact-arithmetic certificate assuming the supplied spectral lower bound is valid. Floating-point implementations recompute the residual before reporting the certificate; they are not interval-arithmetic proofs.


## Perspective 6 — Worked Numerical Examples

### 6.1 Predictive variance interval


Take
$$

H=\begin{bmatrix}4&1\\1&3\end{bmatrix},\qquad g=\begin{bmatrix}1\\2\end{bmatrix},\quad\alpha=1.

$$
The eigenvalues are $(7\pm\sqrt5)/2$, so the lower bound is valid. Inverting the two-dimensional matrix gives
$$

u_*=\frac1{11}\begin{bmatrix}3&-1\\-1&4\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}
=\frac1{11}\begin{bmatrix}1\\7\end{bmatrix},\quad s_*^2=\frac{15}{11}.

$$
After one ordinary CG iteration $u_1=(1/4,1/2)^T$. Then
$$

Hu_1=\begin{bmatrix}3/2\\7/4\end{bmatrix},\qquad
r_1=\begin{bmatrix}-1/2\\1/4\end{bmatrix}.

$$
$$
g^Tu_1=\frac54,\quad u_1^THu_1=\frac38+\frac78=\frac54.
$$

Hence

$$
L_1=\frac54,\quad U_1=\frac54+\frac14+\frac1{16}=\frac{25}{16}.
$$

The true variance $15/11\approx1.363636$ lies in $[1.25,1.5625]$. The certificate width relative to the lower bound is $(5/16)/(5/4)=25\%$, so a 1% tolerance is not yet certified.

### 6.2 Second CG iteration and exact reference

For the preceding two-dimensional example, the first search direction is $p_0=g$. The first step is $\eta_0=5/20=1/4$. With $r_1=(-1/2,1/4)^T$,

$$
\beta_0=\frac{r_1^Tr_1}{r_0^Tr_0}=\frac{5/16}{5}=\frac1{16}.
$$

$$
p_1=r_1+\beta_0p_0=
\begin{bmatrix}-7/16\\3/8\end{bmatrix}.

$$

$$

Hp_1=\begin{bmatrix}-11/8\\11/16\end{bmatrix},
\qquad p_1^THp_1=\frac{55}{64}.

$$

$$

\eta_1=\frac{5/16}{55/64}=\frac4{11}.

$$

$$

u_2=u_1+\eta_1p_1=
\begin{bmatrix}1/11\\7/11\end{bmatrix}.

$$

Then $Hu_2=g$, so $r_2=0$ and both bounds equal $15/11$ in exact arithmetic.

### 6.3 Query-aware budget illustration (hypothetical)

Suppose two candidate methods have validation errors 0.02 and 0.01 and use 20 and 50 HVPs. For a penalty weight $\gamma=0.001$,

$$

J_A=0.02+0.001(20)=0.04,

$$

$$

J_B=0.01+0.001(50)=0.06.

$$

The cheaper candidate wins under this particular objective even though its error is larger. With a strict error requirement of 0.01, only B is feasible. These are pedagogical values, not measured results.

## Perspective 7 — NumPy Implementation

The analytic operator and residual bounds map directly to vector operations. The following NumPy function implements the mathematical recurrence for a diagonal preconditioner, with a final true-residual check. It is an explanatory implementation, not the JavaScript program that produced the archived benchmark.

```python
import numpy as np

def pcg_variance(mv, g, diagonal, alpha=1.0, cap=128, tol=0.01):
    u = np.zeros_like(g, dtype=float)
    r = g.copy()
    z = r / diagonal
    p = z.copy()
    rz = r @ z
    calls = 0
    for _ in range(cap):
        lower = g @ u + u @ r
        if lower > 0 and (r @ r) / alpha <= tol * lower:
            break
        if r @ r == 0:
            break
        hp = mv(p)
        calls += 1
        eta = rz / (p @ hp)
        u += eta * p
        r -= eta * hp
        z = r / diagonal
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    hu = mv(u)
    calls += 1
    r = g - hu
    lower = 2 * (g @ u) - u @ hu
    upper = lower + (r @ r) / alpha
    certified = lower > 0 and upper - lower <= tol * lower
    return lower, upper, calls, certified
```

| Code | Mathematical meaning |
|---|---|
| mv(p) | $Hp_t$ |
| r / diagonal | $M^{-1}r_t$ |
| r @ z | $r_t^Tz_t$ |
| eta | $\eta_t$ |
| r -= eta * hp | $r_{t+1}=r_t-\eta_tHp_t$ |
| lower | $L_t=2g^Tu_t-u_t^THu_t$ |
| upper | $U_t=L_t+\|r_t\|^2/\alpha$ |

The existing [verify.py](../verify.py) provides additional dense reference and matrix-free checks.

## Perspective 8 — PyTorch Verification

Define a quadratic function for fixed SPD H:

$$

f(u)=\frac12u^THu=\frac12\sum_{i,j}u_iH_{ij}u_j.

$$

Differentiating coordinate $\ell$,

$$

\frac{\partial f}{\partial u_\ell}
=\frac12\sum_jH_{\ell j}u_j+\frac12\sum_i u_iH_{i\ell}.

$$

Since H is symmetric,

$$

\nabla f=Hu,\qquad \nabla^2 f=H.

$$

For fixed v,

$$

\nabla_u[(\nabla f)^Tv]=Hv.

$$

```python
import torch
H = torch.tensor([[4., 1.], [1., 3.]], dtype=torch.float64)
u = torch.tensor([0.25, 0.5], dtype=torch.float64, requires_grad=True)
v = torch.tensor([1., 2.], dtype=torch.float64)
f = (u @ H @ u) / 2
grad, = torch.autograd.grad(f, u, create_graph=True)
hvp, = torch.autograd.grad(grad @ v, u)
torch.testing.assert_close(hvp, H @ v)
```

Expected gradient is $(1.5,1.75)^T$ and expected HVP is $(6,7)^T$. The supplied verification script and illustrative snippet have not been executed as part of this document revision; the earlier JavaScript benchmark was executed.

## Perspective 9 — Experimental Analysis

The executed study used five seeds, two dimensions (64 and 256), two base diagonal spectral ratios (100 and 10000), 32 queries per operator, six iteration caps, and two solvers: 7,680 solves with 240 aggregate records.

| Method | Iteration cap | Mean relative variance error | Mean HVP | Certified fraction |
|---|---:|---:|---:|---:|
| CG | 4 | 60.271328% | 5 | 0% |
| CG | 16 | 30.557162% | 17 | 1.25% |
| CG | 64 | 2.022724% | 41.99375 | 50% |
| CG | 128 | 0.124004% | 60.93125 | 75% |
| Jacobi PCG | 4 | 0.0030563% | 2.6828125 | 100% |

All HVP counts include the final true-residual check. No bound violations were observed at the absolute numerical check tolerance of 1e-9. The diagonal preconditioner is deliberately favorable for this synthetic family.

The mean error is

$$

E=\frac1N\sum_{i=1}^N\frac{|L_i-s_{*,i}^2|}{s_{*,i}^2}.

$$

A distinct metric is the fraction certified:

$$

R_{\mathrm{cert}}=\frac1N\sum_{i=1}^N
\mathbf 1\{L_i>0,\ U_i-L_i\le\epsilon L_i\}.

$$

A low mean error is not a per-query guarantee. See [raw results](../results.csv) and [English report](../reports/research_report.md).

## Perspective 10 — Research Limitations and Future Directions

The executed experiment concerns a synthetic diagonal-plus-rank-one SPD family, not neural-network training. Jacobi diagonal construction is cheap for this family and cannot be assumed cheap or effective in a general Transformer. No wall-clock, GPU memory or full Bayesian posterior fidelity claim is made. The mathematical interval is exact-arithmetic; floating-point checks are not rigorous interval arithmetic. The proposed Lanczos, Hutch++ and joint allocation methods below have not been executed.


### Appendix A — Lanczos Ritz residual (proposed)

In exact arithmetic the Lanczos relation is
$$

GQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T.

$$
If $T_mv=\lambda v$, then with $u=Q_mv$,
$$

Gu-\lambda u=Q_m(T_mv-\lambda v)+\beta_mq_{m+1}e_m^Tv
=\beta_mq_{m+1}e_m^Tv.

$$
Hence
$$

\boxed{\|Gu-\lambda u\|_2=|\beta_m e_m^Tv|.}

$$
For symmetric $G$, expand a normalized $u$ in an orthonormal eigenbasis, $u=\sum_j a_j u_j$. Then
$$

\|Gu-\lambda u\|^2=\sum_j a_j^2(\lambda_j-\lambda)^2
\ge \min_j|\lambda_j-\lambda|^2,

$$
since $\sum_j a_j^2=1$. Thus at least one eigenvalue lies within the residual norm of the Ritz value. This does not identify the eigenvalue or bound the eigenvector error without spectral separation. Stop spectral refinement using residual and gap diagnostics; the pilot does not execute Lanczos or claim a spectral stopping guarantee.

### Appendix B — Hutchinson and Hutch++ (proposed)

For independent Rademacher $z$, $\mathbb E[zz^T]=I$. Therefore
$$

\mathbb E[z^TGz]=\operatorname{tr}(G\mathbb E[zz^T])=\operatorname{tr}(G).

$$
Given an orthonormal basis $Q$ estimated using independent sketch probes, let $P=QQ^T$. By cyclic trace invariance,
$$

\operatorname{tr}(G)=\operatorname{tr}(Q^TGQ)+\operatorname{tr}((I-P)G(I-P)).

$$
For independent residual probes $z_s$,
$$

\widehat t=\operatorname{tr}(Q^TGQ)+\frac1M\sum_s z_s^T(I-P)G(I-P)z_s.

$$
Conditional on $Q$, this is unbiased. For symmetric residual $A=(I-P)G(I-P)$, Rademacher variance is
$$

\operatorname{Var}(\widehat t\mid Q)=\frac4M\sum_{i<j}A_{ij}^2.

$$
The sketch-plus-residual decomposition is the principle behind Hutch++. Full Hutch++ comparisons and probe budget optimization are not executed here.

### Appendix C — Query-aware sampling and budget allocation (proposed)

For leading spectral directions $U_k$, let
$$

a_i=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j},\quad b_i=\|(I-U_kU_k^T)g_i\|^2.

$$
Fit a scalar covariance tail using approximate CG targets $r_i^{\mathrm{ref}}$:
$$

c=\arg\min_{0<c\le1/\alpha}\sum_i(a_i+cb_i-r_i^{\mathrm{ref}})^2.

$$
Differentiating gives the unconstrained solution
$$

c_0=\frac{\sum_i b_i(r_i^{\mathrm{ref}}-a_i)}{\sum_i b_i^2}.

$$
If target errors satisfy $|\delta_i|\le e_i$, then before clipping,
$$

|\Delta c|=\left|\frac{\sum_i b_i\delta_i}{\sum_i b_i^2}\right|
\le\frac{\sum_i |b_i|e_i}{\sum_i b_i^2}.

$$
This motivates allocating reference precision preferentially to influential queries. If the denominator vanishes, the tail is unidentified. Clipping to a closed positive interval is nonexpansive, so it cannot increase the difference between two clipped fits.

Define the overall budget
$$

C=m+M_{\mathrm{trace}}+\sum_i t_i+C_{\mathrm{checks}},

$$
counting operator products for spectral construction, probes, reference solves and diagnostics. Include preconditioner construction, memory, and wall time separately. A possible optimization is
$$

\min_{k,M,\{t_i\}} E_{\mathrm{val}}+\gamma C
\quad\text{or}\quad \min E_{\mathrm{val}}\ \text{s.t.}\ C\le B.

$$
Use independent tail-fitting, rank-selection and test queries. No claim of optimal allocation is made: this experiment tests only adaptive solve stopping and Jacobi PCG.

### Appendix D — Full-network Transformer GGN (proposed)

For nonlinear binary logits $f_\theta(x_i)$, let $j_i=\nabla_\theta f_\theta(x_i)$. The chain and product rules give
$$

\nabla^2J=\sum_i[p_i(1-p_i)j_ij_i^T+(p_i-y_i)\nabla^2f_\theta(x_i)].

$$
Discarding the residual-weighted term yields the PSD generalized Gauss–Newton approximation $G=J_f^TWJ_f$. Then
$$

Hv=J_f^T[W(J_fv)]+\alpha v.

$$
For multiclass softmax, $W_i=\operatorname{diag}(p_i)-p_ip_i^T$ follows from $\partial p_a/\partial z_b=p_a(\delta_{ab}-p_b)$. The predictive logit covariance is $J_*H^{-1}J_*^T$. The scalar certificate can be applied to fixed logit contrasts; entrywise covariance certification requires additional analysis, e.g. polarization. Real Transformer, MNIST and Fashion-MNIST experiments are not run here.

### Appendix E — Executed synthetic operator and analytic oracle

The benchmark uses $H=D+vv^T$, with $D=\operatorname{diag}(d_i)$, $d_i\ge1$ and $v$ a random vector. Therefore $H\succeq I$ and the valid lower bound is $\alpha=1$. The matrix-free operation is
$$

Hx=D x+v(v^Tx).

$$
The Jacobi diagonal is $M_{ii}=d_i+v_i^2$ and is supplied analytically. Derive the inverse by Sherman–Morrison:
$$

H^{-1}=D^{-1}-\frac{D^{-1}vv^TD^{-1}}{1+v^TD^{-1}v}.

$$
Multiplication by $D+vv^T$ verifies identity. Taking the query quadratic form yields the exact reference
$$

\boxed{s_*^2=\sum_i g_i^2/d_i-\frac{(\sum_i g_iv_i/d_i)^2}{1+\sum_i v_i^2/d_i}.}
$$
This design deliberately favors Jacobi because most spectral anisotropy is diagonal; conclusions cannot be generalized to dense rotated or neural curvature without further tests.
