# Experiment 06 — Budget-Aware Matrix-Free Bayesian Inference

## Mathematical research chapter

This chapter follows ten complementary mathematical research perspectives. It distinguishes exact-arithmetic proofs, worked examples, executed synthetic experiments, and proposed neural-network extensions.

## Perspective 1 — Mathematical Definition

### 1.1 Bayesian inference and the local Gaussian posterior

Given a dataset $D$ and model parameters $\theta$, Bayes' theorem states

```math
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}.
```

Assume an isotropic Gaussian prior with precision $\alpha>0$:

```math
p(\theta)=\left(\frac{\alpha}{2\pi}\right)^{d/2}
\exp\left(-\frac{\alpha}{2}\theta^T\theta\right).
```

Take negative logarithms and discard terms independent of $\theta$:

```math
\begin{aligned}
F(\theta)
&=-\log p(\theta\mid D)+C\\
&=-\log p(D\mid\theta)-\log p(\theta)+C'\\
&=J(\theta)+\frac{\alpha}{2}\theta^T\theta+C''.
\end{aligned}
```

The MAP estimate minimizes this objective. At a stationary MAP, second-order Taylor expansion gives

```math
F(\theta_{\mathrm{MAP}}+\delta)\approx
F(\theta_{\mathrm{MAP}})+\frac12\delta^TH\delta.
```

For positive definite posterior curvature $H$, the corresponding Laplace approximation is

```math
p(\theta\mid D)\approx\mathcal N(\theta_{\mathrm{MAP}},H^{-1}).
```

For an approximate positive semidefinite likelihood curvature $G$, define $H=G+\alpha I$. For a fixed predictive gradient $g$, the target is the local linearized latent variance:

```math
s_{\ast}^2=g^TH^{-1}g.
```

### 1.2 Budget-aware objective

A general research objective is to minimize predictive error subject to a curvature-product budget:

```math
\min_{k,M,\{t_i\}} E_{\mathrm{val}}(k,M,\{t_i\})
\quad\text{subject to}\quad C_{\mathrm{HVP}}\le B.
```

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

```math
J_i=-y_i\log p_i-(1-y_i)\log(1-p_i).
```

Differentiate with respect to the predicted probability:

```math
\begin{aligned}
\frac{\partial J_i}{\partial p_i}
&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\\
&=\frac{-y_i(1-p_i)+(1-y_i)p_i}{p_i(1-p_i)}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}.
\end{aligned}
```

The sigmoid derivative follows directly:

```math
\begin{aligned}
\frac{dp_i}{dz_i}
&=\frac{e^{-z_i}}{(1+e^{-z_i})^2}\\
&=p_i(1-p_i).
\end{aligned}
```

Because $\partial z_i/\partial\theta_j=x_{ij}$, multiply the three chain-rule terms:

```math
\begin{aligned}
\frac{\partial J_i}{\partial\theta_j}
&=\frac{\partial J_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}
\frac{\partial z_i}{\partial\theta_j}\\
&=\frac{p_i-y_i}{p_i(1-p_i)}p_i(1-p_i)x_{ij}\\
&=(p_i-y_i)x_{ij}.
\end{aligned}
```

Sum over examples and add the prior derivative:

```math
\frac{\partial F}{\partial\theta_j}
=\sum_i(p_i-y_i)x_{ij}+\alpha\theta_j.
```

Differentiate with respect to another coordinate:

```math
\begin{aligned}
H_{j\ell}
&=\sum_i x_{ij}\frac{\partial p_i}{\partial\theta_\ell}
+\alpha\delta_{j\ell}\\
&=\sum_i x_{ij}p_i(1-p_i)x_{i\ell}+\alpha\delta_{j\ell}.
\end{aligned}
```

Let $w_i=p_i(1-p_i)$ and $W=\operatorname{diag}(w)$. In matrix form,

```math
\boxed{H=X^TWX+\alpha I.}
```

Associativity gives

```math
\begin{aligned}
Hv&=(X^TWX+\alpha I)v\\
&=X^TW(Xv)+\alpha v\\
&=\boxed{X^T(w\odot(Xv))+\alpha v}.
\end{aligned}
```

No dense Hessian is required for this frozen logistic head. The executed experiment uses synthetic SPD operators rather than a trained neural model.

### 3.2 Preconditioned Conjugate Gradient (PCG): complete derivation

**Step 1 — State the linear system.**

We seek the vector $u$ satisfying

```math
Hu=g.
```

Here $H$ is symmetric positive definite (SPD), and $g$ is the predictive gradient.

Let $M$ be an SPD preconditioner. Introduce a new variable $z$:

```math
u=M^{-1/2}z.
```

Substitute into the original equation:

```math
HM^{-1/2}z=g.
```

Multiply both sides by the same matrix on the left:

```math
M^{-1/2}HM^{-1/2}z=M^{-1/2}g.
```

Define the transformed system:

```math
\widetilde H=M^{-1/2}HM^{-1/2},
\qquad
\widetilde g=M^{-1/2}g.
```

Hence

```math
\boxed{\widetilde H z=\widetilde g.}
```

**Step 2 — Prove that the transformed matrix is SPD.**

For every nonzero vector $v$,

```math
\begin{aligned}
v^T\widetilde H v
&=v^TM^{-1/2}HM^{-1/2}v\\
&=(M^{-1/2}v)^TH(M^{-1/2}v)\\
&>0.
\end{aligned}
```

The last inequality follows because $H$ is SPD and $M^{-1/2}$ is invertible. The transformed matrix is also symmetric, so ordinary CG can be applied to it.

**Step 3 — Obtain the residual and preconditioned residual.**

At iteration $t$, define

```math
r_t=g-Hu_t.
```

The transformed residual is

```math
\widetilde r_t=M^{-1/2}r_t.
```

Its squared norm is

```math
\begin{aligned}
\|\widetilde r_t\|_2^2
&=\widetilde r_t^T\widetilde r_t\\
&=r_t^TM^{-1/2}M^{-1/2}r_t\\
&=r_t^TM^{-1}r_t.
\end{aligned}
```

Define the preconditioned residual $z_t=M^{-1}r_t$. Then

```math
\boxed{\|\widetilde r_t\|_2^2=r_t^Tz_t.}
```

The iteration subscript distinguishes this preconditioned residual from the transformed unknown $z$ in Step 1.

**Step 4 — Construct the quadratic objective.**

```math
f(u)=\frac12u^THu-g^Tu.
```

Since $H=H^T$,

```math
\nabla f(u)=Hu-g.
```

Setting the gradient equal to zero gives the original linear system.

Along search direction $p_t$, let the proposed next point be $u_t+\eta p_t$. Expand the quadratic:

```math
\begin{aligned}
f(u_t+\eta p_t)
&=\frac12(u_t+\eta p_t)^TH(u_t+\eta p_t)\\
&\quad-g^T(u_t+\eta p_t)\\
&=\frac12u_t^THu_t+\eta p_t^THu_t\\
&\quad+\frac{\eta^2}{2}p_t^THp_t-g^Tu_t-\eta g^Tp_t\\
&=f(u_t)-\eta p_t^Tr_t+\frac{\eta^2}{2}p_t^THp_t.
\end{aligned}
```

**Step 5 — Differentiate with respect to the step length.**

```math
\frac{d}{d\eta}f(u_t+\eta p_t)
=-p_t^Tr_t+\eta p_t^THp_t.
```

Set the derivative to zero:

```math
\eta p_t^THp_t=p_t^Tr_t.
```

Because transformed CG has residual orthogonality, $p_t^Tr_t=r_t^Tz_t$ in exact arithmetic. Therefore,

```math
\boxed{\eta_t=\frac{r_t^Tz_t}{p_t^THp_t}.}
```

The second derivative is positive for a nonzero direction:

```math
\frac{d^2}{d\eta^2}f(u_t+\eta p_t)=p_t^THp_t>0.
```

Thus the step minimizes the quadratic along that direction.

**Step 6 — Update the approximate solution.**

```math
u_{t+1}=u_t+\eta_tp_t.
```

Derive the new residual by substitution:

```math
\begin{aligned}
r_{t+1}
&=g-Hu_{t+1}\\
&=g-H(u_t+\eta_tp_t)\\
&=g-Hu_t-\eta_tHp_t\\
&=\boxed{r_t-\eta_tHp_t.}
\end{aligned}
```

Apply the preconditioner:

```math
z_{t+1}=M^{-1}r_{t+1}.
```

The conjugate coefficient and next direction are derived in Section 3.3.

Initialization is $u_0=0$, $r_0=g$, $z_0=M^{-1}r_0$, $p_0=z_0$. With $M=I$, the algorithm reduces to ordinary CG.

### 3.3 Derivation of the conjugate coefficient

**Step 1 — Impose conjugacy.**

We want the next search direction to satisfy

```math
p_{t+1}^THp_t=0.
```

Write it as

```math
p_{t+1}=z_{t+1}+\beta_tp_t.
```

Substitution gives

```math
\begin{aligned}
0&=(z_{t+1}+\beta_tp_t)^THp_t\\
&=z_{t+1}^THp_t+\beta_tp_t^THp_t.
\end{aligned}
```

Solve for the coefficient:

```math
\beta_t=-\frac{z_{t+1}^THp_t}{p_t^THp_t}.
```

**Step 2 — Substitute the residual recurrence.**

```math
r_{t+1}=r_t-\eta_tHp_t
\quad\Longrightarrow\quad
Hp_t=\frac{r_t-r_{t+1}}{\eta_t}.
```

Thus

```math
\begin{aligned}
\beta_t
&=-\frac{z_{t+1}^T(r_t-r_{t+1})}{\eta_tp_t^THp_t}\\
&=\frac{z_{t+1}^Tr_{t+1}-z_{t+1}^Tr_t}{\eta_tp_t^THp_t}.
\end{aligned}
```

**Step 3 — Use orthogonality.**

In exact PCG, transformed residuals are orthogonal:

```math
z_{t+1}^Tr_t=r_{t+1}^TM^{-1}r_t=0.
```

From the step-length formula,

```math
\eta_tp_t^THp_t=r_t^Tz_t.
```

Therefore,

```math
\boxed{\beta_t=\frac{r_{t+1}^Tz_{t+1}}{r_t^Tz_t}.}
```

The final search-direction update is

```math
\boxed{p_{t+1}=z_{t+1}+\beta_tp_t.}
```

### 3.4 Convergence bound

For SPD posterior precision, define the energy norm and condition number:

```math
\|v\|_H=\sqrt{v^THv},
\qquad
\kappa(\widetilde H)=\frac{\lambda_{\max}(\widetilde H)}{\lambda_{\min}(\widetilde H)}.
```

The standard CG convergence theorem applied to the transformed system yields

```math
\boxed{
\|u_t-u_{\ast}\|_H
\le 2\left(\frac{\sqrt{\kappa(\widetilde H)}-1}{\sqrt{\kappa(\widetilde H)}+1}\right)^t
\|u_0-u_{\ast}\|_H.
}
```

The energy norms of the original and transformed errors coincide because, with transformed error $e_z$ and original error $e_u=M^{-1/2}e_z$,

```math
e_u^THe_u=e_z^TM^{-1/2}HM^{-1/2}e_z=e_z^T\widetilde H e_z.
```

For illustration, when the condition number is 100, the contraction factor is

```math
\frac{\sqrt{100}-1}{\sqrt{100}+1}=\frac9{11}\approx0.8182.
```

If preconditioning reduces the condition number to 5, it becomes

```math
\frac{\sqrt5-1}{\sqrt5+1}\approx0.3820.
```

These are theoretical bounds, not measured convergence rates. Jacobi preconditioning is not guaranteed to improve every matrix.

## Perspective 4 — Intermediate Calculations

### 4.1 Matrix-free Hessian-vector product

Given the feature matrix, weights, direction and prior precision,

```math
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},
\quad
w=\begin{bmatrix}1/4\\1/4\\1/4\end{bmatrix},
\quad
v=\begin{bmatrix}2\\-1\end{bmatrix},
\quad \alpha=1.
```

**Step 1 — Compute the feature-direction product.**

```math
\begin{aligned}
Xv
&=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}
\begin{bmatrix}2\\-1\end{bmatrix}\\
&=\begin{bmatrix}1(2)+0(-1)\\1(2)+1(-1)\\1(2)+2(-1)\end{bmatrix}\\
&=\begin{bmatrix}2\\1\\0\end{bmatrix}.
\end{aligned}
```

**Step 2 — Multiply elementwise by the weights.**

```math
w\odot(Xv)=
\begin{bmatrix}(1/4)(2)\\(1/4)(1)\\(1/4)(0)\end{bmatrix}
=\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}.
```

**Step 3 — Multiply by the transposed feature matrix.**

```math
\begin{aligned}
X^T(w\odot(Xv))
&=\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}
\begin{bmatrix}1/2\\1/4\\0\end{bmatrix}\\
&=\begin{bmatrix}1/2+1/4+0\\0+1/4+0\end{bmatrix}\\
&=\begin{bmatrix}3/4\\1/4\end{bmatrix}.
\end{aligned}
```

**Step 4 — Add the prior term.**

```math
\begin{aligned}
Hv&=X^T(w\odot(Xv))+\alpha v\\
&=\begin{bmatrix}3/4\\1/4\end{bmatrix}
+\begin{bmatrix}2\\-1\end{bmatrix}\\
&=\boxed{\begin{bmatrix}11/4\\-3/4\end{bmatrix}}.
\end{aligned}
```

### 4.2 Jacobi PCG: first iteration by hand

Use

```math
H=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\qquad
g=\begin{bmatrix}1\\2\end{bmatrix}.
```

**Step 1 — Construct the diagonal preconditioner.**

```math
M=\begin{bmatrix}4&0\\0&3\end{bmatrix},
\qquad
M^{-1}=\begin{bmatrix}1/4&0\\0&1/3\end{bmatrix}.
```

**Step 2 — Initialize the residual and search direction.**

```math
u_0=\begin{bmatrix}0\\0\end{bmatrix},
\qquad
r_0=g-Hu_0=\begin{bmatrix}1\\2\end{bmatrix}.
```

```math
z_0=M^{-1}r_0=
\begin{bmatrix}1/4\\2/3\end{bmatrix},
\qquad p_0=z_0.
```

**Step 3 — Compute the numerator of the step length.**

```math
r_0^Tz_0=1(1/4)+2(2/3)=\frac14+\frac43=\frac{19}{12}.
```

**Step 4 — Compute the denominator.**

```math
Hp_0=
\begin{bmatrix}4&1\\1&3\end{bmatrix}
\begin{bmatrix}1/4\\2/3\end{bmatrix}
=\begin{bmatrix}5/3\\9/4\end{bmatrix}.
```

```math
p_0^THp_0=\frac14\cdot\frac53+\frac23\cdot\frac94
=\frac5{12}+\frac32=\frac{23}{12}.
```

**Step 5 — Calculate the step length.**

```math
\eta_0=\frac{19/12}{23/12}=\frac{19}{23}.
```

**Step 6 — Update the approximate solution.**

```math
u_1=u_0+\eta_0p_0
=\begin{bmatrix}19/92\\38/69\end{bmatrix}.
```

**Step 7 — Calculate the new residual.**

```math
\begin{aligned}
r_1&=r_0-\eta_0Hp_0\\
&=\begin{bmatrix}1\\2\end{bmatrix}
-\frac{19}{23}\begin{bmatrix}5/3\\9/4\end{bmatrix}\\
&=\begin{bmatrix}1-95/69\\2-171/92\end{bmatrix}\\
&=\boxed{\begin{bmatrix}-26/69\\13/92\end{bmatrix}}.
\end{aligned}
```

**Step 8 — Apply the preconditioner again.**

```math
z_1=M^{-1}r_1
=\begin{bmatrix}-13/138\\13/276\end{bmatrix}.
```

Then compute the next conjugate coefficient using Section 3.3 and form the next search direction. In exact arithmetic the two-dimensional system requires at most two nondegenerate CG/PCG iterations.

## Perspective 5 — Mathematical Proof

### 5.1 Positive definiteness of the posterior precision

Assume $G$ is positive semidefinite and $\alpha>0$.

```math
H=G+\alpha I.
```

For nonzero $v$,

```math
\begin{aligned}
v^THv&=v^T(G+\alpha I)v\\
&=v^TGv+\alpha v^Tv\\
&\ge\alpha\|v\|_2^2\\
&>0.
\end{aligned}
```

Consequently, $H$ is SPD, invertible and has eigenvalues at least $\alpha$.

### 5.2 Certified predictive variance theorem

**Step 1 — Define the exact solution and target variance.**

```math
Hu_{\ast}=g,
\qquad u_{\ast}=H^{-1}g,
\qquad s_{\ast}^2=g^TH^{-1}g.
```

**Step 2 — Relate the residual to the solution error.**

```math
\begin{aligned}
r_t&=g-Hu_t\\
&=Hu_{\ast}-Hu_t\\
&=H(u_{\ast}-u_t).
\end{aligned}
```

Multiply by the inverse of $H$:

```math
\boxed{u_{\ast}-u_t=H^{-1}r_t.}
```

**Step 3 — Define the lower estimator.**

```math
L_t=2g^Tu_t-u_t^THu_t.
```

**Step 4 — Complete the square.**

```math
\begin{aligned}
s_{\ast}^2-L_t
&=g^TH^{-1}g-2g^Tu_t+u_t^THu_t\\
&=u_{\ast}^THu_{\ast}-2u_{\ast}^THu_t+u_t^THu_t\\
&=(u_{\ast}-u_t)^TH(u_{\ast}-u_t)\\
&=(H^{-1}r_t)^TH(H^{-1}r_t)\\
&=r_t^TH^{-1}r_t.
\end{aligned}
```

Since the inverse of an SPD matrix is SPD,

```math
s_{\ast}^2-L_t\ge0.
```

This proves that $L_t$ is a lower bound.

**Step 5 — Establish the upper bound using eigenvalues.**

Write the eigendecomposition of the precision matrix:

```math
H=Q\Lambda Q^T,
\qquad Q^TQ=I,
\qquad \lambda_j\ge\alpha.
```

Its inverse is

```math
H^{-1}=Q\Lambda^{-1}Q^T.
```

Let $a=Q^Tr_t$. Then

```math
\begin{aligned}
r_t^TH^{-1}r_t
&=a^T\Lambda^{-1}a\\
&=\sum_{j=1}^d\frac{a_j^2}{\lambda_j}\\
&\le\sum_{j=1}^d\frac{a_j^2}{\alpha}\\
&=\frac{\|r_t\|_2^2}{\alpha}.
\end{aligned}
```

Combining the lower and upper bounds yields

```math
\boxed{
L_t\le s_{\ast}^2\le U_t,
\qquad U_t=L_t+\frac{\|r_t\|_2^2}{\alpha}.
}
```

**Step 6 — Derive the stopping criterion.**

If $L_t>0$, then $s_{\ast}^2\ge L_t>0$, and

```math
\begin{aligned}
\frac{|s_{\ast}^2-L_t|}{s_{\ast}^2}
&=\frac{s_{\ast}^2-L_t}{s_{\ast}^2}\\
&\le\frac{U_t-L_t}{L_t}\\
&=\frac{\|r_t\|_2^2}{\alpha L_t}.
\end{aligned}
```

For a requested tolerance $\epsilon>0$, a sufficient stopping rule is

```math
\boxed{\frac{\|r_t\|_2^2}{\alpha L_t}\le\epsilon.}
```

This certifies the relative error of the lower estimator in exact arithmetic under the stated spectral assumption. The numerical implementation recomputes the true residual at the end; it is not a rigorous floating-point interval-arithmetic proof.

## Perspective 6 — Worked Numerical Examples

### 6.1 Predictive variance interval after one CG iteration

Given

```math
H=\begin{bmatrix}4&1\\1&3\end{bmatrix},
\qquad
g=\begin{bmatrix}1\\2\end{bmatrix},
\qquad \alpha=1.
```

**Step 1 — Verify the spectral lower bound.**

```math
\begin{aligned}
\det(H-\lambda I)
&=(4-\lambda)(3-\lambda)-1\\
&=\lambda^2-7\lambda+11.
\end{aligned}
```

Solving the quadratic gives

```math
\lambda_{1,2}=\frac{7\pm\sqrt5}{2}.
```

The smaller eigenvalue is approximately 2.382, so the lower bound of 1 is valid.

**Step 2 — Compute the exact reference.**

```math
\det H=4(3)-1(1)=11.
```

```math
H^{-1}=\frac1{11}\begin{bmatrix}3&-1\\-1&4\end{bmatrix}.
```

```math
u_{\ast}=H^{-1}g=\frac1{11}
\begin{bmatrix}3-2\\-1+8\end{bmatrix}
=\begin{bmatrix}1/11\\7/11\end{bmatrix}.
```

```math
s_{\ast}^2=g^Tu_{\ast}=\frac1{11}+\frac{14}{11}
=\boxed{\frac{15}{11}\approx1.363636}.
```

**Step 3 — Perform the first ordinary CG iteration.**

```math
u_0=\begin{bmatrix}0\\0\end{bmatrix},
\qquad r_0=p_0=g.
```

```math
Hp_0=\begin{bmatrix}6\\7\end{bmatrix}.
```

```math
\eta_0=\frac{r_0^Tr_0}{p_0^THp_0}
=\frac{1^2+2^2}{1(6)+2(7)}
=\frac5{20}=\frac14.
```

```math
u_1=u_0+\eta_0p_0
=\begin{bmatrix}1/4\\1/2\end{bmatrix}.
```

```math
Hu_1=\begin{bmatrix}3/2\\7/4\end{bmatrix},
\qquad
r_1=g-Hu_1=\begin{bmatrix}-1/2\\1/4\end{bmatrix}.
```

**Step 4 — Compute the lower bound.**

```math
g^Tu_1=1(1/4)+2(1/2)=\frac54.
```

```math
u_1^THu_1=\frac14\cdot\frac32+\frac12\cdot\frac74
=\frac38+\frac78=\frac54.
```

```math
L_1=2\left(\frac54\right)-\frac54=\boxed{\frac54}.
```

**Step 5 — Compute the upper bound.**

```math
\|r_1\|_2^2=\left(-\frac12\right)^2+
\left(\frac14\right)^2=\frac5{16}.
```

```math
U_1=L_1+\frac{\|r_1\|_2^2}{\alpha}
=\frac54+\frac5{16}=\boxed{\frac{25}{16}}.
```

Therefore,

```math
\boxed{1.25\le\frac{15}{11}\le1.5625}.
```

**Step 6 — Check the stopping criterion.**

```math
\frac{U_1-L_1}{L_1}
=\frac{5/16}{5/4}=\frac14=25\%.
```

The requested tolerance is 1%, so the first iteration is not yet certified.

### 6.2 Second ordinary CG iteration

Continue the same ordinary CG example (not the PCG example in Section 4.2).

**Step 1 — Compute the conjugate coefficient.**

```math
\beta_0=\frac{r_1^Tr_1}{r_0^Tr_0}
=\frac{5/16}{5}=\frac1{16}.
```

**Step 2 — Calculate the new search direction.**

```math
\begin{aligned}
p_1&=r_1+\beta_0p_0\\
&=\begin{bmatrix}-1/2\\1/4\end{bmatrix}
+\frac1{16}\begin{bmatrix}1\\2\end{bmatrix}\\
&=\begin{bmatrix}-7/16\\3/8\end{bmatrix}.
\end{aligned}
```

**Step 3 — Compute the matrix-vector product.**

```math
\begin{aligned}
Hp_1&=\begin{bmatrix}4&1\\1&3\end{bmatrix}
\begin{bmatrix}-7/16\\3/8\end{bmatrix}\\
&=\begin{bmatrix}-28/16+6/16\\-7/16+18/16\end{bmatrix}\\
&=\begin{bmatrix}-11/8\\11/16\end{bmatrix}.
\end{aligned}
```

**Step 4 — Compute the step length.**

```math
p_1^THp_1=
\frac{77}{128}+\frac{33}{128}
=\frac{55}{64}.
```

```math
\eta_1=\frac{5/16}{55/64}
=\frac5{16}\cdot\frac{64}{55}
=\frac4{11}.
```

**Step 5 — Update the solution.**

```math
\begin{aligned}
u_2&=u_1+\eta_1p_1\\
&=\begin{bmatrix}1/4\\1/2\end{bmatrix}
+\frac4{11}\begin{bmatrix}-7/16\\3/8\end{bmatrix}\\
&=\begin{bmatrix}1/4-7/44\\1/2+3/22\end{bmatrix}\\
&=\boxed{\begin{bmatrix}1/11\\7/11\end{bmatrix}}.
\end{aligned}
```

**Step 6 — Verify the result.**

```math
Hu_2=
\begin{bmatrix}(4+7)/11\\(1+21)/11\end{bmatrix}
=\begin{bmatrix}1\\2\end{bmatrix}=g.
```

The residual is zero:

```math
r_2=g-Hu_2=\begin{bmatrix}0\\0\end{bmatrix}.
```

Both variance bounds now coincide with the exact reference:

```math
\boxed{L_2=U_2=s_{\ast}^2=\frac{15}{11}.}
```

The stopping condition is satisfied in exact arithmetic.

### 6.3 Query-aware budget optimization: worked illustration

Let the budget-penalized objective be

```math
J=E_{\mathrm{val}}+\gamma C_{\mathrm{HVP}}.
```

Here the validation error is dimensionless, the cost is a count of curvature-vector products, and the positive coefficient $\gamma$ converts one product into an error-equivalent penalty.

Consider two hypothetical configurations:

| Candidate | Validation relative error | HVP cost |
|---|---:|---:|
| A | 0.02 | 20 |
| B | 0.01 | 50 |

Set $\gamma=0.001$.

**Step 1 — Calculate the objective of candidate A.**

```math
\begin{aligned}
J_A&=E_A+\gamma C_A\\
&=0.02+0.001(20)\\
&=0.02+0.02\\
&=\boxed{0.04}.
\end{aligned}
```

**Step 2 — Calculate the objective of candidate B.**

```math
\begin{aligned}
J_B&=E_B+\gamma C_B\\
&=0.01+0.001(50)\\
&=0.01+0.05\\
&=\boxed{0.06}.
\end{aligned}
```

Under the chosen penalty, candidate A is preferable because its objective is smaller.

**Step 3 — Derive the break-even cost penalty.**

Set the two objectives equal:

```math
0.02+20\gamma=0.01+50\gamma.
```

Collect terms:

```math
0.01=30\gamma.
```

Therefore,

```math
\boxed{\gamma_*=\frac{0.01}{30}\approx0.000333333.}
```

For nonnegative penalty weights below this threshold, B has the smaller objective; above it, A does. At equality, they tie.

**Step 4 — Compare with a hard accuracy constraint.**

If the required validation error is at most 1%,

```math
E_{\mathrm{val}}\le0.01,
```

only candidate B is feasible among these two choices. If the strict budget is 30 HVPs, only A is feasible. These are illustrative calculations, not measured experimental results.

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

```math
f(u)=\frac12u^THu=\frac12\sum_{i,j}u_iH_{ij}u_j.
```

Differentiating coordinate $\ell$,

```math
\frac{\partial f}{\partial u_\ell}
=\frac12\sum_jH_{\ell j}u_j+\frac12\sum_i u_iH_{i\ell}.
```

Since H is symmetric,

```math
\nabla f=Hu,\qquad \nabla^2 f=H.
```

For fixed v,

```math
\nabla_u[(\nabla f)^Tv]=Hv.
```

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

```math
E=\frac1N\sum_{i=1}^N\frac{|L_i-s_{*,i}^2|}{s_{*,i}^2}.
```

A distinct metric is the fraction certified:

```math
R_{\mathrm{cert}}=\frac1N\sum_{i=1}^N
\mathbf 1\{L_i>0,\ U_i-L_i\le\epsilon L_i\}.
```

A low mean error is not a per-query guarantee. See [raw results](../results.csv) and [English report](../reports/research_report.md).

## Perspective 10 — Research Limitations and Future Directions

The executed experiment concerns a synthetic diagonal-plus-rank-one SPD family, not neural-network training. Jacobi diagonal construction is cheap for this family and cannot be assumed cheap or effective in a general Transformer. No wall-clock, GPU memory or full Bayesian posterior fidelity claim is made. The mathematical interval is exact-arithmetic; floating-point checks are not rigorous interval arithmetic. The proposed Lanczos, Hutch++ and joint allocation methods below have not been executed.

### Appendix A — Lanczos Ritz residual (proposed)

In exact arithmetic the Lanczos relation is

```math
GQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T.
```

If $T_mv=\lambda v$, then with $u=Q_mv$,

```math
Gu-\lambda u=Q_m(T_mv-\lambda v)+\beta_mq_{m+1}e_m^Tv
=\beta_mq_{m+1}e_m^Tv.
```

Hence

```math
\boxed{\|Gu-\lambda u\|_2=|\beta_m e_m^Tv|.}
```

For symmetric $G$, expand a normalized $u$ in an orthonormal eigenbasis, $u=\sum_j a_j u_j$. Then

```math
\|Gu-\lambda u\|^2=\sum_j a_j^2(\lambda_j-\lambda)^2
\ge \min_j|\lambda_j-\lambda|^2,
```

since $\sum_j a_j^2=1$. Thus at least one eigenvalue lies within the residual norm of the Ritz value. This does not identify the eigenvalue or bound the eigenvector error without spectral separation. Stop spectral refinement using residual and gap diagnostics; the pilot does not execute Lanczos or claim a spectral stopping guarantee.

### Appendix B — Hutchinson and Hutch++ (proposed)

For independent Rademacher $z$, $\mathbb E[zz^T]=I$. Therefore

```math
\mathbb E[z^TGz]=\operatorname{tr}(G\mathbb E[zz^T])=\operatorname{tr}(G).
```

Given an orthonormal basis $Q$ estimated using independent sketch probes, let $P=QQ^T$. By cyclic trace invariance,

```math
\operatorname{tr}(G)=\operatorname{tr}(Q^TGQ)+\operatorname{tr}((I-P)G(I-P)).
```

For independent residual probes $z_s$,

```math
\widehat t=\operatorname{tr}(Q^TGQ)+\frac1M\sum_s z_s^T(I-P)G(I-P)z_s.
```

Conditional on $Q$, this is unbiased. For symmetric residual $A=(I-P)G(I-P)$, Rademacher variance is

```math
\operatorname{Var}(\widehat t\mid Q)=\frac4M\sum_{i<j}A_{ij}^2.
```

The sketch-plus-residual decomposition is the principle behind Hutch++. Full Hutch++ comparisons and probe budget optimization are not executed here.

### Appendix C — Query-aware sampling and budget allocation (proposed)

For leading spectral directions $U_k$, let

```math
a_i=\sum_{j=1}^k\frac{(u_j^Tg_i)^2}{\alpha+\lambda_j},\quad b_i=\|(I-U_kU_k^T)g_i\|^2.
```

Fit a scalar covariance tail using approximate CG targets $r_i^{\mathrm{ref}}$:

```math
c=\arg\min_{0<c\le1/\alpha}\sum_i(a_i+cb_i-r_i^{\mathrm{ref}})^2.
```

Differentiating gives the unconstrained solution

```math
c_0=\frac{\sum_i b_i(r_i^{\mathrm{ref}}-a_i)}{\sum_i b_i^2}.
```

If target errors satisfy $|\delta_i|\le e_i$, then before clipping,

```math
|\Delta c|=\left|\frac{\sum_i b_i\delta_i}{\sum_i b_i^2}\right|
\le\frac{\sum_i |b_i|e_i}{\sum_i b_i^2}.
```

This motivates allocating reference precision preferentially to influential queries. If the denominator vanishes, the tail is unidentified. Clipping to a closed positive interval is nonexpansive, so it cannot increase the difference between two clipped fits.

Define the overall budget

```math
C=m+M_{\mathrm{trace}}+\sum_i t_i+C_{\mathrm{checks}},
```

counting operator products for spectral construction, probes, reference solves and diagnostics. Include preconditioner construction, memory, and wall time separately. A possible optimization is

```math
\min_{k,M,\{t_i\}} E_{\mathrm{val}}+\gamma C
\quad\text{or}\quad \min E_{\mathrm{val}}\ \text{s.t.}\ C\le B.
```

Use independent tail-fitting, rank-selection and test queries. No claim of optimal allocation is made: this experiment tests only adaptive solve stopping and Jacobi PCG.

### Appendix D — Full-network Transformer GGN (proposed)

For nonlinear binary logits $f_\theta(x_i)$, let $j_i=\nabla_\theta f_\theta(x_i)$. The chain and product rules give

```math
\nabla^2J=\sum_i[p_i(1-p_i)j_ij_i^T+(p_i-y_i)\nabla^2f_\theta(x_i)].
```

Discarding the residual-weighted term yields the PSD generalized Gauss–Newton approximation $G=J_f^TWJ_f$. Then

```math
Hv=J_f^T[W(J_fv)]+\alpha v.
```

For multiclass softmax, $W_i=\operatorname{diag}(p_i)-p_ip_i^T$ follows from $\partial p_a/\partial z_b=p_a(\delta_{ab}-p_b)$. The predictive logit covariance is $J_*H^{-1}J_*^T$. The scalar certificate can be applied to fixed logit contrasts; entrywise covariance certification requires additional analysis, e.g. polarization. Real Transformer, MNIST and Fashion-MNIST experiments are not run here.

### Appendix E — Executed synthetic operator and analytic oracle

The benchmark uses $H=D+vv^T$, with $D=\operatorname{diag}(d_i)$, $d_i\ge1$ and $v$ a random vector. Therefore $H\succeq I$ and the valid lower bound is $\alpha=1$. The matrix-free operation is

```math
Hx=D x+v(v^Tx).
```

The Jacobi diagonal is $M_{ii}=d_i+v_i^2$ and is supplied analytically. Derive the inverse by Sherman–Morrison:

```math
H^{-1}=D^{-1}-\frac{D^{-1}vv^TD^{-1}}{1+v^TD^{-1}v}.
```

Multiplication by $D+vv^T$ verifies identity. Taking the query quadratic form yields the exact reference

```math
\boxed{s_{\ast}^2=\sum_i g_i^2/d_i-\frac{(\sum_i g_iv_i/d_i)^2}{1+\sum_i v_i^2/d_i}.}
```

This design deliberately favors Jacobi because most spectral anisotropy is diagonal; conclusions cannot be generalized to dense rotated or neural curvature without further tests.
