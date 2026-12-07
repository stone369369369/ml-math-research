# Budget-aware matrix-free Bayesian inference: detailed mathematical derivations

## 1. Definitions and assumptions
Let $G$ denote a symmetric positive semidefinite likelihood curvature, $\alpha>0$ a known prior precision lower bound, and $H=G+\alpha I$. Let $g$ be a fixed test-logit gradient, $u_*=H^{-1}g$, and $s_*^2=g^TH^{-1}g$. The target is the local Gaussian linearized latent variance, not exact posterior uncertainty.

For a frozen logistic head, with $X\in\mathbb R^{n\times d}$, probabilities $p=\sigma(X\theta)$ and labels $y$, the negative log posterior is
$$
F(\theta)=\sum_i[\log(1+\exp(x_i^T\theta))-y_ix_i^T\theta]+\frac\alpha2\theta^T\theta.
$$
Since $d\log(1+e^z)/dz=\sigma(z)$ and $d\sigma(z)/dz=\sigma(z)(1-\sigma(z))$,
$$
\nabla F=X^T(p-y)+\alpha\theta.
$$
Differentiating coordinate $j$ with respect to coordinate $\ell$ gives
$$
H_{j\ell}=\sum_i x_{ij}p_i(1-p_i)x_{i\ell}+\alpha\delta_{j\ell}.
$$
Thus, with $w_i=p_i(1-p_i)$,
$$
G=X^T\operatorname{diag}(w)X,\qquad Hv=X^T(w\odot(Xv))+\alpha v.
$$
For any nonzero $v$,
$$
v^THv=\sum_i w_i(x_i^Tv)^2+\alpha\|v\|^2\ge\alpha\|v\|^2>0.
$$
This is the matrix-free operator available for CG. The executed benchmark instead uses a controlled synthetic SPD operator, described in Section 8.

## 2. Predictive variance and its certified interval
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

### 2.1 Worked calculation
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

## 3. Preconditioned Conjugate Gradient (PCG)
### 3.1 Symmetric transformation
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

### 3.2 Recurrence derivation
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

### 3.3 Jacobi preconditioning: numerical calculation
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

### 3.4 Condition number
The standard CG energy-norm bound applies to the transformed matrix:
$$
\|u_t-u_*\|_H\le2\left(\frac{\sqrt{\kappa(\widetilde H)}-1}{\sqrt{\kappa(\widetilde H)}+1}\right)^t\|u_0-u_*\|_H.
$$
Jacobi preconditioning is inexpensive if the diagonal is available, but it need not improve every matrix. In a general neural network its diagonal estimation has a nonzero cost.

## 4. Lanczos residual and adaptive Krylov budget (proposed extension)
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

## 5. Hutchinson and Hutch++ (proposed extension)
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

## 6. Query-aware sampling and budget allocation (proposed)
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

## 7. Full-network Transformer GGN (future work)
For nonlinear binary logits $f_\theta(x_i)$, let $j_i=\nabla_\theta f_\theta(x_i)$. The chain and product rules give
$$
\nabla^2J=\sum_i[p_i(1-p_i)j_ij_i^T+(p_i-y_i)\nabla^2f_\theta(x_i)].
$$
Discarding the residual-weighted term yields the PSD generalized Gauss–Newton approximation $G=J_f^TWJ_f$. Then
$$
Hv=J_f^T[W(J_fv)]+\alpha v.
$$
For multiclass softmax, $W_i=\operatorname{diag}(p_i)-p_ip_i^T$ follows from $\partial p_a/\partial z_b=p_a(\delta_{ab}-p_b)$. The predictive logit covariance is $J_*H^{-1}J_*^T$. The scalar certificate can be applied to fixed logit contrasts; entrywise covariance certification requires additional analysis, e.g. polarization. Real Transformer, MNIST and Fashion-MNIST experiments are not run here.

## 8. Executed synthetic operator and analytic oracle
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

## 9. NumPy implementation and PyTorch verification
See the supplied verification script for NumPy matrix-free products, dense solve, and PyTorch autodiff of a quadratic function. The analytic gradient of $f(u)=u^THu/2$ is $Hu$, so its Hessian is $H$. Differentiating the inner product of the gradient with a fixed direction yields $Hv$. These checks are separate from the executed JavaScript simulation and have not been run in this delivery.

## 10. Experimental analysis and limitations
See [the report](../reports/research_report.md) and [raw results](../results.csv). Each iteration cap is a maximum; the solver stops earlier if the relative variance certificate is met. The final recomputed residual costs one additional product and is counted. Results include uncertified solves rather than silently excluding them. The pilot measures product count, not wall-clock speed or full Bayesian fidelity. It does not execute the joint rank/probe/solve budget optimization, Lanczos, Hutch++, or full-network Transformer inference.
