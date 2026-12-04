# Detailed Mathematical Derivations

## 1. Objective, notation and assumptions

Let $Z=(X,Y)$ be a random training example, $\theta\in\mathbb R^d$ the vector of trainable parameters, and $\ell(\theta;Z)$ the per-example cross-entropy. For logits $a=f_\theta(X)\in\mathbb R^K$,

$$p_k=\frac{e^{a_k}}{\sum_j e^{a_j}},\qquad \ell=-\log p_Y=-a_Y+\log\sum_j e^{a_j}.$$

Differentiating gives $\partial\ell/\partial a_k=p_k-\mathbf1\{k=Y\}$. Thus, with logit Jacobian $J=\partial a/\partial\theta$,

$$g=J^T(p-e_Y).$$

Since $\partial p_i/\partial a_j=p_i(\mathbf1\{i=j\}-p_j)$, the exact loss Hessian is

$$H_\ell=J^T(\operatorname{diag}(p)-pp^T)J+\sum_k(p_k-\mathbf1\{k=Y\})\nabla^2_\theta a_k.$$

The first term is PSD (generalized Gauss-Newton); the second can be indefinite. The experiment uses the **exact** empirical Hessian, not the GGN or empirical Fisher.

Define population risk $R(\theta)=E[\ell(\theta;Z)]$, empirical risk $R_n(\theta)=n^{-1}\sum_i\ell(\theta;Z_i)$, population optimum $\theta_*$, and consistent empirical stationary estimator $\hat\theta_n$. Assume iid data, differentiability, interior identifiable optimum, fixed parameter dimension, finite second moments, uniform local convergence of the Hessian and nonsingular population Hessian $H=\nabla^2R(\theta_*)$. These conditions are not established for overparameterized Transformers.

## 2. Sandwich covariance: derive from the empirical score

At an interior stationary optimum, $\nabla R(\theta_*)=0$ and $\nabla R_n(\hat\theta_n)=0$. Set $\Delta=\hat\theta_n-\theta_*$. By the fundamental theorem of calculus along a line,

$$0=\nabla R_n(\theta_*)+\left[\int_0^1\nabla^2R_n(\theta_*+t\Delta)\,dt\right]\Delta.$$

Call the integrated Hessian $H_n^*$. Invert locally:

$$\Delta=-(H_n^*)^{-1}\nabla R_n(\theta_*).$$

Define the individual score $g_i=\nabla_\theta\ell(\theta_*;Z_i)$, with $E[g_i]=0$, and $C=E[g_i g_i^T]$. Then $\xi_n=\frac1n\sum_i g_i$.

Expand the covariance explicitly:

$$\operatorname{Cov}(\xi_n)=\frac1{n^2}\sum_{i,j}E[g_i g_j^T]=\frac1{n^2}\sum_i C=\frac{C}{n}.$$

Cross terms vanish because of independence and zero mean. By the multivariate CLT, $\sqrt n\,\xi_n\Rightarrow N(0,C)$. Since $H_n^*\to_p H$, Slutsky's theorem implies

$$\sqrt n\,\Delta\Rightarrow N(0,H^{-1}CH^{-T}).$$

To see the matrix covariance identity, let $Y=AX$. Then $Y-EY=A(X-EX)$, so

$$E[(Y-EY)(Y-EY)^T]=AE[(X-EX)(X-EX)^T]A^T.$$

Consequently the leading asymptotic covariance of the estimator is

$$\boxed{\Sigma_{\rm sampling}\approx\frac1n H^{-1}CH^{-T}}.$$

The $1/n$ is required when $C$ denotes **per-example** gradient covariance. If $C$ already means the covariance of the empirical mean gradient, do not divide again. Convergence in distribution alone does not imply finite-sample covariance convergence; moment control is needed for that stronger statement.

## 3. Directional uncertainty and eigenbasis

For symmetric invertible $H$, write $H=Q\Lambda Q^T$, with $Q^TQ=I$. Multiply to verify $H^{-1}=Q\Lambda^{-1}Q^T$. Let $\widetilde C=Q^TCQ$. The unscaled sandwich matrix $S$ satisfies

$$S=Q\Lambda^{-1}\widetilde C\Lambda^{-1}Q^T,\qquad (Q^TSQ)_{ij}=\frac{\widetilde C_{ij}}{\lambda_i\lambda_j}.$$

Hence $q_i^TSq_i=q_i^TCq_i/\lambda_i^2$. This is directional parameter perturbation variance, not a direct measure of predictive uncertainty. In a positive-curvature subspace, damping replaces $\lambda_i$ with $\lambda_i+\delta$ to avoid unstable reciprocals. It changes the estimand and is not an unbiased recovery of the true sampling covariance.

Example:

$$H=\begin{bmatrix}2&0\\0&0.5\end{bmatrix},\quad C=\begin{bmatrix}1&0.3\\0.3&4\end{bmatrix}.$$

$$H^{-1}C=\begin{bmatrix}0.5&0.15\\0.6&8\end{bmatrix},\quad H^{-1}CH^{-T}=\begin{bmatrix}0.25&0.3\\0.3&16\end{bmatrix}.$$

Direction 2 has 64 times the variance of direction 1 before the common sample-size scaling. The Monte Carlo verification samples 100,000 zero-mean Gaussian gradient perturbations with covariance $C$ and maps them through $-H^{-1}$.

## 4. Matrix-free Hessian-vector product

Let $v$ be a fixed vector independent of differentiation. Define $s(\theta)=\nabla L(\theta)^Tv$. Component-wise,

$$s=\sum_j v_j\partial_jL,\qquad \partial_i s=\sum_j v_j\partial_i\partial_jL.$$

Therefore $\nabla s=Hv$ when mixed partials agree. PyTorch computes the first gradient with create_graph=True and differentiates its dot product with $v$ a second time. A numerical independent check uses

$$Hv\approx\frac{g(\theta+hv)-g(\theta-hv)}{2h}.$$

For sufficiently smooth $g$, the centered approximation has truncation error $O(h^2)$; very small $h$ magnifies round-off. The supplied full Transformer check uses float64 and $h=10^{-5}$. The quadratic test uses $L(\theta)=\theta^TA\theta/2$ for diagonal $A=\operatorname{diag}(1,2,4)$, so $g=A\theta$ and $Hv=Av$ exactly.

## 5. Lanczos derivation

The Krylov space is $\mathcal K_m=\operatorname{span}(q_1,Hq_1,\ldots,H^{m-1}q_1)$. Start with unit $q_1$, $q_0=0$ and $\beta_0=0$. For a symmetric matrix, orthogonal projection of $Hq_j$ onto the previous Krylov basis only needs $q_{j-1}$ and $q_j$ in exact arithmetic. Specifically, by symmetry and induction, $q_i^THq_j=(Hq_i)^Tq_j=0$ for $i<j-1$. Also $q_{j-1}^THq_j=\beta_{j-1}$.

$$z_j=Hq_j-\beta_{j-1}q_{j-1},\quad \alpha_j=q_j^Tz_j,\quad r_j=z_j-\alpha_jq_j,\quad \beta_j=\|r_j\|_2.$$

When $\beta_j>0$, set $q_{j+1}=r_j/\beta_j$. The script reorthogonalizes twice for numerical stability and terminates on small residual. The recurrence yields

$$HQ_m=Q_mT_m+\beta_m q_{m+1}e_m^T,\qquad T_m=Q_m^THQ_m,$$

where $T_m$ is symmetric tridiagonal, diagonal $\alpha_j$, off-diagonal $\beta_j$. If $T_my=\mu y$ and $\|y\|=1$, the Ritz vector $u=Q_my$ has residual

$$Hu-\mu u=\beta_m q_{m+1}(e_m^Ty),\qquad \|Hu-\mu u\|=\beta_m|e_m^Ty|.$$

This residual identity assumes exact arithmetic and completed recurrence. Ritz residuals should be recorded in future experiments; the current script does not save them. The pilot uses 12 HVP iterations and selects at most the four largest positive Ritz values greater than $10^{-5}$. It does **not** reliably capture small eigenvalues or negative curvature.

## 6. Projected batch-gradient covariance

For a batch of $B$ draws with replacement from the fixed dataset at fixed parameters,

$$g_b=\frac1B\sum_{s=1}^B g_{I_s},\qquad C_B=\operatorname{Cov}(g_b\mid\mathcal D,\theta)=C_{\rm empirical}/B.$$

Here $C_{\rm empirical}$ uses population normalization over the fixed finite dataset. Sampling without replacement introduces a finite-population correction; the diagnostic uses replacement. For $M$ independent batches, projected gradients $z_b=U^Tg_b$ have mean $\bar z$. Form the centered row matrix $Z$ with row $(z_b-\bar z)^T$. Then

$$\widehat C_U=\frac{Z^TZ}{M-1}.$$

The denominator follows from $\sum_b(z_b-\bar z)(z_b-\bar z)^T=\sum_b z_bz_b^T-M\bar z\bar z^T$; expectation is $(M-1)\operatorname{Cov}(z_b)$. The pilot uses $M=16$, $B=8$. This estimate is PSD and has rank at most $\min(k,M-1)$. The algorithm projects before forming covariance, avoiding a dense $d\times d$ covariance.

## 7. Joint regularization and derivative

At a fixed diagnostic checkpoint, let $U$ contain selected orthonormal Ritz vectors, $\Lambda=\operatorname{diag}(\mu_i)$ and $D_\delta=\operatorname{diag}(1/(\mu_i+\delta))$. The surrogate is

$$S_U=D_\delta\widehat C_U D_\delta,\qquad s_i=(S_U)_{ii}=\frac{(\widehat C_U)_{ii}}{(\mu_i+\delta)^2}.$$

It is PSD: $x^TS_Ux=(D_\delta x)^T\widehat C_U(D_\delta x)\ge0$. It is a batch-noise surrogate, not a posterior covariance. Define four nonnegative raw weight schemes: equal $a_i=1$, curvature $a_i=(\mu_i+\delta)^{-2}$, noise $a_i=(\widehat C_U)_{ii}$, joint $a_i=s_i$. Normalize

$$w_i=\frac{a_i+\epsilon}{\bar a+\epsilon},\quad \bar a=k^{-1}\sum_i a_i,\quad k^{-1}\sum_i w_i=1.$$

For $k=0$, omit the penalty. For anchor $\theta_0$ and $W=\operatorname{diag}(w_i)$,

$$L_{\rm reg}=L+\frac{\rho}{2}\sum_i w_i[u_i^T(\theta-\theta_0)]^2=L+\frac{\rho}{2}(\theta-\theta_0)^TUWU^T(\theta-\theta_0).$$

Writing $x=\theta-\theta_0$ and $A=UWU^T$, component differentiation of $\sum_{i,j}A_{ij}x_ix_j$ gives $\partial_k(x^TAx)=\sum_j A_{kj}x_j+\sum_i A_{ik}x_i=2(Ax)_k$. Thus

$$\nabla L_{\rm reg}=\nabla L+\rho A(\theta-\theta_0),\qquad \nabla^2L_{\rm reg}=H+\rho A.$$

These formulas hold **within** a diagnostic interval when $U,W,\theta_0$ are fixed. $A\succeq0$; for a unit Ritz vector, its penalty curvature is $\rho w_i$. Since $k$ is small, the penalty does not guarantee full Hessian positive definiteness. Recomputing weights changes the objective; this is not gradient descent on one fixed globally differentiable regularizer. The method is a testable heuristic, not an optimal regularizer derived from Bayesian decision theory.

## 8. Contrast with other uncertainty definitions

For constant-step SGD near a quadratic optimum, $e_{t+1}=(I-\eta H)e_t-\eta\xi_t$. Assuming independent, zero-mean noise of covariance $C_B$, cross terms vanish:

$$P_{t+1}=AP_tA^T+\eta^2 C_B,\qquad A=I-\eta H.$$

If $\rho(A)<1$, the stationary solution is $P=\eta^2\sum_{j\ge0}A^j C_B(A^T)^j$. Expanding the fixed-point equation gives $HP+PH^T=\eta C_B+\eta HPH^T$; dropping the last term at small step size yields the continuous approximation. For diagonal $H$ and one direction, $P_i=\eta c_i/(2\lambda_i-\eta\lambda_i^2)$, unlike $c_i/\lambda_i^2$. AdamW is not constant-step plain SGD.

A Bayesian Laplace approximation uses the Hessian of the negative log posterior, not the gradient-noise sandwich. Predictive epistemic covariance under first-order linearization is $J_f\Sigma_\theta J_f^T$, and does not include observation noise automatically. Neither predictive covariance nor bootstrap sampling covariance is empirically validated in this pilot.

## 9. Computational complexity

The explicit Hessian and covariance each require $O(d^2)$ memory. With $m$ Lanczos steps and $k$ retained directions, this implementation stores $O(dm)$ basis entries, $O(dk)$ projected directions and $O(Mk+k^2)$ projected gradient information. Lanczos costs up to $m$ HVP calls plus $O(dm^2)$ reorthogonalization; gradient covariance costs $M$ batch gradients plus projection $O(Mdk)$. Diagnostics every eight epochs incur nontrivial overhead. No measured wall-clock comparison is available in the stored run records.

## 10. References

- Ghorbani, Krishnan, Xiao (2019), An Investigation into Neural Net Optimization via Hessian Eigenvalue Density, ICML. https://proceedings.mlr.press/v97/ghorbani19b.html
- Mandt, Hoffman, Blei (2017), Stochastic Gradient Descent as Approximate Bayesian Inference, JMLR. https://jmlr.org/papers/v18/17-214.html
- University of Washington STAT 581, M-estimation and maximum likelihood. https://faculty.washington.edu/yenchic/26A_stat581/Lec3_Mest.html

See [experiment.py](experiment.py), [experimental protocol](EXPERIMENTS.md), [raw results](results.csv), and [verification](verification.txt).
