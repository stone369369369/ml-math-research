# Mathematical foundations and hypotheses

## Research questions

1. Does increasing Krylov depth improve extremal Ritz values against an exact signed Hessian? Does trace error remain when the same random probes are retained?
2. How do estimated positive/negative curvature and calibration evolve during multi-head Transformer training on real digits?
3. Can a periodically estimated curvature cap improve a high-learning-rate SGD baseline? Compare it with both the original and a conservative fixed learning rate; a negative result is meaningful.

## Hessian-vector products

Let $L(\theta)$ be a twice-differentiable scalar objective, $g=\nabla L$, $H=\nabla^2 L$. For a fixed vector $v$,

$$\nabla_\theta(g^Tv)=H^Tv=Hv.$$

This is Pearlmutter's matrix-free identity in reverse-mode form. PyTorch constructs the first gradient with `create_graph=True`, differentiates its inner product with a fixed vector, and reuses the graph for all products at one checkpoint. No dense $P\times P$ matrix is stored. A dense float64 Hessian takes $8P^2$ bytes; a vector takes $8P$ bytes. The actual automatic-differentiation graph and Lanczos basis require extra storage. The gradient graph must be discarded before parameters are updated.

## Lanczos recurrence

Given symmetric $H$ and unit vector $q_1$, define $q_0=0$, $\beta_0=0$. Iterate

$$r_j=Hq_j-\beta_{j-1}q_{j-1},\quad \alpha_j=q_j^Tr_j,$$
$$r_j\leftarrow r_j-\alpha_jq_j,\quad \beta_j=\|r_j\|,\quad q_{j+1}=r_j/\beta_j.$$

The implementation reorthogonalizes twice against the existing basis, and stops early when the residual is near zero. In exact arithmetic the recurrence yields $HQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T$ where $T_m$ is symmetric tridiagonal with diagonal $\alpha_j$ and off-diagonal $\beta_j$. The eigenvalues of $T_m$ are Ritz approximations; the extremal ones lie within the spectral bounds of $H$ in exact arithmetic. In particular the largest Ritz value is not a certified upper bound on the true largest eigenvalue. For $m$ steps the basis storage is $O(Pm)$, and full reorthogonalization costs $O(Pm^2)$ in addition to HVPs. The implementation diagonalizes only the small tridiagonal matrix.

## Stochastic Lanczos quadrature (SLQ)

Write $H=U\Lambda U^T$ and let $q$ be a unit vector. Its spectral measure assigns weight $(u_i^Tq)^2$ to eigenvalue $\lambda_i$:

$$q^Tf(H)q=\sum_i(u_i^Tq)^2f(\lambda_i).$$

After Lanczos, approximate this by $e_1^Tf(T_m)e_1=\sum_j(V_{1j})^2 f(\xi_j)$, where $T_m=V\operatorname{diag}(\xi)V^T$. If $q=r/\sqrt P$ with independent Rademacher components $r_i\in\{-1,1\}$, then $E[qq^T]=I/P$. Hence the average of independent quadrature measures approximates the normalized spectral density; multiplying its first moment by $P$ estimates the trace. For a fixed probe, the first moment is already exact at depth one; adding depth improves the quadrature for higher moments, not random-probe trace variance. Hutchinson's independent-probe calculation is $\widehat{\operatorname{tr}H}=\frac1S\sum r_s^THr_s$. Here the same probes verify the first-moment equality, so it is not an independent trace estimator.

The negative spectral mass is the sum of quadrature weights at negative nodes (threshold $-10^{-8}$). It is not an exact count of negative eigenvalues. Smoothed visualizations convolve weighted nodes with Gaussian kernels and are sensitive to bandwidth, probe count, and Krylov depth.

## Multi-head attention and curvature

Each 8×8 image is partitioned into sixteen 2×2 patches. Learn a patch map and sixteen position embeddings. For head $h$, $A_h=\operatorname{softmax}(Q_hK_h^T/\sqrt{d_h})$ and $O_h=A_hV_h$. Concatenate heads, project, apply residuals, LayerNorm, GELU MLP, then flatten position-preserving features into ten logits. The exploratory variant mean-pools instead.

For categorical cross-entropy, $\nabla_zL=p-y$, and $\nabla_z^2 L=\operatorname{diag}(p)-pp^T$. The end-to-end Hessian is the sum of the positive semidefinite generalized Gauss-Newton term and an indefinite model-curvature term (see the previous study). Its spectrum changes with the data subset, parameters, and parameterization.

## Proposed curvature-capped step size

For a positive-definite quadratic $L=\frac12(\theta-\theta^*)^TH(\theta-\theta^*)$, SGD without minibatch noise evolves along eigenvector $j$ as $e_{t+1,j}=(1-\eta\lambda_j)e_{t,j}$. Linear stability requires $0<\eta\lambda_j<2$ for every positive eigenvalue. Inspired by that local quadratic condition, propose

$$\eta_t=\min(\eta_{\mathrm{ceiling}},1/\max(\widehat\lambda_{\max,t},10^{-6})).$$

Estimate the Ritz maximum on a fixed training subset every 50 updates and hold the rate between measurements. The heuristic is not a new theoretical stability guarantee: a Ritz value can underestimate the maximum, the model is nonconvex, curvature can change within the interval, and the minibatch objective differs from the probe objective. Report $\eta\widehat\lambda_{\max}$ as a diagnostic of the cap, not evidence of global stability. Comparing matched update counts and reporting the extra curvature computation distinguishes a performance pilot from a runtime-efficiency claim.
