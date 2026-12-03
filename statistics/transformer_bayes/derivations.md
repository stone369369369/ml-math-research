# Matrix-free all-parameter ViT linearized Laplace

## 1. Exact Hessian versus generalized Gauss-Newton

Let $z_i=f_\theta(x_i)$, $p_i=\operatorname{softmax}(z_i)$, and $J_i=\partial z_i/\partial\theta$. For a proper isotropic Gaussian prior with precision $\alpha$, minimize the summed cross-entropy plus $\alpha\|\theta\|^2/2$. The exact Hessian is

$$H=\alpha I+\sum_i\left[J_i^TS_iJ_i+\sum_c(p_{ic}-1[y_i=c])\nabla_\theta^2z_{ic}\right],\qquad S_i=\operatorname{diag}(p_i)-p_ip_i^T.$$

The second term can be indefinite for nonlinear networks. GGN retains $G=\sum_iJ_i^TS_iJ_i\succeq0$. The posterior used here is the Gaussian linearized approximation $C=(\alpha I+G)^{-1}$ around trained weights (approximately MAP). It is not the inverse of the exact network Hessian, nor an exact posterior. On a fixed linear head the omitted network-second-derivative term vanishes.

Auto-differentiation computes $Hv$ via `jvp(grad(loss))`; GGN product uses forward AD $a=Jv$, multiplies by $Sa$ using the softmax covariance, and reverse AD via `vjp` to obtain $J^TSa$. The implementation verifies both an exact HVP against finite differences and the GGN against an explicit Jacobian factor. No parameter-by-parameter matrix is formed during this product.

## 2. Curvature sketch and exact reference for that sketch

The pilot uses m training examples rather than all n for curvature estimation, with $\tilde G=(n/m)\sum_{i\in S}J_i^TS_iJ_i$. This is a rescaled subsample, not full-data GGN. Define $A$ by stacking $\sqrt{n/m}S_i^{1/2}J_i$. Then $\tilde G=A^TA$. The exact reference for this shared *sketched* GGN is

$$C=\alpha^{-1}I-\alpha^{-2}A^T(I+AA^T/\alpha)^{-1}A.$$

This Woodbury identity permits benchmarking without dense parameter-space Hessian construction. Unlike the matrix-free GGN operator, the reference explicitly materializes A; this is feasible only because the pilot sketch is small. For test Jacobian rows Q, solve $C Q^T$ using the small Cholesky factor. Reference uses the very same training sketch and prior for all methods.

## 3. Predictive covariance in identifiable class contrasts

Use orthonormal $B\in\mathbb R^{10\times9}$ with $B^T\mathbf{1}=0$. The softmax is unchanged by a common logit shift. Let $J_x^c=B^TJ_x$; prediction covariance $K_x=J_x^c C(J_x^c)^T$. For $\epsilon\sim N(0,I_9)$ sample logits $z_x+B K_x^{1/2}\epsilon$ and average softmax. The covariance-fidelity metric is average relative Frobenius error across held-out images. Predictive scores (NLL, Brier, ECE, accuracy) quantify separate outcomes.

## 4. Incremental Krylov and scalar-tail fit

Starting from unit q, expand an orthonormal Krylov basis $V_t$ using $Gq$ and two passes of reorthogonalization. Rayleigh-Ritz diagonalization uses $T_t=V_t^TGV_t$. Approximate leading eigenpairs $U_t=V_tZ_t$ and diagonal $\Lambda_t$. For each Ritz pair report relative residual $\|G u_j-\lambda_j u_j\|/\max(\lambda_j,10^{-9})$ from already computed products. Large relative residual for a small Ritz value should not be confused with a large absolute residual. Full reorthogonalization requires storing both V and GV while constructing the basis.

Consider $C_{t,c}=U_t(\alpha I+\Lambda_t)^{-1}U_t^T+c(I-U_tU_t^T)$. In the prediction space $K_{x,t,c}=H_x+cR_x$, where $H_x=J_x^cU_t(\alpha I+\Lambda_t)^{-1}U_t^T(J_x^c)^T$ and $R_x=J_x^c(I-U_tU_t^T)(J_x^c)^T$. Obtain calibration reference matrices using CG solves with the matrix-free GGN product. The scalar solution minimizing summed relative squared Frobenius error is

$$c_t=\operatorname{clip}\left(\frac{\sum_x\langle R_x,K_x-H_x\rangle_F/\|K_x\|_F^2}{\sum_x\|R_x\|_F^2/\|K_x\|_F^2},\frac{1}{\alpha+\lambda_t},\frac1\alpha\right).$$

The interval is motivated by exact leading eigenpairs, not an error guarantee for unconverged Ritz vectors. The tail fit is isotropic and can miss anisotropic omitted covariance. Unlike a restricted posterior subspace, the representation is full-rank if c is positive.

## 5. True stopping policy

Use a disjoint selection set, calculate joint covariance error $E_t=\mathrm{mean}_x\|K_{x,t,c}-K_x\|_F/\|K_x\|_F$. At steps 4,8,16,32,64 and budget (96), stop actual Krylov expansion when $E_t\le\epsilon$; otherwise return the last basis and flag budget failure. The fixed policy continues to the budget with the same random initial vector. Record iterations and Ritz residuals, CG calls separately, and compare identical test images. This is a validation rule, not a uniform bound for test examples. Diagnostic overhead may be much larger than saved Krylov products. The measured pilot stores small query Jacobians; scaling to large ViTs requires replacing such rows by matrix-free JVP/VJP operations or batched contractions.

### Shared matrix-free dual diagnostic

Repeated CG solves are expensive if many output directions share the same posterior. For a fixed small curvature sketch $A$, construct the output-space kernel $AA^T$ one column at a time with $A(A^Te_j)$ using a VJP followed by a JVP, without materializing A. Factor $M=I+AA^T/\alpha$ once. For each query contrast Jacobian Q, compute $AQ^T$ via one JVP per row of Q. Then

$$K_Q=\frac{QQ^T}{\alpha}-\frac{(AQ^T)^TM^{-1}(AQ^T)}{\alpha^2}.$$

This is algebraically identical to the sketched full reference. If the sketch has s=mC scalar outputs and q evaluation rows, the diagnostic uses s VJPs and s+q JVPs, as opposed to potentially thousands of repeated GGN products. Dense output-space factorization costs $O(s^3)$ time and $O(s^2)$ storage, so it is appropriate only for small sketches or output-space blocks; it does not solve full-data scaling. The experiment uses s=120 and q=36. It still explicitly stores the small query Jacobians Q; an end-to-end matrix-free query procedure remains future work. Compare the computed diagnostic against the independent explicit-A Woodbury reference, and compare the adaptive rank and test fidelity against CG diagnostics. Storage column `dual_workspace_bytes` represents one s-by-s float64 kernel, not peak workspace.

## 6. Literature-linked alternatives

**ELLA:** following Deng, Zhou and Zhu (NeurIPS 2022), sample scalar output Jacobian rows M, eigendecompose their NTK Gram matrix to obtain Nyström feature directions $V=J_M^TU_k\Lambda_k^{-1/2}$. Estimate reduced posterior covariance $(V^T\tilde G V+\alpha I)^{-1}$, then predictive covariance $J_x^c V(V^T\tilde G V+\alpha I)^{-1}V^T(J_x^c)^T$. The implementation shares the pilot curvature subset rather than scanning the complete original training data; it implements the core equations, not the authors' full empirical benchmark or production acceleration.

**Faller-Martin:** following Theorem 1 of AISTATS 2026, build validation Jacobian $Q$, diagonalize $K_V=QCQ^T$ and use $L=CQ^TU_k\Lambda_k^{-1/2}$. The induced covariance $LL^T$ matches the leading covariance eigenspace of that specified validation set. Here C is obtained via the exact dual sketch solve and validation images are disjoint from test. This oracle-style construction is not the authors' scalable approximation. Both ELLA and Faller use rank-restricted covariances; the calibrated-tail method is full-rank with compact representation, so equal stored rank is not equivalent posterior rank.

## 7. Compute accounting

GGN products: one JVP and one VJP per call; report CG diagnostic products and Krylov products separately (total `hvp_calls` includes both for calibrated policies). Storage: compact float64 representation $8(dk+k+1)$ bytes; excludes training, cached activations, query Jacobians, Krylov working basis and CG workspace. CUDA peak allocated bytes is sampled only on CUDA runs, over each Krylov loop with already allocated shared tensors; it is not end-to-end peak comparison. On CPU it is blank. A thorough GPU benchmark needs isolated processes, synchronized wall-clock times, multiple seeds and query amortization.
