# Matrix-free low-rank Laplace approximation

## 1. Hessian-vector products

For logistic regression with proper isotropic prior precision alpha, the summed negative log posterior is $J(w)=\sum_i[\log(1+e^{x_i^Tw})-y_ix_i^Tw]+\alpha\|w\|^2/2$. At MAP, posterior precision is $H=\alpha I+G$, where $G=X^TDX$ and $D_{ii}=\sigma(x_i^Tw)(1-\sigma(x_i^Tw))$. A matrix-free product is $Hv=\alpha v+X^T[D(Xv)]$, requiring $O(nd)$ work and no dense Hessian. The prior makes H strictly positive definite. The covariance $C=H^{-1}$ is the Gaussian Laplace approximation, not the exact posterior of a nonlinear model.

## 2. Leading curvature eigenpairs

If $G=U\Lambda U^T$, then $C=U(\alpha I+\Lambda)^{-1}U^T$. Lanczos approximates the leading eigenpairs using only matrix-vector products. With k retained orthonormal eigenvectors $U_k$ and leading eigenvalues $\Lambda_k$, prior-tail approximation is

$$C_k=U_k(\alpha I+\Lambda_k)^{-1}U_k^T+\alpha^{-1}(I-U_kU_k^T).$$

For exact leading eigenpairs, $C_k-C\succeq0$; its omitted eigenvalues are $1/\alpha-1/(\alpha+\lambda_j)$. This gives an upper bound on latent variance for every input direction. Approximate Ritz vectors do not provide that strict guarantee without error bounds. The representation is $O(dk)$ rather than $O(d^2)$. Curvature precision must come from the summed posterior, not averaged loss.

## 3. Diagonal residual correction

An alternative precision is $\tilde H=R+U_k\Lambda_kU_k^T$, where $R$ is diagonal with entries $\alpha+\max(0,G_{jj}-\sum_i\lambda_i U_{ji}^2)$. Set $A=U_k\Lambda_k^{1/2}$. The Woodbury identity yields

$$\tilde C=R^{-1}-R^{-1}A(I+A^TR^{-1}A)^{-1}A^TR^{-1}.$$

It preserves positive definiteness even if approximate Ritz arithmetic produces negative residual diagonal entries. It is not guaranteed to bound C above or below; an off-diagonal residual can matter. The code stores R, $B=R^{-1}A$ and the small Cholesky factor, and uses triangular solves. A direct diagonal baseline uses $C_{diag}=\operatorname{diag}(H)^{-1}$, not the diagonal of the true inverse.

## 4. Proposed calibrated covariance tail

Instead of using prior variance for every neglected direction, model covariance as

$$C_{k,c}=U_k(\alpha I+\Lambda_k)^{-1}U_k^T+c(I-U_kU_k^T).$$

For any query x, $v_k(x)=h(x)+c\,r(x)$, where $h(x)=\sum_{i\le k}(x^Tu_i)^2/(\alpha+\lambda_i)$ and $r(x)=\|x\|^2-\sum_{i\le k}(x^Tu_i)^2$. Compute reference variances $v_j=x_j^TH^{-1}x_j$ for a small unlabeled calibration set using preconditioned conjugate gradient. Minimize relative squared query error:

$$\min_c\sum_j[(h_j+c r_j-v_j)/v_j]^2.$$

Writing $a_j=r_j/v_j$ and $b_j=(v_j-h_j)/v_j$, differentiation gives $c^*=(a^Tb)/(a^Ta)$, with zero-denominator protection. Clip to $[1/(\alpha+\lambda_k),1/\alpha]$ (the spectral interval for exact omitted eigenpairs). This scalar tail is a diagnostic-driven approximation, not a proof of accuracy in every direction. It cannot recover anisotropic discarded covariance; CG calibration adds cost and might overfit the selected query distribution.

## 5. Rank selection without test labels

Use a separate set of 12 unlabeled selection features and their CG variance references. Pick the smallest candidate rank k in {4,8,16,32} with mean relative absolute variance error at most 0.10; otherwise return rank 32 and flag failure. The maximum rank Lanczos basis is computed once and reused: this is a representation-selection policy, not an adaptive eigensolver that saves Lanczos work. A validation threshold is not a test guarantee. Tests compare against dense Cholesky or CG for stress settings.

## 6. Predictive uncertainty and costs

Latent variance is $v(x)=x^TCx$. Under Gaussian Laplace, use Gauss-Hermite quadrature for $E[\sigma(Z)]$ and $E[\sigma(Z)^2]$ with $Z\sim N(x^Tw_{MAP},v(x))$. Epistemic variance equals the difference of the second moment and squared first moment. Report latent variance relative error, predictive probability error, epistemic absolute error, held-out NLL, Brier and equal-count-bin ECE. A smaller NLL does not establish posterior fidelity.

Dense Cholesky storage is $O(d^2)$; diagonal is $O(d)$; low rank is $O(dk+k^2)$ or $O(dk)$ for scalar-tail representation. These are compact float64 representation bytes only, not measured peak process memory or GPU VRAM. Lanczos has Krylov workspace and CG uses iterative products; training data and MAP fitting are excluded from covariance storage figures. A future neural-network implementation should use automatic-differentiation HVPs, consider generalized Gauss-Newton for positive curvature, and validate uncertainty separately from optimizer curvature.
