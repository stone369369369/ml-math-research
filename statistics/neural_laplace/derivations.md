# Multiclass last-layer Laplace and contrast-space covariance calibration

Let a trained nonlinear feature extractor produce $\phi(x)\in\mathbb R^{65}$ (64 hidden units plus constant bias). Let $B\in\mathbb R^{10\times9}$ have orthonormal columns orthogonal to the all-ones vector. The identifiable class contrasts use $W\in\mathbb R^{9\times65}$, with logits $z=B W\phi(x)$. Removing the common-logit gauge is important: adding a common shift does not change the softmax, and variance along that direction would distort the approximation metric. An isotropic prior on the contrast coefficients is proper. The feature extractor is held fixed; only the head is Bayesian.

## 1. Gradient and GGN/Hessian

For a summed multinomial negative log likelihood plus Gaussian prior precision $\alpha$, write $p_i=\mathrm{softmax}(BW\phi_i)$ and $e_{y_i}$ for the label one-hot vector. Then

$$J(W)=\sum_i[\operatorname{logsumexp}(BW\phi_i)-(BW\phi_i)_{y_i}]+\tfrac\alpha2\|W\|_F^2,$$

$$\nabla_WJ=\sum_i B^T(p_i-e_{y_i})\phi_i^T+\alpha W.$$

Let $S_i=B^T[\operatorname{diag}(p_i)-p_ip_i^T]B$. For perturbation $V$, differentiating the gradient gives the matrix-free product

$$H[V]=\sum_i S_i V\phi_i\phi_i^T+\alpha V.$$

For the fixed linear head the exact Hessian equals the GGN; for all network weights this equality generally fails. In the implementation row-major vectorization yields $G=\sum_i S_i\otimes(\phi_i\phi_i^T)$, $H=G+\alpha I$. Positive definiteness follows from the proper prior. The full reference is the Gaussian posterior with covariance $C=H^{-1}$, not an exact Bayesian posterior.

## 2. From weight covariance to logit covariance

For feature vector $\phi$, define the contrast Jacobian $J_\phi=I_9\otimes\phi^T$. Then contrast logits have covariance $K_\phi=J_\phi C J_\phi^T$. For approximate $C_k$, measure relative Frobenius error of $K_\phi$ averaged over held-out examples. Predict via Monte Carlo: take $u_s=W\phi+K_\phi^{1/2}\epsilon_s$ and average $\operatorname{softmax}(Bu_s)$. The symmetric PSD square root and shared antithetic Gaussian draws reduce comparison noise, but finite sampling error remains. The epistemic probability statistic is $\sum_c[ E[p_c^2]-E[p_c]^2]$.

## 3. Calibrated spectral tail

With leading curvature eigenpairs $(U_k,\lambda)$, use full-rank structured covariance

$$C_{k,c}=U_k\operatorname{diag}((\alpha+\lambda_j)^{-1})U_k^T+c(I-U_kU_k^T).$$

For unlabeled image features and unit random contrast vector $a$, use query $q=J_\phi^Ta$. Solve $Hx=q$ via preconditioned CG to obtain reference variance $r=q^Tx$. Decompose the approximate variance into retained component $h=\sum_j(q^Tu_j)^2/(\alpha+\lambda_j)$ and tail energy $b=\|q\|^2-\sum_j(q^Tu_j)^2$. Fit $c$ by relative least squares, $c=\left[\sum_j(b_j/r_j)(1-h_j/r_j)\right]/\left[\sum_j(b_j/r_j)^2\right]$, clipped to $[1/(\alpha+\lambda_k),1/\alpha]$. The bound follows for exact leading eigenpairs; approximate Ritz pairs only motivate it. This method keeps uncertainty in neglected directions rather than discarding it. It assumes a scalar residual and is not an optimal general subspace construction.

For the adaptive variant, choose the smallest rank in 8,16,32,64 with independent validation query mean relative absolute error at most 10%. If none meets it, retain rank 64 and flag failure. The full leading basis is precomputed; adaptive rank here reduces representation size, not eigensolver work.

Directional validation does not control all entries of the joint logit covariance. The refined policy estimates $K_\phi=J_\phi H^{-1}J_\phi^T$ on four independent selection images by nine CG solves per image (one per contrast Jacobian row). Rank selection minimizes representation rank subject to mean relative Frobenius error at most 0.10 on these four matrices. This is a direct joint-covariance criterion; it is not a uniform guarantee over inputs and costs 36 solves. Both selection sets are disjoint from calibration and test data.

## 4. Literature-linked baselines

Diagonal precision uses $\operatorname{diag}(H)^{-1}$. The diagonal-residual baseline uses the Woodbury identity with residual diagonal precision after removing leading curvature contributions. The K-FAC-style baseline substitutes $G\approx\overline S\otimes\sum_i\phi_i\phi_i^T$ before adding prior precision; for this pilot solve it densely, so it demonstrates predictive fidelity but not an optimized K-FAC runtime.

Faller and Martin (2026), Eq. 18, characterize an optimal predictive subspace for a specified input set. For validation Jacobian $J_V$, let $K_V=J_V C J_V^T$ and $(U_s,\Lambda_s)$ its leading eigenpairs. A factor of the corresponding subspace covariance is $L=CJ_V^TU_s\Lambda_s^{-1/2}$. Then $LL^T$ produces the rank-s truncation of $K_V$ on V. Our oracle computes C densely and uses only unlabeled validation features, not test inputs. It is a literature-inspired dense reference for the restricted last-layer setting, not a full implementation of their scalable approximation. It has rank s while our scalar-tail covariance is full rank but stored compactly; comparison is representational, not equal posterior rank.

## 5. Research distinction

Compare approximation fidelity, NLL, Brier, accuracy and calibration under clean and corrupted images. Improved predictive score does not imply a more accurate approximation to the Gaussian reference. A validation-set scalar tail can fail under changed feature geometry; this is a falsifiable hypothesis rather than a universal guarantee.
