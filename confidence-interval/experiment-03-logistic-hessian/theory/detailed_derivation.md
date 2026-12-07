# Detailed mathematical derivations

## 1. Likelihood and stable loss
For rows x_i of X in R^(n x d), z_i=x_i^T theta, q_i=sigmoid(z_i), y_i|x_i~Bernoulli(q_i).
$$L(\theta)=\prod_i q_i^{y_i}(1-q_i)^{1-y_i}.$$
Taking logs and negating gives summed BCE. Since log(q)=z-log(1+exp(z)), log(1-q)=-log(1+exp(z)),
$$J=\sum_i[\log(1+e^{z_i})-y_i z_i].$$
Use logaddexp(0,z) for numerical stability.

## 2. Chain rule
$$\frac{\partial J_i}{\partial q_i}=-y_i/q_i+(1-y_i)/(1-q_i)=(q_i-y_i)/(q_i(1-q_i)).$$
Differentiating sigmoid: q' = exp(-z)/(1+exp(-z))^2=q(1-q).
Also dz_i/dtheta_j=x_ij. Multiplication cancels q(1-q), yielding (q_i-y_i)x_ij. Summing gives g=X^T(q-y).
Differentiate g_j with respect to theta_k: only q depends on theta, so H_jk=sum_i x_ij q_i(1-q_i)x_ik.
$$H=X^TWX,\quad W=\mathrm{diag}(q_i(1-q_i)).$$
For any v, v^THv=sum_i w_i(x_i^Tv)^2>=0. Strict positivity requires full column rank and finite logits. Positive curvature at finite points does not establish existence of a finite MLE under separation.

## 3. Fisher information
Score s_i=x_i(y_i-q_i). Conditional mean zero; E[(y_i-q_i)^2|x_i]=q_i(1-q_i). Independence cancels cross terms:
$$I_n(\theta|X)=E[ss^T|X]=X^TWX=-E[\nabla^2\ell|X].$$
For iid random design let A=E[w xx^T]. The LLN gives H/n -> A at the true parameter. Taylor-expand score about theta*: 0=g(theta*)+H(tilde theta)(theta_hat-theta*) where H here denotes the integral of Hessians along the segment.
Thus sqrt(n)(theta_hat-theta*)=-(Hbar/n)^(-1) g(theta*)/sqrt(n). By CLT the latter score converges to N(0,A); Slutsky gives N(0,A^-1) under consistency, fixed d, identifiability and regularity. Hence covariance approximately H(theta_hat)^-1. For mean loss Hessian Hmean=H/n, covariance is Hmean^-1/n, not Hmean^-1.

## 4. Spectrum and confidence regions
H=Q diag(lambda) Q^T; multiply by its proposed inverse to obtain identity, so H^-1=Q diag(1/lambda) Q^T. For a fixed direction v, variance approximately v^TH^-1v. For local fitted eigendirections this is the curvature-based variance 1/lambda_j, not a guarantee of repeated-sample variance for data-dependent directions.
Example H=[[5,3],[3,5]]: determinant (5-lambda)^2-9=0 gives 8,2. Eigenvectors (1,1)/sqrt(2), (1,-1)/sqrt(2). Inverse=(1/16)[[5,-3],[-3,5]]. Directional SEs sqrt(1/8)=.35355 and sqrt(1/2)=.70711; coordinate SE=sqrt(5/16)=.55902. If estimate=(.7,-.7), first marginal 95% interval approximately [-.3957,1.7957].
For fixed contrast a: CI=a^T theta_hat +/- 1.959964 sqrt(a^TH^-1a).
Joint ellipsoid: delta^TH delta <= chi-square(d,.95), derived from squared norm of whitened asymptotic normal vector. Axis lengths sqrt(chi-square quantile/lambda_j). This differs from simultaneous rectangular intervals. Condition number lambda_max/lambda_min captures anisotropy, not absolute uncertainty.

## 5. Correlated features and sample size
Generate x_j=sqrt(rho)u+sqrt(1-rho)e_j with independent standard normals. Covariance=(1-rho)I+rho 11^T. Eigenvalues 1+(d-1)rho and 1-rho (multiplicity d-1). For theta=0, w=1/4, expected H=n Cov(X)/4. For n=100,d=2,rho=.95: expected eigenvalues 48.75 and 1.25, condition 39, directional variances .020513 and .8. At nonzero theta weights depend on X and this simple proportionality no longer holds. Fixed d and regularity imply H scales with n and SE with n^-1/2.

## 6. Gaussian prior and regularization
Prior theta~N(0,alpha^-1 I) yields negative log posterior J_alpha=J+alpha||theta||^2/2+constant. Derivative adds alpha theta; Hessian H_alpha=H+alpha I. At a fixed theta eigenvalues shift by alpha, so condition improves. At different fitted parameters the likelihood Hessian also changes; the fixed-point identity alone does not prove empirical condition improvement.
Second-order Taylor at MAP: J_alpha(theta) approx J_alpha(theta_MAP)+delta^TH_alpha delta/2, yielding Laplace Gaussian covariance H_alpha^-1. These are approximate posterior credible intervals, not guaranteed frequentist confidence intervals.
For a linearized penalized estimator, sampling covariance approx (H+alpha I)^-1 H (H+alpha I)^-1 under correct specification (local approximation). Bias approx -(H+alpha I)^-1 alpha theta*. Along a fixed eigendirection variance lambda/(lambda+alpha)^2, squared bias alpha^2 (q_j^T theta*)^2/(lambda+alpha)^2. MSE is their sum. Posterior variance 1/(lambda+alpha) differs from sampling variance.

## 7. Newton and numerical verification
Taylor objective J(theta+delta) approx J+g^Tdelta+delta^THdelta/2. Differentiate in delta: g+Hdelta=0. Solve Hs=g, update theta <- theta-t s using Armijo backtracking. Do not explicitly invert for Newton updates. Check gradient norm, coefficient norm and minimum eigenvalue; numerical failures are not formal separation certificates.
For a directional finite difference, (g(theta+hv)-g(theta-hv))/(2h) approximates Hv with O(h^2) truncation error under smoothness. Compare against autograd H.

## 8. Deep learning extension
For logits f_theta, H=J_f^T W J_f+sum_i(q_i-y_i) Hessian(f_i). Unlike linear logits, the second term can make H indefinite. Generalized Gauss-Newton uses first term only. HVP via grad(g^Tv), Lanczos for spectral estimates; posterior precision requires a justified positive definite approximation. For prediction a(theta), delta method variance grad(a)^T Sigma grad(a). Parameter and predictive uncertainty are distinct; calibration, held-out NLL and Brier score are separate evaluation targets. Transformer studies are proposed, not completed.
