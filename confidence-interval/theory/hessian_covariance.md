# Logistic regression curvature
For logits $z=X\theta$, probabilities $p=\sigma(z)$, the summed negative log likelihood is
$$L=\sum_i[\log(1+e^{z_i})-y_i z_i].$$
Since $\partial L/\partial z_i=p_i-y_i$ and $\partial p_i/\partial z_i=p_i(1-p_i)$, the chain rule gives
$$g=X^T(p-y),\qquad H=X^T\operatorname{diag}(p_i(1-p_i))X.$$
For an unpenalized regular MLE under correct specification, $\widehat{\operatorname{Cov}}(\hat\theta)\approx H^{-1}$. With eigendecomposition $H=Q\Lambda Q^T$, covariance eigenvalues are reciprocal curvature eigenvalues. Small curvature indicates weak identification. Component intervals use $\hat\theta_j\pm z\sqrt{(H^{-1})_{jj}}$. No extra division by n is needed for the summed loss.
