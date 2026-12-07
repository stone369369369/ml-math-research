# Mathematical derivations: curvature-based Bayesian inference

## 1. Multivariate Gaussian
For positive definite covariance Sigma, diagonalize Sigma=Q diag(s_i) Q^T and transform u=diag(s_i^-1/2) Q^T(theta-mu). The Jacobian determinant of the inverse transform is sqrt(det Sigma). Since independent standard normal coordinates have density (2pi)^(-d/2) exp(-u^Tu/2), the transformed density is
$$p(\theta)=(2\pi)^{-d/2}|\Sigma|^{-1/2}\exp[-(\theta-\mu)^T\Sigma^{-1}(\theta-\mu)/2].$$
The mean is mu; covariance follows from E[uu^T]=I. Ellipsoid axes are proportional to sqrt(s_i).

## 2. Gaussian prior and MAP
For fixed encoder features X, including a constant intercept column, z=X beta, q=sigmoid(z), Bernoulli likelihood yields summed negative log likelihood J=sum_i[softplus(z_i)-y_i z_i]. Prior N(0,alpha^-1 I) gives negative log prior alpha beta^T beta/2 plus constant. Bayes rule gives posterior proportional to exp(-F), F=J+alpha beta^T beta/2. Differentiate softplus to get q; chain rule gives g=X^T(q-y)+alpha beta. Since dq/dz=q(1-q), differentiate again:
$$H=X^T W X+\alpha I,\quad W=\mathrm{diag}(q_i(1-q_i)).$$
For alpha>0, v^THv=sum_i w_i(x_i^Tv)^2+alpha||v||^2>0 for nonzero v. The head MAP is unique by strong convexity and coercivity.

## 3. Second-order Taylor and Laplace
Let delta=beta-beta_MAP. Apply one-dimensional Taylor to F(beta_MAP+t delta) at t=0: first derivative g^T delta, second derivative delta^TH delta. At a stationary MAP the first derivative vanishes. Thus F approximately F_MAP+delta^TH delta/2, with remainder O(||delta||^3) locally for smooth F. Exponentiate and normalize by the Gaussian integral (2pi)^(d/2) det(H)^(-1/2). Posterior approximately N(beta_MAP,H^-1). This is a local approximation, not an exact posterior for logistic likelihood. Full neural network Hessians can be indefinite.

## 4. Precision, covariance and spectrum
If H=Q diag(lambda) Q^T, inverse is Q diag(1/lambda) Q^T. Directional variance v^T H^-1 v=sum_j (q_j^T v)^2/lambda_j. For H=[[5,3],[3,5]], eigenvalues 8,2, inverse=[[5,-3],[-3,5]]/16. Diagonal precision inversion yields diag(.2,.2), not diag(.3125,.3125). At v=(1,-1)/sqrt(2), full variance=.5, diagonal=.2. At v=(1,1)/sqrt(2), full=.125, diagonal=.2. Diagonal can over- or underestimate predictive directional variance.

## 5. Full, diagonal, low-rank
Write H=G+alpha I, G=X^T W X. Full covariance H^-1. Diagonal precision approximation D=diag(H), covariance D^-1. For eigenpairs (U_k,Lambda_k) of G, H_k=alpha I+U_k Lambda_k U_k^T. On span U_k the inverse eigenvalues are 1/(alpha+lambda_i); on orthogonal complement 1/alpha. Hence
$$\Sigma_k=\alpha^{-1}I-U_k\mathrm{diag}[\lambda_i/(\alpha(\alpha+\lambda_i))]U_k^T.$$
For omitted eigenvalues lambda_j>=0, error along omitted directions equals 1/alpha-1/(alpha+lambda_j)>=0. Thus Sigma_k-Sigma_full is PSD for exact leading eigenspaces. Frobenius error squared is sum over omitted j of these squared differences. Storage of implicit form O(dk), but this pilot materializes dense covariances and uses full eigendecomposition as a reference; it does not benchmark scalable implementations.

## 6. HVP and verification
Differentiating g^Tv for fixed v yields H^T v=Hv for symmetric Hessian. Here Hv=X^T(w*(Xv))+alpha v. Central finite difference [g(beta+h v)-g(beta-h v)]/(2h)=Hv+O(h^2) for smooth objectives. Compare with full analytic H and PyTorch autograd. Lanczos can recover leading eigenpairs from HVPs, but is not used in this small dense benchmark.

## 7. Prediction and uncertainty
For test features f, latent logit is Gaussian with mean f^T beta_MAP and variance f^T Sigma f. Delta-method probability variance approximately [sigmoid(m)(1-sigmoid(m))]^2 f^T Sigma f. Exact Gaussian-logistic integral has no elementary closed form; use S=512 Gaussian coefficient draws and average sigmoid(f^T beta_s).
Law of total variance for Bernoulli outcome: Var(Y|x,D)=E[p(1-p)]+Var(p). First term is conditional aleatoric, second is epistemic within this conditional head model. Their sum equals p_bar(1-p_bar). Encoder uncertainty is excluded.
Predictive entropy h(p_bar)=-p_bar log p_bar-(1-p_bar)log(1-p_bar); mutual information h(p_bar)-E[h(p)] is another epistemic metric, proposed but not measured here.

## 8. Calibration
NLL=-mean[y log p_bar+(1-y) log(1-p_bar)]. Brier=mean[(p_bar-y)^2]. Positive-class ECE uses 10 fixed bins, sum_b |B_b|/N * |mean(p_bar)-mean(y)|. This differs from confidence-of-predicted-class ECE. Accuracy uses threshold .5. Calibration is not guaranteed by Bayesian averaging; bins and finite test sets affect ECE. No test tuning.

## 9. Transformer extension
For a general binary network logit f_theta(x_i), gradient=sum_i(q_i-y_i) grad f_i; Hessian=sum_i[w_i grad f_i grad f_i^T+(q_i-y_i) Hessian(f_i)]. The generalized Gauss-Newton matrix drops the second term, and is PSD. In this pilot the encoder (MLP or one two-head self-attention Transformer encoder layer with position embeddings and mean pooling) is frozen; the head is linear in its parameters, so the second term is exactly zero. Full-network posterior inference is not performed. Future work: matrix-free GGN/HVP, Lanczos residual checks, posterior tail calibration and held-out prior tuning.

## 10. Numerical example
Take X=[[1,0],[1,1]], beta=0, alpha=1, so w=.25. H=[[1.5,.25],[.25,1.25]], determinant=1.8125. Inverse=[[1.25,-.25],[-.25,1.5]]/1.8125. At f=(1,1), logit variance=(1.25-.5+1.5)/1.8125=1.241379; delta-method probability variance approximately 1.241379/16=.077586. This is a local approximation, not a probability confidence interval.
