# Mathematical foundations and algorithm derivations

## 1. Bernoulli likelihood and Gaussian-prior MAP
For input $x_i$ and Transformer logit $f_\theta(x_i)=z_i$, $p_i=\sigma(z_i)$ and $y_i\sim\mathrm{Bernoulli}(p_i)$. The negative log posterior under prior $\mathcal N(0,\alpha^{-1}I)$, up to a constant, is
$$L(\theta)=\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac{\alpha}{2}\|\theta\|^2.$$
Using $d\log(1+e^z)/dz=\sigma(z)$ and $\sigma'(z)=p(1-p)$, define $J_i=\nabla_\theta z_i^T$, with rows stacked in $J$. Then
$$g=\nabla L=J^T(p-y)+\alpha\theta.$$

## 2. Observed Hessian versus model Fisher
Differentiate the gradient via the product rule:
$$H=J^TWJ+\sum_i(p_i-y_i)\nabla_\theta^2 z_i+\alpha I,\quad W=\operatorname{diag}(p_i(1-p_i)).$$
The conditional likelihood score for one model-generated label is $(Y_i-p_i)J_i^T$. Its conditional mean is zero and variance factor is $p_i(1-p_i)$. The summed model Fisher (not the observed empirical outer product) is
$$F=J^TWJ.$$
It also equals the expected likelihood Hessian conditional on inputs when the expectation is under the model, since $E_\theta[p_i-Y_i]=0$. For Bernoulli logits it is the generalized Gauss-Newton matrix. The prior precision is not likelihood information; denote the regularized precision $A=F+\alpha I$. For $\alpha>0$, $v^TAv=\|W^{1/2}Jv\|^2+\alpha\|v\|^2\ge\alpha\|v\|^2$. This proves positive definiteness even if the observed $H$ is indefinite.

## 3. Matrix-free curvature
Use forward-mode JVP to compute $u=Jv$ and reverse-mode VJP to compute $J^T(Wu)$. Hence
$$Av=J^T[W(Jv)]+\alpha v.$$
No parameter-by-parameter matrix is needed during optimization or approximate inference. The dense matrix is formed only in the numerical reference path. The evaluation code does materialize test logit gradients, so memory is not fully independent of test-query count.
The observed Hessian product is $Hv=\mathrm{JVP}(\nabla L,\theta,v)$, retaining nonlinear residual curvature.

## 4. Spectral diagnostics
Starting from a unit vector, construct an orthonormal Krylov basis $V_k$ with full reorthogonalization; compute $T_k=V_k^THV_k$ (or replace $H$ by $A$). Eigenvalues of $T_k$ are Ritz values. Rayleigh-Ritz gives $\lambda_{\min}(H)\le\lambda_{\min}(T_k)\le\lambda_{\max}(T_k)\le\lambda_{\max}(H)$. A negative Ritz value detects a negative direction, but a positive minimum Ritz value does not prove that $H$ is PSD. Eight-step approximations are not exact full spectra. The diagnostic is measured after training and is not used to choose step sizes in this pilot.

## 5. Inexact damped Fisher step
Solve the quadratic surrogate $\min_d \frac12d^TAd-g^Td$ by CG, yielding $d\approx A^{-1}g$. From $x_0=0,r_0=b,d_0=r_0$,
$$t_k=\frac{r_k^Tr_k}{d_k^TAd_k},\quad x_{k+1}=x_k+t_kd_k,\quad r_{k+1}=r_k-t_kAd_k,$$
$$\beta_k=\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k},\quad d_{k+1}=r_{k+1}+\beta_kd_k.$$
For a descent direction the outer update is $\theta^+=\theta-\eta d$, with Armijo acceptance $L(\theta^+)\le L(\theta)-10^{-4}\eta g^Td$. Starting at $\eta=1$, halve at most 12 times; if none succeeds, retain the old parameters.

## 6. Linearized Gaussian posterior and scalar predictive variance
At a finite-iteration estimate $\hat\theta$, approximate the posterior by $\mathcal N(\hat\theta,A^{-1})$. This is a GGN-Laplace approximation, most justified near a suitable MAP optimum. Linearize a query logit with gradient $b=\nabla f_{\hat\theta}(x_*)$:
$$f_\theta(x_*)\approx f_{\hat\theta}(x_*)+b^T(\theta-\hat\theta),\qquad v_*=b^TA^{-1}b.$$
The predictive Bernoulli probability is $E_{Z\sim\mathcal N(f_{\hat\theta}(x_*),v_*)}[\sigma(Z)]$, approximated by 24-node Gauss-Hermite quadrature. This is marginal logit variance, not full joint covariance across inputs, nor exact posterior uncertainty.

## 7. Residual-based variance certificate
Let $s_k$ approximate $A^{-1}b$ and $r=b-As_k$. Then
$$v_*-\hat v=b^TA^{-1}r,\qquad \hat v=b^Ts_k.$$
Cauchy-Schwarz and $\|A^{-1}\|_2\le 1/\alpha$ imply
$$|v_*-\hat v|\le B=\|b\|\|r\|/\alpha.$$
For a positive $\hat v$, accepting $B\le\epsilon\hat v$ implies $v_*\ge(1-\epsilon)\hat v$ and hence relative true error at most $\epsilon/(1-\epsilon)$. With $\epsilon=.1$ the worst-case relative-to-truth guarantee is 11.11%, not 10%. If the iteration cap is reached, the criterion is not automatically satisfied; the final residual is recomputed and coverage is measured. Floating-point checks include small numerical slack when comparing to dense reference.
The code stops using recursive residuals and recomputes a true residual once at the end; it does not retry after failed certification. All recorded certified inference queries met the final bound.

A sharper **unimplemented extension** is available for CG/Galerkin: if $s_k^Tr_k=0$, then
$$v_*-b^Ts_k=r_k^TA^{-1}r_k\le\|r_k\|^2/\alpha.$$
Proof: expand $b=As_k+r_k$, substitute into the quadratic form, and use orthogonality. In finite precision without exact orthogonality the difference is $s_k^Tr_k+r_k^TA^{-1}r_k$; a robust absolute upper bound is $|s_k^Tr_k|+\|r_k\|^2/\alpha$. Test this against the existing Cauchy-Schwarz bound before adopting it.

## 8. Joint training diagnostic
At each outer step compute the query gradient $b=\nabla_\theta[\frac14\sum_{j=1}^4 f_\theta(q_j)]$ from disjoint unlabeled inputs. Run CG on $As=b$ with relative residual threshold .1 and variance bound threshold .1 of the estimate (max 8 steps). Let $k_q$ be the actual iteration count. Run gradient CG on $Ad=g$ with residual threshold .1 and minimum iteration count $k_q$ (max 8, allowing early numerical convergence). Backtrack using the objective.
This is two independent solves, not block CG or shared Krylov recycling. The covariance diagnostic refers to the mean query logit and can suffer cancellation. The cap may prevent either criterion from being attained. The proposed connection to gradient quality is a hypothesis, not a theorem. The experiment rejects a practical cost advantage in its current implementation.

## 9. Computational accounting
With parameter count $P$ and $k$ Krylov iterations, basic CG stores $O(P)$ working vectors; explicit dense precision requires $O(P^2)$ storage. Full reorthogonalized spectral diagnostics store $O(kP)$ vectors. These exclude model activations, autodiff state and query gradients. Each Fisher call consists of JVP, weighted multiplication and VJP. Recomputing true residual adds one call. Query gradient construction and line-search forward passes add cost outside the Fisher counter; comparisons to Adam require wall-clock and matched resource budgets. No measured large-scale memory claim is made.
