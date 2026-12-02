# Mathematical foundations

## 1. Research hypotheses

H1: increasing random probe count improves expected extremal Ritz approximation and reduces stochastic trace error. H2: residual inflation and observed probe spread provide an empirical guard against underestimating the largest eigenvalue. H3: that guard improves training performance or reduces instability relative to nominal Ritz capping, fixed SGD and AdamW under matched update budgets. These are hypotheses; none is a universal theoretical consequence of the others.

## 2. Ritz residual: what it proves and what it does not

For a real symmetric Hessian $H=U\Lambda U^T$, approximate eigenpair $(\mu,v)$ with $\|v\|=1$, define residual $r=Hv-\mu v$. Expand $v=\sum_i c_i u_i$, so

$$\|r\|^2=\sum_i c_i^2(\lambda_i-\mu)^2\ge\min_i|\lambda_i-\mu|^2.$$

Therefore at least one eigenvalue lies in $[\mu-\|r\|,\mu+\|r\|]$. This does not identify it as the largest eigenvalue. In Lanczos, $T_m=Q_m^THQ_m$ in exact arithmetic. If $T_m u=\mu u$, then $v=Q_mu$ and the recurrence yields $Hv-\mu v=\beta_m q_{m+1}e_m^Tu$. Its norm is $|\beta_m u_m|$. We instead compute the residual directly by another HVP to account for numerical reorthogonalization.

Counterexample: $H=\operatorname{diag}(1,100)$ and $q=e_1$. Lanczos terminates immediately with Ritz value 1 and zero residual, even though the largest eigenvalue is 100. The interval theorem is still satisfied. Thus neither arbitrarily small residual nor a single converged Krylov run certifies a global maximum. The test suite explicitly verifies the counterexample.

## 3. Probe count and uncertainty

For independent Rademacher probes $r_s\in\{-1,1\}^P$, $E[r_sr_s^T]=I$, so $E[r_s^THr_s]=\operatorname{tr}H$. For a symmetric matrix,

$$\operatorname{Var}(r^THr)=2\sum_{i\ne j}H_{ij}^2.$$

Proof: diagonal contributions are deterministic, and $r^THr=\operatorname{tr}H+2\sum_{i<j}H_{ij}r_ir_j$. Distinct unordered pairs have zero covariance. Averaging $S$ independent probes divides the variance by $S$. The estimated standard error is sample standard deviation divided by $\sqrt S$; with one probe it is undefined and recorded as null. The trace estimate is signed and can be noisy if large positive and negative eigenvalues cancel. Lanczos quadrature's first moment equals the direct Rayleigh estimate, so adding depth does not reduce this source of random error.

For the maximum eigenvalue, take the largest Ritz value across probes. With nested probes, this maximum cannot decrease, and in exact arithmetic it remains below the true upper spectral edge by Rayleigh-Ritz. Probe-to-probe standard deviation is an empirical dispersion metric, not the standard error of an unbiased estimator: individual Ritz values can share systematic downward bias.

## 4. Proposed residual-spread cap

At a fixed checkpoint, for each probe compute largest Ritz value $\mu_s$, normalized Ritz vector $v_s$, residual $\rho_s=\|Hv_s-\mu_sv_s\|$. Let $s_\mu$ be the sample standard deviation of the Ritz values. Define an inflated empirical proxy

$$B=\max_s(\mu_s+\rho_s)+s_\mu.$$

The proposed step is $\eta=\min(\eta_0,1/\max(B,10^{-6}))$, compared with the nominal Ritz cap replacing $B$ by $\max_s\mu_s$. Since $B\ge\max_s\mu_s$, the residual-spread step is never larger at the same checkpoint. The proxy is deliberately conservative but is neither a certified eigenvalue bound nor a statistical confidence interval. Coverage is assessed empirically only when the exact Hessian is known. An alternative algorithm might decide when to increase probes or Krylov depth rather than always shrinking the step; that remains future work.

## 5. Nonconvex optimization and the limits of local curvature

Suppose $f$ has an $L$-Lipschitz gradient along the entire update segment. Taylor integration or the descent lemma gives

$$f(\theta-\eta g)\le f(\theta)-\eta\nabla f(\theta)^Tg+\tfrac{L\eta^2}{2}\|g\|^2.$$

For deterministic gradient descent with $g=\nabla f$, $0<\eta<2/L$ gives a decrease unless the gradient is zero; this does not require convexity. For an unbiased stochastic gradient conditioned on the current iterate and a step chosen before its sampling, with conditional noise variance at most $\sigma^2$,

$$E[f(\theta-\eta g)\mid\theta]\le f(\theta)-\eta(1-L\eta/2)\|\nabla f(\theta)\|^2+L\eta^2\sigma^2/2.$$

The variance term explains why even a conservative step cannot guarantee a decrease in each stochastic update. In contrast to a fixed convex quadratic, a local Hessian Ritz value is not a global smoothness bound; it misses curvature changes along the segment, and a small batch differs from the population objective. AdamW applies adaptive preconditioning and decoupled weight decay; a scalar Hessian-only learning-rate bound cannot be transferred to its updates directly. The proposed cap operates only on SGD. We make no convergence or stability guarantee from the local diagnostics.
