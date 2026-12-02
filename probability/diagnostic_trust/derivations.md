# Mathematical foundations

## 1. Research hypotheses

H1: directional Taylor-model agreement is a more operational signal than an estimated global spectral maximum for deciding when to refresh curvature. H2: an error-triggered schedule can save HVPs at similar predictive performance relative to a fixed interval. H3: directional trust-region acceptance improves predictive performance or robustness over fixed AdamW. H4: matrix-factor preconditioners supply useful comparisons, but results depend on damping, grafting and learning rate. These hypotheses are empirical and not implied by the mathematics below.

## 2. Taylor model and trust ratio

For twice differentiable minibatch loss $f_B$, let $g=\nabla f_B(\theta)$ and $H=\nabla^2 f_B(\theta)$. The local quadratic model is

$$m(s)=f_B(\theta)+g^Ts+\tfrac12s^THs.$$

If the Hessian is $M$-Lipschitz on the segment, the integral remainder satisfies $|f_B(\theta+s)-m(s)|\le M\|s\|^3/6$. This follows by writing the error as $\int_0^1(1-t)s^T[H(\theta+ts)-H(\theta)]s\,dt$ and bounding its integrand. Thus Taylor prediction can be inaccurate for a large step even with an exact local Hessian.

For an AdamW-style direction $d$, restrict candidate displacements to $s=-\alpha d$, $0\le\alpha\le\Delta/\|d\|$. If $g^Td\le0$, replace $d$ by $g$. Let $k=d^THd=\|d\|^2\kappa$ where $\kappa$ is directional Rayleigh curvature. Predicted reduction is

$$P(\alpha)=\alpha g^Td-\tfrac12\alpha^2k.$$

For $k>0$ and a strict descent direction, its constrained maximizer is $\min(\Delta/\|d\|,g^Td/k)$; for $k\le0$, the maximum lies at the radius boundary. Include an independently fixed trial ceiling .012. This restricted quadratic minimization differs from full trust-region CG or a global eigenvalue learning-rate cap. At scheduled steps we compute $\kappa$ by one HVP on the current complete minibatch. Between measurements, reuse the last scalar Rayleigh value with the new direction norm; it is a stale proxy, not a true current Hessian quadratic form. If predicted reduction is tiny/nonpositive, use the first-order reduction instead and record the fallback.

Evaluate the identical minibatch loss at the trial parameters. Define actual reduction $A=f_B(\theta)-f_B(\theta+s)$, ratio $\rho=A/\max(P,10^{-14})$ and relative discrepancy $e=|A-P|/\max(|P|,10^{-14})$. Accept if $A\ge0$ and $\rho\ge.1$. Shrink radius when $\rho<.25$, and expand up to 4 when $\rho>.75$ and the trial is near the boundary. Otherwise shrink and retry, restoring parameters after four failed trials. The monitored objective excludes decoupled weight decay; Adam moments advance on every attempted update. Acceptance controls only the chosen minibatch, not population loss. When $P$ is near zero, relative discrepancy can be large even for small absolute errors.

## 3. Diagnostic-driven scheduling

At each scheduled checkpoint estimate an extremal Ritz pair on the first 32 samples of the same batch using six Lanczos iterations and a direct residual. This diagnostic is distinct from the directional HVP on the full batch, and all products are counted. No estimated eigenvalue enters the step-size rule. The frequency begins at 20 steps, halves to at least five if $e>.5$, doubles to at most 40 if $e<.1$, and otherwise stays unchanged. If a large mismatch occurs between scheduled measurements after at least five steps, schedule the next measurement early. Compare with fixed interval 20.

The metric is not a confidence bound: model discrepancy includes changing directions, minibatch composition, stale curvature, and higher-order terms, while the extreme Ritz value is estimated on a subset. Correlation is descriptive. For example, for normalized directions $u,v$ and two matrices $H_t,H_s$,

$$|u^TH_tu-v^TH_sv|\le \|H_t-H_s\|_2+2\|H_s\|_2\|u-v\|,$$

which follows from adding/subtracting $u^TH_su$ and applying Cauchy-Schwarz. Even with small parameter change, minibatch curvature and direction can change, making old predictions unreliable.

## 4. Matrix Shampoo-style baseline

For a matrix weight $W\in\mathbb R^{a\times b}$ with gradient $G_t$, accumulate

$$L_t=L_{t-1}+G_tG_t^T,\qquad R_t=R_{t-1}+G_t^TG_t,$$

and form $U_t=(L_t+\delta_L I)^{-1/4}G_t(R_t+\delta_R I)^{-1/4}$. Factors are symmetric PSD; eigenvalue damping avoids singular inverses. We refresh inverse powers every 20 updates and norm-graft the matrix direction to the norm of the Adam moment direction, then add decoupled weight decay. Vectors use the AdamW direction. This reproduces core matrix Shampoo factor operations, not the full published optimizer or large-scale block partition implementation. Relative damping is .01 times mean factor eigenvalue plus a small floor.

## 5. K-FAC-style empirical factors

For a linear layer $z=Wa$, individual weight gradient is $\delta a^T$ where $\delta=\partial\ell/\partial z$. Its vectorized form is $a\otimes\delta$ (column-major ordering). The empirical second moment is approximately factorized by $E[(aa^T)\otimes(\delta\delta^T)]\approx E[aa^T]\otimes E[\delta\delta^T]$. Let $A=E[aa^T]$, $S=E[\delta\delta^T]$. Applying inverse factorization produces matrix direction

$$U=(S+\delta_S I)^{-1}G(A+\delta_A I)^{-1}.$$

For Transformer linear modules we flatten token activation and output-gradient samples, multiply backpropagated output gradients by minibatch size to undo mean loss scaling, compute factors with .95 EMA and refresh damped inverse factors every 20 updates. This is an empirical token-factor approximation; shared weights, token correlations and true predictive-Fisher sampling are not fully accounted for. Positional embeddings and non-linear-module parameters use AdamW. Norm grafting controls direction magnitude and decoupled decay is added. Thus this is explicitly **K-FAC-style**, not a full faithful K-FAC reproduction or a definitive benchmark against production implementations.

## 6. Nonconvex analysis and limits

The same-batch acceptance rule implies nonnegative checked loss reduction for every accepted finite trial. For deterministic full objectives, classical trust-region stationarity results require conditions such as bounded model Hessians, sufficient Cauchy decrease, appropriate radius update rules and smoothness. This implementation uses a restricted possibly momentum-driven direction, a finite retries limit, stale curvature between checkpoints and stochastic minibatches. We do not establish those assumptions or a global first-order convergence theorem. The hard distinction between diagnostic correlation and causal optimization effects is preserved in the report.
