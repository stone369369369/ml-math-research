# Mathematical foundations

## 1. Hypotheses

H1: adaptive Krylov termination can reduce HVP count while retaining useful extremal Ritz estimates relative to fixed depth under the same maximum HVP budget. H2: an Armijo acceptance check can prevent loss-increasing trial steps on the chosen minibatch even when the spectral estimate is unreliable. H3: using spectral information to choose the first AdamW-direction trial improves predictive performance or compute efficiency relative to line search alone. H4: depth changes the usefulness and cost of these procedures. H1/H3/H4 are empirical; H2 concerns the checked batch and arithmetic, not population loss.

## 2. Adaptive Krylov allocation

Let $A$ be symmetric and $\mu_s$ its largest Ritz approximation from probe $s$, with residual $\rho_s=\|Av_s-\mu_sv_s\|$. Define relative diagnostics

$$r=\frac{\max_s\rho_s}{\max(|\max_s\mu_s|,10^{-8})},\qquad d=\frac{\operatorname{sd}(\mu_s)}{\max(|\max_s\mu_s|,10^{-8})}.$$

Start at two probes and depth four. If both diagnostics are at most .03, stop. Otherwise prioritize increasing depth by four when residual is high and the remaining budget permits recomputing all current probes at the new depth; otherwise add one new probe if permitted (up to four). The implementation counts each HVP, including the direct residual product, and charges for recomputation. The ceiling is 54 HVPs per checkpoint. The fixed comparator performs three depth-16 probes (at most 51 HVPs), sharing the same ceiling. Early Krylov breakdown reduces actual cost. This policy is not an adaptive confidence interval: neither small residual nor agreement among probes excludes missed large eigenvalues. See the previous counterexample.

## 3. AdamW direction and preconditioned curvature

For minibatch gradient $g_t$, Adam's bias-corrected moments are

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\hat m_t=m_t/(1-\beta_1^t),\quad \hat v_t=v_t/(1-\beta_2^t).$$

Define $P_t=\operatorname{diag}((\sqrt{\hat v_t}+\epsilon)^{-1})$. The proposed descent direction candidate is

$$d_t=P_t\hat m_t+\gamma\theta_t,$$

with decoupled decay $\gamma=.01$. The fixed-step version $\theta_{t+1}=\theta_t-\eta d_t$ matches AdamW for this setting (unit-tested). For a fixed SPD $P$ and a local quadratic Hessian $H$, the preconditioned gradient iteration's linear operator $I-\eta PH$ is similar to $I-\eta P^{1/2}HP^{1/2}$ because $PH=P^{1/2}(P^{1/2}HP^{1/2})P^{-1/2}$. Thus the symmetric metric curvature $A=P^{1/2}HP^{1/2}$ is more relevant to preconditioned *gradient* steps than the raw Hessian. For each HVP,

$$Av=P^{1/2}H(P^{1/2}v).$$

Freeze $P$ at each checkpoint. AdamW has momentum, time-varying $P$ and decay, so this similarity does not prove its stability. The algorithm uses the transformed Hessian only to guide trial rates.

## 4. Curvature-aware Armijo acceptance

The initial trial is $\eta_0=\min(.012,1.5/\max(B,10^{-8}))$ when both empirical diagnostics pass; otherwise use .003. Here $B=\max_s(\mu_s+\rho_s)+\operatorname{sd}(\mu_s)$ is not a certified upper bound. Hold that starting trial between checkpoints, but backtrack on each current batch independently. The line-search-only comparator always starts at .012; fixed AdamW controls take .003 or .012 with no line search.

If $g^Td\le0$, replace $d$ with $g$ (steepest descent). For $c=10^{-4}$ accept only if the same minibatch objective satisfies

$$f_B(\theta-\eta d)\le f_B(\theta)-c\eta g^Td.$$

Otherwise halve $\eta$ and retry up to eight trials. All trials start from the saved original vector, and failure restores it. Adam moments advance on every attempted update, even rejected ones; fallback steps use the gradient rather than the AdamW direction (thus omit decoupled decay for that step). The monitored function excludes weight decay and is not the regularized objective. No dropout or random augmentation is applied within a line search.

## 5. Conditional nonconvex descent analysis

For a differentiable $L$-smooth deterministic function $f$ and any direction satisfying $g^Td>0$, the descent lemma yields $f(\theta-\eta d)\le f(\theta)-\eta g^Td+L\eta^2\|d\|^2/2$. Consequently Armijo holds whenever

$$0<\eta\le\frac{2(1-c)g^Td}{L\|d\|^2}.$$

Unbounded geometric backtracking therefore terminates for a strict descent direction under the smoothness assumption. A finite retry limit can reject. For deterministic full gradients, directions satisfying $g^Td\ge a\|g\|^2$, $\|d\|\le b\|g\|$ with constants $a,b>0$, initial trial steps uniformly bounded away from zero, a fixed contraction factor and unlimited backtracking, accepted steps have a uniform positive lower bound. If $f$ is bounded below and $L$ uniform, telescope decreases to obtain $\sum_t\|g_t\|^2<\infty$, implying $\|g_t\|\to0$. This establishes stationarity under those assumptions, not global optimality.

In the actual experiment, the acceptance loss and direction are computed on a sampled minibatch. The accepted rate depends on that same minibatch, so it is correlated with the stochastic gradient. The above deterministic proof does not imply expected population loss descent or convergence of the implemented AdamW-direction scheme. Gradient-related constants, smoothness over all paths and sufficiently large retry budgets are not established. Extra assumptions (e.g. interpolation or independent validation and variance control) or a new proof are required for stochastic convergence. The study reports acceptance, rejections, wall time, spectral diagnostics and held-out performance rather than claiming a theorem.
