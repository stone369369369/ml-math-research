# Mathematical derivation
Let iid $X_i\sim Bernoulli(p)$, $K=\sum_i X_i\sim Binomial(n,p)$.
The log likelihood is $\ell(p)=K\log p+(n-K)\log(1-p)$.
Differentiation gives $\ell'(p)=K/p-(n-K)/(1-p)$.
Setting this to zero gives $K(1-p)=(n-K)p$ and $\hat p=K/n$ (boundary solutions when K=0 or n).
Independence gives $Var(\hat p)=n^{-2}\sum_i Var(X_i)=p(1-p)/n$.
For fixed interior p the CLT gives $(\hat p-p)/\sqrt{p(1-p)/n}\Rightarrow N(0,1)$.
Replacing p in the denominator by the MLE gives Wald:
$$L_W,U_W=\hat p\pm z\sqrt{\hat p(1-\hat p)/n}.$$
At K=0 the interval collapses to [0,0].
Wilson instead inverts the score inequality:
$$n(\hat p-p)^2\le z^2p(1-p).$$
Expand and collect:
$$(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2\le0.$$
The discriminant is
$$D=(2n\hat p+z^2)^2-4(n+z^2)n\hat p^2=4nz^2\hat p(1-\hat p)+z^4.$$
The upward quadratic is nonpositive between its roots; dividing numerator and denominator of the quadratic formula by 2n gives
$$L_S,U_S=\frac{\hat p+z^2/(2n)\pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.$$
At K=0 the Wilson interval is $[0,z^2/(n+z^2)]$.
For either method, the law of total probability gives exact coverage:
$$C(p)=\sum_{k=0}^n {n\choose k}p^k(1-p)^{n-k}1\{L(k)\le p\le U(k)\}.$$
Expected width is the same sum with the indicator replaced by $U(k)-L(k)$.
Monte Carlo coverage is the mean of R iid coverage indicators, with estimated standard error $\sqrt{\hat C(1-\hat C)/R}$.
Fisher information for the summed Bernoulli log likelihood is $n/[p(1-p)]$, whose inverse is the variance of the sample proportion. This motivates curvature-based inference but does not establish validity for neural networks.
