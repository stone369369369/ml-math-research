# Maximum likelihood estimation

For iid Bernoulli observations, let $k=\sum_i x_i$.

$$L(p)=p^k(1-p)^{n-k},\qquad \ell(p)=k\log p+(n-k)\log(1-p).$$

$$\ell'(p)=k/p-(n-k)/(1-p).$$

Setting the score to zero gives $k(1-p)=(n-k)p$, hence $\hat p=k/n$. The second derivative $-k/p^2-(n-k)/(1-p)^2$ is strictly negative in the interior. All-zero and all-one samples have boundary solutions.

For iid Gaussian observations and $v=\sigma^2>0$,

$$\ell(\mu,v)=-\frac n2\log(2\pi v)-\frac{\sum_i(x_i-\mu)^2}{2v}.$$

$$\partial_\mu\ell=\sum_i(x_i-\mu)/v,\quad \partial_v\ell=-n/(2v)+\sum_i(x_i-\mu)^2/(2v^2).$$

Setting both to zero yields $\hat\mu=\bar x$ and $\hat v=\sum_i(x_i-\bar x)^2/n$. A positive residual sum of squares is required for an interior variance maximum. The unbiased variance divides by $n-1$.

Example: [2,4,6,8,10] gives mean 6, MLE variance 8, unbiased variance 10.
