# Maximum a posteriori estimation

Bayes' rule gives $p(\theta|D)\propto p(D|\theta)p(\theta)$. Maximizing the posterior is equivalent to minimizing NLL minus log prior.

For a Beta prior with parameters $a,b\ge1$, posterior shapes are $a+k,b+n-k$.

$$\ell_{\rm post}=(k+a-1)\log p+(n-k+b-1)\log(1-p)+C.$$

$$\ell'_{\rm post}=(k+a-1)/p-(n-k+b-1)/(1-p).$$

The interior solution is $(k+a-1)/(n+a+b-2)$; a zero numerator or zero complementary numerator gives a boundary mode under these assumptions. The second derivative is negative in the interior.

With $a=1+\lambda m,\ b=1+\lambda(1-m)$, MAP equals $(k+\lambda m)/(n+\lambda)$. Here $m$ is the prior mode for positive strength, not generally the prior mean.

A zero-mean isotropic Gaussian prior of variance $\tau^2$ adds $\|\theta\|^2/(2\tau^2)$ to summed NLL. An independent Laplace prior of scale $b$ adds $\|\theta\|_1/b$.