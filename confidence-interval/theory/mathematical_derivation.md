# Confidence intervals
For iid normal observations, the sample mean has distribution $N(\mu,\sigma^2/n)$. Therefore
$$Z=\frac{\bar X-\mu}{\sigma/\sqrt n}\sim N(0,1).$$
Rearranging $P(-z\le Z\le z)=1-\alpha$ gives
$$\bar X-z\sigma/\sqrt n\le\mu\le\bar X+z\sigma/\sqrt n.$$
With unknown variance, replace sigma by sample standard deviation and use the Student t quantile with n-1 degrees of freedom under normality.

For Bernoulli data, $\hat p=\sum_i x_i/n$, with variance $p(1-p)/n$. Plugging in the estimate gives the approximate Wald interval. Wilson instead inverts the score test:
$$(\hat p-p)^2\le z^2p(1-p)/n.$$
Collect terms:
$$(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2\le0.$$
The two roots are
$$\frac{\hat p+z^2/(2n)\pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.$$
Coverage refers to repetitions of the sampling procedure, not posterior probability for a fixed parameter.
