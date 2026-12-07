# Mathematical foundations: Wald and Wilson confidence intervals

## 1. Statistical model and notation

Let $X_1,\ldots,X_n$ be independent Bernoulli observations with a common success probability $p\in(0,1)$. Define the sufficient statistic $K=\sum_i X_i$ and the observed proportion $q=K/n$. Write $z=\Phi^{-1}(1-\alpha/2)$; for 95% nominal confidence, $z\approx1.959964$.

$$
P_p(X_i=x)=p^x(1-p)^{1-x},\quad x\in\{0,1\}.
$$

Independence gives the joint likelihood:

$$
L(p)=\prod_{i=1}^n p^{x_i}(1-p)^{1-x_i}
=p^{\sum_i x_i}(1-p)^{n-\sum_i x_i}
=p^K(1-p)^{n-K}.
$$

Counting the possible arrangements of $k$ successes gives

$$
P_p(K=k)=\binom nk p^k(1-p)^{n-k}.
$$

## 2. Maximum likelihood estimation

Taking logarithms converts the product into a sum:

$$
\ell(p)=K\log p+(n-K)\log(1-p).
$$

Differentiate using the chain rule:

$$
\frac{d}{dp}\log(1-p)=\frac{-1}{1-p}.
$$

$$
\begin{aligned}
\ell'(p)&=\frac Kp-\frac{n-K}{1-p}\\
&=\frac{K(1-p)-(n-K)p}{p(1-p)}\\
&=\frac{K-np}{p(1-p)}.
\end{aligned}
$$

Set the numerator equal to zero: $K-np=0$, hence

$$
\hat p=q=\frac Kn.
$$

Differentiate again:

$$
\ell''(p)=-\frac K{p^2}-\frac{n-K}{(1-p)^2}.
$$

For interior counts this is negative, establishing a unique interior maximum. For $K=0$ or $K=n$, maximizing on the closed parameter space gives the corresponding boundary MLE.

## 3. Expectation, variance and standard error

Because $X_i^2=X_i$,

$$
E[X_i]=p,\qquad E[X_i^2]=p.
$$

$$
\operatorname{Var}(X_i)=E[X_i^2]-E[X_i]^2=p-p^2=p(1-p).
$$

Linearity of expectation gives

$$
E[q]=\frac1n\sum_{i=1}^n E[X_i]=p.
$$

Expanding the variance and using independence gives

$$
\begin{aligned}
\operatorname{Var}(q)&=\frac1{n^2}\left(\sum_i\operatorname{Var}(X_i)+2\sum_{i<j}\operatorname{Cov}(X_i,X_j)\right)\\
&=\frac{np(1-p)}{n^2}\\
&=\frac{p(1-p)}n.
\end{aligned}
$$

Therefore the sampling standard error is

$$
SE(q)=\sqrt{\frac{p(1-p)}n}.
$$

This is an exact variance formula, not an exact normal approximation.

## 4. Wald interval: derivation from the central limit theorem

For fixed interior $p$, the central limit theorem implies

$$
Z_n=\frac{q-p}{\sqrt{p(1-p)/n}}\Rightarrow N(0,1).
$$

Consistency of $q$ and Slutsky's theorem justify replacing the unknown denominator with its plug-in estimate asymptotically:

$$
\widehat{SE}=\sqrt{\frac{q(1-q)}n}.
$$

On the event $0<q<1$, the approximate central probability statement is

$$
-z\le\frac{q-p}{\widehat{SE}}\le z.
$$

Multiplying by the positive denominator gives

$$
-z\widehat{SE}\le q-p\le z\widehat{SE}.
$$

Subtract $q$, multiply by minus one (reversing inequalities), then reorder:

$$
q-z\widehat{SE}\le p\le q+z\widehat{SE}.
$$

Thus

$$
[L_W,U_W]=\left[q-z\sqrt{\frac{q(1-q)}n},\ q+z\sqrt{\frac{q(1-q)}n}\right].
$$

At $K=0$, the plug-in variance vanishes and the formula gives $[0,0]$; at $K=n$, it gives $[1,1]$. The derivation by division is not valid at those counts, but the interval formula is defined there. The raw Wald interval can extend outside the parameter space. The experiment retains raw endpoints so its width is not the width of a clipped Wald interval.

## 5. Fisher information and the score statistic

The score for the full sample is

$$
S(p)=\ell'(p)=\frac{K-np}{p(1-p)}.
$$

Using $E[K]=np$ and $\operatorname{Var}(K)=np(1-p)$:

$$
E[S(p)]=0,\qquad \operatorname{Var}(S(p))=\frac{np(1-p)}{p^2(1-p)^2}=\frac n{p(1-p)}.
$$

The expected negative Hessian gives the same information:

$$
\begin{aligned}
I_n(p)&=-E[\ell''(p)]\\
&=\frac{np}{p^2}+\frac{n(1-p)}{(1-p)^2}\\
&=\frac np+\frac n{1-p}\\
&=\frac n{p(1-p)}.
\end{aligned}
$$

Consequently $I_n(p)^{-1}=p(1-p)/n=\operatorname{Var}(q)$ exactly in this model. The standardized score is

$$
\frac{S(p)}{\sqrt{I_n(p)}}=\frac{q-p}{\sqrt{p(1-p)/n}}.
$$

Unlike Wald, the score statistic evaluates variance under the candidate null parameter $p$ rather than the observed proportion.

## 6. Wilson interval: inversion of the score test

Retain candidate values of $p$ satisfying

$$
\left|\frac{q-p}{\sqrt{p(1-p)/n}}\right|\le z.
$$

For interior $p$, squaring both sides and multiplying by the positive denominator yields

$$
n(q-p)^2\le z^2p(1-p).
$$

Expand and move all terms to the left:

$$
\begin{aligned}
n(q^2-2qp+p^2)&\le z^2p-z^2p^2\\
nq^2-2nqp+np^2-z^2p+z^2p^2&\le0\\
(n+z^2)p^2-(2nq+z^2)p+nq^2&\le0.
\end{aligned}
$$

Let $a=n+z^2$, $b=-(2nq+z^2)$ and $c=nq^2$. Since $a>0$, the quadratic is nonpositive between its roots. The discriminant simplifies as follows:

$$
\begin{aligned}
\Delta&=b^2-4ac\\
&=(2nq+z^2)^2-4(n+z^2)nq^2\\
&=4n^2q^2+4nqz^2+z^4-4n^2q^2-4nz^2q^2\\
&=4nz^2q(1-q)+z^4.
\end{aligned}
$$

Apply the quadratic formula:

$$
p_{\pm}=\frac{2nq+z^2\pm\sqrt{4nz^2q(1-q)+z^4}}{2(n+z^2)}.
$$

Factor $4n^2z^2$ under the square root and divide numerator and denominator by $2n$:

$$
\boxed{p_{\pm}=\frac{q+z^2/(2n)\pm z\sqrt{q(1-q)/n+z^2/(4n^2)}}{1+z^2/n}}.
$$

The lower root is $L_S$ and the upper root is $U_S$. The formula extends continuously to boundary counts. The center and half-width are

$$
c_S=\frac{nq+z^2/2}{n+z^2},\qquad h_S=\frac{z\sqrt{q(1-q)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

The center can also be expressed as a weighted average:

$$
c_S=\frac n{n+z^2}q+\frac{z^2}{n+z^2}\frac12.
$$

At $q=0$, substitution gives $c_S=h_S=z^2/[2(n+z^2)]$, so

$$
[L_S,U_S]=[0,z^2/(n+z^2)].
$$

At $q=1$ symmetry gives $[n/(n+z^2),1]$. The roots lie in $[0,1]$ in exact arithmetic; the implementation clips tiny floating-point excursions. Wilson is score-based, not a Bayesian credible interval, and does not guarantee exact nominal coverage.

## 7. Worked calculations

### Example A: zero successes, n=10

With $q=0$ and $z^2\approx3.841459$, Wald has zero half-width. Wilson gives

$$
U_S=\frac{3.841459}{10+3.841459}\approx0.2775.
$$

If $p=0.02$, the probability of this outcome is $(0.98)^{10}\approx0.817073$. Wald therefore misses the true parameter on at least 81.7% of repetitions.

### Example B: five successes, n=10

With $q=0.5$, Wald has half-width $1.959964\sqrt{0.25/10}\approx0.3099$, giving approximately $[0.1901,0.8099]$. Wilson has center 0.5 and

$$
h_S=\frac{1.959964\sqrt{0.25/10+3.841459/400}}{1+3.841459/10}\approx0.2634.
$$

The Wilson interval is approximately $[0.2366,0.7634]$. Thus Wilson need not always be wider.

## 8. Exact finite-sample coverage and expected width

Let $A_m(k;p)=\mathbf{1}\{L_m(k)\le p\le U_m(k)\}$ for method $m$. Before sampling, the interval is random, whereas $p$ is fixed. Conditioning on all possible counts gives

$$
\begin{aligned}
C_m(n,p)&=P_p(L_m(K)\le p\le U_m(K))\\
&=\sum_{k=0}^n P_p(K=k)A_m(k;p)\\
&=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}A_m(k;p).
\end{aligned}
$$

For Wilson the acceptance set can equivalently be written

$$
|k-np|\le z\sqrt{np(1-p)}.
$$

For Wald the corresponding condition is

$$
|k-np|\le z\sqrt{k(1-k/n)}.
$$

At $n=10,p=0.02$, Wilson accepts counts 0 and 1; Wald accepts counts 1, 2 and 3. Thus

$$
C_S=0.98^{10}+10(0.02)0.98^9\approx0.98382236,
$$

$$
C_W=\sum_{k=1}^3\binom{10}{k}0.02^k0.98^{10-k}\approx0.18289669.
$$

The width is $W_m(k)=U_m(k)-L_m(k)$. Its expectation is

$$
E_p[W_m(K)]=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}W_m(k).
$$

These are finite sums, evaluated numerically, not simulation estimates. Discrete acceptance sets change with $p$ and $n$, so coverage can oscillate around the nominal level.

## 9. Monte Carlo estimation and paired comparison

Generate independent $K_r\sim\operatorname{Binomial}(n,p)$ for $r=1,\ldots,R$. Define $A_{mr}=A_m(K_r;p)$. Then

$$
\hat C_m=\frac1R\sum_r A_{mr},\qquad E[\hat C_m]=C_m,\qquad \operatorname{Var}(\hat C_m)=\frac{C_m(1-C_m)}R.
$$

Substitution yields

$$
\widehat{MCSE}_m=\sqrt{\frac{\hat C_m(1-\hat C_m)}R}.
$$

Because the two methods share the same counts, use paired differences $D_r=A_{Sr}-A_{Wr}$:

$$
\hat\Delta=\frac1R\sum_rD_r,\qquad \widehat{SE}(\hat\Delta)=\sqrt{\frac{\sum_r(D_r-\hat\Delta)^2}{R(R-1)}}.
$$

An exact paired variance can also be obtained by summing $D(k)^2$ against the binomial mass and subtracting $(C_S-C_W)^2$. Do not treat paired coverage estimates as independent.

Define absolute calibration error $|C_m-(1-\alpha)|$ separately from the signed coverage difference and expected width. A narrower interval is desirable only when its coverage remains adequate.

## 10. Connection to logistic regression and machine learning

For a fixed classifier evaluated on independent, identically distributed test examples, $X_i=\mathbf{1}\{\hat y_i=y_i\}$ is Bernoulli with common marginal accuracy $p$. Wilson therefore gives a score-based interval for that accuracy. This does not quantify training-set variability or account for dependent or adaptively selected test observations.

For logistic regression with design $X$, probabilities $\pi_i=\sigma(x_i^Tw)$, and summed negative log likelihood $J$,

$$
\nabla J=X^T(\pi-y),\qquad H=X^T\operatorname{diag}(\pi_i(1-\pi_i))X.
$$

The intercept-only case has $p=\sigma(w)$, $J'(w)=np-K$, and $J''(w)=np(1-p)$. Under regular interior conditions the inverse Hessian approximates the variance of the logit estimate. The delta method gives

$$
\operatorname{Var}(\hat p)\approx [p(1-p)]^2\frac1{np(1-p)}=\frac{p(1-p)}n.
$$

This links the scalar Bernoulli problem to curvature-based inference. Boundary counts produce infinite logit MLEs; high-dimensional or singular neural-network Hessians need additional analysis. No neural network inference claim is established by this experiment.

## References

- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. JASA, 22, 209–212.
- Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval estimation for a binomial proportion. Statistical Science, 16, 101–133.
