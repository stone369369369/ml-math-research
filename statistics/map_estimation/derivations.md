# Mathematical foundations of MAP

## 1. Bayes rule and the posterior mode

For data $X$ and parameter $\theta$, Bayes rule gives $p(\theta|X)=p(X|\theta)p(\theta)/p(X)$. Because $p(X)$ is constant with respect to $\theta$,

$$\hat\theta_{MAP}=\arg\max_\theta[\log p(X|\theta)+\log p(\theta)].$$

MLE maximizes only the likelihood. MAP maximizes a posterior density in the chosen parameterization; it is not the posterior mean and need not be invariant under nonlinear reparameterization. A constant prior over the same parameter domain recovers MLE when the mode exists.

## 2. Bernoulli likelihood and Beta prior

For S successes in n Bernoulli trials, $p(X|p)\propto p^S(1-p)^{n-S}$. Let $p\sim\operatorname{Beta}(a,b)$, with density proportional to $p^{a-1}(1-p)^{b-1}$. The posterior is $\operatorname{Beta}(a+S,b+n-S)$ and its log density up to a constant is

$$\ell(p)=(S+a-1)\log p+(n-S+b-1)\log(1-p).$$

Differentiate: $\ell'(p)=(S+a-1)/p-(n-S+b-1)/(1-p)$. Setting this to zero gives $S+a-1=p(n+a+b-2)$, hence

$$\hat p_{MAP}=\frac{S+a-1}{n+a+b-2}.$$

The second derivative is negative at an interior mode when posterior shape parameters exceed one. Use $a=1+sm$, $b=1+s(1-m)$ with $s\ge0$, $0<m<1$. Then $\hat p=(S+sm)/(n+s)$; at s=0 the MLE is recovered (including boundary modes). With S=4,n=5,m=0.5,s=10, MLE=0.8 and MAP=0.6. The prior has a mode at m for s>0, not necessarily mean m.

## 3. Gaussian mean with known variance

Assume $x_i\sim N(\mu,v)$ with v known and $\mu\sim N(m,\tau^2)$. The negative log posterior, dropping constants, is

$$J(\mu)=\frac1{2v}\sum_i(x_i-\mu)^2+\frac{(\mu-m)^2}{2\tau^2}.$$

The derivative is $(n\mu-\sum_i x_i)/v+(\mu-m)/\tau^2$. Setting it to zero gives

$$\hat\mu_{MAP}=\frac{n\bar x+v\alpha m}{n+v\alpha},\quad \alpha=1/\tau^2.$$

Second derivative $n/v+\alpha>0$ proves a unique minimum. Put $s=v\alpha$ to match the Beta shrinkage parameterization. For n=5, sample mean 4, v=2, prior mean 0 and alpha=2.5, MAP=2 while MLE=4. Precision zero is the flat-prior limit on the mean.

## 4. Exact bias-variance tradeoff

Both examples have the form $T=(n\bar X+sm)/(n+s)$, with $E[\bar X]=\theta$, $\operatorname{Var}(\bar X)=v/n$. Therefore

$$\operatorname{Bias}(T)=\frac{s(m-\theta)}{n+s},\qquad \operatorname{Var}(T)=\frac{nv}{(n+s)^2}.$$

$$\operatorname{MSE}(T)=\frac{nv+s^2(m-\theta)^2}{(n+s)^2}.$$

MLE risk is $v/n$. For s>0, MAP reduces MSE exactly when $s(m-\theta)^2<v(2+s/n)$. This exposes the tradeoff between reducing variance and introducing prior-induced bias. In Bernoulli experiments v=p(1-p); Gaussian v is the known noise variance.

## 5. Gaussian/Laplace priors and regularization

Let $X$ include an intercept and $P=\operatorname{diag}(0,1,\ldots,1)$. A Gaussian prior with precision alpha on each feature weight, and a flat intercept prior, gives

$$J(w)=\sum_i[\log(1+e^{x_i^Tw})-y_i x_i^Tw]+\frac\alpha2 w^TPw.$$

Thus Gaussian MAP equals L2 regularization (ridge). If using average NLL rather than the sum, the coefficient is alpha/n. An independent Laplace prior $p(w_j)\propto\exp(-\lambda|w_j|)$ instead gives an L1 penalty; it is nondifferentiable at zero, motivating subgradient or proximal methods. L1 is discussed here, not experimentally evaluated.

## 6. Gradient, Hessian and optimization

Let $q=\sigma(Xw)$, $D=\operatorname{diag}(q_i(1-q_i))$. Apply the chain rule to each BCE term: $dJ_i/dz_i=q_i-y_i$, and $\nabla_w z_i=x_i$. Differentiating again gives

$$g=X^T(q-y)+\alpha Pw,\qquad H=X^TDX+\alpha P.$$

For the unpenalized intercept, the curvature contribution is zero; the positive prior term regularizes feature directions. Newton solves $Hs=g$, then updates $w\leftarrow w-\eta s$ with backtracking. The implementation adds 1e-10 to the solver matrix, not the objective. A small gradient alone does not prove finite MLE existence on separable data.

## 7. From formulas to code

| Mathematical object | Implementation |
|---|---|
| $(S+sm)/(n+s)$ | `beta_map` |
| $(n*mean+v*alpha*m)/(n+v*alpha)$ | `normal_map` |
| Exact squared-error risk | `risk` |
| Negative log posterior | `objective` |
| Newton direction | `np.linalg.solve(H+...,g)` |
| Predictive risk | `metrics` |
| Monte Carlo comparison | `parameter_experiments`, `logistic_experiments` |
