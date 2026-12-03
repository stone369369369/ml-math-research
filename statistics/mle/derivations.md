# Mathematical derivations

## 1. Probability versus likelihood

For a fixed parameter, $p(x|\theta)$ is a mass function (or density) over possible observations. For fixed observations, $L(\theta;x)=p(x|\theta)$ is a likelihood function over candidate parameters and need not integrate to one over parameters. For independent observations, $L=\prod_i p(x_i|\theta)$ and $\ell=\log L=\sum_i\log p(x_i|\theta)$. Monotonicity of log gives the same maximizer. Continuous density values are not probabilities of individual points.

## 2. Bernoulli MLE

Let $x_i\in\{0,1\}$, $S=\sum_i x_i$, and $p\in[0,1]$. Then

$$L(p)=p^S(1-p)^{n-S},\quad \ell(p)=S\log p+(n-S)\log(1-p).$$

By the chain rule, $d\log(1-p)/dp=-1/(1-p)$. Thus

$$\ell'(p)=\frac{S}{p}-\frac{n-S}{1-p},\qquad \ell''(p)=-\frac{S}{p^2}-\frac{n-S}{(1-p)^2}.$$

Setting the first derivative to zero yields $S(1-p)=p(n-S)$, hence $\hat p=S/n$. Strict concavity establishes the interior maximum when $0<S<n$; all-zero and all-one samples attain boundary maxima. Example: [1,1,0,1,1] gives 0.8. Under independent sampling, $E[\hat p]=p$ and $\operatorname{Var}(\hat p)=p(1-p)/n$, so MSE equals variance.

## 3. Gaussian MLE

For independent $N(\mu,v)$ observations with variance $v>0$,

$$\ell(\mu,v)=-\frac n2\log(2\pi v)-\frac1{2v}\sum_i(x_i-\mu)^2.$$

Using $\partial_\mu(x_i-\mu)^2=-2(x_i-\mu)$ and $d(v^{-1})/dv=-v^{-2}$ gives

$$\partial_\mu\ell=\frac{\sum_i(x_i-\mu)}v,\qquad \partial_v\ell=-\frac n{2v}+\frac{\sum_i(x_i-\mu)^2}{2v^2}.$$

Solving both equations yields $\hat\mu=\bar x$ and $\hat v=n^{-1}\sum_i(x_i-\bar x)^2$. For nonconstant observations, the mean maximizes the likelihood for every fixed positive variance; the resulting profile likelihood has its unique maximum at the stated variance. Constant observations have no finite maximizer with strictly positive variance. The MLE variance is biased: $E[\hat v]=(n-1)v/n$. Example [2,4,6,8] gives mean 5 and variance 5, not the unbiased estimate 20/3.

## 4. Derive binary cross entropy from MLE

Let $X\in\mathbb R^{n\times d}$ include a column of ones if an intercept is desired, $w\in\mathbb R^d$, $z_i=x_i^Tw$, and $q_i=\sigma(z_i)=1/(1+e^{-z_i})$. Conditional independence gives

$$P(y|X,w)=\prod_i q_i^{y_i}(1-q_i)^{1-y_i}.$$

The mean negative log-likelihood is BCE:

$$J(w)=-\frac1n\sum_i[y_i\log q_i+(1-y_i)\log(1-q_i)].$$

Equivalently, $J=n^{-1}\sum_i[\log(1+e^{z_i})-y_i z_i]$. Computing softplus with logaddexp avoids overflow and taking log of rounded zero probabilities.

## 5. Chain rule and the logistic gradient

For one observation, $J_i=-y_i\log q_i-(1-y_i)\log(1-q_i)$. The computational dependence is $w\to z_i\to q_i\to J_i$. Differentiate each link:

$$\frac{\partial J_i}{\partial q_i}=-\frac{y_i}{q_i}+\frac{1-y_i}{1-q_i},\quad \frac{dq_i}{dz_i}=q_i(1-q_i),\quad \nabla_w z_i=x_i.$$

Multiplying and cancelling terms gives $\nabla_w J_i=[-y_i(1-q_i)+(1-y_i)q_i]x_i=(q_i-y_i)x_i$. Averaging samples gives $g=X^T(q-y)/n$. Gradient descent uses $w_{t+1}=w_t-\eta g_t$.

## 6. Hessian and geometry

Differentiate component $g_j=n^{-1}\sum_i(q_i-y_i)x_{ij}$ with respect to $w_k$:

$$H_{jk}=\frac1n\sum_i x_{ij}q_i(1-q_i)x_{ik}.$$

Therefore $H=X^TDX/n$ where $D=\operatorname{diag}(q_i(1-q_i))$. The matrix is symmetric positive semidefinite because $u^THu=\sum_i D_{ii}(x_i^Tu)^2/n\geq0$. It is positive definite for full-column-rank $X$ and finite logits. Since $D_{ii}\leq1/4$, $\lambda_{\max}(H)\leq\|X\|_2^2/(4n)$, motivating the gradient-descent step size in the implementation. Positive curvature does not by itself guarantee a finite MLE on separable data.

## 7. Mathematical expressions mapped to code

| Expression | NumPy implementation |
|---|---|
| $S/n$ | `x.mean()` |
| $\sum_i(x_i-\bar x)^2/n$ | `np.mean((x-mu)**2)` |
| $z=Xw$ | `X @ w` |
| $q=\sigma(z)$ | `np.exp(-np.logaddexp(0, -z))` |
| $J$ | `np.mean(np.logaddexp(0,z)-y*z)` |
| $g$ | `X.T @ (p-y)/len(y)` |
| $H$ | `X.T @ ((p*(1-p))[:,None]*X)/len(y)` |

The Hessian expression scales rows directly rather than materializing a dense diagonal matrix. Verify the gradient by central differences of the loss, the Hessian by central differences of the gradient, and both against PyTorch automatic differentiation once installed.
