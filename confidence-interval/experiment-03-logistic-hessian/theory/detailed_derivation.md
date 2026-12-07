# Experiment 03 — Mathematical foundations and detailed calculations

## 1. Mathematical definition and notation

We study independent binary responses conditional on Gaussian predictors. Logistic regression models a conditional probability, not a linear response. The summed negative log-likelihood is the objective throughout.

| Symbol | Definition | Shape |
|---|---|---|
| n | number of observations | scalar |
| d | number of coefficients | scalar |
| X | design matrix with row x_i^T | n by d |
| y | observed binary responses | n |
| beta | fixed data-generating coefficient vector | d |
| theta | candidate coefficient vector | d |
| z | vector of logits X theta | n |
| q | sigmoid probabilities | n |
| J | summed negative log-likelihood | scalar |
| g | gradient of J | d |
| H | Hessian of J | d by d |
| alpha | Gaussian prior precision; zero denotes unpenalized fitting | scalar |
| rho | predictor equicorrelation | scalar |
| Q | orthogonal matrix of eigenvectors | d by d |
| lambda_j | jth curvature eigenvalue | scalar |

The model assumes

$$
z_i=x_i^T\theta=\sum_{j=1}^d x_{ij}\theta_j,\qquad q_i=\frac1{1+e^{-z_i}},\qquad Y_i\mid x_i\sim\operatorname{Bernoulli}(q_i).
$$

## 2. Symbolic derivation of the likelihood and stable BCE

The probability of a single observed binary response is

$$
P(Y_i=y_i\mid x_i,\theta)=q_i^{y_i}(1-q_i)^{1-y_i}.
$$

Conditional independence gives

$$
L(\theta)=\prod_{i=1}^n q_i^{y_i}(1-q_i)^{1-y_i}.
$$

Taking logarithms and negating gives

$$
J(\theta)=-\sum_i[y_i\log q_i+(1-y_i)\log(1-q_i)].
$$

Substitute $q_i=e^{z_i}/(1+e^{z_i})$ and $1-q_i=1/(1+e^{z_i})$. Then

$$
\log q_i=z_i-\log(1+e^{z_i}),\qquad \log(1-q_i)=-\log(1+e^{z_i}).
$$

Therefore

$$
\begin{aligned}
J_i&=-y_i[z_i-\log(1+e^{z_i})]+(1-y_i)\log(1+e^{z_i})\\
&=-y_i z_i+[y_i+1-y_i]\log(1+e^{z_i})\\
&=\log(1+e^{z_i})-y_i z_i.
\end{aligned}
$$

The implementation uses logaddexp(0,z) to avoid overflow.

## 3. Step-by-step first and second derivatives

### 3.1 Gradient: chain rule

$$
\frac{\partial J_i}{\partial q_i}=-\frac{y_i}{q_i}+\frac{1-y_i}{1-q_i}
=\frac{-y_i(1-q_i)+(1-y_i)q_i}{q_i(1-q_i)}
=\frac{q_i-y_i}{q_i(1-q_i)}.
$$

Differentiating the sigmoid using the power and chain rules:

$$
\begin{aligned}
\frac{dq_i}{dz_i}
&=-(1+e^{-z_i})^{-2}(-e^{-z_i})\\
&=\frac{e^{-z_i}}{(1+e^{-z_i})^2}\\
&=\frac1{1+e^{-z_i}}\frac{e^{-z_i}}{1+e^{-z_i}}\\
&=q_i(1-q_i).
\end{aligned}
$$

Because $z_i=\sum_k x_{ik}\theta_k$, we have $\partial z_i/\partial\theta_j=x_{ij}$. Multiplying the three factors,

$$
\frac{\partial J_i}{\partial\theta_j}
=\frac{q_i-y_i}{q_i(1-q_i)}q_i(1-q_i)x_{ij}=(q_i-y_i)x_{ij}.
$$

Summing over observations produces

$$
\boxed{g=\nabla_\theta J=X^T(q-y)}.
$$

### 3.2 Hessian: differentiate the gradient

$$
\begin{aligned}
H_{jk}&=\frac{\partial}{\partial\theta_k}\sum_i(q_i-y_i)x_{ij}\\
&=\sum_i x_{ij}\frac{\partial q_i}{\partial z_i}\frac{\partial z_i}{\partial\theta_k}\\
&=\sum_i q_i(1-q_i)x_{ij}x_{ik}.
\end{aligned}
$$

Define $W=\operatorname{diag}(q_i(1-q_i))$. Entrywise matrix multiplication gives the same sum, hence

$$
\boxed{H=X^TWX}.
$$

The matrix dimensions are $(d\times n)(n\times n)(n\times d)=d\times d$.

## 4. Mathematical proofs: positive curvature, information and covariance

For any real vector v,

$$
v^THv=(Xv)^TW(Xv)=\sum_i q_i(1-q_i)(x_i^Tv)^2\ge0.
$$

Finite logits imply every weight is positive. If X has full column rank, $Xv\ne0$ for nonzero v, making H positive definite at finite theta. This does not prove a finite unpenalized minimizer exists under separation.

For the log-likelihood score, $s=\sum_i x_i(Y_i-q_i)$, conditional expectation is zero. Conditional independence cancels cross terms and $E[(Y_i-q_i)^2\mid x_i]=q_i(1-q_i)$. Thus

$$
E[ss^T\mid X]=\sum_i x_ix_i^Tq_i(1-q_i)=X^TWX.
$$

For iid random design at the true beta, write $A=E[q(1-q)xx^T]$. Taylor's formula with integral Hessian gives

$$
0=g(\hat\theta)=g(\beta)+\bar H(\hat\theta-\beta),
\quad
\bar H=\int_0^1 H(\beta+t(\hat\theta-\beta))dt.
$$

Rearrange and multiply by $\sqrt n$:

$$
\sqrt n(\hat\theta-\beta)=-(\bar H/n)^{-1}g(\beta)/\sqrt n.
$$

Under fixed d, consistency, identifiability, invertibility and regularity, the LLN and CLT yield $\bar H/n\to_p A$ and $g(\beta)/\sqrt n\Rightarrow N(0,A)$. Slutsky's theorem gives

$$
\sqrt n(\hat\theta-\beta)\Rightarrow N(0,A^{-1}AA^{-T})=N(0,A^{-1}).
$$

Thus covariance is approximately $A^{-1}/n$, estimated by $H(\hat\theta)^{-1}$. If the loss is averaged, use $H_{\rm mean}^{-1}/n$ rather than $H_{\rm mean}^{-1}$.

## 5. Spectral geometry and detailed calculations

For symmetric positive definite H,

$$
H=Q\Lambda Q^T,\qquad \Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_d).
$$

Because $Q^TQ=I$, multiplication shows

$$
H(Q\Lambda^{-1}Q^T)=Q\Lambda\Lambda^{-1}Q^T=I.
$$

Therefore $\Sigma\approx H^{-1}=Q\Lambda^{-1}Q^T$. In a unit eigendirection $v_j$,

$$
v_j^TH^{-1}v_j=\lambda_j^{-1}v_j^Tv_j=\frac1{\lambda_j}.
$$

For a fixed contrast a, variance is approximately $a^TH^{-1}a$. For a fitted eigenvector this is a local curvature diagnostic, not automatically a repeated-sample variance identity for a random direction.

Marginal coordinate intervals and joint ellipsoids are different:

$$
CI_j=\hat\theta_j\pm z_{.975}\sqrt{[H^{-1}]_{jj}}.
$$

$$
(\theta-\hat\theta)^TH(\theta-\hat\theta)\le\chi^2_{d,.95}.
$$

The latter follows from the squared norm of a whitened asymptotic normal vector. Its semi-axis lengths are $\sqrt{\chi^2_{d,.95}/\lambda_j}$.

### Worked example A: explicit eigenvalues and covariance

$$
H=\begin{bmatrix}5&3\\3&5\end{bmatrix}.
$$

$$
\det(H-\lambda I)=(5-\lambda)^2-9=\lambda^2-10\lambda+16.
$$

The roots are $(10\pm\sqrt{100-64})/2=(10\pm6)/2$, namely 8 and 2. Substitution into the eigenvector equation gives $(1,1)^T/\sqrt2$ and $(1,-1)^T/\sqrt2$. The inverse is

$$
H^{-1}=\frac1{25-9}\begin{bmatrix}5&-3\\-3&5\end{bmatrix}
=\begin{bmatrix}.3125&-.1875\\-.1875&.3125\end{bmatrix}.
$$

The directional standard errors are $\sqrt{1/8}=.353553$ and $\sqrt{1/2}=.707107$. The coordinate standard error is $\sqrt{.3125}=.559017$. If $\hat\theta_1=.7$, the interval is $.7\pm1.959964(.559017)\approx[-.39565,1.79565]$. Using $1/H_{11}=.2$ instead of the inverse diagonal would incorrectly ignore parameter coupling.

### Worked example B: gradient, Hessian and Newton step by hand

Take $X=[[1,0],[1,1],[1,2]]$, $y=(0,1,1)^T$, and $\theta=(0,0)^T$. All logits are zero and all probabilities equal 0.5. Then

$$
q-y=(.5,-.5,-.5)^T,\quad
g=\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}
\begin{bmatrix}.5\\-.5\\-.5\end{bmatrix}
=\begin{bmatrix}-.5\\-1.5\end{bmatrix}.
$$

$$
H=.25X^TX=\begin{bmatrix}.75&.75\\.75&1.25\end{bmatrix}.
$$

Its determinant is $.9375-.5625=.375$. Thus

$$
H^{-1}=\frac1{.375}\begin{bmatrix}1.25&-.75\\-.75&.75\end{bmatrix},
\quad H^{-1}g=(4/3,-2)^T.
$$

The full Newton step is $\theta_{\rm new}=\theta-H^{-1}g=(-4/3,2)^T$. This is a single illustrative step, not a finite MLE claim.

## 6. Correlated Gaussian design: explicit covariance and signal confounding

The simulation generates $x_j=\sqrt\rho u+\sqrt{1-\rho}e_j$ with independent standard normals. Then $E[x_j]=0$, $\operatorname{Var}(x_j)=\rho+1-\rho=1$ and $\operatorname{Cov}(x_j,x_k)=\rho$ for distinct j,k. Consequently

$$
\Sigma_X=(1-\rho)I+\rho\mathbf1\mathbf1^T.
$$

Acting on the all-ones unit direction produces eigenvalue $1+(d-1)\rho$. Acting on an orthogonal vector produces $1-\rho$, with multiplicity d-1. At theta=0, all logistic weights equal 1/4, so $E[H]=n\Sigma_X/4$.

For n=100, d=2, rho=.95, the eigenvalues of expected H at zero are 48.75 and 1.25. The condition number is 39; inverse expected curvature has eigenvalues .020513 and .8. This is not the expectation of inverse fitted curvature.

In the actual experiment beta=(.7,-.7,0,...). Therefore

$$
\operatorname{Var}(x^T\beta)=\beta^T\Sigma_X\beta
=(1-\rho)\|\beta\|^2+\rho(\mathbf1^T\beta)^2
=.98(1-\rho).
$$

It changes from .98 to .049 between rho=0 and .95. Thus the correlation experiment also changes the signal variance. A matched-signal follow-up could scale beta by $1/\sqrt{1-\rho}$; this changes the coefficient target and is proposed, not executed.

## 7. Gaussian prior, MAP and Newton optimization

For prior $\theta\sim N(0,\alpha^{-1}I)$, alpha>0,

$$
p(\theta)\propto e^{-\alpha\theta^T\theta/2}.
$$

Bayes' rule and negative logarithms give

$$
F(\theta)=J(\theta)+\frac\alpha2\sum_j\theta_j^2+\mathrm{constant}.
$$

Differentiation gives $\partial(\alpha\theta^T\theta/2)/\partial\theta_j=\alpha\theta_j$ and second derivatives $\alpha$ on the diagonal, zero elsewhere:

$$
g_\alpha=g+\alpha\theta,\qquad H_\alpha=H+\alpha I.
$$

At a fixed theta, $(H+\alpha I)v_j=(\lambda_j+\alpha)v_j$. The condition ratio changes from $b/a$ to $(b+\alpha)/(a+\alpha)$ for b>=a>0. The difference is $\alpha(b-a)/[a(a+\alpha)]\ge0$. At separate fitted points this identity does not alone establish empirical improvement.

The quadratic Taylor model for step delta is $F(\theta)+g_\alpha^T\delta+\delta^TH_\alpha\delta/2$. Differentiating with respect to delta gives $g_\alpha+H_\alpha\delta=0$, hence solve $H_\alpha s=g_\alpha$ and update $\theta\leftarrow\theta-ts$. Armijo backtracking accepts sufficient decrease with t reduced by halves. The existing implementation uses numerical gradient, norm and eigenvalue thresholds; it is not a formal separation certificate.

## 8. Laplace approximation versus sampling uncertainty

At an interior MAP, the gradient of F vanishes. A second-order Taylor expansion gives

$$
F(\theta)\approx F(\hat\theta_{\rm MAP})+\tfrac12\delta^T(H+\alpha I)\delta.
$$

Exponentiating the negative quadratic and normalizing yields

$$
p(\theta\mid D)\approx N(\hat\theta_{\rm MAP},(H+\alpha I)^{-1}).
$$

For sampling uncertainty, linearize the penalized estimating equation around beta instead. With H evaluated locally,

$$
\hat\theta-\beta\approx-(H+\alpha I)^{-1}[g(\beta)+\alpha\beta].
$$

Treating H as fixed in this local approximation and using $\operatorname{Cov}(g)\approx H$ gives bias $-(H+\alpha I)^{-1}\alpha\beta$ and sampling covariance $(H+\alpha I)^{-1}H(H+\alpha I)^{-1}$. In an eigendirection, variance is $\lambda/(\lambda+\alpha)^2$, whereas posterior variance is $1/(\lambda+\alpha)$. For lambda=2 and alpha=1, these are 2/9 and 1/3 respectively. Frequentist coverage is not guaranteed by the posterior interpretation.

## 9. NumPy implementation and PyTorch numerical verification

| Formula | NumPy/SciPy implementation in run.py |
|---|---|
| z=X theta | X @ b |
| sigmoid(z) | expit(X @ b) |
| stable summed BCE | np.logaddexp(0,z)-y*z, summed |
| penalized gradient | X.T@(p-y)+alpha*b |
| penalized Hessian | X.T@((p*(1-p))[:,None]*X)+alpha*I |
| Newton direction | np.linalg.solve(H,g) |
| eigenvalues | np.linalg.eigvalsh(H) |
| covariance approximation | np.linalg.solve(H,np.eye(d)) |
| marginal SE | np.sqrt(np.diag(C)) |
| coverage indicator | np.abs(delta)<=1.95996398454*se |
| joint region indicator | delta@H@delta<=chi2.ppf(.95,d) |

Broadcasting the weights avoids materializing the n-by-n diagonal matrix W. Hessian-vector products can be computed as $X^T[W(Xv)]+\alpha v$ without storing H.

The independent PyTorch float64 verification computes automatic gradients, Hessians, HVPs and central finite differences on a fixed seed-7, n=20, d=4 dataset. In the executed check, for alpha=0 and 1 respectively, maximum gradient errors were both 8.88e-16, Hessian errors both 8.88e-16, HVP errors 2.78e-16 and 4.44e-16, and central-difference HVP errors 1.66e-10 and 6.08e-11. These are numerical checks on selected inputs, not proofs for all inputs.

## 10. Experimental analysis and research limitations

For each successful dataset r, define marginal coverage $c_r=d^{-1}\sum_j\mathbf1\{|\hat\theta_{rj}-\beta_j|\le z SE_{rj}\}$. If S of R attempted fits succeed, conditional coverage is $\bar c=S^{-1}\sum_{r:\mathrm{success}}c_r$; failure-as-miss coverage is $(S/R)\bar c$. Dataset-level Monte Carlo standard error is $\operatorname{sd}(c_r)/\sqrt S$, not a binomial error treating coefficients as independent.

At n=100,d=50,rho=0, MLE succeeds 37/300 times and conditional coverage is .9302703. Multiplication gives $(37/300)(.9302703)\approx.1147333$, showing why conditioning on convergence changes the interpretation. MAP succeeds 300/300, but its interval is a posterior approximation assessed against fixed truth. Conditional widths from different success subsets are not paired effects.

The simulation has no intercept, sparse fixed truth and Gaussian predictors; only three dimensions, sample sizes and correlations are tested. Correlation confounds signal strength, the numerical failure criteria do not certify separation, mean condition numbers are sensitive to outliers, and no bootstrap or Transformer experiment is completed. The original code records summary statistics, not individual eigenvalue spectra or per-dataset paired differences. Further research should save replicate-level records, control signal strength, assess formal separation, compare bootstrap/profile-likelihood intervals and report nonzero versus zero coefficients separately.

For nonlinear neural logits the Hessian decomposes as

$$
\nabla^2 J=\sum_i[q_i(1-q_i)g_ig_i^T+(q_i-y_i)\nabla^2 f_\theta(x_i)],
$$

where $g_i=\nabla f_\theta(x_i)$. The second term need not be positive semidefinite. Generalized Gauss-Newton curvature, HVP/Lanczos and local posterior approximations require independent validation; parameter uncertainty and predictive calibration are distinct. These are theoretical extensions, not measured Transformer outcomes.

## References

- McCullagh and Nelder (1989), Generalized Linear Models.
- van der Vaart (1998), Asymptotic Statistics.
- Albert and Anderson (1984), On the existence of maximum likelihood estimates in logistic regression models, Biometrika 71, 1–10.
