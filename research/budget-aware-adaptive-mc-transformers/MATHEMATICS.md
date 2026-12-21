# Mathematical foundations and derivations

## 1. Mathematical Definition

### 1.1 Bayesian predictive distribution

For training data $\mathcal D$, input $x_i$, class $k$, parameters $\theta$, and $K$ classes, the exact Bayesian predictive probability is

$$
p(y_i=k\mid x_i,\mathcal D)=\int p(y_i=k\mid x_i,\theta)p(\theta\mid\mathcal D)\,d\theta.
$$

Bayes' rule gives

$$
p(\theta\mid \mathcal D)=\frac{p(\mathcal D\mid\theta)p(\theta)}{\int p(\mathcal D\mid\vartheta)p(\vartheta)\,d\vartheta}.
$$

The posterior cannot normally be integrated exactly for a Transformer. Let $q(\theta)$ denote a fixed approximate posterior. Define the probability vector, predictive mean and covariance under that posterior:

$$
\begin{aligned}
P_i(\theta)&=\mathrm{softmax}(f_\theta(x_i))\in\mathbb R^K,\\
\mu_i&=\mathbb E_q[P_i(\theta)],\\
C_i&=\mathbb E_q[(P_i(\theta)-\mu_i)(P_i(\theta)-\mu_i)^T],\\
v_i&=\mathrm{tr}(C_i)=\sum_{k=1}^{K}\mathrm{Var}_q(P_{ik}).
\end{aligned}
$$

The approximation target is $\mu_i$, not the unknown exact Bayesian predictive mean. For independently drawn parameters and fixed sample count $n_i$,

$$
\widehat\mu_i=\frac{1}{n_i}\sum_{s=1}^{n_i}P_i(\theta_{is}),\qquad \theta_{is}\sim q.
$$

### 1.2 Transformer and last-layer posterior

The supplied ViT diagram motivates the architecture: patches, position embeddings, attention, residual connections, normalization and an MLP. For pilot execution we fix the encoder weights at one seeded random initialization, use two attention heads, flatten the final tokens, and train only the multiclass linear head. This differs from a pretrained ViT with a class token. With $L$ tokens, embedding width $d$, head count $h$ and $d_h=d/h$:

$$
X_0=[x_1^{\mathrm{patch}},\ldots,x_L^{\mathrm{patch}}]^T E+E_{\mathrm{pos}}.
$$

For each head $a$, let $U=\mathrm{LN}(X_0)$ and

$$
\begin{aligned}
Q_a&=UW_a^Q,\quad K_a=UW_a^K,\quad V_a=UW_a^V,\\
A_a&=\mathrm{softmax}_{\mathrm{row}}\left(\frac{Q_a K_a^T}{\sqrt{d_h}}\right)V_a,\\
X_1&=X_0+\mathrm{Concat}(A_1,\ldots,A_h)W^O,\\
X_2&=X_1+\mathrm{ReLU}(\mathrm{LN}(X_1)W_1)W_2.
\end{aligned}
$$

For a vector $u$ with width $d$, the fixed normalization is

$$
\mathrm{LN}(u)_j=\frac{u_j-\bar u}{\sqrt{d^{-1}\sum_{r=1}^d(u_r-\bar u)^2+10^{-5}}},\qquad \bar u=\frac1d\sum_{r=1}^d u_r.
$$

Define $\phi_i=[\mathrm{vec}(\mathrm{LN}(X_2))/\sqrt{Ld};1]$ to include a bias feature. The logits are $z_i=W^T\phi_i$, with $W\in\mathbb R^{D\times K}$ and $D=Ld+1$. Head weights have independent Gaussian prior $\mathrm{vec}(W)\sim\mathcal N(0,\lambda^{-1}I)$.

$$
\begin{aligned}
s_{ik}(W)&=\frac{\exp(z_{ik})}{\sum_{\ell=1}^K\exp(z_{i\ell})},\\
\mathcal L(W)&=-\sum_{i=1}^{N}\sum_{k=1}^{K}y_{ik}\log s_{ik}(W)+\frac{\lambda}{2}\sum_{j,k}W_{jk}^2,\\
W_*&=\mathop{\mathrm{argmin}}_W\mathcal L(W).
\end{aligned}
$$

The diagonal Laplace approximation takes the diagonal entries of the negative log-posterior Hessian:

$$
q(W)=\prod_{j,k}\mathcal N(W_{jk};W_{*,jk},H_{jk,jk}^{-1}).
$$

This is the reciprocal of the Hessian diagonal, **not** the diagonal of the inverse full Hessian. Both the likelihood and prior terms use a summed (not averaged) loss. The encoder is deterministic and no posterior over attention parameters is inferred.

### 1.3 Predictive uncertainty and computation

$$
\begin{aligned}
\mathcal H(p)&=-\sum_{k=1}^K p_k\log p_k,\\
u_i^{\mathrm{total}}&=\mathcal H(\mu_i),\\
u_i^{\mathrm{expected}}&=\mathbb E_q[\mathcal H(P_i)],\\
I_i&=\mathcal H(\mu_i)-\mathbb E_q[\mathcal H(P_i)].
\end{aligned}
$$

Under the approximate Bayesian model, $I_i$ is mutual information between the label and random parameters at query $i$. It is not the same as $v_i$, which quantifies the variance that controls the precision of a probability-vector Monte Carlo estimator. The entropy decomposition does not establish calibrated epistemic or aleatoric uncertainty in the real data-generating mechanism.

## 2. Symbol Explanation

| Symbol | Shape or domain | Meaning |
|---|---|---|
| $\mathcal D,N$ | dataset, integer | Training examples and count |
| $x_i,Q$ | input, integer | Query input and batch size (attention uses $Q_a$ separately) |
| $K,L,d,h,d_h,D$ | integers | Classes, patch tokens, width, heads, head width, head feature dimension |
| $X_0,X_1,X_2$ | $L\times d$ | Embedded, attention-residual and MLP-residual token arrays |
| $E,E_{\mathrm{pos}}$ | patch width by $d$, $L\times d$ | Patch projection and positional embeddings |
| $Q_a,K_a,V_a$ | $L\times d_h$ | Query, key and value matrices for head $a$ |
| $W$ | $D\times K$ | Trainable head, bias absorbed in feature vector |
| $y_{ik},z_{ik},s_{ik}$ | scalar | One-hot label, logit and softmax probability |
| $\lambda$ | positive | Gaussian prior precision |
| $H$ | $(DK)\times(DK)$ | Hessian of summed negative log-posterior |
| $q,P_i,\mu_i,C_i$ | density, vectors, covariance | Approximate posterior, random predictive probabilities, mean, covariance |
| $v_i$ | nonnegative | Trace of predictive probability covariance |
| $m,n_i$ | positive integers | Pilot per query and independent production sample count |
| $B,B'$ | positive numbers | Total cost budget and remaining production budget |
| $c_i$ | positive | Cost per posterior draw at query $i$ |
| $w_i$ | nonnegative | Risk weight for query $i$; uniform equals $1/Q$ |
| $\eta,\epsilon$ | scalars | Variance shrinkage and positive numerical floor |
| $a_{ik},d_{ik}$ | real, nonnegative | Mean and variance of Gaussian logit $k$ at query $i$ |
| $J_i$ | $K\times K$ | Softmax Jacobian at the posterior mean logit |

## 3. Step-by-Step Derivation

### 3.1 Softmax differentiation and MAP Hessian

Set $S_i=\sum_{\ell=1}^{K}\exp(z_{i\ell})$. Then $s_{ik}=\exp(z_{ik})/S_i$. Apply the quotient rule:

$$
\begin{aligned}
\frac{\partial S_i}{\partial z_{ir}}&=\exp(z_{ir}),\\
\frac{\partial s_{ik}}{\partial z_{ir}}&=\frac{\delta_{kr}\exp(z_{ik})S_i-\exp(z_{ik})\exp(z_{ir})}{S_i^2}\\
&=\delta_{kr}s_{ik}-s_{ik}s_{ir}\\
&=s_{ik}(\delta_{kr}-s_{ir}).
\end{aligned}
$$

Here $\delta_{kr}$ equals 1 if $k=r$ and 0 otherwise. For a one-hot target, $\sum_k y_{ik}=1$, so

$$
\begin{aligned}
\frac{\partial \ell_i}{\partial z_{ir}}
&=-\sum_k y_{ik}\frac{1}{s_{ik}}\frac{\partial s_{ik}}{\partial z_{ir}}\\
&=-\sum_k y_{ik}(\delta_{kr}-s_{ir})\\
&=-y_{ir}+s_{ir}\sum_k y_{ik}\\
&=s_{ir}-y_{ir}.
\end{aligned}
$$

Since $z_{ir}=\sum_jW_{jr}\phi_{ij}$,

$$
\frac{\partial z_{ir}}{\partial W_{jk}}=\delta_{rk}\phi_{ij}.
$$

The chain rule yields

$$
\begin{aligned}
\frac{\partial\mathcal L}{\partial W_{jk}}&=\sum_i\sum_r(s_{ir}-y_{ir})\delta_{rk}\phi_{ij}+\lambda W_{jk}\\
&=\sum_i\phi_{ij}(s_{ik}-y_{ik})+\lambda W_{jk}.
\end{aligned}
$$

Differentiate this gradient with respect to $W_{ar}$:

$$
\begin{aligned}
H_{jk,ar}&=\sum_i\phi_{ij}\frac{\partial s_{ik}}{\partial W_{ar}}+\lambda\delta_{ja}\delta_{kr}\\
&=\sum_i\phi_{ij}\phi_{ia}s_{ik}(\delta_{kr}-s_{ir})+\lambda\delta_{ja}\delta_{kr}.
\end{aligned}
$$

Set $a=j$ and $r=k$:

$$
\boxed{H_{jk,jk}=\lambda+\sum_i\phi_{ij}^2s_{ik}(1-s_{ik}).}
$$

Around the MAP estimate, the gradient vanishes (up to numerical tolerance). Second-order Taylor expansion gives

$$
\mathcal L(W_*+\Delta W)\approx\mathcal L(W_*)+\frac12\mathrm{vec}(\Delta W)^TH\,\mathrm{vec}(\Delta W).
$$

Exponentiating the negative objective and using a diagonal precision gives the Gaussian product in Section 1. In this model, $\lambda>0$ implies the full Hessian is positive definite, because each likelihood Hessian is positive semidefinite and the prior adds $\lambda I$.

### 3.2 Projecting the posterior to logits

Let $\sigma^2_{jk}=1/H_{jk,jk}$, and write $W_{jk}=W_{*,jk}+\sigma_{jk}\epsilon_{jk}$ for independent standard normal $\epsilon_{jk}$. Then

$$
\begin{aligned}
z_{ik}&=\sum_{j=1}^D \phi_{ij}W_{jk}\\
&=\sum_j\phi_{ij}W_{*,jk}+\sum_j\phi_{ij}\sigma_{jk}\epsilon_{jk},\\
a_{ik}&=\mathbb E[z_{ik}]=\sum_j\phi_{ij}W_{*,jk},\\
d_{ik}&=\mathrm{Var}(z_{ik})=\sum_j\phi_{ij}^2\sigma_{jk}^2.
\end{aligned}
$$

All cross terms vanish because the normal components are independent. The logits for different classes are independent under this diagonal approximation. Thus direct sampling

$$
z_{ik}^{(s)}=a_{ik}+\sqrt{d_{ik}}\epsilon_{ik}^{(s)},\qquad P_i^{(s)}=\mathrm{softmax}(z_i^{(s)})
$$

has exactly the same **marginal per-query distribution** as sampling the whole head. It does not preserve joint posterior correlations between distinct inputs; the objective here uses only per-query squared errors.

### 3.3 Monte Carlo risk derivation

For fixed $n_i$, set $e_{is}=P_i^{(s)}-\mu_i$. Since $\mathbb E[e_{is}]=0$,

$$
\widehat\mu_i-\mu_i=\frac1{n_i}\sum_{s=1}^{n_i}e_{is}.
$$

Expand the squared Euclidean error into diagonal and cross terms:

$$
\begin{aligned}
\mathbb E\|\widehat\mu_i-\mu_i\|_2^2
&=\frac1{n_i^2}\mathbb E\left[\sum_{s=1}^{n_i}\sum_{t=1}^{n_i}e_{is}^Te_{it}\right]\\
&=\frac1{n_i^2}\left(\sum_s\mathbb E[e_{is}^Te_{is}]+\sum_{s\ne t}\mathbb E[e_{is}]^T\mathbb E[e_{it}]\right)\\
&=\frac1{n_i^2}(n_i\,\mathrm{tr}(C_i)+0)\\
&=\frac{v_i}{n_i}.
\end{aligned}
$$

Hence doubling the sample count halves expected squared integration error, but standard error scales only as $n_i^{-1/2}$.

### 3.4 Optimal allocation with a hard budget

The general weighted risk minimization problem, ignoring integer and minimum-sample constraints initially, is

$$
\min_{n_1,\ldots,n_Q>0}\ R=\sum_{i=1}^{Q}\frac{w_iv_i}{n_i},\qquad \sum_{i=1}^{Q}c_in_i=B'.
$$

Construct a Lagrangian with multiplier $\gamma>0$:

$$
\mathcal J(n,\gamma)=\sum_i\frac{w_iv_i}{n_i}+\gamma\left(\sum_i c_in_i-B'\right).
$$

Differentiate and solve the stationarity condition:

$$
\begin{aligned}
\frac{\partial\mathcal J}{\partial n_i}&=-\frac{w_iv_i}{n_i^2}+\gamma c_i=0,\\
\gamma c_i n_i^2&=w_iv_i,\\
n_i&=\frac{1}{\sqrt\gamma}\sqrt{\frac{w_iv_i}{c_i}}.
\end{aligned}
$$

Substitute into the budget constraint:

$$
\begin{aligned}
B'&=\frac{1}{\sqrt\gamma}\sum_i c_i\sqrt{\frac{w_iv_i}{c_i}}\\
&=\frac{1}{\sqrt\gamma}\sum_i\sqrt{w_iv_ic_i},\\
\sqrt\gamma&=\frac{\sum_i\sqrt{w_iv_ic_i}}{B'},\\
\boxed{n_i^*&=\frac{B'\sqrt{w_iv_i/c_i}}{\sum_j\sqrt{w_jv_jc_j}}.}
\end{aligned}
$$

For uniform weights and unit costs, $n_i^*=B'\sqrt{v_i}/\sum_j\sqrt{v_j}$. If minimum sample constraints bind, the relaxed formula is not directly feasible; the integer method below explicitly enforces them.

### 3.5 Two-stage adaptive inference

A separate pilot of $m\geq2$ samples for each query estimates covariance trace:

$$
\begin{aligned}
\bar P_i&=\frac1m\sum_{s=1}^mP_i^{(s)},\\
\widehat v_i&=\frac1{m-1}\sum_{s=1}^m\|P_i^{(s)}-\bar P_i\|^2_2,\\
\widetilde v_i&=(1-\eta)\widehat v_i+\eta\frac1Q\sum_j\widehat v_j+\epsilon.
\end{aligned}
$$

The production budget is $B'=B-m\sum_i c_i$. The experiment uses $c_i=1$, $\eta=0.1$, $\epsilon=10^{-12}$. Choose counts using $\widetilde v_i$, then draw a fresh independent production sample of size $n_i$ to compute the final probability vector. Do not pool the pilot observations with production observations using data-dependent weights; such an estimator is not guaranteed unbiased.

For equal unit costs and $n_i\ge1$, initialize $n_i=1$. The reduction from adding one draw is

$$
\Delta_i(n_i)=\frac{\widetilde v_i}{n_i}-\frac{\widetilde v_i}{n_i+1}=\frac{\widetilde v_i}{n_i(n_i+1)}.
$$

Use a max heap to add one draw to the largest remaining reduction until exactly $B'$ draws are allocated. This procedure is also applied to an oracle with high-budget reference variances and to a pilot-free proxy.

### 3.6 Pilot-free delta allocation

A deterministic approximation can estimate query heterogeneity before spending samples. Let $p_i^0=\mathrm{softmax}(a_i)$ at the MAP logits and $\Xi_i=\mathrm{diag}(d_{i1},\ldots,d_{iK})$. The first-order multivariate Taylor expansion gives

$$
P_i(a_i+\Delta z_i)\approx p_i^0+J_i\Delta z_i,\qquad J_i=\mathrm{diag}(p_i^0)-p_i^0(p_i^0)^T.
$$

Use covariance propagation to obtain

$$
\begin{aligned}
C_i&\approx J_i\Xi_iJ_i^T,\\
v_i^{\Delta}&=\mathrm{tr}(J_i\Xi_iJ_i^T)\\
&=\sum_{k=1}^K\sum_{r=1}^K d_{ir}J_{i,kr}^2\\
&=\sum_{r=1}^K d_{ir}\|J_{i,:,r}\|_2^2.
\end{aligned}
$$

This is a local approximation, not a guarantee about posterior variance at large logit variance. Shrink it toward the batch average and allocate the entire draw budget $B$ without a pilot. The deterministic proxy computation itself costs operations, which are not counted in the draw budget.

## 4. Intermediate Calculations

### 4.1 Computing a covariance trace from three predictive draws

Suppose a three-class model yields posterior probability draws

$$
p^{(1)}=(0.7,0.2,0.1)^T,\quad p^{(2)}=(0.5,0.3,0.2)^T,\quad p^{(3)}=(0.6,0.1,0.3)^T.
$$

$$
\begin{aligned}
\bar p&=(0.6,0.2,0.2)^T,\\
p^{(1)}-\bar p&=(0.1,0,-0.1)^T,\\
p^{(2)}-\bar p&=(-0.1,0.1,0)^T,\\
p^{(3)}-\bar p&=(0,-0.1,0.1)^T.
\end{aligned}
$$

Compute all outer products, sum and divide by $m-1=2$:

$$
\widehat C=\frac12\left[
\begin{pmatrix}.01&0&-.01\\0&0&0\\-.01&0&.01\end{pmatrix}+
\begin{pmatrix}.01&-.01&0\\-.01&.01&0\\0&0&0\end{pmatrix}+
\begin{pmatrix}0&0&0\\0&.01&-.01\\0&-.01&.01\end{pmatrix}\right]
=\begin{pmatrix}.01&-.005&-.005\\-.005&.01&-.005\\-.005&-.005&.01\end{pmatrix}.
$$

$$
\widehat v=0.01+0.01+0.01=0.03.
$$

Off-diagonal entries are nonzero because probabilities sum to one. For 25 fresh draws, the estimated trace risk is $0.03/25=0.0012$.

### 4.2 The overhead break-even condition

For equally weighted queries and unit costs, let $A=\sum_i v_i$, $S=\sum_i\sqrt{v_i}$, and $\rho=S^2/(QA)$. When $A>0$, $0<\rho\leq1$ by Cauchy–Schwarz. Fixed uniform production at full budget has continuous risk $R_U=A/B$. An oracle production allocation with pilot cost $Qm$ would have

$$
R_{A,\mathrm{ideal}}=\frac{S^2}{Q(B-Qm)}.
$$

Compare these risks:

$$
\begin{aligned}
R_{A,\mathrm{ideal}}&<R_U\\
\frac{S^2}{Q(B-Qm)}&<\frac A B\\
\frac{S^2}{QA}&<\frac{B-Qm}{B}\\
\boxed{\frac{Qm}{B}<1-\rho.}
\end{aligned}
$$

This necessary break-even condition for the ideal continuous pilot-discard estimator clarifies why adaptation can fail. With pilot estimation noise and integer constraints, achieving the ideal risk is not assured. It is not a general impossibility theorem for every adaptive estimator.

## 5. Mathematical Proof

### Theorem 1 — Unbiasedness with independent pilot allocation

Let $\mathcal F$ be the sigma-algebra generated by all pilot observations; counts $n_i\ge1$ are $\mathcal F$-measurable. Conditional on $\mathcal F$, assume production observations are independent draws with the original fixed posterior distribution. Then

$$
\begin{aligned}
\mathbb E[\widehat\mu_i\mid\mathcal F]
&=\frac1{n_i}\sum_{s=1}^{n_i}\mathbb E[P_i^{(s)}\mid\mathcal F]\\
&=\frac1{n_i}(n_i\mu_i)=\mu_i.\\
\mathbb E[\widehat\mu_i]&=\mathbb E[\mathbb E[\widehat\mu_i\mid\mathcal F]]=\mu_i.
\end{aligned}
$$

From Section 3.3, conditional mean-squared error equals $v_i/n_i$. Taking another expectation yields

$$
\boxed{\mathbb E\|\widehat\mu_i-\mu_i\|^2=v_i\mathbb E[1/n_i].}
$$

Bounded class probabilities guarantee existence of the relevant expectations. Independence and a fixed posterior are essential assumptions; arbitrary optional stopping or posterior updates can invalidate this argument.

### Theorem 2 — Global optimum of the continuous allocation

For positive $w_iv_i,c_i,n_i$, Cauchy–Schwarz gives

$$
\begin{aligned}
\left(\sum_i\frac{w_iv_i}{n_i}\right)\left(\sum_i c_in_i\right)&\geq\left(\sum_i\sqrt{w_iv_ic_i}\right)^2,\\
R&\geq\frac{\left(\sum_i\sqrt{w_iv_ic_i}\right)^2}{B'}.
\end{aligned}
$$

Equality holds exactly when the vectors with components $\sqrt{w_iv_i/n_i}$ and $\sqrt{c_in_i}$ are proportional, yielding the formula in Section 3.4. Alternatively the Hessian of the risk in counts is diagonal with positive entries $2w_iv_i/n_i^3$, demonstrating strict convexity in the positive orthant. For zero variance or weights, the continuous minimum may occur on the boundary; the integer method remains well-defined with a positive minimum.

For uniform weights and unit costs, compare to uniform allocation at the **same production budget**:

$$
\frac{R^*}{R_U}=\frac{(\sum_i\sqrt{v_i})^2}{Q\sum_i v_i}\leq1.
$$

Equality holds when all variances are equal. This proof does not remove overhead or establish an improvement when variances must be estimated.

### Theorem 3 — Exact discrete equal-cost allocation

Start all counts at a common lower bound $n_{\min}$. For each query the marginal reductions form a non-increasing sequence

$$
\frac{v_i}{n_{\min}(n_{\min}+1)},\quad \frac{v_i}{(n_{\min}+1)(n_{\min}+2)},\quad\ldots
$$

Choose $B'-Qn_{\min}$ increments. A feasible count vector corresponds to selecting a prefix of each sequence. Each chosen marginal gain telescopes to the improvement $v_i/n_{\min}-v_i/n_i$. The largest unselected term among all sequences must occur at the first unselected element of some sequence (monotonicity), so greedily selecting that element obtains the globally largest gains while maintaining all prefix constraints. Ties can be resolved arbitrarily without changing the objective. Therefore the algorithm maximizes the total improvement and minimizes discrete risk. It is exact for equal unit costs, not a general unequal-cost knapsack solver.

### Theorem 4 — Entropy bias and the distinction between uncertainty and precision

Shannon entropy is concave on the probability simplex. For the unbiased probability estimate, Jensen's inequality implies

$$
\mathbb E[\mathcal H(\widehat\mu_i)]\leq\mathcal H(\mathbb E\widehat\mu_i)=\mathcal H(\mu_i).
$$

The average of the entropies of independent production draws is unbiased for $\mathbb E_q[\mathcal H(P_i)]$. Consequently the plug-in mutual information

$$
\widehat I_i=\mathcal H(\widehat\mu_i)-\frac1{n_i}\sum_s\mathcal H(P_i^{(s)})
$$

is generally downward biased (also conditionally on the pilot), even though the Monte Carlo probability vector is unbiased. Entropy itself is not an unbiased estimate of integration variance.

## 6. Worked Numerical Examples in ML/DL

### Example 1 — Bayesian logistic classifier / two-class neural network

A binary classifier has two equiprobable posterior outcomes, $P=(0.7,0.3)$ or $P=(0.3,0.7)$. Then $\mu=(0.5,0.5)$ and the deviations are $(0.2,-0.2)$ or $(-0.2,0.2)$.

$$
C=\frac12\left[\begin{pmatrix}0.04&-0.04\\-0.04&0.04\end{pmatrix}+\begin{pmatrix}0.04&-0.04\\-0.04&0.04\end{pmatrix}\right]
=\begin{pmatrix}0.04&-0.04\\-0.04&0.04\end{pmatrix}.
$$

With 20 draws, $\mathbb E\|\widehat\mu-\mu\|^2=0.08/20=0.004$. At 80 draws it is 0.001. The total entropy is $-2(0.5\log 0.5)=0.693147$ nats, the expected conditional entropy is $-0.7\log 0.7-0.3\log 0.3=0.610864$, and information gain is $0.082283$ nats. These quantities differ from $v=0.08$.

### Example 2 — Adaptive inference for three image queries

Assume predictive trace variances $v=(0.01,0.04,0.09)$ and equal cost; 60 production draws are available. Uniform allocation is $(20,20,20)$:

$$
R_U=\frac13\left(\frac{0.01}{20}+\frac{0.04}{20}+\frac{0.09}{20}\right)=0.0023333.
$$

Compute square roots $(0.1,0.2,0.3)$ and their sum 0.6. The optimal counts are

$$
n^*=\left(\frac{60(0.1)}{0.6},\frac{60(0.2)}{0.6},\frac{60(0.3)}{0.6}\right)=(10,20,30).
$$

$$
R^*=\frac13\left(\frac{0.01}{10}+\frac{0.04}{20}+\frac{0.09}{30}\right)=0.002.
$$

Reduction is $(0.0023333-0.002)/0.0023333\approx14.29\%$. If a four-draw pilot is charged to the same total budget, only 48 production draws remain; even the ideal allocation $(8,16,24)$ gives $R=0.0025$, worse than uniform using 60 draws. A theoretically optimal production allocation can lose at fixed *total* cost.

### Example 3 — Laplace head and a Transformer query's logit sensitivity

For a two-feature, two-class readout, take $\phi=(1,2)^T$, mean weights and diagonal posterior variances

$$
W_*=\begin{pmatrix}0.4&-0.1\\0.3&0.2\end{pmatrix},\qquad
\sigma^2=\begin{pmatrix}0.04&0.01\\0.01&0.09\end{pmatrix}.
$$

$$
\begin{aligned}
a&=W_*^T\phi=(0.4+0.6,-0.1+0.4)^T=(1.0,0.3)^T,\\
d&=(1^2(0.04)+2^2(0.01),1^2(0.01)+2^2(0.09))^T=(0.08,0.37)^T.
\end{aligned}
$$

At the center, $p_1=1/(1+\exp(-0.7))\approx0.668188$ and $p_2\approx0.331812$. Thus let $b=p_1p_2\approx0.221713$:

$$
J=\begin{pmatrix}b&-b\\-b&b\end{pmatrix},\qquad
J\Xi J^T=b^2(0.08+0.37)\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
$$

$$
v^{\Delta}=2b^2(0.45)\approx0.04424.
$$

This is a variance proxy for budget allocation, not the exact predictive variance or a measure of classification accuracy.

## 7. NumPy Implementation

The implementation in [study.py](study.py) maps each formula to vectorized code. Softmax is stabilized by subtracting the maximum logit. The prior-regularized loss and gradient are optimized with SciPy L-BFGS-B.

| Mathematical expression | Code |
|---|---|
| $W_*^T\phi_i$ | `mu = x[te] @ w` |
| $H_{jk,jk}=\lambda+\sum_i\phi_{ij}^2s_{ik}(1-s_{ik})$ | `h = (x*x).T @ (p*(1-p)) + prior` |
| $d_{ik}=\sum_j\phi_{ij}^2/H_{jk,jk}$ | `sd = np.sqrt((x[te]**2) @ var)` |
| $z_i=a_i+\sqrt{d_i}\epsilon_i$ | `mu + sd * rng.normal(...)` |
| $\widehat v_i=\sum_k\widehat{\mathrm{Var}}(P_{ik})$ | `p.var(0, ddof=1).sum()` |
| $\Delta_i=v_i/[n_i(n_i+1)]$ | `allocate(v,total)` heap update |
| $\widehat\mu_i=n_i^{-1}\sum_sP_i^{(s)}$ | `z.mean(0)` |
| $\mathrm{tr}(J\Xi J^T)$ | `np.einsum('qij,qj->q', jac**2, sd**2)` |

Use [test_study.py](test_study.py) for brute-force checks of integer optimality on small problems, budget feasibility, Gaussian projection moments, attention/softmax validity and toy-risk agreement. Floating-point and reference approximation errors are explicitly separate from theoretical risk.

## 8. PyTorch Verification

[verify_torch.py](verify_torch.py) constructs independent float64 fixtures and compares a PyTorch attention encoder to NumPy, extracts the MAP gradient with `torch.autograd.grad`, obtains the full small-fixture Hessian with `torch.autograd.functional.hessian`, and checks the softmax Jacobian through automatic differentiation. It also evaluates identical Gaussian innovations in both frameworks. Expected tolerances are specified in the script; a discrepancy raises an assertion. The script was syntax-checked, but PyTorch was not installed in the execution environment, so execution of these numerical comparisons is pending. The independent NumPy unit tests were executed successfully.
