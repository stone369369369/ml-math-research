# Mathematical derivations

## 1. Bernoulli Naive Bayes

Let $Y\in\{0,1\}$ and $X\in\{0,1\}^d$. Conditional probability is $P(A\mid B)=P(A\cap B)/P(B)$, for $P(B)>0$. Bayes rule gives $P(y\mid x)=P(x\mid y)P(y)/P(x)$.

Assuming conditional independence, write $\theta_{cj}=P(X_j=1\mid Y=c)$ and $\pi_c=P(Y=c)$. Then

$$P(x\mid c)=\prod_j\theta_{cj}^{x_j}(1-\theta_{cj})^{1-x_j}.$$

For $n_c$ observations in class $c$, let $s_{cj}=\sum_{i:y_i=c}x_{ij}$. A symmetric Beta prior $\mathrm{Beta}(\alpha,\alpha)$ yields posterior $\mathrm{Beta}(s_{cj}+\alpha,n_c-s_{cj}+\alpha)$. The posterior mean is $(s_{cj}+\alpha)/(n_c+2\alpha)$; similarly the class prior is estimated with symmetric smoothing. This is a posterior-mean plug-in estimate, not generally the MAP.

The log score is $q_c=\log\pi_c+\sum_j[x_j\log\theta_{cj}+(1-x_j)\log(1-\theta_{cj})]$. Normalize by $p_c=\exp(q_c)/\sum_r\exp(q_r)$. In code this is implemented with a shifted softmax to avoid overflow. Predict the class with largest $p_c$; evaluate both accuracy and negative log likelihood, since calibration is not measured by accuracy alone.

## 2. Logistic regression

For row vector $x_i^T$, set $z_i=x_i^Tw$, $p_i=\sigma(z_i)=1/(1+e^{-z_i})$. The Bernoulli likelihood is $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$. Its negative mean log likelihood is

$$L(w)=\frac1n\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac\lambda2\|w\|_2^2.$$

The derivative of softplus is sigmoid, so $\partial L/\partial z_i=(p_i-y_i)/n$. Since $\partial z_i/\partial w=x_i$, the chain rule yields

$$\nabla_w L=\frac1nX^T(p-y)+\lambda w.$$

Differentiating again and using $\sigma'(z)=\sigma(z)(1-\sigma(z))$ gives

$$H=\frac1nX^T\operatorname{diag}(p_i(1-p_i))X+\lambda I.$$

For any $u$, $u^THu=\sum_i p_i(1-p_i)(x_i^Tu)^2/n+\lambda\|u\|^2\ge0$ when $\lambda\ge0$. The objective is convex and strictly convex if $\lambda>0$. At a fixed $w$, ridge shifts every eigenvalue by $\lambda$; across fitted models the underlying data term also changes. Updates use $w\leftarrow w-\eta\nabla_w L$. The implementation regularizes all coefficients, including the intercept, for simplicity.

## 3. Mini Transformer

For tokens $t_1,\dots,t_T$, factorize $P(t_1,\dots,t_T)=\prod_iP(t_i\mid t_{<i})$. The embedding matrix $E$ and learned positional matrix $P$ give $X_i=E[t_i]+P_i$. For each sequence:

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V,$$
$$S=QK^T/\sqrt d+M,\qquad A=\operatorname{softmax}_{\rm row}(S),$$

where $M_{ij}=0$ for $j\le i$ and $-\infty$ otherwise. This ensures each position uses only its past and current tokens. The block uses one attention head and a feed-forward sublayer:

$$U=\operatorname{LN}(X+AV),\qquad F=\tanh(UW_1),$$
$$H=\operatorname{LN}(U+FW_2),\qquad Z=HW_O.$$

Layer normalization has fixed unit scale and zero shift. For $v$ of dimension $d$, $\bar v=\sum_jv_j/d$, $s=\sqrt{\sum_j(v_j-\bar v)^2/d+\epsilon}$ and $h=(v-\bar v)/s$. Differentiating centering and scale gives, for an incoming gradient $g$,

$$\bar v_{\rm grad}=(g-\operatorname{mean}(g)-h\operatorname{mean}(g\odot h))/s.$$

The vocabulary probabilities are $p=\operatorname{softmax}(Z)$; with one-hot next-token labels $Y$, the mean categorical negative log likelihood is $L=-\sum_{bi}Y_{bi}\log p_{bi}/(BT)$. The softmax Jacobian is $J_{ij}=p_i(\delta_{ij}-p_j)$, yielding $\bar Z=(p-Y)/(BT)$.

Here a bar over a tensor denotes its gradient. Backpropagate through the readout and second normalization: $\bar W_O=H^T\bar Z$, $\bar H=\bar ZW_O^T$. Let $R$ be the gradient entering $U+FW_2$. Then $\bar W_2=F^TR$, $\bar F=RW_2^T$, $\bar B=\bar F\odot(1-F^2)$, $\bar W_1=U^T\bar B$, $\bar U=R+\bar BW_1^T$. Apply the first normalization derivative to obtain $G$, the gradient entering $X+AV$.

$$\bar A=GV^T,\quad\bar V=A^TG,$$
$$\bar S=A\odot(\bar A-\operatorname{rowsum}(A\odot\bar A)),$$
$$\bar Q=\bar SK/\sqrt d,\quad\bar K=\bar S^TQ/\sqrt d.$$

Finally $\bar W_Q=X^T\bar Q$ and analogously for $W_K,W_V$; sum contributions to $\bar X=G+\bar QW_Q^T+\bar KW_K^T+\bar VW_V^T$. Accumulate embedding gradients by token index and positional gradients by sequence position. Batch contributions are summed. The NumPy implementation contains these exact operations; PyTorch uses the same forward equations and independently differentiates them.

## 4. Variational autoencoder

Assume $p(z)=\mathcal N(0,I)$, $p(x\mid z)=\mathcal N(zD,I)$, and encoder $q(z\mid x)=\mathcal N(\mu,\operatorname{diag}(e^\ell))$ with $\mu=xM$, $\ell=xL$. Jensen's inequality yields

$$\log p(x)=\log\mathbb E_q[p(x,z)/q(z\mid x)]\ge\mathbb E_q[\log p(x\mid z)]-D_{KL}(q\|p).$$

From the Gaussian log density, $\mathbb E_q[z_j^2]=\mu_j^2+e^{\ell_j}$ and $\mathbb E_q[(z_j-\mu_j)^2/e^{\ell_j}]=1$, giving

$$D_{KL}(q\|p)=\tfrac12\sum_j(e^{\ell_j}+\mu_j^2-1-\ell_j).$$

Reparameterize with $\epsilon\sim\mathcal N(0,I)$: $z=\mu+e^{\ell/2}\odot\epsilon$. Dropping a fixed Gaussian normalization constant, minimize the negative beta-weighted objective

$$J=\tfrac12\|zD-x\|^2+\tfrac\beta2\sum_j(e^{\ell_j}+\mu_j^2-1-\ell_j).$$

For $r=zD-x$, $g_z=rD^T$, derivatives are $\bar D=z^Tr$, $\bar\mu=g_z+\beta\mu$, $\bar\ell=\frac12g_z\odot e^{\ell/2}\odot\epsilon +\frac\beta2(e^\ell-1)$, $\bar M=x^T\bar\mu$, $\bar L=x^T\bar\ell$. Average over the batch. Only $\beta=1$ corresponds to the usual ELBO for the stated model. The fixed-noise finite-difference test isolates the derivative of a single Monte Carlo estimate.

## 5. REINFORCE and PPO clipped objective

Consider a one-step contextual bandit; $s$ sampled uniformly, $a\sim\pi_w(a\mid s)$, Bernoulli reward with mean $r(s,a)$. With one-hot state vector $x$, logits $xW$ define a categorical policy. The expected return is $J(W)=\mathbb E_s\sum_a\pi_W(a\mid s)r(s,a)$. Since $\nabla\pi=\pi\nabla\log\pi$,

$$\nabla J=\mathbb E[ r(s,a)\nabla\log\pi_W(a\mid s)].$$

Subtract a baseline independent of the sampled action because $\sum_a\pi\nabla\log\pi=\nabla\sum_a\pi=0$. The implementation uses the mean reward of other independent rollout samples (leave-one-out). For sample advantage $A$, minimize $-A\log\pi_W(a\mid s)$; the logit derivative is $A(p-e_a)$. Mean outer products with $x$ yield the parameter gradient.

To reuse a rollout from old policy $\pi_{old}$, define the importance ratio $\rho=\pi_W(a\mid s)/\pi_{old}(a\mid s)$. PPO maximizes the clipped surrogate

$$L^{clip}=\mathbb E[\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)].$$

Since $\nabla\rho=\rho\nabla\log\pi$, on active branches use weight $\rho A$ instead of $A$. Gradient is zero when $A>0$ and $\rho>1+\epsilon$, or when $A<0$ and $\rho<1-\epsilon$. The derivative at clipping boundaries is not unique; numerical tests avoid those points.

For a general MDP the score-function identity uses the return-to-go $G_t=\sum_{k\ge t}\gamma^{k-t}r_k$, and PPO commonly uses a learned critic and generalized advantage estimation. This pilot isolates the policy objective at horizon one; it is not a complete actor-critic benchmark.
