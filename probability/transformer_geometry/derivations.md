# Mathematical foundations

## 1. From additive probability evidence to attention

Bernoulli NB predicts $p(y=1\mid x)=\sigma(b+\sum_j r_j(x))$, with feature log likelihood ratios $r_j$. Repeating every feature $m$ times gives $b+m\sum_j r_j$. Unlike this additive model, attention normalizes over keys. With queries $q_i$, keys $k_j$ and values $v_j$,

$$s_{ij}=\frac{q_i^Tk_j}{\sqrt d},\quad a_{ij}=\frac{e^{s_{ij}}}{\sum_l e^{s_{il}}},\quad o_i=\sum_j a_{ij}v_j.$$

Suppose each key/value pair has multiplicity $m_j$ and exact copies share token and position embeddings. For the same query, summing its attention weights over all copies of key $j$ gives

$$\tilde a_{ij}=\frac{m_j e^{s_{ij}}}{\sum_l m_l e^{s_{il}}}=\operatorname{softmax}(s_i+\log m)_j.$$

If every $m_j=m$, the multiplicity cancels, so the output $o_i$ is identical. In this bidirectional model the queries are also replicated; residuals, per-token normalization, and MLPs act independently on each copy, preserving identical representations by induction. Mean pooling cancels uniform query duplication. This argument assumes no causal mask, no new position identities, no dropout and no sequence-length-dependent operations. It does not hold for ordinary token insertion into an autoregressive LLM.

If only key $j$ is copied $m$ times, its grouped attention becomes $ma_{ij}/[1+(m-1)a_{ij}]$, increasing for $0<a_{ij}<1$. Selective duplication also changes the relative contribution of identical queries in mean pooling. Thus the intervention includes attention reweighting and pooling reweighting, not an attention-only causal attribution.

## 2. Attention entropy and representation rank

Let $H(a)=-\sum_j a_j\log a_j$. Uniform duplication splits each attention probability into $m$ equal parts, so $H(a_{duplicate})=H(a)+\log m$ even though pooled outputs are invariant. Grouping all copies by original identity recovers the original entropy. Raw entropy across different lengths can therefore be misleading.

For centered pooled feature matrix $Z$, let singular values be $s_j$, and define $q_j=s_j^2/\sum_k s_k^2$. The spectral effective rank is $\exp[-\sum_j q_j\log q_j]$. It equals one if all energy lies along one direction. Effective rank is representation geometry, not a direct measure of probabilistic calibration or attention-head redundancy.

## 3. Repeated readout, probability calibration and exact correction

For a frozen feature vector $h$, $z=b+w^Th$. Concatenating $m$ identical copies and repeating every weight gives $z_m=b+mw^Th$. Like NB, duplicated readout evidence scales the logit but not the intercept. The exact normalized construction repeats $w/m$ instead, preserving $z$ identically. Temperature scaling $z_m/T$ preserves the sign and hence hard predictions, but only cancels this operation exactly when $b=0$ and $T=m$. In practice choose $T$ by validation NLL.

For binary target $y$ and $p=\sigma(z)$, $L(z)=\log(1+e^z)-yz$, $L'(z)=p-y$, and $L''(z)=p(1-p)$. At fixed true posterior $q$, the expected NLL is minimized at $z=\log[q/(1-q)]$. Excess calibration loss can be expressed as $D_{KL}(\mathrm{Bernoulli}(q)\|\mathrm{Bernoulli}(p))$.

## 4. Frozen-head gradient and Hessian

Augment representation with an intercept column, $R=[Z,\mathbf1]$, and use parameter $\beta$. For mean BCE plus ridge $\lambda\|\beta\|^2/2$,

$$g=R^T(p-y)/n+\lambda\beta,\quad H_\lambda=R^T D R/n+\lambda I,\qquad D=\operatorname{diag}(p_i(1-p_i)).$$

Assuming finite logits, $D$ is strictly positive diagonal. For any vector $v$, $v^TH_0v=\|D^{1/2}Rv\|^2/n\ge0$; the null space is exactly $\ker R$. If $h$ has dimension $d$ and $m$ exact copies, arbitrary opposite changes to two weight blocks cancel, creating at least $(m-1)d$ null directions. In this architecture the final non-affine LayerNorm has zero feature mean per token, so pooled $h$ has component sum zero: an extra null direction is present even without duplication. With ridge on all augmented coordinates (including bias), all eigenvalues shift by $\lambda$ at a fixed parameter point. This analytical calculation does not require retraining and does not establish improved generalization.

## 5. Full nonlinear Hessian and generalized Gauss-Newton term

For end-to-end parameters $\theta\in\mathbb R^P$, define scalar logit $z_i=f_\theta(x_i)$ and Jacobian row $J_i=\nabla_\theta z_i^T$. The full Hessian follows from the product rule on $(p_i-y_i)\nabla_\theta z_i$:

$$H=\frac1nJ^TDJ+\frac1n\sum_i(p_i-y_i)\nabla_\theta^2 z_i.$$

The first term is positive semidefinite (generalized Gauss-Newton). The second term need not be positive semidefinite and may create negative eigenvalues. For a linear frozen head, $\nabla_\beta^2z_i=0$ and the expression reduces to the analytical NB/logistic-style Hessian. This is the fundamental distinction between the convex calibration layer and the full Transformer optimization landscape.

The method computes all entries of $H$ via `torch.func.hessian`, then symmetrizes numerical roundoff and uses a symmetric eigensolver. A central finite difference along a unit direction $v$ checks $v^THv\approx[L(\theta+\epsilon v)-2L(\theta)+L(\theta-\epsilon v)]/\epsilon^2$. Negative eigenvalues indicate negative local curvature, not necessarily divergence, and near-zero eigenvalues may reflect parameter symmetries, weak identifiability, or numerical thresholding. Positive-spectrum condition ratios in the raw records describe only the positive subspace, not a condition number for an indefinite matrix.
