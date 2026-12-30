# Scalable, Efficient and Reliable Machine Learning through Mathematical Optimization, Uncertainty Quantification and Distributed Computing
# 基于数学优化、不确定性量化与分布式计算的可扩展、高效及可靠机器学习研究

**Phase 1 / 第一阶段:** Matrix-Free Curvature for Optimization, Bayesian Prediction and Data-Parallel Attention Models / 面向优化、贝叶斯预测与数据并行注意力模型的矩阵自由曲率方法

**Research status / 科研状态 (2026-12-30):** Reproducible NumPy CPU pilot, five fixed seeds; mathematical propositions under explicit assumptions. This is preparatory doctoral research, not a peer-reviewed paper or demonstrated novel algorithm. The independent PyTorch source is supplied and syntax-checked but not executed (PyTorch is unavailable in the execution environment). The data-parallel experiments simulate independent shards within a single process; no GPU, network, real DDP or end-to-end Transformer training was benchmarked.

**摘要 / Abstract.** A common Hessian-vector product (HVP) operator can support curvature-aware optimization, spectral diagnostics and posterior predictive variance estimation. We study whether the same *sample-weighted* operator retains mathematical correctness when data are partitioned unevenly and whether small Krylov budgets provide useful accuracy. In a frozen, single-head attention feature extractor with a strongly convex logistic readout, weighted shard aggregation agrees with centralized derivatives near machine precision. Five Krylov steps estimate the top Hessian eigenvalue with mean relative error 0.057%; five-step conjugate gradient (CG) yields small predictive variance error with a residual certificate on every tested query. Newton-CG achieves a small stationarity residual with fewer outer iterations than gradient descent, but extra HVP work. A full Laplace posterior does not improve held-out negative log-likelihood (NLL) over the point predictor in this pilot. Temperature scaling outperforms it on both evaluation splits. These findings motivate, but do not establish, a budget-adaptive curvature-sharing method for scalable Transformer systems.

统一 Hessian 向量积算子可同时服务于曲率优化、谱分析和后验预测方差。我们在冻结单头注意力特征提取器与强凸逻辑回归输出层中，研究不均等数据分片的正确聚合、Krylov 近似的精度与计算代价。五个随机种子实验表明：按样本数量加权的梯度及 HVP 与集中式计算一致；五步 Krylov 谱估计与 CG 方差估计具有较小误差。Newton-CG 用较少外层迭代达到更小梯度范数，但需额外 HVP。Laplace 近似在本实验中没有改善预测 NLL，温度校准表现更好。该结果是后续扩展的基础，并非对大型 Transformer 或创新算法的验证。

## Research questions / 研究问题

| Pillar / 主线 | Testable question / 可检验问题 | Phase 1 evidence / 第一阶段证据 |
|---|---|---|
| Mathematical Optimization 数学优化 | Can matrix-free HVPs recover useful curvature and a descent direction under finite budgets? 有限 HVP 预算能否估计曲率和下降方向？ | Dense vs Ritz eigenvalue, safe GD vs Ritz GD vs Newton-CG |
| Efficient Deep Learning 高效深度学习 | Can attention representations be reused for efficient training and second-order diagnostics? 如何为注意力模型复用特征与曲率？ | Frozen attention + trainable readout; no full-model speed claim |
| Reliable AI 可靠 AI | Can a cheap approximate posterior answer variance queries accurately, and does that accuracy improve calibration? | Full/diagonal/CG Laplace vs point/temperature; variance and calibration measured separately |
| Scalable AI Systems 可扩展 AI 系统 | Does a weighted parallel reduction reproduce the global objective with unequal local batch sizes? | 3 unequal local shards, simulated aggregation; actual communication deferred |

**Central hypothesis / 核心假设:** Shared matrix-free curvature diagnostics can jointly support optimization and uncertainty under a finite computation/communication budget. Phase 1 tests the constituent mathematical and numerical claims, not the joint efficiency hypothesis. A later study must compare shared versus separate Krylov subspaces under equal end-to-end wall time and HVP/reduction counts.

## 1. Mathematical Definition / 数学定义

A frozen attention layer maps a token matrix $S_i\in\mathbb R^{t\times d}$ to a feature vector. With fixed projection matrices $W_Q,W_K,W_V$:

$$Q_i=S_iW_Q,\quad K_i=S_iW_K,\quad V_i=S_iW_V,$$

$$A_i=\operatorname{softmax}_{\rm row}(Q_iK_i^T/\sqrt d),\qquad R_i=S_i+A_iV_i.$$

Mean-pool the rows of $R_i$, rescale features by fixed diagonal $D$, append a constant 1 for a bias, and denote the resulting column by $x_i\in\mathbb R^p$. The head predicts $p_i=\sigma(x_i^Tw)$ with $\sigma(z)=1/(1+e^{-z})$.

冻结注意力层生成特征，固定投影矩阵；训练参数仅为输出层 $w$，包括偏置。注意力本身为标准缩放点积注意力的简化实例，不含多头结构、可训练 Transformer block、LayerNorm 或 FFN。

For dataset $(x_i,y_i)$, $y_i\in\{0,1\}$ and $\alpha>0$, define a stable regularized mean objective:

$$F(w)=\frac1n\sum_{i=1}^n[\log(1+e^{z_i})-y_i z_i]+\frac\alpha2\|w\|_2^2,\quad z_i=x_i^Tw.$$

We regularize all coordinates including bias. Let $g=\nabla F$, $H=\nabla^2 F$. The operator $v\mapsto Hv$ is shared by optimization and inference. For shards $D_k$ of size $n_k$, compute the analogous local mean objective $F_k$ with the same regularizer.

模型优化目标为平均二元交叉熵加 L2 正则项；HVP 不构建完整 Hessian。每个分片使用相同正则化，最终按样本量合并。

Bayesian interpretation: conditional on $X$ and fixed $n,\alpha$, use a Gaussian prior $w\sim\mathcal N(0,(n\alpha)^{-1}I)$. The negative log posterior differs from $nF$ by a constant. At the MAP estimate $\hat w$, the Laplace covariance is therefore

$$\Sigma=(nH(\hat w))^{-1},\qquad s^2(a)=a^T\Sigma a.$$

The factor $n$ is essential because $F$ is a **mean** loss. The prior changes if $n$ changes with fixed $\alpha$; for fixed prior precision set $\alpha=\lambda/n$.

贝叶斯解释：负对数后验对应的是 $nF$ 而非 $F$，故后验协方差必须除以 $n$；固定正则化强度并不等于跨样本量固定先验。

## 2. Symbol Explanation / 数学符号

| Symbol | English meaning | 中文含义 |
|---|---|---|
| $n,n_k,K$ | Total sample count, shard size, number of shards | 总样本数、分片样本数、分片数量 |
| $t,d,p$ | Token count, attention width, head dimension | 序列长度、注意力宽度、参数维数 |
| $S,Q,K_i,V_i,A_i,R_i$ | Tokens, queries, keys, values, attention weights, residual features | 输入、查询、键、值、注意力权重、残差特征（$K_i$ 与分片数 $K$ 区别） |
| $D,X,x_i,a$ | Fixed feature scaling, feature matrix, data vector, query vector | 固定特征缩放、特征矩阵、样本向量、预测查询向量 |
| $y_i,z_i,p_i$ | Binary label, logit, predicted positive-class probability | 二分类标签、未归一化预测值、正类概率 |
| $w,\hat w,\alpha$ | Head parameters, MAP estimate, regularization | 参数、后验众数估计、正则化系数 |
| $g,H,v$ | Gradient, Hessian, arbitrary direction | 梯度、Hessian 矩阵、任意方向向量 |
| $B$ | Diagonal logistic curvature, $B_{ii}=p_i(1-p_i)$ | 对角逻辑回归曲率矩阵 |
| $L,\mu$ | Global smoothness upper bound and strong convexity lower bound | 全局光滑性上界与强凸性下界 |
| $Q_m,T_m,\theta_m$ | Krylov basis, projected Hessian, largest Ritz value | Krylov 基底、投影 Hessian、最大 Ritz 值 |
| $u,r,s^2$ | Approximate linear solve, residual, logit posterior variance | 近似线性方程解、残差、logit 后验方差 |
| $\eta,c$ | Step size, Armijo constant | 学习率、Armijo 常数 |
| $\tau$ | Post-hoc temperature | 温度校准参数 |

Shapes: $X\in\mathbb R^{n\times p}$, $w,g,v,a,u,r\in\mathbb R^p$, $H,\Sigma\in\mathbb R^{p\times p}$, $B\in\mathbb R^{n\times n}$. In the actual pilot, $t=6,d=12,p=13,n=320,K=3$, $\alpha=0.05$.

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 Logistic gradient / 逻辑回归梯度

For a single observation, $\ell(z,y)=\log(1+e^z)-yz$.

$$\frac{\partial\ell}{\partial z}=\frac{e^z}{1+e^z}-y=\sigma(z)-y,\qquad \frac{\partial z}{\partial w_j}=x_j.$$

Chain rule yields

$$\frac{\partial F}{\partial w_j}=\frac1n\sum_i(p_i-y_i)x_{ij}+\alpha w_j.$$

Stack the derivatives:

$$\boxed{g=\frac1n X^T(p-y)+\alpha w}.$$

链式法则把损失关于 logit 的导数与 logit 对参数的导数相乘，逐行求和，再加正则项梯度。

### 3.2 Hessian and HVP / Hessian 与向量积

Differentiate the sigmoid:

$$\frac{dp_i}{dz_i}=\frac{e^{-z_i}}{(1+e^{-z_i})^2}=p_i(1-p_i).$$

Then

$$H_{jk}=\frac{\partial g_j}{\partial w_k}
=\frac1n\sum_i x_{ij}p_i(1-p_i)x_{ik}+\alpha\delta_{jk}.$$

Equivalently,

$$H=\frac1nX^TBX+\alpha I,\qquad \boxed{Hv=\frac1n X^T[B(Xv)]+\alpha v}.$$

The expression explicitly orders three operations: compute $Xv$, multiply elementwise by diagonal curvature, backproject with $X^T$. Matrix-free HVP costs $O(np)$ arithmetic and avoids storing $p^2$ Hessian entries for this head. In an end-to-end neural model, a differentiable gradient graph enables $Hv=\nabla_w(g^Tv)$ with constant $v$; memory and cost depend on the architecture.

这里无需构造 $B$ 或 $H$ 的稠密矩阵：先计算 $Xv$，逐元素乘 $p_i(1-p_i)$，然后乘 $X^T$，最后加 $\alpha v$。对完整神经网络则用自动微分得到 HVP。

### 3.3 Distributed reduction / 分布式数据归约

$$F=\sum_{k=1}^K \beta_k F_k,\qquad \beta_k=n_k/n.$$

Differentiate term by term at the **same** $w$ and use the same $v$:

$$g=\sum_k\beta_k g_k,\qquad Hv=\sum_k\beta_k H_kv.$$

With $K$ workers performing an arithmetic-mean all-reduce, multiply the local mean loss/gradient by $K n_k/n$ before averaging, or sum sample totals and divide by $n$ globally. A common regularizer is counted once. Identical trainable model replicas, synchronized parameters, same global vector, fixed batch and no cross-example operations are required for this simple identity.

局部梯度平均只有在分片大小一致时才通常正确。若采用进程平均归约，应按 $Kn_k/n$ 缩放局部平均。对跨样本耦合（如某些归一化）以及不同步参数需另外推导。

### 3.4 Krylov curvature and learning update / 曲率估计与学习更新

Define $\mathcal K_m(H,v)=\operatorname{span}(v,Hv,\ldots,H^{m-1}v)$. Build an orthonormal $Q_m$ using $q_1=v/\|v\|$ and two projection-removal passes:

$$h_j=Hq_j,\quad r_j=h_j-Q_j(Q_j^Th_j),\quad q_{j+1}=r_j/\|r_j\|.$$

In exact arithmetic the symmetric Lanczos projection is tridiagonal; this pilot stores $Hq_j$ and forms the small symmetric projected matrix $T_m=Q_m^THQ_m$ with full reorthogonalization (a stabilized Lanczos/Rayleigh–Ritz variant). $\theta_m=\lambda_{\max}(T_m)$ estimates $\lambda_{\max}(H)$ from below, **not** a global smoothness upper bound.

- Safe GD: $\eta=1/L$, $L=\alpha+\|X\|_2^2/(4n)$.
- Ritz GD: start with $\eta=1/\max(\theta_5,\alpha)$, then backtrack.
- Newton-CG: use five CG iterations to approximately solve $Hd=-g$. Start $\eta=1$.

All three accept only a descent direction and use Armijo:

$$F(w+\eta d)\le F(w)+c\eta g^Td,\quad c=10^{-4}.$$

Halve $\eta$ if rejected. Compare outer iterations AND the number of gradient, objective and HVP calls; not wall-time or equal-cost speed.

Lanczos 用小型投影矩阵估计谱。Ritz 最大特征值是局部最大曲率的下界，不能当作全局安全步长；因此必须通过线搜索检查下降。

### 3.5 Laplace prediction and CG certificate / 后验预测与残差证书

Taylor expand negative log posterior around MAP:

$$nF(w)\approx nF(\hat w)+\frac n2(w-\hat w)^TH(\hat w)(w-\hat w).$$

With $\delta=w-\hat w$ approximately Gaussian, $a^Tw\sim\mathcal N(a^T\hat w,a^T H^{-1}a/n)$. Therefore,

$$\bar p(a)=\int \sigma(a^T\hat w+\sqrt{s^2(a)}\,z)\phi(z)\,dz.$$

Here $\phi$ is the standard normal density. Use 20-point Gauss–Hermite quadrature: $\bar p\approx \sum_j \omega_j\sigma(a^T\hat w+\sqrt{2s^2}\,\xi_j)/\sqrt\pi$. Dense inverse is not needed: solve $Hu=a$ with CG; $s_m^2=a^Tu_m/n$. For $r=a-Hu_m$,

$$|s^2-s_m^2|\le \frac{\|a\|_2\|r\|_2}{n\alpha}.$$

This is an *algebraic certificate conditional on the approximate Laplace model*, not a posterior coverage guarantee.

后验预测是对 sigmoid 在近似高斯后验下求期望。五步 CG 求解而无需显式矩阵逆；残差界仅约束近似方差的数值误差，不等于真实后验的置信区间覆盖率。

## 4. Intermediate Calculations / 中间计算过程

For standard normal quadrature, substitute $z=\sqrt2\,x$:

$$\int f(z)e^{-z^2/2}\frac{dz}{\sqrt{2\pi}}=
\frac1{\sqrt\pi}\int f(\sqrt2\,x)e^{-x^2}dx.$$

In CG, initialize $u_0=0,r_0=a,d_0=r_0$. For iteration $j$:

$$\gamma_j=\frac{r_j^Tr_j}{d_j^THd_j},\quad u_{j+1}=u_j+\gamma_jd_j,$$

$$r_{j+1}=r_j-\gamma_jHd_j,\quad
\zeta_j=\frac{r_{j+1}^Tr_{j+1}}{r_j^Tr_j},\quad d_{j+1}=r_{j+1}+\zeta_jd_j.$$

Each step requires one HVP; one extra HVP recomputes the actual residual for the reported certificate. A positive definite Hessian guarantees positive denominator in exact arithmetic for nonzero directions. In exact arithmetic CG terminates in at most $p$ iterations; finite precision and early stopping change this.

每次迭代只计算一次 $Hd_j$，验证残差再用一次。具体数字计算见第 6 节。

## 5. Mathematical Proof / 数学证明

**Proposition 1 — SPD and global smoothness.** For any $v$,

$$v^THv=\frac1n\sum_i p_i(1-p_i)(x_i^Tv)^2+\alpha\|v\|^2.$$

Because $0\le p_i(1-p_i)\le 1/4$,

$$\alpha\|v\|^2\le v^THv\le \left(\frac{\|X\|_2^2}{4n}+\alpha\right)\|v\|^2.$$

Thus $\alpha I\preceq H\preceq LI$, so $F$ is strongly convex, has a unique MAP minimizer (coercivity from the L2 term), and its gradient is globally $L$-Lipschitz. The proof relies on fixed features and a convex head; it does not generalize to the full nonconvex network.

证明：二次型中的每一项非负，且逻辑回归曲率至多 $1/4$，得到谱上下界。固定特征的模型严格强凸，不能据此假设完整 Transformer Hessian 正定。

**Proposition 2 — Gradient descent decrease and convergence.** By integrating the gradient along the segment, the smoothness bound gives

$$F(w+s)\le F(w)+g^Ts+\frac L2\|s\|^2.$$

Put $s=-g/L$:

$$F(w-g/L)\le F(w)-\frac{1}{2L}\|g\|^2.$$

Strong convexity implies $F(w^*)\ge F(w)+g^T(w^*-w)+\alpha\|w^*-w\|^2/2\ge F(w)-\|g\|^2/(2\alpha)$ (minimize the quadratic over all displacements). Combining,

$$F(w^+)-F(w^*)\le (1-\alpha/L)(F(w)-F(w^*)).$$

Moreover, any strict descent direction has sufficiently small Armijo step by differentiability, since $F(w+\eta d)=F(w)+\eta g^Td+o(\eta)$ and $0<c<1$. This does not establish a rate for finite-step Newton-CG.

证明：应用光滑函数下降引理，再用强凸性把梯度范数与最优值之差联系起来，得到安全 GD 的线性收敛因子。Armijo 保证下降方向可找到足够小的步长，但不自动证明任意近似牛顿法的全局收敛速率。

**Proposition 3 — Ritz lower bound.** Since $Q_m^TQ_m=I$, for every unit $b$, $\|Q_mb\|=1$. Hence $b^TT_mb=(Q_mb)^TH(Q_mb)\le\lambda_{\max}(H)$. Maximize over unit $b$ to obtain $\theta_m\le\lambda_{\max}(H)$. Nested Krylov spaces produce nondecreasing largest Ritz values in exact arithmetic. With a full-dimensional spanning basis equality holds. Small Ritz error in this pilot is empirical, not a universal five-step guarantee.

证明：Rayleigh 商在整个单位球上的最大值不小于在 Krylov 子空间上的最大值，故 Ritz 值仅为下界。

**Proposition 4 — Partition invariance.** Expanding the local means gives $\sum_k(n_k/n)(1/n_k)\sum_{i\in D_k}\ell_i=(1/n)\sum_i\ell_i$. Since $\sum_k n_k/n=1$, the regularizers combine to $\alpha\|w\|^2/2$. Differentiating twice proves both aggregation identities. Equal worker weights instead generally produce different per-sample weights.

证明：展开分片平均并约去 $n_k$，正则项系数之和为一。对等式求导一次及两次即可。

**Proposition 5 — Variance query certificate.** Since $Hu_*=a$ and $r=a-Hu_m$, subtract to get $u_*-u_m=H^{-1}r$. Thus by Cauchy–Schwarz and Proposition 1,

$$\left|\frac{a^T(u_*-u_m)}n\right|\le
\frac{\|a\|\,\|H^{-1}\|_2\,\|r\|}n\le\frac{\|a\|\|r\|}{n\alpha}.$$

证明：解误差等于逆 Hessian 乘残差，再利用最小特征值不小于 $\alpha$。界可能保守，但在精确算术下成立。

**Proposition 6 — CG minimizes quadratic energy.** For SPD $H$, let $J(u)=u^THu/2-a^Tu$. In exact arithmetic CG builds $H$-conjugate directions in the Krylov space; minimizing sequentially along each conjugate direction yields residual orthogonality to all previous directions, so $u_m$ is the unique minimizer of $J$ over $\mathcal K_m(H,a)$. Since $J(u)-J(u_*)=\|u-u_*\|_H^2/2$, CG minimizes energy error over that space. Also, for a Newton solve starting at zero with right-hand side $-g$, $d^THd=-g^Td$ by residual orthogonality to $d$; if $d\ne0$, $g^Td<0$. Floating-point code explicitly checks descent.

证明：共轭方向的交叉项为零；逐方向最小化等价于在整个 Krylov 子空间最小化严格凸二次函数，且 Newton-CG 产生下降方向（精确算术下）。

## 6. Worked Numerical Examples / 经典数值例题

### Example A. Attention forward pass / 注意力计算

Use two scalar tokens $S=[1,2]^T$ and all projections equal to 1 (width 1, ignore feature scaling for illustration). Scores are

$$QK^T=\begin{bmatrix}1&2\\2&4\end{bmatrix}.$$

Row 1 softmax: $[e^1/(e^1+e^2),e^2/(e^1+e^2)]=[0.268941,0.731059]$. Row 2: $[0.119203,0.880797]$.

$$AV=\begin{bmatrix}0.268941+2(0.731059)\\0.119203+2(0.880797)\end{bmatrix}=\begin{bmatrix}1.731059\\1.880797\end{bmatrix}.$$

Residual $R=[2.731059,3.880797]^T$; mean feature $3.305928$. If $w=0.4$ and bias $-0.2$, then $z=3.305928(0.4)-0.2=1.122371$, $p\approx0.7544$.

解释：每行 softmax 对其他 token 进行加权，残差加回原始 token，最后池化供分类器使用。

### Example B. Gradient, Hessian, Newton step / 梯度、Hessian 和牛顿步

Choose $X=I_2$, $y=[1,0]^T$, $w=[0,0]^T$, $\alpha=0.05$, $n=2$. Then $z=[0,0]^T$, $p=[0.5,0.5]^T$.

$$g=\frac12\begin{bmatrix}-0.5\\0.5\end{bmatrix}=\begin{bmatrix}-0.25\\0.25\end{bmatrix},\quad B=0.25 I_2.$$

$$H=\frac12(0.25I_2)+0.05I_2=0.175I_2.$$

For $v=[2,-1]^T$, $Xv=v$, $Bv=[0.5,-0.25]^T$, $X^TBv/2=[0.25,-0.125]^T$, adding $\alpha v=[0.1,-0.05]^T$ gives $Hv=[0.35,-0.175]^T$.

Newton direction $d=-H^{-1}g=[1.428571,-1.428571]^T$. At unit step both binary examples have correct-class logit magnitude $1.428571$; $F(w+d)=\log(1+e^{-1.428571})+0.025(2)(1.428571)^2\approx0.317$. Previously $F(0)=\log 2=0.693147$.

解释：HVP 只乘向量；牛顿法以 Hessian 的逆调整梯度。在实际模型中用 CG 代替矩阵求逆。

### Example C. Posterior variance query and certificate / 后验方差及证书

For an illustrative SPD curvature $H=\begin{bmatrix}2&1\\1&2\end{bmatrix}$, $n=10$, $a=[1,0]^T$, valid lower bound $\mu=1$. Solve $2u_1+u_2=1,\ u_1+2u_2=0$. Hence $u_*=[2/3,-1/3]^T$ and $s^2=1/(15)=0.066667$. Diagonal approximation uses $1/H_{11}$, giving $0.05$.

One CG step starts at zero with $r_0=d_0=a$. $Hd_0=[2,1]^T$, $\gamma_0=(1)/(2)=0.5$, $u_1=[0.5,0]^T$. Consequently $s_1^2=0.05$, recomputed residual $r=[0,-0.5]^T$, bound $\|a\|\|r\|/(n\mu)=0.05$. Actual error $0.016667$ is within this bound. In two steps the exact-arithmetic solution is recovered.

解释：方差误差可通过残差上界控制；对角近似忽略参数相关性。该例是独立的 SPD 代数例题，不是第一阶段实际训练数据。

### Example D. Unequal shard reduction / 非均匀数据分片

Suppose shard 1 has two samples and local scalar gradient 1, shard 2 has eight samples and local gradient 3. True gradient $(2\times1+8\times3)/10=2.6$. Naive worker mean $(1+3)/2=2.0$. The same arithmetic applies to each HVP coordinate. If a two-worker framework averages gradients, scale local means by $0.4$ and $1.6$, giving $(0.4+4.8)/2=2.6$.

解释：样本少的机器不能获得与样本多的机器相同权重，否则改变了目标函数。

## 7. NumPy Implementation / NumPy 数值实现

The fully executable [experiment.py](experiment.py) maps mathematical objects to functions:

| Mathematics | Code | Verification |
|---|---|---|
| Attention, residual, scaling | features | fixed projection matrices and stable row softmax |
| $F,g,Hv,H$ | objective, grad, hvp, dense_hessian | analytical HVP vs dense and central finite differences |
| $\sum_k\beta_k g_k,\sum_k\beta_k H_kv$ | aggregate | weighted and naive uniform ablation |
| $Q_m^THQ_m$ | lanczos | $m=1,3,5,13$ vs exact largest eigenvalue |
| Safe GD, Ritz GD, Newton-CG | optimize, cg | common initial point, Armijo, call counters |
| $s^2,\bar p$ | cg, predictive | dense, diagonal and 5-step CG variance; residual certificate |
| Test discrimination and probability quality | metrics | NLL, Brier, ECE, accuracy |

Run from this folder with Python 3.10+:

    python -m pip install numpy
    python experiment.py

The program writes [results.json](results.json), including raw per-seed observations, objective traces and mean/sample SD. CPU and NumPy suffice, no data downloads.

### Methodology: exact protocol / 详细实验方法

1. For each seed (11, 23, 37, 53, 71), sample frozen Gaussian attention projections of shape $12\times12$ scaled by $1/\sqrt{12}$; generate length-six sequences with 12 features. Append bias, giving 13 head coordinates. Consecutive feature scaling uses geometric spacing 0.15 to 2.
2. Generate binary labels from a fixed-per-seed logistic ground-truth head after attention encoding. Generate independent training shards with $(n_k,\text{shift})=(32,-0.8),(96,0),(192,0.6)$, shifting the first three token coordinates; disjoint validation 120 at shift 0, test reference 240 at shift 0 and shifted test 240 at shift 1.5. The reference split matches validation, not the pooled heterogeneous training distribution. Test labels never determine the optimizer or temperature.
3. At a seeded random $w,v$, compare exact dense $Hv$, central finite difference with $h=10^{-5}$, size-weighted reduction, and equal-worker reduction. Evaluate Ritz error for four budgets. Assertions require weighted gradient/HVP error below $10^{-12}$, finite difference error below $10^{-8}$, Ritz bound within $10^{-12}$.
4. Start every optimizer from $w=0$; use $\alpha=0.05$, at most 25 outer updates, stop at gradient norm below $10^{-9}$, use Armijo $c=10^{-4}$ with halving. Safe GD computes its global bound using an exact small-matrix spectral norm (setup cost not counted). Ritz GD uses five Krylov products per update; Newton-CG uses at most five products per update. Record all outer-loop gradient evaluations (including stop checks), HVPs and objective evaluations (including initial objective and accepted/rejected trials); final diagnostic gradient and setup work are excluded. Report objective traces and stationarity.
5. Use the Newton-CG fitted head as the MAP proxy (assert gradient norm below $10^{-7}$). Compute dense $H$ only as a small reference. Fit positive temperature $\tau$ by minimum NLL over 51 log-spaced values 0.4–3 on validation only. On each test split evaluate point sigmoid, calibrated sigmoid $z/\tau$, full Laplace, inverse-diagonal Laplace and CG5 Laplace predictive probabilities using identical 20-node quadrature. Recompute CG residual with an additional HVP and assert certificate for every query.
6. Report NLL $-n_{\rm test}^{-1}\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$, Brier score $n_{\rm test}^{-1}\sum_i(p_i-y_i)^2$, positive-class reliability ECE (10 equal probability bins), accuracy (threshold 0.5), variance error vs dense reference, HVP/reduction count proxies. ECE is not top-label confidence ECE. Average over five independent synthetic problem instances, with sample SD, not confidence intervals or hypothesis-test results.

上述协议固定随机种子、数据生成、模型维数、优化停止条件以及数值容差。温度仅通过独立验证集选择，测试分布不参与模型调参。数据并行算子是单进程模拟；计算调用数用于成本代理，不作为实际 GPU 加速指标。原始结果包含每一个种子而非选择最佳随机种子。

## 8. PyTorch Verification / PyTorch 自动微分验证

[verify_torch.py](verify_torch.py) independently constructs the stable BCE-with-logits loss and uses higher-order automatic differentiation:

    g, = torch.autograd.grad(loss, w, create_graph=True)
    Hv, = torch.autograd.grad(g @ v, w)

Checks: attention features vs NumPy; gradient/HVP vs analytic NumPy; shard-weighted local autograd vs central autograd; end-to-end trainable attention projections and head HVP vs finite difference of autograd gradients. Float64 threshold $10^{-10}$ for fixed-feature comparisons and $10^{-7}$ for the end-to-end finite difference.

    python -m pip install -r requirements.txt
    python verify_torch.py

**Verification status:** source syntax checked; runtime was attempted and failed at import because PyTorch is not installed, and the package index did not offer an installable build in the environment. No PyTorch numerical results are claimed. A successful run writes torch_verification.json with actual errors and version.

代码已通过语法检查，但执行环境没有 PyTorch、尝试安装未成功，因此本报告不声称自动微分数值验证已经通过。必须在安装 PyTorch 的本地环境运行后，才可将该部分标注为已验证。

## 9. Experimental Analysis / 实验结果与分析

![Measured NumPy pilot: Krylov accuracy, optimization work, and predictive NLL](results.svg)

Regenerate the figure with matplotlib installed: python plot_results.py.

**Executed** using Python 3.12.16, NumPy 2.3.5, CPU, five seeds. All NumPy assertions passed. Values below are arithmetic means; sample SD and all raw values are in [results.json](results.json).

### A. Curvature and distributed correctness

| Quantity | Mean | Interpretation |
|---|---:|---|
| Weighted gradient absolute error | 1.71e-16 | Central agreement |
| Equal-worker gradient absolute error | 0.1291 | Different objective weights |
| Weighted HVP absolute error | 1.05e-16 | Central agreement |
| Equal-worker HVP absolute error | 0.06322 | Biased aggregate relative to target objective |
| Central finite-difference HVP error | 1.31e-11 | Independent numerical agreement |
| Ritz top error, 1 / 3 / 5 / 13 products | 68.77% / 7.49% / 0.0567% / numerical roundoff | Budget–accuracy tradeoff |

The negative relative error of order $10^{-16}$ at full rank is floating-point rounding, not a substantive violation of the Rayleigh bound. Unequal averaging is not merely a floating-point issue; it assigns each example a different weight. 五步 Lanczos 拟合精度在该小型 SPD 模型中很好；这不能证明一般神经网络都只需要五步。

### B. Optimization (same maximum 25 outer updates; unequal work)

| Method | Final objective | Gradient norm | Updates | Gradient calls | HVP calls | Objective calls |
|---|---:|---:|---:|---:|---:|---:|
| Safe GD | 0.505004 | 1.65e-3 | 25 | 25 | 0 | 26 |
| Ritz GD | 0.504980 | 3.01e-4 | 25 | 25 | 125 | 26 |
| Newton-CG | 0.504979 | 2.15e-10 | 5.8 | 6.8 | 28.6 | 6.8 |

Newton-CG is more stationary in fewer outer updates, but HVPs are separate operations. A fair equal-cost benchmark must account for the setup spectral norm, gradients, HVPs, linesearch, memory, and communication. Small differences in final objective matter less than the large residual difference on these well-conditioned heads. Newton-CG 具有更小梯度范数，但不能从该表直接得出训练速度更快。

### C. Predictive reliability / 预测可靠性

| Method | Reference NLL | Reference Brier | Reference ECE10 | Shift NLL | Shift Brier | Shift ECE10 |
|---|---:|---:|---:|---:|---:|---:|
| Point | .50568 | .16801 | .08525 | .37556 | .11714 | .08255 |
| Temperature | .49663 | .16576 | .06946 | .35759 | .11375 | .05323 |
| Full Laplace | .50686 | .16834 | .08514 | .37793 | .11772 | .08902 |
| Diagonal Laplace | .50687 | .16834 | .08621 | .37857 | .11789 | .08935 |
| CG5 Laplace | .50686 | .16834 | .08514 | .37793 | .11772 | .08902 |

All methods have mean classification accuracy 0.7542 (reference) and 0.8358 (shift). The shifted set is actually easier by these metrics; covariate shift does not automatically mean harder data.

| Variance diagnostic | Reference | Shift |
|---|---:|---:|
| Mean dense variance | .08130 | .13691 |
| CG5 mean absolute error | 6.42e-6 | 1.02e-5 |
| Inverse-diagonal mean absolute error | .00957 | .04285 |
| CG bound mean | .00169 | .00283 |
| Bound violations | 0 / 1200 | 0 / 1200 |
| CG HVPs per query, including residual | 6 | 6 |

CG accurately approximates the **dense Laplace** predictive variance, but this does not make the Laplace model itself correct. Temperature scaling improves NLL here, whereas Laplace slightly worsens it. The observed temperature averages below 1, so the regularized head is relatively underconfident on validation; additional posterior averaging can soften confidence further. This is a plausible explanation rather than an identified causal mechanism. Report negative results rather than tuning on test data.

CG 精确逼近的是近似后验本身。Laplace 方差估计误差更小不代表预测更可靠；实验的 NLL、Brier 和 ECE 表明温度校准更有效。分布偏移也不必然使任务更难。所有预测查询共 2400 个，残差证书无违反，但这些并非真实覆盖率证明。

### D. Systems accounting / 系统代价模型

For a $p$-coordinate vector in FP32, a standard ring all-reduce with $K$ workers sends approximately $2(K-1)p(4)/K$ bytes per worker (receives a similar amount), assuming ideal balanced ring chunks; it uses $2(K-1)$ ring phases. It omits protocol overhead, overlap and latency variations. Example: $p=10^6$, $K=4$, approx 6 MB sent per worker per vector collective; 5 HVP reductions plus one gradient reduction would send approx 36 MB per worker. In the pilot, each simulated HVP or gradient calls one logical reduction; local objective evaluations are centralized reference calls. Actual DDP may have additional collectives, bucketing or communication overhead, and float64 results here are not an FP32 network measurement.

该公式是理论通信量估算，不是实测吞吐量。真实分布式 GPU 实验必须记录每个 collective 的字节数、总同步时间、计算与通信重叠、显存和实际训练时间。

## 10. Research Limitations / 研究局限

- **Scope:** 13-parameter logistic head with frozen single-head attention, synthetic data and known generative model. No full Transformer training, large language model, GPU or distributed speedup claim. 单头冻结注意力不等于真实大模型。
- **Strong convexity:** SPD proof applies only to the logistic head with positive L2 regularization. Full neural-network Hessians can be indefinite; investigate damped generalized Gauss–Newton, Fisher or trust-region methods, and state their assumptions.
- **Posterior:** Laplace describes a local Gaussian approximation, fixes prior precision and feature representation, ignores encoder uncertainty, and does not establish frequentist coverage or robustness. 对角近似用 $1/H_{jj}$，不是逆矩阵对角元。
- **Evaluation:** Five synthetic seeds provide descriptive evidence, not adequately powered conclusions; sample SD is not a CI. Synthetic shifted tests are neither real-world OOD nor adversarial robustness. ECE depends on bins and sample size; add reliability plots, calibration uncertainty and paired inference.
- **Efficiency:** Equal outer iterations are not equal compute budgets. Dense spectral setup/reference and single-process timing cannot demonstrate speedup. Need matched HVP and gradient budgets, wall-clock, peak memory and real collectives.
- **Verification:** PyTorch runtime remains pending. Independent reproduction on another machine is required before treating the numerical results as externally verified.
- **Novelty:** HVP, Krylov, CG, Laplace and temperature scaling are established methods. This integration is a pilot baseline, not a novel contribution. A literature review and comparison with current methods must precede any novelty claim.

## Research roadmap / 博士科研路线 (proposed, not completed)

| Stage | Question and experiment | Acceptance gate / 验收标准 |
|---|---|---|
| 1 (current) | Fixed attention head, exact derivatives, simulated shards | NumPy tests passed; run independent PyTorch checks next |
| 2 (weeks 1–4) | Train a tiny Transformer on synthetic sequence task and MNIST patches; compare AdamW, GD, clipped/curvature-aware steps; record gradient norm and spectra | Match batches/seeds/compute; full autograd HVP vs dense tiny case; no invalid descent claim |
| 3 (months 2–4) | Query-adaptive CG/Lanczos stopping; compare full, diagonal, low-rank and CG last-layer Laplace on MNIST/Fashion-MNIST, then CIFAR-10; tune only validation | Residual certificates, NLL/Brier/ECE with paired bootstrap intervals, uncertainty and calibration ablation; include negative results |
| 4 (months 4–8) | Single CPU/GPU vs 2 and 4 workers with DDP; uneven sample counts, equal-weight negative control; compare shared vs separate curvature operators under same budget | Centralized vs distributed gradient/HVP agreement, measured throughput, peak memory, communication volumes and wall time; report failures |
| 5 (months 8–12+) | Study an adaptive policy allocating shared Krylov work between loss decrease and variance-query accuracy under latency/communication budget | Preregister baselines, realistic workloads, robustness, multiple seeds, theory conditional on curvature assumptions, external reproducibility |

**Proposed future question:** Can a residual-certified shared Krylov basis choose when to refresh curvature and when to allocate additional HVPs to optimization or uncertainty queries, minimizing measured computation and communication while maintaining fixed accuracy targets? Compare against separately run CG and Lanczos, and noncurvature baselines. Shared subspace reuse has precedents and must not be presented as novel without a focused literature investigation.

长期核心方向：在计算与通信预算下，自适应分配曲率信息给优化与不确定性分析。未来须检验共享子空间是否优于独立方法，不预设答案。

## References / 参考文献

1. Pearlmutter, B. A. (1994). Fast Exact Multiplication by the Hessian. Neural Computation, 6(1), 147–160. https://doi.org/10.1162/neco.1994.6.1.147 — HVP foundation.
2. Vaswani, A. et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762 — scaled dot-product attention.
3. Guo, C. et al. (2017). On Calibration of Modern Neural Networks. ICML/PMLR 70. https://proceedings.mlr.press/v70/guo17a.html — temperature scaling and calibration.
4. Daxberger, E. et al. (2021). Laplace Redux—Effortless Bayesian Deep Learning. NeurIPS. https://papers.neurips.cc/paper/2021/hash/a7c9585703d275249f30a088cebba0ad-Abstract.html — Laplace alternatives and context.
5. PyTorch. Distributed Data Parallel design notes. https://docs.pytorch.org/docs/stable/notes/ddp — gradient reduction and DDP design; distributed implementation is future work.

Research integrity: Reproduce every experiment, re-derive the equations independently, distinguish verified results from plans, and disclose computational assistance if required by your institution. This repository report is an AI-assisted preparatory draft rather than independent evidence of authorship or peer-reviewed scholarship.
