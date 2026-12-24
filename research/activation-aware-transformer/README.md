# Activation-Aware Adaptive Learning-Rate Control via Matrix-Free Hessian Spectral Estimation in Transformers
# 基于无矩阵 Hessian 谱估计的 Transformer 激活感知自适应学习率控制研究

**Reproducible exploratory research / 可复现探索性研究**

Keywords: Hessian-vector products, Lanczos, Transformer, GELU, adaptive learning rate, gradient stability, computational complexity.

## 1. Abstract / 研究摘要

This study investigates whether periodically estimated parameter-Hessian eigenvalues and changes in feed-forward activation curvature can jointly regulate the learning rate of a Transformer. We propose a matrix-free controller combining the largest algebraic Lanczos Ritz value and a dimensionless drift statistic from activation second derivatives. We derive HVP, Lanczos, the quadratic stability criterion and Taylor remainder bounds, distinguishing heuristic control from certified descent.

实际实验使用具有单头自注意力、残差连接和前馈网络的微型 Transformer，对合成序列分类执行 60 次主实验（2 种激活 × 6 种方法 × 5 个随机种子）和 25 次额外预算实验。激进固定学习率有 4/10 次失败，而联合控制、单独谱控制及保守固定策略各为 0/10。联合控制比单独谱控制降低了平均测试交叉熵，但未证明优于保守固定或静态折扣基线。结论仅限微型全批量实验，不宣称大规模模型性能。NumPy/SciPy 解析反向传播与复步法 HVP 已运行、验证；独立 PyTorch 核验脚本因环境缺少 PyTorch 未运行。

## 2. Introduction / 研究背景与问题

Large learning rates can amplify perturbations when local positive curvature is high, while very small rates waste updates. Transformer attention, residual paths and activations interact to produce a changing parameter Hessian. A periodic spectral estimate may be stale; activation curvature is a cheap additional proxy.

- RQ1: Can matrix-free Lanczos approximate relevant positive curvature with few HVPs? / 少量 HVP 能否估计最大特征值？
- RQ2: Can activation-curvature drift provide useful between-probe damping? / 激活漂移能否提供额外控制？
- RQ3: Does joint control improve stability versus fixed, activation-only and spectral-only rates? / 是否减少不稳定？
- RQ4: Can HVP budget decrease without degrading outcomes? / 能否降低计算预算？

Hypotheses: spectral control reduces instability versus aggressive fixed rates; the activation discount may improve upon spectral-only; shorter probes trade off estimation and compute. Conservative fixed rates and static damping are necessary controls since a benefit may merely reflect smaller steps.

## 3. Related Work / 相关工作

Vaswani et al. [1] introduced scaled dot-product attention and Transformer architecture. Hendrycks and Gimpel [2] proposed GELU. Pearlmutter [3] derived direct Hessian-vector multiplication. Lanczos [4] constructs a low-dimensional Krylov projection. PyHessian [5] uses scalable Hessian diagnostics. Cohen et al. [6] observed full-batch neural-network training near the edge of stability; the quadratic threshold is informative but not a universal nonlinear law. Martins et al. [7] analyzed complex-step numerical differentiation.

研究贡献是可检验的联合控制假设、数学推导、可复现实验及消融，而不是重新发明 HVP 或 Lanczos。激活漂移不等于 Hessian 漂移，也不是全局 Lipschitz 常数。

## 4. Mathematical Foundation / 完整数学推导

### 4.1 Symbols and shapes / 符号与维度

| Symbol | Definition / 定义 | Shape |
|---|---|---|
| $\theta$ | trainable parameters / 参数向量 | $P\times1$ |
| $L$ | mean cross-entropy / 平均交叉熵 | scalar |
| $g_t$ | gradient / 参数梯度 | $P\times1$ |
| $H_t$ | exact parameter Hessian | $P\times P$ |
| $v,q_j$ | probe direction, Lanczos vector | $P\times1$ |
| $X$ | sequence / 输入序列 | $T\times d$ |
| $Z$ | FF preactivation / 激活前值 | $T\times m$ |
| $f',f''$ | activation derivatives / 激活导数 | elementwise |
| $\widehat\lambda_s$ | last largest Ritz value | scalar |
| $\eta_t$ | learning rate / 学习率 | scalar |
| $s,K,k$ | latest probe, interval, Lanczos depth | integers |
| $\alpha,\gamma$ | curvature target, drift penalty | scalars |

### 4.2 Transformer and cross-entropy / Transformer 与交叉熵

For one sequence (batch indices suppressed):

$$Q=XW_Q,\quad K_a=XW_K,\quad V=XW_V.$$

$$S=QK_a^T/\sqrt d,\qquad A_{ij}=\frac{\exp S_{ij}}{\sum_\ell\exp S_{i\ell}},\qquad U=AV.$$

$$R=X+UW_O,\quad Z=RW_1+b_1,\quad F=f(Z),$$

$$B=R+FW_2+b_2,\qquad o=B_{0,:}W_c+b_c.$$

$$p_c=\frac{e^{o_c}}{\sum_j e^{o_j}},\qquad L=-\frac1n\sum_{i=1}^n\sum_c y_{ic}\log p_{ic}.$$

Simplified single-head encoder: residual attention and FF block, first-token classification, no LayerNorm/dropout. $K_a$ denotes attention keys, distinct from interval $K$. Fixed positional offsets provide position information.

For one sample,

$$\ell=-\sum_c y_co_c+\log\sum_c e^{o_c},$$

$$\frac{\partial\ell}{\partial o_j}=-y_j+\frac{e^{o_j}}{\sum_c e^{o_c}}=p_j-y_j.$$

Using the quotient rule,

$$\frac{\partial p_i}{\partial o_j}=p_i(\delta_{ij}-p_j),\qquad C=\nabla_o^2\ell=\operatorname{diag}(p)-pp^T.$$

For any vector $a$, $a^TCa=\sum_i p_i a_i^2-(\sum_i p_i a_i)^2\ge0$ by nonnegative weighted variance. Thus $C$ is PSD.

### 4.3 Parameter Hessian decomposition / Hessian 分解

With logit Jacobian $J\in\mathbb R^{2\times P}$, the chain rule gives $g=J^T(p-y)$. Differentiate componentwise:

$$
\frac{\partial^2\ell}{\partial\theta_b\partial\theta_a}
=\sum_{c,j}\frac{\partial o_c}{\partial\theta_a}
\frac{\partial p_c}{\partial o_j}\frac{\partial o_j}{\partial\theta_b}
+\sum_c(p_c-y_c)\frac{\partial^2 o_c}{\partial\theta_b\partial\theta_a}.
$$

Consequently,

$$\boxed{H=\frac1n\sum_i\left[J_i^TC_iJ_i+\sum_c(p_{ic}-y_{ic})\nabla_\theta^2o_{ic}\right]}.$$

The first (generalized Gauss–Newton) term is PSD; the second can be indefinite. For scalar path $o=f(u(\theta))$,

$$\nabla^2o=f''(u)\nabla u\nabla u^T+f'(u)\nabla^2u.$$

Both activation derivatives affect curvature, but attention, weights, residuals, and loss also contribute. / 激活二阶导不能直接视为 Hessian 特征值。

### 4.4 Activation derivatives / 激活函数求导

$\varphi(z)=e^{-z^2/2}/\sqrt{2\pi}$, $\Phi(z)=\int_{-\infty}^{z}\varphi(u)\,du$. GELU is $f(z)=z\Phi(z)$.

$$f'(z)=\Phi(z)+z\varphi(z).$$

Since $\varphi'(z)=-z\varphi(z)$,

$$f''(z)=\varphi(z)+\varphi(z)+z(-z\varphi(z))=(2-z^2)\varphi(z).$$

For tanh, $a=\tanh z$,

$$f'(z)=1-a^2,\qquad f''(z)=-2a(1-a^2).$$

Smoothness does not guarantee smaller curvature.

### 4.5 Hessian-vector product / Hessian 向量积

For fixed $v$ and twice continuously differentiable loss,

$$g(\theta+\epsilon v)=g(\theta)+\epsilon H(\theta)v+o(\epsilon).$$

$$Hv=\left.\frac{d}{d\epsilon}g(\theta+\epsilon v)\right|_{\epsilon=0}=\nabla_\theta[g(\theta)^Tv].$$

Componentwise, $\partial(\sum_jg_jv_j)/\partial\theta_i=\sum_j H_{ij}v_j$. The direction is held constant.

An independent PyTorch implementation:

    g = torch.autograd.grad(loss, theta, create_graph=True)[0]
    Hv = torch.autograd.grad((g * v.detach()).sum(), theta)[0]

For the executed NumPy implementation, the analytic gradient has a locally holomorphic extension (no conjugation). Taylor expansion gives

$$g(\theta+ihv)=g(\theta)+ihHv-\frac{h^2}{2}D_v^2g-\frac{ih^3}{6}D_v^3g+O(h^4).$$

$$\boxed{Hv=\frac{\mathrm{Im}\,g(\theta+ihv)}{h}+O(h^2)}.$$

We use $h=10^{-20}$ in complex128, avoiding subtraction of nearly equal gradients. Independently check against the central difference at $h=10^{-5}$:

$$Hv\approx\frac{g(\theta+hv)-g(\theta-hv)}{2h}.$$

This numerical approximation is not algebraically exact in finite precision. Complex-step is not appropriate for arbitrary nonanalytic operations; softmax row shifts cancel algebraically and the analytic gradient uses no conjugates or absolute value.

### 4.6 Lanczos derivation / Lanczos 谱估计

Start with symmetric $H$, unit $q_1$, $q_0=0,\beta_0=0$.

$$w=Hq_j-\beta_{j-1}q_{j-1},\quad a_j=q_j^Tw,$$
$$w\leftarrow w-a_jq_j,\quad\beta_j=\|w\|_2,\quad q_{j+1}=w/\beta_j.$$

Subtract $Q_j(Q_j^Tw)$ twice to reorthogonalize in floating point; stop on negligible $\beta_j$. The recurrence gives

$$HQ_k=Q_kT_k+\beta_kq_{k+1}e_k^T,\qquad T_k=Q_k^THQ_k.$$

The tridiagonal $T_k$ has diagonal $a_j$ and off-diagonal $\beta_j$. Solve $T_ku=\mu u$ and estimate the extreme algebraic eigenvalues. For the largest,

$$\widehat\lambda_{\max}=\max_{\|u\|=1}u^TQ_k^THQ_ku\le\max_{\|v\|=1}v^THv=\lambda_{\max}(H).$$

Thus a Ritz value is a lower estimate in exact arithmetic, **not an upper bound**. For a normalized Ritz vector, the ideal residual is

$$\|H(Q_ku)-\mu Q_ku\|_2=|\beta_ke_k^Tu|.$$

A small residual indicates proximity to some eigenvalue, not proof of finding the top eigenvalue. Largest algebraic is the rate diagnostic; smallest Ritz value exposes negative curvature.

### 4.7 Gradient stability theorem / 梯度稳定性证明

For positive-definite quadratic $L=\frac12(\theta-\theta_*)^TH(\theta-\theta_*)$ with $H=U\Lambda U^T$,

$$e_{t+1}=(I-\eta H)e_t,\quad z_t=U^Te_t,\quad z_{i,t+1}=(1-\eta\lambda_i)z_{i,t}.$$

Convergence for every initial error iff $|1-\eta\lambda_i|<1$ for all $i$. With positive eigenvalues:

$$-1<1-\eta\lambda_i<1\Rightarrow 0<\eta\lambda_i<2,$$

$$\boxed{0<\eta<2/\lambda_{\max}(H)}.$$

Zero eigenvalues do not contract; negative eigenvalues amplify perturbations for any positive step. Nonlinear Hessians move, hence the result is a local reference.

Assume the Hessian is $\rho$-Lipschitz along a step $s$. Taylor's integral remainder gives

$$L(\theta+s)=L(\theta)+g^Ts+\frac12s^THs+R_2,$$
$$|R_2|\le\int_0^1(1-u)\rho u\|s\|^3du=\frac{\rho}{6}\|s\|^3.$$

Set $s=-\eta g$:

$$L(\theta-\eta g)-L(\theta)\le-\eta\|g\|^2+\frac{\eta^2}{2}\lambda_{\max}(H)\|g\|^2+\frac{\rho\eta^3}{6}\|g\|^3.$$

For $g\neq0$, descent is sufficient if

$$1-\frac{\eta\lambda_{\max}(H)}{2}-\frac{\rho\eta^2\|g\|}{6}>0.$$

This needs true curvature and a valid Hessian-Lipschitz bound. The proposed proxy certifies neither. / 局部下降充分条件需要真实曲率及余项界，本文不将启发式策略当作严格保证。

### 4.8 Worked calculations / 经典 ML 数值例题

**A. Quadratic:** $H=\mathrm{diag}(2,8),\theta=(1,1)^T,v=(1,2)^T$.

$$g=(2,8)^T,\quad Hv=(2,16)^T.$$

$\eta=.2$ gives $\theta^+=(.6,-.6)^T$, $L^+=\frac12(2\cdot.36+8\cdot.36)=1.8$ versus initial 5. At $\eta=.3$, the high-curvature multiplier is $1-.3(8)=-1.4$ and new loss is $\frac12(2\cdot.4^2+8\cdot(-1.4)^2)=8$.

**B. Logistic regression:** $x=(2,1)^T,\theta=(0,0)^T,y=1$, $p=.5$. Then

$$g=(p-y)x=(-1,-.5)^T,\quad H=p(1-p)xx^T=\begin{bmatrix}1&.5\\.5&.25\end{bmatrix}.$$

For $v=(1,-1)^T$, $x^Tv=1$, $Hv=.25x(x^Tv)=(.5,.25)^T$. The nonzero eigenvalue is $.25\|x\|^2=1.25$.

**C. Lanczos:** $H=\mathrm{diag}(2,8)$, $q_1=(1,1)^T/\sqrt2$.

$$Hq_1=(2,8)^T/\sqrt2,\quad a_1=5,\quad w=(-3,3)^T/\sqrt2,\quad\beta_1=3.$$
$$q_2=(-1,1)^T/\sqrt2,\quad a_2=5,\quad T_2=\begin{bmatrix}5&3\\3&5\end{bmatrix}.$$
$$\det(T_2-\lambda I)=(5-\lambda)^2-9=0\Rightarrow\lambda=2,8.$$

One step gives Ritz 5, underestimating 8; two steps recover full spectrum.

**D. Joint controller:** $\widehat\lambda_s=8,\alpha=1.4,\eta_{\max}=2,\gamma=3,d_t=.2$.

$$b_t=\min(2,1.4/8)=.175,\qquad\eta_t=.175/(1+3(.2))=.109375.$$

For $g=(2,8)^T$, update $-\eta_tg=(-.21875,-.875)^T$. Cached product is $.875$, not necessarily the true current product.

## 5. Methodology / 详细算法设计

### 5.1 Fixed symmetric operator / 固定算子

Each probe freezes $\theta_t$ and the full training batch. Define $\mathcal H_t(v)=H_t v$. All Lanczos products must use the same parameters and data; otherwise the projected matrix need not correspond to one symmetric operator. For future stochastic implementation, freeze a curvature batch and random masks. No dense Hessian is constructed during optimization.

### 5.2 Implementing analytic reverse-mode / 反向传播逐步推导

Use adjoint $\bar X=\partial L/\partial X$. Cross-entropy gives $\bar o=(p-y)/n$. Classifier gradient is the sum of $B_{0,:}^T\bar o$ over samples; $\bar B$ is zero except at token zero. For FF residual,

$$G_{W_2}=\sum_i F_i^T\bar B_i,\quad\bar F=\bar BW_2^T,\quad\bar Z=\bar F\odot f'(Z),$$
$$G_{W_1}=\sum_i R_i^T\bar Z_i,\quad\bar R=\bar B+\bar ZW_1^T.$$

Bias gradients sum batch/token axes. For attention residual,

$$G_{W_O}=\sum_i U_i^T\bar R_i,\quad\bar U=\bar RW_O^T,\quad\bar A=\bar U V^T,\quad\bar V=A^T\bar U.$$

Softmax row Jacobian gives

$$\bar S_{ij}=A_{ij}\left(\bar A_{ij}-\sum_\ell A_{i\ell}\bar A_{i\ell}\right).$$

$$\bar Q=\bar SK_a/\sqrt d,\quad\bar K_a=\bar S^TQ/\sqrt d.$$

$$G_{W_Q}=\sum_i X_i^T\bar Q_i,\quad G_{W_K}=\sum_i X_i^T\bar K_{a,i},\quad G_{W_V}=\sum_i X_i^T\bar V_i.$$

Flatten and concatenate all gradients in the same order as the parameter vector. Complex-step applies this complete reverse pass to $\theta+ihv$; optional PyTorch verification independently reconstructs the forward graph.

### 5.3 Activation-curvature drift / 激活曲率漂移

Store the second-derivative profile $C_s=f''(Z_s)$ at the most recent probe $s$ on the same batch, tokens and FF units.

$$\mathrm{RMS}(C)=\sqrt{\frac1{nTm}\sum_{i,j,l}C_{ijl}^2},$$
$$\boxed{d_t=\frac{\mathrm{RMS}(C_t-C_s)}{\mathrm{RMS}(C_s)+\epsilon}}.$$

The dimensionless statistic is nonnegative and $d_s=0$. It tracks relative movement of the activation derivative profile; it does not directly estimate Hessian drift. A small denominator can amplify noise; a larger floor or absolute threshold is a future extension. Multiple layers could use separately normalized and aggregated statistics, not evaluated here.

### 5.4 Estimation and refresh / 谱更新步骤

1. At $t=0,K,2K,\ldots$, freeze current model and batch.
2. Draw a seeded Gaussian probe, normalize it.
3. Apply $k$ Lanczos steps, one HVP each; twice reorthogonalize. Stop on breakdown.
4. Diagonalize the small tridiagonal matrix, record largest/smallest algebraic Ritz values, top residual estimate and HVP counts.
5. Cache largest Ritz value $\widehat\lambda_s$ and activation profile $C_s$.
6. Between probes reuse both caches, compute fresh $C_t$ with gradient. No early refresh or warm start is tested here.

### 5.5 Joint adaptive learning rate / 联合控制规则

$$b_t=\min\left(\eta_{\max},\frac{\alpha}{\max(\widehat\lambda_s,\epsilon)}\right),$$

$$\boxed{\eta_t=\frac{b_t}{1+\gamma d_t}},\qquad\boxed{\theta_{t+1}=\theta_t-\eta_tg_t}.$$

For finite inputs and positive parameters, $0<\eta_t\le b_t$. If $d_t=0$, joint equals spectral-only. Holding $b_t$ constant,

$$\frac{\partial\eta_t}{\partial d_t}=-\frac{\gamma b_t}{(1+\gamma d_t)^2}\le0.$$

For a positive cached estimate, $\eta_t\widehat\lambda_s\le\alpha$, but this is not a bound on $\eta_t\lambda_{\max}(H_t)$. A nonpositive estimate falls back to the explicit rate cap. No momentum, gradient clipping, backtracking or rejected updates are used to isolate the control rule; a production optimizer needs more guards.

### 5.6 Pseudocode / 算法执行流程

    Input theta, fixed training batch, steps S, K, k, alpha, gamma, eta_max
    For t = 0,...,S-1:
        Compute L, g and activation second derivatives C
        If nonfinite L/g or L > 1e6: stop, flag failure
        If t modulo K == 0:
            Define fixed-parameter/batch HVP operator
            Run k-step reorthogonalized Lanczos
            Cache lambda_hat and C_ref = C
            Log residual, minimum Ritz value, HVP count
        drift = RMS(C-C_ref)/(RMS(C_ref)+epsilon)
        base = min(eta_max, alpha/max(lambda_hat,epsilon))
        eta = base/(1+gamma*drift)
        theta = theta - eta*g
        Log pre/post loss, gradient norm, rate, drift, cached product
    Evaluate final parameters on held-out data

All methods run diagnostic probes, even when a baseline ignores spectral results. Fixed and activation-only methods have zero *controller* HVPs; measured wall time includes diagnostic HVPs for all methods. A post-step loss calculation is a shared diagnostic, not part of the controller.

### 5.7 Computational complexity / 计算复杂度

Let $P$ be parameters, $B$ batch, $T$ token count, $d$ model width, $m$ FF width and $L_b$ blocks. Dense attention/FF cost is approximately

$$C_f=O(BL_b(Td^2+T^2d+Tdm)).$$

A gradient or HVP has comparable order with different constants. Dense Hessian storage is $O(P^2)$; constructing columns requires $P$ HVPs. Reorthogonalized Lanczos needs $k$ HVPs, $O(k^2P)$ reorthogonalization work, $O(kP)$ basis memory and an $O(k^3)$ small eigensolve. Average added work/update:

$$\frac{kC_{HVP}+O(k^2P+k^3)}{K}+O(BTm).$$

Activation profile time and memory are $O(BTm)$ for one block. Complex128 increases constant factors. For $P=320,k=10$, float64 dense matrix storage is 819,200 bytes versus 25,600 for the basis, excluding temporaries. For hypothetical $P=10^8$, a float64 Hessian needs 80 PB decimal while 10 float32 basis vectors need 4 GB; even matrix-free basis memory matters.

### 5.8 Evaluation protocol / 评价标准

- Train/test cross-entropy and held-out classification accuracy.
- Failure: nonfinite loss/gradient or loss above $10^6$; report failure separately.
- Loss increases: post-update loss exceeds pre-update loss by $10^{-10}$.
- Peak gradient norm, cached $\eta\widehat\lambda$ (not current true curvature), HVP count, elapsed CPU time.
- Paired seed differences; mean and sample SD across seeds. Five seeds do not support strong generalization.

## 6. Experimental Setup / 实验设置

| Component | Configuration |
|---|---|
| Task | synthetic sequence classification |
| Train/test | 96/256 independent sequences per seed |
| Input | 4 tokens × 6 features, IID standard normal, fixed $0.3I_{4\times6}$ position offset |
| Label | $1[x_{0,0}+0.8x_{1,1}+0.5x_{0,2}x_{2,2}+0.3x_{3,3}>0]$ before offsets |
| Architecture | single attention head, FF width 12, 2 classes, 320 parameters |
| Activations | exact GELU and tanh |
| Initialization | Gaussian weights SD $0.5/\sqrt{\mathrm{fan\_in}}$, zero biases |
| Seeds | 0–4; data train 10000+seed, test 20000+seed, probes 30000+seed |
| Optimizer | full-batch vanilla GD, 100 updates, float64 |
| Parameters | $\eta_{\max}=2,\alpha=1.4,\gamma=3,\epsilon=10^{-12}$ |
| Budget | $k=10,K=8$, 13 probes, up to 130 HVPs |
| Main runs | 60, matched seeds and initializations |
| Budget runs | 25 additional, 5 reference runs reused |
| Environment | Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, CPU |

Held-out data are not used for rate selection; hyperparameters are illustrative, not optimized. Equal updates are not equal compute. No pretrained model, real language task or GPU experiments.

Reproduce:

    python -m pip install -r requirements.txt
    OPENBLAS_NUM_THREADS=1 python experiment.py
    OPENBLAS_NUM_THREADS=1 python analyze.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v

Optional independent autograd: install PyTorch separately and execute verify_torch.py. This file was syntax-checked only. Full per-step trace.csv regenerates; compact checkpoints and run-level records are committed.

## 7. Results / 实际运行结果

### 7.1 Numerical verification

| Test | GELU absolute error | tanh absolute error |
|---|---:|---:|
| Centered directional gradient | 1.512e-11 | 5.194e-12 |
| HVP vs centered gradient differences (L2) | 1.410e-11 | 7.865e-12 |
| HVP bilinear symmetry discrepancy | 5.204e-18 | 8.674e-19 |
| 20-step top Ritz vs dense small reference | 6.661e-16 | 2.220e-15 |

An independent diagonal indefinite example recovered largest algebraic eigenvalue 4 despite minimum -5. All 3 unit tests passed. Dense Hessian verification uses the same complex-step HVP columns; the real directional/centered-gradient checks give independent evidence.

### 7.2 Main results (completed runs only)

Accuracy mean ± sample SD in percentage points; other items are means. Failure flags and raw final losses are retained in runs.csv. Failed runs excluded from performance averages can cause survivorship bias.

| Activation | Strategy | Completed | Train CE | Test CE | Test acc (%) | Loss increases |
|---|---|---:|---:|---:|---:|---:|
| GELU | Fixed 2.0 | 4/5 | .0010 | 3.9146 | 68.85 ± 3.59 | 11.0 |
| GELU | Fixed 0.5 | 5/5 | .0664 | 1.6339 | 71.88 ± 2.42 | 0 |
| GELU | Spectral | 5/5 | .0251 | 2.2038 | 70.08 ± 2.96 | 0 |
| GELU | Activation-only | 5/5 | .0026 | 3.4214 | 69.06 ± 4.82 | 10.4 |
| GELU | Joint | 5/5 | .0307 | 2.0471 | 70.39 ± 2.85 | 0 |
| GELU | Static discount | 5/5 | .0467 | 1.7229 | 70.70 ± 2.42 | 0 |
| tanh | Fixed 2.0 | 2/5 | .0015 | 3.2461 | 69.34 ± 5.25 | 18.5 |
| tanh | Fixed 0.5 | 5/5 | .0915 | 1.7379 | 72.11 ± 3.18 | 0 |
| tanh | Spectral | 5/5 | .0480 | 1.8893 | 71.56 ± 2.80 | 0 |
| tanh | Activation-only | 5/5 | .0144 | 2.8550 | 67.73 ± 5.65 | 17.2 |
| tanh | Joint | 5/5 | .0633 | 1.6933 | 71.72 ± 2.84 | 0 |
| tanh | Static discount | 5/5 | .0809 | 1.5192 | 71.41 ± 3.69 | 0 |

![Loss and rate trajectories on seed 0](results/dynamics.svg)

![Conditional held-out accuracy](results/accuracy.svg)

Joint versus spectral-only mean test CE decreases .1567 (GELU) and .1959 (tanh); each of the 5 paired seeds per activation has lower test CE. Joint training CE is worse for all paired seeds (slower fitting). Mean accuracy differences are only +.31 and +.16 percentage points. Conservative fixed-rate accuracy is higher for both activations; static damping gives lower test CE than joint for both. Thus spectral control improves stability versus aggressive fixed-rate, but adding activation awareness has no demonstrated additional stability over spectral-only (both zero increases).

### 7.3 Gradient stability and rate

| Activation | Method | Mean peak gradient norm | Mean learning rate | Controller HVPs |
|---|---|---:|---:|---:|
| GELU | Spectral | .4644 | .6667 | 130 |
| GELU | Joint | .4644 | .6245 | 130 |
| tanh | Spectral | .4976 | .5782 | 130 |
| tanh | Joint | .4976 | .5361 | 130 |

Peak gradient norms unchanged in this summary; cached maximum product 1.4 for both since the gate resets at probes. 改善主要表现为较低的平均学习率和相对于单独谱控制的测试损失，而非峰值梯度降低。

## 8. Ablation Study / 消融实验

### 8.1 Component ablation

- Fixed 2.0: aggressive fixed rate, no controller.
- Fixed 0.5: conservative fixed control.
- Spectral-only: $\gamma=0$, same Lanczos budget.
- Activation-only: $\eta_{\max}/(1+\gamma d_t)$, no spectral control.
- Joint: both terms.
- Joint-static: spectral rate divided by constant $1+3(.1)=1.3$, not rate-matched exactly.

Activation-only has 10.4/17.2 mean loss increases for GELU/tanh; joint and spectral-only each zero. Static discount gives lower test CE than joint, challenging the claim that dynamic adaptation specifically drives improvement. A rate-matched or validation-tuned static baseline is required for stronger conclusions.

### 8.2 Budget ablation (GELU joint, 5 seeds)

| k | K | HVPs/run | Train CE | Test CE | Test acc (%) | Loss increases |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 8 | 39 | .0197 | 2.4738 | 69.69 | 1.6 |
| 5 | 8 | 65 | .0293 | 2.0879 | 70.23 | 0 |
| 10 | 8 | 130 | .0307 | 2.0471 | 70.39 | 0 |
| 20 | 8 | 260 | .0307 | 2.0471 | 70.39 | 0 |
| 10 | 4 | 250 | .0294 | 2.0879 | 70.31 | 0 |
| 10 | 16 | 70 | .0321 | 2.0073 | 70.55 | 0 |

All configurations completed (30 including 5 reused reference runs). Depth 5 halves HVPs and preserves zero observed increases; depth 3 introduces increases. Doubling depth provides virtually identical outcomes. Interval 16 uses 70 instead of 130 HVPs (46.15% fewer) without aggregate deterioration here. 小规模探索性结果，不能推广为最优预算规则。

## 9. Discussion / 实验解释与局限性

Supported: matrix-free numerical derivatives pass checks; spectral control reduces instability against deliberately aggressive fixed rates; activation drift is computable; joint versus the specific spectral baseline lowers held-out CE. HVP budget is reproducible.

Not supported: globally safe rates, stability improvement over spectral-only, unique benefit over static damping or conservative rates, superiority over all previous optimizers. Low training CE and higher test CE are consistent with overfit/overconfidence but calibration was not separately measured.

Limitations:
1. Tiny synthetic model, no LayerNorm, dropout, multihead, real language dataset or pretrained LLM.
2. Lanczos lower estimates may miss the leading eigenvalue; stale estimates and activation proxies cannot certify local descent.
3. Smooth activations only; independent PyTorch autograd still needs execution.
4. Full-batch GD differs from AdamW. With locally fixed positive preconditioner $D$, one should study $D^{1/2}HD^{1/2}$; momentum and changing preconditioners require different dynamics.
5. Five descriptive seeds, no held-out hyperparameter search, no reliable population-level uncertainty.
6. Equal updates are not equal compute. Wall time includes all diagnostic probes; failed runs handled separately.
7. Near-zero activation-reference norm, mini-batch noise, and multilayer aggregation are open issues.

Future research: real text classification and small language-model pretraining, multihead/LayerNorm and AdamW; tuned fixed/cosine/warmup, spectral-only, rate-matched static and joint baselines; repeated seeds, held-out hyperparameter selection; measure estimate error, memory, tokens/sec, validation CE, calibration and spikes. Test directly whether activation drift predicts stale spectral error rather than merely shrinking the rate.

## 10. Conclusion / 研究结论

Matrix-free spectral estimation and activation-curvature drift define an implementable research hypothesis. Numerical checks and experiments support spectral control versus aggressive fixed learning rates. Joint control lowers test CE versus the specific spectral-only baseline, but static damping and conservative fixed rates prevent claiming unique adaptive benefit. Future work should prioritize stronger rate- and compute-matched controls and realistic models.

按照用户的十项学习标准：数学定义、符号解释、逐步推导、中间计算、数学证明、ML 数值例题、NumPy 实现、可选 PyTorch 验证、实际实验及局限性。本论文另按图片完整列出 11 个学术章节；PyTorch 验证尚未执行。

## 11. References / 学术参考文献

1. Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762
2. Hendrycks, D., & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). https://arxiv.org/abs/1606.08415
3. Pearlmutter, B. A. (1994). Fast Exact Multiplication by the Hessian. Neural Computation 6(1), 147–160. https://doi.org/10.1162/neco.1994.6.1.147
4. Lanczos, C. (1950). An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators. J. Res. NBS 45(4), 255–282. https://www.cs.umd.edu/~oleary/lanczos1950.pdf
5. Yao, Z., Gholami, A., Keutzer, K., & Mahoney, M. W. (2020). PyHessian: Neural Networks Through the Lens of the Hessian. IEEE Big Data. https://doi.org/10.1109/BigData50022.2020.9378171
6. Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., & Talwalkar, A. (2021). Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability. ICLR. https://arxiv.org/abs/2103.00065
7. Martins, J. R. R. A., Sturdza, P., & Alonso, J. J. (2003). The Complex-Step Derivative Approximation. ACM TOMS 29(3), 245–262. https://doi.org/10.1145/838250.838251

**Artifacts:** experiment.py, analyze.py, verify_torch.py, test_experiment.py, requirements.txt and results/ (numerical outputs, checkpoints, plots and metadata).
