# 第一课习题集：最大似然估计（MLE）

共 12 道经典题，四个层次各 3 道。下文中的每个数字都由 [`solutions.py`](solutions.py)（Level 1–3）和 [`research.py`](research.py)（Level 4）重新计算，并由 [`test_exercises.py`](test_exercises.py) 独立验证。英文版：[problems.md](problems.md)。

| 层次 | 学习目标 | 题目 |
|---|---|---|
| Level 1 | 数学理解 | 1.1 似然不是概率 · 1.2 Poisson 与不变性 · 1.3 均匀分布：边界上的最大值 |
| Level 2 | 数学推导 | 2.1 高斯 MLE 及其偏差 · 2.2 指数分布 MLE、偏差与 Fisher 信息 · 2.3 最小二乘即高斯 MLE |
| Level 3 | 算法实现 | 3.1 牛顿法/IRLS 逻辑回归 · 3.2 高斯混合模型的 EM 算法 · 3.3 手写 digamma 求 Gamma 分布 MLE |
| Level 4 | 研究与创新 | R1 可分数据与隐式偏置 · R2 MSE 最优的方差除数 · R3 模型误设与三明治置信区间 |

请先独立作答，再展开查看答案。

---

## Level 1：数学理解

### 1.1 似然不是概率

独立抛硬币 10 次，出现 7 次正面。
(a) 写出 $L(p)$，并计算 $L(0.5)$ 与 $L(0.7)$。(b) 比值 $L(0.7)/L(0.5)$ 的含义是什么？(c) 计算 $\int_0^1 L(p)\,dp$。$L$ 是关于 $p$ 的概率密度吗？

<details><summary>答案</summary>

(a) $L(p)=p^7(1-p)^3$（系数 $\binom{10}{7}=120$ 与 $p$ 无关，可以省略）。$L(0.5)=2^{-10}\approx 9.766\times10^{-4}$，$L(0.7)=0.7^7\,0.3^3\approx 2.224\times10^{-3}$。

(b) 比值约为 $2.277$：在 $p=0.7$ 下观测到这组数据的概率，约为 $p=0.5$ 下的 2.3 倍。有意义的是似然之比，而不是似然的绝对大小。

(c) $\int_0^1 p^7(1-p)^3dp = B(8,4)=\dfrac{7!\,3!}{11!}=\dfrac1{1320}\approx 7.58\times10^{-4}\neq 1$。所以 $L$ 不是关于 $p$ 的概率密度。要把它归一化，必须引入先验，这正是从 MLE 走向贝叶斯与 MAP 估计的一步（第二课）。最大值点为 $\hat p=0.7$（已用网格搜索验证）。
</details>

### 1.2 Poisson MLE 与不变性

五个一分钟时段内收到的邮件数为 $2,3,1,4,0$，假设它们独立同分布于 Poisson($\lambda$)。
(a) 求 $\hat\lambda$。(b) 估计 $P(X=0)$，即某一分钟没有邮件的概率。

<details><summary>答案</summary>

(a) $\ell(\lambda)=\sum_i x_i\log\lambda-n\lambda-\sum_i\log x_i!$，令 $\ell'(\lambda)=\sum_i x_i/\lambda-n=0$，得 $\hat\lambda=\bar x=2$。因为 $\ell''=-\sum x_i/\lambda^2<0$，所以这是最大值点。

(b) 由不变性，$g(\lambda)=e^{-\lambda}$ 的 MLE 是 $g(\hat\lambda)=e^{-2}\approx 0.1353$。但不变性不保持无偏性：$E[e^{-\bar X}]=\exp\{n\lambda(e^{-1/n}-1)\}\neq e^{-\lambda}$。
</details>

### 1.3 Uniform(0, θ)：导数永远不为零

观测值 $0.8, 2.3, 1.7, 3.1$ 来自 Uniform$(0,\theta)$。
(a) 求 $\hat\theta$。(b) 为什么"令导数为零"在这里失效？(c) $\hat\theta$ 是无偏的吗？

<details><summary>答案</summary>

(a) $L(\theta)=\theta^{-n}\,\mathbf 1\{\theta\ge x_{(n)}\}$。当 $\theta<\max x_i$ 时似然为 0，之后严格递减，所以 $\hat\theta=x_{(n)}=3.1$。

(b) $\frac{d}{d\theta}\theta^{-n}=-n\theta^{-n-1}<0$，永远不为零。最大值落在数据所允许的参数集合的边界上，因为分布的支撑依赖于 $\theta$。这违反了渐近正态性所需的正则条件：$\hat\theta$ 以 $1/n$ 而非 $1/\sqrt n$ 的速度收敛。

(c) $P(X_{(n)}\le t)=(t/\theta)^n$，所以 $E[X_{(n)}]=\int_0^\theta t\,n t^{n-1}\theta^{-n}dt=\frac{n}{n+1}\theta$。MLE 偏小，而 $\frac{n+1}{n}x_{(n)}=3.875$ 是无偏的。蒙特卡洛模拟（$\theta=1,n=4$）：$0.8005$，理论值 $0.8$。
</details>

---

## Level 2：数学推导

### 2.1 高斯 MLE 与 $\hat\sigma^2$ 的偏差

(a) 对独立同分布的 $N(\mu,\sigma^2)$ 推导 $\hat\mu,\hat\sigma^2$。(b) 证明 $E[\hat\sigma^2]=\frac{n-1}{n}\sigma^2$。(c) 在数据 $1,3,4,8$ 上计算。

<details><summary>答案</summary>

(a) $\ell=-\frac n2\log(2\pi\sigma^2)-\frac1{2\sigma^2}\sum_i(x_i-\mu)^2$。由 $\partial_\mu\ell=\sigma^{-2}\sum_i(x_i-\mu)=0$ 得 $\hat\mu=\bar x$；由 $\partial_{\sigma^2}\ell=-\frac n{2\sigma^2}+\frac{1}{2\sigma^4}\sum_i(x_i-\mu)^2=0$ 得 $\hat\sigma^2=\frac1n\sum_i(x_i-\bar x)^2$。

(b) 加减 $\mu$：$\sum_i(x_i-\bar x)^2=\sum_i(x_i-\mu)^2-n(\bar x-\mu)^2$。取期望得 $n\sigma^2-n\cdot\frac{\sigma^2}{n}=(n-1)\sigma^2$，再除以 $n$ 即得结论。估计 $\mu$ 用掉了一个自由度。

(c) $\hat\mu=4$，$\sum(x_i-\bar x)^2=9+1+0+16=26$，$\hat\sigma^2=6.5$（无偏估计为 $26/3\approx8.667$）。蒙特卡洛模拟（$n=5,\sigma^2=4$）：$E[\hat\sigma^2]\approx3.207$，理论值 $3.2$。
</details>

### 2.2 指数分布 MLE：偏差与 Fisher 信息

对独立同分布的 $f(x)=\lambda e^{-\lambda x}$：
(a) 推导 $\hat\lambda$，并在数据 $0.5,1.5,2.0,0.2,0.8$ 上计算。(b) 证明 $E[\hat\lambda]=\frac{n}{n-1}\lambda$。(c) 计算 Fisher 信息和渐近方差。

<details><summary>答案</summary>

(a) $\ell=n\log\lambda-\lambda\sum x_i$，令 $\ell'=n/\lambda-\sum x_i=0$，得 $\hat\lambda=1/\bar x$。此处 $\bar x=1$，所以 $\hat\lambda=1$。

(b) $S=\sum X_i\sim\text{Gamma}(n,\text{rate }\lambda)$，且 $E[1/S]=\int_0^\infty s^{-1}\frac{\lambda^n s^{n-1}e^{-\lambda s}}{\Gamma(n)}ds=\frac{\lambda\,\Gamma(n-1)}{\Gamma(n)}=\frac{\lambda}{n-1}$。因此 $E[\hat\lambda]=nE[1/S]=\frac{n}{n-1}\lambda$，而 $(n-1)/S$ 是无偏的。蒙特卡洛模拟（$n=5,\lambda=2$）：$2.5002$，理论值 $2.5$。

(c) $-\partial_\lambda^2\log f=1/\lambda^2$，所以每个观测的 Fisher 信息为 $I(\lambda)=1/\lambda^2$。由渐近正态性，$\hat\lambda\approx N(\lambda,\lambda^2/n)$。这就是 Cramér–Rao 下界，第八课会展开。
</details>

### 2.3 最小二乘即高斯 MLE

模型：$y=Xw+\varepsilon$，$\varepsilon\sim N(0,\sigma^2I)$。
(a) 推导 $\hat w$ 与 $\hat\sigma^2$。(b) 用含截距的模型拟合 $x=(0,1,2,3)$，$y=(1,3,5,6)$。

<details><summary>答案</summary>

(a) $\ell=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\|y-Xw\|^2$。对任意 $\sigma^2$，关于 $w$ 最大化似然就是最小化平方误差。令 $\nabla_w=\sigma^{-2}X^\top(y-Xw)=0$，得到正规方程，所以 $\hat w=(X^\top X)^{-1}X^\top y$。残差与 $X$ 的列空间正交。然后 $\hat\sigma^2=\text{RSS}/n$，它是有偏的；$\text{RSS}/(n-p)$ 才是无偏的。

(b) $\hat w=(1.2,\,1.7)$。残差为 $(-0.2,0.1,0.4,-0.3)$，$\text{RSS}=0.30$，$\hat\sigma^2=0.075$，无偏估计为 $0.15$。损失函数的选择隐含了噪声模型：若噪声服从 Laplace 分布，得到的就是最小绝对偏差。
</details>

---

## Level 3：算法实现（NumPy 从零实现，独立验证）

### 3.1 牛顿法（IRLS）求解逻辑回归

推导逻辑回归 NLL 的梯度和 Hessian。实现牛顿法并给出标准误。用有限差分、SciPy BFGS、scikit-learn 和 PyTorch autograd 进行验证。

<details><summary>答案</summary>

记 $p=\sigma(Xw)$：$\nabla=X^\top(p-y)$，$H=X^\top SX$，$S=\text{diag}(p_i(1-p_i))$。牛顿步 $w\leftarrow w-H^{-1}\nabla$ 可以改写为加权最小二乘 $w\leftarrow(X^\top SX)^{-1}X^\top S z$，其中工作响应为 $z=Xw+S^{-1}(y-p)$。这就是"迭代重加权最小二乘"（IRLS）名称的由来。标准误为 $\hat w$ 处的 $\sqrt{\text{diag}(H^{-1})}$。

在 500 个模拟样本上（$w^*=(-0.5,2,-1)$）：$\hat w=(-0.418,\,2.061,\,-1.169)$，SE $=(0.124,\,0.199,\,0.149)$，每个真实系数都落在 2 个 SE 之内。牛顿法 **7 次迭代**收敛，与中心有限差分相比，梯度的最大误差为 $2.8\times10^{-8}$。测试确认与 BFGS、scikit-learn 的结果一致到 $10^{-4}$。PyTorch 梯度与 Hessian 测试在安装 torch 后运行。
</details>

### 3.2 两成分高斯混合模型的 EM 算法

$p(x)=\pi N(x;\mu_1,\sigma_1^2)+(1-\pi)N(x;\mu_2,\sigma_2^2)$ 的 MLE 没有闭式解。(a) 推导 EM 更新公式。(b) 证明对数似然永不下降。(c) 实现并验证。

<details><summary>答案</summary>

(a) E 步：$r_{ik}=\dfrac{\pi_kN(x_i;\mu_k,\sigma_k^2)}{\sum_j\pi_jN(x_i;\mu_j,\sigma_j^2)}$。M 步是加权 MLE，记 $N_k=\sum_i r_{ik}$：$\pi_k=N_k/n$，$\mu_k=\sum_i r_{ik}x_i/N_k$，$\sigma_k^2=\sum_i r_{ik}(x_i-\mu_k)^2/N_k$。

(b) 对成分上的任意分布 $q_i$，由 Jensen 不等式，$\ell(\theta)\ge\sum_i\sum_k q_{ik}\log\frac{p(x_i,k\mid\theta)}{q_{ik}}=:F(q,\theta)$，当 $q_i=p(k\mid x_i,\theta)$ 时取等号。E 步使下界在 $\theta_t$ 处取等，M 步使下界最大，所以 $\ell(\theta_{t+1})\ge F(q^{(t)},\theta_{t+1})\ge F(q^{(t)},\theta_t)=\ell(\theta_t)$。

(c) 从 $0.3N(-2,0.5^2)+0.7N(1.5,1)$ 中抽取 1000 个点。**20 次迭代**后：$\pi=(0.313,0.687)$，$\mu=(-2.023,1.564)$，$\sigma^2=(0.241,0.976)$，$\ell=-1788.363$。每次增量都 $\ge 0$。不动点是驻点：有限差分梯度小于 $10^{-3}$（安装 PyTorch 后，autograd 梯度同样如此）。其对数似然与 scikit-learn 的 `GaussianMixture` 相差不到 $10^{-3}$。
</details>

### 3.3 手写 digamma 求 Gamma 分布 MLE

对 Gamma(形状 $\alpha$，速率 $\beta$)，得分方程中出现 $\psi=\Gamma'/\Gamma$。推导关于 $\alpha$ 的一维方程，从零实现 $\psi,\psi'$，并用牛顿法求解。

<details><summary>答案</summary>

$\ell=n\alpha\log\beta-n\log\Gamma(\alpha)+(\alpha-1)\sum\log x_i-\beta\sum x_i$。令 $\partial_\beta\ell=0$ 得 $\beta=\alpha/\bar x$。代入（剖面化）后令 $\partial_\alpha\ell=0$，得

$$\log\alpha-\psi(\alpha)=s:=\log\bar x-\overline{\log x}\quad(\text{由 Jensen 不等式，}s>0)。$$

牛顿法：$\alpha\leftarrow\alpha-\dfrac{\log\alpha-\psi(\alpha)-s}{1/\alpha-\psi'(\alpha)}$，初值取 Minka 近似 $\alpha_0=\frac{3-s+\sqrt{(s-3)^2+24s}}{12s}$。

$\psi$ 与 $\psi'$ 的实现方式：先用递推 $\psi(x)=\psi(x+1)-1/x$、$\psi'(x)=\psi'(x+1)+1/x^2$ 把自变量移到 6 以上，再用渐近级数展开。与 SciPy 相比，$\psi$ 的最大误差为 $9\times10^{-12}$，$\psi'$ 为 $2\times10^{-10}$。在 2000 个样本上（$(\alpha,\beta)=(2.5,1.5)$）：$\hat\alpha=2.567$，$\hat\beta=1.512$，仅需 **4 次牛顿迭代**，与 `scipy.stats.gamma.fit` 一致到小数点后四位。
</details>

---

## Level 4：研究与创新

每个研究都遵循"问题 → 假设 → 推导 → 实验 → 消融 → 局限"的流程，均使用 5 个随机种子。原始数据见 CSV 文件，汇总结果见 [`results_level_4.json`](results_level_4.json)。

### R1 可分数据：MLE 不存在，但梯度下降具有隐式偏置（论文复现）

**问题。** 若两类数据线性可分，逻辑回归的"MLE"会得到什么？

**推导。** 若对所有 $i$ 都有 $y_i w^\top x_i>0$，则当 $c\to\infty$ 时 $\text{NLL}(cw)=\sum_i\log(1+e^{-c\,y_iw^\top x_i})\to0$。下确界 0 永远取不到，所以不存在有限的 MLE。

**假设**（Soudry et al., *JMLR* 2018）。梯度下降仍然在方向上收敛：$w_t=\hat w\log t+O(\log\log t)$，其中 $\hat w$ 是硬间隔 SVM 的解。因此 $\|w_t\|$ 以 $\|\hat w\|\log t$ 的速度增长，而 $1-\cos(w_t,\hat w)\to0$ 的速度很慢。

**实验。** 二维可分数据，$n=60$，无截距，步长 1，共 $2\times10^5$ 步。$\hat w$ 由 SLSQP 求解 SVM 二次规划得到。

| L2 惩罚 λ | 最终 ‖w‖ | t≈10³ 时 1 − cos(w, ŵ) | t = 2·10⁵ 时 |
|---|---:|---:|---:|
| 0（纯 MLE） | 21.19（仍在增长） | 2.4·10⁻⁴ | **4.9·10⁻⁵** |
| 10⁻⁴ | 9.74 | 2.5·10⁻⁴ | 1.7·10⁻⁴ |
| 10⁻³ | 5.77 | 3.4·10⁻⁴ | 3.4·10⁻⁴ |
| 10⁻² | 3.07 | 5.3·10⁻⁴ | 5.3·10⁻⁴ |

λ = 0 时，最后一个数量级内 $\|w_t\|$ 对 $\log t$ 的斜率为 $2.70\pm0.18$，理论预测为 $\|\hat w\|=2.96$。剩余约 9% 的差距与缓慢消失的 $\log\log t$ 项相符，但并不能证明这一点。消融实验表明，任何 L2 惩罚都能恢复有限最优解（即 MAP 修正，第二课）；惩罚越弱，方向越接近最大间隔，与 Rosset、Zhu & Hastie（2004）一致。

![R1](r1_implicit_bias.svg)

**局限。** 仅二维、间隔较宽、步长固定。$d\gg n$ 的情形、Adam 等自适应优化器（已知其隐式偏置不同）以及深度线性网络，都有待检验。

### R2 哪个除数能使方差估计的 MSE 最小？

**问题。** MLE 用 $n$ 去除 $SS=\sum(x_i-\bar x)^2$，无偏估计用 $n-1$。哪个除数 $D$ 能最小化 $E[(SS/D-\sigma^2)^2]$？答案是否依赖于数据分布？

**推导。** $\text{MSE}(D)=E[SS^2]/D^2-2\sigma^2E[SS]/D+\sigma^4$ 在 $D^*=E[SS^2]/(\sigma^2E[SS])$ 处取得最小值。利用 $E[SS]=(n-1)\sigma^2$ 及经典恒等式 $\operatorname{Var}(s^2)=\sigma^4\left(\frac{\kappa}{n}-\frac{n-3}{n(n-1)}\right)$（$\kappa=\mu_4/\sigma^4$ 为峰度），得

$$D^*=\frac{n^2-2n+3+(n-1)\kappa}{n},\qquad D^*-n=\frac{(n-1)(\kappa-2)+1}{n}。$$

高斯数据（$\kappa=3$）时 $D^*=n+1$，即教科书结论。当 $\kappa=2-\frac1{n-1}$ 时，MLE 的除数 $n$ 恰好是 MSE 最优的，这与均匀分布的 $\kappa=1.8$ 很接近。重尾分布会把最优除数推到远高于 $n+1$。

**实验。** 四种分布 × $n\in\{5,10,30\}$，每个种子 $4\times10^5$ 次模拟：

| 分布 (κ) | n | D* 理论 | D* 蒙特卡洛 | n−1 时 MSE | n 时 MSE (MLE) | n+1 时 MSE | D* 时 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 均匀 (1.8) | 10 | 9.92 | 9.918 | 0.102 | **0.0927** | 0.101 | 0.0926 |
| 高斯 (3) | 10 | 11.00 | 10.993 | 0.222 | 0.190 | **0.182** | 0.182 |
| t₁₀ (4) | 10 | 11.90 | 11.890 | 0.321 | 0.270 | 0.248 | **0.243** |
| Laplace (6) | 10 | 13.70 | 13.683 | 0.521 | 0.432 | 0.382 | **0.343** |
| Laplace (6) | 5 | 8.40 | 8.393 | 1.098 | 0.743 | 0.599 | **0.524** |

全部 12 种设置（见 [`r2_variance_divisor.csv`](r2_variance_divisor.csv)）与理论的差距都在 1.2 个种子间标准差之内。无偏估计（$n-1$）在每种设置下的 MSE 都是最差的。

![R2](r2_variance_divisor.svg)

**局限与下一步。** 该公式直接由经典矩结果推出，属于推导练习，并非新定理。$D^*$ 依赖未知的 $\kappa$。在小样本下用插入估计 $\hat\kappa$ 是否仍能降低 MSE，是一个开放且可检验的假设。

### R3 模型误设下的 MLE：逆 Fisher 区间 vs. 三明治区间

**问题。** 若模型设定错误，MLE 估计的是什么？它的标准误还有效吗？

**推导。** 用 Exponential($\lambda$) 去拟合实际来自 Gamma(形状 $k$，速率 1) 的数据。$\hat\lambda=1/\bar x\to\lambda^*=1/E[X]=1/k$，即 KL 意义下最接近的指数分布（第一课 §2.5）。基于模型的方差为 $I(\lambda)^{-1}/n=\lambda^2/n$。真实的渐近方差是三明治形式 $A^{-1}BA^{-1}/n$，其中 $A=E[-\ell'']=1/\lambda^2$，$B=\operatorname{Var}(\ell')=\operatorname{Var}(X)$，于是为 $\lambda^4\operatorname{Var}(X)/n$。由于 $\operatorname{CV}^2=1/k$，朴素 95% 区间的渐近覆盖率为 $2\Phi(1.96\sqrt k)-1$。**预测：** $k=0.5$ 时为 0.834，$k=1$ 时为 0.95，$k=2$ 时为 0.994。

**实验。** 20,000 次重复 × 5 个种子：

| k | n | 逆 Fisher 覆盖率 | 三明治覆盖率 | 理论值（朴素，n→∞） |
|---:|---:|---:|---:|---:|
| 0.5 | 20 | 0.846 | 0.922 | 0.834 |
| 0.5 | 1000 | **0.835** | **0.950** | 0.834 |
| 1（模型正确） | 20 | **0.952** | 0.926 | 0.950 |
| 1（模型正确） | 1000 | 0.950 | 0.949 | 0.950 |
| 2 | 1000 | 0.995 | 0.950 | 0.994 |
| 4 | 1000 | 0.9999 | 0.950 | 0.9999 |

预测得到证实：数据过度离散（$k<1$）时，基于模型的区间太窄；离散不足时又太宽。随着 $n$ 增大，三明治区间是稳健的。**负面结果：** 在 $n=20$ 时，即使模型正确，三明治区间也覆盖不足（约 0.92–0.93）。稳健性是以小样本精度为代价的。

![R3](r3_misspecification.svg)

**下一步。** 在小样本下与 bootstrap 百分位区间和 BCa 区间（第七课）进行比较。

---

### 参考文献
- Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Phil. Trans. R. Soc. A*.
- Dempster, Laird & Rubin (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS-B*.
- Minka, T. (2002). Estimating a Gamma distribution. Technical note.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*.
- Rosset, Zhu & Hastie (2004). Margin maximizing loss functions. *NeurIPS*.
- Soudry, Hoffer, Nacson, Gunasekar & Srebro (2018). The implicit bias of gradient descent on separable data. *JMLR*.
