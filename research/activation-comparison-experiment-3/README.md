# Experiment 3 — Activation Smoothness, Gradient Propagation and Hessian Geometry
# 实验三：激活函数平滑性、梯度传播与 Hessian 几何

**Research question:** How do Sigmoid, ReLU and Softplus alter local derivatives, deep gradient transport and parameter-space curvature under matched training conditions?

**研究问题：** 在配对实验条件下，Sigmoid、ReLU 和 Softplus 如何影响局部导数、深层梯度传播与参数空间曲率？

This is a reproducible research-training study, not a claim of a novel state-of-the-art learning algorithm. 实验为可复现科研训练，不宣称提出最先进的新算法。

## 1. Abstract | 研究摘要

We compare three activation functions analytically and empirically. We derive first- and second-order derivatives, prove scalar derivative bounds and the ReLU nondifferentiability at zero, and analyze backpropagation through depth. We implement stable scalar functions, manual NumPy gradient and Hessian-vector products (HVPs), and independent central-difference checks. The training factorial crosses 3 activations, 2 depths, 2 initialization gains, 2 hidden biases, 5 paired seeds and 2 tasks (240 training runs). All runs completed 100 full-batch SGD updates. A separate four-example, 13-parameter model allows an exact numerical Hessian spectrum at initialization and after 20 updates. The experiments suggest that smoothness alone does not prevent vanishing gradients; gradient transport depends jointly on the activation derivative, weights, preactivation distribution and architecture. The ReLU loss may have nonzero and indefinite parameter Hessian even within a fixed activation region.

本文从解析与实验两个方向比较三种激活函数。推导一阶与二阶导数、证明导数界与 ReLU 零点不可微性质，并通过链式法则分析梯度传播。采用 NumPy 手工实现稳定函数、梯度与 HVP，以中心差分独立验证。训练实验交叉比较三种激活、两个深度、两个初始化增益、两个隐藏层偏置、五组配对种子和两个任务，共 240 次运行，全部完成 100 步更新。另用 13 参数的小模型计算完整 Hessian 特征值。结果表明，光滑性并不能保证深层梯度正常传播；梯度还取决于权重和预激活分布。ReLU 在固定激活区域内的参数 Hessian 也可能非零且不定。

## 2. Introduction | 研究背景与问题

Gradient descent updates neural parameters through derivatives of the training objective. Activations shape the Jacobian factors repeated along deep computational paths, and their second derivatives enter the differentiation of those factors. Sigmoid saturates at both tails, ReLU is piecewise linear with a kink, and Softplus is a smooth approximation to ReLU. The goal is to isolate these mathematical properties from training confounders rather than assume one function is universally best.

梯度下降依赖损失关于参数的导数。激活函数决定每层 Jacobian 的部分因子，其二阶导数影响这些因子的变化。研究假设如下：

- H1: Under unit-weight scalar chains, Sigmoid contracts gradients by at least a factor of four per layer; Softplus may contract or nearly preserve a gradient according to the input. 单位权重时，Sigmoid 每层梯度因子至多 0.25，Softplus 的传播依赖输入。
- H2: Greater depth and negative hidden bias can suppress gradient transport, but initialization gain interacts with the activation. 深度与负偏置可能削弱梯度，初始化增益存在交互效应。
- H3: Softplus gives continuous scalar curvature, whereas ReLU kink-crossing finite differences need not converge to a classical second derivative. Softplus 曲率连续；跨越 ReLU 零点的差分不必收敛。
- H4: Activation curvature alone does not determine the parameter Hessian or its definiteness. 激活函数的二阶导数不足以单独决定参数 Hessian 的正定性。

## 3. Related work | 相关研究

Glorot and Bengio (2010) investigated saturation and the propagation of activations and gradients across deep layers [1]. Nair and Hinton (2010) studied rectified units [2]; He et al. (2015) developed rectifier-aware initialization [3]. Dugas et al. (2000) considered smooth constrained neural function classes [4]. Pearlmutter (1994) showed that a Hessian-vector product can be computed by differentiating the gradient along a vector without storing the full Hessian [5]. The current experiment is a small controlled investigation connecting these ideas, not a reproduction of the original papers' datasets or findings.

相关研究分别讨论了深层网络饱和、整流激活与初始化、光滑函数结构和高效 HVP。本研究对其数学机制进行小规模控制验证，不声称复现原论文的完整实验。

## 4. Mathematical foundation | 数学基础

### 4.1 Definition, symbols and differentiation | 定义、符号与求导

Let $z=w^Tx+b$ be a preactivation, $x,w\in\mathbb R^d$, $b\in\mathbb R$, and $a=f(z)$ the hidden output. A prime denotes differentiation with respect to scalar $z$, not a parameter vector.

令 $z$ 表示预激活，$x$ 为输入，$w$ 为权重，$b$ 为偏置，$f$ 为激活函数。撇号表示对标量 $z$ 求导。

**Sigmoid.**

$$
s(z)=(1+e^{-z})^{-1}.
$$

Apply the power and chain rules:

$$
s'(z)=-(1+e^{-z})^{-2}(-e^{-z})=\frac{e^{-z}}{(1+e^{-z})^2}=s(1-s).
$$

Using the product rule:

$$
s''(z)=s'(1-s)-ss'=s(1-s)(1-2s).
$$

Since $0<s<1$, completing the square gives

$$
s'(z)=\tfrac14-(s-\tfrac12)^2\le \tfrac14.
$$

Equality requires $s=1/2$, hence $z=0$. Both tails tend to zero slope. The greatest absolute second derivative is $1/(6\sqrt3)$: writing $q(s)=s-3s^2+2s^3$, its interior extrema solve $1-6s+6s^2=0$, i.e. $s=(3\pm\sqrt3)/6$. Substitution gives $q=\mp1/(6\sqrt3)$, while the end values vanish.

Sigmoid 一阶导数最大为 0.25，二阶导数绝对值最大为 $1/(6\sqrt3)$。因此其梯度在两端饱和。

**ReLU.**

$$
r(z)=\max(0,z),\qquad r'(z)=\begin{cases}0&z<0\\1&z>0.\end{cases}
$$

At the origin:

$$
\lim_{h\to0^-}\frac{r(h)-r(0)}h=0,\qquad
\lim_{h\to0^+}\frac{r(h)-r(0)}h=1.
$$

The limits disagree, so $r'(0)$ does not exist classically. Its convex subdifferential there is $[0,1]$; the implementation uses 0 as a convention, not as a classical derivative. For $z\ne0$, $r''(z)=0$. ReLU is continuous and 1-Lipschitz, but its derivative is discontinuous.

零点左右导不等，经典一阶导不存在；实现中选择子梯度 0。注意：不能声称 ReLU 在零点的二阶导数等于零。

**Softplus.**

$$
p(z)=\log(1+e^z),\quad
p'(z)=\frac{e^z}{1+e^z}=s(z),\quad
p''(z)=s(z)(1-s(z)).
$$

Thus $0<p'<1$, with supremum 1 not attained at finite $z$, and $0<p''\le1/4$. All orders of derivatives exist continuously. Moreover

$$
p(z)-r(z)=\log(1+e^{-|z|})\in(0,\log 2].
$$

For $z\ge0$, factor $e^z$ out of $1+e^z$; for $z<0$, $r(z)=0$. This proves the bound in both branches. By the mean-value theorem the derivative of Softplus is globally 1/4-Lipschitz, and its second derivative is globally $1/(6\sqrt3)$-Lipschitz because $p'''=s''$. These are scalar bounds, not network-loss Hessian Lipschitz constants.

Softplus 一阶导为 Sigmoid，二阶导为 Sigmoid 的一阶导，因此具有连续且有界的曲率。与 ReLU 的差不超过 $\log2$。这里的 Lipschitz 常数仅针对标量函数，并不能直接推广为神经网络损失 Hessian 的 Lipschitz 常数。

| Property 性质 | Sigmoid | ReLU | Softplus |
|---|---|---|---|
| Continuous 连续 | Yes | Yes | Yes |
| Everywhere differentiable 处处可微 | Yes | No | Yes |
| Smooth $C^\infty$ | Yes | No | Yes |
| First-derivative maximum / supremum | max 0.25 | max 1 off kink | sup 1 |
| Gradient saturation 梯度饱和 | Both tails | Exactly zero for negative inputs | Negative tail |
| Scalar second derivative | $s(1-s)(1-2s)$ | 0 off kink | $s(1-s)$ |
| Classical Hessian analysis | Smooth compositions | Within fixed masks; kink caution | Smooth compositions |

![Activation and derivatives](results/activation.svg)

### 4.2 Deep chain rule | 深层链式法则

Use column-vector notation for one sample: $a_0=x$, $z_l=W_la_{l-1}+b_l$, $a_l=f(z_l)$ and $D_l=\operatorname{diag}(f'(z_l))$. Then

$$
\frac{\partial a_l}{\partial a_{l-1}}=D_lW_l,\qquad
J=\frac{\partial a_L}{\partial x}=D_LW_L\cdots D_1W_1.
$$

Submultiplicativity implies

$$
\|J\|_2\le\prod_{l=1}^L\|D_l\|_2\|W_l\|_2.
$$

For Sigmoid this is at most $4^{-L}\prod_l\|W_l\|_2$. For ReLU or Softplus the activation factors are at most 1 away from kinks, but weight factors may still contract or expand gradients. A small-slope threshold alone is not a complete vanishing-gradient diagnostic: a product of moderate slopes can be tiny.

在多层网络中，即使每层导数都不接近零，只要乘积小于 1，也可能随深度指数下降。权重谱范数会进一步改变梯度。

### 4.3 Logistic loss and parameter Hessian | Logistic 损失与参数 Hessian

For output logit $u(\theta)$ and binary target $y$, use

$$
\ell(u,y)=\log(1+e^u)-yu,\quad
\ell_u=s(u)-y,\quad \ell_{uu}=s(u)(1-s(u)).
$$

Differentiating $\nabla_\theta\ell=(s(u)-y)\nabla_\theta u$ with the product rule gives

$$
H_\theta=\underbrace{s(u)(1-s(u))\nabla u\nabla u^T}_{\text{positive semidefinite GGN term}}
+\underbrace{(s(u)-y)\nabla^2u}_{\text{model-curvature term}}.
$$

For a dataset the Hessian is the mean of these sample Hessians. A smooth activation is not sufficient for convex loss in all parameters; even ReLU with fixed masks yields a multilinear logit when several layers are trainable, giving mixed partial derivatives. Only an affine logit in the parameters being differentiated implies the model-curvature term is zero. PSD of the first term follows from $v^Tgg^Tv=(g^Tv)^2\ge0$.

即使激活函数的二阶导数为零，网络的参数混合偏导也可能非零。经典 Hessian 的存在与正定性是不同问题。

### 4.4 Worked machine-learning examples | 三个机器学习计算例题

**Example A — neuron forward pass and backpropagation.** Take $x=(1,2)^T$, $w=(0.5,-0.25)^T$, $b=1$, so $z=0.5-0.5+1=1$. With $L=\tfrac12(f(z)-0.8)^2$,

$$
\frac{\partial L}{\partial z}=(f(z)-0.8)f'(z),\quad
\nabla_wL=(f(z)-0.8)f'(z)x.
$$

| Activation | $f(1)$ | $f'(1)$ | $\partial L/\partial z$ | $\nabla_w L$ |
|---|---:|---:|---:|---|
| Sigmoid | 0.731059 | 0.196612 | -0.013555 | (-0.013555, -0.027110) |
| ReLU | 1 | 1 | 0.2 | (0.2, 0.4) |
| Softplus | 1.313262 | 0.731059 | 0.375225 | (0.375225, 0.750449) |

Example: for Sigmoid, $(0.731059-0.8)\times0.196612\approx-0.013555$; multiply by each input. With $\eta=0.1$, $w_1$ becomes approximately $0.5013555$. 梯度由残差、激活导数及输入共同决定。

**Example B — depth.** Force every scalar preactivation to $z_*=2$ and every weight to 1 by putting $b_1=z_*-x$ at a fixed evaluation input and $b_l=z_*-f(z_*)$ for $l>1$. Biases are held fixed during differentiation. For 8 layers,

$$
\frac{da_8}{dx}=(f'(2))^8.
$$

Sigmoid: $s(2)=0.880797$, $s'(2)=0.104994$, product $\approx1.48\times10^{-8}$. ReLU: $r'(2)=1$, product 1. Softplus: $p'(2)=0.880797$, product $\approx0.362$. The biases differ by activation to hold preactivations constant; this is a mechanism probe, not a matched-training initialization.

在 8 层单位权重控制链中，Sigmoid 梯度约为千万分之一甚至更小，ReLU 正区域保留梯度，Softplus 处于两者之间。

**Example C — exact parameter curvature.** Let $u=f(w)$, $y=0$, $w=1$, so $L=\log(1+e^{f(w)})$. Define $q=s(f(w))$:

$$
L'=qf'(w),\qquad L''=q(1-q)(f'(w))^2+qf''(w).
$$

For Softplus, $f(1)=1.313262$, $q=s(1.313262)\approx0.788058$, $f'=0.731059$, $f''=0.196612$:

$$
L''\approx0.788058(1-0.788058)(0.731059)^2
+0.788058(0.196612)\approx0.2442.
$$

For ReLU at $w=1$, $L''=s(1)(1-s(1))=0.196612$ even though $r''(1)=0$. It is the outer loss that contributes curvature. At $w=0$, the left and right derivatives of this ReLU loss are 0 and 0.5, so a classical Hessian does not exist there.

## 5. Methodology | 研究方法（详细推导与计算）

### 5.1 Stage 1 — stable activation and scalar derivative experiment | 稳定计算与标量导数

For each function we first calculate on the same fixed float64 grid including $z=\pm1000$. Direct evaluation $e^{1000}$ overflows, so define $t=e^{-|z|}$. For $z\ge0$, $s=1/(1+t)$; otherwise $s=t/(1+t)$. Both branches use $0\le t\le1$. Compute $s'=t/(1+t)^2$ directly rather than multiplying a probability rounded to one by its complement. Implement Softplus as NumPy `logaddexp(0,z)`; mathematically equivalent to $\max(0,z)+\log(1+e^{-|z|})$. At extreme negative values float64 underflow can still give a zero numeric derivative; that is not an exact real-arithmetic zero.

具体计算：当 $z=20$ 时，$t=e^{-20}=2.0611536\times10^{-9}$，$s'=t/(1+t)^2\approx2.0611536\times10^{-9}$；当 $z=1000$，Softplus 稳定值为约 1000，不会指数上溢。记录每个输入的函数值、一阶导数、二阶导数；ReLU 零点二阶导列留空。

### 5.2 Stage 2 — independent finite differences | 独立数值差分

Use the Taylor expansions $f(z\pm h)=f(z)\pm hf'(z)+h^2f''(z)/2+O(h^3)$ for smooth functions, subtract and divide by $2h$:

$$
\widehat f'(z)=\frac{f(z+h)-f(z-h)}{2h}=f'(z)+O(h^2).
$$

Apply the same formula to $f'$ for $\widehat f''$, assuming sufficient smoothness. For $h=10^{-5}$, verify on six nonzero points $(-3,-1,-0.2,0.2,1,3)$. For ReLU the intervals must remain within one side of zero. For the neural gradient, independently compare the directional loss difference with $g^Tv$ for a unit random vector $v$. Acceptance: scalar errors under $10^{-8}$, directional gradient error under $10^{-8}$, HVP error under $10^{-7}$.

例如 $z=1$ 的 ReLU，$[r(1+h)-r(1-h)]/(2h)=2h/(2h)=1$。若 $z=0$，差分得到 0.5，但是左右导不相等，不能把 0.5 解释为经典导数。参数空间验证通过损失差分，而不重复使用反向传播公式。

### 5.3 Stage 3 — isolate repeated gradient transport | 隔离梯度乘积机制

Use the controlled scalar construction of Example B with $z_*\in\{-2,0,2\}$ and depths $1,2,4,8,16,32$. The chain rule makes the result $f'(z_*)^L$. For Sigmoid at zero and $L=8$, $0.25^8=1/65536\approx1.52588\times10^{-5}$; Softplus at zero gives $0.5^8=0.00390625$. ReLU at zero is explicitly flagged as a subgradient convention rather than a classical derivative. For negative $z_*$ its chain has a zero factor.

先控制各层预激活相同，再改变深度。这样可排除随机权重与预激活分布混杂，直接测量导数的乘积。此结果只代表单位权重控制链，不代表实际 MLP 性能。

### 5.4 Stage 4 — paired data and initialization | 配对数据与初始化

Generate each synthetic example $x\sim\mathcal N(0,I_8)$, independent $\epsilon\sim\mathcal N(0,1)$ and $y=\mathbf 1\{x_1x_2+0.7x_3-0.5x_4+0.3\epsilon>0\}$. Example: if $(x_1,x_2,x_3,x_4,\epsilon)=(1,2,-1,0.4,0)$, the score is $2-0.7-0.2=1.1$ and $y=1$. For real data, use scikit-learn's bundled 8×8 digits, classes 3 and 8, mapped to 0 and 1. Each seed produces a stratified 256/128 synthetic split or 267/90 digits split. Fit each feature's mean and standard deviation using the training split only. Zero-variance columns use scale 1.

Use matched random normal draws across activations and gains at a fixed depth and seed. In the code, row-batch weight matrices have shape $d_{l-1}\times d_l$, so

$$
W_l=\gamma U_l/\sqrt{d_{l-1}},\quad U_{l,ij}\sim N(0,1),
$$

hidden $\gamma\in\{1,\sqrt2\}$, hidden bias $b\in\{0,-2\}$. Output weights keep gain 1 and output bias 0. For a 24-input hidden layer and $U_{ij}=0.5$, gain 1 gives $0.5/\sqrt{24}=0.102062$, gain $\sqrt2$ gives $0.144338$. The factors are deliberately shared across activations; the higher gain is rectifier-inspired rather than an individually optimized initialization for every activation.

数据和随机权重在同一配对条件下保持一致；仅激活、深度、增益和偏置依实验设计变化。标准化仅使用训练集统计量，避免数据泄漏。

### 5.5 Stage 5 — manual forward and backward passes | 前向传播与反向传播（逐步计算）

For a batch of $n$ rows, define $A_0=X$, $Z_l=A_{l-1}W_l+\mathbf1 b_l^T$, $A_l=f(Z_l)$ for $l=1,\ldots,L$, and output $U=A_L W_{L+1}+\mathbf1 b_{L+1}^T$. Dimensions: $A_l,Z_l\in\mathbb R^{n\times m_l}$, $W_l\in\mathbb R^{m_{l-1}\times m_l}$, $U,Y\in\mathbb R^{n\times1}$. Stable per-example BCE is $\log(1+e^{-u})$ for $y=1$ and $\log(1+e^u)$ for $y=0$; compute with logaddexp. The mean loss is $n^{-1}\sum_i\ell_i$.

**Step 1**: Compute output error $\Delta_{L+1}=(s(U)-Y)/n$; use the stable signed derivative $-s(-U)$ when $Y=1$.

**Step 2**: Backpropagate by the matrix-chain rule:

$$
\Delta_l=(\Delta_{l+1}W_{l+1}^T)\odot f'(Z_l).
$$

**Step 3**: The parameter gradient follows from $dZ_l=A_{l-1}dW_l+\mathbf1 db_l^T$ (holding incoming activations fixed in this local derivative):

$$
\nabla_{W_l}L=A_{l-1}^T\Delta_l,\qquad
\nabla_{b_l}L=\Delta_l^T\mathbf1.
$$

**Step 4**: Simultaneously apply all SGD updates $W_l\leftarrow W_l-0.1\nabla_{W_l}L$, $b_l\leftarrow b_l-0.1\nabla_{b_l}L$.

For one sample with $y=1$, one hidden neuron with ReLU, hidden input $x=2$, weight $w=0.5$, bias 0, output weight $v=0.4$, bias 0, then $z=1$, $a=1$, $u=0.4$, probability $s(u)=0.598688$, loss $\log(1+e^{-0.4})=0.513015$. Thus $\Delta_{out}=-0.401312$, output weight gradient $a\Delta_{out}=-0.401312$, hidden error $\Delta_h=(-0.401312)(0.4)(1)=-0.160525$, hidden weight gradient $2(-0.160525)=-0.321050$. New weights are $v=0.4401312$, $w=0.532105$ (calculated from the same pre-update parameters).

每一步由可见的中间变量得到：先计算预激活与概率，再求输出误差，乘以下一层权重与当前激活导数，最后用输入乘误差得到权重梯度。更新必须同时使用更新前的权重。

### 5.6 Stage 6 — exact matrix-free Hessian-vector products | 无矩阵 HVP 推导

Let $\mathcal R_v F(\theta)=\left.\frac d{dt}F(\theta+tv)\right|_{t=0}$ and denote directional values by a dot. Then $H v=\mathcal R_v\nabla L$. Write $v$ as pairs $(V_l,c_l)$ with the same dimensions as the parameters. Directionally differentiate forward propagation:

$$
\dot A_0=0,\quad \dot Z_l=\dot A_{l-1}W_l+A_{l-1}V_l+\mathbf1 c_l^T,\quad
\dot A_l=f'(Z_l)\odot\dot Z_l.
$$

For the linear output use $\dot U=\dot A_LW_{L+1}+A_LV_{L+1}+\mathbf1c_{L+1}^T$. Differentiate the output error:

$$
\dot\Delta_{L+1}=s(U)(1-s(U))\odot\dot U/n.
$$

Write $B_l=\Delta_{l+1}W_{l+1}^T$. By the product rule,

$$
\dot B_l=\dot\Delta_{l+1}W_{l+1}^T+\Delta_{l+1}V_{l+1}^T,
$$

$$
\dot\Delta_l=\dot B_l\odot f'(Z_l)+B_l\odot f''(Z_l)\odot\dot Z_l.
$$

Finally the HVP block is

$$
(Hv)_{W_l}=\dot A_{l-1}^T\Delta_l+A_{l-1}^T\dot\Delta_l,\quad
(Hv)_{b_l}=\dot\Delta_l^T\mathbf1.
$$

For the scalar example C with $v=2$, $Hv=2L''$. For a linear logistic model with $x=(1,2)^T$, $w=0$, $y=1$, $H=0.25xx^T=\begin{bmatrix}0.25&0.5\\0.5&1\end{bmatrix}$ and $v=(2,-1)^T$, $x^Tv=0$, hence $Hv=0$. This explicit example illustrates the parameter-direction dependence.

每个方向传播量都是普通前向、反向传播公式的方向导数，而不必存储 $P\times P$ 矩阵。对于 ReLU 仅在固定激活掩码区域使用 $f''=0$；不能将该公式解释为跨越不可微边界的经典导数。

### 5.7 Stage 7 — validate and measure Hessian spectrum | Hessian 谱验证

Use four fixed two-dimensional samples, a three-unit hidden layer, a scalar logit and seed-specific initialization. Train at most 20 SGD steps. Parameter count $(2\times3+3)+(3\times1+1)=13$. Form the small full Hessian column by column with $He_j$, where $e_j$ is the coordinate unit vector. Check

$$
\widehat H_{:j}=\frac{g(\theta+he_j)-g(\theta-he_j)}{2h},\qquad h=10^{-5}.
$$

Record maximum absolute element error and asymmetry, then use symmetric eigendecomposition on $(H+H^T)/2$. Eigenvalues below $-10^{-8}$ are counted as negative. For ReLU report the smallest absolute preactivation, allowing interpretation of whether the tested point is near a kink. In this four-sample, one-layer model the coordinate perturbation in each hidden preactivation is bounded by $h\max(1,|x_{ij}|)\le1.1h$; the smallest observed ReLU margin exceeded this bound.

例如对称 Hessian $H=\begin{bmatrix}2&1\\1&2\end{bmatrix}$，$\det(H-\lambda I)=(2-\lambda)^2-1=0$，故特征值为 1、3。本实验用同样的数学定义数值求解 13 个特征值，记录最小、最大值。

### 5.8 Stage 8 — explicitly cross the ReLU kink | ReLU 不可微点专项实验

Set $u=f(t)$ and $y=0$, so $g(t)=dL/dt=s(f(t))f'(t)$. Compare $[g(h)-g(-h)]/(2h)$ for $h=10^{-1},\ldots,10^{-5}$. For ReLU: when $h>0$, $g(h)=s(h)$ and $g(-h)=0$; therefore the quotient is $s(h)/(2h)\sim1/(4h)$ and diverges. For Softplus: $g(0)=s(\log2)/2=1/3$ and

$$
L''(0)=\frac23\frac13\left(\frac12\right)^2+\frac23\frac14=\frac29.
$$

At $h=10^{-5}$ the predicted ReLU quotient is near 25,000, whereas Softplus converges to 0.222222. 这说明零点附近的差分商变大不等于存在巨大的经典 Hessian；ReLU 的经典 Hessian 在该点不存在。

### 5.9 Stage 9 — checkpoints, metrics and paired ablations | 检查点、指标与消融

Train each condition 100 full-batch SGD steps without momentum, weight decay, batch normalization, clipping, early stopping or hyperparameter tuning. At steps 0, 10, 50 and 100 measure train/test BCE and accuracy $n^{-1}\sum\mathbf1\{\mathbf1[u_i\ge0]=y_i\}$; first and last hidden weight gradient Frobenius norms $\|G\|_F=(\sum G_{ij}^2)^{1/2}$; ratio (undefined if denominator is zero); fraction of slopes below 0.01; fraction exactly zero; batch-inactive unit fraction (all examples have numeric slope zero); and preactivation RMS. Fractions are averaged over equal-width hidden layers. A batch-inactive unit is not necessarily permanently dead.

For example, if 5 of 24 hidden neurons are zero-slope for all training samples, the layer's inactive share is $5/24=0.2083$. For $G=\begin{bmatrix}3&0\\0&4\end{bmatrix}$, $\|G\|_F=5$. The final accuracy mean and sample SD across five seeds are

$$
\bar a=\frac1S\sum_{s=1}^{S}a_s,\qquad
s_a=\sqrt{\frac1{S-1}\sum_{s=1}^{S}(a_s-\bar a)^2}.
$$

When comparing activations A and B, take the per-seed difference $d_s=a_{A,s}-a_{B,s}$ before averaging and computing variability. All failed seeds would remain in the completion denominator, and absent performance results would not be imputed. Accuracy SD quantifies variation across these five seeds; it is not a confidence interval for a population or proof of statistical significance.

固定种子配对后，改变一个因素并比较结果：深度、增益、偏置或激活。比较均值与样本标准差，同时记录实际完成率，避免剔除失败试验造成选择偏差。

### 5.10 Stage 10 — reproducibility and complexity | 可复现性与复杂度

Run the numerical verification before training; then save scalar, depth, kink, curvature, raw training checkpoints, failure and summary CSVs, paired differences, SVG figures and a versioned run audit. The NumPy test checks scalar derivatives, backpropagation via loss differences, and HVP via gradient differences. `verify_torch.py` independently checks the complete parameter gradient and HVP with PyTorch autograd when installed; PyTorch was unavailable in the execution environment, therefore this optional verification is provided but not claimed as executed.

A batch forward or backward costs $O(n\sum_l m_{l-1}m_l)$ dense arithmetic; the analytic HVP has the same asymptotic cost with additional constant-factor directional arrays. A full Hessian requires $O(P^2)$ storage and $P$ HVP calls; symmetric eigendecomposition costs $O(P^3)$. The exact spectrum is restricted to 13 parameters. For larger models one could use HVP-based Lanczos with residual and tolerance checks; that is a proposed extension, not an experiment performed here.

## 6. Experimental setup | 实验设置

| Item | Setting |
|---|---|
| Tasks | Synthetic nonlinear binary classification; digits 3 vs 8 (8×8) |
| Sample counts | 384 synthetic, 357 digits |
| Split | 256/128 synthetic, 267/90 digits (train/test); stratified per seed |
| Seeds | 11, 23, 37, 53, 71 |
| Activations | Sigmoid, ReLU, Softplus (beta=1) |
| Depth/width | 2 or 8 hidden layers; width 24 |
| Gain/bias | 1 or sqrt(2); 0 or -2 |
| Optimizer | Full-batch SGD, 0.1 LR, 100 updates |
| Numeric precision | float64; CPU, one BLAS thread |
| Test checkpoints | 0, 10, 50, 100; descriptive, not used for tuning |
| Curvature experiment | 4 samples, 13 params, 5 seeds, steps 0 and 20 |
| Versions | See [audit.json](results/audit.json) |

Reproduce with Python:
```bash
pip install -r requirements.txt
python run_experiment.py
# Optional independent check:
pip install torch
python verify_torch.py
```

This driver regenerates all outputs. The packaged CSVs are retained as evidence of the executed experiment. 本研究保留真实输出和可执行代码。

## 7. Results | 实际实验结果

All **240/240** training runs completed, with **960** saved checkpoint rows. No nonfinite failure was observed. Numerical validation errors are in [tests.txt](results/tests.txt); the maximum full-Hessian symmetry error was $1.11\times10^{-16}$ and maximum finite-difference disagreement was $1.01\times10^{-11}$ over 30 curvature cases. The largest directional gradient error was $9.07\times10^{-12}$ and HVP error $5.25\times10^{-12}$.

### 7.1 Main matched baseline (gain 1, hidden bias 0; 5 seeds)

| Dataset | Depth | Activation | Test accuracy mean ± SD (%) | Test BCE | First-layer gradient norm |
|---|---:|---|---:|---:|---:|
| Synthetic | 2 | Sigmoid | 58.75 ± 6.09 | 0.67762 | 0.01571 |
| Synthetic | 2 | ReLU | 81.72 ± 4.23 | 0.41731 | 0.08411 |
| Synthetic | 2 | Softplus | 79.22 ± 4.58 | 0.46016 | 0.06177 |
| Synthetic | 8 | Sigmoid | 53.28 ± 3.00 | 0.68956 | 2.45e-6 |
| Synthetic | 8 | ReLU | 69.38 ± 7.34 | 0.63472 | 0.11252 |
| Synthetic | 8 | Softplus | 53.28 ± 3.00 | 0.68805 | 0.00201 |
| Digits 3 vs 8 | 2 | Sigmoid | 91.33 ± 4.40 | 0.59598 | 0.08974 |
| Digits 3 vs 8 | 2 | ReLU | 97.56 ± 0.93 | 0.06253 | 0.04825 |
| Digits 3 vs 8 | 2 | Softplus | 97.78 ± 0.79 | 0.06869 | 0.05810 |
| Digits 3 vs 8 | 8 | Sigmoid | 51.11 ± 0.00 | 0.69291 | 1.26e-5 |
| Digits 3 vs 8 | 8 | ReLU | 95.78 ± 2.88 | 0.13734 | 0.08595 |
| Digits 3 vs 8 | 8 | Softplus | 54.44 ± 5.77 | 0.68109 | 0.03070 |

![Training metrics](results/training.svg)

The deep Sigmoid model exhibited much smaller first-layer gradients than shallow Sigmoid under this initialization. Deep Softplus was also weak at gain 1 despite almost no slopes being below 0.01, consistent with moderate contractions compounding. The shallow digit results are close for ReLU and Softplus; no superiority claim is warranted.

深层 Sigmoid 在默认初始化下首层梯度显著降低。Softplus 的小梯度比例很低仍出现深度性能下降，说明需关注导数乘积，而非只统计近零导数。

### 7.2 Curvature: small exact Hessian (means across 5 seeds)

| Activation | Step | Mean min eigenvalue | Mean max eigenvalue | Mean negative eigenvalue count |
|---|---:|---:|---:|---:|
| Sigmoid | 0 | -0.09237 | 0.44654 | 7.0 |
| Sigmoid | 20 | -0.06778 | 0.50937 | 7.0 |
| ReLU | 0 | -0.39316 | 0.81089 | 3.0 |
| ReLU | 20 | -0.21656 | 0.58288 | 3.0 |
| Softplus | 0 | -0.26814 | 0.85408 | 6.2 |
| Softplus | 20 | -0.14961 | 0.90985 | 6.0 |

![Curvature spectrum extrema](results/curvature.svg)

ReLU's smallest absolute hidden preactivation was 0.00165555, well beyond the coordinate perturbation bound 0.000011, so these local finite differences did not cross a kink. All three activation families produced indefinite Hessians in these conditions. The explicit kink experiment gives a central gradient difference of 25000.125 at $h=10^{-5}$ for ReLU; Softplus gives 0.2222222222 and Sigmoid 0.0146877320. These are not training Hessian eigenvalues.

## 8. Ablation study | 消融实验

The full factorial summary is in [summary.csv](results/summary.csv), and the pairwise seed-matched differences are in [paired.csv](results/paired.csv). Below, holding digits task and depth 8 fixed shows the gain/bias interaction clearly.

| Gain | Hidden bias | Sigmoid acc (%) | ReLU acc (%) | Softplus acc (%) | ReLU batch-inactive share |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 51.11 | 95.78 | 54.44 | 9.58% |
| sqrt(2) | 0 | 51.11 | 96.00 | 97.33 | 7.19% |
| 1 | -2 | 51.11 | 51.11 | 51.11 | 88.75% |
| sqrt(2) | -2 | 51.11 | 51.11 | 51.11 | 81.98% |

With bias 0, changing gain from 1 to sqrt(2) raises mean deep Softplus accuracy by 42.89 percentage points (97.33−54.44). This is a matched comparison across the same seeds and dataset, not a claim that larger gains always improve training. Negative bias gives the ReLU model a high share of units inactive on the full training batch and zero first-layer gradient in these conditions, although Softplus and Sigmoid can also fail to learn due to small gradients. A constant majority-class classifier has 51.11% digits test accuracy for these stratified splits.

保持深度、数据集与种子不变，单独提高增益时，Softplus 准确率大幅提升。将偏置变为 -2 后三种函数均接近多数类基线；ReLU 出现大量批次内零梯度神经元。结果反映交互作用，不代表某个函数在一切任务上优越。

## 9. Discussion | 讨论与研究局限性

- Smoothness supports classical derivatives but does not guarantee good optimization. The Hessian decomposition, gradient-chain bound and kink experiment address different questions.
- Small-slope shares are not equivalent to gradient norms, and gradient norms also depend on the loss error and feature magnitude. Final gradient magnitude may be small after successful optimization.
- ReLU is nondifferentiable only at preactivation boundaries; within a fixed mask the multivariate network loss can have a nonzero Hessian. Exact Jacobian/Hessian formulas assume differentiability at the evaluation point (or an explicitly named generalized convention).
- These are CPU float64 runs on two small binary classification tasks, with fixed width and one optimizer, learning rate and training budget. Different splits, model classes, normalization and tuned gains may change the ranking.
- Five seeds do not establish a population-level advantage, and the stratified test sets overlap across seeds. No significance tests or confidence intervals were asserted.
- The curvature probe uses a separate tiny network, not the Hessian of the deep models. No Transformer was trained; these findings are a motivation for a future Transformer feed-forward activation experiment, not an empirical Transformer result.
- Optional PyTorch verification was not run. Manual analytic HVP was checked against finite differences, not claimed to be independently autograd-verified.

局限性：任务小、种子有限、固定学习率与宽度；Hessian 只在小模型计算，不能直接外推至 Transformer。在后续 Transformer 实验中，可控制残差连接、LayerNorm、参数量和训练预算，再结合无矩阵 HVP/Lanczos 研究不同激活下的局部曲率与学习率稳定性。

## 10. Conclusion | 研究结论

The experiments establish the different mathematical properties of the three activations, empirically verify their derivatives and the manual HVP, and identify a pronounced interaction between gradient propagation, depth, gain and bias. Under the tested baseline ReLU preserved learning in the deep models better than Sigmoid and Softplus, but the deep Softplus digit model improved sharply with gain sqrt(2). ReLU kink nondifferentiability must be distinguished from the parameter Hessian of a network away from the kink. This study supplies a reproducible foundation for subsequent research on smooth activation functions, matrix-free spectral diagnostics and adaptive optimization.

本实验完成数学证明、逐步推导、数值计算、NumPy 实现和实验分析。Sigmoid、ReLU、Softplus 的比较为未来梯度稳定性与 Hessian 谱驱动的 Transformer 优化研究提供基础。

## 11. References | 学术参考文献

1. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS, PMLR 9, 249–256. https://proceedings.mlr.press/v9/glorot10a.html
2. Nair, V., & Hinton, G. E. (2010). Rectified Linear Units Improve Restricted Boltzmann Machines. ICML. https://icml.cc/2010/papers/432.pdf
3. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. ICCV. https://arxiv.org/abs/1502.01852
4. Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2000). Incorporating Second-Order Functional Knowledge for Better Option Pricing. NeurIPS 13. https://proceedings.neurips.cc/paper/2000/hash/44968aece94f667e4095002d140b5896-Abstract.html
5. Pearlmutter, B. A. (1994). Fast Exact Multiplication by the Hessian. Neural Computation, 6(1), 147–160. https://ieeexplore.ieee.org/abstract/document/6796137

## Artifact index | 文件索引

- [run_experiment.py](run_experiment.py): NumPy training, analytic HVP, tests and plots.
- [verify_torch.py](verify_torch.py): optional PyTorch check.
- [requirements.txt](requirements.txt): dependencies.
- [scalar.csv](results/scalar.csv), [depth.csv](results/depth.csv), [kink.csv](results/kink.csv): scalar mechanisms.
- [curvature.csv](results/curvature.csv): 30 exact small-model spectrum audits.
- [training.csv](results/training.csv), [summary.csv](results/summary.csv), [paired.csv](results/paired.csv), [failures.csv](results/failures.csv): per-seed data and summaries.
- [tests.txt](results/tests.txt), [audit.json](results/audit.json): validation and execution record.
