# Gradient Saturation and Signal Propagation in Deep Neural Networks
# 深度神经网络中的激活函数饱和与梯度传播研究

**Reproducible research portfolio | 可复现科研作品集**

## 1. Abstract | 摘要

This study examines how activation derivatives, weight gain, initialization geometry and depth jointly govern signal propagation. We derive exact multilayer Jacobians, deterministic gradient bounds and a conditional variance approximation; verify derivatives by finite differences; run 360 seeded initialization trajectories (1,800 measured depth checkpoints) and 40 supervised training runs on the bundled handwritten-digits dataset. At depth 40 and common gain 1, the median input VJP norms are approximately 4.36e-26 (sigmoid), 2.35e-7 (ReLU), and 7.95e-12 (Softplus). ReLU gain sqrt(2) yields a median of 0.247, but its Jacobian remains rank deficient. For depth-12 digits networks, mean held-out accuracy after 30 epochs is 52.13% with gain 1 ReLU and 92.31% with gain sqrt(2). These are controlled finite-width pilot results, not proof of universal superiority or a novelty claim.

本研究推导激活函数、权重增益、初始化几何和网络深度共同决定梯度传播的机制。通过有限差分验证导数，执行 360 条随机初始化轨迹（1,800 个深度观测点）及 40 次真实手写数字分类训练。实验发现，相同增益下 Sigmoid 梯度衰减最强；合理的 ReLU 初始化明显改善梯度传播和深层网络训练，但不能保证 Jacobian 全谱稳定。本研究定位为可复现的研究训练，而非已经发表的创新结论。

## 2. Introduction | 引言

Deep models contain repeated nonlinear maps. Even when the final loss is well behaved, multiplying many local Jacobians may suppress or amplify gradients. This paper asks: (RQ1) how strongly do sigmoid, ReLU and Softplus differ under shared initialization? (RQ2) can gains or bias shifts reverse this behavior? (RQ3) do initialization diagnostics accompany differences in fixed-budget supervised training? Hypotheses: sigmoid contracts at modest weight norms; gain sqrt(2) approximately preserves ReLU second moments under idealized Gaussian assumptions; matching the mean squared singular value does not guarantee dynamical isometry.

深层网络中的连乘结构可能使微小误差指数衰减或放大。研究问题：统一初始化下三种激活函数如何影响梯度？改变增益、偏置和正交初始化能否改善传播？初始化诊断是否与固定训练预算下的分类结果一致？以上为可检验假设，而不是预设结果。

## 3. Related Work | 相关研究

Glorot and Bengio [1] analyzed training difficulties, sigmoid saturation and layerwise Jacobian singular values. He et al. [2] derived initialization accounting for rectifier gates. Schoenholz et al. [3] used mean-field theory to study propagation depth scales. Pennington et al. [4] examined the full Jacobian singular-value distribution and dynamical isometry. Our study is a small finite-width reproduction and comparative extension, not a replacement for those theoretical frameworks. The deliberate comparison includes Softplus, bias interventions and a held-out teaching dataset.

相关研究分别从激活饱和、整流器初始化、均场传播和动力学等距性角度解释深层训练。本文采用有限宽度实证对照，重点区分梯度范数、方向收缩及全谱性质。

## 4. Mathematical Foundation | 完整数学基础

### 4.1 Definitions and symbols | 定义与符号

Consider a column-vector network with depth $L$, input $h_0=x\in\mathbb R^n$, and layers

$$
z_l=W_lh_{l-1}+b_l,\qquad h_l=\phi(z_l),\quad l=1,\ldots,L.
$$

| Symbol | Meaning | 中文 |
|---|---|---|
| $W_l\in\mathbb R^{n_l\times n_{l-1}}$ | weight matrix | 权重矩阵 |
| $b_l\in\mathbb R^{n_l}$ | bias | 偏置向量 |
| $z_l,h_l$ | preactivation, activation | 激活前值、激活值 |
| $D_l$ | diagonal derivative matrix | 激活导数对角矩阵 |
| $J_l,J$ | local and composite Jacobians | 局部及整体 Jacobian |
| $g_l=\nabla_{h_l}\mathcal L$ | column loss gradient | 损失梯度 |
| $\gamma$ | initialization gain | 初始化增益 |
| $s_i(J)$ | singular values | 奇异值 |

Activations (ReLU derivative at zero is chosen as zero in code):

$$
\sigma(z)=\frac{1}{1+e^{-z}},\qquad
\mathrm{ReLU}(z)=\max(0,z),\qquad
\mathrm{Softplus}(z)=\log(1+e^z).
$$

### 4.2 Step-by-step activation derivatives | 逐步推导

For sigmoid, differentiate the reciprocal:

$$
\begin{aligned}
\sigma'(z)&=-(1+e^{-z})^{-2}(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\frac{1}{1+e^{-z}}\left(1-\frac{1}{1+e^{-z}}\right)\\
&=\sigma(z)(1-\sigma(z)).
\end{aligned}
$$

Since $u(1-u)=1/4-(u-1/2)^2$ for $u=\sigma(z)\in(0,1)$,

$$
0<\sigma'(z)\leq\frac14,\qquad \lim_{|z|\to\infty}\sigma'(z)=0.
$$

ReLU is linear for positive arguments and constant for negative arguments:

$$
\phi'(z)=
\begin{cases}
1,&z>0,\\
0,&z<0.
\end{cases}
$$

Softplus is differentiable everywhere:

$$
\frac{d}{dz}\log(1+e^z)=\frac{e^z}{1+e^z}=\sigma(z).
$$

It approaches a slope of zero for large negative preactivations and one for large positive preactivations. Sigmoid is two-sided saturating, ReLU gates negative values exactly, and Softplus is smooth but exhibits one-sided saturation.

中文：Sigmoid 即使在非饱和中心处导数也至多为 0.25；ReLU 在正半轴导数为 1、负半轴为 0；Softplus 导数为 Sigmoid，在负向饱和区趋于零。不能简单把 ReLU 的不激活与平滑函数的饱和混为一谈。

### 4.3 Jacobian and backpropagation proof | Jacobian 与反向传播证明

By componentwise differentiation,

$$
\begin{aligned}
z_{l,i}&=\sum_{j=1}^{n_{l-1}}W_{l,ij}h_{l-1,j}+b_{l,i},\\
\frac{\partial z_{l,i}}{\partial h_{l-1,j}}&=W_{l,ij},\\
\frac{\partial h_{l,i}}{\partial h_{l-1,j}}&=\phi'(z_{l,i})W_{l,ij}.
\end{aligned}
$$

Thus

$$
D_l=\mathrm{diag}(\phi'(z_{l,1}),\ldots,\phi'(z_{l,n_l})),\qquad J_l=D_lW_l.
$$

Apply the chain rule recursively:

$$
\begin{aligned}
\frac{\partial h_2}{\partial x}&=J_2J_1,\\
\frac{\partial h_3}{\partial x}&=J_3J_2J_1,\\
J=\frac{\partial h_L}{\partial x}&=J_L\cdots J_1.
\end{aligned}
$$

For the scalar objective, $d\mathcal L=g_l^Tdh_l=g_l^TJ_ldh_{l-1}$. Equating coefficients gives

$$
g_{l-1}=J_l^Tg_l=W_l^TD_lg_l,\qquad g_0=J^Tg_L.
$$

Defining $\delta_l=D_lg_l$, differentiate $z_l=W_lh_{l-1}+b_l$:

$$
\nabla_{W_l}\mathcal L=\delta_lh_{l-1}^T,\qquad
\nabla_{b_l}\mathcal L=\delta_l.
$$

For classification with logits $o$, softmax $p_k=e^{o_k}/\sum_j e^{o_j}$, and one-hot targets $y$,

$$
\mathcal L=-\sum_k y_k\log p_k
=-\sum_k y_ko_k+\log\left(\sum_j e^{o_j}\right),
$$

$$
\frac{\partial\mathcal L}{\partial o_k}=p_k-y_k.
$$

Mini-batch gradients average these expressions. The training implementation uses row vectors, so its weight orientation is transposed relative to the column-vector convention above.

中文：逐元素求偏导后，将激活导数放在对角矩阵中；雅可比链式法则的矩阵乘积顺序不可颠倒。损失微分说明了反向传播中矩阵转置的来源。分类输出层梯度为预测概率减真实独热标签。

### 4.4 Deterministic gradient bound | 确定性梯度界证明

Using the operator 2-norm and submultiplicativity,

$$
\begin{aligned}
\|g_0\|_2&=\|J_1^T\cdots J_L^Tg_L\|_2\\
&\leq\|g_L\|_2\prod_{l=1}^L\|J_l\|_2\\
&\leq\|g_L\|_2\prod_{l=1}^L\|D_l\|_2\|W_l\|_2\\
&=\|g_L\|_2\prod_{l=1}^L\max_i|\phi'(z_{l,i})|\|W_l\|_2.
\end{aligned}
$$

For sigmoid, if every $\|W_l\|_2\leq M<4$, then

$$
\|g_0\|_2\leq(M/4)^L\|g_L\|_2.
$$

Because $M/4<1$, this upper bound tends exponentially to zero. This is a sufficient condition, not a necessary condition. For ReLU and Softplus the derivative bound is one; no universal contraction or expansion follows without weight information.

中文：利用矩阵谱范数乘积不等式，证明在权重谱范数严格小于 4 的条件下，Sigmoid 网络梯度具有指数衰减上界。该条件充分但非必要，不能将上界直接当作实际梯度。

### 4.5 Mean-square propagation approximation | 均方传播近似

Assume square width $n$, Gaussian weights with independent entries of mean zero and variance $\gamma^2/n$. Under the simplifying assumption that the incoming gradient and gate vector can be treated as independent of the relevant weights,

$$
\begin{aligned}
(g_{l-1})_j&=\sum_i W_{l,ij}\phi'(z_{l,i})(g_l)_i,\\
\mathbb E[(g_{l-1})_j^2]&\approx\frac{\gamma^2}{n}
\sum_i\mathbb E[\phi'(z_{l,i})^2]\mathbb E[(g_l)_i^2],\\
\mathbb E\|g_{l-1}\|_2^2&\approx
\gamma^2\,\mathbb E[\phi'(Z)^2]\,\mathbb E\|g_l\|_2^2.
\end{aligned}
$$

Write $\chi=\gamma^2\mathbb E[\phi'(Z)^2]$. If the preactivation distribution is stationary across layers, the approximate ratio across $L$ layers is $\chi^L$. For continuous centered symmetric $Z$, the ReLU mean squared first derivative is $\Pr(Z>0)=1/2$; hence $\chi\approx\gamma^2/2$. Choosing $\gamma=\sqrt2$ corresponds to variance $2/n$. The forward second moment is similarly preserved under centered Gaussian preactivations. For sigmoid, $\mathbb E[\sigma'(Z)^2]\leq1/16$. Softplus depends on the actual distribution, including its nonzero activation mean.

This approximation does not hold exactly for general finite-width nonlinear networks: gates depend on weights and the backward signal can be correlated with both.

中文：均场近似下梯度二阶矩的乘数为 $\chi$。ReLU 的对称分布假设导出 He 增益；但有限宽度相关性使此近似并非严格等式。

### 4.6 Spectral diagnostics and rank proof | 奇异值诊断与秩证明

Let $J=U\mathrm{diag}(s_i)V^T$ be the singular value decomposition. For a unit vector $v$, $\|J^Tv\|_2^2=\sum_i s_i^2(u_i^Tv)^2$. For an independent isotropic unit vector, $\mathbb E[vv^T]=I/n$, hence

$$
\begin{aligned}
\mathbb E_v\|J^Tv\|_2^2
&=\mathbb E_v[v^TJJ^Tv]\\
&=\mathrm{tr}(JJ^T\mathbb E[vv^T])\\
&=\frac1n\sum_i s_i^2.
\end{aligned}
$$

Define $s_{\mathrm{RMS}}=\|J\|_F/\sqrt n$; this is the square root of that conditional expectation. Dynamical isometry is stronger: singular values should cluster near one. For square ReLU layers, $\mathrm{rank}(D_lW_l)\leq\mathrm{rank}(D_l)$, and rank of a matrix product cannot exceed the minimum factor rank. Thus if a layer has inactive gates, the input-output Jacobian cannot have all singular values near one. Our relative numerical rank counts $s_i>10^{-8}s_{\max}$, assigning zero for the zero matrix; it is not an exact algebraic rank or absolute threshold.

中文：随机 VJP 范数、均方奇异值和全谱等距性是不同指标。ReLU 不活跃单元会限制整体 Jacobian 的秩，即使平均梯度尺度得到改善也不能保证所有方向传播良好。

### 4.7 Worked numerical examples | 三个逐步数值例题

**Example A — exact scalar sigmoid chain.** Let $w_l=1$, choose $h_0=0.5$, and set every bias to $-0.5$. Then $z_l=0$, $h_l=0.5$, and $\sigma'(z_l)=0.25$ at every layer. For a unit output derivative and five hidden layers:

$$
g_4=0.25,\quad g_3=0.0625,\quad g_2=0.015625,\quad
g_1=0.00390625,\quad g_0=0.0009765625.
$$

At 20 layers $g_0=4^{-20}=9.094947\times10^{-13}$. This contracts despite no extreme saturation. 中文：即使每层都处于 Sigmoid 导数最大的中心点，连乘仍使梯度消失。

**Example B — ReLU Jacobian.** At a point with preactivations $z_1=(2,-1)^T$, choose

$$
W_1=\begin{pmatrix}1&2\\3&4\end{pmatrix},\quad
D_1=\begin{pmatrix}1&0\\0&0\end{pmatrix},\quad
J_1=\begin{pmatrix}1&2\\0&0\end{pmatrix}.
$$

Take second-layer preactivations positive and $W_2=\mathrm{diag}(2,1)$, so $J_2=W_2$. Then

$$
J=J_2J_1=\begin{pmatrix}2&4\\0&0\end{pmatrix},\quad
g_2=\begin{pmatrix}1\\3\end{pmatrix},\quad
g_0=J^Tg_2=\begin{pmatrix}2\\4\end{pmatrix}.
$$

The norm is $\sqrt{20}\approx4.4721$; the singular values are $\sqrt{20}$ and 0 because $JJ^T=\mathrm{diag}(20,0)$. Thus some directions amplify while another vanishes. 中文：梯度范数可能增大，但同时存在信息丢失方向。

**Example C — Softplus and classification gradient.** For $z=-2,0,2$, derivatives are $0.119203,0.5,0.880797$. A three-layer scalar path with unit weights and these preactivations (biases can enforce them at the chosen input) yields $g_0=0.119203(0.5)(0.880797)g_3\approx0.052497g_3$. If binary classification uses logit $h_3$, predicted probability $p=0.8$ and label 1, then $g_3=p-1=-0.2$ and $g_0\approx-0.010499$. 中文：Softplus 的平滑性并不消除负向饱和造成的梯度衰减。

## 5. Methodology | 方法：完整推导、计算与实验流程

This section connects each mathematical operation to the actual implementation in [experiment.py](experiment.py), including the distinction between the column-vector diagnostic network and the row-vector batch classifier. Worked small examples are explicitly illustrative; numerical observations in Sections 5.8–5.9 are recomputed from the archived CSV files rather than invented experiments.

本节逐步建立数学公式、数值计算和实际代码之间的对应关系。小矩阵例题用于说明计算过程；第 5.8–5.9 节的真实数值来自原始 CSV 实验记录，不代表新执行的大规模实验。

### 5.1 Research workflow and notation | 科研流程与符号

| Stage | Input | Computation | Recorded output |
|---|---|---|---|
| A. Initialization | matched seed, depth, activation, gain, bias, weight type | generate weights and independent unit output direction | reproducible trajectory |
| B. Forward signal | $h_0=x$ | affine map and nonlinear activation | activation RMS, gate rates |
| C. Backward signal | local Jacobians $D_lW_l$ | chain multiplication and VJP | gradient norm |
| D. Spectral diagnostics | composite Jacobian | exact dense SVD | RMS and maximum singular values, relative rank |
| E. Supervised learning | fixed digits split | stable log-softmax, backpropagation, SGD | held-out accuracy, loss and gradient norms |
| F. Ablation | paired configurations | controlled gain, bias or orthogonal intervention | paired effects and seed statistics |
| G. Verification | small differentiable examples | central finite differences | derivative and implementation checks |

Let $n=32$ denote diagnostic width, $L$ the depth, $l$ the layer index, $h_l$ a column activation, $z_l$ its preactivation, $W_l$ the weight matrix, $b_l$ the bias, and $\gamma$ the positive initialization gain. The classifier instead uses a row-vector minibatch convention; its dimensions and transposes are derived separately below.

中文：初始化、前向信号、反向梯度、奇异值、真实分类训练、配对消融、有限差分验证依次执行。诊断网络采用列向量，训练网络采用按行存储样本的矩阵，不能混淆权重矩阵方向。

### 5.2 Seed-matched initialization and forward propagation | 固定随机种子与前向传播

For each diagnostic seed sample a standard-normal input and a separate Gaussian vector $u$, normalize $v=u/\|u\|_2$, then draw an independent standard-normal matrix $G_l$ for each layer. For Gaussian initialization:

$$
W_l=\frac{\gamma}{\sqrt n}G_l,\qquad
(G_l)_{ij}\sim\mathcal N(0,1),\quad b_l=b\,\mathbf 1.
$$

Step 1: $\mathbb E[(W_l)_{ij}]=(\gamma/\sqrt n)\mathbb E[G_{l,ij}]=0$.

Step 2:

$$
\begin{aligned}
\mathbb E[(W_l)_{ij}^2]&=\frac{\gamma^2}{n}\mathbb E[G_{l,ij}^2]=\frac{\gamma^2}{n},\\
\mathrm{Var}((W_l)_{ij})&=\mathbb E[(W_l)_{ij}^2]-\mathbb E[(W_l)_{ij}]^2=\frac{\gamma^2}{n}.
\end{aligned}
$$

At width $32$, gain $1$ gives $1/32=0.03125$ variance and standard deviation $0.176777$; gain $\sqrt2$ gives $2/32=0.0625$ variance and standard deviation $0.25$; gain $2$ gives $4/32=0.125$ variance.

For the orthogonal condition compute a QR factorization $G_l=Q_lR_l$, adjust column signs using the diagonal of $R_l$, and set $W_l=\gamma Q_l S_l$ with $S_l$ the sign diagonal matrix. For a full-rank Gaussian matrix (almost surely), $S_l^TS_l=I$, so

$$
W_l^TW_l=\gamma^2 S_l^TQ_l^TQ_lS_l=\gamma^2I.
$$

It follows that $\|W_lh\|_2^2=h^TW_l^TW_lh=\gamma^2\|h\|_2^2$. At gain one the *linear* map preserves norms; the nonlinear activation may still destroy this property.

For each layer:

$$
z_l=W_lh_{l-1}+b_l,\qquad h_l=\phi(z_l),\qquad d_l=\phi'(z_l).
$$

The three activation–derivative pairs are

$$
\begin{aligned}
\sigma(z)&=\frac{1}{1+e^{-z}},&\sigma'(z)&=\sigma(z)(1-\sigma(z)),\\
\mathrm{ReLU}(z)&=\max(0,z),&\mathrm{ReLU}'(z)&=\mathbf 1_{\{z>0\}},\\
\mathrm{Softplus}(z)&=\log(1+e^z),&\mathrm{Softplus}'(z)&=\sigma(z).
\end{aligned}
$$

At ReLU zero the implementation chooses zero as the derivative convention; ordinary differentiability does not hold there. The code evaluates sigmoid via $\exp[-\log(1+e^{-z})]$ and Softplus with a stable log-add-exp primitive. For example, at $z=-2,0,2$:

| $z$ | Sigmoid | Sigmoid derivative | ReLU derivative | Softplus derivative |
|---:|---:|---:|---:|---:|
| -2 | 0.119203 | 0.104994 | 0 | 0.119203 |
| 0 | 0.500000 | 0.250000 | 0 (convention) | 0.500000 |
| 2 | 0.880797 | 0.104994 | 1 | 0.880797 |

中文：高斯权重通过增益控制方差；正交权重只在激活函数之前保证相应的线性范数性质。输入与输出探测方向用同一固定种子的独立随机抽样得到，不是将真实训练损失梯度固定为随机方向。

### 5.3 Exact local and composite Jacobians | Jacobian 矩阵详细推导

For every output coordinate $i$ and input coordinate $j$,

$$
\begin{aligned}
z_{l,i}&=\sum_{k=1}^{n}W_{l,ik}h_{l-1,k}+b_{l,i},\\
\frac{\partial z_{l,i}}{\partial h_{l-1,j}}&=W_{l,ij},\\
\frac{\partial h_{l,i}}{\partial h_{l-1,j}}&=\phi'(z_{l,i})W_{l,ij}.
\end{aligned}
$$

Stacking these entries yields

$$
D_l=\mathrm{diag}(d_{l,1},\ldots,d_{l,n}),\qquad A_l=D_lW_l.
$$

Here $A_l$ is the local Jacobian (called $J_l$ in Section 4); denote the composite prefix Jacobian by $P_l=\partial h_l/\partial h_0$ to avoid ambiguity. Since $P_0=I_n$,

$$
\begin{aligned}
P_1&=A_1 I_n=A_1,\\
P_2&=A_2P_1=A_2A_1,\\
P_3&=A_3P_2=A_3A_2A_1,\\
P_L&=A_L P_{L-1}=D_LW_L\cdots D_1W_1.
\end{aligned}
$$

Multiplication by a diagonal matrix on the left scales each row of $W_l$. This is why the implementation multiplies the derivative column by the weight matrix elementwise before multiplying the accumulated Jacobian.

**Worked example 1 — a two-layer ReLU network (illustrative).**

Set

$$
h_0=\begin{pmatrix}1\\-1\end{pmatrix},\quad
W_1=\begin{pmatrix}2&1\\-1&2\end{pmatrix},\quad
W_2=\begin{pmatrix}1&2\\3&-1\end{pmatrix},\quad b_1=b_2=0.
$$

Forward calculation:

$$
\begin{aligned}
z_1&=W_1h_0=\begin{pmatrix}2-1\\-1-2\end{pmatrix}=\begin{pmatrix}1\\-3\end{pmatrix},\\
h_1&=\begin{pmatrix}1\\0\end{pmatrix},\qquad D_1=\begin{pmatrix}1&0\\0&0\end{pmatrix},\\
z_2&=W_2h_1=\begin{pmatrix}1\\3\end{pmatrix},\\
h_2&=\begin{pmatrix}1\\3\end{pmatrix},\qquad D_2=I_2.
\end{aligned}
$$

Local and composite Jacobian calculations:

$$
\begin{aligned}
A_1&=\begin{pmatrix}1&0\\0&0\end{pmatrix}\begin{pmatrix}2&1\\-1&2\end{pmatrix}=\begin{pmatrix}2&1\\0&0\end{pmatrix},\\
A_2&=\begin{pmatrix}1&2\\3&-1\end{pmatrix},\\
P_2&=A_2A_1
=\begin{pmatrix}1(2)+2(0)&1(1)+2(0)\\3(2)-1(0)&3(1)-1(0)\end{pmatrix}\\
&=\boxed{\begin{pmatrix}2&1\\6&3\end{pmatrix}}.
\end{aligned}
$$

中文：先计算前向激活，再逐元素求导，构造导数对角矩阵并按链式法则左乘。第一层的第二个 ReLU 神经元失活，导致整体矩阵只有一个独立方向。

### 5.4 Vector–Jacobian products and gradient norms | 反向梯度传播及范数计算

Let $v$ be a seeded independent unit output direction. Consider the scalar diagnostic objective $F(h_0)=v^Th_L$. The total differential is

$$
dF=v^Tdh_L=v^TP_Ldh_0.
$$

Since by definition $dF=(\nabla_{h_0}F)^Tdh_0$, equating coefficients gives

$$
g_0=\nabla_{h_0}F=P_L^Tv,\qquad
m_L=\|g_0\|_2=\sqrt{\sum_{i=1}^{n}(g_{0,i})^2}.
$$

This is one sampled VJP norm, not the spectral norm or actual supervised-loss gradient norm. The same $v$ is reused at the recorded depths within a trajectory. If $u=(1,1)^T$, then $v=u/\sqrt{2}$.

For the example in Section 5.3,

$$
\begin{aligned}
g_0&=\begin{pmatrix}2&6\\1&3\end{pmatrix}\begin{pmatrix}1/\sqrt2\\1/\sqrt2\end{pmatrix}
=\begin{pmatrix}8/\sqrt2\\4/\sqrt2\end{pmatrix},\\
m_2&=\sqrt{64/2+16/2}=\sqrt{40}\approx6.324555.
\end{aligned}
$$

An exact deterministic upper bound follows from submultiplicativity:

$$
\|g_0\|_2\le \|P_L\|_2\|v\|_2\le
\prod_{l=1}^{L}\|D_l\|_2\|W_l\|_2.
$$

For sigmoid, $\|D_l\|_2\le 1/4$. If every $\|W_l\|_2\le 2$, the upper bound at 20 layers is $(2/4)^{20}=9.536743\times10^{-7}$. This is a sufficient bound under stated assumptions, not an empirical identity.

中文：梯度来自标量目标的全微分，因此出现 Jacobian 转置。随机单位探测向量用于测量单一反向传播方向，不能代表所有方向，也不能当作分类损失的真实梯度。

### 5.5 SVD, relative rank and activation diagnostics | 奇异值分解与饱和指标

For square $P_l$, its SVD is

$$
P_l=U\Sigma V^T,\qquad
\Sigma=\mathrm{diag}(s_1,\ldots,s_n),\quad s_1\ge\cdots\ge s_n\ge0.
$$

Since $P_lP_l^T=U\Sigma^2U^T$, its eigenvalues are $s_i^2$. The maximum singular value and RMS singular value are

$$
s_{\max}=s_1=\|P_l\|_2,\quad
s_{\mathrm{RMS}}=\sqrt{\frac1n\sum_{i=1}^{n}s_i^2}=\frac{\|P_l\|_F}{\sqrt n}.
$$

The second identity follows by expanding $\mathrm{tr}(P_lP_l^T)=\sum_{ij}(P_l)_{ij}^2=\sum_i s_i^2$. With independent isotropic unit $v$, $\mathbb E[vv^T]=I_n/n$, hence

$$
\begin{aligned}
\mathbb E_v\|P_l^Tv\|_2^2
&=\mathbb E_v[v^TP_lP_l^Tv]\\
&=\mathrm{tr}(P_lP_l^T\mathbb E_v[vv^T])\\
&=\frac1n\sum_i s_i^2=s_{\mathrm{RMS}}^2.
\end{aligned}
$$

This equality averages over all random directions conditional on the Jacobian; one VJP is not generally equal to RMS.

For $s_{\max}>0$, the relative numerical rank is

$$
r_{10^{-8}}=\sum_{i=1}^{n}\mathbf1_{\{s_i>10^{-8}s_{\max}\}}.
$$

For a zero matrix the rank is set to zero. This threshold depends on the largest singular value; it is not an absolute threshold or a claim of exact algebraic rank.

**Worked example 2 — compute all spectral quantities from Section 5.3.**

$$
P_2P_2^T
=\begin{pmatrix}2&1\\6&3\end{pmatrix}
\begin{pmatrix}2&6\\1&3\end{pmatrix}
=\begin{pmatrix}5&15\\15&45\end{pmatrix}.
$$

The characteristic polynomial is

$$
\begin{aligned}
\det(P_2P_2^T-\lambda I)&=(5-\lambda)(45-\lambda)-225\\
&=225-50\lambda+\lambda^2-225\\
&=\lambda(\lambda-50).
\end{aligned}
$$

Therefore the eigenvalues of $P_2P_2^T$ are 50 and 0, and

$$
s_1=\sqrt{50}=7.071068,\quad s_2=0,\quad
s_{\mathrm{RMS}}=\sqrt{\frac{50+0}{2}}=5,\quad r_{10^{-8}}=1.
$$

The threshold is $7.071068\times10^{-8}$. Verify the VJP inequality numerically: $6.324555\le7.071068$. Thus amplification and complete loss of one direction coexist. A single gradient norm or the RMS cannot establish dynamical isometry.

Additional layerwise measurements:

$$
\begin{aligned}
a_{\mathrm{RMS},l}&=\sqrt{\frac1n\sum_i h_{l,i}^2},\\
q_{\mathrm{small},l}&=\frac1n\sum_i\mathbf1_{\{d_{l,i}<0.01\}},\\
q_{\mathrm{zero},l}&=\frac1n\sum_i\mathbf1_{\{d_{l,i}=0\}}.
\end{aligned}
$$

All derivatives here are nonnegative. The small-derivative set includes zeros; it is not disjoint from the zero set. Their difference is the fraction of positive slopes strictly below 0.01. Exact zeros in ReLU are gates, whereas numerical zeros in sigmoid/Softplus may also arise from floating-point rounding. For the illustrative first layer, $h_1=(1,0)^T$, $d_1=(1,0)^T$:

$$
a_{\mathrm{RMS},1}=\sqrt{(1^2+0^2)/2}=0.707107,\quad q_{\mathrm{small},1}=q_{\mathrm{zero},1}=1/2.
$$

For the second layer, $h_2=(1,3)^T$, $d_2=(1,1)^T$:

$$
a_{\mathrm{RMS},2}=\sqrt{(1^2+3^2)/2}=\sqrt5,\quad
q_{\mathrm{small},2}=q_{\mathrm{zero},2}=0.
$$

中文：奇异值通过 $PP^T$ 的特征值平方根计算；RMS 描述总体尺度，最大值描述最强放大方向，秩描述相对阈值下的有效方向数量。小导数指标包含零导数，不能将它们当作两个互斥群组或通用饱和定义。实际实验用 NumPy 密集 SVD，不通过平方矩阵求谱，以避免额外的条件数恶化。

### 5.6 Mean-field initialization prediction and exact ReLU scaling | 均场近似和 ReLU 增益定理

For the forward affine map of a zero-bias Gaussian layer,

$$
\begin{aligned}
z_i&=\sum_j W_{ij}h_j,\\
\mathbb E[z_i\mid h]&=0,\\
\mathbb E[z_i^2\mid h]&=\sum_j\frac{\gamma^2}{n}h_j^2
=\frac{\gamma^2}{n}\|h\|_2^2.
\end{aligned}
$$

The cross terms vanish because distinct zero-mean Gaussian weights are independent. For ReLU and symmetric $z_i$,

$$
\mathbb E[\max(0,z_i)^2\mid h]=\frac12\mathbb E[z_i^2\mid h],
$$

so the forward conditional mean squared norm obeys

$$
\mathbb E[\|h_l\|_2^2\mid h_{l-1}]
=\frac{\gamma^2}{2}\|h_{l-1}\|_2^2.
$$

For independent fresh Gaussian square layers with zero biases, iterating conditional expectations yields the exact forward second-moment identity

$$
\mathbb E\|h_L\|_2^2=\left(\frac{\gamma^2}{2}\right)^L\mathbb E\|h_0\|_2^2.
$$

For the backward signal, treat the backward derivative, gates and relevant weight entries as approximately independent in a mean-field calculation (not generally exact). With $\chi=\gamma^2\mathbb E[\phi'(Z)^2]$,

$$
\mathbb E\|g_{l-1}\|_2^2\approx\chi\,\mathbb E\|g_l\|_2^2.
$$

Under stationary symmetric preactivations, ReLU gives $\chi\approx\gamma^2/2$. At gain one, the depth-20 factor for squared norm is $2^{-20}=9.536743\times10^{-7}$, corresponding to an RMS factor $2^{-10}=0.0009765625$. At $\gamma=\sqrt2$, the factor is one; at $\gamma=2$, it is $2^{20}$ for squared norm and $2^{10}$ for RMS. The latter two statements are not guarantees for a particular gradient direction.

A stronger controlled prediction holds for the paired zero-bias ReLU experiment. Positive homogeneity gives $\mathrm{ReLU}(c z)=c\,\mathrm{ReLU}(z)$ for $c>0$. Compare matched base matrices $W_l^{(1)}$ and $W_l^{(\gamma)}=\gamma W_l^{(1)}$. By induction,

$$
\begin{aligned}
z_l^{(\gamma)}&=\gamma W_l^{(1)}h_{l-1}^{(\gamma)}=\gamma^l z_l^{(1)},\\
h_l^{(\gamma)}&=\gamma^l h_l^{(1)},\\
D_l^{(\gamma)}&=D_l^{(1)},\\
P_l^{(\gamma)}&=\gamma^l P_l^{(1)}.
\end{aligned}
$$

Thus for the same $v$,

$$
m_l^{(\gamma)}=\gamma^l m_l^{(1)},\qquad
s_i(P_l^{(\gamma)})=\gamma^l s_i(P_l^{(1)}).
$$

Relative rank and layer gate rates are unchanged in exact arithmetic. This identity holds before training, at zero bias, for shared weight directions, and is subject to rounding in floating point. It does not extend in general to nonzero biases, sigmoid, Softplus or subsequent SGD iterations.

中文：ReLU 方差递推解释 He 初始化；正向二阶矩在设定的高斯模型下可由条件期望严格推导，但反向均场递推依赖独立性近似。配对、零偏置 ReLU 由于正齐次性，初始 Jacobian 的增益幂次缩放却可以严格证明。

### 5.7 Stable softmax, cross entropy, manual backpropagation and SGD | 分类模型完整计算

The classifier uses row batches $A_0=X\in\mathbb R^{B\times64}$, with rows as samples, $W_l\in\mathbb R^{n_{l-1}\times n_l}$, and $b_l\in\mathbb R^{n_l}$ broadcast across rows. With hidden depth $L$, the output layer is indexed $L+1$.

$$
Z_l=A_{l-1}W_l+\mathbf1_B b_l^T,\qquad
A_l=\phi(Z_l),\qquad O=A_LW_{L+1}+\mathbf1_Bb_{L+1}^T.
$$

Hidden width is 64; the output has 10 classes. The original implementation uses stable log-add-exp aggregation to calculate the log normalizer, equivalent in exact arithmetic to shifting logits by $m_i=\max_k O_{ik}$.

$$
\begin{aligned}
\log\sum_k e^{O_{ik}}
&=\log\left(e^{m_i}\sum_k e^{O_{ik}-m_i}\right)\\
&=m_i+\log\sum_k e^{O_{ik}-m_i},\\
\log p_{ik}&=O_{ik}-m_i-\log\sum_j e^{O_{ij}-m_i}.
\end{aligned}
$$

For one-hot targets $Y$, mean cross entropy is

$$
\mathcal L=-\frac1B\sum_i\sum_kY_{ik}\log p_{ik}.
$$

Derive the output gradient for each row:

$$
\begin{aligned}
\mathcal L&=\frac1B\sum_i\left[-\sum_kY_{ik}O_{ik}+\log\sum_j e^{O_{ij}}\right],\\
\frac{\partial\mathcal L}{\partial O_{ik}}
&=\frac1B\left(-Y_{ik}+\frac{e^{O_{ik}}}{\sum_j e^{O_{ij}}}\right)\\
&=\frac{p_{ik}-Y_{ik}}{B}.
\end{aligned}
$$

Let $\Delta_l=\partial\mathcal L/\partial Z_l$ for a hidden layer and $\Delta_{L+1}=\partial\mathcal L/\partial O$. The recurrence is

$$
\begin{aligned}
\Delta_{L+1}&=(p-Y)/B,\\
\Delta_l&=(\Delta_{l+1}W_{l+1}^T)\odot\phi'(Z_l),\\
\frac{\partial\mathcal L}{\partial W_l}
&=A_{l-1}^T\Delta_l,\\
\frac{\partial\mathcal L}{\partial b_l}
&=\Delta_l^T\mathbf1_B.
\end{aligned}
$$

Here $\odot$ is elementwise multiplication. For instance, $Z_{l,ik}=\sum_j A_{l-1,ij}W_{l,jk}+b_{l,k}$, so $\partial\mathcal L/\partial W_{l,jk}=\sum_i A_{l-1,ij}\Delta_{l,ik}$. The minibatch averaging has already been included in the output delta and must not be applied a second time.

**Worked example 3 — forward propagation, loss, two-layer backpropagation and one SGD step (illustrative, two classes instead of ten).**

One sample $X=(1,2)$ with first-class target $Y=(1,0)$, ReLU hidden layer, zero initial biases, and

$$
W_1=\begin{pmatrix}0.2&-0.1\\0.4&0.3\end{pmatrix},\qquad
W_2=\begin{pmatrix}0.4&-0.2\\0.1&0.2\end{pmatrix}.
$$

Forward calculation:

$$
\begin{aligned}
Z_1&=(1(0.2)+2(0.4),1(-0.1)+2(0.3))=(1,0.5),\\
A_1&=\mathrm{ReLU}(Z_1)=(1,0.5),\\
O&=(1(0.4)+0.5(0.1),1(-0.2)+0.5(0.2))\\
&=(0.45,-0.1).
\end{aligned}
$$

Shift by 0.45; exponentials are $(1,e^{-0.55})\approx(1,0.576950)$.

$$
\begin{aligned}
p&=\frac{(1,e^{-0.55})}{1+e^{-0.55}}\\
&\approx(0.634135591,0.365864409),\\
\mathcal L&=-\log(0.634135591)=\log(1+e^{-0.55})\\
&\approx0.455492481.
\end{aligned}
$$

Define $q=0.365864409$. With $B=1$, $\Delta_2=(-q,q)$. The output weight gradient is

$$
\begin{aligned}
G_2&=A_1^T\Delta_2=\begin{pmatrix}1\\0.5\end{pmatrix}(-q,q)\\
&=\begin{pmatrix}-q&q\\-0.5q&0.5q\end{pmatrix}
\approx\begin{pmatrix}-0.365864&0.365864\\-0.182932&0.182932\end{pmatrix}.
\end{aligned}
$$

Because both hidden preactivations are positive,

$$
\begin{aligned}
\Delta_1&=(-q,q)\begin{pmatrix}0.4&0.1\\-0.2&0.2\end{pmatrix}\odot(1,1)\\
&=(-0.6q,0.1q)=(-0.219519,0.036586),\\
G_1&=X^T\Delta_1
=\begin{pmatrix}1\\2\end{pmatrix}(-0.6q,0.1q)\\
&\approx\begin{pmatrix}-0.219519&0.036586\\-0.439037&0.073173\end{pmatrix}.
\end{aligned}
$$

Bias gradients are $\Delta_1$ and $\Delta_2$ (single sample). SGD with $\eta=0.05$ uses all gradients evaluated at the original weights, then updates simultaneously:

$$
\begin{aligned}
W_1^+&=W_1-0.05G_1
\approx\begin{pmatrix}0.210976&-0.101829\\0.421952&0.296341\end{pmatrix},\\
W_2^+&=W_2-0.05G_2
\approx\begin{pmatrix}0.418293&-0.218293\\0.109147&0.190853\end{pmatrix},\\
b_1^+&\approx(0.010976,-0.001829),\\
b_2^+&\approx(0.018293,-0.018293).
\end{aligned}
$$

Re-evaluating the forward pass with full-precision updated values gives $A_1^+\approx(1.065856,0.489024)$ and $O^+\approx(0.517509,-0.157630)$, so

$$
\mathcal L^+=\log(1+e^{-0.675139078})\approx0.411503913<0.455492481.
$$

The one-step loss reduction is about $0.043988568$. This verifies the descent direction for this particular example; a sufficiently large learning rate need not decrease loss.

中文：对数组逐行计算稳定 Softmax；交叉熵对输出 logits 的偏导为 $(p-Y)/B$。通过链式法则反向传播到每层，逐项计算权重和偏置梯度。数值例题展示一次真实公式计算的 SGD 更新（不是原数据集的一次训练记录）。

### 5.8 Experimental design, preprocessing and controlled ablations | 真实实验设计与单因素消融

**Propagation protocol.** The Gaussian gain-1 zero-bias condition is the matched baseline. For each of three activations, vary only gain (1, sqrt(2), 2), bias (additional -2, +2 at gain 1), or weight geometry (additional orthogonal at gain 1 and zero bias). The number is

$$
3(3+2+1)=18\text{ configurations},\qquad 18\times20=360\text{ trajectories}.
$$

Each trajectory is run to depth 40 and records checkpoints at 1, 5, 10, 20 and 40, yielding $360\times5=1800$ rows. Checkpoints within a trajectory are correlated, not additional independent seeds. The 20 seeds are shared across configurations.

For seed 0, depth 20, zero-bias Gaussian ReLU, [propagation.csv](results/propagation.csv) contains:

| Gain | VJP norm | RMS singular value | Max singular value | Relative rank | Zero gate fraction |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0033034960 | 0.0012112409 | 0.0067201538 | 12 | 0.3125 |
| sqrt(2) | 3.3827799180 | 1.2403106330 | 6.8814375269 | 12 | 0.3125 |
| 2 | 3463.9666361 | 1270.0780882 | 7046.5920275 | 12 | 0.3125 |

Compute the prediction from Section 5.6:

$$
\begin{aligned}
(\sqrt2)^{20}&=2^{10}=1024,\\
0.0033034960137072107\times1024&\approx3.382779918036184,\\
2^{20}&=1048576,\\
0.0033034960137072107\times1048576&\approx3463.966636069052.
\end{aligned}
$$

The measured values agree up to floating-point rounding. The rank remains 12 and the zero-gate fraction corresponds to $0.3125\times32=10$ zero derivatives at that checkpoint layer. This is a controlled verification of scaling, not evidence that every direction is well preserved. Orthogonal and nonzero-bias ablations are separately matched to the same baseline.

**Supervised protocol.** Use the original digits data: 1,797 grayscale 8-by-8 images; 1,347 training and 450 held out by one stratified split (seed 2026). Divide features by 16; then estimate normalization exclusively on training samples. For each feature $j$,

$$
\mu_j=\frac1{N_{\mathrm{tr}}}\sum_i x_{ij},\qquad
s_j=\sqrt{\frac1{N_{\mathrm{tr}}}\sum_i(x_{ij}-\mu_j)^2}.
$$

If $s_j<10^{-8}$, set the denominator to one. Apply $\tilde x_{ij}=(x_{ij}-\mu_j)/s_j$ to train and held-out sets using training statistics only. This avoids held-out leakage through preprocessing.

Training uses three activations at gain 1 and one additional He-gain ReLU at each depth (4 or 12), so there are $2(3+1)=8$ configurations, five seeds each, and $8\times5=40$ runs. In a fixed run, the hidden weights use $\gamma/\sqrt{n_{\mathrm{in}}}$ scaling; output weights use gain one. All biases start at zero and are trainable. No residual connections, normalization layers, dropout, explicit regularization or momentum are used. The fixed 30-epoch schedule at learning rate 0.05 evaluates epochs 0, 1, 5, 10, 20 and 30. There are $\lceil1347/128\rceil=11$ approximately equal minibatches per epoch and $30\times11=330$ SGD steps per run; 240 checkpoint rows are saved.

中文：同一随机种子在同深度实验中共享原始随机数序列，不表示不同增益具有相同权重值。控制实验只改变目标因素；真实训练固定步数、学习率、样本划分及优化器。多个深度检查点不能当作独立样本。

### 5.9 Statistical aggregation and actual paired calculations | 实际数据统计与配对计算

For a metric $m_s$ across $S$ seeds,

$$
\bar m=\frac1S\sum_{s=1}^S m_s,\quad
s_m=\sqrt{\frac{\sum_s(m_s-\bar m)^2}{S-1}}.
$$

For sorted $m_{(1)}\le\cdots\le m_{(20)}$, the sample median is $(m_{(10)}+m_{(11)})/2$. The implementation computes the 25th and 75th percentiles using NumPy's default linear interpolation. IQR is their difference. For example, at depth 20, zero-bias gain-one Gaussian ReLU, the two central observed VJP norms are 0.00036640469009905963 and 0.00037045918880680484. Therefore

$$
\mathrm{median}=\frac{0.00036640469009905963+0.00037045918880680484}{2}=0.00036843193945293223.
$$

This explains the reported rounded value $3.68\times10^{-4}$.

Classification accuracy is $\frac1{N_{\mathrm{te}}}\sum_i\mathbf1_{\{\arg\max_k O_{ik}=y_i\}}$. At depth 12, epoch 30, the five actual paired ReLU runs in [training.csv](results/training.csv) produce these correct-classification counts out of the fixed 450 held-out examples:

| Seed | Gain 1 | Gain sqrt(2) | Difference (correct images) |
|---:|---:|---:|---:|
| 0 | 234 | 418 | 184 |
| 1 | 211 | 408 | 197 |
| 2 | 348 | 419 | 71 |
| 3 | 253 | 412 | 159 |
| 4 | 127 | 420 | 293 |

These counts are reconstructed from archived accuracies. Calculate the mean of each condition:

$$
\begin{aligned}
\bar a_1&=\frac{234+211+348+253+127}{5(450)}
=\frac{1173}{2250}=0.521333333,\\
\bar a_{\sqrt2}&=\frac{418+408+419+412+420}{2250}
=\frac{2077}{2250}=0.923111111.
\end{aligned}
$$

Pair each gain-one run with the corresponding He-gain run; $\delta_s=a_{\sqrt2,s}-a_{1,s}$.

$$
\begin{aligned}
\bar\delta&=\frac{184+197+71+159+293}{2250}\\
&=\frac{904}{2250}=0.401777778.
\end{aligned}
$$

The empirical paired improvement is **40.1778 percentage points**. The paired sample standard deviation computed from the five differences is $0.177056872$, or 17.7057 percentage points. Under a model treating seeds as independent draws conditional on the fixed dataset split, the descriptive standard error is $0.177056872/\sqrt5=0.079182240$ (7.9182 percentage points). The small seed count, fixed dataset and matched hyperparameters limit interpretation: these are not measures of uncertainty across different datasets, a test of causal mediation by Jacobians, or a guarantee of improved performance in other architectures.

中文：从原始数据按种子配对计算真实准确率差异。12 层 ReLU、30 epoch 下，He 增益平均准确率从 52.13% 上升到 92.31%，配对平均差为 40.18 个百分点；应同时报告种子间差异。这个结果只针对当前固定测试集及训练预算。

### 5.10 Central finite differences, complexity and reproducibility | 数值验证、复杂度与复现

For a scalar differentiable $f$ with sufficient smoothness near $x$, Taylor expansions yield

$$
\begin{aligned}
f(x+\varepsilon)&=f(x)+\varepsilon f'(x)+\frac{\varepsilon^2}{2}f''(x)+\frac{\varepsilon^3}{6}f'''(x)+O(\varepsilon^4),\\
f(x-\varepsilon)&=f(x)-\varepsilon f'(x)+\frac{\varepsilon^2}{2}f''(x)-\frac{\varepsilon^3}{6}f'''(x)+O(\varepsilon^4).
\end{aligned}
$$

Subtracting and dividing,

$$
\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}
=f'(x)+\frac{\varepsilon^2}{6}f'''(x)+O(\varepsilon^3).
$$

Thus the central approximation has second-order truncation error in sufficiently smooth neighborhoods; roundoff grows when the step becomes excessively small. For vectors, perturb one input coordinate $e_j$ to obtain the $j$th Jacobian column:

$$
P_{:,j}^{\mathrm{FD}}=\frac{F(x+\varepsilon e_j)-F(x-\varepsilon e_j)}{2\varepsilon}.
$$

For ReLU avoid perturbations across kinks when checking ordinary derivatives.

**Worked example 4 — check the first weight gradient in Section 5.7.** Keep all parameters fixed except $(W_1)_{11}=0.2$. At $\varepsilon=10^{-6}$, the forward loss is

$$
\mathcal L_+=0.455492261944734,\quad
\mathcal L_-=0.455492700982025.
$$

Therefore

$$
G_{1,11}^{\mathrm{FD}}
=\frac{0.455492261944734-0.455492700982025}{0.000002}
\approx-0.2195186455.
$$

The analytic derivative is $-0.6q=-0.219518645393520$. Using unrounded computed losses, the central difference is $-0.219518645372396$, with absolute discrepancy approximately $2.1\times10^{-11}$. This is a worked scalar calculation, not a newly executed test-suite result.

The original [test_experiment.py](test_experiment.py) independently checks the three activation slopes, full small-network Jacobians, every weight and bias of a small classifier, and seeded reproducibility plus rank/VJP bounds. The saved [test log](results/test_log.txt) records four passing tests. The original tolerances are absolute $10^{-9}$ (activation slopes), absolute $10^{-8}$ (Jacobian; NumPy's default relative tolerance also applies to both assert-allclose checks), seven decimal places (scalar parameter gradients), and $10^{-12}$ slack for the VJP bound. [verify_torch.py](verify_torch.py) provides optional PyTorch autograd checks and remains unexecuted in the original environment.

**Computational complexity.** For square width $n$, each diagnostic affine map costs $O(n^2)$; row multiplication by $D_l$ costs $O(n^2)$; dense prefix Jacobian multiplication costs $O(n^3)$; dense SVD at each selected depth costs $O(n^3)$. If $K$ checkpoints are recorded, total cost is $O((L+K)n^3)$, with $O(n^2)$ working matrix storage plus output records, not counting library workspaces. A matrix-free VJP alone costs $O(Ln^2)$ after a forward pass and can avoid an explicit dense Jacobian, but it does not return all singular values. For the classifier with batch size $B$, hidden width $w$, depth $L$, and number of output classes $C$, dense forward/backward cost is $O(B(Lw^2+wC))$ given input width $w$; activations and derivatives require $O(BLw)$ storage, plus parameters and gradients $O(Lw^2+wC)$.

中文：通过泰勒展开说明中心有限差分从何而来，逐项验证反向传播的数学结果，并解释密集 Jacobian 与无矩阵方法的计算成本差异。原有四项 NumPy 检查已通过；独立 PyTorch 验证未运行。可复现的原始实验、CSV、图表与测试记录维持不变。

## 6. Experimental Setup | 实验设置

| Setting | Initialization experiment | Classifier experiment |
|---|---|---|
| Data | one standard-normal input and independent unit VJP direction per seed | scikit-learn digits, 1,797 8×8 images, 10 classes [5] |
| Width | 32 | 64 |
| Hidden depths | 1, 5, 10, 20, 40 (prefix checkpoints) | 4, 12 |
| Activations | sigmoid, ReLU, Softplus | same |
| Gain | 1, sqrt(2), 2; one-factor bias/orthogonal interventions at gain 1 | 1; additionally ReLU sqrt(2) |
| Bias | 0, -2, +2 interventions | initialized to 0; trained |
| Seeds | 0–19 | 0–4 |
| Split | not applicable | fixed stratified split, seed 2026, 1,347 train / 450 held-out |
| Optimization | none | SGD, 30 epochs, learning rate 0.05, 11 approximately equal minibatches per epoch (122–123 samples) |
| Preprocessing | none | divide by 16; standardize using training statistics only |
| Precision | float64 CPU NumPy | float64 CPU NumPy |

Gaussian equal-width weights have element variance $\gamma^2/n$. Orthogonal weights use QR with sign adjustment and equal gain. Initialization configurations: 9 gain settings, 6 nonzero-bias settings, 3 orthogonal settings, 20 seeds each; 360 trajectories, 1,800 depth measurements. Classifier configurations: 8 × 5 seeds = 40 runs, six evaluation epochs each. No hyperparameter search or test-set-driven stopping was used. Accuracy SD reflects initialization/training-order variability on one split, not uncertainty across datasets. Dataset is bundled locally; no download needed.

中文：固定划分避免训练/测试泄露；统计不同随机初始化的波动，注意所有训练实验共享同一测试划分。实验不是对 MNIST 或 Transformer 的实证。

## 7. Results | 实际实验结果

The following results were generated by running the included experiment. Full individual measurements: [propagation.csv](results/propagation.csv), [training.csv](results/training.csv); aggregate statistics and library versions: [summary.json](results/summary.json).

### 7.1 Initialization — common gain 1, zero bias, Gaussian weights

| Activation | Depth | Median VJP norm | IQR | Median RMS singular value | Median relative rank |
|---|---:|---:|---:|---:|---:|
| sigmoid | 5 | 6.763e-04 | [5.118e-04, 7.416e-04] | 6.292e-04 | 32 |
| sigmoid | 20 | 1.778e-13 | [1.133e-13, 2.126e-13] | 2.080e-13 | 25 |
| sigmoid | 40 | 4.357e-26 | [1.945e-26, 5.884e-26] | 5.155e-26 | 18 |
| relu | 5 | 1.748e-01 | [1.302e-01, 2.230e-01] | 1.835e-01 | 13.5 |
| relu | 20 | 3.684e-04 | [1.879e-04, 1.086e-03] | 6.077e-04 | 11 |
| relu | 40 | 2.354e-07 | [7.963e-08, 7.804e-07] | 2.879e-07 | 8.5 |
| softplus | 5 | 4.235e-02 | [3.450e-02, 6.234e-02] | 4.884e-02 | 32 |
| softplus | 20 | 3.659e-06 | [2.211e-06, 6.502e-06] | 4.732e-06 | 22 |
| softplus | 40 | 7.952e-12 | [4.806e-12, 2.314e-11] | 1.297e-11 | 14 |

### 7.2 Supervised training — epoch 30

| Activation | Hidden layers | Gain | Held-out accuracy, mean ± SD | Train loss, mean ± SD | Initial first-layer gradient, mean |
|---|---:|---:|---:|---:|---:|
| sigmoid | 4 | 1.000 | 11.87% ± 2.19 pp | 2.3013 ± 0.0003 | 3.744e-03 |
| sigmoid | 12 | 1.000 | 10.18% ± 0.10 pp | 2.3026 ± 0.0000 | 3.484e-08 |
| relu | 4 | 1.000 | 94.31% ± 0.46 pp | 0.0625 ± 0.0069 | 1.960e-01 |
| relu | 12 | 1.000 | 52.13% ± 17.68 pp | 1.2383 ± 0.4843 | 7.070e-03 |
| softplus | 4 | 1.000 | 91.16% ± 0.96 pp | 0.1506 ± 0.0126 | 1.135e-01 |
| softplus | 12 | 1.000 | 9.91% ± 0.25 pp | 2.3042 ± 0.0006 | 7.113e-04 |
| relu | 4 | 1.414 | 94.58% ± 0.51 pp | 0.0323 ± 0.0035 | 6.429e-01 |
| relu | 12 | 1.414 | 92.31% ± 1.15 pp | 0.0079 ± 0.0056 | 4.186e-01 |

![Measured propagation with median and IQR](results/propagation.svg)

![Measured digits learning curves](results/training.svg)

All four NumPy numerical tests passed; see [test log](results/test_log.txt). PyTorch verification is supplied but unexecuted.

中文：在相同增益的初始化对照中，Sigmoid 梯度衰减极强，Softplus 居中，ReLU 相对缓和。深层训练中 He 增益显著提高本实验 ReLU 分类准确率。

## 8. Ablation Study | 消融实验

| Activation | Gain | Bias | Weight | Median VJP at depth 40 | Median relative rank | Median small-derivative rate |
|---|---:|---:|---|---:|---:|---:|
| sigmoid | 1.000 | 0 | gaussian | 4.357e-26 | 18 | 0.00% |
| sigmoid | 1.414 | 0 | gaussian | 5.089e-21 | 17 | 0.00% |
| sigmoid | 2.000 | 0 | gaussian | 1.669e-16 | 16 | 0.00% |
| relu | 1.000 | 0 | gaussian | 2.354e-07 | 8.5 | 51.56% |
| relu | 1.414 | 0 | gaussian | 2.469e-01 | 8.5 | 51.56% |
| relu | 2.000 | 0 | gaussian | 2.589e+05 | 8.5 | 51.56% |
| softplus | 1.000 | 0 | gaussian | 7.952e-12 | 14 | 0.00% |
| softplus | 1.414 | 0 | gaussian | 6.385e-03 | 9 | 6.25% |
| softplus | 2.000 | 0 | gaussian | 1.646e+05 | 8.5 | 51.56% |
| sigmoid | 1.000 | -2 | gaussian | 8.394e-40 | 17 | 0.00% |
| sigmoid | 1.000 | 2 | gaussian | 5.927e-37 | 12 | 0.00% |
| relu | 1.000 | -2 | gaussian | 0.000e+00 | 0 | 100.00% |
| relu | 1.000 | 2 | gaussian | 1.537e-04 | 12.5 | 31.25% |
| softplus | 1.000 | -2 | gaussian | 2.097e-37 | 17 | 0.00% |
| softplus | 1.000 | 2 | gaussian | 8.317e-06 | 13 | 3.12% |
| sigmoid | 1.000 | 0 | orthogonal | 7.312e-26 | 32 | 0.00% |
| relu | 1.000 | 0 | orthogonal | 3.363e-07 | 9 | 48.44% |
| softplus | 1.000 | 0 | orthogonal | 1.263e-11 | 30 | 0.00% |

The gain experiment shows contraction at gain 1, substantially improved ReLU propagation at sqrt(2), and explosion at gain 2. The bias experiment shows that sigmoid gradients contract more under both shifts, Softplus strongly contracts for negative bias, and ReLU with negative bias produces zero Jacobians by depth 40 in these runs. Orthogonal gain-1 initialization improves relative numerical rank for sigmoid and Softplus without restoring the absolute singular-value scale. Therefore relative rank alone is insufficient. For deep ReLU, a higher gain may restore typical magnitude while inactive gates still constrain rank.

中文：消融严格区分增益、偏置与正交初始化，不能将任一单项改善解释为普遍消除梯度消失。增益过大导致爆炸，正交结构改善某些相对谱性质，但不能消除激活导数缩放。

## 9. Discussion | 讨论与局限性

The depth-40 median sigmoid small-derivative fraction under gain 1 is zero even though its VJP is extremely small: repeated slopes bounded by 1/4, not solely extreme saturation, explain contraction. ReLU with gain sqrt(2) has a median relative numerical rank far below width 32. This illustrates the gap between typical norm preservation and dynamical isometry. Digits experiments suggest initialization and activations can influence finite-budget trainability, but different gains also affect activation magnitudes and effective step sizes, so results do not establish mediation by Jacobians alone.

Limitations: small width and sample of seeds; single stratified dataset split; no tuning or matching of optimizer and effective learning rates; only plain MLPs; no confidence intervals for population generalization; fixed output VJP direction per trajectory; measured gate fractions only at checkpoint layer; relative-rank criterion is threshold dependent; very large gain can yield numerical saturation/underflow; exact SVD is costly at scale. The Gaussian independence approximation is not exact, and the classification experiments do not separately intervene on bias or orthogonality. No Transformer or large-scale training results are claimed. PyTorch cross-framework verification remains pending.

Future work: evaluate repeated splits and wider networks, log-slope confidence intervals and paired effect estimates, study residual blocks and normalization, then integrate JVP/VJP randomized spectral estimation into Transformer optimization and calibration research. Establish a causal link between diagnostic spectra and learning by matched effective-step-size controls.

中文：结论限制于小型 MLP、固定数据划分、固定训练超参数。后续应独立控制有效学习率、宽度及残差连接，利用矩阵自由谱估计研究 Transformer。不能将当前实验外推为所有深度模型的最优激活函数。

## 10. Conclusion | 结论

The exact chain-rule derivation explains why repeated activation and weight Jacobians govern signal propagation. Numerical evidence confirms that activation choice alone is not sufficient: weight gain, bias, and spectrum substantially alter propagation. He scaling is effective for the particular ReLU models studied but does not guarantee full-spectrum isometry. The repository provides reproducible training and spectral metrics, explicit proof assumptions, and transparent limits, establishing a foundation for more demanding research rather than a claim of publication-ready novelty.

中文：本研究建立了从数学定义、逐步推导、严格证明、数值例题到真实实验和消融的完整训练链条。实验支持合理初始化对深层 ReLU 训练的重要性，但不证明全谱稳定或普遍最佳性能。

## 11. References | 学术参考文献

1. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS, PMLR 9, 249–256. https://proceedings.mlr.press/v9/glorot10a.html
2. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification. ICCV. https://arxiv.org/abs/1502.01852
3. Schoenholz, S. S., Gilmer, J., Ganguli, S., & Sohl-Dickstein, J. (2017). Deep Information Propagation. ICLR. https://arxiv.org/abs/1611.01232
4. Pennington, J., Schoenholz, S. S., & Ganguli, S. (2017). Resurrecting the sigmoid in deep learning through dynamical isometry: theory and practice. NeurIPS. https://arxiv.org/abs/1711.04735
5. scikit-learn, Optical recognition of handwritten digits dataset. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

---

## Reproduce | 复现实验

From this directory with Python 3.12 (CPU):

    python -m pip install -r requirements.txt
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
    python -m unittest -v test_experiment
    # Optional independent check:
    python -m pip install torch
    python verify_torch.py

Executed versions: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8, scikit-learn 1.8.0. Exact results may vary slightly by numerical-library version, CPU and BLAS implementation. The full CSV files record per-seed observations.

