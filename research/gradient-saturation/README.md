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

## 5. Methodology | 方法

A. Compute exact layerwise Jacobians in NumPy, along with VJP norms using seeded independent unit output directions, RMS and maximum singular values, relative numerical rank, activation RMS, and rates of derivatives smaller than 0.01 or equal to zero. The latter separates numerical/exact zeros from small slopes; it is not a complete definition of saturation.

B. Train plain MLPs using manual backpropagation and stable log-softmax cross entropy. No skips, normalization, regularization, or momentum are included; this isolates depth and activation effects. The SGD updates are $W\leftarrow W-\eta\nabla_W\mathcal L$, $b\leftarrow b-\eta\nabla_b\mathcal L$.

C. Compare one-factor changes against the Gaussian gain-1 zero-bias baseline at matched seeds. Separate training comparison adds He-gain ReLU. Pairing shares the initial random-number stream between conditions of same depth, not identical parameter values across gains.

D. Check activation slopes, full Jacobians and parameter gradients with central differences, $(f(x+\epsilon)-f(x-\epsilon))/(2\epsilon)$, $\epsilon=10^{-6}$. Provide an independent optional PyTorch autograd script; it was not executed because PyTorch was unavailable in the original environment.

中文：NumPy 手工实现前向、反传及精确 SVD；采用固定随机种子的单因素实验与真实分类训练，额外提供 PyTorch 验证脚本。四项实际执行的数值检查均通过。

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

