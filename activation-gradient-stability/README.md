# Mathematical and Experimental Analysis of Activation Functions, Gradient Propagation, and Numerical Stability in Deep Neural Networks

# 深度神经网络中激活函数、梯度传播与数值稳定性的数学及实验研究

**Research status / 研究状态:** reproducible preliminary study, 2026-12-24. The completed evidence consists of a floating-point experiment, finite-difference mathematical verification, a 135-run handwritten-digits MLP study, 30 full-parameter curvature probes, and 108 small Transformer Jacobian probes. **MNIST, Fashion-MNIST and independent PyTorch verification are provided as runnable extensions, not completed experiments.** No claim of publication or novel state-of-the-art performance is made.

This report follows the supplied **11 manuscript sections** (ten research sections plus References), incorporating mathematical definition, symbols, derivation, intermediate calculations, proof, worked examples, NumPy implementation, independent PyTorch verification protocol, experimental analysis, and limitations.

## 1. Abstract | 研究摘要

Gradient propagation in deep networks depends jointly on the nonlinear activation, weight scale, network depth, and normalization. Numerical overflow is a distinct failure mode: a mathematically well-defined gradient can be computed incorrectly in finite precision. We separate these mechanisms with a common experimental framework. We derive layer Jacobians, logit-space and parameter-space Hessians, variance-preserving initialization, and stable logit-space losses. A controlled factorial MLP pilot on the 8×8 scikit-learn digits dataset compares five nonlinearities, three initializations and three depths across three paired seeds. A matrix-free finite-difference Lanczos diagnostic is checked against explicit Hessians in small nonlinear networks. Finally, a small single-head Transformer encoder isolates GELU, SiLU, SwiGLU, residual connections and LayerNorm placement. The pilot found strong sigmoid gradient attenuation with increasing depth under Xavier initialization and much larger Jacobian RMS for He-initialized deep ReLU. Stable shifted Softmax avoids overflow but cannot reverse prior FP16 quantization. Transformer results reveal interacting effects, not a universal ranking of activation functions.

本研究将数学意义上的梯度消失/爆炸与浮点运算造成的数值不稳定区分开来。通过推导激活函数、Jacobian、Hessian、初始化方差和稳定损失函数，并采用统一随机种子开展对照实验，研究它们如何共同影响深层模型的可训练性。已实际完成 135 次 digits MLP 训练、30 次小型网络曲率实验和 108 次 Transformer 初始化梯度传播实验。MNIST、Fashion-MNIST 及 PyTorch 独立验证为后续可复现实验，尚无已运行的结果。

## 2. Introduction | 研究背景与问题

The same activation may work well in a shallow network but poorly in a deep one. This is not explained by its derivative alone: a derivative is multiplied by a weight matrix at every layer. Parameter curvature further constrains safe optimization steps. Numerical precision, meanwhile, may destroy the information needed by even a correct mathematical formula.

同一种激活函数在浅层和深层网络中的效果可能完全不同。原因不仅是导数大小，还有权重矩阵的谱性质、深度、归一化以及有限精度运算。研究目的不是简单评选最好的激活函数，而是明确在什么条件下梯度稳定、为什么稳定，以及如何测量。

Research questions / 科研问题:

- **RQ1:** Which mathematical mechanisms distinguish saturation, Jacobian contraction, negative curvature, and finite-precision errors? 如何区分饱和、Jacobian 收缩、负曲率和浮点误差？
- **RQ2:** How do activation, initialization and depth interact in a controlled MLP study? 激活函数、初始化和深度如何交互影响训练？
- **RQ3:** Can finite-difference HVP and Lanczos approximate extremal curvature without building a dense Hessian? 无矩阵 HVP 与 Lanczos 能否估计极端曲率？
- **RQ4:** How do normalization placement, residual paths and FFN gates affect Transformer input-to-output gradient transmission? Transformer 的归一化位置、残差路径和门控如何改变梯度传播？

Hypotheses / 待检验假设: H1: under comparable weight scales, sigmoid tends to attenuate gradients as depth increases. H2: He initialization better preserves ReLU second moments than unit-scale square Xavier matrices under the mean-field assumptions. H3: residual connections provide an identity route, but may still amplify gradients. H4: shifted computations improve arithmetic stability without restoring lost input precision. These are conditional hypotheses, not universal theorems about trained networks.

## 3. Related Work | 相关论文与研究方法

- Glorot and Bengio [1] connect activation saturation and layer Jacobian singular values to initialization and optimization. He et al. [2] derive rectifier-specific initialization.
- Pennington et al. [3] emphasize the full singular-value distribution rather than just an average scale. Their specialized initialization results also caution against claiming that every deep sigmoid architecture must fail.
- Hendrycks and Gimpel [4] define GELU using the Gaussian CDF. Ramachandran et al. [5] study Swish, whose unit-beta form is SiLU.
- Vaswani et al. [6] introduce attention-based Transformer layers; Shazeer [7] examines gated FFN alternatives including SwiGLU. Xiong et al. [8] investigate the role of LayerNorm placement.
- MNIST [9] and Fashion-MNIST [10] are selected for a subsequent controlled image-classification benchmark.

本研究继承以上工作中的方差传播、动力学等距性、平滑激活、门控网络和归一化位置分析；新增的是一个统一的、可复现的小规模诊断流程，将算术误差、Jacobian 谱、完整参数 Hessian、训练曲线和 Transformer 消融联系起来。该组合属于研究训练与探索性复现实验，不声称提出了文献中未有的新理论。

## 4. Mathematical Foundation | 数学基础与完整推导

### 4.1 Notation, limits, continuity and derivatives | 数学符号、极限与连续

| Symbol | Definition |
|---|---|
| $h_l\in\mathbb R^{d_l}$ | layer output / 第 l 层输出列向量 |
| $z_l=W_l h_{l-1}+b_l$ | preactivation / 激活前向量 |
| $W_l\in\mathbb R^{d_l\times d_{l-1}}$ | weight matrix (the implementation stores its transpose for row batches) |
| $D_l=\operatorname{diag}(f'(z_l))$ | diagonal derivative matrix / 导数对角矩阵 |
| $J_l=\partial h_l/\partial h_{l-1}$ | layer Jacobian / 层 Jacobian |
| $\theta\in\mathbb R^P$ | flattened trainable parameters / 参数 |
| $g=\nabla_\theta L,\ H=\nabla_\theta^2L$ | gradient and Hessian |
| $\|\cdot\|_2$ | Euclidean norm for vectors, induced spectral norm for matrices |
| $\sigma_i(J)$ | singular values; not generally eigenvalues |
| $\lambda_i(H)$ | eigenvalues of a symmetric Hessian |

A continuous function satisfies $\lim_{h\to0}f(x+h)=f(x)$; a derivative exists when $\lim_{h\to0}(f(x+h)-f(x))/h$ is finite and unique. Differentiability implies continuity: write $f(x+h)-f(x)=h[(f(x+h)-f(x))/h]$ and take the limit. The converse fails at the ReLU kink. At zero, both one-sided function limits equal zero, but the left derivative is zero and the right derivative is one. Our implementation chooses derivative zero at the kink; Hessian statements are restricted to differentiable regions.

连续不一定可微；ReLU 在零点连续但不可微。代码选择零点导数为 0，这是一项计算约定并非经典导数存在的证明。

### 4.2 Activation functions | 激活函数、极限和导数

| Activation | $f(z)$ | $f'(z)$ | Limits $z\to-\infty,+\infty$ |
|---|---|---|---|
| Sigmoid | $s=(1+e^{-z})^{-1}$ | $s(1-s)$ | 0, 1 |
| Tanh | $\tanh z$ | $1-\tanh^2z$ | -1, 1 |
| ReLU | $\max(0,z)$ | $\mathbf 1_{z>0}$ away from 0 | 0, $+\infty$ |
| GELU | $z\Phi(z)$ | $\Phi(z)+z\varphi(z)$ | 0, $+\infty$ |
| SiLU | $zs(z)$ | $s+zs(1-s)$ | 0, $+\infty$ |

$\Phi(z)=\int_{-\infty}^z\varphi(t)dt$, $\varphi(t)=e^{-t^2/2}/\sqrt{2\pi}$. The GELU negative-tail limit follows from $|z|\Phi(z)\leq \varphi(z)$ for $z<0$ (Gaussian tail bound, obtained by integrating $|t|\varphi(t)$ for $t\leq z$). The SiLU negative tail has magnitude at most $|z|e^z\to0$.

Sigmoid differentiation:
$$s'(z)= -(1+e^{-z})^{-2}(-e^{-z})=\frac{e^{-z}}{(1+e^{-z})^2}.$$
$$s(1-s)=\frac{1}{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}=s'(z).$$
$$s''(z)=s'(z)(1-s)-ss'(z)=s(1-s)(1-2s).$$
Because $s(1-s)=\frac14-(s-\frac12)^2$, $0<s'\leq1/4$.

Tanh: differentiating $(e^z-e^{-z})/(e^z+e^{-z})$ gives $4/(e^z+e^{-z})^2=1-\tanh^2z$; $f''=-2f(1-f^2)$.

For GELU, the fundamental theorem of calculus gives $\Phi'=\varphi$, while $\varphi'=-z\varphi$. By the product rule,
$$f'=\Phi+z\varphi,\qquad f''=\varphi+\varphi+z(-z\varphi)=(2-z^2)\varphi.$$
For SiLU,
$$f''=2s'+zs''=s(1-s)[2+z(1-2s)].$$

平滑函数的二阶导数可用于精确 Hessian 推导，但平滑不意味着梯度一定稳定。ReLU 可以产生大量零斜率方向；GELU 和 SiLU 的导数在某些输入上也可能是负数或大于 1。

**Example 1 / 例 1: sigmoid saturation.** At $z=5$, $s=0.993307$ and $s'=0.006648$. If ten scalar layers have local derivative 0.006648 and weight 1, the chain factor is $(0.006648)^{10}\approx1.69\times10^{-22}$. At $z=0$, even the maximal derivative yields $(1/4)^{10}=9.537\times10^{-7}$. This is a controlled local calculation, not a claim about all weights or real trained activations.

### 4.3 Jacobian and gradient propagation | Jacobian 与反向传播

For each component $h_{l,i}=f(\sum_j W_{l,ij}h_{l-1,j}+b_{l,i})$,
$$\frac{\partial h_{l,i}}{\partial h_{l-1,j}}=f'(z_{l,i})W_{l,ij},\quad J_l=D_lW_l.$$
Applying the chain rule,
$$J_{1:L}=J_LJ_{L-1}\cdots J_1,$$
$$g_{l-1}=J_l^\top g_l=W_l^\top D_lg_l,\qquad g_0=J_{1:L}^\top g_L.$$
Here $g_l=\partial L/\partial h_l$, whereas $g=\nabla_\theta L$ is a parameter gradient. The distinction is important when interpreting experiment metrics.

**Proof of the spectral bound / 谱范数上界证明.** By definition $\|Av\|_2\leq\|A\|_2\|v\|_2$. Apply the inequality consecutively to each product, then maximize over unit vectors:
$$\|J_{1:L}\|_2\leq\prod_{l=1}^L\|J_l\|_2
\leq\prod_{l=1}^L\left(\max_i|f'(z_{l,i})|\right)\|W_l\|_2.$$
Thus if every factor is at most $\rho<1$, the upper bound is $\rho^L$. A large upper bound does not prove explosion, because singular-vector orientations can cancel or contract.

**Example 2 / 例 2: two-layer vector network.** Choose $W_1=\operatorname{diag}(2,1)$, $z_1=(0,0)$ for sigmoid and $D_1=0.25I$; choose $W_2=\left[\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right]$, positive ReLU preactivations and $D_2=I$. Biases can enforce the stated preactivations. Then
$$J_1=\begin{bmatrix}.5&0\\0&.25\end{bmatrix},\quad J_2=\begin{bmatrix}1&1\\0&2\end{bmatrix},$$
$$J=J_2J_1=\begin{bmatrix}.5&.25\\0&.5\end{bmatrix}.$$
For $g_2=(1,-1)^\top$, $g_0=J^\top g_2=(.5,-.25)^\top$. Its norm is $\sqrt{.3125}=.5590$, compared with $\sqrt2=1.4142$ at the output; attenuation factor .3953. $J^\top J=\left[\begin{smallmatrix}.25&.125\\.125&.3125\end{smallmatrix}\right]$ has eigenvalues approximately .41010 and .15240; singular values .6404 and .3904. Inspecting only eigenvalues of $J$ (both .5) would miss the maximum singular value.

### 4.4 Softmax, cross-entropy, Hessian | 分类损失函数与曲率

Let $p_i=e^{z_i}/\sum_j e^{z_j}$ and one-hot label $y$ with $\sum_i y_i=1$. Then $L=-\sum_i y_i\log p_i=-y^\top z+\log\sum_j e^{z_j}$. Differentiating yields $\partial L/\partial z_i=p_i-y_i$. Quotient differentiation gives
$$\frac{\partial p_i}{\partial z_j}=\frac{\delta_{ij}e^{z_i}\sum_k e^{z_k}-e^{z_i}e^{z_j}}{(\sum_k e^{z_k})^2}
=p_i(\delta_{ij}-p_j).$$
$$H_z=\operatorname{diag}(p)-pp^\top.$$
For any $v$,
$$v^\top H_zv=\sum_i p_iv_i^2-(\sum_i p_iv_i)^2=\sum_i p_i(v_i-\bar v)^2\geq0.$$
This is a positive semidefinite covariance matrix. The all-ones vector is null due to common-offset invariance.

Let $J_z=\partial z/\partial\theta$. The exact parameter Hessian is
$$H_\theta=J_z^\top H_zJ_z+\sum_i(p_i-y_i)\nabla_\theta^2z_i.$$
Derivation: differentiate $\nabla_\theta L=\sum_i(\partial L/\partial z_i)\nabla_\theta z_i$ using the product and chain rules. The first term is generalized Gauss–Newton (PSD); the second can be indefinite. Convexity in the logits does not imply convexity in neural-network parameters.

**Example 3 / 例 3: softmax Hessian.** For logits $(0,0,0)$, $p=(1/3,1/3,1/3)$. Then $H_z=\frac19\left[\begin{smallmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{smallmatrix}\right]$, eigenvalues $(0,1/3,1/3)$. For $v=(1,-1,0)$, $Hv=(1/3,-1/3,0)$ and $v^\top Hv=2/3$.

**Example 4 / 例 4: negative parameter curvature.** Let $L=\frac12(\tanh(wx+b)-t)^2$, $x=1.3,t=-.3,(w,b)=(.7,-.2)$. Set $a=(x,1)^\top,z=\theta^\top a=.71,h=\tanh z=.610677$.
$$d=1-h^2=.627074,\quad d'=-2hd=-.765879.$$
$$\nabla L=(h-t)d\,a,\quad H=[d^2+(h-t)d']aa^\top.$$
Coefficient $=.39322-.69747=-.304247$ (rounded). Hence $H\approx\left[\begin{smallmatrix}-.514177&-.395521\\-.395521&-.304247\end{smallmatrix}\right]$; eigenvalues approximately $(-.818423,0)$. The first term alone is PSD but omits negative curvature.

For a local quadratic near a stationary point, gradient descent error evolves as $e_{t+1}=(I-\eta H)e_t$. Along an eigenvector it multiplies by $1-\eta\lambda$. Positive curvature is stable when $0<\eta\lambda<2$; negative curvature at a saddle expands for positive learning rates. The condition is local and does not guarantee stability during nonlinear, stochastic training. 数学上 Hessian 的特征值给出局部曲率，不能将二次函数结论简单推广为 Transformer 的全局安全学习率。

### 4.5 Initialization | 初始化的方差推导

For independent zero-mean weights with variance $s_w^2$ and independent inputs with second moment $q$, $z_i=\sum_{j=1}^{n}w_{ij}h_j$ has $E[z_i^2]\approx n s_w^2 q$. With a symmetric preactivation distribution,
$$E[\operatorname{ReLU}(z)^2]=\tfrac12 E[z^2].$$
Setting the output second moment equal to $q$ yields $n s_w^2/2=1$, or $s_w^2=2/n$ (He). Xavier uses $s_w^2=2/(n+m)$ to balance forward and backward fan scales in a linearized model. Orthogonal uses $W=UV^\top$ from a thin SVD of a Gaussian matrix, with gain 1 here. Rectangular matrices are semi-orthogonal, and activations can destroy isometry.

Mean-field gradient propagation likewise suggests a squared-norm multiplier determined by weight scale times $E[f'(z)^2]$ (and width ratios). This relies on independence, equal variance, and distributional assumptions; it is not an exact finite-width theorem. For unit-width ratio, unit-variance scale and sigmoid, $E[s'^2]\leq1/16$, consistent with strong contraction. For symmetric ReLU and He scale, $2E[f'^2]=1$ in the idealized model.

### 4.6 Stable arithmetic | 稳定计算方法

Stable binary cross-entropy from logits:
$$L(z,y)=\log(1+e^z)-yz=\max(z,0)-yz+\log(1+e^{-|z|}).$$
For $z\geq0$ factor $e^z$ out of $1+e^z$; for $z<0$, $e^z=e^{-|z|}$. The exponent argument is nonpositive in the final formula. In code, use logaddexp and choose the sign according to the binary label. Stable derivative $s'=u/(1+u)^2,\ u=e^{-|z|}$ avoids subtraction of nearly equal values, but underflow persists if the true value is too small.

With $m=\max_i z_i$, $p_i=e^{z_i-m}/\sum_j e^{z_j-m}$, derived by dividing numerator and denominator by $e^m$. Stable CE is
$$L=\log\sum_i e^{z_i-m}-(z_y-m).$$
This also avoids catastrophic subtraction of large common offsets in the final loss.

**Example 5 / 例 5: shifted Softmax.** $(1000,1001,1002)$ becomes $(-2,-1,0)$; $e^{-2}=.135335$, $e^{-1}=.367879$, sum $1.503215$. Probabilities $(.090031,.244728,.665241)$; for the third class, loss $\log(1.503215)\approx.407606$. Direct FP32 exponentiation overflows. At offset 10000 in FP16 the gaps are lost before Softmax, so all three quantized inputs become equal; shift cannot restore the original probabilities.

### 4.7 Transformer FFN and LayerNorm | 前沿扩展数学

For token matrix $X\in\mathbb R^{T\times d}$,
$$Q=XW_Q,\ K=XW_K,\ V=XW_V,\ A=\operatorname{softmax}_{row}(QK^\top/\sqrt d),\quad F_{attn}(X)=AVW_O.$$
The ordinary FFN is $F(X)=f(XW_1)W_2$. SwiGLU is $F(X)=[\operatorname{SiLU}(XW_a)\odot XW_b]W_o$. For a single column-vector token $x$, using column-oriented weights $A,B,C$, let $u=Ax,v=Bx$. Componentwise product rule yields
$$J_{\mathrm{SwiGLU}}=C[\operatorname{diag}(v)\operatorname{diag}(\operatorname{SiLU}'(u))A+\operatorname{diag}(\operatorname{SiLU}(u))B].$$
The multiplicative gate introduces a second gradient route and can amplify or attenuate depending on the gate distribution.

LayerNorm with unit affine scale and zero bias: define $P=I-\mathbf1\mathbf1^\top/d$, $c=Px$, $r=\sqrt{c^\top c/d+\epsilon}$, $\mathrm{LN}(x)=c/r$. Differential:
$$dc=Pdx,\quad dr=c^\top Pdx/(dr)\ \text{(where denominator is dimension }d\text{ times scalar }r).$$
Equivalently, unambiguously, $\mathrm{d}r=(c^\top P\,\mathrm{d}x)/(d\,r)$.
$$J_{LN}=P/r-cc^\top/(d r^3).$$
The mean direction is null. The centered radial direction has eigenvalue $\epsilon/r^3$; directions perpendicular to both have eigenvalue $1/r$. Hence normalization can strongly amplify when variance is tiny.

Pre-LN residual: $Y=X+F(\mathrm{LN}(X))$, so $J_Y=I+J_FJ_{LN}$. Post-LN: $Y=\mathrm{LN}(X+F(X))$, so $J_Y=J_{LN}(I+J_F)$. These are different products. If $\|B\|_2<1$, triangle and reverse-triangle inequalities give $(1-\|B\|_2)\|v\|\leq\|(I+B)v\|\leq(1+\|B\|_2)\|v\|$. Identity shortcuts facilitate propagation but do not guarantee near-unit singular values over many blocks.

## 5. Methodology | 研究方法与详细计算流程

### 5.1 Overall methodology: four research stages | 四阶段研究路线

| Stage | Input and operation | Output / acceptance criterion |
|---|---|---|
| I — mathematical foundation | Derive and verify activation derivatives, logit CE, extreme-input floating-point assays | finite-difference error below $10^{-6}$ for smooth test points; report both finite and incorrect arithmetic |
| II — Jacobian/Hessian analysis | Calculate layerwise derivatives and Jacobian SVD; explicit small Hessians and finite-difference HVP/Lanczos | gradient finite-difference agreement; report signed eigenvalues and Ritz error |
| III — dataset experiment | factorial activation × initialization × depth on digits; later MNIST & Fashion-MNIST | keep every seed, curve, final accuracy, failure flags, layer gradient and slope diagnostics |
| IV — Transformer | 3 FFN variants × 3 normalization placements × 2 residual choices × 2 depths × 3 seeds | Jacobian singular spectrum and cotangent gain; future task-trained confirmation |

### 5.2 Stage I: verification and numerical stress protocol | 数学验证与数值稳定性实验

1. Choose float64 baseline and smooth scalar inputs $[-3,-1,.4,1,3]$. Compute closed-form $f'$ for each activation. Exclude the ReLU kink explicitly.
2. For each input, compute the central difference $f'_{FD}=[f(z+h)-f(z-h)]/(2h)$, $h=10^{-5}$. Taylor expansion yields truncation error $O(h^2)$ when the third derivative is bounded; finite precision also causes cancellation at very small $h$.
3. Compute maximum absolute error $\max_i|f'(z_i)-f'_{FD}(z_i)|$; require it below $10^{-6}$. Then repeat for every scalar parameter of a two-hidden-layer GELU MLP and its input Jacobian. This independently checks hand-coded backpropagation using numerical differentiation.
4. Verify the logit Hessian via numerical differentiation of Softmax and check binary CE HVP using $[g(\theta+hv)-g(\theta-hv)]/(2h)$. Verify the exact nonlinear scalar Hessian including the second derivative of the model. Log errors even when small.
5. Quantize scalar $z\in\{-1000,-100,-20,0,20,100,1000\}$ to FP16/32/64 before any arithmetic. Compare direct versus logaddexp Softplus and BCE. Use the deliberately wrong label for nonzero extreme logits to test high-loss behavior; save infinities/zeros, not only successful numbers.
6. For multiclass logits $(c,c+1,c+2)$, use $c\in\{0,100,1000,10000\}$. Compare direct and shifted Softmax. Separate arithmetic error $E_a=\|p_{stable,dtype}-p_{64}(\mathrm{quantize}(z))\|_\infty$ from quantization error $E_q=\|p_{64}(\mathrm{quantize}(z))-p_{64}(z)\|_\infty$.
7. Measure finite-output flag and actual probability vectors. Example: for FP16 offset 10000, $E_q=.331908$ even with shifted arithmetic error only about $8.14\times10^{-5}$. A finite number need not be accurate.

计算步骤：先定义同一个高精度参考值，再对输入进行量化；在完全相同的量化值上比较朴素和稳定算法，从而分离算法误差与数据表示误差。每一步保存实际数值，而不是通过最终是否为 NaN 单独判断稳定。

### 5.3 Stage II: layer Jacobian, Hessian and matrix-free Lanczos | 矩阵微分与曲率实验

For the row-batched NumPy convention, hidden layer output is $H_l=f(H_{l-1}W_l+b_l)$ with $W_l$ transposed relative to Section 4. Let $\Delta_l$ be the derivative with respect to preactivation. For batch size $B$, begin at output logits with $\Delta_{L+1}=(P-Y)/B$. Compute
$$G_{W_l}=H_{l-1}^\top\Delta_l,\quad G_{b_l}=\mathbf1^\top\Delta_l,\quad
\Delta_{l-1}=(\Delta_l W_l^\top)\odot f'(Z_{l-1}).$$
Do not divide by batch size a second time. For one fixed training sample, form the hidden-output Jacobian via repeated multiplication, then compute SVD:

- $\sigma_{\max}$: largest amplification direction.
- RMS $\sqrt{\sum_i\sigma_i^2/r}$, $r=\min(d_\text{input},d_\text{hidden})$: average scale across returned singular values.
- $\sigma_{\min}$: smallest returned singular value, and share below $10^{-6}$. A rectangular map from 64 inputs to 32 hidden units additionally has input null directions not listed by thin SVD.
- $R_g=\|G_{W_1}\|_F/(\|G_{W_L}\|_F+10^{-300})$: first versus last hidden **weight** gradient norm, not output cotangent gain. A ratio near 1 may occur even when both norms are tiny.
- $\sqrt{\operatorname{mean}\Delta_l^2}$, $\operatorname{mean}|f'(Z_l)|$, share $|f'|<.01$, preactivation RMS: separate actual backpropagation magnitude and saturation.

For curvature, build a small MLP with input dimension 3, hidden width 4, depth 2 or 8, 10-class output, 12 synthetic input-label pairs and Xavier initialization. Use small random biases to reduce exact ReLU kinks. Flatten all parameters to $\theta$, with $P=86$ for depth 2 and $P=206$ for depth 8 (weights and biases). At initialization:

1. Evaluate the analytic full parameter gradient $g(\theta)$.
2. For each unit coordinate vector $e_j$, evaluate $g(\theta+he_j)$ and $g(\theta-he_j)$ with $h=10^{-5}$. Set column $j$ of $\widehat H$ to their centered difference. Record $\max|\widehat H-\widehat H^\top|$ before symmetrizing. If a ReLU branch changes, the finite-difference Hessian need not approximate a classical Hessian; check asymmetry and repeat steps at smaller h in further work.
3. Symmetrize and compute all signed eigenvalues using eigh. Record $\lambda_{\min},\lambda_{\max}$ and fraction below $-10^{-7}$.
4. Define a matrix-free HVP for direction $v$ using step $h_v=10^{-5}/\|v\|_2$ and two gradient calls. Derivation: $g(\theta+hv)=g(\theta)+hHv+O(h^2)$; subtract the negative step and divide by $2h$. Under sufficient smoothness the centered truncation error is $O(h^2)$.
5. Lanczos: start with unit $q_1$, previous vector zero, $\beta_0=0$. Iterate $u=Hq_i-\beta_{i-1}q_{i-1}$, $\alpha_i=q_i^\top u$, $r_i=u-\alpha_iq_i$; reorthogonalize twice against stored vectors, $\beta_i=\|r_i\|_2$, and $q_{i+1}=r_i/\beta_i$. Stop after 16 or on numerical breakdown.
6. Obtain Ritz values from tridiagonal $T$ with diagonal $\alpha$ and off-diagonal $\beta$. In exact symmetric arithmetic $T=Q^\top HQ$ for orthonormal $Q$; Rayleigh–Ritz bounds its eigenvalues within the full spectral range. Finite-difference HVP is approximate, so verify against the explicit matrix rather than assuming exact bounds.
7. Compare absolute largest-eigenvalue error and record gradient Rayleigh quotient $g^\top Hg/(g^\top g)$. The latter is directional curvature: it can differ substantially from $\lambda_{\max}$.
8. Repeat using all 5 activations × 2 depths × 3 seeds. Save all 30 rows, including negative curvature.

**Worked Lanczos example.** For $H=\operatorname{diag}(2,6)$ and $q_1=(1,1)^\top/\sqrt2$, $\alpha_1=4$, $r_1=(-2,2)^\top/\sqrt2$, $\beta_1=2$, $q_2=(-1,1)^\top/\sqrt2$. Then $\alpha_2=4$, $T=\left[\begin{smallmatrix}4&2\\2&4\end{smallmatrix}\right]$, eigenvalues 2 and 6 exactly. For a deep network, 16 steps are an approximation, not a full decomposition.

复杂度：显式 Hessian 需要 $P$ 次 HVP 和 $O(P^2)$ 存储，完整特征值分解通常为 $O(P^3)$；矩阵无关 Lanczos 只需要 $k$ 次 HVP、$O(kP)$ 基向量存储以及重正交化的 $O(k^2P)$ 工作。有限差分 HVP 每次需要两次梯度计算；实际大模型建议使用自动微分 HVP。

### 5.4 Stage III: controlled training procedure | MNIST/Fashion-MNIST 对照实验方法

The pilot uses an offline digits dataset so the entire training loop can be verified locally. The same loader and optimizer support the two requested benchmarks. For MNIST/Fashion-MNIST, place the official gzipped IDX files under the specified directories; do not merge the official test set into training.

1. Load grayscale pixel values, flatten each image and rescale to $[0,1]$. Stratify by label: digits splits fixed into 1149 training, 288 validation, 360 test; MNIST/Fashion-MNIST use 48,000 training, 12,000 validation, 10,000 official test.
2. Fit the feature mean and standard deviation on training only; standardize using $\tilde x=(x-\mu)/\max(\sigma,.1)$ for train, validation, and test. This avoids test leakage and division by near-zero features.
3. For each independent seed 11, 23, 47, create identical minibatch orders across all configurations. Use one seeded random normal base per hidden layer; multiply by initializer scale or apply SVD orthogonalization. The classifier is separately Xavier-initialized with a seed shared across conditions. Hold width, optimizer, learning rate and preprocessing fixed.
4. Cross five activations (sigmoid/tanh/ReLU/GELU/SiLU), three initialization methods (Xavier, He, orthogonal gain 1) and hidden depths 2, 8, 16. This creates 45 conditions and 135 runs per dataset. The factorial intentionally includes mismatched initializers to measure interaction.
5. Use a single trainable affine classifier and stable categorical CE. At each minibatch, perform forward evaluation, compute probabilities and loss, calculate layerwise $\Delta_l$, matrix gradients and bias gradients, then update $W_l\leftarrow W_l-\eta G_{W_l}$ and $b_l\leftarrow b_l-\eta G_{b_l}$.
6. Before updating, flag a run if loss/gradient is nonfinite. If an epoch or final prediction is nonfinite, retain the failure epoch. Do not omit failed seeds when reporting completion fractions. For successful runs report final held-out accuracy; use validation trajectory for future model selection, not the final test scores.
7. At initialization, evaluate the first fixed training minibatch gradients and the hidden Jacobian of its first sample. At the end, measure the same probe batch and all hidden layer slope and gradient metrics. Record validation CE and accuracy after each epoch. Use the same epoch count for paired comparison; no early stopping or hyperparameter tuning in the pilot.
8. Group by depth, initialization and activation; summarize mean and sample standard deviation across independent seeds, not across minibatches. Report completed/attempted and finite sample counts. Comparisons are exploratory; with three seeds, avoid asserting statistical significance. For a future confirmatory study, pre-register primary contrasts (e.g. He vs Xavier at depth 16 for ReLU), use at least 10 seeds, bootstrap paired seed differences or report paired confidence intervals, and keep the same fixed validation procedure.

详细计算示例：若一个 minibatch 的真实标签为第三类，初始 logits 为 $(0,0,0)$，则 $P=(1/3,1/3,1/3)$，$L=\log3=1.098612$。当 batch size 为 1 时，输出误差 $(1/3,1/3,-2/3)$。若最后一层隐藏向量为 $(2,-1)$，输出层的梯度为 $\left[\begin{smallmatrix}2/3&2/3&-4/3\\-1/3&-1/3&2/3\end{smallmatrix}\right]$。以学习率 .03 更新第一行第一项，变化量为 $-.02$。然后将输出误差乘以分类权重转置及上一层激活导数，依次传回第一层。这正是代码中的矩阵运算，而非直接调用训练黑盒。

### 5.5 Stage IV: Transformer gradient experiment | Transformer 梯度稳定性消融

This experiment uses a genuine scaled-dot-product self-attention computation and two subblocks per layer, but monitors **initialization**, not trained language modeling. The architecture is deliberately tiny so the full Jacobian can be materialized.

1. Generate a fixed $X\in\mathbb R^{3\times6}$ from each seed; draw layer-specific shared Q/K/V/O matrices independent of FFN activation. Within a given seed and depth, reuse identical input, attention weights, and output cotangent for all ablations.
2. For each layer, compute attention scores $QK^\top/\sqrt6$ and apply shifted row-wise Softmax; the attention output is $AVW_O$. For GELU/SiLU use hidden width $3d=18$; for SwiGLU use $2d=12$. Standard FFN has $2d(3d)=6d^2=216$ active matrix parameters; gated FFN has $3d(2d)=6d^2=216$. No biases in this controlled probe. Gated and ungated FFN matrices have different shapes, so only shared attention and input draws are identical.
3. Cross activation with normalization (none, pre, post) and residual (enabled, disabled), at depths 2 and 8. Apply the same norm/residual setting separately to attention and FFN subblocks. For a no-residual arm, replace the shortcut by zero; this is a deliberately strong ablation rather than a recommended architecture.
4. Flatten the input to $x\in\mathbb R^{18}$. For each coordinate $i$, calculate $[F(x+he_i)-F(x-he_i)]/(2h)$ with $h=10^{-5}$, giving column $i$ of the full $18\times18$ Jacobian. Use identical perturbations across all variants.
5. Compute exact SVD of the numerical Jacobian, record singular-value statistics, then use fixed random cotangent $u$ and compute $G=\|J^\top u\|_2/\|u\|_2$. This is actual gain for one direction and differs from $\sigma_{\max}$, the maximum over all directions. In the check script compare two finite-difference step sizes and, when PyTorch is installed, check full autograd Jacobians for all three activation types in pre-LN residual mode.
6. Aggregate by all factors across independent seeds. Compare residual on/off within fixed activation and normalization, then pre/post/none at fixed residual status, then activation variants with matched active parameter budgets. Interaction matters: residuals do not automatically improve every metric.
7. Planned trained extension: use a small patch-token encoder on MNIST/Fashion-MNIST (7×7 patches, 16 tokens; dimension 64; 4 attention heads, depths 2/8; classifier on mean token representation); cross the same FFN and normalization factors with residual as an ablation. Pre-register AdamW, LR $3\times10^{-4}$, weight decay .01, batch 128, 20 epochs, 10 seeds as a future protocol; pair tokenization, data splits, minibatches and shared weights, preserve failure logs, monitor gradient norms and approximate Jacobian/Hessian extremal spectra. This trained Transformer experiment is proposed, not implemented or claimed complete.

### 5.6 Reproducibility and independent verification | 可复现性

NumPy implements the math manually; SciPy supplies the Gaussian CDF. All analytic derivatives are compared against independent centered differences. The optional torch_verify.py reconstructs the exact small weights in float64 and checks all MLP parameter gradients, input Jacobian, nonlinear Hessian/HVP, and three small Transformer Jacobians against PyTorch autograd. The independent PyTorch script is syntax-checked but not executed in the available runtime; its success is therefore not asserted. Preserve raw data, script versions, seeds, split settings and numerical tolerances.

## 6. Experimental Setup | 实验设置

| Item | Pilot completed | Full benchmark protocol (pending) |
|---|---|---|
| Data | sklearn digits, 1,797 8×8 images | official MNIST and Fashion-MNIST, 28×28, 60k train / 10k test each |
| MLP | width 32, depths 2/8/16 | suggested width 128, same factors |
| Optimizer | plain minibatch SGD, LR .03, batch 128, 8 epochs | fixed SGD baseline, LR .03, batch 128, 20 epochs; tune only subsequent validation experiments |
| Seeds | 11, 23, 47 | same baseline seeds; expand to ≥10 for confirmation |
| Precision | float64 training/probes; FP16/32/64 stress tests | float64 baseline, separate mixed-precision comparisons for future work |
| Curvature | 30 runs, width 4; exact numerical H, 16-step FD Lanczos | autograd HVP in a larger model; memory and timing tracked |
| Transformer | single head, 3 tokens, 6 features, 2/8 layers; 108 initialization probes | proposed task-trained patch encoder |
| Environment | Python 3.12.16, NumPy 2.3.5, CPU | PyTorch optional verification plus benchmark data |

### Run commands / 复现命令

~~~bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research.py --dataset digits --out results
OPENBLAS_NUM_THREADS=1 python curvature.py --out results
python summarize.py results
# Independent verification (requires PyTorch)
python -m pip install torch
python torch_verify.py
~~~

For benchmark files, use dataset providers [9,10]. The folder convention is data/mnist and data/fashion, each containing train-images-idx3-ubyte.gz, train-labels-idx1-ubyte.gz, t10k-images-idx3-ubyte.gz, t10k-labels-idx1-ubyte.gz. Do not include test images in fitting the normalization. Example commands:

~~~bash
OPENBLAS_NUM_THREADS=1 python research.py --dataset mnist --root data --width 128 --epochs 20 --skip-transformer --out results_mnist
OPENBLAS_NUM_THREADS=1 python research.py --dataset fashion --root data --width 128 --epochs 20 --skip-transformer --out results_fashion
python summarize.py results_mnist
python summarize.py results_fashion
~~~

These will run all 135 configurations per benchmark and may take substantial CPU time. Use separate output directories to avoid overwriting the pilot. No download is silently attempted; locally available datasets are required.

## 7. Results | 实际运行产生的实验结果

### 7.1 Numerical verification (executed)

| Check | Max absolute discrepancy |
|---|---:|
| Sigmoid first derivative | 4.07e-12 |
| Tanh derivative | 1.59e-11 |
| ReLU derivative (off kink) | 6.55e-12 |
| GELU derivative | 1.41e-11 |
| SiLU derivative | 2.00e-11 |
| All MLP weights and biases | 3.90e-11 |
| Hidden Jacobian | 1.75e-11 |
| Logit CE Hessian | 5.01e-12 |
| BCE HVP | 5.07e-12 |
| Nonlinear parameter Hessian | 2.22e-10 |
| Transformer FD step consistency | 2.00e-10 |

All meet the pre-set $10^{-6}$ threshold. Transformer step consistency is not independent autograd verification.

At $z=1000$, direct Softplus is infinite in all three tested dtypes; stable Softplus is 1000. Direct BCE for $y=0,z=1000$ is infinite, while logaddexp BCE returns 1000. At FP32 $z=20$ the naive BCE returns infinity because the computed sigmoid rounds to 1 but stable BCE returns 20. FP16 true sigmoid slope at ±20 underflows to zero even with stable arithmetic; FP32 retains approximately $2.0612\times10^{-9}$.

| Softmax offset | dtype | Naive finite | Stable probabilities | Quantization error |
|---:|---|---|---|---:|
| 1000 | FP32 | No | (.090031,.244728,.665241) | 0 |
| 1000 | FP64 | No | (.090031,.244728,.665241) | 0 |
| 10000 | FP16 | No | (.333252,.333252,.333252) | .331908 |

### 7.2 Digits MLP results (executed)

135/135 runs completed without a nonfinite flag. Test accuracy below is the mean ± sample SD from three seeds; not MNIST results.

| Activation | Depth 2 Xavier | Depth 8 Xavier | Depth 16 Xavier | Depth-16 initial first/last hidden gradient ratio | Depth-16 Jacobian RMS |
|---|---:|---:|---:|---:|---:|
| Sigmoid | .2056 ± .0306 | .1000 ± .0000 | .1000 ± .0000 | 1.272e-9 | 1.048e-10 |
| Tanh | .7815 ± .0395 | .7065 ± .0280 | .6306 ± .0389 | 1.263 | .2868 |
| ReLU | .6861 ± .0320 | .1972 ± .0265 | .1463 ± .0378 | 1.290 | .006032 |
| GELU | .6676 ± .0284 | .1074 ± .0195 | .1009 ± .0016 | 2.041 | 7.465e-5 |
| SiLU | .6250 ± .0327 | .1093 ± .0210 | .1009 ± .0016 | 1.851 | 4.041e-5 |

![MLP accuracy and gradient metrics](results/mlp_diagnostics.svg)

Sigmoid loses orders of magnitude in both the selected measures, consistent with H1 under these conditions. ReLU, GELU and SiLU show that a seemingly healthy first/last hidden gradient ratio can coexist with a very small input-to-hidden Jacobian RMS and poor accuracy. The ratio alone is inadequate.

### 7.3 Small-network curvature results (executed)

30 configurations were measured at initialization. Values below average three seeds at depth 8. Finite-difference explicit Hessian asymmetry across all runs was at most $1.51\times10^{-10}$ before symmetrization.

| Activation | Mean minimum eigenvalue | Mean maximum eigenvalue | Mean absolute error of largest Ritz estimate | Mean negative eigenvalue share |
|---|---:|---:|---:|---:|
| Sigmoid | -.11370 | .37486 | 8.04e-8 | .28641 |
| Tanh | -1.6776 | 2.9127 | 1.32e-9 | .44660 |
| ReLU | -.20954 | .40219 | 5.17e-12 | .14401 |
| GELU | -.26131 | .33992 | 3.17e-6 | .43366 |
| SiLU | -.21751 | .30692 | 1.37e-6 | .43689 |

The full parameter Hessian can have negative eigenvalues even with convex CE in logits. The approximate Lanczos estimates agree closely in these tiny problems; this is a validation of the finite-difference diagnostic, not evidence that 16 Lanczos steps suffice for large Transformers.

### 7.4 Transformer initialization (executed)

108 runs across 36 configurations. For depth 8 and residual enabled, pre-LN results:

| Activation | Mean VJP gain | Mean largest singular value | Mean RMS singular value |
|---|---:|---:|---:|
| GELU | 14.553 | 56.409 | 14.300 |
| SiLU | 8.629 | 55.705 | 14.105 |
| SwiGLU | 11.264 | 27.167 | 7.940 |

![Transformer cotangent gain](results/transformer_diagnostics.svg)

The tiny randomly initialized encoder is not close to dynamical isometry under these settings. The lower SwiGLU maximum singular value in this comparison is not evidence of better trained accuracy. A trained model and larger seed sample are necessary.

### 7.5 Pending results

MNIST and Fashion-MNIST benchmark metrics, trained Transformer performance, and PyTorch verification outputs have not been generated. They must be added from actual execution rather than imputed from the pilot. Complete raw data and per-seed summaries are in results/.

## 8. Ablation Study | 消融实验

**Initialization × activation × depth:** hold ReLU and depth 16 fixed, vary initializer. In the digits pilot:

| Init | Mean test acc | Mean initial Jacobian RMS | Mean first/last gradient norm ratio |
|---|---:|---:|---:|
| Xavier | .1463 | .00603 | 1.290 |
| He | .3194 | 1.33721 | .607 |
| Orthogonal (gain 1) | .1528 | .00355 | 1.714 |

He increases initial Jacobian RMS by approximately $1.33721/.00603\approx222$ relative to Xavier. This supports the variance-preservation motivation under this setup; it does not show that larger RMS always yields better accuracy.

**Normalization × residual** (depth 8, GELU; average of three paired seeds):

| Norm | Residual | Mean VJP gain | Mean $\sigma_{\max}$ | Small singular-value share |
|---|---|---:|---:|---:|
| None | Off | .000416 | .001071 | .8889 |
| None | On | 25.592 | 76.629 | .0185 |
| Pre | Off | .051779 | .21824 | .8889 |
| Pre | On | 14.553 | 56.409 | 0 |
| Post | Off | 33.574 | 107.22 | .7963 |
| Post | On | 2.006 | 9.081 | .3333 |

Residual removal without norm creates strong contraction. Residuals with no normalization can instead amplify substantially; post-LN without residual exhibits extreme gain together with many small singular values. Thus average gain is not a substitute for inspecting the spectrum. This factorial does not establish a causal explanation beyond architecture comparisons at fixed seed and scale.

**Arithmetic ablation:** change only the loss/Softmax formula at identical quantized inputs; no model changes. Shift/logaddexp avoid many nonfinite outputs; quantization errors remain. In subsequent mixed-precision training experiments, isolate arithmetic variant and dtype without modifying optimizer or stochastic seed.

**Curvature ablation:** exact materialized numerical Hessian vs 16-step matrix-free FD Lanczos is a numerical comparison. Future work should evaluate 4/8/16/32 iterations, step-size sensitivity, autograd HVP and wall-clock/memory scaling.

## 9. Discussion | 实验解释与研究局限性

- H1 and H2 are supported within this fixed pilot, not across all architectures. Sigmoid saturation combines with weight scale; specialized initialization [3] changes its behavior. Shallow Tanh performs well at the selected learning rate, but that is not a universal recommendation.
- H3: the residual route helps avoid extreme contraction in some probes, yet products of $I+B$ can amplify; LayerNorm's low-variance and rank effects complicate intuition. Normalization placement and gating must be studied jointly.
- H4: arithmetic stabilization is necessary but cannot reconstruct input precision. Large common offsets may disappear during quantization before the stable function receives the data.
- A single hidden Jacobian probe and single initial/final gradient batch cannot characterize the population. Future reports should use multiple held-out probes, quantiles over examples and checkpoints, and distribution-sensitive measurements. The gradient ratio may mask small absolute gradients; layerwise raw outputs allow checking this.
- Dataset limitation: 8×8 digits is not MNIST and does not represent fashion images. Eight epochs and three seeds produce exploratory results only. No tuned baseline, test-set-independent architecture selection, statistical significance claim, or benchmark ranking.
- Numerical Hessians and ReLU: local finite differences may cross nonsmooth boundaries; asymmetry is a diagnostic, not proof of a twice differentiable loss. HVP error depends on step size and precision. Explicit curvature probes are tiny.
- Transformer limitation: small width, no token position embedding, no dropout, no learned normalization parameters, no training objective, and single-head attention. Parameter-budget matching does not equalize fan statistics or exact FFN initialization. No direct inference about large language model training or language quality.
- The optional PyTorch verifier has not run in this environment. The trained patch Transformer is a future experimental design, not an executable implementation here. No external dataset scores have been invented.

下一阶段：在正式 MNIST 与 Fashion-MNIST 实验中增加种子、训练周期、不同激活的独立验证集学习率调优，并以固定的实验协议报告原始结果；随后扩展至任务训练的小型 Transformer，比较自动微分 HVP 与当前有限差分方法。

## 10. Conclusion | 研究结论

The executed study provides a reproducible bridge from elementary calculus to measurable deep-learning diagnostics: activation slopes, Jacobian singular values, exact and approximate curvature, and finite-precision stability. The main methodological lesson is to evaluate these quantities jointly rather than equate a finite loss or a near-unit gradient ratio with trainability. The benchmark and large-model study remain to be performed.

本研究通过实际运行的小规模实验，将极限、导数、Jacobian、Hessian、特征值、稳定损失和 Transformer 梯度传播放在统一的研究框架中。现有结果说明数学稳定性和数值稳定性必须分别验证，并通过实验对照解释。正式数据集与更大模型的验证是下一阶段科研工作，而非已完成的结论。

## 11. References | 学术参考文献

1. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS. https://proceedings.mlr.press/v9/glorot10a.html
2. He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. ICCV. https://arxiv.org/abs/1502.01852
3. Pennington, J., Schoenholz, S. S., & Ganguli, S. (2017). Resurrecting the sigmoid in deep learning through dynamical isometry: theory and practice. NeurIPS. https://arxiv.org/abs/1711.04735
4. Hendrycks, D., & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). https://arxiv.org/abs/1606.08415
5. Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for Activation Functions. https://arxiv.org/abs/1710.05941
6. Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762
7. Shazeer, N. (2020). GLU Variants Improve Transformer. https://arxiv.org/abs/2002.05202
8. Xiong, R., et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. https://arxiv.org/abs/2002.04745
9. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE, 86(11), 2278–2324. https://bottou.org/papers/lecun-98h ; MNIST IDX mirrors are documented at https://storage.googleapis.com/cvdf-datasets/mnist/
10. Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. https://arxiv.org/abs/1708.07747 ; dataset https://github.com/zalandoresearch/fashion-mnist

## Project files | 工程目录

- research.py: stable numerical formulas, manual MLP gradients, separate verification routines, dataset loader, factorial MLP runs and Transformer initialization probes.
- curvature.py: exact numerical Hessian and finite-difference matrix-free Lanczos.
- torch_verify.py: optional independent PyTorch autograd verification.
- summarize.py: seed summaries and diagnostic SVG plots.
- requirements.txt: dependencies, excluding optional PyTorch.
- results/: actual CSV metrics, summaries, diagnostic plots, run log and metadata.
