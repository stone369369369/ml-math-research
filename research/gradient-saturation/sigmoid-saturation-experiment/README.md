# Sigmoid Gradient Saturation: From Local Derivatives to Depth-Dependent Optimization
# Sigmoid 梯度饱和：从局部导数到深度相关的优化动力学

**Reproducible research study / 可复现科研训练项目**  
This focused companion to [Gradient Saturation and Signal Propagation](../README.md) reproduces the seven input values in the supplied Experiment 1 and extends them to precision, controlled depth, and paired initialization interventions. It is a pilot study, not a claim of a novel activation function or a peer-reviewed result.

## 1. Abstract | 摘要

The logistic sigmoid has a bounded derivative and two-sided saturation. We investigate whether local slopes, depth, floating-point cancellation, and initialization independently contribute to weak early-layer gradients. We analytically derive the first and second derivatives, saturation threshold, layered Jacobian bound, and binary-cross-entropy (BCE) backpropagation; verify the mathematics by finite differences; and evaluate 75 float64 NumPy MLP training runs over five paired seeds. At depth 16, ordinary sigmoid initialization produces a median first-layer weight-gradient norm of 1.39e-11, whereas the tanh comparison produces 2.83e-2. A +5 hidden bias increases the sigmoid fraction of local derivatives below 0.01 from 0 to 66.69% at gain 1. Float32 at z=20 gives an exactly zero derivative when evaluated as p(1-p), but the algebraically equivalent stable expression gives 2.06115e-9. These observations separate true mathematical attenuation from numerical cancellation and highlight why a local slope is only one factor in end-to-end trainability.

本文研究 Sigmoid 的双侧饱和、网络深度、数值精度和初始化对梯度传播的共同影响。推导一阶与二阶导数、饱和阈值、Jacobian 连乘和 BCE 反向传播，使用有限差分验证公式，并执行 75 次基于五个配对随机种子的 NumPy 训练实验。结果表明，局部导数饱和与浮点舍入导致的零梯度属于不同机制；增大初始化增益也不能单独保证优化成功。

## 2. Introduction | 引言

Research questions:
- RQ1: How quickly does the sigmoid derivative approach zero as the preactivation magnitude increases?
- RQ2: How does this local attenuation accumulate along a controlled depth-L chain, and when is it compensated by weight magnitude?
- RQ3: Can equivalent derivative formulas behave differently under float16, float32, and float64?
- RQ4: How do depth, initialization gain and bias interact in a finite-width classifier, and do initialization diagnostics predict training outcomes in this setting?

Hypotheses: H1: the derivative is symmetric and maximized at zero. H2: moderate weight norms lead to contraction over depth even when individual neurons are not saturated under an arbitrary cutoff. H3: small positive slopes can numerically become zero even though the mathematical derivative is nonzero. H4: positive bias increases saturation in these sigmoid networks; gain may improve signal transmission yet increase the number of small slopes. These are testable claims, not assumed outcomes.

研究问题：输入绝对值如何影响局部导数？深度如何放大链式衰减？数值精度是否引入额外零梯度？初始化增益与偏置之间是否存在交互作用？重点区分数学饱和、深度连乘及训练结果，不以单一指标代替完整优化分析。

## 3. Related Work | 相关工作

Bengio, Simard and Frasconi [1] studied the difficulty of learning distant temporal dependencies using gradient descent. Glorot and Bengio [2] connected activation statistics, saturation and layerwise Jacobians to deep feedforward optimization, motivating carefully scaled initialization. Pascanu et al. [3] analyzed exploding and vanishing gradients in recurrent networks. Our study isolates scalar sigmoid mechanisms and connects them to a small controlled feedforward classifier; the recurrent-network literature motivates, but is not directly replicated by, our MLP setup. We do not claim a new theorem about modern Transformer training.

中文：上述文献从循环网络长期依赖、深层前馈网络的激活与初始化以及梯度稳定性角度解释梯度传播。本研究采用可计算的标量与小型 MLP 实验；不将其直接等同于大型 Transformer 的实证结论。

## 4. Mathematical Foundation | 完整数学基础

### 4.1 Definitions and notation | 数学定义与符号

| Symbol | Meaning / 含义 |
|---|---|
| $z$ | Preactivation / 激活前输入 |
| $p=\sigma(z)$ | Sigmoid probability / 输出概率 |
| $d(z)=\sigma'(z)$ | Local slope / 局部梯度 |
| $D_l$ | Diagonal matrix of activation slopes / 局部导数矩阵 |
| $L$ | Number of hidden layers / 隐藏层深度 |
| $W_l,b_l$ | Weights and biases / 权重与偏置 |
| $J$ | Composite Jacobian / 整体 Jacobian |
| $g$ | Initialization gain / 初始化增益 |
| $B$ | Batch size / 批大小 |
| $y$ | Binary label / 二分类标签 |
| $\eta$ | Learning rate / 学习率 |

$$
p=\sigma(z)=\frac{1}{1+e^{-z}}.
$$

### 4.2 First and second derivatives, proof of maximum | 一二阶导数及最大值证明

Apply the chain rule to the reciprocal:

$$
\begin{aligned}
\sigma'(z)
&=\frac{d}{dz}(1+e^{-z})^{-1}\\
&=-(1+e^{-z})^{-2}(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\frac{1}{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}\\
&=\sigma(z)(1-\sigma(z)).
\end{aligned}
$$

Differentiate the product again:

$$
\begin{aligned}
\sigma''(z)&=\sigma'(z)(1-\sigma(z))-\sigma(z)\sigma'(z)\\
&=\sigma'(z)(1-2\sigma(z))\\
&=\sigma(z)(1-\sigma(z))(1-2\sigma(z)).
\end{aligned}
$$

Complete the square:

$$
d(z)=p-p^2=\frac14-(p-\tfrac12)^2\leq\frac14.
$$

Equality holds iff p=1/2, i.e. z=0. Because 0<p<1 for finite real z, the slope is strictly positive. Since $\sigma(-z)=1-\sigma(z)$, $d(-z)=d(z)$. Also $\sigma''(z)>0$ left of zero and $<0$ right of zero, so the first derivative rises and falls respectively. Taking either infinite limit gives $d(z)\to0$.

中文：配方法证明最大值为 0.25；一阶导数关于原点对称。有限实数输入的理论导数严格大于零，趋近零不代表已经等于零。

### 4.3 Stable slope and exact saturation cutoff | 稳定计算与阈值

Let $q=e^{-|z|}$. For z>=0, $p=1/(1+q)$; for z<0, $p=q/(1+q)$. In both cases

$$
d(z)=\frac{q}{(1+q)^2}.
$$

This expression avoids the subtraction of an almost-one probability from 1 and avoids exponentiating a positive large magnitude. It does not eliminate underflow: q itself may round to zero. As |z|→∞, $d(z)/e^{-|z|}\to1$.

For a chosen slope threshold $0<\tau<1/4$,

$$
p(1-p)=\tau \iff p^2-p+\tau=0
\iff p_{\pm}=\frac{1\pm\sqrt{1-4\tau}}{2}.
$$

Use $\log(p/(1-p))=z$ and symmetry:

$$
d(z)<\tau \iff
|z|>\log\left(\frac{1+\sqrt{1-4\tau}}{1-\sqrt{1-4\tau}}\right).
$$

At $\tau=0.01$, $\sqrt{1-0.04}=\sqrt{0.96}=0.979796$, so $p_+=0.98989795$, $p_-=0.01010205$, and the boundary magnitude is 4.58486334. The analysis uses strict inequality, so equality is not counted as small slope. This is an operational diagnostic, not a universal saturation definition.

中文：当阈值为 0.01 时，输入绝对值超过约 4.58486 即计入低斜率区域。稳定形式避免正向概率舍入为 1 后的相减消去，但无法消除指数下溢。

### 4.4 Chain rule, matrix proof and Hessian connection | 链式法则、矩阵证明与 Hessian

For column notation $h_l=\sigma(W_lh_{l-1}+b_l)$,

$$
\frac{\partial h_{l,i}}{\partial h_{l-1,j}}=
\sigma'(z_{l,i})W_{l,ij},
\quad J_l=D_lW_l.
$$

The complete Jacobian is $J=J_L\cdots J_1$. For a loss gradient $u_L$ at the final hidden output, $u_0=J^Tu_L$. Submultiplicativity of the spectral norm gives

$$
\|u_0\|_2\leq\|u_L\|_2\prod_{l=1}^L\|D_l\|_2\|W_l\|_2
\leq\|u_L\|_2\prod_{l=1}^L\frac{\|W_l\|_2}{4}.
$$

If every weight spectral norm is at most c<4, this bound decays as $(c/4)^L$. This is sufficient for contraction, not necessary. Gaussian entry standard deviation or initialization gain is **not** the spectral norm. Large weights, noncommuting matrices, direction-dependent singular values and skips can alter the result.

A scalar logistic-regression logit $z=w^Tx+b$ with BCE has

$$
\nabla_w\ell=(p-y)x,\qquad
\nabla_w^2\ell=p(1-p)xx^T.
$$

Proof: differentiate p-y with respect to w to obtain $p(1-p)x$, then use the outer product. For any vector v, $v^THv=d(z)(x^Tv)^2\geq0$. Thus H is positive semidefinite in this linear-logit setting and becomes weakly curved when d is small (for fixed x). That does not imply that the loss gradient always vanishes or that a nonlinear deep-network Hessian is PSD.

中文：矩阵谱范数界给出充分收缩条件，而不是全局训练保证。逻辑回归 Hessian 由局部曲率乘以特征外积得到；深层神经网络存在额外二阶项，因此不能直接推广半正定结论。

## 5. Methodology | 研究方法：逐步推导、算法与数值计算

### 5.1 Experiment workflow | 实验流程

1. Fix the scalar input grid, dtypes, slope threshold and float64 stable reference.
2. Evaluate sigmoid, product derivative, stable derivative and relative slope error on identical inputs in each dtype.
3. Verify first/second derivatives by central finite differences and verify every parameter gradient in an independent small MLP.
4. Derive a controlled scalar depth trajectory, enforcing identical preactivation by layer-specific biases.
5. Generate a binary classification problem for each seed; use the same train/test split, teacher and initial random draws across conditions.
6. Cross hidden weight gain (1,4), hidden bias (0,5), and depth (2,8,16); include tanh at gain 1, bias 0 as an additional comparison.
7. Train with stable BCE and full-batch SGD; record initialization and checkpoints 1,10,50,150.
8. Log per-layer preactivation mean/RMS, slope mean, small-slope share, and weight gradient norm; log training/test loss and test accuracy.
9. Compute matched-seed differences, factorial interaction, descriptive mean, sample SD, and median. Save all rows.
10. Generate plots from the archived results. Rerun tests before drawing conclusions.

中文：先建立双精度解析基准，再进行精度压力测试、受控链式传播、有限差分和配对训练。固定训练预算，保存逐层数据与每个随机种子结果。没有根据最终测试准确率筛选或删除种子。

### 5.2 Experiment A — reproduce scalar saturation | 标量饱和复现

For z=5, the detailed numerical calculation is

$$
\begin{aligned}
q&=e^{-5}=0.006737947,\\
\sigma(5)&=1/(1+q)=0.9933071491,\\
1-\sigma(5)&=0.0066928509,\\
d(5)&=0.9933071491(0.0066928509)\\
&=0.00664805667.
\end{aligned}
$$

For z=-5 the probability is 0.0066928509, but the same factors exchange order, producing the identical derivative. For z=0, p=0.5 and d=0.25. For z=20, q=2.0611536224e-9, and d=2.061153614e-9. Relative to the center, d(20)/0.25=8.24461446e-9. This is a reduction by a factor of approximately 1.21e8.

For each dtype, define the reference $\hat d_{64}$ as the stable float64 calculation and compare

$$
E_{\rm rel}=\frac{|d_{\rm computed}-\hat d_{64}|}{|\hat d_{64}|}.
$$

All sampled reference slopes are positive. No zero denominators are suppressed. Input values are integers exactly representable in each dtype; dtype arithmetic is performed by NumPy arrays without explicitly upcasting. The reference is a high-precision numerical baseline, not exact symbolic arithmetic. The precision sweep adds z=±40 to the supplied seven values.

### 5.3 Experiment B — controlled depth/weight propagation | 深度连乘的控制实验

Use scalar layers $h_l=\sigma(ah_{l-1}+b_l)$ for a positive weight a. To force a chosen preactivation $z_*$ at a specific input $h_0=x_*$, set

$$
b_1=z_*-ax_*,\qquad
b_l=z_*-a\sigma(z_*)\quad(l\geq2).
$$

The resulting layer slope equals $a d(z_*)$ at the chosen input. Hold these biases fixed when differentiating. For a terminal gradient of magnitude 1,

$$
\frac{\partial h_L}{\partial h_0}
=\prod_{l=1}^L a d(z_*)
=[a d(z_*)]^L.
$$

Consequently,

$$
\log_{10}|\partial h_L/\partial h_0|
=L\log_{10}(a d(z_*)).
$$

Algorithm: loop z*=0,2,5,10,20, a=1,4,8 and L=1,2,4,8,16,32; compute the derivative from the stable form, local gain, log ratio, and ratio. This is a controlled analytical numerical sweep, not simulated independently trained depth networks.

**Example 1 — unit-weight eight-layer sigmoid chain.**
- z*=0: $0.25^8=1.52587890625\times10^{-5}$.
- z*=5: $(0.00664805667)^8=3.81555487\times10^{-18}$.
- z*=10: $(4.53958077\times10^{-5})^8=1.80354085\times10^{-35}$.

At z*=0 and a=4, the local factor is exactly 1; a=8 yields factor 2, demonstrating that sigmoid derivative boundedness alone does not prove all gradients vanish. At z*=5 and a=4, the local factor is only 0.0265922; contraction still dominates.

中文：通过选择偏置，在给定输入点人为固定所有层的 z，隔离权重大小与局部导数的乘积效应。偏置在求导时固定，不能把偏置当作随输入动态变化的函数。

### 5.4 Experiment C — binary classifier and manual reverse-mode differentiation | 分类器与手工反向传播

For implementation, use row-major batch notation: $H_0=X\in\mathbb R^{B\times16}$, each hidden weight has shape 16×16, bias 1×16, and the output weight has shape 16×1. This is the transpose convention of section 4.4.

$$
Z_l=H_{l-1}W_l+b_l,\quad H_l=\phi(Z_l),\quad
T=H_LW_{L+1}+b_{L+1}.
$$

Let $s=2y-1\in\{-1,1\}$, terminal logits t, and

$$
\ell(t,y)=-y\log\sigma(t)-(1-y)\log(1-\sigma(t))
=\log(1+e^{-st}).
$$

To derive the equality, use $\log\sigma(t)=-\log(1+e^{-t})$ and $\log(1-\sigma(t))=-\log(1+e^t)$. For y=1 the loss is softplus(-t); for y=0 it is softplus(t). The stable implementation is logaddexp(0,-st). Differentiate:

$$
\begin{aligned}
\frac{\partial\ell}{\partial t}
&=\frac{-s e^{-st}}{1+e^{-st}}
=-s\sigma(-st)\\
&=\begin{cases}-\sigma(-t),&y=1\\\sigma(t),&y=0\end{cases}\\
&=\sigma(t)-y.
\end{aligned}
$$

For the mean batch loss, the output adjoint is $\Delta_{L+1}=(P-Y)/B$; the code uses the label-conditioned expression above to avoid cancellation. Then for l=L+1 down to 1:

$$
\begin{aligned}
\nabla_{W_l}\mathcal L&=H_{l-1}^T\Delta_l,\\
\nabla_{b_l}\mathcal L&=\sum_{i=1}^{B}\Delta_{l,i,:},\\
\Delta_{l-1}&=(\Delta_lW_l^T)\odot D_{l-1}^{\rm batch}\quad(l>1),
\end{aligned}
$$

where the last D is the B×16 **array of slopes**, not the diagonal matrix from column notation. The first formula follows from elementwise differentiation of $Z_{l,ij}=\sum_k H_{l-1,ik}W_{l,kj}+b_{l,j}$; the second from bias broadcasting; the third from the chain rule through W and the activation.

Finally simultaneously update all parameters using $W_l\gets W_l-\eta\nabla_{W_l}\mathcal L$ and $b_l\gets b_l-\eta\nabla_{b_l}\mathcal L$. For sigmoid, slopes come from $q/(1+q)^2$; for tanh, $\phi'(z)=1-\tanh^2(z)$. The classifier output is a logit in both comparisons.

**Example 2 — BCE vs squared error under wrong confident prediction.**
For t=log(0.2/0.8)=-1.386294, p=0.2 and y=1:
- BCE derivative = p-y=-0.8.
- For squared probability error $\ell_M=(p-y)^2/2$, derivative is $(p-y)p(1-p)=-0.8(0.16)=-0.128$.
- Hence at learning rate 0.1 the scalar logit increases by 0.08 under BCE and 0.0128 under squared error. This illustrates the cancellation of an output activation derivative by BCE, not removal of hidden sigmoid contractions.

**Example 3 — backpropagation through two hidden neurons.**
At a selected two-dimensional input x=(1,2), choose preactivations (0,5), activations (0.5,0.993307149), and readout w=(2,-1). Choose readout bias to give logit 0, so p=0.5 for y=1. The output delta = -0.5.
- Hidden adjoint before activation is (-0.5)(2,-1)=(-1,0.5).
- Hidden preactivation adjoint is $(-1,0.5)\odot(0.25,0.00664805667)=(-0.25,0.00332402833)$.
- In row notation, the first weight gradient is the outer product

$$
x^T\Delta_1=
\begin{bmatrix}1\\2\end{bmatrix}
\begin{bmatrix}-0.25&0.00332402833\end{bmatrix}
=\begin{bmatrix}
-0.25&0.00332402833\\
-0.5&0.00664805667
\end{bmatrix}.
$$

The second neuron's slope is much smaller even though its incoming weights need not be small. All three worked examples are illustrative calculations, separate from the empirical training runs.

中文：BCE 的输出层梯度是 p-y；隐藏层仍需乘以逐元素激活导数。必须区分输出层损失函数导致的梯度抵消与隐藏层梯度消失。矩阵例题从输出误差、隐藏层误差、外积推导到每一个权重梯度。

### 5.5 Quantitative diagnostics and paired factorial design | 定量指标与配对消融

At checkpoint k define, for hidden layer l with B examples and n=16 units,

$$
S_l=\frac{1}{Bn}\sum_{i,j}\mathbf1\{d(Z_{l,ij})<0.01\},\qquad
\bar S=\frac1L\sum_{l=1}^L S_l,
$$

$$
G_l=\|\nabla_{W_l}\mathcal L\|_F,\qquad
R=\frac{G_1}{G_L}.
$$

For tanh, the same threshold is a low-slope diagnostic (different derivative scale). For sigmoid, S corresponds to the derived preactivation magnitude cutoff. G_L is the last **hidden** gradient, not the readout. R is undefined if G_L=0; an increase in R can occur merely because the denominator collapses. Therefore report G_1 separately and interpret absolute gradients, loss and performance together. At each checkpoint also measure test accuracy using logit ≥0 and test mean BCE.

Use the same base Gaussian matrix draws for same seed and depth; hidden matrices are scaled by gain, biases set by treatment, and the final readout uses a distinct fixed seed stream. Each training replicate regenerates the same data using its seed. For an outcome M, define matched within-seed contrasts

$$
\begin{aligned}
C_g&=M(4,0)-M(1,0),\\
C_b&=M(1,5)-M(1,0),\\
C_{gb}&=M(4,5)-M(4,0)-M(1,5)+M(1,0).
\end{aligned}
$$

Aggregate each contrast across five seeds, report $\bar C=\sum C_i/5$ and sample standard deviation $\sqrt{\sum(C_i-\bar C)^2/4}$. Report descriptive SD, not a confidence interval or significance test. For paired inference one would need additional independent task/seeds and a pre-specified statistical procedure.

Example: for depth 16 at initialization, the low-slope means in cells (1,0),(4,0),(1,5),(4,5) are 0, 0.074414, 0.666907, 0.552216. The mean gain contrast is +0.074414; bias contrast is +0.666907; interaction = 0.552216−0.074414−0.666907+0 = −0.189105. Since contrasts are linear, subtracting means yields the paired contrast mean, but SD must be computed from individual seed-level contrasts.

### 5.6 Derivative verification and reproducibility | 验证与复现

Central differences with h=1e-5:

$$
d_{\rm FD}(z)=\frac{\sigma(z+h)-\sigma(z-h)}{2h},\quad
\sigma''_{\rm FD}(z)=\frac{d(z+h)-d(z-h)}{2h}.
$$

Taylor expansion cancels even powers in each numerator, giving truncation error of order h² for sufficiently smooth functions, plus floating-point rounding error. On 401 samples spanning [-20,20], compare absolute errors with the analytical expressions. Then independently perturb each weight and bias of a 3→3→3→1 network, recalculate loss, and compare the central difference with manual backpropagation. Checks use a 1e-9 absolute tolerance. PyTorch autograd verification code is supplied separately; it is not part of the recorded experimental evidence because PyTorch was unavailable in the execution environment.

Computational cost per full-batch update for L width-n dense hidden layers is O(BLn²) arithmetic and O(BLn+Ln²) stored activations/weights; the scalar grid costs O(number of points), and its depth sweep uses a closed form per configuration. Runtime is not benchmarked because timing depends on environment and is not a measured research outcome.

### 5.7 中文方法计算总览 | Calculation checklist in Chinese

1. 标量实验：先计算 q=exp(-|z|)，再根据正负号计算概率，最后代入稳定导数公式。对于 z=5，q≈0.006737947，概率≈0.993307149，梯度≈0.006648057。
2. 梯度阈值：将 p(1-p)=0.01 转化成一元二次方程，求根后使用 logit 反解得到 |z|≈4.584863；统计每层超过该边界的神经元比例。
3. 受控深度实验：设置偏置使每层的输入等于给定 z，固定偏置后进行求导。将每层局部因子 a·d(z) 连乘 L 次，再取常用对数避免深层数值过小。
4. 分类训练：先计算每层 Z、H 和局部导数数组，最后得到 logit。使用稳定 BCE 计算批损失；输出误差按标签分别计算，并除以批大小 256。
5. 反向传播：以输出误差作为起点，按层倒序先乘下一层权重转置，再与当前层导数逐元素相乘。输入激活转置与误差矩阵相乘得到权重梯度，误差沿样本维度求和得到偏置梯度。
6. 参数更新：所有层梯度均在旧参数上计算，再同步执行学习率为 0.1 的 SGD 更新；记录第 0、1、10、50、150 步的梯度、损失与测试准确率。
7. 消融分析：在同一 seed 下比较四组增益/偏置组合，先求单个 seed 的差和交互项，再计算五个 seed 的均值及样本标准差。禁止以测试准确率为依据挑选种子。
8. 验证：分别对 Sigmoid 和其一阶导数做中心有限差分，另对小型网络全部 28 个参数逐一扰动计算损失。数值与手工反向传播误差必须小于 1e-9，方可进入训练实验。

## 6. Experimental Setup | 实验设置

| Setting | Value |
|---|---|
| Scalar input | -40,-20,-10,-5,0,5,10,20,40 |
| Precision | float16/32/64, identical integer inputs |
| Chain | 5 preactivations × 3 weight values × 6 depths |
| Dataset | Synthetic teacher classification; 512 independent 16-dimensional standard normal samples per seed |
| Labels | 1 if x·v>0, else 0; v is a normalized Gaussian teacher |
| Split | First 256 train, last 256 held-out test; no tuning on test |
| Model | Width 16, hidden depths 2,8,16; dense MLP, no skip/norm |
| Initialization | Gaussian hidden std gain/sqrt(16), hidden bias 0 or 5; separate fixed readout draw, zero readout bias |
| Activation | Sigmoid 2×2 gain/bias; tanh control gain 1, bias 0 |
| Optimizer | Full-batch SGD, learning rate 0.1, 150 simultaneous updates, no momentum or weight decay |
| Seeds | 11,23,37,53,71 |
| Precision for training | float64 CPU NumPy |
| Checkpoints | 0,1,10,50,150 |
| Total training | 3 depths × 5 conditions × 5 seeds = 75 runs, 375 checkpoint records |

Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8. Exact run metadata is archived in results/metadata.json. Seed pairing applies within a depth and dataset replicate. The synthetic problem is intentionally simple so that optimization rather than dataset complexity dominates; generalization to real datasets is not established.

## 7. Results | 实际运行结果

### 7.1 Reproduction of the supplied experiment (float64 stable)

| z | Sigmoid | Derivative |
|---:|---:|---:|
| -20 | 2.06115362e-9 | 2.06115361e-9 |
| -10 | 0.0000453979 | 0.0000453958 |
| -5 | 0.0066928509 | 0.0066480567 |
| 0 | 0.5 | 0.25 |
| 5 | 0.9933071491 | 0.0066480567 |
| 10 | 0.9999546021 | 0.0000453958 |
| 20 | 0.9999999979 | 2.06115361e-9 |

Reproduces the original pattern and validates symmetry/maximal slope, resolving the small rounding in the supplied z=±10 values.

### 7.2 Actual finite-difference checks

| Test | Maximum absolute error |
|---|---:|
| First derivative (401 points) | 1.27819e-11 |
| Second derivative (401 points) | 4.60561e-12 |
| All 28 MLP parameters | 1.03315e-11 |

All checks passed. A second isolated execution regenerated all six CSV files and the metadata JSON byte-for-byte identically. These absolute errors are not a guarantee of small relative errors in deeply saturated tails.

### 7.3 Precision stress results (selected)

| z | dtype | Product slope p(1-p) | Stable slope |
|---:|---|---:|---:|
| 10 | FP16 | 0 | 4.54187e-5 |
| 10 | FP32 | 4.54167e-5 | 4.53958e-5 |
| 20 | FP16 | 0 | 0 |
| 20 | FP32 | 0 | 2.06115e-9 |
| -20 | FP32 | 2.06115e-9 | 2.06115e-9 |
| 20 | FP64 | 2.06115369e-9 | 2.06115361e-9 |

FP16 at z=20 underflows in both formulas. FP32 at +20 rounds p to 1 but retains q; the stable slope remains nonzero. At -20 FP32 product works because p lies near zero, showing that numerical arithmetic can break mathematical symmetry.

### 7.4 Training and gradient diagnostics

| Activation, gain, bias | Depth | Initial median G1 | Initial median R | Final test accuracy mean |
|---|---:|---:|---:|---:|
| Sigmoid 1,0 | 2 | 0.0191659 | 0.3394 | 64.61% |
| Sigmoid 1,0 | 8 | 2.15348e-06 | 6.670e-5 | 50.78% |
| Sigmoid 1,0 | 16 | 1.39294e-11 | 4.0514e-10 | 49.61% |
| Sigmoid 4,0 | 16 | 1.0257e-5 | 5.16918e-4 | 47.03% |
| Sigmoid 1,5 | 16 | 1.5106e-31 | 4.01318e-29 | 49.61% |
| Sigmoid 4,5 | 16 | 1.60508e-11 | 2.03964e-9 | 47.81% |
| Tanh 1,0 | 16 | 2.82773e-2 | 0.722203 | 94.69% |

![Four-panel result figure: scalar activation, controlled chains, gradients and training accuracy](results/saturation_study.svg)

Panel C plots absolute early-layer gradients, while panel D shows final test accuracy and descriptive SD across seeds. The dashed 50% line is a balanced-label reference, not necessarily each sample's majority-class accuracy. All 75 runs completed and all recorded losses/weight gradients were finite. No runs were filtered.

中文：深度 16 的普通 Sigmoid 初始化使首层梯度中位数约为 1.39e-11，而相同增益的 tanh 对照约为 2.83e-2。提高增益虽改善首层梯度，但 150 步训练结果并未同步改善；说明首层梯度大小并不能单独预测性能。

## 8. Ablation Study | 消融实验

The 2×2 sigmoid design isolates gain and bias at each depth; the tanh comparison is separate and not part of this factorial. Below are depth-16 results; the complete paired contrasts are archived for all depths.

| Gain | Bias | Initial low-slope fraction | Final accuracy mean ± sample SD |
|---:|---:|---:|---:|
| 1 | 0 | 0.00% | 49.61 ± 2.14% |
| 4 | 0 | 7.44% | 47.03 ± 7.10% |
| 1 | 5 | 66.69% | 49.61 ± 2.14% |
| 4 | 5 | 55.22% | 47.81 ± 5.43% |

The negative gain–bias interaction for low-slope fraction (-18.91 percentage points) shows that the gain effect differs between bias conditions. It does not establish a beneficial causal intervention beyond this randomized synthetic design. Gain 4 with zero bias at depth 2 yields 70.00% final mean test accuracy versus 64.61% for gain 1; at depth 16 it yields 47.03% versus 49.61%. The larger gain is thus not uniformly helpful. Because R can rise while absolute first gradients remain tiny, absolute norms and test loss are necessary checks.

中文：在相同随机种子和网络深度下改变单个因素与两个因素，保存完整交互项。偏置 +5 产生明显的局部饱和；增大权重增益可能改善部分梯度指标，但并不能保证训练准确率提高。

## 9. Discussion and Limitations | 讨论与局限性

- Mathematical sigmoid saturation is a smooth limiting phenomenon; an exactly zero computed gradient for finite z can arise from finite precision.
- A low-slope cutoff cannot capture all contraction: gain-1 depth-16 sigmoid has zero recorded initial low-slope fraction yet very weak gradients. Repeated slopes below 0.25 are sufficient to explain a possible attenuation regime, with weight norms and alignment also important.
- The stable slope calculation cannot restore information lost during upstream quantization or underflow; it is a local arithmetic improvement, not a cure for vanishing gradients.
- Tanh and sigmoid differ in centering, output range, derivative scale, and saturation curve. Their comparison does not isolate just one of these properties.
- Five seeds, one synthetic task family, small width and one optimizer budget are insufficient to establish robust generalization, statistical significance, or optimal hyperparameters.
- No actual Transformer, gate-based recurrent network, GPU mixed precision, or Hessian spectral analysis was run. A next study could compare matched residual and gated architectures, depth-dependent Jacobian singular values, HVP-based curvature, and mixed-precision kernels under a pre-specified protocol.
- Numeric derivative checks are in float64 using absolute tolerances; extreme-tail relative accuracy requires an independent high-precision reference.
- PyTorch verification is included but not executed here. The reported training results come entirely from the executed NumPy implementation.

中文：本研究的证据来自有限宽度的合成分类问题，不代表所有深度网络或 Transformer。下一阶段需要真实数据集、多种优化器、残差结构、混合精度与 Hessian 谱对照，才能评估更广泛的研究假设。

## 10. Conclusion | 结论

The supplied sigmoid saturation experiment is reproduced and connected to a controlled depth-chain analysis, numerical precision testing, and paired classification ablations. The maximum derivative is exactly 0.25, the low-slope threshold has a closed-form preactivation boundary, and deep compositions can strongly attenuate gradients even without individual units crossing the selected threshold. Stable algebra avoids certain numerical zeros but cannot remove mathematical contraction or underflow. The pilot training results support using absolute gradients, slope distributions, and held-out outcomes jointly instead of relying on a single saturation statistic.

中文：完成标量实验复现、数学证明、可重复实验与消融研究。结论是局部饱和、深度传播和浮点精度必须分别分析。此研究可作为进一步探索 Transformer 梯度动力学与不确定性估计的数学基础，而非已经完成的大模型实证研究。

## References | 参考文献

1. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. IEEE Transactions on Neural Networks, 5(2), 157–166. https://doi.org/10.1109/72.279181
2. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS, PMLR 9, 249–256. https://proceedings.mlr.press/v9/glorot10a.html
3. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML, PMLR 28(3), 1310–1318. https://proceedings.mlr.press/v28/pascanu13.html

## Reproduction instructions | 复现指南

From this directory, create a Python virtual environment and run:

~~~bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python experiment.py
python plot_results.py
# Optional independent verification, requires PyTorch:
python verify_torch.py
~~~

| File | Purpose |
|---|---|
| experiment.py | Scalar precision, depth-chain sweep, manual backprop, training, tests, paired contrasts |
| plot_results.py | Recreate the four-panel visualization |
| verify_torch.py | Optional independent autograd check |
| results/scalar_precision.csv | All input/dtype numerical comparisons |
| results/scalar_chain.csv | Controlled chain values |
| results/training_runs.csv | Every seed/condition/checkpoint |
| results/layer_diagnostics.csv | Per-layer statistics for every checkpoint |
| results/summary.csv | Means, sample SDs and medians |
| results/paired_ablation.csv | Seed-paired factorial contrasts |
| results/metadata.json | Actual run configuration and passed checks |
| results/saturation_study.svg | Generated plot |

The earlier user-provided seven-point table is the motivating experiment; all new numeric results in sections 7–8 were recomputed from the included code and raw outputs. No external dataset or network download is required for the NumPy experiments.
