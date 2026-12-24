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

#### 5.1.1 Step 1 — Define the experimental grid and derive the saturation boundary | 建立实验网格与推导饱和阈值

**Input and controlled variables.** The scalar grid is
$$
\mathcal Z=\{-40,-20,-10,-5,0,5,10,20,40\},\quad
\mathcal D=\{\mathrm{FP16},\mathrm{FP32},\mathrm{FP64}\}.
$$
We evaluate the Cartesian product, so the precision experiment contains $9\times3=27$ rows. All integer inputs on this grid are exactly representable in the three formats; the comparison isolates arithmetic differences at these inputs rather than error introduced by quantizing a nonrepresentable input. The original seven points are retained, with ±40 added for stress testing.

Define $p=\sigma(z)$ and $d(z)=p(1-p)$. Differentiate the reciprocal using the chain rule:
$$
\begin{aligned}
p&=(1+e^{-z})^{-1},\\
d(z)&=-(1+e^{-z})^{-2}(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}
=p(1-p).
\end{aligned}
$$
Completing the square yields
$$
d(z)=\tfrac14-(p-\tfrac12)^2.
$$
Because $0<p<1$, the maximum $1/4$ is attained uniquely at $p=1/2$, hence at $z=0$. The operational low-slope threshold is $\tau=0.01$. Its units are slope, not probability or loss.

**Derive the boundary rather than choose arbitrary z.**
$$
\begin{aligned}
p(1-p)&=0.01\\
p^2-p+0.01&=0\\
p_{\pm}&=\frac{1\pm\sqrt{1-4(0.01)}}{2}\\
&=\frac{1\pm\sqrt{0.96}}{2}\\
p_-&\approx0.0101020514,\quad p_+\approx0.9898979486.
\end{aligned}
$$
Inverting the sigmoid gives $z=\ln[p/(1-p)]$. The two symmetric boundaries are
$$
\begin{aligned}
z_*&=\ln\left(\frac{0.9898979486}{0.0101020514}\right)\\
&=4.5848633391,\\
d(z)<0.01&\iff |z|>4.5848633391.
\end{aligned}
$$
Consequently z=±5 is classified as low slope, whereas z=0 is not. The threshold is a reporting convention and is fixed across runs.

The reference is $\hat d_{64}(z)=q/(1+q)^2$ with $q=\exp(-|z|)$ evaluated in float64. This provides a consistent numerical baseline, not an arbitrary-precision or exact symbolic oracle.

**中文推导：** 固定 9 个输入与 3 种精度，共 27 个组合。首先通过链式法则求一阶导数，再通过配方法证明最大值为 0.25。将低斜率阈值 0.01 代入二次方程，得到两个概率边界，再使用反 Sigmoid（logit）反解出临界输入 ±4.5848633391。这意味着 z=±5 已满足实验的低斜率判定，而 z=0 不满足。此阈值事先固定，不依据实验结果事后调整。

**Implementation:** sigmoid(), slope(), scalar() in experiment.py; step_1 in results/methodology_audit.json.

#### 5.1.2 Step 2 — Derive stable arithmetic and calculate precision errors | 稳定数值计算与误差推导

For $z\geq0$, let $q=e^{-z}$. Then
$$
p=\frac1{1+q},\qquad1-p=\frac{q}{1+q},
\qquad p(1-p)=\frac{q}{(1+q)^2}.
$$
For $z<0$, let $q=e^z$. Then $p=q/(1+q)$ and $1-p=1/(1+q)$. The same derivative expression results. Therefore
$$
\boxed{d_{\rm stable}(z)=\frac{\exp(-|z|)}{[1+\exp(-|z|)]^2}}.
$$
Although identical in exact real arithmetic, the two formulas round intermediate quantities differently on a computer.

**Worked calculation A — z=5 in float64.**
$$
\begin{aligned}
q&=e^{-5}=0.0067379470,\\
1+q&=1.0067379470,\\
p&=1/1.0067379470=0.9933071491,\\
d&=\frac{0.0067379470}{1.0135212939}
=0.00664805667079.
\end{aligned}
$$
The product expression uses $1-p=0.0066928509$ and yields the same result to the displayed digits.

**Worked calculation B — actual FP32 row at z=20.** Here
$$
q=e^{-20}\approx2.0611536224\cdot10^{-9}.
$$
The binary32 spacing immediately above 1 is $2^{-23}\approx1.19209\cdot10^{-7}$. Under ordinary round-to-nearest arithmetic, the half-spacing is $2^{-24}\approx5.96046\cdot10^{-8}$. Because $q$ is smaller than half this spacing, $1+q$ rounds to 1. Thus:
$$
\hat p_{32}=1,\quad d_{\rm product}=1(1-1)=0.
$$
But $q$ itself is representable to FP32 precision as a small nonzero number, and the stable expression retains it:
$$
d_{\rm stable,32}=2.06115369216775\cdot10^{-9}.
$$
The archived float64 reference is $2.061153613941849\cdot10^{-9}$. For each formula the absolute and relative errors are
$$
E_{\rm abs}=|d_{\rm computed}-\hat d_{64}|,\qquad
E_{\rm rel}=\frac{E_{\rm abs}}{|\hat d_{64}|}.
$$
The product's absolute error is the entire reference value; relative error is exactly 1 (100%). For the stable form,
$$
\begin{aligned}
E_{\rm abs}&\approx7.82259\cdot10^{-17},\\
E_{\rm rel}&=\frac{7.82259\cdot10^{-17}}{2.06115361394\cdot10^{-9}}
\approx3.79525\cdot10^{-8}.
\end{aligned}
$$
That is approximately $0.00000379525\%$ relative error. These are **recomputed archived values**, not arbitrary precision estimates.

At z=20 in FP16 the exponential itself underflows to zero: the smallest positive subnormal is $2^{-24}$, and $q<2^{-25}$, half that spacing. Both slope expressions therefore return zero in this experiment. Algebraic rearrangement can avoid subtraction cancellation but cannot always avoid representational underflow.

**中文推导：** 正负输入分别改写，最终得到稳定导数公式。在 FP32 的 z=20 情况下，概率由于舍入等于 1，直接计算 p(1-p) 得到 0，造成 100% 相对误差。稳定公式在相同精度保留非零指数项，使相对误差下降至约 $3.79525\times10^{-8}$。但 FP16 的指数项本身下溢，稳定公式也不能恢复已经丢失的信息。数学上的非零极小导数与计算机中的精确零必须分开。

**Implementation:** scalar(); results/scalar_precision.csv; step_2 in the audit.

#### 5.1.3 Step 3 — Derive central finite differences and verify all parameter gradients | 中心有限差分与全部参数梯度验证

**First-order difference.** For a smooth scalar function f, Taylor expansion around z gives
$$
\begin{aligned}
f(z+h)&=f(z)+hf'(z)+\tfrac{h^2}{2}f''(z)+\tfrac{h^3}{6}f'''(z)+O(h^4),\\
f(z-h)&=f(z)-hf'(z)+\tfrac{h^2}{2}f''(z)-\tfrac{h^3}{6}f'''(z)+O(h^4).
\end{aligned}
$$
Subtract the two expansions: constant and quadratic terms cancel. For a sufficiently smooth f, division by 2h gives the central difference $[f(z+h)-f(z-h)]/(2h)=f'(z)+O(h^2)$. Applying the same operator to the analytically computed d(z) approximates the second derivative of σ. Independently, the product rule yields
$$
\sigma''(z)=d(z)(1-2\sigma(z)).
$$

**Actual numerical trace at z=5, h=0.00001.**

| Operation | Recomputed value |
|---|---:|
| σ(5+h) | 0.9933072155559538 |
| σ(5−h) | 0.9933070825948204 |
| d(5+h) | 0.006647991080431635 |
| d(5−h) | 0.0066481222617869595 |

$$
\begin{aligned}
d_{\rm FD}(5)&=
\frac{0.9933072155559538-0.9933070825948204}{0.00002}\\
&\approx0.00664805667183,\\
d_{\rm analytic}(5)&=0.00664805667079,\\
|d_{\rm FD}-d_{\rm analytic}|&\approx1.04\cdot10^{-12}.
\end{aligned}
$$
For the second derivative,
$$
\begin{aligned}
\sigma''_{\rm FD}(5)
&=\frac{0.006647991080431635-0.0066481222617869595}{0.00002}\\
&\approx-0.00655906776622,\\
\sigma''_{\rm analytic}(5)
&=0.00664805667079[1-2(0.9933071490757153)]\\
&\approx-0.00655906776632.
\end{aligned}
$$
The difference is approximately $1.01\cdot10^{-13}$. The code evaluates first and second derivatives on 401 grid points, $z_i=-20+0.1i$, for i=0,…,400. It does not merely verify a single favorable point.

**Independent parameter perturbation.** For vector parameters θ and coordinate basis vector $e_j$,
$$
\frac{\partial\mathcal L}{\partial\theta_j}\approx
\frac{\mathcal L(\theta+he_j)-\mathcal L(\theta-he_j)}{2h}.
$$
Both evaluations freeze every other parameter and use identical data and labels. The separately initialized network has widths 3→3→3→1. Its parameter count is
$$
(3\cdot3+3)+(3\cdot3+3)+(3\cdot1+1)=28.
$$
Every one of these 28 coordinates is checked. Example: the actual first weight $W_{1,00}=0.08333415809261482$ (zero-based array indices) is perturbed by ±1e-5.

$$
\begin{aligned}
\mathcal L_+&=0.7279775207330228,\\
\mathcal L_-&=0.7279775518619164,\\
g_{\rm FD}&=(\mathcal L_+-\mathcal L_-)/(2h)\\
&=-0.00155644467869642,\\
g_{\rm backprop}&=-0.00155644467901602.
\end{aligned}
$$
The absolute discrepancy is about $3.20\cdot10^{-13}$. The worst errors across the full tests are 1.27819e-11, 4.60561e-12, and 1.03315e-11, respectively, all below 1e-9. This is an absolute-tolerance test; relative accuracy can still be poor in extreme tails. A finite-difference check may be affected by roundoff if h becomes too small.

**中文推导：** 对 z+h 与 z−h 做泰勒展开，相减后消去偶数阶项，再除以 2h，获得二阶精度的中心有限差分公式。二阶导数通过对解析一阶导数再做中心差分验证。对于网络的 28 个参数，一次只修改一个权重或偏置，重新计算前向损失，恢复原参数后与手工反向传播计算结果比较。上述微小误差来自实际执行的数值验证。

**Implementation:** experiment.test(); methodology_calculations.py recomputes the worked coordinate and every original test.

#### 5.1.4 Step 4 — Enforce a controlled preactivation and derive the deep gradient trajectory | 控制每层输入与推导深度梯度轨迹

To isolate depth and local slopes, define the scalar system
$$
h_l=\sigma(ah_{l-1}+b_l),\quad h_0=x_*,\quad l=1,\ldots,L.
$$
We require $z_l=ah_{l-1}+b_l=z_*$ at the chosen operating point. Solve the first equation for its bias, $b_1=z_*-ax_*$. Since $h_1=\sigma(z_*)$, solving the second equation gives $b_2=z_*-a\sigma(z_*)$. By induction the same latter bias enforces the target at every later layer. **The resulting biases are constants during differentiation; they are not updated as a function of a perturbed input.**

Let $x_*=1$, $a=4$, $z_*=5$ and $L=8$:
$$
\begin{aligned}
b_1&=5-4(1)=1,\\
h_1&=\sigma(4+1)=0.9933071490757153,\\
b_{l\ge2}&=5-4(0.9933071490757153)\\
&=1.026771403697139,\\
z_2&=4(0.9933071490757153)+1.026771403697139=5.
\end{aligned}
$$
Differentiate one layer:
$$
\frac{\partial h_l}{\partial h_{l-1}}
=d(z_l)\frac{\partial z_l}{\partial h_{l-1}}
=a\,d(z_l).
$$
The chain rule then gives exactly, at the controlled point,
$$
\frac{\partial h_2}{\partial h_0}=[a d(z_*)]^2,\qquad
\frac{\partial h_L}{\partial h_0}=[a d(z_*)]^L.
$$
Numerically:
$$
\begin{aligned}
r&=4(0.006648056670790156)=0.026592226683160625,\\
\log_{10}(r^8)&=8\log_{10}r=-12.601962366192474,\\
r^8&=10^{-12.601962366192474}=2.50056203862\cdot10^{-13}.
\end{aligned}
$$
The audit explicitly propagates eight forward layers with the constant biases, multiplies the eight local derivatives, and checks the product against the archived closed-form sweep. The original sweep covers 5 values of z, 3 weight values, and 6 depths, giving 90 rows.

When z*=0, d=0.25. For a=4 we obtain $r=1$ and for a=8 we get $r=2$, illustrating why bounded activation derivatives alone do not prove all gradients vanish. A weight gain in the scalar chain is not the same as the spectral norm of an MLP matrix.

**中文推导：** 通过求解各层偏置方程使预激活值始终为 5，再利用链式法则将单层梯度乘积扩展到 8 层。本例单层因子只有 0.0265922，八层后约 $2.50056\times10^{-13}$。实际审计再次按层计算前向传播和局部导数连乘，并与归档的闭式计算结果对比。固定偏置再求导这一条件十分关键。

**Implementation:** chain(), results/scalar_chain.csv, audit step_4.

#### 5.1.5 Step 5 — Generate the matched classification dataset | 配对数据生成与标签计算

For each seed s, NumPy first samples a $512\times16$ matrix $X$ with independent standard-normal entries, then draws a teacher $u\in\mathbb R^{16}$. Normalize:
$$
v=\frac{u}{\|u\|_2},\qquad
\|u\|_2=\sqrt{\sum_{j=1}^{16}u_j^2}.
$$
This gives $\|v\|_2^2=u^Tu/\|u\|_2^2=1$. Define the deterministic label according to the teacher hyperplane (no label noise):
$$
m_i=x_i^Tv=\sum_{j=1}^{16}x_{ij}v_j,\quad
y_i=\begin{cases}1&m_i>0\\0&m_i\le0.\end{cases}
$$
The first 256 samples are training data; the remaining 256 are held out. All activation, gain, bias and depth conditions within a seed use these same data, teacher and split.

**Worked example — actual first training sample, seed 11.** This seed generates $\|u\|_2=4.215127060979692$ and the first four normalized teacher components and input features below. The other 12 components are included in the actual dot product.

| j (zero-based) | $x_{0j}$ | $v_j$ |
|---:|---:|---:|
| 0 | 0.0341927673 | 0.3387957007 |
| 1 | 1.3597475403 | 0.0603198844 |
| 2 | 1.2247210786 | 0.2232553285 |
| 3 | -0.5103070768 | 0.2109727727 |

$$
\begin{aligned}
\sum_{j=0}^{3}x_{0j}v_j
&\approx (0.0341927673)(0.3387957007)\\
&+(1.3597475403)(0.0603198844)\\
&+(1.2247210786)(0.2232553285)\\
&+(-0.5103070768)(0.2109727727)\\
&=0.2593687849,\\
\sum_{j=4}^{15}x_{0j}v_j&=-0.7598044481,\\
m_0&=0.2593687849-0.7598044481\\
&=-0.5004356633<0,\quad y_0=0.
\end{aligned}
$$
The train set contains 117 positive labels, 139 negatives; test has 135 positives, 121 negatives in seed 11. The exact split is reproduced by the audit. We do not balance labels by resampling; each condition sees the original generated samples. Data seed s, hidden weight seed s+10000, and output readout seed s+20000 are separate deterministic streams.

**中文推导：** 先生成特征矩阵和教师向量，再用 L2 范数归一化教师向量。每个标签来自特征与教师向量的内积符号。在 seed=11 的真实首个样本中，内积为 −0.5004356633，故标签为 0。所有同一 seed 的模型使用完全相同的训练数据、测试数据和教师；不通过重新抽样人为平衡类别。

**Implementation:** data(seed); audit step_5.

#### 5.1.6 Step 6 — Design the factorial initialization and count runs | 初始化公式与全因子实验配置

For width n=16, define a base matrix $A_l$ with iid N(0,1) entries. For hidden gain g,
$$
W_l(g)=\frac{g}{\sqrt n}A_l.
$$
From $\mathbb E[A_{ij}]=0,\ \mathrm{Var}(A_{ij})=1$:
$$
\mathbb E[W_{ij}]=0,\quad
\mathrm{Var}(W_{ij})=\frac{g^2}{16},\quad
\mathrm{SD}(W_{ij})=\frac g4.
$$
For g=1, variance=0.0625 and SD=0.25; for g=4, variance=1 and SD=1. These are properties of the initialization distribution, not measurements of each finite matrix's entries. The hidden biases are either all 0 or all 5. The readout uses its own Gaussian stream and scale $1/\sqrt{16}$ with zero bias, regardless of hidden gain.

Example with an actual initialized element, seed 11, depth 2:
$$
A_{1,00}=4(-0.0986215069166)\approx-0.3944860276665,
$$
$$
W_{1,00}(1)=-0.0986215069166,\quad
W_{1,00}(4)=4W_{1,00}(1)=-0.3944860276665.
$$
The readout weight $W_{3,00}=-0.284942904103731$ is unchanged. At the same first sample, the original first-unit dot product is 0.4688267961471357. Compare the four treatment cells at that initial layer:
$$
\begin{array}{c|c}
(g,\beta)&z_{1,00}=g(0.4688267961471357)+\beta\\\hline
(1,0)&0.4688267961\\
(4,0)&1.8753071846\\
(1,5)&5.4688267961\\
(4,5)&6.8753071846
\end{array}
$$
The last two exceed the sigmoid threshold 4.5848633391 at this single unit. This illustrates the intervention; it does not guarantee that the entire network is saturated, since later activations change with the intervention.

| Condition | Activation | Hidden gain | Hidden bias |
|---|---|---:|---:|
| A | sigmoid | 1 | 0 |
| B | sigmoid | 4 | 0 |
| C | sigmoid | 1 | 5 |
| D | sigmoid | 4 | 5 |
| E | tanh comparison | 1 | 0 |

Three depths × five conditions × five seeds = 75 training runs. The first four cells form the 2×2 factorial; tanh is an additional comparison and not included in the interaction. Same-seed matrices are paired across common layers (scaled by the condition); changing activation may produce different hidden activations even with identical parameters. Tanh changes centering, output range and derivative scale as well as saturation, so it is not a one-property control.

**中文推导：** 由标准正态矩阵乘以 g/√16 得到初始化权重。标准差分别为 0.25 和 1；配对实验使用相同的基础矩阵而非重新抽取随机权重，因此增益 4 对应于原来的 4 倍权重。偏置加 5 改变预激活值。4 个 Sigmoid 组合形成全因子设计，另加 1 个 tanh 对照，总计 75 次实验。

**Implementation:** init(); audit step_6.

#### 5.1.7 Step 7 — Forward pass, BCE derivation, backward pass and simultaneous SGD update | 完整前向传播、损失推导、反向传播和参数更新

The trained network uses row-vector batch notation. In the following actual numerical trace, seed=11, depth=2, gain=1, bias=0, sigmoid, checkpoint 0, batch B=256, and learning rate 0.1. Indices 00 refer to row 0, column 0. It is a trace of the existing training configuration, not a separate training run or a toy network.

**A. Forward propagation with intermediate dot products.**
$$
H_0=X,\quad Z_1=XW_1+b_1,\quad H_1=\sigma(Z_1),\quad
Z_2=H_1W_2+b_2,\quad H_2=\sigma(Z_2).
$$
Shapes: X, Z1, H1, Z2, H2 are 256×16, hidden W matrices are 16×16, hidden biases 1×16. The 16×1 readout gives $T=H_2W_3+b_3$, shape 256×1.

For the first sample, first hidden unit, split the 16-term dot product into the first 4 and last 12 terms:
$$
\begin{aligned}
Z_{1,00}
&=\sum_{j=0}^{3}X_{0j}W_{1,j0}
+\sum_{j=4}^{15}X_{0j}W_{1,j0}+0\\
&=-0.4480266961463693+0.916853492293505\\
&=0.4688267961471357,\\
H_{1,00}&=\frac1{1+\exp(-0.4688267961471357)}\\
&=0.6151060372107056,\\
d_{1,00}&=0.6151060372107056(1-0.6151060372107056)\\
&=0.23675060019764768.
\end{aligned}
$$
All 16 components of H1 feed the next layer:
$$
\begin{aligned}
Z_{2,00}&=0.173012459084517-0.10827086925658591\\
&=0.06474158982793118,\\
H_{2,00}&=0.5161797464369332,\\
d_{2,00}&=0.5161797464369332(1-0.5161797464369332)\\
&=0.24973821580523659,\\
t_0&=-0.20230399837077165+0.003084511129349593\\
&=-0.19921948724142208,\\
p_0&=\sigma(t_0)=0.4503592000352929.
\end{aligned}
$$
The partial sums shown are real intermediate matrix-product quantities recomputed from all components. No terms have been assumed to be zero.

**B. Derive stable binary cross entropy.** For one example,
$$
\ell(t,y)=-y\ln p-(1-y)\ln(1-p),
\qquad p=\frac{1}{1+e^{-t}}.
$$
Using $\ln p=t-\ln(1+e^t)$ and $\ln(1-p)=-\ln(1+e^t)$:
$$
\begin{aligned}
\ell&=-y[t-\ln(1+e^t)]+(1-y)\ln(1+e^t)\\
&=\ln(1+e^t)-yt.
\end{aligned}
$$
For binary labels, this equals $\ln(1+e^{(1-2y)t})$, evaluated as logaddexp(0,(1−2y)t). Equivalently for signed margin m=(2y−1)t, the loss is logaddexp(0,−m). The log-sum-exp identity
$$
\ln(1+e^u)=\max(0,u)+\ln(1+e^{-|u|})
$$
avoids exponentiating a large positive value. For the first sample y=0:
$$
\begin{aligned}
\ell_0&=-\ln(1-p_0)
=-\ln(0.5496407999647071)\\
&=0.5984903050856892.
\end{aligned}
$$
The batch objective averages all 256 losses, not just this example: $\mathcal L=(1/256)\sum_i\ell_i=0.6910223856116267$ at checkpoint 0.

**C. Derive output derivative; distinguish probability and logit gradients.**
$$
\begin{aligned}
\frac{\partial\ell}{\partial p}
&=-\frac yp+\frac{1-y}{1-p}=\frac{p-y}{p(1-p)},\\
\frac{\partial p}{\partial t}&=p(1-p),\\
\frac{\partial\ell}{\partial t}
&=\frac{p-y}{p(1-p)}p(1-p)=p-y.
\end{aligned}
$$
This identity is valid for a real finite t. For computation we use $\sigma(t)$ for y=0, $-\sigma(-t)$ for y=1, avoiding a nearly-one subtraction. Because the batch loss is a mean,
$$
\Delta_3=\frac{P-Y}{256}\in\mathbb R^{256\times1}.
$$
For the actual first sample,
$$
\Delta_{3,0}=\frac{0.4503592000352929-0}{256}
=0.0017592156251378629.
$$

**D. Backpropagate through both hidden layers.** The chain rule with row-major matrices gives
$$
\Delta_l=(\Delta_{l+1}W_{l+1}^T)\odot d(Z_l),\quad l=2,1.
$$
For l=2, sample 0, hidden unit 0, the readout weight is $W_{3,00}=-0.284942904103731$:
$$
\begin{aligned}
\Delta_{2,00}
&=\Delta_{3,0}W_{3,00}d_{2,00}\\
&=(0.0017592156251378629)(-0.284942904103731)
(0.24973821580523659)\\
&=-0.00012518777615644567.
\end{aligned}
$$
For l=1, all 16 units of layer 2 contribute. Splitting the sum:
$$
\begin{aligned}
(\Delta_2W_2^T)_{00}
&=\sum_{j=0}^{3}\Delta_{2,0j}W_{2,0j}
+\sum_{j=4}^{15}\Delta_{2,0j}W_{2,0j}\\
&=-0.00004005524539253683-0.00011983501227620656\\
&=-0.00015989025766874337,\\
\Delta_{1,00}&=(-0.00015989025766874337)
(0.23675060019764768)\\
&=-0.000037854114468831536.
\end{aligned}
$$
Thus the gradient is formed by weight multiplication and a local activation derivative at each hidden layer. The output BCE cancellation does not cancel the hidden sigmoid slopes.

**E. Deduce the weight gradient from the affine layer and calculate one coordinate.**
Because $Z_{l,ij}=\sum_k H_{l-1,ik}W_{l,kj}+b_{l,j}$, its partial derivative with respect to $W_{l,uv}$ equals $H_{l-1,iu}$ if j=v and zero otherwise. Therefore
$$
\begin{aligned}
\frac{\partial\mathcal L}{\partial W_{l,uv}}
&=\sum_{i,j}\frac{\partial\mathcal L}{\partial Z_{l,ij}}
\frac{\partial Z_{l,ij}}{\partial W_{l,uv}}\\
&=\sum_iH_{l-1,iu}\Delta_{l,iv},\\
\nabla_{W_l}\mathcal L&=H_{l-1}^T\Delta_l,\quad
\nabla_{b_l}\mathcal L=\sum_i\Delta_{l,i,:}.
\end{aligned}
$$
For the first hidden weight $W_{1,00}$ its first-sample contribution is
$$
X_{00}\Delta_{1,00}
=(0.03419276725318417)(-0.000037854114468831536)
=-1.294336925608148\cdot10^{-6}.
$$
The other 255 sample contributions sum to 0.002398972443790079. The actual full-batch gradient is
$$
g_{W_{1,00}}=-0.000001294336925608148+0.002398972443790079
=0.0023976781068644716.
$$
The bias gradient $g_{b_{1,0}}=\sum_{i=0}^{255}\Delta_{1,i0}=0.00032409097511016625$. Note that Δ3 already contains the factor 1/256; no additional batch-size division is needed.

**F. Simultaneous SGD parameter update.**
$$
\begin{aligned}
W_{1,00}^{(1)}&=W_{1,00}^{(0)}-\eta g_{W_{1,00}}\\
&=-0.09862150691662493-0.1(0.0023976781068644716)\\
&=-0.09886127472731138,\\
b_{1,0}^{(1)}&=0-0.1(0.00032409097511016625)\\
&=-0.000032409097511016625.
\end{aligned}
$$
Apply the same operation to every element of every weight and bias array, using gradients computed entirely at the old parameter vector. Recompute the batch loss at the new vector:
$$
\mathcal L^{(1)}=0.6907275354460449,
\quad\mathcal L^{(1)}-\mathcal L^{(0)}\approx-0.000294850166.
$$
These two losses match checkpoints 0 and 1 in the archived training CSV. A lower loss on this step does not imply monotone loss over all possible models, learning rates and steps.

For each run, repeat the full-batch update 150 times; checkpoint 0 is before any update, checkpoints 1,10,50,150 are after the stated number of updates. There are 151 forward/backward evaluations in the loop (including the final diagnostic without a subsequent update), but exactly 150 SGD updates.

**中文推导：** 本例采用真实 seed=11、两层隐藏层的首个训练样本。先计算两次矩阵乘法及激活值，再计算 logit、概率和 BCE 损失。用链式法则证明输出误差为 p−y，批平均后除以 256；从输出层向隐藏层倒序传播，每次先乘权重转置再乘激活函数导数。权重梯度由样本激活转置与误差矩阵相乘得到，偏置梯度沿样本维度求和。实际演示首个权重如何将 256 个样本的贡献相加并执行 SGD，最后重新前向计算验证一步更新前后的批损失，与原始 CSV 一致。其余权重使用同样的公式同步更新。

**Implementation:** forward(), objective(), gradient(), train(); audit step_7.

#### 5.1.8 Step 8 — Derive and calculate layer and held-out diagnostics | 逐层指标和测试集指标的实际计算

For layer l we store each diagnostic from its B×n preactivation matrix. There are $Bn=256(16)=4096$ entries per hidden layer. Define
$$
\begin{aligned}
\mu_l&=\frac{1}{Bn}\sum_{i,j}Z_{l,ij},\\
RMS_l&=\sqrt{\frac1{Bn}\sum_{i,j}Z_{l,ij}^2},\\
\bar d_l&=\frac1{Bn}\sum_{i,j}d(Z_{l,ij}),\\
S_l&=\frac1{Bn}\sum_{i,j}\mathbf 1[d(Z_{l,ij})<0.01].
\end{aligned}
$$
RMS is the square root of mean squared preactivation, not its standard deviation; it does not subtract μ. For the run traced above, layer 1 at checkpoint 0, the actual sums are -60.08799664403984, 4228.438413054486, and 851.1627164724252 respectively. Substitute:
$$
\begin{aligned}
\mu_1&=-60.08799664403984/4096=-0.0146699210557,\\
RMS_1&=\sqrt{4228.438413054486/4096}=1.01603818675,\\
\bar d_1&=851.1627164724252/4096=0.207803397576,\\
S_1&=0/4096=0.
\end{aligned}
$$
For the whole hidden network, $\bar S=L^{-1}\sum_l S_l$. Equal width implies this equals the fraction of low-slope entries among all $LBn$ entries. For an actual gain-1, bias-5, depth-16 sigmoid run, seed 11, initialization:
$$
LBn=16(256)(16)=65536,\quad
\bar S=42812/65536=0.65325927734375.
$$
This is 65.3259% of all hidden-layer preactivation locations in this seed's training batch, not 65.3259% of parameters.

Weight gradients are matrices. Their Frobenius norms and first/last hidden ratio are
$$
G_l=\sqrt{\sum_{u,v}(\nabla_{W_l}\mathcal L)_{uv}^2},\quad R=G_1/G_L.
$$
For the depth-2 baseline trace,
$$
\begin{aligned}
G_1&=\sqrt{0.0003673323982548652}=0.019165917621,\\
G_2&=0.0185816495163,\\
R&=0.019165917621/0.0185816495163=1.03144328517.
\end{aligned}
$$
Both absolute norms and ratio are necessary. A large quotient alone is not evidence of healthy gradients if its denominator is very small. Here last refers to the last hidden layer, not the output readout. A zero denominator produces an undefined ratio, not a substituted zero.

Classification at the fixed decision threshold is $\hat y_i=\mathbf1[t_i\ge0]$; this is equivalent to probability ≥0.5 because sigmoid is increasing. On the 256 held-out examples in the traced initialization, 121 predictions are correct:
$$
Acc_{\rm test}=121/256=0.47265625=47.265625\%.
$$
The actual mean test BCE at this checkpoint is 0.7097476258065771. Test evaluation does not affect training updates. Repeating the same diagnostics for every seed and checkpoint yields 375 run-level rows and 3,250 layer records.

**中文推导：** 对预激活矩阵计算均值、均方根、平均导数和低斜率比例。注意 RMS 与标准差的区别；低斜率比例统计的是样本—神经元位置，不是权重数量。梯度范数需对权重矩阵的全部梯度平方求和后开根号，再计算首层和最后隐藏层的比值。测试准确率=分类正确数/测试样本数，测试集不参与梯度更新。上述指标均已逐层记录并和 CSV 对照。

**Implementation:** train(); results/layer_diagnostics.csv and training_runs.csv; audit step_8.

#### 5.1.9 Step 9 — Derive paired contrasts, factorial interaction, mean, SD and median | 配对差值、交互项与描述性统计

For a fixed depth, checkpoint and seed, denote the four sigmoid cell values by A=M(1,0), B=M(4,0), C=M(1,5), D=M(4,5). Holding the other factor fixed gives gain effect B−A at bias 0 and D−C at bias 5. Subtract these two effects:
$$
I=(D-C)-(B-A)=D-B-C+A.
$$
This difference-in-differences is zero for an additive cell pattern on the measured scale. A negative value says the gain effect is smaller at bias 5 than at bias 0; it does not by itself mean that gain is desirable. Compute I for each seed **before** aggregating; treating paired rows as independent would misrepresent variability.

The following are actual small-slope fractions for depth 16 at initialization, recomputed from the archived training CSV:

| Seed | A | B | C | D | I = D−B−C+A |
|---:|---:|---:|---:|---:|---:|
| 11 | 0 | 0.09925842 | 0.65325928 | 0.55696106 | -0.19555664 |
| 23 | 0 | 0.06245422 | 0.68139648 | 0.57435608 | -0.16949463 |
| 37 | 0 | 0.07960510 | 0.68254089 | 0.56509399 | -0.19705200 |
| 53 | 0 | 0.06864929 | 0.62786865 | 0.51770020 | -0.17881775 |
| 71 | 0 | 0.06210327 | 0.68946838 | 0.54696655 | -0.20460510 |

For seed 11, $I_{11}=0.5569610595703125-0.0992584228515625-0.65325927734375+0=-0.195556640625$. That is −19.5557 percentage points. Across all five seeds,
$$
\begin{aligned}
\bar I&=\frac{-0.19555664-0.16949463-0.19705200-0.17881775-0.20460510}{5}\\
&=-0.189105224609375,\\
s_I&=\sqrt{\frac{\sum_{s=1}^{5}(I_s-\bar I)^2}{5-1}}\\
&=\sqrt{0.0008354258723556995/4}=0.01445186728727208.
\end{aligned}
$$
The mean interaction is −18.9105 percentage points and the sample SD 1.4452 percentage points. The median is the third of the five sorted values, −0.195556640625. The original paired_ablation.csv includes mean and SD of the three pre-specified contrasts; the audit additionally computes this illustrative median. These are descriptive statistics, not confidence intervals or p-values.

**Final held-out accuracy example.** Depth=16, sigmoid gain=1, bias=0 after 150 updates. The raw seed-level accuracies are 0.47265625, 0.5078125, 0.4765625, 0.5, 0.5234375 (in seed order).
$$
\begin{aligned}
\bar A&=(0.47265625+0.5078125+0.4765625+0.5+0.5234375)/5\\
&=0.49609375,\\
s_A&=\sqrt{\sum_s(A_s-0.49609375)^2/4}\\
&=0.02139541240254555.
\end{aligned}
$$
Sorted accuracies have median 0.5. Report final mean 49.6094%, SD 2.1395 percentage points and median 50%. The sample SD describes inter-seed variability; no null-hypothesis test is performed, and outcomes across unrelated tasks have not been sampled.

**中文推导：** 在同一随机种子下先求增益差值与偏置差值，再通过差分中的差分推导交互项 D−B−C+A。以第一个种子为例，交互项为 −0.19555664，意味着增益效应在偏置 5 时比在偏置 0 时低 19.5557 个百分点。五个配对交互项求均值与样本标准差得到 −18.9105±1.4452 个百分点；该 ± 表示描述性标准差，不是置信区间。再从五个实际测试准确率推导均值、标准差与中位数，全部与归档数据一致。

**Implementation:** aggregate() and paired(); summary.csv; paired_ablation.csv; audit step_9.

#### 5.1.10 Step 10 — Reconstruct visualizations, validate counts and qualify conclusions | 可视化复现与科研验收

Each figure quantity has a defined source:
- Panel A: the theoretical σ(z) and d(z) evaluated on a dense plotting grid. Their scalar checkpoints are verified by the 27-row precision sweep.
- Panel B: for a unit-weight scalar chain, compute $L\log_{10}(d(z))$; plotting depth is a dense integer grid derived from the same analytic equation, not new MLP training.
- Panel C: query summary.csv at step=0 for the median G1 for each depth and condition. For depth=16, sigmoid (1,0), the plotted point is $1.3929432063396307\times10^{-11}$, displayed on a logarithmic vertical axis.
- Panel D: query summary.csv at step=150 for $100\bar A$ with error bar of $100s_A$. For the above depth-16 baseline, y=49.609375% and descriptive error bar ±2.139541 percentage points. These bars do not indicate confidence intervals.

The data integrity checks follow from the specified experimental design:

| Archived dataset | Count calculation | Actual rows |
|---|---:|---:|
| Scalar precision | 9×3 | 27 |
| Controlled chain | 5×3×6 | 90 |
| Training checkpoints | 75 runs×5 checkpoints | 375 |
| Layer diagnostics | (2+8+16)×5 conditions×5 seeds×5 checkpoints | 3,250 |
| Summary | 3 depths×5 conditions×5 checkpoints | 75 |
| Paired ablation | 3 depths×2 checkpoints×4 metrics×3 contrasts | 72 |

A completeness check confirms these row counts. Run experiment.test() again to verify derivatives, then recompute the examples in this section using:
~~~bash
OPENBLAS_NUM_THREADS=1 python methodology_calculations.py
python plot_results.py
~~~
The audit code independently regenerates selected inputs, derivatives, one actual SGD update and layer metrics, compares them to the archived numerical outputs, reaggregates paired results, and writes results/methodology_audit.json. The original experiment artifacts are not overwritten by this audit. plot_results.py regenerates the figure from the original summary file. To regenerate all original training rows, run experiment.py first, as described in the reproduction instructions below.

The required logic is: **mathematical identity → numerical substitution → actual code operation → archived result → qualified inference**. Claims about tail gradients must distinguish analytical attenuation, finite-precision arithmetic, and training behavior. Only the measured synthetic task and controlled cases support the empirical conclusions; no additional Transformer training or PyTorch run is implied by this methodology expansion.

**中文验收：** 图中每一个点都对应实际数据或明确的解析计算。检查 6 种数据表的记录数、逐项复算上述数学推导、验证实际训练中的参数更新，并从原始数据重新求统计量。新增审计脚本输出独立的 JSON 复算记录，不覆盖原来的实验结果。由理论到数值、由数值到代码、由代码到归档结果，最后才进行带局限性的研究解释。

**Audit status:** PASS. See [methodology_calculations.py](methodology_calculations.py) and [results/methodology_audit.json](results/methodology_audit.json) for the reproducible intermediate values supporting all ten steps. Decimal numbers in the explanatory text are rounded for readability; the script and JSON retain the computed values.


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
python methodology_calculations.py
# Optional independent verification, requires PyTorch:
python verify_torch.py
~~~

| File | Purpose |
|---|---|
| experiment.py | Scalar precision, depth-chain sweep, manual backprop, training, tests, paired contrasts |
| plot_results.py | Recreate the four-panel visualization |
| verify_torch.py | Optional independent autograd check |
| methodology_calculations.py | Recompute and verify the ten workflow calculations |
| results/methodology_audit.json | Actual intermediate calculations and audit status |
| results/scalar_precision.csv | All input/dtype numerical comparisons |
| results/scalar_chain.csv | Controlled chain values |
| results/training_runs.csv | Every seed/condition/checkpoint |
| results/layer_diagnostics.csv | Per-layer statistics for every checkpoint |
| results/summary.csv | Means, sample SDs and medians |
| results/paired_ablation.csv | Seed-paired factorial contrasts |
| results/metadata.json | Actual run configuration and passed checks |
| results/saturation_study.svg | Generated plot |

The earlier user-provided seven-point table is the motivating experiment; all new numeric results in sections 7–8 were recomputed from the included code and raw outputs. No external dataset or network download is required for the NumPy experiments.
