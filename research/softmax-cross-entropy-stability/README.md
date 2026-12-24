# Numerical Stability of Softmax and Cross-Entropy in Transformer Training
# Transformer 训练中 Softmax 与交叉熵的数值稳定性研究

**Reproducible exploratory research / 可复现探索性研究**

Keywords: Log-Sum-Exp, numerical precision, attention, cross-entropy, gradients, Hessian, underflow, overflow.

## 1. Abstract / 研究摘要

We examine the discrepancy between real-arithmetic equivalence and floating-point behavior in Transformer attention and classification. We derive shifted Softmax, direct log-domain negative log-likelihood, their gradients, the Softmax Jacobian, logit Hessian and attention vector-Jacobian product. We use paired stress tests to distinguish exponential overflow, true-class probability underflow and input rounding. We execute 700 numerical groups (128 logits per group), 80 attention groups (256 query rows per group) and 80 training runs of a small residual self-attention model. In FP16, a true-class gap of 20 yields no finite loss-and-gradient rows for the two probability-domain variants, whereas direct shifted cross-entropy remains finite in all 640 pooled rows. Under injected common score and logit offsets of 100 in FP32 training, only jointly stabilized attention and cross-entropy complete all five seeds. Without stress, all variants complete and achieve the same mean test accuracy (89.6875%). These results isolate numerical vulnerabilities; they do not establish superior natural training convergence or large-model performance.

本研究从数学等价性与有限精度之间的差异出发，推导 Softmax、Log-Sum-Exp、交叉熵、梯度、Hessian 和注意力反向传播。通过固定随机种子、分数偏移与真实类别间距扰动，分别识别指数溢出、概率下溢和输入量化误差。700 组数值实验、80 组注意力实验及 80 次小型 Transformer 式模型训练均已执行。联合稳定方法在双重偏移压力下全部完成训练，但干净条件下精度与其他方法基本相同。结果属于可复现的数值机制验证，而非大规模模型性能或原创算法优越性的证明。

## 2. Introduction / 研究背景与问题

The exponential operation in attention and classification converts large differences of logits into orders-of-magnitude differences of weights. In exact arithmetic, adding a common constant does not alter probabilities; in low precision it may make exp overflow, or remove meaningful differences during rounding. Further, even correctly normalized probabilities can round a rare target to zero, so taking their logarithm can fail. These mechanisms must be distinguished from optimizer instability and gradient saturation.

- **RQ1:** At what input offsets and target gaps do probability-domain and direct log-domain implementations fail?
- **RQ2:** How much of the residual error is caused by the precision of the input versus subsequent arithmetic?
- **RQ3:** Does stabilizing attention alone or loss alone prevent training failures under isolated and combined perturbations?
- **RQ4:** Do stable and naïve implementations agree when all intermediate values remain representable?

Hypotheses: shifting protects the exponentials from positive overflow; loss-domain computation additionally protects the loss and gradient from target probability underflow; FP32 computation after FP16 input storage can improve some arithmetic error but cannot recover lost input bits; no accuracy gain is expected from equivalent formulas on the clean task.

研究目的不是改变 Transformer 的概率模型，而是让数学上同一个模型在浮点环境下可靠计算，并量化失败原因。特别区分整体平移、类别间距、注意力分数放大和真实训练梯度爆炸。

## 3. Related Work / 相关论文与方法

Vaswani et al. [1] use scaled dot-product attention, whose normalization across keys is a Softmax. Blanchard, D. Higham and N. Higham [2] analyze shifted and unshifted log-sum-exp and Softmax, including the effects of overflow, underflow and rounding. Micikevicius et al. [3] develop mixed-precision training using a higher-precision master copy and loss scaling. PyTorch [4,5] exposes logit-domain cross-entropy and LogSoftmax so that users need not calculate the logarithm of an explicitly rounded probability.

Our contribution is an educational, controlled reproducibility study: independently vary score normalization and loss evaluation, use explicit differentiation rather than a black-box optimizer, and report numerical failures separately from accuracy. Max shifting and log-domain loss are established methods, not claimed as newly invented algorithms. Loss scaling addresses backward gradient range; it is complementary and is not tested here.

相关文献表明标准稳定公式已有充分理论支持。本项目的新价值是有控制的实验设计、严格的数值诊断与从公式到代码的透明验证，不是宣称发现新 Softmax。

## 4. Mathematical Foundation / 完整数学推导

### 4.1 Definitions and notation / 定义与符号

| Symbol | Meaning / 含义 | Shape |
|---|---|---|
| $z$ | logits / 未归一化分数 | $C$ |
| $y$ | target class index / 真实类别 | scalar |
| $e_y$ | target one-hot vector | $C$ |
| $p$ | normalized class probabilities | $C$ |
| $m$ | largest logit | scalar |
| $u$ | shifted logit vector | $C$ |
| $L$ | negative log-likelihood | scalar |
| $J,H_z$ | probability Jacobian, logit Hessian | $C\times C$ |
| $X$ | input sequence | $T\times d$ |
| $Q,K,V$ | projected queries, keys, values | $T\times d$ |
| $S,A$ | attention scores and probabilities | $T\times T$ |
| $G_B$ | derivative of loss with respect to array $B$ | same as $B$ |

All logs are natural logs. Formulas assume finite logits and at least one valid class/key in every row; fully masked rows need an explicit policy. Differentiation below is in exact arithmetic, not a derivative of the discontinuous floating-point rounding operation.

### 4.2 Softmax shift invariance / 平移不变性证明

$$
p_i(z)=\frac{\exp(z_i)}{\sum_{j=1}^C\exp(z_j)}.
$$

For any finite scalar $c$,

$$
\begin{aligned}
p_i(z+c\mathbf{1})
&=\frac{\exp(z_i+c)}{\sum_j\exp(z_j+c)}\\
&=\frac{\exp(c)\exp(z_i)}{\exp(c)\sum_j\exp(z_j)}\\
&=p_i(z).
\end{aligned}
$$

Choose $m=\max_j z_j$, $u_i=z_i-m$. Then $u_i\leq 0$ and at least one $u_i=0$.

$$
\boxed{p_i=\frac{\exp(u_i)}{\sum_j\exp(u_j)}}.
$$

Every exponential is in $(0,1]$ in real arithmetic, and $1\leq\sum_j\exp(u_j)\leq C$. Thus individual exponentials cannot overflow after shifting when subtraction is representable; the denominator cannot vanish. A finite-format sum can still overflow if the number of classes is sufficiently large, and extremely negative shifted values may underflow or subtraction itself may overflow for extreme finite inputs. Upcast before subtraction/reduction when required.

平移操作消去所有类别共有的常数，不改变概率；它能消除正指数溢出，但不能保证极小概率不下溢。

### 4.3 Log-Sum-Exp and direct cross-entropy / 直接交叉熵

Define

$$
\begin{aligned}
\mathrm{LSE}(z)&=\log\sum_j\exp(z_j)\\
&=\log\left(\exp(m)\sum_j\exp(z_j-m)\right)\\
&=m+\log\sum_j\exp(u_j).
\end{aligned}
$$

Cross-entropy for one-hot target is

$$
\begin{aligned}
L(z,y)&=-\sum_i(e_y)_i\log p_i\\
&=-\log p_y\\
&=-\log\left(\frac{\exp(z_y)}{\sum_j\exp(z_j)}\right)\\
&=\mathrm{LSE}(z)-z_y\\
&=\boxed{\log\sum_j\exp(u_j)-u_y}.
\end{aligned}
$$

The last ordering is important: it avoids forming a large $m+\log\sum_j\exp(u_j)$ only to subtract a nearly equal $z_y$. The loss remains meaningful even when a computed $p_y$ equals zero. If the true loss exceeds the format's range, wider output precision is required; no formula can represent an unrepresentable exact result.

对于真实类别概率极小的情形，先计算概率再取对数可能得到无穷大；直接用平移分数计算损失可避免这条失效路径。

### 4.4 Gradient and Jacobian / 一阶导数与 Jacobian

Let $D=\sum_k\exp(z_k)$. Quotient rule gives

$$
\begin{aligned}
\frac{\partial p_i}{\partial z_j}
&=\frac{\delta_{ij}\exp(z_i)D-\exp(z_i)\exp(z_j)}{D^2}\\
&=p_i\delta_{ij}-p_ip_j\\
&=\boxed{p_i(\delta_{ij}-p_j)}.
\end{aligned}
$$

Hence

$$
J=\mathrm{diag}(p)-pp^T,
\qquad J\mathbf 1=0.
$$

Differentiating direct loss:

$$
\begin{aligned}
\frac{\partial L}{\partial z_j}
&=\frac{\exp(z_j)}{\sum_i\exp(z_i)}-\delta_{jy}\\
&=p_j-\delta_{jy}.
\end{aligned}
$$

$$
\boxed{\nabla_z L=p-e_y.}
$$

The components sum to zero and each lies in $[-1,1]$. The true-class gradient remains approximately $-1$ for a grossly wrong confident prediction, even if target probability underflows. In contrast, the explicit probability-domain graph first computes $\partial L/\partial p_y=-1/p_y$; when that intermediate is infinite, multiplication by zero in the Jacobian can produce NaN. Computing the simplified logit gradient avoids the dangerous intermediate. At finite probabilities both expressions agree.

### 4.5 Hessian, positive semidefiniteness and smoothness / 二阶导与证明

Since $e_y$ is constant, $H_z=\nabla_z^2 L=J$. Let $v\in\mathbb R^C$ and $\mu=\sum_i p_iv_i$.

$$
\begin{aligned}
v^T H_z v&=\sum_i p_i v_i^2-\left(\sum_i p_i v_i\right)^2\\
&=\sum_i p_i(v_i-\mu)^2\geq0.
\end{aligned}
$$

Thus $H_z$ is positive semidefinite, and the loss is convex in logits (not necessarily model parameters). The diagonal entry $p_i(1-p_i)$ equals the sum of absolute off-diagonal entries in row $i$. By Gershgorin's theorem, each eigenvalue lies between zero and $\max_i2p_i(1-p_i)\leq1/2$. Consequently the logit-space gradient is $1/2$-Lipschitz in Euclidean norm:

$$
\begin{aligned}
\nabla L(z+s)-\nabla L(z)&=\int_0^1H_z(z+ts)s\,dt,\\
\|\nabla L(z+s)-\nabla L(z)\|_2&\leq\tfrac12\|s\|_2.
\end{aligned}
$$

Then the descent lemma in logit space is

$$
L(z+s)\leq L(z)+\nabla L(z)^Ts+\tfrac14\|s\|_2^2.
$$

For the network $z=f_\theta(X)$, the parameter Hessian is

$$
H_\theta=J_f^T H_z J_f+\sum_i(p_i-(e_y)_i)\nabla_\theta^2 f_{\theta,i}.
$$

The second term can be indefinite; no global Transformer learning-rate guarantee follows from the logit bound.

### 4.6 Scaled dot-product attention / 注意力机制

One head uses

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad S=QK^T/\sqrt d.
$$

$$
A_{ij}=\frac{\exp(S_{ij}-m_i)}{\sum_k\exp(S_{ik}-m_i)},\quad m_i=\max_k S_{ik},\quad U=AV.
$$

If query and key components are independent with mean zero and variance one, then for a fixed pair their dot product has variance $d$ and scaling by $\sqrt d$ gives unit variance. Real trained components need not meet these assumptions.

For upstream gradient $G_U$,

$$
G_A=G_U V^T,\qquad G_V=A^T G_U.
$$

For each query row the Softmax vector-Jacobian product is

$$
(G_S)_{ij}=A_{ij}\left[(G_A)_{ij}-\sum_k A_{ik}(G_A)_{ik}\right].
$$

Hence

$$
G_Q=G_S K/\sqrt d,\qquad G_K=G_S^T Q/\sqrt d.
$$

For a causal or padding mask, only valid keys enter the maximum and sum; masked entries have zero weight. Fully masked rows must be rejected or explicitly yield zero output rather than subtracting $-\infty$ from itself. The pilot uses no masking and all rows contain six valid keys.

### 4.7 Floating-point limits / 浮点范围

If a floating format's largest finite number is $M$, then exponentials above approximately $\log M$ overflow (the specific rounding threshold may differ). Approximate thresholds:

| Format | Max finite | log(max finite) | log(min positive subnormal) |
|---|---:|---:|---:|
| FP16 | 65504 | 11.09 | -16.64 |
| FP32 | 3.40e38 | 88.72 | -103.28 |
| FP64 | 1.80e308 | 709.78 | -744.44 |

Values smaller than roughly half the minimum subnormal round to zero under round-to-nearest; some hardware flushes subnormals earlier. FP16 has 10 fraction bits, FP32 has 23, FP64 has 52. Representable spacing grows with magnitude. If two distinct logits quantize to the same stored value, computing their difference in FP32 cannot recover the distinction.

### 4.8 Three worked examples / 三个机器学习算例

**Example A: multiclass classifier, overflow.** For $z=(1000,1001,999)$, naïve FP64 exponentials overflow. Shift by 1001 to obtain $u=(-1,0,-2)$.

$$
D'=e^{-1}+1+e^{-2}=0.367879+1+0.135335=1.503214.
$$

$$
p\approx(0.244728,0.665241,0.090031).
$$

For target class 2 (one-based), $L=\log 1.503214\approx0.407606$ and

$$
\nabla_z L\approx(0.244728,-0.334759,0.090031).
$$

**Example B: highly confident wrong prediction, underflow.** Let $z=(0,-1000)$ and the second class be correct. $p_2$ rounds to zero in FP64, leading to $-\log 0=+\infty$ on the probability path. With direct loss,

$$
L=\log(1+e^{-1000})-(-1000)\approx1000,\qquad g\approx(1,-1).
$$

**Example C: attention and gradient.** Let one query have scores $(100,101,99)$ with scalar values $(2,4,8)$. After shift the weights equal Example A. Thus

$$
U=2(0.244728)+4(0.665241)+8(0.090031)\approx3.87067.
$$

If the upstream derivative of $U$ is 1, then

$$
G_S=A\odot(V-U\mathbf 1)\approx(-0.45781,0.08604,0.37177).
$$

The score-gradient sum is zero up to rounding, consistent with shift invariance.

## 5. Methodology / 详细算法设计

### 5.1 Research workflow: detailed derivation and numerical calculations / 实验流程：逐步数学推导与数值计算

**Objective / 研究目标.** Explain precisely how each of the ten experimental stages is derived from the mathematics and translated into a computational operation. The small hand-calculated examples below illustrate the formulas; quantities explicitly labeled **measured** are taken from the already executed CSV/JSON files. The examples do not replace or enlarge the reported training experiment.

#### Step 1 — Construct the FP64 reference and verify first- and second-order identities / 建立双精度参考值并验证一阶、二阶导数

Let $z=(z_1,\ldots,z_C)^T$ be a finite logit vector, $y$ the target index, and $e_y$ its one-hot vector. Start from the categorical likelihood:

$$
P(Y=y\mid z)=\frac{e^{z_y}}{\sum_{j=1}^{C}e^{z_j}}.
$$

Taking the negative natural logarithm gives

$$
\begin{aligned}
L(z,y)&=-\log P(Y=y\mid z)\\
&=-\log e^{z_y}+\log\sum_{j=1}^{C}e^{z_j}\\
&=-z_y+\log\sum_{j=1}^{C}e^{z_j}.
\end{aligned}
$$

Let $m=\max_j z_j$ and $u=z-m\mathbf 1$. Factor the common exponential out of the sum:

$$
\begin{aligned}
\sum_j e^{z_j}&=e^m\sum_j e^{z_j-m},\\
\log\sum_j e^{z_j}&=m+\log\sum_j e^{u_j},\\
L(z,y)&=m+\log\sum_j e^{u_j}-z_y\\
&=\boxed{\log\sum_j e^{u_j}-u_y}.
\end{aligned}
$$

The reference uses this final expression in FP64 and $p_i=e^{u_i}/\sum_j e^{u_j}$. FP64 is a numerical reference rather than exact symbolic arithmetic.

Differentiate the original smooth expression (the shift cancels mathematically):

$$
\begin{aligned}
\frac{\partial L}{\partial z_i}
&=\frac{\partial}{\partial z_i}\log\sum_j e^{z_j}
-\frac{\partial z_y}{\partial z_i}\\
&=\frac{e^{z_i}}{\sum_j e^{z_j}}-\delta_{iy}\\
&=p_i-\delta_{iy}.
\end{aligned}
$$

Using the quotient rule, with $D=\sum_k e^{z_k}$,

$$
\begin{aligned}
\frac{\partial^2 L}{\partial z_j\partial z_i}
&=\frac{\partial p_i}{\partial z_j}\\
&=\frac{\delta_{ij}e^{z_i}D-e^{z_i}e^{z_j}}{D^2}\\
&=p_i(\delta_{ij}-p_j).
\end{aligned}
$$

Therefore $g=p-e_y$ and $H_z=\mathrm{diag}(p)-pp^T$.

**Worked calculation / 数值算例.** Use $z=(2,1,0)^T$, target class 3 (one-based; index 2 in code). Then $m=2$, $u=(0,-1,-2)^T$ and

$$
\begin{aligned}
D'&=1+e^{-1}+e^{-2}\\
&=1+0.3678794412+0.1353352832\\
&=1.5032147244,\\
p&=\frac{(1,0.3678794412,0.1353352832)^T}{1.5032147244}\\
&\approx(0.665241,0.244728,0.090031)^T,\\
L&=\log(1.5032147244)-(-2)\\
&=2.4076059644,\\
g&\approx(0.665241,0.244728,-0.909969)^T.
\end{aligned}
$$

For the Hessian, compute the entries, for example

$$
H_{11}=0.665240956(1-0.665240956)\approx0.222695,
$$

$$
H_{12}=-0.665240956(0.244728471)\approx-0.162803.
$$

Assemble all entries:

$$
H_z\approx
\begin{bmatrix}
0.222695&-0.162803&-0.059892\\
-0.162803&0.184836&-0.022033\\
-0.059892&-0.022033&0.081925
\end{bmatrix}.
$$

Check translation invariance by $g^T\mathbf1=0$ and $H_z\mathbf1=0$. For $v=(1,-1,0)^T$,

$$
H_zv\approx(0.385499,-0.347640,-0.037859)^T,\qquad
v^TH_zv\approx0.733139>0.
$$

In general, $v^TH_zv=\sum_i p_i(v_i-\sum_jp_jv_j)^2\geq0$, so the Hessian is positive semidefinite. Section 5.1 Step 10 independently checks these derivatives by central differences.

中文解释：先用最大值平移与直接对数域公式求参考概率和损失，然后分别通过商法则和链式法则推导梯度与 Hessian。零和梯度、零行和 Hessian 及半正定性来自同一个平移不变性质。

#### Step 2 — Generate paired logits and target labels / 固定随机种子并生成配对样本

For each seed $s\in\{11,23,37,53,71\}$, create $N=128$ independent vectors in $\mathbb R^{16}$ and class indices:

$$
z^{(s)}_{ni}\sim\mathcal N(0,1),
\qquad y^{(s)}_n\sim\mathrm{Uniform}\{0,\ldots,15\}.
$$

A complete seed-specific matrix has shape $128\times16$, with $128\cdot16=2048$ logits. Five seeds give $640$ vectors per condition, or $10{,}240$ logit elements per condition.

The same $(z^{(s)},y^{(s)})$ is used for each arithmetic method at a fixed seed and stress level. For two methods $a,b$, define a paired difference

$$
d_{sn}=L_a(z^{(s)}_n,y^{(s)}_n)-L_b(z^{(s)}_n,y^{(s)}_n).
$$

Pairing cancels the variation from drawing different input vectors; calculate differences only when both losses are finite, and separately report joint coverage. For illustration, if two methods on a fixed example return $2.408$ and $2.4076059644$, their signed difference is $0.0003940356$. This is a rounded illustrative value, not a new experimental CSV observation.

The explicit experimental inputs are generated in the NumPy loop in [study.py](study.py): reset the generator with each seed before drawing logits and targets. Across stress type, level, seed and method/dtype, there are:

$$
2\text{ stresses}\times7\text{ levels}\times5\text{ seeds}
\times(4+3+3)\text{ dtype/method combinations}=700\text{ groups}.
$$

FP16 has four methods (including promotion to FP32); FP32 and FP64 have three each. Thus $700\times128=89{,}600$ evaluated vector/method instances, not 89,600 independent underlying draws.

中文解释：不同数值方法使用相同数据和真实类别，随机种子是独立重复实验的单位。每组的 128 个向量不能简单等同于独立 Transformer 训练实验。

#### Step 3 — Derive independent offset and target-gap interventions / 分别设计整体偏移与真实类别间距压力

Define the offset intervention $z^{(c)}=z+c\mathbf1$ and the target-gap intervention $z^{(g)}=z-ge_y$, with $c,g\in\{0,10,20,50,100,500,1000\}$. In exact arithmetic,

$$
\begin{aligned}
p_i(z+c\mathbf1)
&=\frac{e^{c}e^{z_i}}{e^{c}\sum_j e^{z_j}}=p_i(z),\\
L(z+c\mathbf1,y)&=L(z,y).
\end{aligned}
$$

By contrast, let $D_{-y}=\sum_{j\ne y}e^{z_j}$, holding all other logits fixed. Then

$$
\begin{aligned}
p_y(z-ge_y)&=\frac{e^{z_y-g}}{D_{-y}+e^{z_y-g}},\\
L(z-ge_y,y)&=\log(D_{-y}+e^{z_y-g})-z_y+g,\\
\frac{dL(z-ge_y,y)}{dg}&=1-p_y(z-ge_y).
\end{aligned}
$$

The gap increases true loss and may cause the stored target probability to underflow; it is not a probability-preserving shift.

**Offset example.** Starting from Step 1's $z=(2,1,0)^T$, set $c=100$ to get $(102,101,100)^T$. FP32 $\log M_{\mathrm{FP32}}\approx88.72$; every naïve exponential exceeds the finite range. Shifting by 102 restores $(0,-1,-2)^T$, so the correct loss remains 2.4076059644.

**Target-gap example.** Use $z=(0,0)^T$, target class 2, and $g=20$. Then $z^{(g)}=(0,-20)^T$ and

$$
\begin{aligned}
p_y&=\frac{e^{-20}}{1+e^{-20}}\approx2.0611536\times10^{-9},\\
L&=\log(1+e^{-20})+20\approx20.0000000021,\\
\nabla_z L&\approx(0.999999998,-0.999999998)^T.
\end{aligned}
$$

In FP16 the smallest positive subnormal is $2^{-24}\approx5.9604645\times10^{-8}$, so this target probability rounds to zero under rounding to nearest. The probability-domain path yields $-\log 0=+\infty$; direct loss remains representable near 20 with gradient $(1,-1)^T$. This demonstrates distinct failure mechanisms.

中文解释：共同偏移不改变类别之间的差异，主要用来测试指数溢出；降低真实类别分数会改变分类概率，主要用来测试小概率的下溢和倒数溢出。两种压力分别进行，而不是混为一个变量。

#### Step 4 — Quantization and arithmetic variants / 浮点量化与算法选择

Define the storage conversion $Q_b(z)=\mathrm{round}_b(z)$, where $b$ is FP16, FP32 or FP64. In the main benchmark compare the calculated loss $\widehat L_{b,a}(Q_b(z),y)$ for arithmetic variant $a$ against $L_{64}(z,y)$. The total signed error decomposes exactly as

$$
\begin{aligned}
\widehat L_{b,a}(Q_b(z),y)-L_{64}(z,y)
&=\underbrace{\widehat L_{b,a}(Q_b(z),y)-L_{64}(Q_b(z),y)}_{\text{arithmetic error relative to FP64}}\\
&\quad+\underbrace{L_{64}(Q_b(z),y)-L_{64}(z,y)}_{\text{input quantization error relative to FP64}}.
\end{aligned}
$$

The existing experiment reports the total error. The decomposition describes an additional diagnostic that could be implemented by running FP64 on the quantized vectors; it is not reported as a separate executed experiment.

The four computational graphs are:

$$
\begin{aligned}
L_{\mathrm{naive}}&=-\log\frac{e^{z_y}}{\sum_j e^{z_j}},\\
L_{\mathrm{shifted\ prob}}&=-\log\frac{e^{u_y}}{\sum_j e^{u_j}},\\
L_{\mathrm{direct}}&=\log\sum_j e^{u_j}-u_y,\\
L_{\mathrm{promoted}}&=L_{\mathrm{direct,FP32}}(Q_{\mathrm{FP16}}(z),y).
\end{aligned}
$$

For normal binary floating point with $f$ fraction bits, spacing in the binade $[2^k,2^{k+1})$ is $2^{k-f}$. Near 1000, $512\leq1000<1024$ and FP16 has $f=10$, so $\mathrm{ULP}=2^{9-10}=0.5$.

**Numerical example.** For logits $z=(1000.1,1000.2,1000.4)^T$,

$$
Q_{\mathrm{FP16}}(z)=(1000,1000,1000.5)^T.
$$

The original shifted vector is $(-0.3,-0.2,0)^T$. After FP16 storage it is $(-0.5,-0.5,0)^T$. Calculate

$$
p_{\mathrm{original}}=\frac{(e^{-0.3},e^{-0.2},1)^T}{e^{-0.3}+e^{-0.2}+1}
\approx(0.289433,0.319873,0.390694)^T,
$$

$$
p_{\mathrm{quantized}}=\frac{(e^{-0.5},e^{-0.5},1)^T}{2e^{-0.5}+1}
\approx(0.274069,0.274069,0.451863)^T.
$$

Using high-precision shifted arithmetic on both representable inputs,

$$
\begin{aligned}
\|p_{\mathrm{quantized}}-p_{\mathrm{original}}\|_1
&\approx0.015365+0.045804+0.061169\\
&=0.122338.
\end{aligned}
$$

Even FP32 computation after FP16 storage cannot reconstruct the first two logits' original difference of 0.1. Therefore promotion before a sensitive operation can reduce arithmetic error, but it cannot undo prior rounding.

中文解释：将输入先保存为 FP16 可能丢失分数之间的细小差异。之后转成 FP32 只会提高后续运算精度，无法自动恢复这些已丢失的信息。

#### Step 5 — Derive numerical validity and error metrics / 有限值判定与误差计算

For row $n$, define three indicators evaluated before aggregation:

$$
I_{L,n}=\mathbf1[L_n\text{ finite}],\quad
I_{p,n}=\mathbf1[p_n\text{ all finite}],\quad
I_{g,n}=\mathbf1[g_n\text{ all finite}].
$$

The valid-row indicator and numerical survival rate are

$$
I_n=I_{L,n}I_{p,n}I_{g,n},\qquad
N_f=\sum_{n=1}^N I_n,\qquad
r_{\mathrm{valid}}=\frac{N_f}{N}.
$$

Loss mean absolute error and gradient Euclidean error are calculated on the valid subset $F$:

$$
E_L=\frac{\sum_{n\in F}|\widehat L_n-L_n^*|}{N_f},
\qquad
E_g=\frac{\sum_{n\in F}\sqrt{\sum_i(\widehat g_{ni}-g^*_{ni})^2}}{N_f}.
$$

Probability L1 error in the implementation uses its own finite-probability row set $F_p$:

$$
E_p=\frac{\sum_{n\in F_p}\sum_i|\widehat p_{ni}-p^*_{ni}|}{|F_p|}.
$$

**Worked example.** Suppose four rows have finite status $(1,1,0,1)$, and for the three valid rows the absolute loss errors are $(0.01,0.02,0.03)$. Then

$$
N_f=1+1+0+1=3,\quad r_{\mathrm{valid}}=3/4=75\%,\quad E_L=(0.01+0.02+0.03)/3=0.02.
$$

For one gradient pair, $\widehat g=(0.66,0.25,-0.91)^T$, $g^*=(0.665240956,0.244728471,-0.909969427)^T$,

$$
\begin{aligned}
\|\widehat g-g^*\|_2
&=\sqrt{(-0.005240956)^2+(0.005271529)^2+(-0.000030573)^2}\\
&\approx0.00743351.
\end{aligned}
$$

If $N_f=0$, the error is undefined, not zero. A reported mean error of zero in such a group would incorrectly reward numerical failure. In the raw results, undefined values are blank; in JSON summaries they are null.

**Measured result:** at FP16 true-class gap $g=20$, direct shifted loss has $640/640=100\%$ valid rows and pooled conditional loss MAE $0.0062559484$, compared with $0/640=0\%$ for shifted probability followed by log. FP32 computation on the stored FP16 vectors has $640/640$ valid rows and MAE $0.0037944588$. These values are from [summary.json](results/summary.json).

中文解释：首先分别检查损失、概率、梯度是否有限，再计算有效率和误差。失败样本必须保留在有效率的分母中；条件误差不能单独用于判断方法的优劣。

#### Step 6 — Derive the attention-score amplification test / 注意力矩阵计算与压力实验

For $T$ tokens and query/key dimension $d_k$,

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad
S=\alpha QK^T/\sqrt{d_k},\quad A_{ij}=\frac{e^{S_{ij}-m_i}}{\sum_{\ell}e^{S_{i\ell}-m_i}},
\quad U=AV.
$$

If components of $q_i$ and $k_j$ are independent, zero-mean, unit-variance, then

$$
\begin{aligned}
\mathrm{Var}(q_i^Tk_j)
&=\mathrm{Var}\left(\sum_{\ell=1}^{d_k}q_{i\ell}k_{j\ell}\right)\\
&=\sum_{\ell=1}^{d_k}\mathrm{Var}(q_{i\ell}k_{j\ell})=d_k,\\
\mathrm{Var}(q_i^Tk_j/\sqrt{d_k})&=1,\\
\mathrm{Var}(\alpha q_i^Tk_j/\sqrt{d_k})&=\alpha^2.
\end{aligned}
$$

This is an idealized independent-component assumption, not a guarantee for learned queries and keys.

**Small matrix calculation.** Choose $d_k=2$, $\alpha=100\sqrt{2}$ and

$$
Q=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
K=\begin{bmatrix}1&0.99\\1.01&1\end{bmatrix},\quad
V=\begin{bmatrix}2\\4\end{bmatrix}.
$$

Then

$$
S=\frac{100\sqrt2}{\sqrt2}QK^T=
\begin{bmatrix}100&101\\99&100\end{bmatrix}.
$$

Both rows become $(-1,0)$ after subtracting their row maximum. Therefore

$$
A=\frac{1}{e^{-1}+1}\begin{bmatrix}e^{-1}&1\\e^{-1}&1\end{bmatrix}
\approx\begin{bmatrix}0.268941&0.731059\\0.268941&0.731059\end{bmatrix}.
$$

$$
U=AV\approx
\begin{bmatrix}
0.268941(2)+0.731059(4)\\
0.268941(2)+0.731059(4)
\end{bmatrix}
=\begin{bmatrix}3.462117\\3.462117\end{bmatrix}.
$$

The naïve FP32 exponentials of scores at least 99 overflow; shifted normalization obtains finite attention weights. This example uses two tokens only to make the calculation transparent. In the actual score probe the dimensions are $T=8,d_k=16$, 32 sequences per group and $\alpha\in\{1,10,50,100\}$:

$$
5\text{ seeds}\times4\text{ scales}\times2\text{ dtypes}\times2\text{ normalizers}=80\text{ groups}.
$$

At $\alpha=100$, there are $32\times8\times5=1280$ query rows per dtype/method. **Measured:** naïve FP16 produces 15 finite rows ($15/1280=1.171875\%$); naïve FP32 produces 284 ($284/1280=22.1875\%$). Both shifted variants produce 1280 finite rows (100%). See [attention.csv](results/attention.csv) and [summary.json](results/summary.json).

中文解释：分数放大后观察注意力输出的稳定性。利用每个查询行的最大值进行平移，而不是对整个注意力矩阵减去同一个不相关的行最大值，在保持每行概率的前提下避免正指数溢出。

#### Step 7 — Complete self-attention forward and backward propagation / 完整 Transformer 前向传播与反向传播

The actual model in Section 5.5 has $T=6,d=8,h=12,C=2$. Count every trainable element:

$$
4d^2+(dh+h)+(hd+d)+(dC+C)
=256+108+104+18=486.
$$

The following intentionally reduced example ($T=2,d=h=1,C=2$) preserves the same computational structure for manual calculation. It is a worked example, not an additional training run.

**A. Forward propagation / 前向计算**

Set

$$
X=\begin{bmatrix}0\\1\end{bmatrix},\quad
W_Q=W_K=W_V=W_O=W_1=W_2=1,\quad b_1=b_2=0,\quad
W_c=\begin{bmatrix}1&-1\end{bmatrix},\quad b_c=(0,0).
$$

Choose target class 2, so $e_y=(0,1)$. First,

$$
Q=K=V=X,\quad S=QK^T=\begin{bmatrix}0&0\\0&1\end{bmatrix},\quad
A=\begin{bmatrix}0.5&0.5\\0.268941&0.731059\end{bmatrix}.
$$

Compute successive layers:

$$
\begin{aligned}
U=AV&=(0.5,0.731058579)^T,\\
R=X+UW_O&=(0.5,1.731058579)^T,\\
D=RW_1+b_1&=(0.5,1.731058579)^T,\\
F=\tanh(D)&\approx(0.462117157,0.939180906)^T,\\
B=R+FW_2+b_2&\approx(0.962117157,2.670239484)^T.
\end{aligned}
$$

Average over the two tokens:

$$
\begin{aligned}
h_{\mathrm{pool}}&=(0.962117157+2.670239484)/2\\
&=1.816178321,\\
z=h_{\mathrm{pool}}W_c&=(1.816178321,-1.816178321),\\
p&\approx(0.974227998,0.025772002),\\
L&=\log(1+e^{-3.632356642})+3.632356642\\
&\approx3.658466560.
\end{aligned}
$$

**B. Output-layer and FFN gradients / 输出层和前馈网络梯度**

Use the direct cross-entropy derivative:

$$
g_z=p-e_y=(0.974227998,-0.974227998).
$$

Then

$$
\begin{aligned}
G_{W_c}&=h_{\mathrm{pool}}^Tg_z\approx(1.769371769,-1.769371769),\\
G_{b_c}&=g_z,\\
G_h&=g_zW_c^T=0.974227998+0.974227998=1.948455995,\\
G_B&=(G_h/2,G_h/2)^T=(0.974227998,0.974227998)^T.
\end{aligned}
$$

For $B=R+FW_2+b_2$:

$$
\begin{aligned}
G_{W_2}&=F^TG_B\\
&=0.462117157(0.974227998)+0.939180906(0.974227998)\\
&\approx1.365183806,\\
G_{b_2}&=\mathbf1^TG_B=1.948455995.
\end{aligned}
$$

Using $d\tanh(a)/da=1-\tanh^2(a)$,

$$
\begin{aligned}
G_D&=(G_BW_2^T)\odot(1-F^2)\\
&\approx(0.766179400,0.114899697)^T,\\
G_{W_1}&=R^TG_D=0.5(0.766179400)+1.731058579(0.114899697)\\
&\approx0.581987805,\\
G_{b_1}&=0.766179400+0.114899697=0.881079097,\\
G_R&=G_B+G_DW_1^T\approx(1.740407398,1.089127694)^T.
\end{aligned}
$$

**C. Attention backward propagation / 注意力反向计算**

Because $R=X+UW_O$,

$$
\begin{aligned}
G_{W_O}&=U^TG_R\\
&=0.5(1.740407398)+0.731058579(1.089127694)\\
&\approx1.666419843,\\
G_U&=G_RW_O^T=G_R,\\
G_A&=G_UV^T=
\begin{bmatrix}0&1.740407398\\0&1.089127694\end{bmatrix},\\
G_V&=A^TG_U.
\end{aligned}
$$

For each query use the rowwise Jacobian-vector formula:

$$
(G_S)_{ij}=A_{ij}\left[(G_A)_{ij}-\sum_{\ell}A_{i\ell}(G_A)_{i\ell}\right].
$$

First row calculation:

$$
\begin{aligned}
m_G&=0.5(0)+0.5(1.740407398)=0.870203699,\\
(G_S)_{11}&=0.5(0-0.870203699)=-0.4351018495,\\
(G_S)_{12}&=0.5(1.740407398-0.870203699)=0.4351018495.
\end{aligned}
$$

Second row calculation:

$$
\begin{aligned}
(G_S)_{21}&=-(0.268941421)(0.731058579)(1.089127694)\approx-0.214135502,\\
(G_S)_{22}&\approx0.214135502.
\end{aligned}
$$

Thus

$$
G_S\approx\begin{bmatrix}-0.435102&0.435102\\-0.214136&0.214136\end{bmatrix}.
$$

Since $S=QK^T/\sqrt d$ and $d=1$,

$$
G_Q=G_SK,\quad G_K=G_S^TQ,\quad
G_{W_Q}=X^TG_Q,\quad G_{W_K}=X^TG_K,\quad G_{W_V}=X^TG_V.
$$

Substitute $X=Q=K=V=(0,1)^T$:

$$
\begin{aligned}
G_{W_Q}&=0.214135502,\\
G_{W_K}&=0.214135502,\\
G_{W_V}&=0.5(1.740407398)+0.731058579(1.089127694)\\
&\approx1.666419843.
\end{aligned}
$$

**D. Parameter update / 参数更新**

Use the experiment's learning rate $\eta=0.08$ and SGD formula

$$
\theta_{\mathrm{new}}=\theta-\eta\nabla_\theta L.
$$

For example,

$$
\begin{aligned}
W_Q^{\mathrm{new}}&=1-0.08(0.214135502)\\
&=0.982869160,\\
W_1^{\mathrm{new}}&=1-0.08(0.581987805)\approx0.953440976,\\
b_1^{\mathrm{new}}&=0-0.08(0.881079097)\approx-0.070486328.
\end{aligned}
$$

In the actual full batch, the class-head gradients are divided by $N=256$ and then all weight gradients are summed across examples. The derivative formulas and order of computation agree with the manual NumPy backpropagation in [study.py](study.py), while the numerical values above are for the deliberately smaller model.

中文解释：从输入矩阵开始，逐步计算 Q、K、V、注意力分数、Softmax、残差连接、前馈网络、池化、分类 logits 和交叉熵。反向传播则从损失对 logits 的一阶导数出发，使用矩阵链式法则依次求出十组参数的梯度，再用 SGD 更新。注意力矩阵的梯度行和为零，因此验证了平移不变性。

#### Step 8 — Derive the factorial ablation design / 双因素消融设计与训练稳定性计算

Let $a\in\{0,1\}$ denote naïve or max-shifted attention and $\ell\in\{0,1\}$ denote probability-domain or direct log-domain cross-entropy. Their combination is

$$
\mathcal M=\{(0,0),(1,0),(0,1),(1,1)\}.
$$

The four scenarios use $(c_A,c_L)\in\{(0,0),(100,0),(0,100),(100,100)\}$ at training steps $t\geq20$; before step 20 both offsets are zero. The shifted inputs are

$$
S_t'=S_t+c_A\mathbf1\mathbf1^T,\qquad
z_t'=z_t+c_L\mathbf1.
$$

Exact probabilities remain invariant. The experiment runs $4\times4\times5=80$ complete-or-failed training trajectories, each allowed up to 80 SGD updates.

Define $Y_{s,a,\ell,c}=1$ if the seed completes all 80 updates and otherwise 0. For the both-shifts scenario the **measured** cell means are

$$
\bar Y_{00}=0/5=0,\quad \bar Y_{10}=0,\quad
\bar Y_{01}=0,\quad \bar Y_{11}=5/5=1.
$$

A descriptive difference-in-differences interaction on the completion-probability scale is

$$
\begin{aligned}
\Delta_{A,L}
&=(\bar Y_{11}-\bar Y_{01})-(\bar Y_{10}-\bar Y_{00})\\
&=(1-0)-(0-0)=1.
\end{aligned}
$$

For attention-only stress, measured completion means are $(0,1,0,1)$ in method order $(00,10,01,11)$, so the averaged main effect of attention stabilization is

$$
\Delta_A=\frac{(1-0)+(1-0)}2=1.
$$

For classification-only stress, the measured completion means are $(0,0,1,1)$, giving $\Delta_L=((1-0)+(1-0))/2=1$. All are descriptive contrasts under injected offsets, not statistical proof of synergy in natural training.

中文解释：四种算法与四种压力条件交叉组合。通过分别打开和关闭注意力及损失稳定计算，观察单独作用与联合作用，而不是仅比较两套完全不同的模型。

#### Step 9 — Compare paired seeds, failures and held-out checkpoints / 配对比较、失败记录及测试集评估

For each trajectory define

$$
\tau_s=\min\{t\in\{0,\ldots,79\}:\text{a required intermediate or gradient is non-finite}\},
$$

setting $\tau_s=80$ if all 80 updates are completed. The completion rate is

$$
R=\frac{1}{5}\sum_{s\in\{11,23,37,53,71\}}\mathbf1[\tau_s=80].
$$

The implementation logs the first failure step (blank when completed) and evaluates the last finite in-memory parameter state using the clean stable test function. It stores checkpoint evaluation metrics, not serialized model checkpoint files; a failed run is still a failure even when its last finite checkpoint achieves reasonable accuracy.

**Measured paired test cross-entropy for A1_L1:**

| Seed | Clean | Both shifts | Completed under both |
|---|---:|---:|---|
| 11 | 0.2414453626 | 0.2414453626 | yes |
| 23 | 0.2512381673 | 0.2512381673 | yes |
| 37 | 0.3167425394 | 0.3167425394 | yes |
| 53 | 0.2293101251 | 0.2293101549 | yes |
| 71 | 0.1660203189 | 0.1660203040 | yes |

Source: [training.csv](results/training.csv). The completed both-shifts mean is

$$
\begin{aligned}
\bar L&=\frac{0.2414453626+0.2512381673+0.3167425394+0.2293101549+0.1660203040}{5}\\
&=\frac{1.2047565282}{5}\\
&\approx0.2409513056.
\end{aligned}
$$

For sample standard deviation,

$$
s_L=\sqrt{\frac{\sum_{i=1}^{5}(L_i-\bar L)^2}{5-1}}\approx0.0538529157.
$$

The individual test accuracies are $(0.875,0.890625,0.875,0.90625,0.9375)$:

$$
\overline{\mathrm{Acc}}=\frac{56+57+56+58+60}{5\cdot64}=0.896875.
$$

The paired mean difference between both-shifts and clean A1_L1 is approximately $2.98\times10^{-9}$, close to floating-point rounding scale. This is evidence of invariance in this controlled setting, not predictive improvement. Across all four scenarios and all methods, the **measured** completion rate is $45/80=56.25\%$; 35 failures occur at stress injection step 20.

If a cell has no completed seeds, its completed-run mean test loss is undefined; it must not be computed by quietly treating failed checkpoint metrics as completed trajectories.

中文解释：同一个随机种子的干净实验和压力实验进行配对，而不是比较不同初始参数。失败实验保留在统计分母中。平均测试损失和标准差只用于成功完成训练的样本，且必须同时报告成功率。

#### Step 10 — Validate derivatives and preserve reproducibility / 数值验证与可复现研究材料

Use the directional derivative identity for any differentiable loss:

$$
\begin{aligned}
\phi(t)&=L(\theta+tv),\\
\phi'(0)&=\nabla_\theta L(\theta)^Tv,\\
\phi''(0)&=v^TH_\theta v.
\end{aligned}
$$

By Taylor expansion around zero,

$$
\begin{aligned}
L(\theta+\varepsilon v)&=L(\theta)+\varepsilon g^Tv+\frac{\varepsilon^2}{2}v^THv+O(\varepsilon^3),\\
L(\theta-\varepsilon v)&=L(\theta)-\varepsilon g^Tv+\frac{\varepsilon^2}{2}v^THv+O(\varepsilon^3).
\end{aligned}
$$

Subtract and divide:

$$
\boxed{\frac{L(\theta+\varepsilon v)-L(\theta-\varepsilon v)}{2\varepsilon}
=g^Tv+O(\varepsilon^2)}.
$$

Analogously, a central difference on the gradient gives a Hessian-vector product in exact arithmetic up to $O(\varepsilon^2)$ truncation error for sufficiently smooth functions:

$$
\boxed{\frac{\nabla L(\theta+\varepsilon v)-\nabla L(\theta-\varepsilon v)}{2\varepsilon}
=Hv+O(\varepsilon^2)}.
$$

These formulas also incur floating-point cancellation/rounding; arbitrarily small $\varepsilon$ is not necessarily better.

**Numerical check on the Step 1 logits.** Let $v=(1,-1,0)^T$ and $\varepsilon=10^{-5}$. Compute

$$
\begin{aligned}
g^Tv&=0.6652409558-0.2447284711=0.4205124847,\\
L(z+\varepsilon v)&\approx2.4076101696058845,\\
L(z-\varepsilon v)&\approx2.4076017593561900,\\
\text{central difference}&=\frac{0.0000084102496945}{0.00002}\approx0.4205124847.
\end{aligned}
$$

For the second-order check, central differencing the Softmax probability vectors produces

$$
\frac{p(z+\varepsilon v)-p(z-\varepsilon v)}{2\varepsilon}
\approx(0.3854988285,-0.3476398485,-0.0378589800)^T,
$$

which matches $H_zv$ in Step 1. This is a logit-space Hessian check, not a claim that the entire Transformer parameter Hessian is PSD.

For every trainable weight $W$, the existing test chooses a normalized direction $V_W$ and verifies the analytic backpropagation against

$$
D_{\mathrm{FD}}=
\frac{L(W+\varepsilon V_W)-L(W-\varepsilon V_W)}{2\varepsilon},
\qquad D_{\mathrm{analytic}}=\sum_{ij}(G_W)_{ij}(V_W)_{ij}
$$

(with the corresponding elementwise sum for vectors). Other parameters remain fixed during the check. These tests use FP64 on smooth finite inputs.

From the research directory, reproduce the original experiment:

    python -m pip install -r requirements.txt
    OPENBLAS_NUM_THREADS=1 python study.py
    python -m unittest -v test_study

The actual stored [test log](results/tests.txt) reports seven passed tests, including the directional checks for all parameter arrays. The independent [PyTorch script](verify_torch.py) compares autograd to manual gradients and can be run after installing PyTorch; it remains unexecuted in the original NumPy-only environment.

| Reproducibility output | Research evidence |
|---|---|
| [micro.csv](results/micro.csv) | Seed-wise finite flags aggregated by group and numerical errors |
| [attention.csv](results/attention.csv) | Attention normalization validity and output error |
| [training.csv](results/training.csv) | Seed, scenario, method, failure step, checkpoint test metrics |
| [traces.csv](results/traces.csv) | Finite training steps, loss and gradient norm |
| [summary.json](results/summary.json) | Grouped numerical results and runtime versions |
| [stability.svg](results/stability.svg) | Visual comparison of FP16 stress and training completion |
| [tests.txt](results/tests.txt) | Executed mathematical test report |

中文解释：通过中心差分独立验证梯度和 Hessian-vector product，并将代码、随机种子、实际数值结果、失败记录和测试报告一起保存。上述手算例子的作用是理解和检查推导，而实际实验数据以保存的 CSV/JSON 为准。该扩展没有增加新的训练运行，也没有将可选 PyTorch 验证描述成已经运行。

### 5.2 Stable arithmetic pseudocode / 稳定算法

For rows of logits and integer labels:

    INPUT: logits z, class y, desired arithmetic precision
    1. Convert z to computation dtype (before subtraction).
    2. m = row_max(z)
    3. u = z - m
    4. e = exp(u)
    5. D = row_sum(e)
    6. p = e / D
    7. loss = log(D) - u[y]
    8. g = p - one_hot(y)
    9. Check finite loss, p, and g; do not silently repair invalid inputs.
    OUTPUT: loss, p, g

For mean loss over batch of size $N$, divide each row gradient by $N$. The stable implementation is $O(C)$ arithmetic and $O(C)$ working memory per row, matching naïve Softmax asymptotically. It avoids constructing the $C\times C$ Jacobian. Runtime and accelerator memory savings are not claimed because not benchmarked.

For attention, perform the same normalization along the key axis independently per query. Dense attention scores, weights and matrix products require $O(T^2d)$ compute and $O(T^2)$ intermediate space per head; the rowwise max adds $O(T^2)$ work. Blockwise/fused attention could reduce storage or traffic but is outside this pilot.

### 5.3 Experiment I: isolate three numerical mechanisms / 三种机制

For each seed draw 128 vectors $z\sim\mathcal N(0,I_{16})$ and uniformly random target indices. Apply either:

$$
z^{(c)}=z+c\mathbf1,\qquad c\in\{0,10,20,50,100,500,1000\},
$$

or

$$
z^{(g)}=z-g e_y,\qquad g\in\{0,10,20,50,100,500,1000\}.
$$

The first intervention preserves exact probabilities; the second creates a rare true class. Convert to the chosen storage dtype. Compare:

| Method | Normalizer | Loss path | Gradient path |
|---|---|---|---|
| naive_probability | raw exponentials | $-\log p_y$ | probability graph |
| shifted_probability | max-shift | $-\log p_y$ | probability graph |
| direct_shifted | max-shift | $\log\sum e^u-u_y$ | $p-e_y$ |
| direct_fp32 | FP32 max-shift of stored FP16 | direct | simplified |

The direct_fp32 variant is only tested with FP16 input, to separate arithmetic promotion from storage precision. NumPy dtype is explicit; this is not a hardware-native mixed-precision kernel study.

For reference calculate $L^*,p^*,g^*$ using float64 shifted arithmetic on the original stressed vectors before quantization. This is a high-precision reference, not exact arbitrary-precision ground truth. The comparison includes input-rounding error by design. To isolate arithmetic-only error in a follow-up, compare against the float64 conversion of the quantized inputs.

### 5.4 Experiment II: attention-score amplification / 注意力压力实验

Draw independent Q, K, V arrays with 32 sequences, eight positions and dimension 16. Form $S=\alpha QK^T/4$ for $\alpha\in\{1,10,50,100\}$. This alters attention sharpness and absolute magnitude. Compute reference $U^*=\mathrm{Softmax}(S)V$ in FP64; cast scores to FP16 or FP32 and perform naïve or shifted row normalization. Multiply weights by FP64 values to isolate score/normalizer error, not low-precision matrix multiplication. Store finite output fraction and finite-row output RMSE for each seed.

### 5.5 Experiment III: model architecture / 小型 Transformer 式模型

Let sequence length $T=6$, feature dimension $d=8$, hidden width $h=12$, classes $C=2$. Use a single-head, unmasked, residual encoder block with tanh FFN and mean pooling (no layer normalization or positional embedding).

$$
\begin{aligned}
Q&=XW_Q,\quad K=XW_K,\quad V=XW_V,\\
S&=QK^T/\sqrt d+c_A\mathbf1\mathbf1^T,\\
A&=\mathrm{Softmax}(S),\quad U=AV,\\
R&=X+UW_O,\\
D&=RW_1+b_1,\quad F=\tanh(D),\\
B&=R+FW_2+b_2,\\
h_\mathrm{pool}&=\frac1T\sum_{t=1}^T B_{t,:},\\
z&=h_\mathrm{pool}W_c+b_c+c_L\mathbf1.
\end{aligned}
$$

Weights: four $8\times8$ attention projections, FFN matrices $8\times12,12\times8$, class matrix $8\times2$, and biases of size 12, 8 and 2; total 486 trainable parameters. This model illustrates Transformer mechanisms but is not a production Transformer or an autoregressive language model.

### 5.6 Complete backpropagation / 完整反向传播过程

For example $n$, let $\bar g_n=(p_n-e_{y_n})/N$ for direct loss. For probability-domain loss, the code explicitly computes $\partial L/\partial p_y$ and the vector-Jacobian product before division by $N$.

Class head and pooling:

$$
G_{W_c}=\sum_n h_n^T\bar g_n,\quad G_{b_c}=\sum_n\bar g_n,\quad
(G_B)_{n,t,:}=\bar g_n W_c^T/T.
$$

For each example, suppress batch indices. FFN:

$$
G_{W_2}=F^TG_B,\quad G_{b_2}=\sum_t(G_B)_{t,:},\quad
G_D=(G_B W_2^T)\odot(1-F^2),
$$

$$
G_{W_1}=R^T G_D,\quad G_{b_1}=\sum_t(G_D)_{t,:},\quad
G_R=G_B+G_D W_1^T.
$$

Attention output:

$$
G_{W_O}=U^TG_R,\quad G_U=G_RW_O^T,\quad G_A=G_UV^T,\quad G_V=A^TG_U.
$$

Apply the rowwise attention vector-Jacobian product in Section 4.6 to get $G_S$, then

$$
G_Q=G_SK/\sqrt d,\quad G_K=G_S^T Q/\sqrt d,
$$

$$
G_{W_Q}=X^TG_Q,\quad G_{W_K}=X^TG_K,\quad G_{W_V}=X^TG_V.
$$

Sum each weight/bias gradient over the batch; the factor $1/N$ has already been applied at the head. Update every parameter simultaneously by full-batch SGD:

$$
\theta_{t+1}=\theta_t-\eta\nabla_\theta L_t,\qquad \eta=0.08.
$$

Offsets are fixed constants and have no derivative with respect to parameters. We use the analytic Softmax derivative on both attention variants once finite; no attempt is made to differentiate floating rounding.

### 5.7 Select the interventions / 双因素消融

| ID | Attention normalization A | Classification L |
|---|---|---|
| A0_L0 | naïve exponential | naïve probability then log |
| A1_L0 | shifted | naïve probability then log |
| A0_L1 | naïve exponential | direct shifted loss |
| A1_L1 | shifted | direct shifted loss |

For each method, run each scenario with each of the five seeds. Steps 0–19 are clean; inject $(c_A,c_L)$ during steps 20–79. Use $(0,0),(100,0),(0,100),(100,100)$. This is a factorial design, not an uncontrolled comparison of unrelated training runs.

For every step, execute forward pass, check finite attention/probabilities/loss/gradient, compute parameter gradients, log gradient norm, update only if finite. Stop at first failure. Store the last finite checkpoint's clean evaluation, but compare final losses/accuracy **only among completed runs**. Inspect failures as a separate endpoint, not as missing data to exclude.

### 5.8 Metrics and inference / 评价指标与统计分析

$$
r_\mathrm{valid}=\frac{\sum_{n=1}^N \mathbf1[\text{finite}(L_n,p_n,g_n)]}{N}.
$$

On finite rows only, compute mean absolute loss error, mean probability L1 error and mean gradient L2 error:

$$
E_L=\frac1{N_f}\sum_{n\in F}|L_n-L_n^*|,
\quad E_p=\frac1{N_f}\sum_{n\in F}\|p_n-p_n^*\|_1,
\quad E_g=\frac1{N_f}\sum_{n\in F}\|g_n-g_n^*\|_2.
$$

Undefined conditional error when $N_f=0$ is stored as null/blank. Probability L1 uses its own finite-probability subset. Conditional errors cannot be interpreted without coverage: a method failing on hard rows may have deceptively low conditional error.

For attention output, report root mean squared elementwise difference from reference among finite query rows. For training, report completion count, first failure step, held-out mean cross-entropy, accuracy, and sample SD of per-seed losses among completed runs. Log gradient norm $\|g_\theta\|_2$ at each successful step.

Seeds are experimental units, paired across methods. Rows within a seed share a generation setting and are not treated as independent model runs. Five seeds support exploratory descriptive analysis, not formal broad superiority claims; no significance test is asserted. Future larger studies should use paired seed bootstrap intervals, prespecified endpoints and multiple-comparison correction.

### 5.9 Validation and acceptance / 验证与验收标准

- Shift invariance under representable inputs.
- Naïve overflow and shifted finite weights.
- Wrong-class gap with finite direct loss despite zero stored true-class probability.
- Zero-sum logit gradient.
- Hessian PSD, upper bound and finite-difference Jacobian-vector product.
- Central directional derivative checks of all ten model parameter arrays in FP64.
- Equivalent clean-path gradient/loss before stress.
- Optional separate PyTorch autograd verification of model gradients and extreme logits; it is provided but not executed here.

The central-difference checker uses $\varepsilon=10^{-5}$ and verifies each parameter direction against $\langle G_W,v\rangle$ to seven decimal places. It operates on smooth finite inputs, not across a floating-point overflow discontinuity. Seven tests passed in the actual environment.

## 6. Experimental Setup / 实验设置

| Item | Value |
|---|---|
| Seeds | 11, 23, 37, 53, 71 |
| Microbench groups | 700, each 128 vectors with 16 classes |
| Score-probe groups | 80, each 256 query rows |
| Training runs | 4 methods × 4 scenarios × 5 seeds = 80 |
| Training/test | 256 / 64 locally generated sequences per seed, disjoint random draws |
| Data distribution | iid standard Gaussian features |
| Label | $\mathbf1[\mathrm{mean}(X_{:,0})+0.7\,\mathrm{mean}(X_{:,1})>0]$ |
| Sequence/model size | $T=6,d=8,h=12,C=2$, 486 parameters |
| Initialization | Gaussian weights SD $1/\sqrt{\text{fan-in}}$; zero biases; seed + 1000 |
| Optimization | full-batch FP32 SGD, learning rate 0.08, 80 updates |
| Stress onset | step 20 (zero-based) |
| Runtime | CPU, Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8 |

No external dataset, GPU, dropout, gradient clipping, Adam or autocast is used. Test data are not used to choose hyperparameters. Runs share initial weights and data for each seed. The machine's NumPy implementation may use wider internal arithmetic for some operations; this is explicitly a dtype-level test, not a bit-exact hardware kernel characterization.

Reproduce from this directory:

    python -m pip install -r requirements.txt
    OPENBLAS_NUM_THREADS=1 python study.py
    python -m unittest -v test_study

Optional independent implementation:

    python -m pip install torch
    python verify_torch.py

Files: [study.py](study.py), [test_study.py](test_study.py), [verify_torch.py](verify_torch.py), [raw micro](results/micro.csv), [raw attention](results/attention.csv), [training runs](results/training.csv), [training traces](results/traces.csv), [summary](results/summary.json), [test log](results/tests.txt).

## 7. Results / 实际实验结果

All reported values below are generated by the supplied execution, not illustrative predictions.

![Measured stability under stress and factorial completion counts](results/stability.svg)

### 7.1 FP16 microbenchmark / 数值稳定性

| Stress | Level | Naïve probability valid | Shifted probability valid | Direct shifted valid | Direct FP32 valid |
|---|---:|---:|---:|---:|---:|
| Offset | 20 | 0% | 100% | 100% | 100% |
| Offset | 1000 | 0% | 100% | 100% | 100% |
| Target gap | 20 | 0% | 0% | 100% | 100% |
| Target gap | 1000 | 0% | 0% | 100% | 100% |

Each cell pools 640 rows (five seeds × 128). Validity requires finite probabilities, loss and logit gradient together. At target gap 20, the average direct FP16 loss absolute error is 0.006256 versus 0.003794 after FP32 computation on quantized FP16 inputs. At gap 1000, those errors are 0.210371 and 0.124832. At common offset 1000, direct FP16 and promoted FP32 errors are approximately 0.122669 and 0.122641: upcasting cannot undo common-offset-induced input rounding. See the summary for all precision/stress combinations.

### 7.2 Attention score probe / 注意力输出

At amplification $\alpha=100$:

| Score dtype | Naïve finite output rows | Shifted finite output rows |
|---|---:|---:|
| FP16 | 1.171875% | 100% |
| FP32 | 22.1875% | 100% |

Each cell contains 1,280 query rows from five seeds. This examines score normalization in isolation with FP64 output multiplication, not the full precision behavior of a GPU attention kernel.

### 7.3 Training results / 训练稳定性

| Condition | A0_L0 | A1_L0 | A0_L1 | A1_L1 |
|---|---:|---:|---:|---:|
| Clean | 5/5 | 5/5 | 5/5 | 5/5 |
| Attention shift | 0/5 | 5/5 | 0/5 | 5/5 |
| Logit shift | 0/5 | 0/5 | 5/5 | 5/5 |
| Both shifts | 0/5 | 0/5 | 0/5 | 5/5 |

All failures occur at the first injected stress step (20); unstable variants are deliberately forced outside FP32 exponential range, not evidence that standard production training commonly fails this way. Of the 80 runs, 45 completed. Clean all-method mean accuracy is 89.6875%, and clean jointly stable test loss is 0.240951 ± 0.053853 (sample SD across five seeds). Jointly stable under both common offsets achieves mean accuracy 89.6875% and loss 0.240951 ± 0.053853. Completed methods have near-identical accuracy and losses, as expected from mathematical invariance. There is no measured clean-condition predictive improvement.

## 8. Ablation Study / 消融实验

The $2\times2$ training design isolates the two stabilizing operations. Under isolated score offsets, changing attention normalization alone is sufficient for completion. Under isolated classifier offsets, direct cross-entropy alone is sufficient. Joint protection is necessary in the combined intervention among the four tested configurations.

A separate ablation comparing shifted probability loss with direct shifted loss shows why max shifting alone is insufficient: the true-class probability underflows or its reciprocal overflows under target-gap stress, although the normalization itself remains defined. FP32 promotion of FP16 values improves some conditional loss/gradient accuracy, while persistent errors under large common offsets indicate quantization before promotion.

These interventions establish mechanism-specific evidence in this controlled setting. They do not prove that these methods are the only viable numerical formulations. Alternative stable implementations, including library fused cross-entropy and blockwise attention, deserve comparison.

## 9. Discussion / 实验解释与局限性

- The experiment validates established formulas and exposes two independent arithmetic pathways to failure. Correct forward normalization does not imply a finite downstream loss or gradient.
- Stable does not mean exact: losing small differences when storing large values can cause errors even with finite outputs, and genuine probability saturation can yield small attention derivatives.
- The training task is synthetic, tiny, CPU-based and short. It lacks LayerNorm, positional encodings, multi-head attention, causal masking, dropout, long contexts, pretrained models and true mixed-precision training. The artificial offsets are not evidence about their prevalence in real models.
- Input quantization and computation dtype are partly confounded when comparing float64 reference against quantized inputs; the FP16-input/FP32-compute ablation helps but does not fully decompose every error.
- FP64 reference is approximate. Extreme inputs might require arbitrary precision; rounded input logits cannot be recovered by arithmetic rearrangement.
- Five seeds and descriptive summaries are insufficient for statistical claims across architectures. Conditional finite-only metrics should always accompany failure rates.
- The PyTorch script was not run because PyTorch is unavailable in the execution environment. Independent NumPy directional derivative and Hessian checks did pass.

**Next research stage / 后续科研：** Use a real token-level task and a small multi-head causal Transformer; evaluate fused attention and cross-entropy, BF16/FP16/FP32 autocast, logit magnitude/spacing distributions, peak memory, throughput, gradient underflow and dynamic loss scaling. Include natural (unperturbed) training, long-context masks, calibration/NLL, 20+ seeds where feasible, paired confidence intervals and a hardware specification. Declare hypotheses and thresholds before running, distinguish numerical equivalence from predictive performance, and do not claim novelty before a systematic literature review.

## 10. Conclusion / 研究结论

Max shifting controls exponential overflow for representable finite inputs. Direct shifted cross-entropy removes the hazardous probability-log and reciprocal intermediates and supplies a bounded logit gradient. The two defenses target different operations in Transformer training. The executed factorial study verifies this separation under controlled offsets and gaps, with the jointly stabilized model preserving clean-task outcomes under both artificial offsets.

本研究为 Transformer 稳定性研究提供了理论证明、逐步推导、手工反向传播、数值测试和可复现消融基线。下一阶段需要真实语料、大模型结构与实际混合精度硬件验证，才能形成更具科研贡献的实验研究。

## 11. References / 学术参考文献

1. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 30*. https://arxiv.org/abs/1706.03762
2. Blanchard, P., Higham, D. J., & Higham, N. J. (2021). Accurately computing the log-sum-exp and softmax functions. *IMA Journal of Numerical Analysis*, 41(4), 2311–2330. https://doi.org/10.1093/imanum/draa038
3. Micikevicius, P., et al. (2018). Mixed Precision Training. *ICLR*. https://arxiv.org/abs/1710.03740
4. PyTorch documentation. CrossEntropyLoss (logit input). https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
5. PyTorch documentation. Softmax (LogSoftmax recommendation for NLLLoss). https://docs.pytorch.org/docs/stable/generated/torch.nn.Softmax.html
6. Horn, R. A., & Johnson, C. R. (2012). *Matrix Analysis*, 2nd ed. Cambridge University Press. Gershgorin disk theorem.

---

**Research integrity / 科研诚信:** This repository contains a reproducible exploratory study for doctoral research preparation. It is not peer reviewed, not a claim of publication or novelty, and not an admissions guarantee. All listed pilot figures are from actual runs; proposed extensions are not presented as completed.
