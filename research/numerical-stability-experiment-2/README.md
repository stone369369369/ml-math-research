# Experiment 2 — Numerical Stability of Equivalent Activation and Loss Formulations

# 实验二：等价激活函数与损失函数的数值稳定性研究

**Status / 状态:** Executed, reproducible CPU pilot study for graduate research preparation. This is a replication and controlled extension of established numerical methods, not a claim of novel algorithms or peer-reviewed findings. / 已运行、可复现的 CPU 科研训练实验；属于已有数值方法的复现及受控扩展，而非新算法或同行评审论文。

**Research question:** Can algebraically equivalent formulas improve the reliability of forward evaluation, gradient computation and optimization in low-precision machine learning?

**研究问题：** 在低精度机器学习中，数学等价变换能否提高前向计算、梯度计算与参数优化的可靠性？

[Measured summary](results/summary.json) · [Four benchmark cases](results/anchors.csv) · [Raw scalar results](results/scalar.csv) · [Raw vector results](results/softmax.csv) · [Training runs](results/training.csv) · [Test log](results/tests.txt)

**BCE-focused extension / BCE 专项研究（2026-12-28）：** [Ten-standard bilingual report, 140,454 method evaluations, executed PyTorch first/second derivatives, HVP and precision thresholds](bce-stability/README.md) · [Summary](bce-stability/results/summary.json) · [Figure](bce-stability/results/stability.svg). This new extension has its own executed PyTorch checks; it does not change the earlier experiment's verification status.

## 1. Abstract / 研究摘要

We compare direct and algebraically stabilized evaluations of Softplus, Softmax and binary cross-entropy (BCE) in FP16, FP32 and FP64. The experiment separates overflow, probability saturation, cancellation, underflow and input quantization, rather than treating all numerical problems as NaN. We execute 1,674 scalar evaluations (including BCE gradients), 675 vector evaluations and 100 paired logistic-regression training runs. Shifted Softmax and stable Softplus/BCE produce finite results on every tested input; however, some representable reference tails disappear at lower precision. Using both a stable forward loss and stable analytical gradient completes all 25 assigned training runs, whereas each of the other factorial conditions completes only five of its 25 runs. Independent Decimal and finite-difference tests check the mathematical identities. The findings describe this controlled setting, not all model architectures or devices.

本研究在 FP16、FP32 和 FP64 中比较 Softplus、Softmax 与二元交叉熵的直接计算和稳定计算。实验独立分析指数上溢、概率饱和、消减误差、下溢及输入量化，执行 1,674 项标量计算（含 BCE 梯度）、675 项向量计算及 100 次配对逻辑回归训练。稳定版本在测试输入中均可返回有限值，但低精度仍可能丢失极小概率或梯度。前向与反向同时稳定时，25 次训练全部完成；其他组合各仅完成 5 次。独立高精度 Decimal 和中心差分验证数学关系。结果仅适用于本受控实验。

## 2. Introduction / 研究背景与问题

Real-number algebra allows exp(1000) and its reciprocal to coexist in an identity. A floating-point computer, however, may overflow at the exponential before division can cancel the factor. A sigmoid probability may round to exactly zero or one; logging this value or differentiating through it causes invalid computations even though the mathematical loss is finite. Finally, subtracting nearly equal numbers can erase a nonzero loss without producing NaN.

在实数代数中，指数因子在分子与分母中可以约掉；计算机却可能先在指数运算时发生上溢。Sigmoid 也可能舍入为精确的 0 或 1，导致对数和链式求导失效。另外，两项非常接近的数相减可直接丢失非零损失，而不会产生 NaN。

Hypotheses / 研究假设:

- **H1:** exponent shifting and sign-aware reformulation increase finite-output rates. / 指数平移与符号重写提高有限值比例。
- **H2:** log1p and margin-based BCE preserve small values beyond what overflow prevention alone can achieve. / log1p 和带符号边际表达式能比单纯防上溢更好地保存微小数值。
- **H3:** a finite forward pass is insufficient when the backward pass still uses unstable arithmetic. / 稳定前向不等于稳定反向。
- **H4:** input rounding can destroy class-score differences; higher-precision accumulation after quantization cannot reconstruct them. / 输入舍入会损失类分数差异；事后高精度求和不能恢复已丢失信息。

## 3. Related Work / 相关研究

Goldberg [1] explains representation, rounding, underflow and cancellation in floating-point calculations. Blanchard, D. J. Higham and N. J. Higham [2] study log-sum-exp and Softmax algorithms, including error analysis for shifted formulations. PyTorch's BCEWithLogitsLoss documentation [3] describes a fused logit-space alternative to probability-space BCE. These are established numerical techniques. Our contribution here is an educational comparison of the separate mechanisms, paired stress conditions, and a forward/backward factorial training test.

文献 [1] 提供浮点表示、舍入与消减误差的基础；文献 [2] 研究 log-sum-exp 与 Softmax 的不同算法及舍入误差；文献 [3] 解释基于 logits 的融合 BCE。本文并不将已有公式声称为原创方法，而是以配对受控实验区分不同失效机制，进而验证训练前向与反向稳定性的作用。

## 4. Mathematical Foundation / 数学基础

### 4.1 Notation / 符号

| Symbol | Meaning / 含义 |
|---|---|
| $z$ | A real scalar logit / 标量未归一化得分 |
| $x=(x_1,\ldots,x_K)^T$ | Vector of $K$ logits / K 维得分向量 |
| $y\in\{0,1\}$ | Binary target / 二分类标签 |
| $m=\max_i x_i$ | Largest logit / 最大得分 |
| $p=\sigma(z)$ | Sigmoid probability / Sigmoid 概率 |
| $s_i$ | Softmax probability / Softmax 概率 |
| $\theta$ | Trainable parameters, including bias / 包括偏置的可训练参数 |
| $\eta$ | Learning rate / 学习率 |
| $\|v\|_\infty$ | Maximum absolute component / 最大绝对分量 |
| $\operatorname{fl}_d$ | Rounding into dtype $d$ / 舍入到指定浮点类型 |

All logarithms are natural. Inputs are finite; Softmax vectors are nonempty. BCE derivations assume hard binary labels. / 对数均为自然对数，输入有限，Softmax 非空，BCE 假设二元硬标签。

### 4.2 Softplus: algebra, derivatives and proof / Softplus 推导与证明

Start from

$$S(z)=\log(1+e^z).$$

When $z\geq0$, factor out $e^z$:

$$
\begin{aligned}
1+e^z&=e^z(1+e^{-z}),\\
\log(1+e^z)&=z+\log(1+e^{-z}).
\end{aligned}
$$

When $z<0$, $\max(z,0)=0$ and $-|z|=z$, so the original expression remains unchanged. Combining both cases proves

$$\boxed{S(z)=\max(z,0)+\log(1+e^{-|z|}).}$$

The exponential argument is nonpositive; thus $0<e^{-|z|}\leq1$ in exact arithmetic. Use log1p to evaluate the remaining logarithm without explicitly rounding $1+t$.

由于指数参数始终非正，数学上指数结果介于 0 和 1 之间；这消除了正指数上溢机制。log1p 进一步避免先把 $1+t$ 舍入为 1。

Differentiate the original smooth expression (not the individual nonsmooth branches at zero):

$$S'(z)=\frac{e^z}{1+e^z}=\sigma(z),\qquad
S''(z)=\sigma(z)(1-\sigma(z))=\frac{e^{-|z|}}{(1+e^{-|z|})^2}.$$

The curvature is nonnegative, so Softplus is convex. The last curvature form avoids subtracting a rounded sigmoid from one. Since $\sigma(1-\sigma)\leq1/4$, the derivative is globally Lipschitz with constant $1/4$.

### 4.3 Softmax: shift invariance, Jacobian and proof / Softmax 平移不变性与 Jacobian

$$s_i(x)=\frac{e^{x_i}}{\sum_{j=1}^K e^{x_j}}.$$

For any common shift $c$,

$$
\begin{aligned}
s_i(x+c\mathbf1)
&=\frac{e^{x_i}e^c}{e^c\sum_j e^{x_j}}
= s_i(x).
\end{aligned}
$$

Set $c=-m$:

$$\boxed{s_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}.}$$

Each exponent is at most zero; at least one is zero, so the real-valued denominator lies in $[1,K]$. In this experiment $K=8$ (or 3 for the benchmark), safely within each dtype's range. This does not guarantee an arbitrary massive low-precision reduction is safe. Very negative differences can still underflow, and rounded inputs may no longer have the original differences.

任意共同平移不改变精确 Softmax。减去最大值可保证分母至少为 1 且避免正指数上溢；但极小概率仍可能下溢，且输入量化造成的类间差异丢失不可逆。

Quotient differentiation gives

$$
\frac{\partial s_i}{\partial x_j}
=\frac{\delta_{ij}e^{x_i}\sum_k e^{x_k}-e^{x_i}e^{x_j}}{(\sum_k e^{x_k})^2}
=s_i(\delta_{ij}-s_j).
$$

$$\boxed{J=\operatorname{diag}(s)-ss^T.}$$

For a vector $v$, $v^TJv=\sum_i s_i v_i^2-(\sum_i s_i v_i)^2\geq0$ (a weighted variance), and $J\mathbf1=0$. Thus the Hessian of log-sum-exp is positive semidefinite and the common-shift direction has zero curvature.

### 4.4 BCE: likelihood to stable signed margin / 从似然推导稳定 BCE

For Bernoulli data, $P(y\mid z)=p^y(1-p)^{1-y}$ with $p=1/(1+e^{-z})$. Negative log-likelihood is

$$L(z,y)=-y\log p-(1-y)\log(1-p).$$

Since $\log p=z-\log(1+e^z)$ and $\log(1-p)=-\log(1+e^z)$,

$$
\begin{aligned}
L&=-y[z-S(z)]+(1-y)S(z)\\
&=S(z)-yz\\
&=\max(z,0)-yz+\log(1+e^{-|z|}).
\end{aligned}
$$

For hard labels, define $a=1-2y\in\{-1,1\}$. If $y=0$, $L=S(z)$; if $y=1$, $L=S(z)-z=S(-z)$. Consequently

$$\boxed{L(z,y)=S(az)=\max(az,0)+\log(1+e^{-|az|}).}$$

Computing the signed margin first avoids the subtraction of an already rounded Softplus value and $yz$. For soft labels, use the general stable logit form instead; the signed-margin identity only holds for hard labels.

先计算带符号边际 $az$，再计算 Softplus，避免先对接近 $z$ 的 Softplus 舍入再减去 $z$。该简化仅针对 0/1 硬标签。

Derivative:

$$
\begin{aligned}
\frac{\partial L}{\partial z}&=\sigma(z)-y=a\sigma(az),\\
\frac{\partial^2L}{\partial z^2}&=a^2\sigma(az)(1-\sigma(az))=\frac{e^{-|z|}}{(1+e^{-|z|})^2}.
\end{aligned}
$$

The separated probability-space chain rule is

$$\frac{\partial L}{\partial z}=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p).$$

Although identical in real arithmetic, rounded $p=0$ or $1$ creates zero divisions followed by multiplying zero. The sign-aware derivative avoids subtraction of two nearly equal terms when the prediction is highly confident and correct.

### 4.5 Worked numerical examples / 五个详细数值例题

**Example 1 — Softplus overflow / 激活函数上溢.** For $z=1000$, direct evaluation needs $e^{1000}$, beyond float64. Stable evaluation:

$$S(1000)=1000+\log(1+e^{-1000})\approx1000.$$

The correction is below the representable float64 range, so 1000 is the rounded answer.

**Example 2 — Softplus cancellation / 微小激活值消失.** For $z=-20$, let $t=e^{-20}\approx2.0611536224\times10^{-9}$. In FP32, $1+t$ rounds to 1, so the naive logarithm is zero. log1p evaluates $\log(1+t)\approx2.0611536203\times10^{-9}$ without that premature rounding. This demonstrates an error even without overflow.

**Example 3 — Softmax classifier or attention / 多分类与注意力.** For $x=[1000,1001,1002]$:

$$
m=1002,\quad x-m=[-2,-1,0],
$$

$$
e^{x-m}=[0.1353352832,0.3678794412,1],\quad D=1.5032147244.
$$

$$s=[0.0900305732,0.2447284711,0.6652409558].$$

The probabilities sum to 1 in exact arithmetic. For values $v=[1,2,4]$, the attention output is $s^Tv\approx3.2404513384$. A common offset changes neither the exact weights nor this weighted sum.

**Example 4 — BCE wrong confident prediction / 高置信错误分类.** For $z=1000,y=0$, $a=1$ and $L=S(1000)\approx1000$, $g\approx1$. For $z=-1000,y=1$, $a=-1$, $az=1000$ and $L\approx1000$, $g\approx-1$. The gradient remains useful for correcting the error. Direct probability BCE encounters $\log0$.

**Example 5 — Stable loss and gradient for a confident correct prediction / 高置信正确预测的微小损失.** For $z=50,y=1$,

$$L=S(-50)=\log(1+e^{-50})\approx1.928749848\times10^{-22},$$

$$g=-\sigma(-50)\approx-1.928749848\times10^{-22}.$$

In FP64, $S(50)$ rounds to 50, so $S(50)-50=0$; $\sigma(50)-1$ is also zero. Signed-margin computation preserves these small, representable quantities. This shows why checking finite values alone is inadequate.

## 5. Methodology / 研究方法（详细推导、计算与算法设计）

### 5.1 Define the comparison before observing results / 预先固定比较条件

The independent variable is the arithmetic expression, not the mathematical objective. Every variant within a case receives identical quantized input and target. The experiment includes three precision levels and four magnitude mechanisms: positive extreme, negative extreme, small corrections and common offsets or score spread. Softplus and BCE use the same 31-point scalar grid. Each Softmax vector is independently derived from a fixed seed, then reused across offsets, scales, dtypes and methods. Raw nonfinite outputs are retained.

实验保持数学目标、输入、随机种子与标签不变，仅替换计算表达式。分别改变浮点精度、标量幅度、共同偏移与类别分数离散程度。记录所有失败，不能只保留成功样本。

### 5.2 Establish numerical range and reference / 建立数值范围与参照

For a floating-point type $d$, let $M_d$ be its largest finite value. A direct exponential can overflow once $z$ exceeds approximately $\log M_d$:

| dtype | $M_d$ (approx.) | $\log M_d$ |
|---|---:|---:|
| FP16 | $6.5504\times10^4$ | 11.09 |
| FP32 | $3.4028\times10^{38}$ | 88.72 |
| FP64 | $1.7977\times10^{308}$ | 709.78 |

These are indicative bounds, not exact implementation transition points. The grid probes both sides of them; sigmoid probability saturation can happen much earlier than exponential overflow.

For each original input $u$, first calculate $q=\operatorname{fl}_d(u)$. Evaluate a stabilized float64 reference $r_d=f_{64}(q)$ and an original-input reference $r_o=f_{64}(u)$. For candidate output $\hat f_d(q)$, compare separately

$$E_{\rm arithmetic}=\|\hat f_d(q)-r_d\|_\infty,$$
$$E_{\rm quantization}=\|r_d-r_o\|_\infty,$$
$$E_{\rm total}=\|\hat f_d(q)-r_o\|_\infty.$$

The triangle inequality gives $E_{\rm total}\le E_{\rm arithmetic}+E_{\rm quantization}$. This isolates arithmetic from information lost before the algorithm begins. The float64 reference is not exact; independent Decimal checks use 500-digit precision for the scalar grid and 100 digits for a vector. Truly tiny values such as $e^{-1000}$ become zero after conversion to float64 and are outside the tail-loss metric.

例如 FP16 在 1000 附近的相邻可表示数间距是 0.5。若原始向量是 $[1000.0,1000.1,1000.2]$，量化可能全部成为 1000，得到均匀概率 $[1/3,1/3,1/3]$。此时 Softmax 稳定平移没有数学错误，但无法找回原始差异。

### 5.3 Softplus factorial decomposition / 分解 Softplus 的稳定机制

Cross exponent reformulation with log1p, yielding four mathematically equivalent methods.

| Variant | Method |
|---|---|
| direct | $\log(1+e^z)$ |
| log1p_only | $\operatorname{log1p}(e^z)$ |
| shift_only | $\max(z,0)+\log(1+e^{-|z|})$ |
| stable | $\max(z,0)+\operatorname{log1p}(e^{-|z|})$ |

For each dtype and grid point, cast once, compute candidate and reference and record output, finite flag, absolute/relative error and whether a nonzero reference became zero. log1p alone can preserve a small correction but cannot repair a previous overflowing exp. Shifting alone prevents positive overflow but can retain cancellation in log(1+t).

### 5.4 Softmax paired input perturbation / Softmax 配对扰动

For each seed, draw a standard normal vector $b\in\mathbb R^8$ and a separate value vector $v\in\mathbb R^8$. Form

$$u=\alpha b+c\mathbf1,\qquad \alpha\in\{0.1,1,50\},\quad c\in\{-1000,-100,0,100,1000\}.$$

The offset $c$ should leave exact probabilities unchanged; the spread $\alpha$ changes confidence. Quantize $u$ to dtype $d$ exactly once, then compare direct exponentiation, maximum-shifted exponentiation, and shifted exponentiation with a float64 denominator and division followed by casting back to $d$. Exponentials themselves remain in dtype $d$ for all three. For each candidate calculate the probability vector and the normalization error

$$E_{\rm norm}=\left|\sum_i\hat s_i-1\right|.$$

As a simple attention application, compute $o=\hat s^Tv$ in float64; compare with $o_d=r_d^Tv$. This isolates attention-weight error from value accumulation error. Because $|o-o_d|\le \|\hat s-r_d\|_\infty\sum_i|v_i|$, probability errors can directly perturb an attention output. This is a single attention row, not a trained Transformer.

### 5.5 BCE numerical decomposition / BCE 前向和梯度分解

Cross every scalar and hard label with four forward choices: direct probability BCE, probability BCE using stable sigmoid, stable Softplus followed by subtraction of $yz$, and signed-margin Softplus. The second isolates exp overflow from probability saturation; the third isolates the loss of tiny values from subtraction. For gradients compare the direct chain rule, stable sigmoid minus target, and signed-margin sigmoid. The stable sigmoid uses $t=e^{-|z|}$ with

$$\sigma(z)=\begin{cases}1/(1+t), &z\ge0,\\t/(1+t), &z<0.\end{cases}$$

Compute the intermediate terms before multiplying, without clipping or replacing NaN. Clipping would modify the objective and confound the comparison. Record the same metrics for gradient and forward loss.

### 5.6 Independent mathematical verification / 独立数学验证

Check the scalar values with Decimal at 500-digit precision (then convert to float64), and one shifted Softmax vector with 100 digits. On moderate float64 logits use central differences

$$g_{\rm FD}(z)=\frac{L(z+h)-L(z-h)}{2h},\quad h=10^{-4},$$

$$H_{\rm FD}(z)=\frac{g(z+h)-g(z-h)}{2h}.$$

For the Softmax Jacobian, perturb each coordinate $x\pm h e_j$ with $h=10^{-5}$, place the resulting difference quotient into column $j$, and compare with $\operatorname{diag}(s)-ss^T$. Check $J\mathbf1=0$ and common-shift invariance. Avoid finite differences at extreme logits where subtracting nearly identical losses can destroy the difference; Decimal and the analytical identities serve as complementary checks. The supplied PyTorch verification checks the stable values, autograd gradients, curvature and Jacobian with explicit tolerances. It was not executed here because PyTorch is absent.

### 5.7 Forward × backward training ablation / 训练中的前向 × 反向消融

Generate $N=256$ four-dimensional standard normal inputs, using the same seed for each matched set of runs. Define labels by thresholding the noisy teacher score:

$$y_i=\mathbf1\{x_i^Tw_*+\epsilon_i>0\},\quad w_*=(1,-2,0.5,1)^T,\quad\epsilon_i\sim\mathcal N(0,0.3^2).$$

Append a constant coordinate of 1 to incorporate the bias in the design matrix $X\in\mathbb R^{256\times5}$. Initialize $\theta$ from $\mathcal N(0,0.1^2)$, then set its bias coordinate to one of $0,20,-20,1000,-1000$. Reuse the exact same data and initial non-bias weights for each factorial condition.

The objective and chain rule are

$$
z=X\theta,\qquad
J(\theta)=\frac1N\sum_i L(z_i,y_i),\qquad
\nabla_\theta J=\frac1N X^Tg,\quad g_i=\frac{\partial L(z_i,y_i)}{\partial z_i}.
$$

Then run FP32 full-batch gradient descent:

$$\theta_{t+1}=\theta_t-0.5\frac{X^Tg_t}{256}.$$

For example, with two observations $X=\begin{bmatrix}1&1\\-1&1\end{bmatrix}$, $\theta=(0,1000)^T$, $y=(0,1)^T$, both logits are 1000. Stable loss is approximately $[1000,0]$ and gradient $[1,0]^T$. Therefore $\nabla J=\tfrac12(1,1)^T=(0.5,0.5)^T$ and $\theta_{new}=(-0.25,999.75)^T$. The direction is useful even when the direct loss is invalid.

Cross direct/stable forward with direct/stable backward, giving four variants at each bias and seed. For every step, evaluate the forward loss first, then check the gradient before updating. Stop and record the first nonfinite value, its reason, the last finite loss and completed updates; do not impute a final loss. Evaluate the final forward loss after 200 updates. Compute completion rates over all assigned runs, not only survivors. Float64 loss reduction removes a separate reduction-overflow confound. Feature computation, gradient reduction and SGD remain FP32.

### 5.8 Quantify error and preserve denominator / 误差指标与数据完整性

For $n$ scalar or vector cases, define case-level finite status $I_i=1$ only when every candidate component is finite. $F=\sum I_i/n$. All cases enter this denominator. For finite cases report max absolute error and relative infinity-norm error $E_{\rm rel}=E_{\rm arithmetic}/\|r_d\|_\infty$ only when the reference norm is nonzero. Report median and max relative errors over eligible finite cases; comparisons of finite-only errors must account for the different subsets. The zero-loss flag denotes any component that is exactly zero in the candidate but nonzero in the float64 reference. It detects erased values, not their exact cause; underflow and rounding can also contribute. Record total and quantization errors separately. In CSV, blank metrics mean unavailable, while inf/nan strings preserve failed outputs (including vector strings). Summary JSON uses null for missing aggregates.

### 5.9 Reproducibility workflow / 复现实验流程

1. Install NumPy and Matplotlib in a clean Python environment; use no dataset downloads.
2. Run the four anchor cases and execute the fixed scalar and paired vector sweeps.
3. Generate the five seeded training datasets, initialize weights, and execute the complete factorial design.
4. Save every raw row, finite status, errors and failures; aggregate by function, dtype and method.
5. Check all eight independent numerical tests and inspect the plot. Run optional PyTorch verification if installed.
6. Compare finite rates, small-value retention, quantization error and paired training completion. Interpret results against H1–H4 rather than selecting the most favorable metric.

## 6. Experimental Setup / 实验设置

| Setting / 设置 | Value / 数值 |
|---|---|
| Execution | CPU, NumPy 2.3.5; Python version in summary JSON |
| Dtypes | FP16, FP32, FP64; training FP32 |
| Scalar grid | 31 values from −1000 to +1000, including −750, −710, −100, −90, −50, −30, −20, −17, −12, −11, −10, −5, −1, −0.01, 0 and their positive counterparts |
| Softmax | 5 seeds × 3 scales × 5 offsets × 3 dtypes × 3 methods = 675 vector rows |
| Softplus | 31 × 3 × 4 = 372 scalar rows |
| BCE forward | 31 × 2 labels × 3 × 4 = 744 scalar rows |
| BCE gradient | 31 × 2 labels × 3 × 3 = 558 scalar rows |
| Seeds | 11, 22, 33, 44, 55 |
| Training | 5 seeds × 5 biases × 4 variants = 100 runs |
| Optimizer | Full-batch GD, 200 updates, learning rate 0.5 |
| Testing | 8 unittest tests; independent Decimal and finite differences |
| PyTorch | Optional script, not executed in this environment |

Run inside this directory:

```bash
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v test_experiment
# Optional: install PyTorch separately, then:
python verify_torch.py
```

## 7. Results / 实际实验结果

The following values and figures were generated by the supplied NumPy experiment, not estimated or fabricated.

### 7.1 Anchor examples / 基准复现（FP64）

| Function | Input | Direct | Stabilized |
|---|---|---|---|
| Softplus | 1000 | Inf | 1000 |
| Softmax | [1000,1001,1002] | [NaN,NaN,NaN] | [0.090031,0.244728,0.665241] |
| BCE | z=1000, y=0 | Inf | 1000 |
| BCE | z=−1000, y=1 | Inf | 1000 |

The corresponding FP16 probabilities were approximately [0.0901, 0.2448, 0.6655]; the FP32 result closely matches the FP64 one. The full multi-dtype anchor table is in results/anchors.csv.

### 7.2 Finite outputs / 有限值比例

Each entry is finite cases / assigned cases, separately by dtype. Stable Softmax means max-shifted; stable BCE and gradient use signed margins.

| Function | FP16 direct | FP16 stable | FP32 direct | FP32 stable | FP64 direct | FP64 stable |
|---|---:|---:|---:|---:|---:|---:|
| Softplus | 21/31 | 31/31 | 26/31 | 31/31 | 28/31 | 31/31 |
| Softmax | 10/75 | 75/75 | 30/75 | 75/75 | 45/75 | 75/75 |
| BCE | 18/62 | 62/62 | 34/62 | 62/62 | 44/62 | 62/62 |
| BCE gradient | 18/62 | 62/62 | 34/62 | 62/62 | 44/62 | 62/62 |

The stable methods eliminated nonfinite outputs in these cases. That is evidence for H1, not proof for arbitrary inputs.

![Finite-output and training-completion ablations](results/stability.svg)

### 7.3 Softmax error decomposition / Softmax 误差分解

| Dtype | Max arithmetic error, shifted | Max arithmetic error, wide_sum | Max quantization error |
|---|---:|---:|---:|
| FP16 | 1.9295e-4 | 1.9295e-4 | 5.3662e-2 |
| FP32 | 6.0955e-8 | 2.3942e-8 | 5.4633e-6 |
| FP64 | 0 (same reference formula) | 0 (same reference formula) | 0 |

Maxima need not occur on the same vector. Wide accumulation reduced the worst FP16 row-sum error from 3.9673e-4 to 2.0981e-4, but the worst input-quantization error was much larger. Shifted Softmax at FP16 erased at least one nonzero reference component in 25/75 cases, and at FP32 in 20/75. All those rows remained finite. Float64 zero arithmetic error against its own formula is not independent evidence of exact arithmetic.

### 7.4 Training results / 训练结果

| Initial bias | Direct/direct | Direct/stable | Stable/direct | Stable/stable | Stable/stable mean loss, initial → final |
|---|---:|---:|---:|---:|---:|
| 0 | 5/5 | 5/5 | 5/5 | 5/5 | 0.7186 → 0.1294 |
| +20 | 0/5 | 0/5 | 0/5 | 5/5 | 10.0002 → 0.0924 |
| −20 | 0/5 | 0/5 | 0/5 | 5/5 | 10.0366 → 0.0924 |
| +1000 | 0/5 | 0/5 | 0/5 | 5/5 | 499.2345 → 457.5639 |
| −1000 | 0/5 | 0/5 | 0/5 | 5/5 | 500.8022 → 459.1678 |
| Total | 5/25 | 5/25 | 5/25 | 25/25 | — |

All full-stability runs completed 200 updates. Extreme bias remained far from an optimum despite finite loss and decreasing objective. The table shows completion, not generalization or convergence. In the stable-forward/direct-gradient variant at bias +20, the first failure occurs in the gradient even though the loss is finite. At bias −20, some conditions fail after updates rather than at initialization; see the recorded failure steps.

## 8. Ablation Study / 消融实验

### 8.1 Distinguish overflow from cancellation

FP32 Softplus: direct and log1p-only each return 26/31 finite inputs; shift-only and full stability each return 31/31. However, direct and shift-only each erase seven nonzero reference values among their finite outputs; full stability erases just one. At FP64, stable log1p retains all nonzero float64-reference outputs, whereas shift-only loses four. Therefore log1p and shifting address distinct mechanisms (H1, H2).

### 8.2 Stable sigmoid is not sufficient

FP32 probability BCE with stable sigmoid is finite in 38/62 cases versus 34/62 for direct calculation, but signed-margin BCE is finite in 62/62. The subtraction-based stable loss is also finite in 62/62, yet erases eight nonzero reference outputs compared with two for signed margin. For FP64, subtraction erases four, while signed margin erases zero. This distinguishes probability saturation, cancellation and unavoidable representational limits.

### 8.3 Forward versus backward stabilization

When only the loss or only the gradient is stable, just 5/25 runs complete. When both are stable, 25/25 complete. This paired 2×2 design supports H3 under the specified abort policy. The stable-loss/direct-gradient failures specifically demonstrate why finite loss is not sufficient; direct-loss/stable-gradient runs are aborted at nonfinite loss and do not show whether gradients alone could continue under a different monitoring policy.

### 8.4 Precision and accumulation

Wide denominator accumulation cannot repair FP16 information lost in the input cast. The observed max quantization error (0.05366) exceeds the max arithmetic error of shifted Softmax (0.000193) on this grid, strengthening H4.

## 9. Discussion / 讨论与局限性

- Stable algebra improves numerical reliability under the chosen finite input domain, but underflow, probability rounding and small tails are still present. / 稳定公式并不等于消除所有舍入或下溢。
- These are deterministic scalar probes and five seeded synthetic vector/training scenarios, not a representative sample of all logits. No confidence intervals or population-level significance claims are made. / 样本为受控测试，不能据此做总体统计推断。
- Float64 is a practical reference and not exact real arithmetic; values below its range are not measured. Decimal validates the benchmark identities independently but is not used for every vector sweep. / FP64 参照不是精确实数结果。
- The score vectors model one attention row and the training model is logistic regression. There is no Transformer benchmark, GPU, real-world dataset, timing or memory claim. / 尚未运行真实 Transformer、GPU 或真实数据集。
- The wide_sum comparison promotes both reduction and division (then casts back); it does not separately identify these two arithmetic operations. / 宽精度方法同时改变求和与除法的精度。
- PyTorch verification is provided but not executed; software and device differences may change thresholds and last digits. / 提供 PyTorch 核验脚本，但本机未运行。
- Future work: evaluate mixed-precision autocast, BF16 and fused kernels; extend the paired methodology to a trainable Transformer attention block, real datasets, several random seeds, and throughput/memory comparisons. / 下一步研究 BF16、自动混合精度、融合算子和真实 Transformer 训练。

## 10. Conclusion / 研究结论

Algebraic equivalence alone does not ensure equivalent floating-point behavior. Exponent shifting avoids harmful positive exponential overflow, log1p avoids premature cancellation of small corrections, and signed-margin BCE preserves useful losses and gradients without passing through saturated probabilities. Numerical accuracy must be evaluated separately from finiteness, and optimization stability separately from forward stability. In the controlled experiment, the fully stabilized arithmetic substantially improves completion rates, while input quantization remains a separate limitation.

数学等价不代表浮点行为等价。指数平移、log1p 和带符号边际 BCE 分别针对不同失效机制；正确科研结论必须同时区分有限性、数值精度、输入量化、梯度稳定性和优化收敛。本实验支持稳定公式能改善指定计算与训练条件下的可靠性，但不能直接推断所有大模型训练的表现。

## 11. References / 学术参考文献

1. Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48. [DOI 10.1145/103162.103163](https://doi.org/10.1145/103162.103163).
2. Blanchard, P., Higham, D. J., & Higham, N. J. (2021). Accurately computing the log-sum-exp and softmax functions. *IMA Journal of Numerical Analysis*, 41(4), 2311–2330. [DOI 10.1093/imanum/draa038](https://doi.org/10.1093/imanum/draa038).
3. PyTorch documentation. [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).

---

### Ten research-training standards / 十项科研训练标准

| Standard | Evidence |
|---|---|
| Mathematical definition | §4.2–4.4 |
| Symbol explanation | §4.1 |
| Step-by-step derivation | §4.2–4.4, §5.7 |
| Intermediate calculations | §4.5, §5 |
| Mathematical proof | Softplus equivalence, Softmax invariance/PSD Jacobian, BCE identity |
| Worked ML/DL examples | Five examples, plus attention and logistic GD |
| NumPy implementation | experiment.py |
| PyTorch verification | verify_torch.py; optional, not yet run |
| Experimental analysis | §7–8, raw rows and plot |
| Research limitations | §9 |
