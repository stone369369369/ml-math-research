# Experiment 2 — Numerical Stability of BCE: Forward Loss, Gradient and Hessian

# 实验二：BCE 前向损失、梯度与 Hessian 的数值稳定性研究

**Scope / 范围:** Focused, reproducible extension of the parent [numerical stability experiment](../README.md), motivated by the four supplied logit/label examples. This is graduate research preparation and a controlled replication/extension of established numerical techniques, not a new loss function or a peer-reviewed paper.

**Abstract / 摘要.** We compare nine mathematically equivalent evaluations (four losses, three gradients, two curvatures) over 2,601 logits, two hard labels, and FP16, FP32 and FP64, yielding 140,454 method evaluations. A 100-decimal-digit reference distinguishes avoidable cancellation from unavoidable rounding to zero. The signed-margin loss is finite at every tested point, while the naive implementation is finite at 150/5,202, 842/5,202, and 2,312/5,202 in the three precisions respectively. We independently verify moderate-point derivatives with PyTorch CPU autograd and report unexpected second-order failures in extreme tails; stable forward evaluation alone is insufficient. A deterministic two-parameter logistic example isolates numerical loss of Hessian curvature.

本文在三种浮点精度、2,601 个 logit 和两种硬标签上执行 140,454 次方法计算，对比四种前向损失、三种梯度、两种曲率公式。通过 100 位十进制高精度参考值区分可避免的消减误差与不可避免的舍入下溢；独立检验 PyTorch 自动微分的一阶与二阶行为，并通过确定性逻辑回归例题研究 Hessian 谱的数值退化。

**Research questions / 研究问题**

- RQ1: At which tested input magnitudes do equivalent BCE forms become nonfinite or lose a representable tail? / 等价 BCE 何时产生非有限值或丢失本可表示的尾部？
- RQ2: Can a stable forward formula coexist with unstable second-order differentiation? / 前向计算稳定是否意味着二阶自动微分稳定？
- RQ3: How does scalar curvature error affect a matrix Hessian and Hessian-vector product (HVP)? / 标量曲率误差如何影响矩阵 Hessian 与 HVP？

## 1. Mathematical Definition / 数学定义

For finite real z and hard binary target y in {0,1}, define a Bernoulli model with logit z:

$$p=\sigma(z)=\frac{1}{1+e^{-z}},\quad P(Y=y\mid z)=p^y(1-p)^{1-y}.$$

Its negative log-likelihood is BCE (natural logarithm):

$$L(z,y)=-y\ln p-(1-y)\ln(1-p).$$

For a dataset of n points with logits z_i = x_i^T w, we use the arithmetic mean:

$$J(w)=\frac1n\sum_{i=1}^n L(x_i^T w,y_i).$$

二元交叉熵是 Bernoulli 模型的负对数似然，不是仅凭经验定义的误差。本文标量导数对 logit 求导，矩阵导数对线性模型参数求导；不混淆两者。

## 2. Symbol Explanation / 符号说明

| Symbol | English | 中文 |
|---|---|---|
| z | finite logit | 有限的未归一化得分 |
| y | hard target (0 or 1) | 二分类硬标签 |
| p | predicted positive-class probability | 预测为正类的概率 |
| a=1−2y | signed-label coefficient | 标签符号系数 |
| t=az | signed logit, positive for confident errors | 带符号得分，正值代表错误方向 |
| S | softplus, log(1+exp(z)) | Softplus 函数 |
| g, h | logit gradient, scalar curvature | logit 一阶和二阶导数 |
| X, w | n×d design matrix and d-vector weights | 特征矩阵和参数 |
| D | diagonal matrix of scalar curvatures | 标量曲率构成的对角矩阵 |
| H, v | parameter Hessian and probe vector | 参数 Hessian 与探测向量 |
| fl_d | floating-point evaluation at dtype d | 在浮点精度 d 下的运算 |
| s_min | smallest positive subnormal of dtype | 最小正次正规数 |

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 From probability BCE to logit BCE / 从概率到 logit

$$p=\frac{e^z}{1+e^z},\qquad 1-p=\frac{1+e^z-e^z}{1+e^z}=\frac1{1+e^z}.$$

$$\ln p=z-\ln(1+e^z),\qquad\ln(1-p)=-\ln(1+e^z).$$

Substitute both terms and collect / 代入并合并：

$$\begin{aligned}
L&=-y[z-\ln(1+e^z)]+(1-y)\ln(1+e^z)\\
&=-yz+[y+1-y]\ln(1+e^z)\\
&=\boxed{S(z)-yz}.
\end{aligned}$$

### 3.2 Shift before exponentiation / 先平移再计算指数

For z≥0, factor out exp(z):

$$1+e^z=e^z(1+e^{-z}),\quad S(z)=z+\ln(1+e^{-z}).$$

For z<0, max(z,0)=0 and −|z|=z. Combining these branches gives

$$\boxed{L(z,y)=[\max(z,0)-yz]+\ln(1+e^{-|z|})}.$$

The bracket is computed first. The equivalent but poorly ordered expression (max(z,0)+log1p(exp(−|z|)))−yz can lose a small correction before subtraction. Use log1p, not log(1+x), to avoid rounding 1+x to unity.

先计算括号中的大项相减，然后加微小修正；log1p 避免先把 1+x 舍入为 1。

### 3.3 Signed-label BCE / 带符号标签公式

If y=0, a=1 and L=S(z). If y=1, a=−1, and

$$ S(z)-z=\ln\left(\frac{1+e^z}{e^z}\right)=\ln(1+e^{-z})=S(-z).$$

Thus

$$\boxed{L(z,y)=S(az)=\operatorname{logaddexp}(0,az)},\qquad a=1-2y.$$

This identity is restricted to hard targets. For 0≤y≤1, the max/log1p expression remains valid, whereas signed logaddexp is not generally equivalent.

### 3.4 First derivative, chain rule / 一阶导数与链式法则

$$\begin{aligned}
\frac{dL}{dz}&=\frac{dL}{dp}\frac{dp}{dz}\\
&=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)\\
&=-y(1-p)+(1-y)p\\
&=-y+yp+p-yp\\
&=p-y.
\end{aligned}$$

Alternatively, differentiate the signed form / 或对带符号形式求导：

$$\begin{aligned}
g&=\frac{1}{1+e^{az}}\cdot e^{az}\cdot a\\
&=a\sigma(az).
\end{aligned}$$

Set r=exp(−|az|). For t=az≥0, σ(t)=1/(1+r); otherwise σ(t)=r/(1+r). No branch evaluates exp of a positive magnitude, and y=1 does not require subtracting 1 from a rounded probability.

### 3.5 Second derivative / 二阶导数

$$\begin{aligned}
\sigma'(z)&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\sigma(z)(1-\sigma(z)),\\
h&=\frac{dg}{dz}=a^2\sigma(az)(1-\sigma(az)).
\end{aligned}$$

For hard labels a²=1. Divide numerator and denominator by exp(−2z) when z<0 to obtain the symmetric expression

$$\boxed{h(z)=\frac{e^{-|z|}}{(1+e^{-|z|})^2}}.$$

### 3.6 Parameter gradient, Hessian and HVP / 参数空间梯度与 Hessian

With x_i a column vector, ∇_w z_i=x_i.

$$\nabla_w L_i=(p_i-y_i)x_i,\qquad \nabla_w^2L_i=h_i x_i x_i^T.$$

Stacking rows and averaging gives

$$\boxed{\nabla_w J=X^Tg/n,\quad H=X^TDX/n,\quad Hv=X^T[D(Xv)]/n}.$$

The last computation is matrix-free with respect to H. This identity holds for affine logits; general nonlinear neural parameters introduce a second term involving the Hessian of each logit.

## 4. Intermediate Calculations / 中间计算过程

### 4.1 Four supplied FP64 examples / 四个原始输入

| z | y | Naive probability (rounded) | Naive loss | Signed logaddexp loss |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0.5 | 0.6931471805599453 | 0.6931471805599453 |
| 1000 | 0 | 1 | inf | 1000 |
| −1000 | 1 | 0 | inf | 1000 |
| 1000 | 1 | 1 | nan | 0 |

For z=−1000,y=1, exp(1000) overflows; p=0, so −log(p)=+infinity and the remaining term is zero. For z=1000,y=1, probability rounds to 1, so the inactive term becomes 0×log(0), an invalid floating-point operation. In exact arithmetic p is strictly between 0 and 1.

### 4.2 Cancellation without overflow / 没有上溢也会产生消减误差

For z=50,y=1:

$$e^{-50}=1.9287498479639178\times10^{-22}.$$

S(50) = 50 + log1p(exp(−50)) rounds to 50 in FP64. Subtracting 50 then gives zero, even though the true loss is representable. Reorder:

$$L=S(-50)=\ln(1+e^{-50})\approx1.9287498479639178\times10^{-22}.$$

Similarly, p−1=0 after rounding, while g=−σ(−50)≈−1.92875×10⁻²². The naive h=p(1−p)=0, while exp-tail h≈1.92875×10⁻²².

### 4.3 Predict the saturation scales / 理论预测失效尺度

If the significand has p_bits precision bits, machine epsilon is 2^(1−p_bits) and half epsilon is 2^(−p_bits). When exp(−z) is below half epsilon, 1+exp(−z) rounds to 1 (ignoring boundary and prior rounding nuances). Thus approximate positive sigmoid saturation is

$$z_{\rm sat}\simeq p_{\rm bits}\ln 2.$$

| Format | p_bits | predicted threshold | observed first nonfinite naive positive logit |
|---|---:|---:|---:|
| FP16 | 11 | 7.625 | 7.75 |
| FP32 | 24 | 16.636 | 16.75 |
| FP64 | 53 | 36.737 | 36.75 |

This is a grid-dependent prediction, not a universal hardware-specific first failure. Under round-to-nearest, a true tail below half the smallest positive subnormal rounds to zero; with exp(−z) asymptotics, the boundary is approximately −ln(s_min/2). The measured first positive correct-loss zeros for signed logaddexp were 17.5, 104, 746 on our grid.

## 5. Mathematical Proof / 数学证明

**Proposition 1 (equivalence and removal of exponential overflow).** For finite z and hard y, Section 3 proves both stabilized loss identities. Since −|z|≤0, the exact exponential correction satisfies 0<exp(−|z|)≤1, so no positive exponential overflow occurs. For finite dtype values of z and hard y, the large term is either zero or |z|, and the small correction is at most ln 2; numerical underflow and rounding still remain. This proves elimination of a specific overflow mechanism, not universal perfect accuracy.

**Proposition 2 (convexity and smoothness).** For every finite z, 0<p<1; hence h=p(1−p)>0. Complete the square:

$$p(1-p)=\frac14-(p-\tfrac12)^2\leq\frac14.$$

L is strictly convex in z. The mean-value theorem implies |g(z₁)−g(z₂)|≤|z₁−z₂|/4. For affine logits, u^THu = ||D^(1/2)Xu||²/n ≥ 0, so H is positive semidefinite. Strict convexity in w requires full column rank of X for finite w; a deep network does not inherit this global property.

**Proposition 3 (tail erasure and unavoidable underflow).** With correctly rounded arithmetic, if 0<c<half the local spacing above a large representable z, fl(z+c)=z. For y=1, fl(fl(S(z))−z)=0 even when c itself is representable. Evaluating S(−z) avoids this subtraction; however, if its exact value is less than half s_min, no nearest floating-point number except zero exists. These are distinct mechanisms. An exact positive midpoint follows ties-to-even.

三项证明分别讨论指数上溢、凸性与平滑性、消减误差与下溢。证明只约束相应条件，不能推导出任何设备上完全无误差。

## 6. Worked Numerical Examples / 机器学习与深度学习数值例题

### Example A — Logistic regression forward and backward / 逻辑回归

Take x=[1,−2]^T, w=[0,−1]^T, y=1.

$$z=x^Tw=0+2=2,\quad p=(1+e^{-2})^{-1}=0.880797078.$$

$$L=\ln(1+e^{-2})=0.126928011,\quad g=p-1=-0.119202922.$$

$$\nabla_w L=gx=[-0.119202922,\ 0.238405844]^T.$$

For η=0.1, w_new=w−η∇L=[0.0119202922,−1.0238405844]^T. New z=2.059601461 and new BCE≈0.1200. The gradient pushes the logit towards the correct side, increasing predicted probability.

### Example B — Wrong confident neural prediction / 神经网络高置信度错误预测

Take a final neuron output z=1000, y=0. Then a=1, t=1000.

$$L=t+\ln(1+e^{-t})\approx1000,\quad g=\sigma(t)\approx1,\quad h\approx0.$$

Despite sigmoid curvature being tiny, the wrong prediction has a first derivative near 1. With learning rate 0.1 applied directly to z, the next logit is approximately 999.9, not NaN. For a neuron with z=w^Tx+b, the local gradient propagated to w is g x and to b is g.

### Example C — High-confidence correct classifier / 高置信度正确预测

For z=50, y=1, stable L≈1.92875e−22, g≈−1.92875e−22, h≈1.92875e−22, while subtractive versions round to zero. These small quantities are not necessarily practically significant for one SGD update; they can matter if curvature or relative error is the quantity of interest.

### Example D — Hessian spectrum and HVP / Hessian 谱

Let X=[[1,0],[1,1],[1,−1]], w=[50,1]^T, y=[1,1,1]^T. Then z=[50,51,49]^T. Stable curvature weights:

$$D=\operatorname{diag}(1.928749848,0.709547416,5.242885663)\times10^{-22}.$$

$$H=\frac13\begin{bmatrix}d_1+d_2+d_3&d_2-d_3\\d_2-d_3&d_2+d_3\end{bmatrix}.$$

$$H\approx10^{-22}\begin{bmatrix}2.627061&-1.511113\\-1.511113&1.984144\end{bmatrix}.$$

Eigenvalues are 7.606764e−23 and 3.850529e−22. For v=[1,−1]^T, Hv=[4.138174e−22,−3.495257e−22]^T. Direct sigmoid-product curvature instead yields an all-zero H, an artificial singularity on this finite full-rank example.

### Example E — Soft targets are not hard targets / 软标签反例

At z=2, y=0.5, true BCE=S(2)−1≈1.126928011. But (1−2y)z=0, so signed logaddexp returns ln 2≈0.693147181. Label smoothing therefore requires the general logit-space expression, not this hard-label simplification.

## 7. NumPy Implementation / NumPy 公式与代码对照

[study.py](study.py) retains the supplied arithmetic and introduces controlled alternatives. In every variant z and y have the same declared dtype; constants are explicitly cast and output dtypes asserted.

~~~python
# Direct probability BCE
p = one / (one + np.exp(-z))
loss_naive = -y*np.log(p) - (one-y)*np.log(one-p)

# Stable logit BCE, including general soft labels
r = np.exp(-np.abs(z))
loss_general = (np.maximum(z, zero)-y*z) + np.log1p(r)

# Signed hard-label loss
a = one - two*y
t = a*z
loss_hard = np.logaddexp(zero, t)

# Stable derivatives for hard labels
u = np.exp(-np.abs(t))
g = a * np.where(t >= zero, one/(one+u), u/(one+u))
h = r/(one+r)**2
~~~

The original error suppression is only for observing failures; it does not fix them. The baseline chain-rule form, subtraction form and curvature product are kept in the study to isolate specific failure modes.

## 8. PyTorch Verification / PyTorch 自动微分验证

[verify_torch.py](verify_torch.py) independently evaluates float64 unreduced BCEWithLogits, signed torch.logaddexp, and signed softplus. Each logit is independent, so differentiating the sum once and then the sum of gradients recovers the per-logit first and second derivatives.

~~~python
z = torch.tensor([-4., 0., 4.], dtype=torch.float64,
                 requires_grad=True)
y = torch.ones_like(z)
loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
g = torch.autograd.grad(loss.sum(), z, create_graph=True)[0]
h = torch.autograd.grad(g.sum(), z)[0]
~~~

Moderate points |z|≤4 were checked with rtol=1e−13 and atol=1e−14, not used to claim correctness of tiny tails. The two-parameter HVP for signed softplus was checked with zero absolute tolerance and rtol=1e−13. Results: both assertions passed on CPU PyTorch 2.16.0+cpu.

**Tail diagnostics / 极端值诊断:** 26 input/label cases for each form, 78 rows, each with three quantities. The fused BCE had no nonfinite values but lost two reference nonzero losses and four curvatures. Signed logaddexp produced four NaN second derivatives at correctly classified margins of −750 and −1000, although forward loss and first derivative were finite. Signed softplus had no nonfinite values but six zero curvatures where the NumPy reference was nonzero, at positive signed margins ≥20 among tested points. These are measured implementation-specific observations, not bugs asserted for all PyTorch versions. See [actual values](results/torch_verification.json). The confident-correct logistic HVP agreed with the analytical stable result for both fused BCE and signed softplus in this environment.

## 9. Experimental Analysis / 实验方法、结果和分析

### 9.1 Experimental protocol / 实验方法

1. Select the magnitude grid independently of observed values: 0 to 100 in increments 0.25, then 101 to 1000 in increments 1. Reflect all nonzero magnitudes to create 2,601 logits; both y=0,1; three dtypes. Inputs exactly representable; assert this property.
2. Hold operands constant for paired comparisons. Four forward forms: naive, softplus minus yz, max/log1p in correct order, signed logaddexp. Three gradient forms: separated chain rule, sigmoid minus target, signed sigmoid. Two scalar curvature forms: sigmoid product and exp-tail.
3. Compute a high-precision reference with mpmath (100 decimal digits) using positive/negative branch exponent and log1p at the actual dtype input. Crucially, do not compute 1−p from a high-precision p that may already be rounded to 1. This reference is not a formal correct-rounding certificate.
4. Classify each result using finiteness, NaN/Inf, avoidable zero (finite output zero with reference magnitude > half the smallest subnormal), zero below rounding threshold, absolute error among finite outputs, and relative error on the nonzero-roundable subset. Calculate first tested failure by logit sign. Relative error can be large near the subnormal boundary even for correctly rounded calculations.
5. Repeat on each dtype, log software/platform versions, export the 54 aggregate rows and 594 targeted anchor rows; regenerate deterministic data using the script. 54 × 2,601 = 140,454 method evaluations. There are no random samples or stochastic confidence intervals.
6. Verify algebra and finite differences at moderate inputs. Compare PyTorch autograd independently, including extreme tail behavior. Build the deterministic Hessian and HVP in Example D; this is not a training benchmark.

### 9.2 Measured forward reliability / 实测前向有限值比例

Each row method has 5,202 paired inputs per precision. The dense grid deliberately over-represents difficult tails; the percentages are not expected production failure rates.

| Dtype | Naive finite | Naive finite rate | Each stable logit form finite | Signed loss avoidable zeros |
|---|---:|---:|---:|---:|
| FP16 | 150 | 2.88% | 5,202 / 5,202 | 0 |
| FP32 | 842 | 16.19% | 5,202 / 5,202 | 0 |
| FP64 | 2,312 | 44.44% | 5,202 / 5,202 | 0 |

The signed loss rounded to zero below the rounding threshold in 2,462/1,794/510 cases (FP16/FP32/FP64 respectively). These are not avoidable failures. Signed loss maximum relative errors among nonzero-roundable reference values were 0.849, 0.243, 0.751 respectively, dominated by the subnormal boundary; do not equate finite results with high relative accuracy. A zero tail can have enormous relative error while negligible absolute error.

![Measured finite rates and positive-confidence loss tails](results/stability.svg)

The max/log1p and signed logaddexp curves overlap for y=1; zero and nonfinite points are omitted in the log-scale panel.

### 9.3 First positive correct-label tail failure / 正向正确标签的首次尾部失效

Values are the first sampled positive z for y=1, not continuous thresholds; “—” means not observed.

| Dtype | Naive first nonfinite | Softplus−yz first avoidable zero | Sigmoid−y first avoidable zero | Signed loss first avoidable zero | Signed loss first zero below rounding threshold |
|---|---:|---:|---:|---:|---:|
| FP16 | 7.75 | 6.25 | 7.75 | — | 17.5 |
| FP32 | 16.75 | 14.75 | 16.75 | — | 104 |
| FP64 | 36.75 | 33.5 | 36.75 | — | 746 |

The stable signed gradient and exp-tail curvature were finite at all 5,202 cases per dtype and incurred no observed avoidable zero. A stable sigmoid followed by subtraction is not sufficient for reliable small gradients. The logit Hessian is label-independent mathematically, so the stable h is symmetric; the naive product loses symmetry through rounding.

### 9.4 Interpretation / 解释

RQ1: All stable forward methods remove nonfinite evaluations in this grid, but subtraction still erases representable signals. RQ2: Forward reliability is not enough; measure actual first and second derivatives, including a scale-aware tail check. RQ3: An artificial zero curvature can erase the spectrum of X^TDX/n. For Bayesian Laplace inference, a positive prior precision could dominate tiny data curvature; the example does not establish changes in posterior accuracy or generalization.

### 9.5 Reproduction / 复现步骤

From this directory (Python 3.12 CPU used here):

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py
python -m unittest -v test_study.py
python verify_torch.py
~~~

All six NumPy unit tests passed; the PyTorch assertions also passed. See [unit test log](results/tests.txt), [autograd log](results/torch_tests.txt), [numerical summary](results/summary.json), [anchors](results/anchors.csv), [autograd results](results/torch_verification.json). The report and dataset are deterministic, not dependent on a random seed.

## 10. Research Limitations / 研究局限

- The signed identity assumes hard labels, unweighted BCE and finite logits. Weighted, smoothed, masked, and multi-label batch formulations need independent treatment.
- FP16/32/64 are CPU NumPy tests, and PyTorch verification is CPU FP64 only. GPU kernels, autocast, BF16, flush-to-zero and mixed-precision accumulation may alter thresholds. NumPy and PyTorch internal intermediate precision may differ; no GPU claim.
- The grid oversamples extreme scores; percentages are grid-specific, no statistical generalization. Report both absolute error and tail preservation, rather than only finite rates.
- The 100-digit reference is a high-precision numerical comparator, not a proof of correctly rounded results. Near rounding boundaries, implementation-specific handling can differ.
- We do not test convergence of deep networks, prediction accuracy, model calibration, or runtime. No claim of a practical accuracy benefit from a tiny gradient in float64.
- The all-correct logistic example isolates curvature and has no finite unregularized optimum; it does not estimate a real posterior or imply every Hessian is well-conditioned. The exact Hessian is positive definite here, although its entries are tiny; solving a Newton system may still be numerically challenging.
- Future work: compare FP32/BF16/FP16 automatic differentiation on GPU, label smoothing and weighted BCE, then controlled Transformer or multi-label training with fixed seeds, measured calibration, loss stability, gradient norms, HVPs, and resource consumption. These are proposed studies, not completed experiments.

## References / 参考文献

1. Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. ACM Computing Surveys, 23(1), 5–48. https://doi.org/10.1145/103162.103163
2. Blanchard, P., Higham, D. J., & Higham, N. J. (2021). Accurately computing the log-sum-exp and softmax functions. IMA Journal of Numerical Analysis. https://doi.org/10.1093/imanum/draa038
3. PyTorch, BCEWithLogitsLoss documentation. https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
4. NumPy, logaddexp documentation. https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html

**Conclusion / 结论:** Mathematical equivalence is a necessary foundation, not a sufficient guarantee of floating-point reliability. Use loss, gradient and curvature checks at their actual scales; document when a tail is unrepresentable and when a formula prematurely removes it. 数学等价是研究基础，不是数值稳定性的充分保证；应在前向、一阶与二阶三个层面分别验证。
