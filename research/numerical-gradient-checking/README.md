# Experiment 1 — Numerical Gradient Checking
## 有限差分梯度验证：精度、截断误差、链式法则与反向传播

**Research report / 科研报告 · 28 December 2026**

### Abstract / 摘要

We investigate whether analytical gradients obtained by the chain rule agree with independent finite-difference approximations and automatic differentiation. The study establishes the first-, second- and fourth-order truncation properties of forward, central and five-point stencils; then measures how floating-point precision, perturbation size and parameter dimension influence the practical error. We use a cubic calibration function, linear regression, logistic binary cross-entropy (BCE), and a two-layer Tanh neural network. A deterministic factorial sweep (288 configurations), 20 independently sampled neural-network parameter vectors evaluated in both precisions, eight directional checks, an injected sign error, a relative-step control and a ReLU kink counterexample form a reproducible pilot. All four smooth NumPy manual gradients agree with independent float64 PyTorch autograd, and all seven unit tests pass. This is a methods-validation study, not a claim of a new finite-difference theorem.

本研究验证链式法则求得的解析梯度是否与独立的有限差分近似、自动微分一致。首先推导前向、中心和五点差分的截断误差阶数，然后研究浮点精度、扰动步长和参数维度对实际误差的影响。实验包括三次函数校准、线性回归、逻辑回归 BCE、两层 Tanh 神经网络；288 个固定实验组合、20 组随机参数、8 个方向导数、反向传播符号错误注入、相对步长对照与 ReLU 不可微反例。四个光滑目标均通过 PyTorch 自动微分验证，7 项单元测试通过。本项目属于可复现的方法学研究，不将经典有限差分定理表述为新发现。

### Research questions and hypotheses / 研究问题和假设

- **RQ1:** Does the chain-rule gradient match independent measurements? H1: for smooth objectives at a suitable float64 step, all coordinates satisfy the predeclared mixed tolerance.
- **RQ2:** Is the central difference second-order? H2: in the truncation-dominated regime the log–log slope is about 2; forward difference is about 1; five-point about 4 under stronger smoothness assumptions.
- **RQ3:** Is smaller always better? H3: rounding/cancellation eventually dominates, and float32 generally needs a larger step than float64.
- **RQ4:** Can checking reveal erroneous backpropagation? H4: flipping the largest MLP gradient coordinate fails the same check; smooth-point assumptions break at a ReLU kink.
- **RQ5:** How does choice of parameters affect numerical behavior? H5: error curves vary across 20 independently sampled MLP initializations; scaling by coordinate magnitude may help but is not guaranteed to improve all coordinates.

RQ1 检验手动梯度与独立数值/自动微分的一致性；RQ2 检验误差阶数；RQ3 比较不同精度下的舍入误差；RQ4 检测错误反向传播以及不可微点失效；RQ5 评估不同参数初始化与步长尺度的影响。

## 1. Mathematical Definition / 数学定义

Let $L:\mathbb R^p\to\mathbb R$ be a deterministic scalar loss, $\theta\in\mathbb R^p$ the parameter vector and $e_i$ its $i$th canonical basis vector. The derivative is a limit, while the finite difference is an approximation at a nonzero step.

$$
\partial_iL(\theta)=\lim_{h\to0}\frac{L(\theta+he_i)-L(\theta)}{h}.
$$

$$
g_i^F(h)=\frac{L(\theta+he_i)-L(\theta)}{h},\qquad
g_i^C(h)=\frac{L(\theta+he_i)-L(\theta-he_i)}{2h}.
$$

$$
g_i^{(5)}(h)=\frac{L(\theta-2he_i)-8L(\theta-he_i)+8L(\theta+he_i)-L(\theta+2he_i)}{12h}.
$$

Using a unit direction $d$, a scalable alternative checks the scalar directional derivative:

$$
D_dL(\theta)=\nabla L(\theta)^Td\approx\frac{L(\theta+hd)-L(\theta-hd)}{2h}.
$$

中文：每次只改变一个参数、固定其它参数，计算两个损失值之差，再除以扰动距离。中心差分不是训练算法，也不是自动微分；它是用于校验梯度的独立近似方法。方向导数则同时沿指定方向扰动多个参数。

## 2. Symbol Explanation / 符号解释

| Symbol | English | 中文含义 |
|---|---|---|
| $L$ | scalar objective | 损失函数 |
| $\theta,z,w,W,b,v,c$ | parameter vector, logit, weights and biases | 参数、逻辑值、权重与偏置 |
| $p,i,e_i$ | parameter count, index, basis vector | 参数个数、索引、单位基向量 |
| $h>0$ | finite perturbation | 差分步长，不是学习率 |
| $g^F,g^C,g^{(5)}$ | forward, central, five-point approximations | 前向、中心、五点近似梯度 |
| $g_A,g_N,g_{AD}$ | manual analytic, numerical, autodiff gradient | 手动解析、数值、自动微分梯度 |
| $\epsilon$ | floating-point machine epsilon | 机器精度（1 与下一个可表示数的间距） |
| $M_k$ | local bound on kth directional derivative | 局部 k 阶方向导数绝对值上界 |
| $E_\infty,E_{rel}$ | maximum absolute, relative L2 discrepancy | 最大绝对误差、相对 L2 误差 |
| $d$ | unit direction | 单位方向向量 |
| $\operatorname{diag}$ | diagonal matrix | 对角矩阵 |

## 3. Step-by-Step Derivation / 逐步推导

### 3.1 From the definition to central differences / 从导数定义到中心差分

Define $\phi(t)=L(\theta+te_i)$. Using the chain rule,

$$
\phi'(t)=\nabla L(\theta+te_i)^Te_i,\qquad \phi'(0)=\partial_iL(\theta).
$$

Assume $\phi\in C^3[-h,h]$. Taylor's theorem gives

$$
\begin{aligned}
\phi(h)&=\phi(0)+h\phi'(0)+\tfrac{h^2}{2}\phi''(0)+\tfrac{h^3}{6}\phi'''(\xi_+),\quad 0<\xi_+<h,\\
\phi(-h)&=\phi(0)-h\phi'(0)+\tfrac{h^2}{2}\phi''(0)-\tfrac{h^3}{6}\phi'''(\xi_-),\quad -h<\xi_-<0.
\end{aligned}
$$

Subtract the expansions. The constant and second-order terms cancel:

$$
\begin{aligned}
\phi(h)-\phi(-h)
&=2h\phi'(0)+\frac{h^3}{6}[\phi'''(\xi_+)+\phi'''(\xi_-)].
\end{aligned}
$$

Divide by $2h$:

$$
\boxed{g_i^C(h)-\partial_iL(\theta)=\frac{h^2}{12}[\phi'''(\xi_+)+\phi'''(\xi_-)]}.
$$

中文：正负方向展开中的常数项相消、二阶项相消、一阶项相加，因此除以 $2h$ 后只剩目标一阶导数与二阶量级误差。

### 3.2 Forward and five-point comparison / 前向与五点差分

Forward Taylor expansion gives $g^F=\phi'(0)+h\phi''(\xi)/2$ if $\phi\in C^2$. For the five-point operator, define weights $a=(-1,8,-8,1)$ in the order $t=(2,1,-1,-2)$ (equivalent to the stencil in §1). Then the moments are

$$
\sum_j a_jt_j^0=0,\;\sum_j a_jt_j=12,\;\sum_j a_jt_j^2=0,\;\sum_j a_jt_j^3=0,\;\sum_j a_jt_j^4=0.
$$

Expand each $\phi(t_jh)$ to degree four at zero, with a fifth-order remainder. Dividing by $12h$ leaves $\phi'(0)$ plus $O(h^4)$ if $\phi\in C^5$ locally. For sufficiently smooth functions the leading signed term is $-h^4\phi^{(5)}(0)/30$. Five-point exactness on polynomials of degree at most four explains why the cubic pilot is not suitable for estimating fourth-order convergence.

中文：前向差分保留了一阶截断误差；五点差分通过消去二、三、四阶项提升至四阶，但每个参数需要四次前向计算，并可能放大舍入误差。

## 4. Intermediate Calculations / 中间计算过程

### 4.1 Calibration: exact cubic error

Take $L(z)=z^3$, $z=2$ and $h=0.01$.

$$L'(2)=3\times2^2=12.$$

$$
L(2.01)=8.120601,\quad L(1.99)=7.880599.
$$

$$
g^C=\frac{8.120601-7.880599}{0.02}=12.0001,\qquad E=0.0001=h^2.
$$

Direct algebra independently gives

$$
\frac{(z+h)^3-(z-h)^3}{2h}
=\frac{6z^2h+2h^3}{2h}=3z^2+h^2.
$$

This exact identity controls the experiment against an independently known error. 三次函数的误差精确等于 $h^2$；适当减少步长十倍，截断误差减少一百倍。

### 4.2 Error metrics / 误差度量

$$
E_\infty=\max_i|g_{N,i}-g_{A,i}|,\qquad
E_{rel}=\frac{\|g_N-g_A\|_2}{\max(10^{-15},\|g_A\|_2)}.
$$

For checking each coordinate against a reference, use

$$
|g_{N,i}-g_{A,i}|\le a_{tol}+r_{tol}|g_{A,i}|,
\quad a_{tol}=10^{-8},\quad r_{tol}=10^{-5}.
$$

Absolute tolerance protects near-zero derivatives. Relative L2 alone can hide a single bad coordinate. Report both, together with componentwise pass/fail. 绝对误差可用于接近零的梯度；相对误差反映整体比例；逐元素阈值防止单个参数错误被整体统计掩盖。

## 5. Mathematical Proof / 数学证明

### Theorem 1: second-order central truncation bound

If $|\phi'''(t)|\le M_3$ for $|t|\le h$, §3.1 and the triangle inequality yield

$$
\begin{aligned}
|g^C_i(h)-\partial_iL(\theta)|
&\le \frac{h^2}{12}(|\phi'''(\xi_+)|+|\phi'''(\xi_-)|)\\
&\le \frac{M_3h^2}{6}.
\end{aligned}
$$

Thus truncation error is $O(h^2)$ in exact arithmetic. For $p$ coordinates with bounds $M_{3,i}$, squaring, summing and taking the square root gives

$$
\|g^C-\nabla L\|_2\le\frac{h^2}{6}\sqrt{\sum_{i=1}^p M_{3,i}^2}.
$$

这是精确算术下的局部上界，不表示实际浮点误差在所有步长上均为二阶，也不保证误差一定非零。

### Theorem 2: five-point truncation bound

With $|\phi^{(5)}(t)|\le M_5$ for $|t|\le 2h$, each Taylor remainder is bounded by $M_5|t_jh|^5/120$. After summing absolute weighted remainders and dividing by $12h$,

$$
|g_i^{(5)}-\partial_iL|\le\frac{M_5 h^4}{1440}(32+8+8+32)=\frac{M_5h^4}{18}.
$$

This conservative bound does not assume a fixed sign for the fifth derivative. 五点差分在五阶连续可微条件下具有四阶截断误差。

### Proposition 3: roundoff–truncation trade-off / 舍入与截断误差权衡

Assume the two computed loss evaluations satisfy $|\widetilde L_\pm-L_\pm|\le K\epsilon$ locally. Ignoring higher-order terms from the division and perturbation rounding, the resulting additional gradient error is bounded by $K\epsilon/h$. Hence a simplified error envelope is

$$
E_{model}(h)=Ah^2+B\epsilon/h,\qquad A=M_3/6,\ B>0.
$$

For positive $A,B$, minimize the envelope:

$$
\begin{aligned}
E'_{model}(h)&=2Ah-B\epsilon h^{-2}=0,\\
2Ah^3&=B\epsilon,\\
h_*&=\left(\frac{B\epsilon}{2A}\right)^{1/3},\\
E''_{model}(h)&=2A+2B\epsilon h^{-3}>0.
\end{aligned}
$$

Therefore a characteristic scale is $O(\epsilon^{1/3})$, not a universal exact optimum. Float32 machine epsilon is approximately $1.19\times10^{-7}$ and float64 $2.22\times10^{-16}$. Their cube roots are about $4.92\times10^{-3}$ and $6.06\times10^{-6}$. Actual best steps depend on derivative scales, floating-point operations and grid resolution. Division by a tiny step amplifies cancellation, and the perturbed coordinates themselves may round to the same value. 五点差分的 类似模型为 $Ah^4+B\epsilon/h$，特征步长尺度为 $\epsilon^{1/5}$，同样只是模型推论。

### Proposition 4: directional derivative verification

For a unit vector $d$, set $\psi(t)=L(\theta+td)$. The chain rule yields $\psi'(0)=\nabla L(\theta)^Td$, so Theorem 1 gives a second-order bound if $\psi'''$ is bounded. A direction orthogonal to the gradient error can hide an error; multiple independent directions improve coverage but do not certify every coordinate. 对大型模型，方向导数仅需每方向两次 loss 计算，但不能完全替代逐参数验证。

## 6. Worked Numerical Examples / 机器学习与深度学习数值例题

All examples use a scalar **sum or single-sample** objective with no hidden batch averaging. The perturbation used here is $h=0.01$ for readable arithmetic; executed acceptance checks use $10^{-5}$.

### 6.1 Linear regression (quadratic control) / 线性回归

$$
x=\begin{bmatrix}1\\-2\end{bmatrix},\quad w=\begin{bmatrix}0.4\\-0.2\end{bmatrix},\quad y=1,\quad L(w)=\tfrac12(x^Tw-y)^2.
$$

1. Forward: $\hat y=0.4+0.4=0.8$, residual $r=0.8-1=-0.2$; $L=0.02$.
2. Chain rule: $\partial L/\partial r=r$, $\partial r/\partial w_i=x_i$, hence $\nabla_wL=rx=(-0.2,0.4)^T$.
3. Perturb $w_1$: $L_+=\tfrac12(0.81-1)^2=0.01805$ and $L_-=\tfrac12(0.79-1)^2=0.02205$.
4. Central derivative: $(0.01805-0.02205)/0.02=-0.2$.
5. Perturb $w_2$: predictions $0.78,0.82$, losses $0.0242,0.0162$, derivative $(0.0242-0.0162)/0.02=0.4$.

Quadratic loss has zero third directional derivative, so central differences are exact in real arithmetic for any nonzero $h$. 实际浮点结果仍可能有舍入误差；它是算法正确性的正对照。

### 6.2 Logistic regression BCE / 逻辑回归二分类交叉熵

Let $z=0.7,y=1$, $\hat y=\sigma(z)=1/(1+e^{-z})$. For numerical evaluation use the stable representation $L(z)=\log(1+e^{-z})=\operatorname{logaddexp}(0,-z)$.

$$
L=-y\log\hat y-(1-y)\log(1-\hat y).
$$

Chain rule:

$$
\begin{aligned}
\frac{dL}{d\hat y}&=-\frac{y}{\hat y}+\frac{1-y}{1-\hat y},\\
\frac{d\hat y}{dz}&=\hat y(1-\hat y),\\
\frac{dL}{dz}&=-y(1-\hat y)+(1-y)\hat y=\hat y-y.
\end{aligned}
$$

Numerical values:

$$
\hat y=0.6681877722,\quad g_A=-0.3318122278,\quad L=0.4031860489.
$$

At $h=0.01$:

$$
L(0.71)=0.3998789998,\qquad L(0.69)=0.4065152692.
$$

$$
g_N=\frac{0.3998789998-0.4065152692}{0.02}\approx-0.3318134708.
$$

$$E=|{-0.3318134708}-({-0.3318122278})|\approx1.2430\times10^{-6}.$$

Unlike the quadratic control, BCE has nonzero third derivative at this point; central differences have measurable second-order truncation error. $z=0$ with $y=1$ is deliberately avoided because symmetry makes the centered secant exact there, masking the generic error. 若 $z=w^Tx+b$，参数梯度为 $(\hat y-y)x$、偏置梯度为 $\hat y-y$。

### 6.3 Two-layer Tanh network: all parameters / 两层神经网络完整反向传播

$$
x=(1,-2)^T,\quad W=\begin{bmatrix}.2&-.1\\.3&.4\end{bmatrix},
\quad b=(.1,-.2)^T,\quad v=(.7,-.5)^T,\quad c=.05,\quad y=.3.
$$

Forward pass / 前向传播：

$$
z=Wx+b=(.5,-.7)^T,\quad a=\tanh z=(.46211716,-.60436778)^T.
$$

$$
\hat y=v^Ta+c=0.67566590,\quad r=\hat y-y=0.37566590,\quad L=\tfrac12r^2=0.07056243.
$$

Backward pass / 反向传播：

$$
\frac{\partial L}{\partial\hat y}=r,\quad
\nabla_vL=ra,\quad \frac{\partial L}{\partial c}=r.
$$

$$
\delta=\nabla_zL=(rv)\odot(1-a\odot a)=(0.20680912,-0.11922501)^T.
$$

For $z_j=\sum_i W_{ji}x_i+b_j$, the chain rule gives $\partial z_j/\partial W_{ji}=x_i$. Hence

$$
\nabla_WL=\delta x^T=\begin{bmatrix}
.20680912&-.41361823\\-.11922501&.23845002
\end{bmatrix},\qquad \nabla_bL=\delta.
$$

$$
\nabla_vL=(.17360166,-.22704036)^T,\quad \nabla_cL=.37566590.
$$

Finite-difference verification for $W_{11}$ alone: perturb the flattened first coordinate by $\pm0.01$, keep all other values fixed. This gives $z_1^+=0.51,z_1^-=0.49$ while $z_2=-0.7$. Recompute Tanh, prediction and loss rather than reusing hidden activations:

$$
L_+=0.0726359566854,\quad L_-=0.0685001039968,
$$

$$
g_N=\frac{L_+-L_-}{0.02}=0.2067926344,\quad E\approx1.6482\times10^{-5}.
$$

Repeat for **all nine** parameters in row-major order $[W_{11},W_{12},W_{21},W_{22},b_1,b_2,v_1,v_2,c]$. The result for $h=10^{-5}$ is logged in [summary.json](results/summary.json); maximum deviation is $1.314\times10^{-10}$. 此过程把标量链式法则扩展为矩阵梯度和外积，必须对每个参数重新执行两次完整前向传播。

## 7. NumPy Implementation / NumPy 实现

Executable: [study.py](study.py). The code stores independent loss and manual gradient functions, with direct mappings: $z=Wx+b$ → `W @ x + b`; $a=\tanh z$ → `np.tanh(...)`; $\delta=rv\odot(1-a^2)$ → `r*v*(1-a*a)`; $\delta x^T$ → `np.outer(d,x)`.

### Core algorithm / 核心算法流程

1. Freeze parameters, examples, labels, loss reduction, and randomness. Convert to the selected dtype.
2. Compute the analytical gradient once with the explicit formulas. Do not use automatic differentiation in this branch.
3. For each coordinate, copy the full vector twice. Add/subtract $h_i$ only at the selected coordinate; optionally scale $h_i=h\max(1,|\theta_i|)$.
4. Recompute the scalar loss at both perturbed vectors; divide by $2h_i$. Never modify or update the original parameters.
5. Store the numerical gradient in the same flattened ordering as the analytical gradient. Calculate $E_\infty$, relative L2 and componentwise tolerances.
6. Repeat the procedure for forward and five-point stencils. Their loss evaluation counts for full $p$-coordinate gradients are $p+1$, $2p$, and $4p$ respectively, excluding the manual reference.
7. Repeat across all steps and precision settings; log the actual values. Inspect both convergence and cancellation regimes instead of cherry-picking a single step.

中文：固定数据与参数 → 手动公式计算 → 拷贝/正负扰动 → 全量前向传播 → 差分除法 → 对齐梯度索引 → 误差统计 → 多步长与精度复验。

### Reproduction / 复现实验

From repository root:
```bash
cd research/numerical-gradient-checking
python -m pip install -r requirements.txt
python study.py
python verify_torch.py
python -m unittest -v
```

CPU only; no training dataset, network or GPU needed after dependency installation. The measured run uses NumPy and CPU PyTorch versions recorded in JSON. The random seed is 20261228.

## 8. PyTorch Verification / PyTorch 自动微分验证

[verify_torch.py](verify_torch.py) independently builds each forward objective with torch operations and computes `torch.autograd.grad(loss, params)` in float64. BCE uses `binary_cross_entropy_with_logits`, not the NumPy loss. It compares the manual gradient and central difference separately against autograd, checks the scalar losses, and runs PyTorch's built-in `gradcheck` with `eps=1e-6, atol=1e-8, rtol=1e-5`. These three calculation paths distinguish manual algebra, numerical approximation and reverse-mode AD.

| Objective | Manual vs autograd max error | Central ($h=10^{-5}$) vs autograd max error | gradcheck |
|---|---:|---:|---|
| Cubic | 0 | 2.12e-10 | Pass |
| Linear regression | 0 | 1.24e-12 | Pass |
| Logistic BCE | 0 | 1.76e-12 | Pass |
| Tanh MLP | 5.55e-17 | 1.31e-10 | Pass |

The scalar loss discrepancy is zero for all four objectives in this run. These are observed results; agreement is local evidence, not a symbolic proof of a program's correctness on every input. PyTorch 在 ReLU 零点使用 0 作为选定的次梯度，而中心差分返回 0.5，内置 gradcheck 失败，属于预期现象。

## 9. Experimental Analysis / 实验分析（详细 Methodology）

See [sweep.csv](results/sweep.csv), [random_mlp.csv](results/random_mlp.csv), [summary.json](results/summary.json), [torch_verification.json](results/torch_verification.json), and the [unit tests](test_study.py).

### 9.1 Design, controls, variables / 实验变量与控制

| Component | Protocol / 实验设置 |
|---|---|
| Fixed objectives | cubic, linear regression, BCE, 9-parameter Tanh network / 四个固定目标 |
| Independent variables | 3 stencils × 2 dtypes × 12 logarithmic steps from $10^{-12}$ to $10^{-1}$ |
| Dependent variables | maximum absolute and relative L2 errors; fitted log–log slope |
| Reference | manual gradient at the float64 parameter vector; independent fixed-case float64 autograd |
| Random sensitivity | 20 iid parameter vectors drawn from $N(0,0.6^2I_9)$; same vectors across dtype and step |
| Precision | all perturbed losses evaluated in the specified dtype, metric calculation float64 |
| Controls | quadratic exactness, cubic exact error, sign-flip negative control, ReLU kink, relative-step ablation |
| Fixed tolerance | $10^{-8}+10^{-5}|g_{ref,i}|$ at $h=10^{-5}$; not applied as a universal rule across dtypes |
| Reproduction | fixed seed, CPU, no optimizer/training updates, frozen inputs |
 
Fixed factorial total $4\times3\times2\times12=288$ configurations. Random MLP sweep $20\times2\times12=480$ distinct central-difference gradient evaluations, aggregated into 24 rows. Float32 is compared against float64 analytic values at nominal parameters: its measured discrepancy includes parameter quantization as well as differencing and loss roundoff. It is not a pure measurement of truncation error.

### 9.2 Procedure and analysis plan / 实验步骤和分析方法

- Stage A: verify cubic and quadratic controls first. Fail the study if the expected exact-arithmetic identities are not reproduced at moderate float64 steps.
- Stage B: sweep all 12 step sizes in each precision for each stencil and objective; save the full table. Estimate slopes using ordinary least squares of $\log_{10}E_\infty$ versus $\log_{10}h$ in the declared coarse ranges: $10^{-3}$ to $10^{-1}$ for forward/central and $10^{-2}$ to $10^{-1}$ for five-point. Exclude zero errors and mark the exact cubic five-point slope as undefined. The latter interval has only two points, so it is a descriptive secant, not robust evidence of asymptotic order.
- Stage C: sample 20 independent MLP parameter vectors using a fixed generator. For each step and dtype report median, empirical 10th/90th quantiles and maximum across the 20 per-vector maximum errors. Compare matched vectors between precision conditions. Quantiles describe this sample, not confidence intervals.
- Stage D: compare manual, finite-difference and independent PyTorch gradients. Test each coordinate's tolerance at the declared step, without tuning it to each model.
- Stage E: inject a sign error into the largest absolute gradient component of the fixed MLP; do not change forward loss. Compare against the same finite difference. A meaningful check must reject this negative control.
- Stage F: evaluate eight normalized random directions for the MLP, compare central directional secants with $g_A^Td$. Evaluate a two-coordinate loss $\sin(t_1/1000)+e^{t_2}$ at $(1000,0.2)$ with absolute and magnitude-scaled steps to inspect representability. This is a sensitivity example, not a universal scaling claim.
- Stage G: evaluate ReLU at zero, where the left and right derivatives disagree. Label this outcome as a mathematical non-smoothness counterexample, not an autograd bug.
- Stage H: save results, figures, environment versions and test outcomes. Preserve negative outcomes and state all limitations before recommending a follow-up experiment.

中文：A 校准函数 → B 因子实验与对数斜率 → C 20 组随机参数稳健性 → D 三种计算途径独立对照 → E 错误注入 → F 方向导数和尺度敏感性 → G 不可微反例 → H 保存全部结果并解释局限。

### 9.3 Measured convergence and precision / 实测结果

![Measured step-size and precision curves](results/error_curves.svg)

All curves are measured; no fabricated extrapolation. Panel A compares stencil orders on BCE; B compares the fixed MLP in float32/float64; C summarizes 20 random MLP configurations. Each line uses all 12 steps. Values of exactly zero (if any) are omitted on logarithmic axes.

| Objective, float64 | Forward slope | Central slope | Five-point slope |
|---|---:|---:|---:|
| Cubic | 1.0036 | 2.0000 | N/A (exact polynomial) |
| BCE | 0.9975 | 1.9998 | 3.9983 |
| Tanh MLP | 1.0000 | 1.9961 | 3.9815 |

These descriptive estimates match the theoretical local order in the selected region. A small step may worsen actual error.

| Central difference | Observed best grid step | Observed min max-absolute error |
|---|---:|---:|
| BCE float32 | 1e-2 | 8.69e-7 |
| BCE float64 | 1e-6 | 1.02e-12 |
| Fixed MLP float32 | 1e-3 | 1.56e-5 |
| Fixed MLP float64 | 1e-6 | 1.74e-11 |

For random MLPs, the minimum median over the grid occurs at $h=10^{-3}$ (float32), median $1.473\times10^{-5}$, 10th–90th quantiles $[1.448\times10^{-6},1.145\times10^{-4}]$; float64 at $h=10^{-6}$ gives median $3.533\times10^{-11}$, quantiles $[2.547\times10^{-12},1.406\times10^{-10}]$. These optima are descriptive selections from the same grid, not independently validated hyperparameters. The estimated higher-precision advantage is conditional on these small deterministic objectives.

### 9.4 Negative controls and diagnostic interpretation / 反例及诊断

Correct MLP: max error $1.314\times10^{-10}$, pass. Flip flattened coordinate 1 (zero-based, $W_{12}$) from $-0.41361823$ to $+0.41361823$: max error $0.82723646$, fail. This demonstrates detection of this particular gradient sign mistake. Eight directional tests gave maximum absolute difference $1.079\times10^{-10}$. In the scale control, float32 absolute-step approximation for the first component is 0 (error 5.403e-4); scaling reduces the error to 3.861e-6, but the second-component error remains 5.468e-3. Thus scaling improves one component without reducing the maximum overall error. ReLU at zero produces central 0.5 versus autograd 0, illustrating that the derivative assumptions are indispensable.

### 9.5 Research outcome / 研究结论

The pilot supports H1–H4 under the stated conditions. H5 receives descriptive support for parameter sensitivity: random vectors produce a spread of errors and precision-specific best median steps. Magnitude scaling is a useful diagnostic, not a guaranteed improvement. Central differences are practical for debugging custom backward implementations, but full coordinate checks should be supplemented with directional checks for larger models. Exact-arithmetic $O(h^2)$ is a truncation theorem; the observed finite-precision curve includes cancellation and input quantization.

研究结论：解析梯度、数值梯度和自动微分的三方对照支持光滑目标的局部正确性。中心差分在适当区间呈二阶收敛，而步长过小会加剧数值消减误差。故梯度验证应明确数据类型、步长区间、混合容差以及不可微点等因素。

## 10. Research Limitations / 研究局限与下一阶段

1. Synthetic single-sample losses; no trained or high-dimensional Transformer, real dataset, or GPU experiment. Results cannot establish large-model training behavior. 合成小模型不能代表大规模训练。
2. Only 20 MLP draws from one initialization distribution; empirical quantiles are not population confidence intervals. Extend to multiple seeds, depths, widths, activation saturation and datasets.
3. Grid optimum is discrete and selected post hoc. A finer independent grid or adaptive rule should be validated on held-out parameter vectors.
4. Forward and finite-difference paths share the intended objective; all can agree while the objective itself is wrong. Compare independently specified losses and hand-worked examples.
5. Full coordinate checks scale at least linearly in the parameter count in loss evaluations. Directional probes trade completeness for cost.
6. In stochastic networks use fixed mini-batches, dropout masks and RNG state; batch normalization state changes, mixed precision, nondeterministic kernels and clipping can invalidate naive differences. This pilot does not test those phenomena.
7. ReLU kinks and piecewise operations require one-sided reasoning or separate subgradient tests. A failed check near a kink is not automatically a coding error.
8. The error-envelope model assumes bounded local evaluation error and smoothness; it does not prove actual hardware error necessarily follows the curve. The five-point slope is estimated on a short interval.
9. Only a sign flip is experimentally injected; extend to omitted activation derivatives, incorrect transpose, broadcast or averaging errors, and compare detection rates.
10. Next research stage: randomized directional gradient checking and Hessian-vector validation using $Hv\approx[\nabla L(\theta+hv)-\nabla L(\theta-hv)]/(2h)$ with a separate double-autograd reference. This is proposed, not completed.

### References / 参考资料

- PyTorch documentation, [torch.autograd.gradcheck](https://docs.pytorch.org/docs/main/generated/torch.autograd.gradcheck.gradcheck.html): API tolerances, dtype and nondifferentiability considerations.
- Tamas Kis, [Numerical Differentiation, chapter 2](https://tamaskis.github.io/files/Numerical_Differentiation.pdf): numerical differentiation, finite-difference step-size selection.
- [Wolfram Language Documentation, The Numerical Method of Lines](https://reference.wolfram.com/language/tutorial/NDSolveMethodOfLines.html): finite-difference accuracy and numerical error sources.

**Research integrity / 科研诚信:** This executed educational pilot is intended to prepare for graduate-level research. Derivations, code, and outputs should be independently reproduced and understood before extension, presentation, or submission.
