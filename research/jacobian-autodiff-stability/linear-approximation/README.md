# Accuracy and Numerical Stability of First-Order Jacobian Linearization
# 一阶 Jacobian 线性近似的精度与数值稳定性研究

**Research-training extension | 2026-12-31 | Bilingual, reproducible CPU pilot**

This module extends the [Jacobian automatic differentiation study](../README.md) and establishes a controlled bridge to second-order Taylor approximations, Hessian-vector products and trust-region optimization. It is a replication and mathematical research exercise, not a claim of a new theorem or peer-reviewed result.

本研究不另立不相关的科研方向，而是以现有 Jacobian 自动微分研究为基础，研究局部线性化的截断误差、方向曲率、浮点误差，以及二阶近似的改进。

[Detailed experimental methodology / 详细实验方法](METHODOLOGY.md) · [NumPy experiment](study.py) · [PyTorch verification](verify_torch.py) · [Tests](test_study.py) · [Raw measurements](results/sweep.csv) · [Fit results](results/fits.csv) · [Summary](results/summary.json) · [AD results](results/torch_verification.json)

![Executed log-log convergence and finite-precision audit](results/convergence.png)

## Abstract / 摘要

We study the residual between an actual finite output increment and its Jacobian prediction. For continuously twice differentiable maps, the residual is bounded by a constant times the square of the step size; the leading constant is one half the norm of the directional second derivative. For the specified quadratic map and direction, the exact residual is $\sqrt5\epsilon^2$; the measured float64 log-log slope is 1.9999999996, with three tenfold step reductions decreasing error by approximately 100-fold. Across 20 paired-seed tanh configurations at initialization, the median first- and second-order residual slopes are 1.9991 and 2.9983. A cubic flat direction converges faster, an affine map has zero exact truncation error, and an AD convention at a ReLU kink gives first-order rather than second-order error. Float32 returns a misleading zero in the quadratic experiment at $10^{-4}$. We execute 600 NumPy measurements, 25 PyTorch comparisons (24 smooth cases plus a non-smooth convention check), and seven unit tests.

研究结论：光滑函数的一阶 Taylor 余项通常具有二阶衰减，但并非每一方向都必然为二阶；有限精度和不可微点会破坏经验上的二阶规律。本文严格区分数学证明、实际执行的实验数据、以及后续研究假设。

**Research questions / 研究问题**

- RQ1: Is the specified quadratic remainder exactly proportional to $\epsilon^2$? / 指定二次函数是否严格按平方衰减？
- RQ2: Can directional curvature predict the leading residual constant and can a second-order term improve the approximation? / 方向二阶导能否预测误差系数并改进近似？
- RQ3: When does finite precision, zero curvature, or non-differentiability alter the empirical order? / 浮点消去、零方向曲率、不可微点如何改变结果？
- RQ4: Do independent native PyTorch automatic derivatives agree with analytical NumPy derivatives? / 手工推导与自动微分是否一致？

## 1. Mathematical Definition / 数学定义

Let $f:\mathbb R^n\to\mathbb R^m$ be differentiable at $x$, all vectors columns, and fix a nonzero direction $v$. The Jacobian is

$$J_f(x)=\left[\frac{\partial f_i}{\partial x_j}\right]_{m\times n}.$$

The actual increment and first-order approximation are

$$\Delta f=f(x+\epsilon v)-f(x),\qquad \widehat{\Delta f}_1=\epsilon J_f(x)v.$$

Define $r_1=\Delta f-\widehat{\Delta f}_1$ and

$$\boxed{E_1(\epsilon)=\|r_1\|_2}.$$

Here $\epsilon>0$ controls perturbation size; the nominal input norm is $\epsilon\|v\|_2$. A finite change is not a differential: $df=J_f(x)dx$ specifies the linear part.

For each output component let $H_i=\nabla^2 f_i(x)$. The directional second derivative is the output vector

$$b=D^2f(x)[v,v]=\begin{bmatrix}v^TH_1v\\\vdots\\v^TH_mv\end{bmatrix}.$$

The second-order residual is

$$E_2(\epsilon)=\|\Delta f-\epsilon J_f(x)v-\tfrac12\epsilon^2b\|_2.$$

For a vector map there is one Hessian per output, not a single scalar-loss Hessian. / 向量值函数二阶导是张量或双线性映射，每个输出有自己的 Hessian。

## 2. Symbol Explanation / 数学符号

| Symbol | Definition and dimension | 中文 |
|---|---|---|
| $x,v$ | Base input and fixed direction, $n\times1$ | 基点与扰动方向 |
| $\epsilon$ | Positive scalar step size | 扰动尺度 |
| $f(x)$ | Output, $m\times1$ | 函数或网络输出 |
| $J_f$ | Jacobian, $m\times n$ | 一阶偏导矩阵 |
| $J_fv$ | Jacobian-vector product (JVP), $m\times1$ | 方向导数向量 |
| $H_i$ | Hessian of output $i$, $n\times n$ | 第 i 个输出的二阶偏导矩阵 |
| $b$ | Directional second derivative, $m\times1$ | 方向曲率向量 |
| $\Delta f$ | Actual finite change | 实际变化 |
| $r_1,E_1$ | Residual vector and Euclidean norm | 线性近似余项及误差 |
| $E_2$ | Error after quadratic correction | 二阶近似误差 |
| $C$ | Leading coefficient $\|b\|_2/2$ | 主导误差系数 |
| $p$ | Convergence exponent | 收敛阶 |
| $u$ | Unit roundoff | 单位舍入误差 |

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 General directional Taylor formula

Set $g(t)=f(x+tv)$, reduce a multivariate vector function to a one-dimensional path. By the chain rule,

$$g'(t)=J_f(x+tv)v.$$

For each component, differentiating again gives

$$g_i''(t)=\sum_{j=1}^n\sum_{k=1}^n\frac{\partial^2f_i(x+tv)}{\partial x_j\partial x_k}v_jv_k=v^TH_i(x+tv)v.$$

Hence $g'(0)=J_f(x)v$, $g''(0)=b$. Integrating the derivative twice or applying Taylor's theorem yields, for $C^2$ functions,

$$f(x+\epsilon v)=f(x)+\epsilon J_f(x)v+\tfrac12\epsilon^2b+o(\epsilon^2).$$

Subtracting the known linear term,

$$r_1=\tfrac12\epsilon^2b+o(\epsilon^2),\qquad \lim_{\epsilon\to0^+}\frac{E_1(\epsilon)}{\epsilon^2}=\frac12\|b\|_2.$$

若 $b\ne0$，得到精确渐近阶 $E_1=\Theta(\epsilon^2)$。若 $b=0$，只能说 $E_1=o(\epsilon^2)$；可能为三阶甚至完全为零。仅可微并不能保证平方阶。

### 3.2 Exact derivation for the supplied quadratic result

The matching function in the parent module is $f(x_1,x_2)=(x_1^2+x_2,x_1x_2)^T$. Use the user's $x=(1,2)^T$, $v=(1,-2)^T$ without normalization, so

$$J_f(x_1,x_2)=\begin{bmatrix}2x_1&1\\x_2&x_1\end{bmatrix},\quad J_f(1,2)=\begin{bmatrix}2&1\\2&1\end{bmatrix}.$$

$$J_f(x)v=\begin{bmatrix}2(1)+1(-2)\\2(1)+1(-2)\end{bmatrix}=\begin{bmatrix}0\\0\end{bmatrix}.$$

At the perturbed input $(1+\epsilon,2-2\epsilon)^T$:
$$f_1=(1+\epsilon)^2+2-2\epsilon=3+\epsilon^2,$$
$$f_2=(1+\epsilon)(2-2\epsilon)=2-2\epsilon^2.$$

Subtract $f(x)=(3,2)^T$ and the zero first-order prediction:
$$r_1=\begin{bmatrix}\epsilon^2\\-2\epsilon^2\end{bmatrix}.$$

Therefore
$$\boxed{E_1(\epsilon)=\sqrt{\epsilon^4+4\epsilon^4}=\sqrt5\epsilon^2}.$$

该特殊方向恰好位于 $J$ 的零空间：线性项完全消失，实际输出变化仍非零。不能因此推断一般方向的一阶预测必为零。

## 4. Intermediate Calculations / 中间计算

### 4.1 Hessians and the curvature coefficient

$$H_1=\begin{bmatrix}2&0\\0&0\end{bmatrix},\qquad H_2=\begin{bmatrix}0&1\\1&0\end{bmatrix}.$$

$$H_1v=(2,0)^T,\quad v^TH_1v=2;\qquad H_2v=(-2,1)^T,\quad v^TH_2v=-4.$$

$$b=(2,-4)^T,\quad C=\tfrac12\sqrt{2^2+(-4)^2}=\sqrt5.$$

二阶修正 $\tfrac12\epsilon^2b=(\epsilon^2,-2\epsilon^2)^T$ 与实际变化完全相等，所以实数运算下 $E_2=0$。

### 4.2 Example at step 0.1

$x+0.1v=(1.1,1.8)^T$; $f(1.1,1.8)=(3.01,1.98)^T$; actual change $(0.01,-0.02)^T$; linear prediction $(0,0)^T$.

$$E_1=\sqrt{(0.01)^2+(-0.02)^2}=\sqrt{0.0005}=0.02236067977.$$

| step | exact residual vector | theoretical norm | measured float64 norm |
|---:|---|---:|---:|
| 0.1 | (0.01, -0.02) | 2.2360679775e-2 | 2.2360679775e-2 |
| 0.01 | (0.0001, -0.0002) | 2.2360679775e-4 | 2.2360679775e-4 |
| 0.001 | (0.000001, -0.000002) | 2.2360679775e-6 | 2.2360679776e-6 |
| 0.0001 | (0.00000001, -0.00000002) | 2.2360679775e-8 | 2.2360679838e-8 |

$$\frac{E_1(\epsilon/10)}{E_1(\epsilon)}=\frac{\sqrt5(\epsilon/10)^2}{\sqrt5\epsilon^2}=0.01.$$

### 4.3 Estimating convergence order

When both errors are positive, the local slope is
$$p_k=\frac{\log E(\epsilon_{k+1})-\log E(\epsilon_k)}{\log\epsilon_{k+1}-\log\epsilon_k}.$$

For tenfold reductions this is $\log_{10}(E_k/E_{k+1})$. Also fit $y=a+pt$ with $t=\log_{10}\epsilon$, $y=\log_{10}E$, using ordinary least squares:

$$\widehat p=\frac{\sum_k(t_k-\bar t)(y_k-\bar y)}{\sum_k(t_k-\bar t)^2}.$$

A straight line on log-log axes indicates an approximate power law within that interval; its slope is the empirical order, not a proof for arbitrary functions. The fit interval is fixed in advance at $10^{-1},\ldots,10^{-4}$.

## 5. Mathematical Proof / 数学证明

**Proposition 1 (quadratic upper bound).** Assume $J_f$ is Lipschitz on the line segment in a neighborhood of $x$ in induced 2-norm, with constant $L$. The fundamental theorem of calculus gives

$$r_1=\int_0^\epsilon[J_f(x+tv)-J_f(x)]v\,dt.$$

Taking norms and using the Lipschitz assumption,
$$\|r_1\|_2\le\int_0^\epsilon L t\|v\|_2^2\,dt=\tfrac12 L\epsilon^2\|v\|_2^2.$$

Thus $E_1=O(\epsilon^2)$. Local $C^2$ on an open neighborhood guarantees such a local bound on a sufficiently small compact ball. / 这是上界证明，而不是所有函数恰好二阶的结论。

**Proposition 2 (leading constant and exact order).** Under $C^2$, the integral remainder can be written
$$r_1=\int_0^\epsilon(\epsilon-t)D^2f(x+tv)[v,v]dt.$$
Change variable $t=\epsilon s$:
$$r_1/\epsilon^2=\int_0^1(1-s)D^2f(x+\epsilon sv)[v,v]ds\to b/2.$$
The convergence follows by continuity, uniformly on the shrinking segment. Taking the continuous Euclidean norm proves the limit $C=\|b\|_2/2$. If $C>0$, choose sufficiently small steps so the ratio lies between $C/2$ and $3C/2$; hence $E_1=\Theta(\epsilon^2)$ and $E_1(\epsilon/10)/E_1(\epsilon)\to1/100$.

**Proposition 3 (second-order accuracy).** If $D^2f$ is locally Lipschitz with constant $M$ in bilinear operator norm (e.g. locally bounded third derivative), the residual after subtracting $\epsilon^2 b/2$ satisfies
$$E_2\le\int_0^\epsilon(\epsilon-t)Mt\|v\|_2^3dt=\tfrac16 M\epsilon^3\|v\|_2^3.$$
Thus $E_2=O(\epsilon^3)$. $C^2$ alone implies only $o(\epsilon^2)$ after second-order correction.

**Counterexamples / 反例.** $f(t)=|t|^{3/2}$ at zero is differentiable (indeed $C^1$), but gives $E_1=\epsilon^{3/2}$, not $O(\epsilon^2)$. For $f(t)=t^3$ at zero, $b=0$, so $E_1=\epsilon^3$. For ReLU at zero, the classical Jacobian does not exist; the conventional derivative 0 and positive direction give $E_1=\epsilon$. An affine function has $E_1=0$ in exact arithmetic regardless of direction.

## 6. Worked Numerical Examples / 机器学习与深度学习例题

### Example A: quadratic map with a nonzero JVP

Keep $x=(1,2)^T$ but set $v'=(1,1)^T$ (illustration, not an extra measured trial). $Jv'=(3,3)^T$ and $b'=(2,2)^T$. At $\epsilon=0.1$,
$$f(1.1,2.1)=(3.31,2.31)^T,\quad\Delta f=(0.31,0.31)^T.$$
The linear prediction is $(0.3,0.3)^T$, leaving $(0.01,0.01)^T$ and $E_1=\sqrt2\,0.01\approx0.0141421$. The second-order prediction is exact. This shows quadratic order is not caused by a zero JVP, but the coefficient depends on direction.

### Example B: affine regression prediction

$f(x)=Ax+\mathbf1$ with $A=\begin{bmatrix}2&-1\\1&3\end{bmatrix}$, $x=(1,2)^T$, $v=(1,-2)^T$:
$$f(x)=(1,8)^T,\quad Av=(4,-5)^T.$$
At $\epsilon=0.1$, $f(1.1,1.8)=(1.4,7.5)^T$, actual change $(0.4,-0.5)^T$ equals $0.1Av$. All component Hessians are zero; exact $E_1=0$. This is about a linear model's prediction, not its squared loss (the latter is quadratic).

### Example C: logistic classifier probability

$f(z)=\sigma(z)$, $z=1$, $v=-2$. Let $s=\sigma(1)=0.731058579$.
$$f'(1)=s(1-s)=0.196611933,\quad f''(1)=s(1-s)(1-2s)\approx-0.090857748.$$
$Jv=-0.393223866$ and $b=f''(1)v^2\approx-0.363430991$. At $\epsilon=0.1$, $z'=0.8$, $\sigma(0.8)=0.689974481$. Thus $\Delta f=-0.041084098$, first prediction $-0.039322387$.
$$E_1\approx0.001761711,\qquad E_2\approx0.0000554441.$$
The curvature prediction is $C=0.181715495$. The probability model's local Taylor error is not a classification error or calibration metric.

### Example D: tanh neural network (directional derivative propagation)

For $h_l=\tanh(W_lh_{l-1})$, let $u_l=d h_l/d\epsilon$, $a_l=d^2h_l/d\epsilon^2$, $u_0=v$, $a_0=0$. Then
$$t_l=\tanh(W_lh_{l-1}),\quad d_l=1-t_l^2,\quad c_l=-2t_l\odot d_l.$$
Differentiate elementwise:
$$u_l=d_l\odot(W_lu_{l-1}),$$
$$a_l=c_l\odot(W_lu_{l-1})^2+d_l\odot(W_la_{l-1}).$$
Here squares are elementwise. Recursively compute $u_D=Jv$, $a_D=b$. With the seeded depth-1, seed-0 case in [study.py](study.py), $b\approx(0.00614559,-0.01952154)^T$ and $C\approx0.0102330$. At $\epsilon=.1$, measured $E_1=2.20319\cdot10^{-4}$, $E_2=1.20007\cdot10^{-4}$. At a relatively large step the cubic remainder is substantial; smaller steps are needed to enter the asymptotic regime.

## 7. NumPy Implementation / NumPy 实现

All calculations use [study.py](study.py). The primary experiment directly implements:

```python
x = np.array([1., 2.], dtype=np.float64)
v = np.array([1., -2.], dtype=np.float64)
def f(x):
    a, b = x
    return np.array([a*a+b, a*b])
J = np.array([[2*x[0], 1.], [x[1], x[0]]])
b = np.array([2*v[0]**2, 2*v[0]*v[1]])
for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
    actual = f(x+eps*v) - f(x)
    predicted = eps*(J@v)
    e1 = np.linalg.norm(actual-predicted)
    e2 = np.linalg.norm(actual-predicted-0.5*eps**2*b)
    print(eps, e1, e2)
```

| Mathematical operation | Code correspondence |
|---|---|
| $x+\epsilon v$ | `xp = x + e*v` |
| $\Delta f$ | `forward(case, xp) - f0` |
| $Jv$ | `direction = j @ v` |
| $E_1$ | `np.linalg.norm(actual-pred)` |
| $b$ | analytic Hessian contraction / recurrence |
| $E_2$ | `norm(actual-pred-.5*e*e*h)` |
| $\widehat p$ | `np.polyfit(np.log10(eps), np.log10(errors), 1)[0]` |

The script also records the *realized* perturbation norm and flags zeros/undefined fits rather than replacing them with arbitrary tiny numbers. Details: [METHODOLOGY.md](METHODOLOGY.md).

## 8. PyTorch Verification / 自动微分验证

[verify_torch.py](verify_torch.py) constructs a native forward computation using PyTorch operations, independently of NumPy's analytic derivatives. It compares `torch.func.jacrev`, `jacfwd`, `jvp`, nested JVP for $b$, and raw first-order remainders. CPU float64, same fixed inputs, directions and weights. Acceptance tolerance: maximum absolute difference $<10^{-12}$ for these bounded-size examples.

| Quantity | Max absolute discrepancy across 24 smooth cases |
|---|---:|
| reverse-mode Jacobian | 2.50e-16 |
| forward-mode Jacobian | 2.50e-16 |
| first JVP | 2.36e-16 |
| directional second derivative | 4.44e-16 |
| remainder across step sweep | 2.24e-16 |

The 25th case, ReLU at zero, is a separate check of the chosen AD convention (zero), not a proof of differentiability. Full [measured verification](results/torch_verification.json). Seven unit tests passed ([log](results/unit_tests.txt)).

## 9. Experimental Analysis / 实验分析

**Design:** 25 cases × 2 precisions × 12 perturbation sizes = 600 observations. Five deterministic controls (quadratic, affine, sigmoid, cubic zero curvature, ReLU kink), plus 20 randomly initialized tanh configurations (10 seeds × depths 1 and 3, with paired initial inputs, directions and prefix weights). No datasets, training, GPU, or estimated generalization performance. See the [detailed methodology](METHODOLOGY.md).

| Experiment | Measured result | Interpretation |
|---|---:|---|
| Quadratic float64 $p_1$ | 1.9999999996 | Matches exact 2 |
| Quadratic reduction factors | 100.0000000001; 99.9999999948; 99.9999997247 | ~100× for each decade |
| Sigmoid float64 $p_1,p_2$ | 1.99586, 3.02203 | Near expected 2 and 3 |
| Tanh float64 $p_1$ (20 cases) | median 1.99906; range 1.98545–2.23587 | Mostly quadratic; finite-step deviation |
| Tanh float64 $p_2$ (20 cases) | median 2.99828; range 2.98171–3.02000 | Near cubic |
| Cubic flat direction | 3.00000 | Leading quadratic coefficient zero |
| ReLU kink (AD convention) | 1.00000 | Smoothness assumption fails |
| Quadratic float32 at $10^{-4}$ | 0 observed vs 2.23607e-8 exact | Cancellation, not mathematical accuracy |

For the primary float64 experiment, the quadratic correction gives an error at $10^{-4}$ of approximately 1.17e-16, attributable to floating-point arithmetic (exactly zero in real arithmetic). In float32 the observed first-order error is zero at $10^{-4}$ although the exact remainder is not. At $10^{-8}$ both coordinates of the input perturbation collapse to the original float32 values in the primary case. Therefore smaller perturbations are not always better numerically.

A heuristic finite-precision model is $E_{\mathrm{meas}}\lesssim C\epsilon^2+Ku$, where $K$ depends on function scales and implementation. This is not a universal error bound or a guarantee of a positive noise floor: cancellation can produce exact floating-point zeros. Notice that we do *not* divide this error by $\epsilon$ (unlike numerical differentiation, for which cancellation can scale as $u/\epsilon$).

The figure displays actual observations only; zeros are omitted on logarithmic axes but retained in the CSV. Gray bands mark the fixed fitting window; the tanh band is empirical interquartile variation across 20 paired configurations, **not** a confidence interval. The largest tanh fitted $p_1$ exceeds 2 because the chosen finite interval is not guaranteed to be asymptotic for every case. No outliers removed.

## 10. Research Limitations / 研究局限

- $O(\epsilon^2)$ requires local derivative regularity (e.g. Lipschitz Jacobian); differentiability alone is insufficient. A directional $\Theta(\epsilon^2)$ statement also requires nonzero leading curvature.
- The primary direction satisfies $Jv=0$; it is deliberately diagnostic but atypical. We include a hand-worked nonzero-JVP example and additional network directions.
- Absolute error depends on output scale and direction norm. The primary $v$ has norm $\sqrt5$; random network probes have unit norm. Do not compare raw coefficients across these settings as if normalized.
- Only tiny synthetic networks at initialization, two floating-point types, CPU. Seeds are paired across depths; the 20 configurations are not 20 independent draws. There is no claim about Transformer training, model robustness, or statistical generalization.
- Direct subtraction can lose significance; no arbitrary-precision oracle was used for nonlinear cases. Only the quadratic, affine, cubic and kink controls have exact reference behavior.
- A fixed four-point fitted slope is descriptive, not a confidence interval or proof; varying the evaluation interval can alter the slope, especially near cancellation or strong higher derivatives.
- This is a foundational pilot, not a publication, novel optimization method, or PhD admissions guarantee.

### Bridge to future research / 与后续长期研究的连接

For a scalar loss $L(\theta)$, using $f=L$ and direction $v$, $b=v^T\nabla^2L(\theta)v$. A Hessian-vector product $Hv$ then gives $b=v^T(Hv)$ without a dense Hessian. The two models are
$$L(\theta+\delta)\approx L(\theta)+\nabla L^T\delta,$$
$$L(\theta+\delta)\approx L(\theta)+\nabla L^T\delta+\tfrac12\delta^TH\delta.$$

This directly motivates validating local predicted versus actual loss decrease in trust-region and curvature-aware optimization. A future study should evaluate trained small networks across optimization checkpoints, compare predicted and actual decrease, and then move to matrix-free HVPs on larger models. These are proposed extensions, not completed results.

对接 [Hessian-aware adaptive integration](../../hessian-aware-adaptive-integration/README.md) 和 [Hessian spectral dynamics](../../hessian-spectral-dynamics-transformer/README.md)，避免不断新增彼此独立的研究主题。

## Reproduce / 复现

Python 3.11+, CPU. Run from repository root:

```bash
cd research/jacobian-autodiff-stability/linear-approximation
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
python plot.py
python -m pip install -r requirements-torch.txt
python verify_torch.py
```

Executed environment: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8, PyTorch 2.16.0+cpu. Use the official PyTorch CPU installation instructions if preferred; a GPU build is not necessary. Measured output may vary slightly with library versions and floating-point evaluation order.
