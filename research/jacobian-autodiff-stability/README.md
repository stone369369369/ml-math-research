# Jacobian-Based Automatic Differentiation, Numerical Stability and Gradient Propagation in Deep Neural Networks
# 基于 Jacobian 的自动微分、数值稳定性与深度神经网络梯度传播研究

**Research-training module | 2026-12-31 | Reproducible CPU synthetic pilot / 科研训练项目，可复现 CPU 合成实验**

This is part of the existing [Jacobian–Hessian stability research](../stability/README.md), building on the [baseline Jacobian report](../../reports/jacobian.md) and [vanishing gradient study](../vanishing-gradients-experiment-3/README.md). It extends them with matrix-free differentiation, adjoint consistency, finite-precision derivatives, and budgeted spectral estimation; it does not claim a new theorem, novel optimizer, or publication.

本研究作为矩阵微分、Hessian/HVP 与 Transformer 优化的前置模块，重点不是重复梯度消失的演示，而是建立可复用的矩阵自由微分算子、数值稳定性诊断及严格的实验验收方法。

[Detailed methodology / 详细科研方法](METHODOLOGY.md) · [NumPy](study.py) · [PyTorch](verify_torch.py) · [Unit tests](test_study.py) · [Measured summary](results/summary.json) · [Raw trials](results/networks.csv) · [AD verification](results/torch_verification.json)

![Executed Jacobian experiments: worst-direction amplification, matrix-free power error and cancellation-free derivative](results/diagnostics.svg)

**Follow-up: [Accuracy and numerical stability of first-order Jacobian linearization](linear-approximation/README.md)** — exact quadratic proof, second-order Taylor correction, precision audit, 600 measured evaluations, and independent directional-curvature AD checks.

**Experiment 2: [Explicit Jacobian vs matrix-free Softmax JVP](softmax-jvp/README.md)** — structured derivative proof, ten-standard bilingual report, [detailed methodology](softmax-jvp/METHODOLOGY.md), [executed benchmark](softmax-jvp/softmax_jvp_benchmark.py), and [original measured CSV](softmax-jvp/results/softmax_jvp_results.csv).

**Experiment 3: [Softmax Jacobian spectral analysis](softmax-spectrum/README.md)** — exact eigensystem, PSD and nullspace proofs, nonmonotone confidence–curvature relation, general K proof, [detailed methodology](softmax-spectrum/METHODOLOGY.md), [executed NumPy results](softmax-spectrum/results/summary.json), and [PyTorch Hessian/HVP verification](softmax-spectrum/results/torch_verification.json).

## Abstract / 摘要

We derive local and composed Jacobians, forward-mode JVPs, reverse-mode VJPs and their adjoint identity. In 240 paired configurations of initialized tanh networks (10 seeds, two widths, three depths, two skip conditions, two branch-scale conditions), NumPy matrix-free products and PyTorch differentiation agree with explicit analytic Jacobians to about 1.7e-14 worst relative error across the reported AD checks. Median largest-singular-value estimation error falls from 13.0% after one power iteration to 0.270% after four and about 8.15e-7% after sixteen. However, the worst error after sixteen is 8.05%, so a fixed budget is not an accuracy certificate. Cancellation-free activation derivatives retain nonzero values at saturated logits when naive formulas round to zero; layerwise rescaled reverse propagation preserves the logarithm of gradient magnitude even after the direct product underflows. The conclusions concern the tested local derivatives at initialization, not trained Transformers or learning performance.

本文通过十项科研标准推导 Jacobian、前向模式 JVP、反向模式 VJP 和伴随恒等式。执行 240 组配对随机网络配置、240 组 PyTorch 独立自动微分对照及七项单元测试。矩阵自由谱估计随迭代预算改善，但最坏误差仍不可忽略；稳定的激活导数表达式和逐层对数重标定可分别缓解消去误差与连乘下溢。本研究不将梯度大小直接等同于训练成功。

**Research questions / 研究问题**
- RQ1: Can JVP/VJP reproduce the dense Jacobian at an arbitrary differentiable operating point? / 矩阵自由算子是否与显式 Jacobian 一致？
- RQ2: How does skip × scaling affect directional gains and the largest singular value? / 跳跃连接和残差缩放分别怎样影响梯度？
- RQ3: How much spectral accuracy is obtained at finite JVP/VJP budgets? / 有限算子调用预算的精度如何？
- RQ4: Can cancellation and underflow be separated from true mathematical contraction? / 能否区分消去误差、浮点下溢和数学上的梯度衰减？

## 1. Mathematical Definition / 数学定义

Let a differentiable map $f:\mathbb R^n\to\mathbb R^m$ act on a **column** vector $x$. Its Jacobian is

$$J_f(x)=\left[\frac{\partial f_i}{\partial x_j}\right]_{i=1,\ldots,m;\,j=1,\ldots,n}\in\mathbb R^{m\times n}.$$

Differentiability means $f(x+\Delta x)=f(x)+J_f(x)\Delta x+o(\|\Delta x\|_2)$, where the remainder divided by the increment norm tends to zero. Thus $df=J_f\,dx$ is the linear part, not a finite exact change in general.

The Jacobian-vector product (JVP) is $J_fv$ and the vector-Jacobian product in column convention (VJP) is $J_f^Tq$; the latter is often written as the row $q^TJ_f$. For scalar loss $L=\ell(f(x))$:

$$\nabla_x L=J_f(x)^T\nabla_f\ell.$$

固定权重、对输入求导。Jacobian 每一行对应一个输出对全部输入的偏导；每一列对应某一输入方向对所有输出的影响。JVP 是前向切向量，VJP 是上游梯度向输入的反向传递。

For an equal-width network with depth $D$, define

$$z_l=W_l h_{l-1},\quad h_l=s h_{l-1}+c\tanh(z_l),\quad h_0=x,$$

where $s\in\{0,1\}$ toggles skip and $c\in\{1,D^{-1/2}\}$ scales the nonlinear branch. All derivatives are evaluated at the same forward trajectory; weights are fixed.

## 2. Symbol Explanation / 数学符号

| Symbol | Meaning (English) | 中文 / shape |
|---|---|---|
| $x,h_0$ | Input column vector | 输入 $n\times1$ |
| $f,h_D$ | Network output | 输出 $m\times1$ |
| $W_l$ | Layer weight | 权重矩阵 $d_l\times d_{l-1}$ |
| $z_l$ | Preactivation | 激活前向量 |
| $A_l$ | Layer activation derivative diagonal | 导数对角阵 |
| $B_l$ | Layer Jacobian | 局部 Jacobian |
| $J$ | Input-output Jacobian | 整体 Jacobian $m\times n$ |
| $s,c,D$ | Skip flag, branch scale, depth | 跳跃开关、缩放、深度 |
| $v,q$ | Input tangent and output cotangent | 输入方向、上游梯度 |
| $\sigma_i$ | Singular values of $J$ | 奇异值，非负 |
| $\|J\|_2$ | Largest singular value | 谱范数 |
| $\epsilon$ | Central difference step | 有限差分步长 |
| $\rho$ | Uniform layer contraction | 统一收缩界 |
| $H$ | Parameter Hessian | 参数二阶导，不是输入 Jacobian |

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 From partial derivatives to a matrix / 从偏导到矩阵

Start with $z_{l,i}=\sum_j W_{l,ij}h_{l-1,j}$. Holding weights fixed,

$$\frac{\partial z_{l,i}}{\partial h_{l-1,j}}=W_{l,ij}.$$

Since $h_{l,i}=s h_{l-1,i}+c\tanh(z_{l,i})$, the chain rule gives

$$\begin{aligned}
\frac{\partial h_{l,i}}{\partial h_{l-1,j}}
&=s\delta_{ij}+c\frac{d\tanh(z_{l,i})}{dz_{l,i}}\frac{\partial z_{l,i}}{\partial h_{l-1,j}}\\
&=s\delta_{ij}+c[1-\tanh^2(z_{l,i})]W_{l,ij}.
\end{aligned}$$

Here $\delta_{ij}=1$ for $i=j$ and zero otherwise. Let $A_l=\mathrm{diag}(1-\tanh^2(z_l))$, then

$$\boxed{B_l=sI+c A_lW_l}.$$

对第 $i$ 个输出和第 $j$ 个输入分别求偏导。激活导数乘在权重矩阵左侧，因为缩放的是权重的各行，而不是各列。

### 3.2 Composition and reverse order / 复合与反向次序

If $g=f_2\circ f_1$, then
$$\frac{\partial g_i}{\partial x_j}=\sum_k\frac{\partial f_{2,i}}{\partial f_{1,k}}\frac{\partial f_{1,k}}{\partial x_j},\qquad J_g=J_{f_2}J_{f_1}.$$
Repeated application yields $J=B_D\cdots B_2B_1$. For a tangent $u_0=v$:
$$u_l=B_lu_{l-1}=s u_{l-1}+c A_l(W_lu_{l-1}),\qquad u_D=Jv.$$
For $r_D=q$:
$$r_{l-1}=B_l^Tr_l=s r_l+c W_l^T(A_lr_l),\qquad r_0=J^Tq.$$
No full $J$ is needed. / 前向按 1 到 D，反向按 D 到 1；矩阵不可交换，转置后顺序反转。

### 3.3 Parameter gradients and Hessian bridge / 参数梯度与 Hessian

For a single affine layer $z=Wh+b$ and scalar loss, $dz=dW\,h$ when $h,b$ are held fixed. With $r=\nabla_z L$,

$$dL=r^Tdz=r^TdW\,h=\operatorname{Tr}(hr^TdW)=\operatorname{Tr}((rh^T)^TdW).$$

By the Frobenius inner product definition, $\nabla_W L=rh^T$. For a nonlinear layer, first compute $r=A_l\nabla_{h_l}L$ (times $c$ for the scaled branch). Distinguish input derivative from parameter derivative.

For parameters $\theta$, residual vector $e=f_\theta-y$, and $L=\frac12\|e\|^2$:
$$dL=e^Tde=e^TJ_\theta d\theta,\qquad\nabla_\theta L=J_\theta^Te.$$
Differentiate each component:
$$H=J_\theta^TJ_\theta+\sum_i e_i\nabla_\theta^2 f_i.$$
Thus $J_\theta^T(J_\theta v)$ is a Gauss–Newton product, not generally the full HVP. It equals the Hessian product for affine $f_\theta$ or at zero residual. 这正是后续 Hessian/HVP 研究的衔接点。

## 4. Intermediate Calculations / 中间计算

### 4.1 Directional central differences / 方向有限差分
By Taylor expansion for smooth $f$,
$$f(x+\epsilon v)=f(x)+\epsilon Jv+\frac{\epsilon^2}{2}D^2f[v,v]+O(\epsilon^3),$$
$$f(x-\epsilon v)=f(x)-\epsilon Jv+\frac{\epsilon^2}{2}D^2f[v,v]+O(\epsilon^3).$$
Subtract to cancel even-order terms and divide by $2\epsilon$:
$$\widehat{Jv}=[f(x+\epsilon v)-f(x-\epsilon v)]/(2\epsilon)=Jv+O(\epsilon^2).$$
Finite precision adds cancellation error, typically scaling like $O(u/\epsilon)$ with machine roundoff $u$ and problem-dependent constants. The pilot fixes $\epsilon=10^{-5}$; it does not optimize it after viewing outcomes.

### 4.2 Stable derivative algebra / 导数稳定表达式

For sigmoid $p=1/(1+e^{-z})$,
$$p'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\frac{e^{-|z|}}{(1+e^{-|z|})^2}.$$
For negative $z$, multiply numerator and denominator by $e^{2z}$; for positive $z$, the expression already has nonpositive exponent. This avoids subtracting $1-p$ after $p$ rounds to one.

For tanh, put $a=e^{-2|z|}$:
$$|\tanh z|=\frac{1-a}{1+a},\quad 1-\tanh^2z=\frac{(1+a)^2-(1-a)^2}{(1+a)^2}=\frac{4a}{(1+a)^2}.$$

Stable does not mean exact beyond floating-point range: $a$ itself can underflow. 数学等价的表达式在浮点运算中可能产生不同误差；消去误差和指数下溢是不同机制。

## 5. Mathematical Proof / 数学证明

**Proposition 1 — Adjoint consistency / 伴随一致性.** For any valid $v,q$,
$$q^T(Jv)=(q^TJ)v=(J^Tq)^Tv=v^TJ^Tq.$$
This follows from associativity and transposing a scalar. It supplies an independent consistency invariant, not sufficient by itself to prove that an implemented operator is the true derivative.

**Proposition 2 — Contraction bound / 收缩上界.** Induced 2-norm submultiplicativity gives
$$\|J^Tq\|_2\le\|q\|_2\|J^T\|_2=\|q\|_2\|J\|_2\le\|q\|_2\prod_{l=1}^D\|B_l\|_2.$$
If every layer satisfies $\|B_l\|_2\le\rho<1$, then $\|J^Tq\|_2/\|q\|_2\le\rho^D$ for $q\ne0$. This is sufficient, not necessary; one layer with norm greater than 1 does not by itself prove gradient explosion. A spectral norm near 1 also does not guarantee preservation in every direction. Full local isometry requires all relevant singular values to equal 1 (square case).

**Proposition 3 — Rescaled VJP / 重标定反向传播.** Write $q=\|q\|u_D$. For $l=D,\ldots,1$, take $t=B_l^Tu_l$, $a_l=\|t\|$, $u_{l-1}=t/a_l$ if nonzero. By induction,
$$J^Tq=\|q\|\left(\prod_{l=1}^D a_l\right)u_0,\quad \log\|J^Tq\|=\log\|q\|+\sum_l\log a_l.$$
A true zero factor yields zero and log magnitude $-\infty$. The proof is in real arithmetic; within-layer cancellation and underflow may remain in floating point. It returns log magnitude and unit direction, not a representable tiny ordinary gradient.

**Proposition 4 — Matrix-free power iteration / 矩阵自由幂迭代.** Let $J^TJ=V\Lambda V^T$ with $\lambda_i=\sigma_i^2$. For input unit vector $v_0=\sum_i\alpha_i V_i$, after $k$ iterations,
$$v_k=\frac{(J^TJ)^kv_0}{\|(J^TJ)^kv_0\|},\qquad\widehat\sigma_k=\|Jv_k\|_2.$$
Assume $\lambda_1>\lambda_2\ge0$, $\lambda_1>0$ and $\alpha_1\ne0$. The ratios of non-leading components to leading component are $(\alpha_i/\alpha_1)(\lambda_i/\lambda_1)^k$, which tend to zero. Consequently $\widehat\sigma_k\to\sigma_1$. At every step $\widehat\sigma_k\le\sigma_1$ in exact arithmetic. A small spectral gap or near-orthogonal start can delay convergence. Finite-precision estimation is not a certified upper bound. / 幂迭代得到最大奇异值的近似值，不能凭单一预算保证精度。

## 6. Worked Numerical Examples / 经典数值计算

### Example 1 — Multivariable Jacobian and directional derivative
$$f(x_1,x_2)=(x_1^2+x_2,\ x_1x_2)^T.$$
At $(2,3)$: $f=(7,6)^T$ and $J=\begin{bmatrix}2x_1&1\\x_2&x_1\end{bmatrix}=\begin{bmatrix}4&1\\3&2\end{bmatrix}$. With $v=(1,-1)^T$,
$$Jv=(4-1,3-2)^T=(3,1)^T.$$
With $q=(2,1)^T$, $J^Tq=(8+3,2+2)^T=(11,4)^T$. Check $q^TJv=7=v^TJ^Tq$. 逐个偏导后进行矩阵乘法，左侧与右侧的标量相同。

### Example 2 — Two-layer neural backpropagation
At $x=0$ and zero biases, both tanh derivatives are one. Let
$$W_1=\begin{bmatrix}1&2\\-1&1\end{bmatrix},\quad W_2=\begin{bmatrix}2&0\\1&-1\end{bmatrix}.$$
For $s=0,c=1$:
$$J=W_2W_1=\begin{bmatrix}2(1)+0(-1)&2(2)+0(1)\\1(1)-(-1)&1(2)-1(1)\end{bmatrix}=\begin{bmatrix}2&4\\2&1\end{bmatrix}.$$
Forward with $v=(1,-1)^T$: $W_1v=(-1,-2)^T$, $W_2W_1v=(-2,1)^T$.
Reverse with $q=(2,1)^T$: $W_2^Tq=(5,-1)^T$, $W_1^T(5,-1)^T=(6,9)^T$.
Check $q^T Jv=-3=v^TJ^Tq$. 这是不显式构建整网 Jacobian 的反向传播计算。

### Example 3 — Softmax classification Jacobian
At logits $(0,0,0)$, $p=(1/3,1/3,1/3)^T$. Quotient rule gives
$$\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j),\quad J=\operatorname{diag}(p)-pp^T=\frac19\begin{bmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{bmatrix}.$$
For $v=(1,-1,0)^T$, $Jv=(3,-3,0)^T/9$. For all-ones $v$, $Jv=0$ because a common logit shift leaves probabilities unchanged. With target class 1 and $L=-\log p_1$, $q=(-3,0,0)^T$, yielding $J^Tq=(-2/3,1/3,1/3)^T=p-y$. This explains softmax cross-entropy gradient.

### Example 4 — Weight gradient and HVP
Let $W=\begin{bmatrix}1&2\\-1&1\end{bmatrix}$, $x=(1,2)^T$, $y=(4,0)^T$. Then $Wx=(5,1)^T$, $r=(1,1)^T$, $L=(1^2+1^2)/2=1$.
$$\nabla_W L=rx^T=\begin{bmatrix}1&2\\1&2\end{bmatrix}.$$
For a separate affine regression with $A=\begin{bmatrix}1&2\\3&4\\0&1\end{bmatrix}$, $H=A^TA=\begin{bmatrix}10&14\\14&21\end{bmatrix}$. For $v=(2,1)^T$, calculate $Av=(4,10,1)^T$, then $A^T(Av)=(34,49)^T$; no Hessian construction needed.

## 7. NumPy Implementation / NumPy 实现

The core code is [study.py](study.py), with detailed algorithmic protocol in [METHODOLOGY.md](METHODOLOGY.md). Mapping:
| Formula | Implementation |
|---|---|
| $B_l=sI+cA_lW_l$ | explicit: `skip * I + scale * d[:,None] * w` |
| $B_lv$ | jvp: `skip*v + scale*d*(w@v)` |
| $B_l^Tq$ | vjp: `skip*q + scale*(w.T@(d*q))` |
| $\log\|J^Tq\|$ | log_vjp: normalize, accumulate logarithms |
| $J^TJv$ | power: compose jvp then vjp |
| $\sigma_i$ | `np.linalg.svd(j, compute_uv=False)` |

For width $w$ and depth $D$, dense local matrix-vector products take $O(Dw^2)$ operations for a single JVP/VJP. Building full $J$ via dense matrix products takes $O(Dw^3)$, plus SVD $O(w^3)$. A single operator avoids the final $w^2$ dense Jacobian but caches weights and activation derivatives; the pilot does not measure actual time/memory speedups.

## 8. PyTorch Verification / 自动微分验证

[verify_torch.py](verify_torch.py) uses only native tanh in its forward graph, not the analytic derivative. Same inputs and weights; CPU float64. Compare both `torch.func.jacrev` and `jacfwd`, `jvp`, `vjp`, and `grad(q @ f(x))` against NumPy. Also check softmax, affine weight gradient and affine HVP. Native saturated activation AD is separately recorded and not treated as a failure against the stable real-expression derivative.

Executed results (Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu):
| Independent comparison | Worst relative error (240 configs) |
|---|---:|
| jacrev | 4.35e-15 |
| jacfwd | 4.01e-15 |
| JVP | 5.89e-15 |
| VJP | 1.62e-14 |
| scalar loss gradient | 1.62e-14 |

Softmax max absolute error 2.78e-17; weight-gradient and affine HVP max absolute error 0 in these examples. Seven unit tests passed. [Full verification](results/torch_verification.json) · [Test output](results/unit_tests.txt).

## 9. Experimental Analysis / 实验分析

### 9.1 Reproducibility design
Read [the full methodology](METHODOLOGY.md) for step-by-step generation, controls, metrics, inference and reproduction. 240 configurations = 10 seeds × 2 widths × 3 depths × 2 skips × 2 scales. The same seed-width pair defines the input, probe and prefix weights in every matched condition. These are correlated paired trials, not 240 independent samples.

| Check | Worst observed |
|---|---:|
| Manual JVP vs dense | 9.82e-15 |
| Manual VJP vs dense | 1.09e-14 |
| Adjoint normalized residual | 1.02e-15 |
| Log magnitude consistency | 2.84e-14 (absolute log units) |
| Finite-difference JVP error | 3.08e-9 |
| Normalized VJP direction error | 4.36e-15 |

### 9.2 Gradient transport — width 32, depth 32 (median, ten seeds)
| Skip | Branch scale | $\sigma_{max}$ | Probe gain | $\sigma_{min}$ (observed) |
|---|---|---:|---:|---:|
| No | 1 | 2.93e-5 | 5.11e-6 | 8.19e-23 |
| No | $1/\sqrt{D}$ | 3.20e-29 | 5.29e-30 | 7.03e-47 |
| Yes | 1 | 29.81 | 7.52 | 0.0167 |
| Yes | $1/\sqrt{D}$ | 2.015 | 1.208 | 0.490 |

Selecting residual scaling alone without skip worsened contraction; unscaled skip amplified maximal directions. Scaled skip retained a much narrower singular-value range in this pilot, not exact dynamical isometry. Very small singular values below numerical rank tolerance are not reliably resolved; do not interpret the smallest values as accurate. / 不应只观察最大奇异值，还需要监测最小奇异值、秩及具体方向的梯度。

### 9.3 Matrix-free spectral budget
| Iterations | Median relative error | Worst relative error |
|---:|---:|---:|
| 1 | 13.004% | 53.638% |
| 4 | 0.2697% | 21.645% |
| 16 | 0.000000815% | 8.047% |

A typical configuration converges rapidly, while the worst run remains inaccurate. With a single run saving all checkpoints, 16 iterations require 16 JVPs + 16 VJPs + 3 checkpoint JVPs. No timing benchmarks or speedup claims were made. A future rule should use multiple random starts, residual checks and compare to SVD when possible, not treat the iterate as certified.

### 9.4 Precision controls / 精度对照
At $z=20$ in float32, naive sigmoid derivative gives 0 while stable evaluation is about 2.061e-9; naive tanh derivative gives 0 while stable evaluation is about 1.699e-17. At $z=80$ even float32 stable tanh becomes zero; float64 stable tanh is about 1.303e-69. For a centered scalar sigmoid chain with fixed derivative 1/4, the true log10 gain is $-D\log_{10}4$. Direct float32 product is zero at depth 75; float64 becomes zero at depth 600 in this experiment. Rescaled logged magnitude at 600 is -361.236, matching analytic log10. The mathematical gradient remains tiny, not necessarily useful for training. Rescaling is a diagnostic, not a cure for a vanishing gradient.

## 10. Research Limitations / 研究局限性

- The experiments evaluate initialized, bias-free synthetic tanh networks at one input per seed-width pair. No training, datasets, attention, normalization, dropout or Transformer claims.
- Widths 8 and 32, ten seeds, Gaussian scale 0.7: narrow study grid; descriptive medians/IQR, no population significance or causal inference beyond controlled configurations.
- Dense float64 SVD is a numerical reference, not arbitrary-precision ground truth. Tiny singular values can be unreliable.
- Stable scalar activation formulas cannot recover gradients already lost within a layer and do not solve poor conditioning. Native AD differentiated the actual program with its finite-precision rounding; tiny discrepancies at saturation are expected.
- Power iteration estimates only the largest singular value (not spectrum, Hessian, or exact upper bound); matrix-free complexity is theoretical, not measured.
- Further work: multi-start or Golub–Kahan/Lanczos spectrum, held-out seeds, precision-aware stopping, parameter-JVP/VJP and comparison to true HVP, then real training with matched compute. Do not claim novelty from textbook proofs.

## Reproduce / 复现

From repository root:
```bash
cd research/jacobian-autodiff-stability
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python study.py
python -m unittest -v
python verify_torch.py
python plot.py
```
All outputs go to results/. No data download. Exact versions for this run are recorded above; small platform variation is expected. Tests enforce 1e-8 relative error for the controlled comparisons. Re-run with new seeds before extending conclusions.

## Related work / 参考文献
- Baydin, Pearlmutter, Radul & Siskind (2018). [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/v18/17-468.html). JMLR 18(153), 1–43.
- Pennington, Schoenholz & Ganguli (2017). [Resurrecting the sigmoid in deep learning through dynamical isometry](https://arxiv.org/abs/1711.04735). Background on singular-value distributions.
- [PyTorch torch.func.jvp](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html) and [jacfwd](https://docs.pytorch.org/docs/stable/generated/torch.func.jacfwd.html), API references.
