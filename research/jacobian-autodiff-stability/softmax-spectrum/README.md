# Experiment 3 — Softmax Jacobian Spectral Analysis
# 实验三：Softmax Jacobian 特征值、曲率及预测置信度研究

**Research-training module · 2026-12-31 · CPU float64 synthetic pilot / 科研训练项目，不宣称原创理论或论文发表**

This study continues [Experiment 1: first-order Jacobian approximation](../linear-approximation/README.md) and [Experiment 2: explicit vs matrix-free Softmax JVP](../softmax-jvp/README.md), under the [Jacobian–autodiff research program](../README.md).

[Detailed methodology / 实验方法](METHODOLOGY.md) · [NumPy study](study.py) · [PyTorch AD](verify_torch.py) · [Tests](test_study.py) · [Measured summary](results/summary.json) · [PyTorch results](results/torch_verification.json)

![Three-class spectrum, class-count sensitivity, and fixed-confidence tail asymmetry](results/spectrum.svg)

## Abstract / 摘要

We derive the exact Softmax Jacobian spectrum for a controlled probability family, prove positive semidefiniteness, characterize its null space, and connect it to the logit-space cross-entropy Hessian. A deterministic confidence sweep (532 cases), a fixed-confidence asymmetric-tail sweep (99 cases), five seeded random-logit stress tests (225 cases), and five anchor checks are executed in NumPy float64. Independent native PyTorch AD verifies 70 cases, including 140 label-conditioned Hessian/HVP evaluations. Maximum observed analytic eigenvalue error: 2.22e-16; maximum AD comparison error: 8.85e-16. The largest eigenvalue grows until dominant probability 0.5 in the symmetric family, then shrinks. Confidence alone does not determine curvature when the remaining probability mass is redistributed.

数学证明与数值实验表明：Softmax Jacobian 对称半正定；共同平移方向为零空间；在尾部概率均匀的三分类族中，最大特征值在 a=0.5 时达到 0.375，而不是随置信度始终下降。固定 a=0.75 改变尾部概率亦可改变谱。该研究是局部曲率的可复现基础实验，不是对训练中 Transformer 的实证结论。

**Research questions / 研究问题**
- RQ1: Is the Jacobian symmetric PSD, and what is its rank for finite logits? / 是否对称半正定？有限 logits 时秩是多少？
- RQ2: What are the eigenvectors and eigenvalues in the controlled family? / 如何解析构造特征向量与特征值？
- RQ3: How does spectrum change with confidence, number of classes and tail asymmetry? / 置信度、类别数、尾部不对称如何影响谱？
- RQ4: Does native AD confirm the identity with the logit cross-entropy Hessian and matrix-free HVP? / 自动微分能否验证 CE 的 logit Hessian 与 HVP？

## 1. Mathematical Definition / 数学定义

Let $z\in\mathbb R^K$ be finite logits, and define
$$s_i(z)=\frac{\exp z_i}{\sum_{k=1}^K\exp z_k},\qquad s_i>0,\ \sum_i s_i=1.$$
The Jacobian maps a logit perturbation to a first-order probability perturbation:
$$d s=J\,d z,\qquad J_{ij}=\frac{\partial s_i}{\partial z_j}.$$
For $v\ne0$, $Jv=\lambda v$ defines an eigenpair. Because $J$ is symmetric PSD, its eigenvalues equal its singular values; $\|J\|_2=\lambda_{\max}$. For a probability target $y$ with $\sum_i y_i=1$, the CE objective is $L(z)=-\sum_i y_i\log s_i$.

Softmax 的 logit 局部导数与概率变化相关，而非直接等于全部网络参数的梯度。特征值描述沿特定方向的局部灵敏度；对称半正定时，也反映局部二阶曲率。

## 2. Symbol Explanation / 数学符号

| Symbol | English | 中文 |
|---|---|---|
| $K$ | Class count | 类别数 |
| $z$ | Logit column vector | 未归一化输出 |
| $s$ | Probability column vector | 概率向量 |
| $a$ | Dominant class probability | 最大类别概率 |
| $b$ | Equal tail probability | 每个非主导类别概率 |
| $t$ | Tail split fraction | 尾部拆分比例 |
| $J$ | Softmax Jacobian | 雅可比矩阵 |
| $v$ | Logit perturbation or eigenvector | 扰动方向或特征向量 |
| $\lambda$ | Eigenvalue | 特征值 |
| $\mathbf1$ | All-ones vector | 全一向量 |
| $L,H_z$ | CE loss, logit Hessian | 交叉熵、logit Hessian |
| $\kappa_+$ | Ratio of largest to smallest positive eigenvalue | 有效子空间条件数 |
| $\theta,A$ | Network parameters, logit Jacobian | 网络参数、logit 对参数 Jacobian |

## 3. Step-by-Step Derivation / 逐步推导

Put $S=\sum_k e^{z_k}$. Then $\partial S/\partial z_j=e^{z_j}$ and $\partial e^{z_i}/\partial z_j=\delta_{ij}e^{z_i}$. By the quotient rule,

$$\begin{aligned}
\frac{\partial s_i}{\partial z_j}
&=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}\\
&=\delta_{ij}\frac{e^{z_i}}S-\frac{e^{z_i}}S\frac{e^{z_j}}S\\
&=s_i(\delta_{ij}-s_j).
\end{aligned}$$

Here $\delta_{ij}$ is one when $i=j$ and zero otherwise. Diagonal entries are $s_i(1-s_i)$; off-diagonal entries $-s_i s_j$. Thus,

$$\boxed{J=\operatorname{diag}(s)-ss^T}.$$

This is also the matrix-free product $Jv=s\odot(v-s^Tv\mathbf1)$ (see Experiment 2). 对角项为自身 logit 导数，非对角项表示竞争类别的影响；矩阵自由乘积无需构建 $K\times K$ 矩阵。

## 4. Intermediate Calculations / 中间计算

Choose $s=(a,b,b)^T$, $b=(1-a)/2$ and $1/3\le a<1$. Then $a+2b=1$,

$$J=\begin{bmatrix}
a-a^2&-ab&-ab\\
-ab&b-b^2&-b^2\\
-ab&-b^2&b-b^2
\end{bmatrix}.$$

For $v_1=(1,1,1)^T$:
$$Jv_1=(a(1-a-2b),b(1-a-2b),b(1-a-2b))^T=0.$$

For $v_2=(0,1,-1)^T$:
$$Jv_2=(-ab+ab,b-b^2+b^2,-b^2-b+b^2)^T=(0,b,-b)^T=bv_2.$$

For $v_3=(2,-1,-1)^T$:
$$\begin{aligned}
Jv_3&=(2a(1-a)+2ab,-2ab-b+2b^2,-2ab-b+2b^2)^T\\
&=(6ab,-3ab,-3ab)^T=3abv_3.
\end{aligned}$$

Use $1-a=2b$, $1-2b=a$. The three vectors are mutually orthogonal and nonzero, so they span $\mathbb R^3$; normalizations are $\sqrt3,\sqrt2,\sqrt6$. The complete spectrum, sorted since $3a\ge1$, is
$$\boxed{\lambda_1=0,\quad\lambda_2=\frac{1-a}{2},\quad\lambda_3=\frac32a(1-a)}.$$

At $a=1/3$, the positive eigenvalues coincide; any orthonormal basis of the orthogonal complement is valid. Therefore numerical eigenvectors should not be matched individually at degeneracy.

最大特征值并不是随置信度单调下降：
$$\frac{d\lambda_3}{da}=\frac32(1-2a),\qquad \frac{d^2\lambda_3}{da^2}=-3.$$
It increases on $[1/3,1/2]$, peaks at $a=1/2$ with 3/8, then decreases to zero as $a\to1$. The smallest positive eigenvalue decreases monotonically. Both disappear in the one-hot limit, but $\kappa_+=\lambda_3/\lambda_2=3a$ stays below 3; full-space condition number is infinite due to exact singularity. Small curvature is not identical to large relative condition number.

## 5. Mathematical Proof / 数学证明

**Theorem 1: PSD and nullspace / 半正定与零空间.** For any real $v$,
$$\begin{aligned}
v^TJv&=\sum_i s_i v_i^2-(\sum_i s_i v_i)^2\\
&=\sum_i s_i(v_i-\mu)^2\ge0,\quad \mu=\sum_i s_iv_i.
\end{aligned}$$
The second equality expands the square and uses $\sum_i s_i=1$. This is the variance under a categorical distribution. Since $J=J^T$, all eigenvalues are real and nonnegative. For finite logits all $s_i>0$, so the variance is zero iff every $v_i=\mu$. Consequently $\ker J=\operatorname{span}\{\mathbf1\}$ and $\operatorname{rank}J=K-1$. Also $J\mathbf1=s-s(s^T\mathbf1)=0$. The shared shift invariance is $s(z+c\mathbf1)=s(z)$. If probabilities are exactly zero at a boundary, additional zero modes can occur; the one-hot limit has $J=0$.

**Theorem 2: Trace and global bound / 迹与谱上界.**
$$\sum_i\lambda_i=\operatorname{Tr}(J)=\sum_i s_i-\sum_i s_i^2=1-\|s\|_2^2.$$
Row $i$ has diagonal $s_i(1-s_i)$ and total absolute off-diagonal $s_i\sum_{j\ne i}s_j=s_i(1-s_i)$. For any eigenvector, choose coordinate $i$ of maximal absolute magnitude, giving $|\lambda|\le \sum_j |J_{ij}|=2s_i(1-s_i)\le1/2$. Together with PSD, $0\le\lambda_i\le1/2$. This universal bound should not be confused with the family-specific maximum 3/8.

**Theorem 3: General $K\ge3$ symmetric tail / 多类别解析推广.** Let $b=(1-a)/(K-1)$ and $s=(a,b,\ldots,b)^T$, $a\ge1/K$. On the $(K-2)$-dimensional subspace $v_1=0$, $\sum_{i=2}^K v_i=0$, we have $s^Tv=0$, so $Jv=bv$. The vector $u=(K-1,-1,\ldots,-1)^T$ has $s^Tu=(K-1)(a-b)$. Direct substitution gives its first coordinate $(K-1)Kab$ and each tail coordinate $-Kab$, hence $Ju=Kab\,u$. Together with $\mathbf1$, these span the full space:
$$\boxed{\operatorname{spec}(J)=\{0,\ b\ (K-2\text{ times}),\ Kab\}}.$$
The top eigenvalue $Ka(1-a)/(K-1)$ peaks at $a=1/2$, value $K/[4(K-1)]$. The restricted condition number is $Ka$ (strictly positive probabilities; at uniform the positive eigenvalues coincide).

**Theorem 4: CE logit Hessian and HVP / 交叉熵 Hessian 与 HVP.** For a fixed target distribution $y$ of unit mass,
$$L(z)=\log\sum_i e^{z_i}-y^Tz,\quad \nabla_z L=s-y,\quad \boxed{H_z=\nabla_z^2 L=J}.$$
Thus $H_zv=s\odot(v-(s^Tv)\mathbf1)$, using $O(K)$ time and auxiliary memory rather than explicit $O(K^2)$ storage. This logit-space curvature is independent of the target. For nonlinear model logits $z(\theta)$, with $A=\partial z/\partial\theta$,
$$\nabla_\theta^2 L=A^TJA+\sum_i(s_i-y_i)\nabla_\theta^2 z_i.$$
First term is PSD (generalized Gauss–Newton); second can be indefinite. Equality to the first term holds for affine logits or when the second term vanishes. Therefore Softmax PSD does not imply a Transformer parameter Hessian is PSD. 参数空间 HVP 需要链式法则，不能直接用输出空间特征值代替。

## 6. Worked Numerical Examples / 数值例题

### Example 1: Uniform classifier / 均匀分类器
$a=b=1/3$, $z=(0,0,0)$, $J=(1/9)\begin{bmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{bmatrix}$.
For $v=(0,1,-1)$: $Jv=(0,3,-3)^T/9=v/3$. The spectrum is $(0,1/3,1/3)$, trace $2/3$. A common shift changes no probabilities.

### Example 2: Three-class logits and classification Hessian / 三分类交叉熵
$a=.75$, $b=.125$. $z=(\log .75,\log .125,\log .125)$ gives exactly these probabilities in real arithmetic.
$$J=\begin{bmatrix}.1875&-.09375&-.09375\\-.09375&.109375&-.015625\\-.09375&-.015625&.109375\end{bmatrix}.$$
For $v=(2,-1,-1)^T$:
$$Jv=(.5625,-.28125,-.28125)^T=.28125v.$$
For $u=(0,1,-1)^T$, $Ju=.125u$. Hence eigenvalues $(0,.125,.28125)$ and trace $.40625$. With true target class 1, $L=-\ln .75\approx .287682$, $\nabla_z L=(-.25,.125,.125)^T$, $H_zv=Jv$. For unit-norm $v/\sqrt6$, the second directional curvature is .28125.

### Example 3: Saturated and incorrectly confident classifier / 高置信错误预测
$a=.99,b=.005$ gives $(0,.005,.01485)$.
Correct class 1: $\nabla_z L=(-.01,.005,.005)^T$, norm $\sqrt{.00015}=.012247$. Incorrect target class 2: gradient $(.99,-.995,.005)^T$, norm $\sqrt{1.97015}\approx1.40362$. Same Hessian, very different gradient. Small logit curvature does not prove small CE gradient, correct prediction, or calibrated confidence. 高置信错误分类的梯度仍然很大。

### Example 4: Ten-class classifier / 十分类
$K=10,a=.9,b=.1/9=.011111\ldots$; one zero, eight values .011111..., and largest $10(.9)(.011111\ldots)=.1$. The restricted condition is 9. Compare with three classes at same confidence, where eigenvalues $(0,.05,.135)$. More classes do not have identical curvature even at matched confidence.

## 7. NumPy Implementation / NumPy 实现

See [study.py](study.py) and [METHODOLOGY.md](METHODOLOGY.md).

| Math | Code |
|---|---|
| $s=(a,b,\ldots,b)$ | symmetric_prob(a,k) |
| $J=\operatorname{diag}(s)-ss^T$ | np.diag(s) - np.outer(s,s) |
| $\lambda_i$ | np.linalg.eigvalsh(j) |
| Theorem 3 | theory(a,k) |
| $Jv=s\odot(v-s^Tv)$ | s * (v - s @ v) |
| Trace identity | abs(ev.sum() - (1-s@s)) |
| Null residual | max(abs(j @ ones)) |

Use a symmetric eigensolver (ascending eigenvalues), not a general complex eigensolver. Do not clip negative values before testing. Tiny negative numerical zero at roundoff scale is reported as-is, not evidence of a truly negative eigenvalue.

## 8. PyTorch Verification / 自动微分验证

[verify_torch.py](verify_torch.py) constructs independent finite logits $z=\log s$ for designed probabilities and raw random logits for stress tests. It differentiates native torch.softmax and torch.nn.functional.cross_entropy, without using the analytical Jacobian in their computational graphs. Two labels per case (argmax and argmin; tied labels at uniform may coincide). Compare jacrev and eigvalsh, native JVP, CE Hessian, CE HVP via JVP of grad, and CE gradient. CPU float64, acceptance threshold 1e-12 absolute.

| Comparison | Worst observed absolute error (70 cases) |
|---|---:|
| Softmax Jacobian | 6.55e-16 |
| Eigenvalues | 6.35e-16 |
| Softmax JVP | 8.85e-16 |
| CE Hessian | 5.69e-16 |
| CE HVP | 8.85e-16 |
| CE gradient | 6.66e-16 |

All passed; the 140 target evaluations are repeated checks, not independent observations. [Full measured output](results/torch_verification.json), [row-level checks](results/torch_checks.csv). PyTorch emitted nonfatal internal deprecation warnings; tests ran to completion.

## 9. Experimental Analysis / 实验分析

Detailed protocol, independent variables, controls, algorithms, acceptance criteria, raw outputs and planned follow-up: [METHODOLOGY.md](METHODOLOGY.md).

### 9.1 Five anchor cases / 五组基准
| a | Analytic $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $\kappa_+$ |
|---:|---:|---:|---:|---:|
| 1/3 | 0 | .333333 | .333333 | 1 |
| .50 | 0 | .250000 | .375000 | 1.5 |
| .75 | 0 | .125000 | .281250 | 2.25 |
| .90 | 0 | .050000 | .135000 | 2.7 |
| .99 | 0 | .005000 | .014850 | 2.97 |

[Measured values (unrounded)](results/anchors.csv). All numerical anchors agree to machine precision. At a=.99, largest curvature is 3.96% of the peak; both identifiable directions shrink in absolute sensitivity. This is not proof of vanishing network gradients.

### 9.2 Executed experiments / 已运行实验
| Group | Evaluations | Outcome |
|---|---:|---|
| Symmetric confidence and class-count sweep | 532 | Largest analytic eigenvalue error 2.22e-16 |
| Fixed a=.75, varying tail split | 99 | Largest eigenvalue .28125–.3725001 |
| Seeded random logits | 225 | PSD and trace/shift/bound checks pass |
| Additional original anchor evaluations | 5 | Every reference matches |
| Independent PyTorch AD | 70 | 6 error checks per case, all below 1e-12 |
| Unit tests | 7 | All pass |

The NumPy groups total 861 evaluations (anchors may duplicate sweep points). Across them maximum null residual was 3.20e-16, trace error 7.77e-16, JVP error 2.48e-16; most negative observed zero was -1.53e-16. The 99 tail-split tests also yield smallest positive eigenvalues .0037374–.125. Dominant confidence alone cannot specify the whole Jacobian. The largest observed eigenvalue over all groups was .482574 (below the .5 universal bound). The random results are descriptive checks of invariants, not a probability-of-failure guarantee.

### 9.3 Bridge to Transformer/HVP / 后续科研方向

Use existing matrix-free JVP to apply the logit Hessian without storage; then compare Lanczos or power iteration against exact eigendecomposition. Track top curvature, residual, trace, and restricted conditioning under matched probability distributions. For attention, Softmax is row-wise (and masks may induce zeros); for fixed attention scale and parameters, other Jacobians enter the chain. For parameter curvature, distinguish generalized Gauss–Newton $A^TJA$ from full Hessian and measure held-out calibration separately. No claims about learning rate, training accuracy, predictive uncertainty or training dynamics are supported by this pilot alone.

## 10. Research Limitations / 研究局限性

- Hand-designed distributions, synthetic random logits, limited K and scales; no trained model or datasets. No independent clinical, statistical, or model performance claims.
- Confidence is max probability, not calibrated correctness or Bayesian epistemic uncertainty. Same confidence can give different spectra.
- Float64 and absolute tolerance only; near-zero eigenvalues can have large relative uncertainty. No float32/float16 robustness claim; near-one limit is not directly represented as finite logits at a=1. Small negative values within tolerance are not clipped.
- Full parameter Hessian can be indefinite. Output-space eigenvalues alone cannot establish stability, gradient vanishing or suitable learning rates in deep networks.
- Synthetic seeded trials are correlated within a seed/base-logit vector; no p-values or population confidence intervals. Mathematical universal claims come from proofs, not finite tests.
- These are established mathematical identities and a reproducible study, not a demonstration of original publishable novelty. A future research contribution needs a new question, matched baselines, residual-aware spectral approximations and trained-model validation.

## Reproduction / 复现
From repository root:
~~~bash
cd research/jacobian-autodiff-stability/softmax-spectrum
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python study.py
python -m unittest -v
OMP_NUM_THREADS=1 python verify_torch.py
python plot.py
~~~
CPU-only, no dataset download. Executed with Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu, Matplotlib 3.10.8. Comparable versions may produce slight differences. Recorded results in results/. See the main project for previous experiments.
