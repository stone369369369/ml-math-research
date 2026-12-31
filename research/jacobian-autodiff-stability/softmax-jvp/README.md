# Experiment 2 — Explicit Jacobian vs. Matrix-Free Softmax JVP
# 实验二：显式 Jacobian 与无矩阵 Softmax 向量积的计算效率研究

**Research-training module | 2026-12-31 | CPU Float64 synthetic benchmark / 科研训练：CPU 双精度合成数据实验**

Parent study: [Jacobian-based automatic differentiation and numerical stability](../README.md). Previous experiment: [First-order Jacobian linearization](../linear-approximation/README.md).

[Detailed methodology / 详细实验方法](METHODOLOGY.md) · [Executable NumPy and PyTorch benchmark](softmax_jvp_benchmark.py) · [Original measured results / 原始实测数据](results/softmax_jvp_results.csv)

## Abstract / 摘要

We derive the Softmax Jacobian and its structured Jacobian–vector product (JVP), then compare an explicit construction-and-multiplication baseline with a matrix-free formula. Both methods are mathematically equivalent in exact arithmetic. For a single length-$K$ vector, explicit construction requires quadratic time and space, while the structured product requires linear time and space. An executed single-threaded CPU Float64 pilot (three input pairs per dimension, 20 timings per pair) reaches a median time ratio of 323.99× at $K=4000$. The maximum observed relative L2 discrepancy against the dense method is $7.80\times10^{-16}$; the maximum absolute discrepancy against PyTorch forward AD over all tested dimensions is $2.78\times10^{-17}$. Matrix-free JVP is executed through $K=100000$; the dense baseline is not run above $K=4000$.

本文推导 Softmax Jacobian 和结构化矩阵自由 JVP，比较每次显式构造完整矩阵后相乘与直接计算向量积两种算法。对单个长度为 K 的向量，两者数学等价，而空间和时间复杂度从二次降至线性。本次 CPU 双精度试验在 K=4000 时测得约 324 倍的中位时间比例，并与独立 PyTorch 自动微分高度一致。大维度实验仅执行矩阵自由方法及 AD 验证。结果是科研训练中的初步实证，不是新定理或经过同行评审的研究发现。

**Research questions / 研究问题**
- Can Softmax JVP be computed without allocating a full matrix? / 能否不构建 Jacobian 矩阵直接求得 JVP？
- How do operation count, traced peak memory and execution time vary with output dimension? / 类别数量增大时计算量、追踪内存峰值及运行时间怎样变化？
- Is Float64 numerical agreement maintained? / 两种实现是否保持双精度数值一致性？

## 1. Mathematical Definition / 数学定义

Let logits $z\in\mathbb R^K$, direction $v\in\mathbb R^K$, and Softmax probabilities $s=\operatorname{softmax}(z)$:

$$s_i=\frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}},\qquad \sum_i s_i=1.$$

The Softmax Jacobian $J_{ij}=\partial s_i/\partial z_j$ describes local sensitivity. The JVP is the directional derivative:

$$Jv=\left.\frac{d}{dt}\operatorname{softmax}(z+tv)\right|_{t=0}.$$

研究对象是概率向量沿 logits 扰动方向的局部一阶变化量，而非有限扰动的精确差值。显式方法和矩阵自由方法均计算同一个导数。

$$J=\operatorname{diag}(s)-ss^T,\qquad Jv=s\odot(v-(s^Tv)\mathbf1).$$

The scalar $(s^Tv)$ is broadcast across vector components. The matrix is never materialized in the second expression.

## 2. Symbol Explanation / 数学符号解释

| Symbol | English | 中文 | Shape |
|---|---|---|---|
| $K$ | Output classes | 输出类别数量 | Scalar |
| $z$ | Logits | 原始预测分数 | $K\times1$ |
| $s$ | Softmax probabilities | 概率向量 | $K\times1$ |
| $J$ | Jacobian | 雅可比矩阵 | $K\times K$ |
| $J_{ij}$ | Partial derivative | 第 i 个输出对第 j 个输入的偏导 | Scalar |
| $v$ | Input tangent | 扰动方向 | $K\times1$ |
| $c=s^Tv$ | Inner product | 概率加权方向均值 | Scalar |
| $\delta_{ij}$ | Kronecker delta | i=j 时为 1，否则为 0 | Scalar |
| $\mathbf1$ | All-ones vector | 全一向量 | $K\times1$ |
| $\odot$ | Hadamard product | 逐元素相乘 | — |
| $q=Jv$ | JVP | Jacobian 向量积 | $K\times1$ |

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 Quotient rule / 商法则

Define $S=\sum_k e^{z_k}$. Then $s_i=e^{z_i}/S$.

$$\frac{\partial e^{z_i}}{\partial z_j} =e^{z_i}\delta_{ij},\qquad \frac{\partial S}{\partial z_j}=e^{z_j}.$$

Use the quotient rule:

$$
\begin{aligned}
\frac{\partial s_i}{\partial z_j}
&=\frac{S(e^{z_i}\delta_{ij})-e^{z_i}e^{z_j}}{S^2}\\
&=\frac{e^{z_i}}{S}\delta_{ij}-\frac{e^{z_i}}{S}\frac{e^{z_j}}{S}\\
&=s_i\delta_{ij}-s_is_j\\
&=s_i(\delta_{ij}-s_j).
\end{aligned}
$$

当 i=j 时，偏导数为 $s_i(1-s_i)$；当 i≠j 时为 $-s_is_j$。

### 3.2 From entries to matrix / 从矩阵元素到矩阵

$$
J=\begin{bmatrix}
s_1(1-s_1)&-s_1s_2&\cdots&-s_1s_K\\
-s_2s_1&s_2(1-s_2)&\cdots&-s_2s_K\\
\vdots&\vdots&\ddots&\vdots\\
-s_Ks_1&-s_Ks_2&\cdots&s_K(1-s_K)
\end{bmatrix}=\operatorname{diag}(s)-ss^T.
$$

对角矩阵减去外积，得到全部 K² 个元素。

### 3.3 Matrix-free product / 矩阵自由计算

By definition of matrix multiplication:

$$
\begin{aligned}
(Jv)_i
&=\sum_{j=1}^K J_{ij}v_j\\
&=\sum_{j=1}^K s_i(\delta_{ij}-s_j)v_j\\
&=s_i\sum_j\delta_{ij}v_j-s_i\sum_j s_jv_j\\
&=s_iv_i-s_i\sum_j s_jv_j\\
&=s_i(v_i-c),\qquad c=s^Tv.
\end{aligned}
$$

Therefore:

$$\boxed{Jv=s\odot(v-(s^Tv)\mathbf1)}.$$

先求一次内积，再对各元素减去该标量，最后逐元素相乘。无需存储 $J$。

## 4. Intermediate Calculations / 中间计算过程

Given $s=(0.2,0.3,0.5)^T$ (choose $z=\log s$), $v=(1,2,3)^T$.

**Method A — Explicit Jacobian / 显式 Jacobian**

$$
\operatorname{diag}(s)=\begin{bmatrix}0.2&0&0\\0&0.3&0\\0&0&0.5\end{bmatrix},\qquad
ss^T=\begin{bmatrix}0.04&0.06&0.10\\0.06&0.09&0.15\\0.10&0.15&0.25\end{bmatrix}.
$$

$$J=\begin{bmatrix}0.16&-0.06&-0.10\\-0.06&0.21&-0.15\\-0.10&-0.15&0.25\end{bmatrix}.$$

$$Jv=\begin{bmatrix}0.16-0.12-0.30\\-0.06+0.42-0.45\\-0.10-0.30+0.75\end{bmatrix}=\begin{bmatrix}-0.26\\-0.09\\0.35\end{bmatrix}.$$

**Method B — Matrix-free / 无矩阵**

$$c=0.2(1)+0.3(2)+0.5(3)=2.3.$$

$$v-c\mathbf1=(-1.3,-0.3,0.7)^T.$$

$$q=s\odot(v-c\mathbf1)=(0.2(-1.3),0.3(-0.3),0.5(0.7))^T=(-0.26,-0.09,0.35)^T.$$

两个路径在精确算术中完全一致；浮点运算可能具有微小舍入差异。

## 5. Mathematical Proof / 数学证明

### Proposition 1 — Equivalence / 数学等价性

Using distributivity and associativity,

$$
\begin{aligned}
Jv&=(\operatorname{diag}(s)-ss^T)v\\
&=\operatorname{diag}(s)v-s(s^Tv)\\
&=s\odot v-cs\\
&=s\odot(v-c\mathbf1).
\end{aligned}
$$

This holds for every finite real logit vector and direction, in exact arithmetic.

### Proposition 2 — Complexity / 复杂度

The explicit baseline builds K² entries and then carries out K dot products of length K: $\Theta(K^2)$ time and $\Theta(K^2)$ space. Softmax itself is linear. The structured method computes a length-K inner product, K subtractions and K elementwise multiplications, so time and space are $\Theta(K)$ including the probability and output vectors.

理论存储量仅考虑完整密集矩阵与一个 Float64 向量：$M_J=8K^2$ bytes, $M_v=8K$ bytes, $M_J/M_v=K$。这一比例不是实测运行时间的加速倍数，也不是完整执行内存比例。

| K | Dense matrix only | One vector only |
|---:|---:|---:|
| 100 | 80 KB | 800 B |
| 1,000 | 8 MB | 8 KB |
| 10,000 | 800 MB | 80 KB |
| 50,000 | 20 GB | 400 KB |
| 100,000 | 80 GB | 800 KB |

Decimal units (1 KB = 1000 B); temporary arrays and other model allocations are excluded.

### Proposition 3 — Probability conservation / 概率守恒

$$
\mathbf1^T Jv = \sum_i s_iv_i - c\sum_i s_i=c-c=0.
$$

Also $J\mathbf1=0$ (common logit shifts do not change Softmax). Thus the directional derivatives sum to zero and provide a useful numerical invariant. 该不变量不是独立证明程序正确的充分条件；还需与显式矩阵及自动微分对照。

## 6. Worked Numerical Examples / 经典机器学习数值例题

**1. Multiclass classification / 三分类。** The fully worked example in Section 4 yields $Jv=(-0.26,-0.09,0.35)^T$ and $\mathbf1^TJv=0$. An infinitesimal perturbation along the specified direction increases the third probability and decreases the first two.

**2. Transformer attention / Transformer 注意力。** Four equal attention scores give $s=(0.25,0.25,0.25,0.25)^T$. Let $v=(1,-1,2,-2)^T$.

$$c=0.25(1-1+2-2)=0,\qquad Jv=0.25v=(0.25,-0.25,0.50,-0.50)^T.$$

This is a local attention-probability sensitivity, not an entire Transformer forward/backward pass.

**3. LLM token prediction / 大模型词元预测。** Let $s=(0.7,0.2,0.1)^T$, $v=(1,0,0)^T$.

$$c=0.7,\qquad v-c\mathbf1=(0.3,-0.7,-0.7)^T,$$
$$Jv=(0.7(0.3),0.2(-0.7),0.1(-0.7))^T=(0.21,-0.14,-0.07)^T.$$

提高第一个 token 的 logit 同时影响其余 token 的概率。该例可用于预测敏感性研究，不代表已测量预测校准。

## 7. NumPy Implementation / NumPy 公式实现

Executable source: [softmax_jvp_benchmark.py](softmax_jvp_benchmark.py).

```python
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()

def softmax_jacobian(z):
    s = softmax(z)
    return np.diag(s) - np.outer(s, s)

def dense_jvp(z, v):
    return softmax_jacobian(z) @ v

def softmax_jvp(z, v):
    s = softmax(z)
    return s * (v - np.dot(s, v))
```

| Mathematical expression | NumPy code | 中文 |
|---|---|---|
| Stable $s$ | `np.exp(z - np.max(z)) / ...` | 平移 logits 避免指数上溢 |
| $\operatorname{diag}(s)$ | `np.diag(s)` | 对角矩阵 |
| $ss^T$ | `np.outer(s,s)` | 外积 |
| $Jv$ | `J @ v` | 显式矩阵乘向量 |
| $c=s^Tv$ | `np.dot(s,v)` | 内积 |
| $s\odot(v-c\mathbf1)$ | `s * (v-c)` | 广播及逐元素乘法 |

Stable Softmax subtracts a common maximum, which cancels between numerator and denominator in exact arithmetic. It does not eliminate all possible underflow/rounding error.

## 8. PyTorch Verification / 自动微分验证

Use native Torch Softmax and forward-mode JVP with the same inputs; do not use the hand-coded formula inside the native differentiation closure.

```python
import torch
z = torch.log(torch.tensor([.2, .3, .5], dtype=torch.float64))
v = torch.tensor([1., 2., 3.], dtype=torch.float64)
s, ad = torch.func.jvp(lambda x: torch.softmax(x, dim=0), (z,), (v,))
manual = s * (v - torch.dot(s, v))
torch.testing.assert_close(ad, manual, rtol=1e-8, atol=1e-12)
```

The actual benchmark compares NumPy structured JVP against native PyTorch for all 24 input pairs; against NumPy dense JVP for the 15 pairs at K≤4000. All tolerance checks and probability conservation checks passed. The reported errors are computed across the three input pairs at each dimension.

## 9. Experimental Analysis / 实验研究与分析

Full controlled protocol: [METHODOLOGY.md](METHODOLOGY.md). Archived data (verbatim): [results/softmax_jvp_results.csv](results/softmax_jvp_results.csv).

**Hypotheses / 假设:** H1 better observed time efficiency as K grows; H2 quadratic vs linear storage; H3 Float64 numerical agreement; H4 matrix-free single-vector scalability to K=100000. H1, H3 and the scoped H4 receive pilot support; H2 follows analytically and is supported by the measured tracked allocations.

### 9.1 Measured timings / 实测时间

CPU, one thread, Float64; Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu, AMD EPYC 9V45. 3 input pairs per K, 20 timings per pair; 3 warmups. Medians in microseconds.

| K | Dense (μs) | Matrix-free (μs) | Ratio | Dense/free IQR (μs) |
|---:|---:|---:|---:|---:|
| 100 | 12.779 | 4.717 | 2.71× | 1.104 / 0.183 |
| 500 | 201.726 | 7.166 | 28.15× | 46.359 / 2.729 |
| 1,000 | 2,081.502 | 20.721 | 100.45× | 401.983 / 39.232 |
| 2,000 | 8,607.244 | 45.838 | 187.78× | 1,808.203 / 84.784 |
| 4,000 | 27,721.797 | 85.563 | 323.99× | 3,490.668 / 101.334 |
| 10,000 | — | 18.052 | — | — / 0.530 |
| 50,000 | — | 85.137 | — | — / 25.310 |
| 100,000 | — | 187.770 | — | — / 78.695 |

Dense timing includes constructing the matrix and executing the matrix-vector product, not only multiplying a precomputed matrix. At larger K no dense method is executed, so timing conditions differ. At K=4000 the free IQR is greater than its median; timings are noisy, and a global complexity exponent or a general hardware speedup is not inferred from this dataset.

### 9.2 Traced peak allocation / 追踪分配峰值

| K | Dense (bytes) | Matrix-free (bytes) |
|---:|---:|---:|
| 100 | 291,840 | 2,688 |
| 500 | 4,133,440 | 12,288 |
| 1,000 | 16,137,440 | 24,288 |
| 2,000 | 64,145,440 | 48,288 |
| 4,000 | 256,033,440 | 96,288 |
| 10,000 | — | 240,288 |
| 50,000 | — | 800,320 |
| 100,000 | — | 1,600,320 |

At K=4000 the traced allocation ratio is about 2659×. This is not Peak RSS, and the theoretical one-vector storage numbers above exclude intermediates.

### 9.3 Numerical accuracy / 数值精度

$$E_{\rm rel}=\frac{\|q_{\rm dense}-q_{\rm free}\|_2}{\max(\|q_{\rm dense}\|_2,\epsilon)}.$$

Here $\epsilon$ is the smallest positive normal Float64 number, used to avoid division by zero. Values below are the maximum over the three pairs at each K.

| K | Relative L2 vs dense | Max absolute vs Torch |
|---:|---:|---:|
| 100 | 1.90e-16 | 2.78e-17 |
| 500 | 4.92e-16 | 6.94e-18 |
| 1,000 | 7.02e-16 | 3.47e-18 |
| 2,000 | 7.47e-16 | 3.47e-18 |
| 4,000 | 7.80e-16 | 2.60e-18 |
| 10,000 | — | 8.67e-19 |
| 50,000 | — | 8.67e-19 |
| 100,000 | — | 8.67e-19 |

No material difference was observed at Float64 for these inputs. This is not a universal error bound. No unmeasured dense results are imputed.

## 10. Research Limitations / 研究局限

- Single CPU, one thread, Float64 and synthetic standard-normal data; no GPU, Float32, Float16, BFloat16 or real-network benchmark.
- Only one-vector Softmax, not a full batched attention or LLM training workload.
- Timing variability and one RNG stream; three input pairs per dimension are not a multi-seed statistical confidence interval. Repeat on separate runs and report distributions.
- `tracemalloc` records traced allocations, not process peak RSS or all native/GPU allocations.
- Explicit baseline includes matrix construction. A shared/preconstructed Jacobian for repeated products is a different baseline.
- The dense baseline is capped at K=4000. Larger dense storage is theoretical only.
- Numerical equivalence in real arithmetic does not ensure bitwise identical floating-point results. Extreme logits, correlated directions and near-zero JVPs invite further testing.
- A task that needs all Jacobian entries or an explicit factorization cannot simply replace that output with a single product.

后续建议：在同一 Jacobian–Hessian 研究项目中，继续研究 VJP、HVP、Lanczos 频谱估计以及真实 Transformer 的曲率诊断，建立可检验的消融和计算预算模型；不要将本次独立 Softmax 加速比直接外推到 LLM 训练性能。

## Reproduction / 复现

From this directory (observed configuration above; platform-dependent timings):

```bash
python -m pip install -r requirements.txt
python softmax_jvp_benchmark.py --output reproduced_results.csv
```

The separate output path preserves the archived 2026-12-31 CSV. See the methodology for metric definitions, controlled procedure and scientific limitations.
