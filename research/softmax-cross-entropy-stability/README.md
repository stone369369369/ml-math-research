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

### 5.1 Research workflow / 实验流程

1. Establish float64 shifted references; derive and independently check first- and second-order identities.
2. Generate paired original logits and target indices from fixed seeds.
3. Apply **common offsets** and **class-specific target gaps** independently.
4. Quantize inputs to FP16/FP32/FP64; compare arithmetic variants on identical input vectors.
5. Record finite loss, probability and gradient flags before computing finite-only numerical errors.
6. Probe attention normalization and its output under large scores.
7. Construct one trainable self-attention encoder block, with manually differentiated weights.
8. Run a full $2\times2$ ablation of attention and classification stabilization, under four stress scenarios.
9. Compare paired runs, retain failed step and checkpoints, and never drop failed seeds from completion rates.
10. Store raw rows, summary, test log and visualization; rerun numerical tests and provide optional independent PyTorch checks.

The protocol changes the arithmetic, not the mathematical target. Common offsets are deliberate stressors, not observed natural shifts. Gap changes alter the target probability intentionally in the microbenchmarks, not the training objective.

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
