# Experiment 3 — Vanishing Gradients in Deep Neural Networks

# 实验三：深度神经网络中的梯度消失

**Mathematical and experimental analysis of gradient propagation, activation saturation, initialization and finite-precision arithmetic**

**梯度传播、激活函数饱和、权重初始化与有限精度的数学及实验研究**

This is a reproducible research-training project extending the controlled Sigmoid/ReLU comparison. It is not a claim of a novel theorem or a peer-reviewed publication.

本项目以给定的 Sigmoid 与 ReLU 梯度衰减模型为基础，开展数学证明、确定性验证、随机网络对照与真实损失优化的合成数据实验。研究重点是区分数学上的梯度衰减、浮点下溢与训练困难，而非将它们等同。

## Abstract / 摘要

We derive the exact scalar backpropagation product and a sufficient spectral-norm contraction condition for vector networks. A controlled zero-logit unit-weight sigmoid chain gives an input gradient of exactly $4^{-n}$ in real arithmetic. Crucially, this is a local result at a reference operating point, realized using fixed biases, not all possible inputs. We execute 42 deterministic configurations, 900 random-network gradient probes, and 30 synthetic binary-classification training runs. At depth 20, median input-gradient norms across 30 paired seeds were approximately $1.94\times10^{-13}$ for Xavier-scaled sigmoid, $5.48\times10^{-4}$ for Xavier-scaled ReLU, and $5.62\times10^{-1}$ for He-scaled ReLU. Float32 rounds the theoretical centered sigmoid gradient to zero by depth 100, whereas float64 retains approximately $6.22\times10^{-61}$. PyTorch float64 autograd independently matches manual NumPy gradients across 114 tested configurations. These observations are specific to the stated models, seeds and initialization conditions.

本文在实数域推导标量反向传播的精确连乘公式，并证明向量网络基于谱范数的充分收缩条件。零 logit、单位权重的 Sigmoid 网络在参考点的梯度为 $4^{-n}$，但并非所有输入都满足零 logit。研究实际执行了 42 组确定性实验、900 次随机网络梯度探测、30 次合成二分类训练。深度 20 时，Xavier-Sigmoid、Xavier-ReLU、He-ReLU 输入梯度范数中位数分别为 $1.94\times10^{-13}$、$5.48\times10^{-4}$、$5.62\times10^{-1}$。在深度 100，float32 下溢为零，而 float64 仍可表示微小梯度。114 组 PyTorch 自动微分验证全部通过。

[Executed summary](results/summary.json) · [Autograd results](results/torch_verification.json) · [Unit tests](results/unit_tests.txt) · [Raw scalar CSV](results/scalar.csv) · [Random probes](results/random_trials.csv) · [Random summary](results/random_summary.csv) · [Training traces](results/training.csv)

![Three controlled and empirical comparisons: scalar chains, random MLP input gradients and binary cross-entropy training](results/gradient_decay.svg)

**Research questions / 研究问题**

- RQ1: Under which precise assumptions is the input gradient exactly $4^{-n}$, and when can a sigmoid chain instead preserve or amplify gradients? / 在什么条件下梯度恰好以 $4^{-n}$ 衰减？何时能保持或放大？
- RQ2: How do activation and initialization jointly affect gradient retention across depth? / 激活函数与初始化如何共同影响梯度传播？
- RQ3: Can vanishing gradients be distinguished from floating-point underflow and linked to actual optimization behavior? / 如何区分数学衰减与浮点下溢，并联系实际训练？
- RQ4: Do analytical NumPy derivatives agree with independent autograd and finite differences? / 手工反向传播能否被独立验证？

**Hypotheses / 待检验假设:** centered sigmoid contracts with unit weights; saturated sigmoid contracts faster; He-scaled ReLU tends to retain larger gradients than Xavier-scaled ReLU in this particular width/depth grid; extremely small hidden gradients impede early-layer learning in this simple task. The latter two are empirical hypotheses, not universal theorems.

## 1. Mathematical Definition / 数学定义

### 1.1 Scalar feedforward chain / 标量前馈网络

For layer $l=1,\ldots,n$,

$$z_l=w_l h_{l-1}+b_l,\qquad h_l=\phi(z_l),\qquad L=\ell(h_n).$$

The loss is differentiable at the evaluation point, and the chosen activation is differentiable along the chain (for ReLU we exclude zero preactivation from the analytical proof). All weights and biases are held fixed when differentiating with respect to the input $h_0$.

The sigmoid and ReLU are

$$\sigma(z)=\frac{1}{1+e^{-z}},\qquad \operatorname{ReLU}(z)=\max(0,z).$$

For tanh, $\tanh(z)=(e^z-e^{-z})/(e^z+e^{-z})$.

Define the signed backpropagation gradient $g_l=\partial L/\partial h_l$. When $g_n\ne0$, gradient retention is

$$R_n=\frac{|g_0|}{|g_n|}.$$

For a family of deeper networks, exponential decay means a bound $R_n\le C\rho^n$ with constants $C>0,\;0<\rho<1$. A zero gradient caused by an exactly inactive ReLU is a different mechanism from a tiny nonzero real derivative. Float underflow is yet another mechanism.

梯度消失意味着反向传播信号随传播距离迅速减小。真实数学导数可能仍然非零，但浮点表示可能已经为零。这里将最终梯度归一化，避免把损失层本身的梯度大小误认为网络传播效应。

### 1.2 Vector neural network / 向量神经网络

Use column vectors in mathematical derivations:

$$z_l=W_lh_{l-1}+b_l,\quad h_l=\phi(z_l),\quad D_l=\operatorname{diag}(\phi'(z_{l,1}),\ldots,\phi'(z_{l,d_l})).$$

The Jacobian is $J_l=D_l W_l$ of shape $d_l\times d_{l-1}$. For column gradients, $g_{l-1}=J_l^Tg_l=W_l^TD_l g_l$. Define

$$R_n(q)=\frac{\|J_1^T J_2^T\cdots J_n^Tq\|_2}{\|q\|_2}.$$

The random experiment uses a unit probe $q$, equivalent to choosing $L=q^Th_n$. It measures one directional vector-Jacobian product, not the full singular-value spectrum or the worst-case operator norm.

## 2. Symbol Explanation / 数学符号

| Symbol | English meaning | 中文含义 |
|---|---|---|
| $n$ | Number of activation layers | 激活层数量 |
| $l$ | Layer index, 1 to n | 层索引 |
| $h_0,h_l$ | Input and layer l activation | 输入及第 l 层输出 |
| $z_l$ | Preactivation / logit | 激活前线性值 |
| $w_l,b_l$ | Scalar fixed weight and bias | 标量权重、偏置 |
| $\phi,\phi'$ | Activation and its derivative | 激活函数及导数 |
| $L,\ell$ | Scalar objective / terminal loss | 标量目标、终端损失 |
| $g_l$ | Derivative of L with respect to h_l | 反向传播梯度 |
| $\prod$ | Product across layers | 多层连乘 |
| $W_l,D_l,J_l$ | Weight matrix, activation derivative diagonal, layer Jacobian | 权重矩阵、导数对角阵、Jacobian |
| $q$ | Upstream probe with unit Euclidean norm | 单位上游梯度探针 |
| $\|\cdot\|_2$ | Euclidean norm (vector) / spectral norm (matrix) | 欧氏范数 / 谱范数 |
| $\rho$ | A contraction bound strictly below 1 | 小于 1 的收缩因子 |
| $R_n$ | Input-to-output gradient norm ratio | 梯度保持率 |
| $\eta$ | Learning rate | 学习率 |

## 3. Step-by-Step Derivation / 逐步数学推导

### 3.1 Derive the sigmoid derivative / Sigmoid 一阶导

Start by writing sigmoid as a negative power:

$$\sigma(z)=(1+e^{-z})^{-1}.$$

Apply the chain rule to the outer power and the inner exponential:

$$\begin{aligned}
\sigma'(z)&=-1(1+e^{-z})^{-2}\frac{d}{dz}(1+e^{-z})\\
&=-(1+e^{-z})^{-2}(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\frac{1}{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}\\
&=\sigma(z)\left[1-\frac{1}{1+e^{-z}}\right]\\
&=\sigma(z)(1-\sigma(z)).
\end{aligned}$$

第一步对外层倒数函数求导，第二步对内部指数函数求导；最后把分式拆成两个相乘项并用 Sigmoid 定义替换。

### 3.2 Local chain rule / 单层链式法则

$$\frac{\partial z_l}{\partial h_{l-1}}=w_l,\qquad
\frac{\partial h_l}{\partial z_l}=\phi'(z_l).$$

Consequently,

$$\begin{aligned}
g_{l-1}&=\frac{\partial L}{\partial h_l}\frac{\partial h_l}{\partial z_l}\frac{\partial z_l}{\partial h_{l-1}}\\
&=g_l\phi'(z_l)w_l.
\end{aligned}$$

Expand backward through three layers:

$$\begin{aligned}
g_2&=g_3 w_3\phi'(z_3),\\
g_1&=g_2 w_2\phi'(z_2)=g_3 w_3\phi'(z_3)w_2\phi'(z_2),\\
g_0&=g_1 w_1\phi'(z_1)=g_3\prod_{l=1}^{3}w_l\phi'(z_l).
\end{aligned}$$

By repeating the recursion,

$$\boxed{g_0=g_n\prod_{l=1}^{n}w_l\phi'(z_l)}.$$

这里乘积符号不是求和，它表示每向前一层传播梯度，都必须乘以该层的权重和激活导数。如果每项的绝对值都小于 1，连乘可能越来越小。

### 3.3 Parameter gradient / 权重及偏置梯度

$$\begin{aligned}
\frac{\partial L}{\partial z_l}&=g_l\phi'(z_l),\\
\frac{\partial L}{\partial w_l}&=\frac{\partial L}{\partial z_l}\frac{\partial z_l}{\partial w_l}
=g_l\phi'(z_l)h_{l-1},\\
\frac{\partial L}{\partial b_l}&=g_l\phi'(z_l).
\end{aligned}$$

The downstream gradient is $g_l=g_n\prod_{j=l+1}^{n}w_j\phi'(z_j)$. Thus the first-layer weight gradient contains nearly the entire downstream chain. A gradient descent update is

$$w_l^{\mathrm{new}}=w_l-\eta\frac{\partial L}{\partial w_l}.$$

A small input gradient alone is not a proof that every parameter gradient is tiny (the factor $h_{l-1}$ matters). The training study explicitly measures first-layer weight-gradient norm, not only the input derivative.

### 3.4 Correct construction of zero logits / 零 Logit 的严格构造

Choose the reference input $h_0^*=0$, all $w_l=1$, and fixed biases $b_1=0$, $b_l=-1/2$ for $l\ge2$. Then

$$z_1=0,\quad h_1=1/2,\quad z_2=1/2-1/2=0,\quad h_2=1/2.$$

Inductively $z_l=0$, $h_l=1/2$ at this reference point. Set $L=h_n$, so $g_n=1$. Since $\sigma'(0)=1/4$,

$$\boxed{g_0=(1/4)^n}.$$

**Important:** the biases are constructed at the reference input and then kept constant. If one recomputed $b_l=-w_l h_{l-1}$ for every perturbed input, the function would change and its derivative could instead be zero. In general setting every bias to zero does not keep sigmoid logits at zero.

### 3.5 Vector backpropagation / 向量与矩阵反向传播

From $dh_l=D_lW_l\,dh_{l-1}$ and $dL=g_l^Tdh_l$,

$$dL=g_l^TD_lW_l\,dh_{l-1}=(W_l^TD_lg_l)^Tdh_{l-1}.$$

Therefore,

$$\boxed{g_{l-1}=W_l^TD_lg_l,\quad \nabla_{W_l}L=(D_lg_l)h_{l-1}^T}.$$

The repository's NumPy code uses batch row vectors with transposed weight convention $Z=HW$. Its formulas are $dZ=G\odot\phi'(Z)$, $\nabla_W L=H^TdZ$, $G_{\mathrm{prev}}=dZ W^T$. Check shapes: $(d_{\rm in}\times B)(B\times d_{\rm out})=d_{\rm in}\times d_{\rm out}$. This is the same mathematics under consistent transposition.

### 3.6 Stable log-space formulation / 对数形式

When every local factor is nonzero,

$$\log|g_0|=\log|g_n|+\sum_{l=1}^n\log|w_l\phi'(z_l)|.$$

For centered unit-weight sigmoid, $\log_{10}|g_0|=-n\log_{10}4\approx-0.60206n$. This predicts a straight line on a semilog graph. Log-space accumulation avoids representing a tiny product immediately but cannot restore parameter updates below machine precision. Handle zero factors separately because $\log 0$ is not finite.

The derivative can be evaluated as $\exp[-\operatorname{softplus}(-z)-\operatorname{softplus}(z)]$, since $\sigma(z)\sigma(-z)=\sigma(z)(1-\sigma(z))$. This avoids subtracting a rounded sigmoid from 1, although the final exponent can still underflow.

## 4. Intermediate Calculations / 中间计算

At $z=0$,

$$\sigma(0)=\frac1{1+e^0}=\frac12,\quad \sigma'(0)=\frac12(1-\frac12)=\frac14.$$

From $g_n=1$, every backward step multiplies by 0.25. For depth 5:

$$1\to0.25\to0.0625\to0.015625\to0.00390625\to0.0009765625.$$

| Depth | Exact expression | Numerical value (float64) | Active unit-weight ReLU |
|---:|---:|---:|---:|
| 1 | $4^{-1}$ | 0.25 | 1 |
| 5 | $4^{-5}=1/1024$ | 0.0009765625 | 1 |
| 10 | $4^{-10}$ | $9.5367431641\times10^{-7}$ | 1 |
| 20 | $4^{-20}$ | $9.0949470177\times10^{-13}$ | 1 |
| 50 | $4^{-50}$ | $7.8886090522\times10^{-31}$ | 1 |
| 100 | $4^{-100}$ | $6.2230152779\times10^{-61}$ | 1 |

At depth 20, a downstream gradient of 1 becomes approximately $9.09\times10^{-13}$. This is a suppression factor of $4^{20}\approx1.10\times10^{12}$.

For a nonzero derivative, the first integer depth at which the gradient is at most $\epsilon$ satisfies

$$4^{-n}\le\epsilon\quad\Longleftrightarrow\quad n\ge\frac{\ln(1/\epsilon)}{\ln4}.$$

For $\epsilon=10^{-6}$, take $n=\lceil9.9658\rceil=10$. This is a chosen diagnostic threshold, not a universal training-failure criterion.

## 5. Mathematical Proof / 数学证明

**Proposition 1 (maximum sigmoid slope).** For every finite real z,

$$0<\sigma'(z)\le\frac14.$$

*Proof.* Set $p=\sigma(z)\in(0,1)$. Complete the square:

$$p(1-p)=p-p^2=\frac14-(p-\tfrac12)^2\le\frac14.$$

Because both $p$ and $1-p$ are positive, the derivative is strictly positive over finite reals. Equality holds iff $p=1/2$, equivalently $z=0$. This does not imply positivity in floating-point arithmetic. QED.

**Proposition 2 (scalar sufficient contraction).** Suppose $|w_l|\le M<4$ for all layers of a sigmoid chain. Then

$$|g_0|\le |g_n|\prod_{l=1}^n\frac{|w_l|}{4}\le |g_n|(M/4)^n.$$

*Proof.* Take absolute values of the chain product and use Proposition 1 factor by factor. If $g_n\ne0$, the normalized ratio is at most $(M/4)^n\to0$. For the unnormalized gradient to converge to zero across depth, also assume $|g_n|$ is uniformly bounded, or otherwise control its growth. QED.

The condition $M<4$ is sufficient, not necessary. If $w=4,z=0$, the local factor is 1; if $w=5,z=0$, it is 1.25 and the local gradient grows as $1.25^n$. Both can be constructed with fixed biases at the reference point. Large weights do not necessarily cause explosion because the logits might instead saturate. For negative weights the sign may alternate; the contraction bound uses absolute values.

**Proposition 3 (vector sufficient contraction).** Let $a_l=\max_i|\phi'(z_{l,i})|$. Since $\|D_l\|_2=a_l$,

$$\begin{aligned}
\|g_{l-1}\|_2&=\|W_l^TD_lg_l\|_2\\
&\le\|W_l^T\|_2\|D_l\|_2\|g_l\|_2\\
&=\|W_l\|_2 a_l\|g_l\|_2.
\end{aligned}$$

Iterate:

$$\boxed{\|g_0\|_2\le\|g_n\|_2\prod_{l=1}^n a_l\|W_l\|_2}.$$

If $a_l\|W_l\|_2\le\rho<1$ uniformly, then $\|g_0\|_2/\|g_n\|_2\le\rho^n$. QED.

This is an upper bound; its failure does not prove gradient explosion. Directional alignment and singular vectors matter. For sigmoid, $a_l\le1/4$; for differentiable ReLU points, $a_l\le1$. For a square width-d Gaussian matrix, entry scale $1/\sqrt d$ is NOT the same as spectral norm 1.

**Proposition 4 (active and inactive ReLU).** For $z>0$, differentiating $z$ gives 1; for $z<0$, differentiating zero gives 0. If all $w_l=1,z_l>0$ and $g_n=1$, then $g_0=1$. Conversely, a negative preactivation anywhere on this scalar path makes $g_0=0$. At $z=0$, ReLU is not classically differentiable; the implementation selects zero as PyTorch does. QED.

**Connection to residual networks.** For $h_{l+1}=h_l+F_l(h_l)$, $J=I+J_{F_l}$. The identity route can aid propagation. If $\|J_{F_l}\|_2\le a_l<1$, the triangle inequality gives $\|(I+J_{F_l})v\|\ge(1-a_l)\|v\|$. However, a product of many such factors can still decay or grow. Residual connections do not mathematically guarantee perfectly preserved gradients.

## 6. Worked Numerical Examples / 经典数值例题

### Example 1 — Three-layer sigmoid neural network / 三层标量网络

Set $h_0=0,w=(1,1,1),b=(0,-0.5,-0.5),L=h_3$.

**Forward:** $z_1=0,h_1=.5;\ z_2=.5-.5=0,h_2=.5;\ z_3=.5-.5=0,h_3=.5$.

**Backward:**

$$g_3=1,\quad g_2=1(1)(.25)=.25,\quad g_1=.25(1)(.25)=.0625,\quad g_0=.0625(1)(.25)=.015625.$$

For layer two, $\partial L/\partial w_2=g_2(.25)h_1=.25(.25)(.5)=.03125$. At $\eta=.1$, $w_2^{new}=1-.003125=.996875$. For layer one, the chosen reference $h_0=0$ makes its weight gradient zero even though $g_0$ is nonzero. Its bias gradient is $.0625(.25)=.015625$. This illustrates why the input and weight gradients must not be conflated.

### Example 2 — Saturation versus weight scale / 饱和与权重

Take $z=4$. Then $e^{-4}\approx.01831564$,

$$p=\frac1{1.01831564}\approx.98201379,\quad p(1-p)\approx .01766271.$$

With $w=1$, a five-layer chain held at this reference logit has $g_0=(.01766271)^5\approx1.72\times10^{-9}$. Compare centered $4^{-5}=9.765625\times10^{-4}$. To keep $z=4$ with $h_0=0$, choose $b_1=4$ and $b_{l\ge2}=4-\sigma(4)$.

With $w=4,z=0$, $w\sigma'(0)=4(.25)=1$; with $w=5,z=0$, it equals 1.25, giving $1.25^{20}\approx86.736$. The logits are kept at zero by fixed reference biases $b_{l\ge2}=-w/2$. Thus saturation and weights jointly determine gradient behavior.

### Example 3 — Matrix neural network and BCE / 矩阵网络与交叉熵

Use column vectors and a one-layer sigmoid with

$$h_0=\begin{bmatrix}1\\2\end{bmatrix},\quad
W=\begin{bmatrix}1&0\\0&2\end{bmatrix},\quad b=\begin{bmatrix}-1\\-4\end{bmatrix}.$$

Then $z=Wh_0+b=[0,0]^T$, $h=[.5,.5]^T$, $D=.25I$. Define a linear readout $s=v^Th$ with $v=[1,-1]^T$. Binary label $y=1$, so $s=0$, predicted probability $p=.5$, BCE $L=-\ln(.5)=.693147$. Using $dL/ds=p-y=-.5$,

$$g_h=v(p-y)=\begin{bmatrix}-.5\\.5\end{bmatrix},\quad
\delta=Dg_h=\begin{bmatrix}-.125\\.125\end{bmatrix}.$$

Multiply explicitly:

$$g_0=W^T\delta=
\begin{bmatrix}1&0\\0&2\end{bmatrix}
\begin{bmatrix}-.125\\.125\end{bmatrix}
=\begin{bmatrix}-.125\\.25\end{bmatrix}.$$

$$\nabla_W L=\delta h_0^T
=\begin{bmatrix}-.125\\ .125\end{bmatrix}\begin{bmatrix}1&2\end{bmatrix}
=\begin{bmatrix}-.125&-.25\\.125&.25\end{bmatrix}.$$

The ratio is $\|g_0\|/\|g_h\|=\sqrt{.015625+.0625}/\sqrt{.25+.25}=\sqrt{.15625}\approx.3953$. The bound is $.25\|W\|_2=.5$, so the measured ratio satisfies the theorem. With learning rate .1, $W_{\rm new}=W-.1\nabla_W L=\left[\begin{smallmatrix}1.0125&.025\\-.0125&1.975\end{smallmatrix}\right]$.

## 7. NumPy Implementation / NumPy 实现

See [experiment.py](experiment.py) and [test_experiment.py](test_experiment.py). A minimal version of the given result is:

~~~python
import numpy as np
for n in (1, 5, 10, 20, 50, 100):
    g = np.prod(np.full(n, .25, dtype=np.float64))
    print(n, g, .25**n)
~~~

The complete implementation actually executes forward layers and constructs **fixed** biases. It uses the numerically stable derivative even for saturated sigmoid, simulates float32 and float64 products, and implements manual vector backpropagation for a batch.

| Mathematics | Code |
|---|---|
| $h_l=\phi(z_l)$ | activate(z, kind) |
| $\phi'(z_l)$ | derivative(z, h, kind) |
| $w_l\phi'(z_l)$ | local.append(weight * derivative(...)) |
| $\prod_l w_l\phi'(z_l)$ | np.prod(local, dtype=dtype) |
| $dZ=G\odot\phi'(Z)$ | dz = g * derivative(...) |
| $\nabla_WL=H^TdZ$ | hs[l].T @ dz |
| $G_{\rm prev}=dZW^T$ | dz @ weights[l].T |
| stable hard-label BCE | mean(logaddexp(0, (1-2*y)*logits)) |

### Reproduction / 复现

From this experiment directory:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python verify_torch.py
python -m unittest -v test_experiment.py
~~~

Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu were used. CPU, no dataset download. Run with OPENBLAS_NUM_THREADS=1 for the experimental setting. Package versions in requirements are minimums, not a locked environment, so tiny numerical differences are possible. All raw data are generated from deterministic seeds and stored under results/.

## 8. PyTorch Verification / 自动微分验证

[verify_torch.py](verify_torch.py) independently creates fixed scalar reference biases, computes a genuine differentiable forward pass, and requests $\partial L/\partial h_0$ using torch.autograd.grad. It does not feed the manually calculated derivative into autograd.

~~~python
x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
h = x
for l in range(20):
    h = torch.sigmoid(h + (0. if l == 0 else -0.5))
g, = torch.autograd.grad(h, x)
# Expected 9.094947017729282e-13
~~~

For vectors, use independently differentiated $L=(h_n\odot q).sum()$ and compare the input and every layer's weight gradient. For training, use binary_cross_entropy_with_logits and compare the loss, input, hidden parameters, and readout gradients. The relative discrepancy for vectors is

$$E(a,b)=\frac{\|a-b\|_2}{\max(\|a\|_2,\|b\|_2)},$$

where $E=0$ if both norms are zero. Relative error is important here because a large absolute tolerance would incorrectly accept zero as a correct sigmoid gradient of $10^{-30}$.

| Executed check | Configurations | Maximum error | Status |
|---|---:|---:|---|
| Scalar derivative | 42 | $6.0180\times10^{-14}$ relative | PASS |
| Vector probe input & all layer weights | 60 | $9.9020\times10^{-15}$ relative | PASS |
| BCE input & parameter gradients | 12 | $1.2559\times10^{-14}$ relative | PASS |
| BCE values (same 12 cases) | 12 | $1.1102\times10^{-16}$ absolute | PASS |

All 114 distinct configurations satisfy the preselected tolerances (scalar 1e-10, vector and BCE gradient 1e-8, BCE loss 1e-12). Nine unit tests also passed, including centered differences for input- and parameter-direction derivatives, sign, inactive ReLU, precision underflow, BCE stability and training determinism.

Centered differences approximate $(f(x+\epsilon d)-f(x-\epsilon d))/(2\epsilon)$ and compare with $\nabla f(x)^Td$. The test uses depth 3 and $\epsilon=10^{-5}$, avoiding unreliable finite-difference cancellation at extreme depth. Autograd is used for very small gradients.

## 9. Experimental Analysis / 实验分析与研究方法

### 9.1 Methodology / 方法论

**A — Deterministic scalar experiment (42 conditions).** Seven cases: centered sigmoid (w=1,z=0), saturated sigmoid (w=1,z=4), critical sigmoid (w=4,z=0), expanding sigmoid (w=5,z=0), centered tanh (w=1,z=0), active ReLU (w=1,z=1), inactive ReLU (w=1,z=-1). Six depths: 1,5,10,20,50,100. For each, construct $b_l=z^*-w_lh_{l-1}^*$ once, forward propagate, compute the local derivatives, multiply them in float32 and float64, and compare against float64 theoretical values. This isolates each mechanism. Tanh's derivative is $1-\tanh^2(z)$, hence 1 at z=0. Use zero derivative convention at ReLU's kink; the controlled cases avoid it.

**B — Random gradient propagation (900 probes).** Width 32 for every layer and input/output; depths 1,5,10,20,50,100; seeds 0–29. Each seed generates a standard normal input, a normalized independent Gaussian readout q, and a shared sequence of Gaussian matrices $A_l$ with independent $N(0,1)$ entries. Set $W_l=cA_l/\sqrt{32}$ (row-vector convention), $b_l=0$. Xavier-normal scaling for equal fan-in/out is $c=1$; He-normal scaling is $c=\sqrt{2}$. Compare sigmoid/Xavier, sigmoid/He, tanh/Xavier, ReLU/Xavier, ReLU/He. The same seed shares input, probe and raw weight samples across conditions and depths, so paired differences reduce random variation. Each depth is a prefix of the same base sequence. Measure $\|g_0\|_2$, with $\|g_n\|_2=1$. Report median, 25th and 75th percentiles (IQR) and exact numerical zero fraction across seeds, not a confidence interval. The experiment is 5 × 6 × 30 = 900 observations, not 900 independent seeds. Quantiles use NumPy's default linear interpolation.

**C — Training pilot (30 runs).** Generate a 16-dimensional Gaussian input dataset of exactly 192 examples per seed. Draw a unit teacher vector and define hard labels $y_i=\mathbf1[x_i^Tv>0]$; first 128 are training, remaining 64 test. Five seeds (0–4), depths 5 and 20, three activation/initialization bundles (sigmoid/Xavier, tanh/Xavier, ReLU/He), width 16, scalar linear readout; hidden biases fixed at zero, output bias trained. Reuse dataset and readout for each paired seed, and initialize hidden weights from a common random stream. Full-batch gradient descent with learning rate .1 and 150 updates; no momentum, regularization, normalization, dropout, or test-based model selection. Mean BCE is computed directly in logit space:

$$J=\frac1B\sum_i \log(1+\exp[(1-2y_i)s_i]),\qquad
\frac{\partial J}{\partial s_i}=\frac{\sigma(s_i)-y_i}{B}.$$

For each step, compute activations, BCE readout delta, manual matrix gradients for all weights, then simultaneously update using those pre-update gradients. Measure train BCE, held-out BCE and accuracy, first hidden weight gradient Frobenius norm, and output weight gradient Frobenius norm at updates 0,10,50,150. This is a task-specific training comparison (activation/initialization bundles), not an exhaustive factorial optimization experiment.

**D — Independent numerical checks.** The 114 autograd configurations and nine unit tests described above check implementations rather than add statistical replicates. No hyperparameters were tuned on the test set.

### 9.2 Scalar outcomes / 确定性结果

All 42 float64 products agree with theoretical values. At depth 100, centered sigmoid remains $6.223015277861142\times10^{-61}$ in float64 while recorded float32 is exactly zero. Float32's smallest positive subnormal is $2^{-149}$; $4^{-75}=2^{-150}$ is halfway between zero and that smallest subnormal and rounds to zero under round-to-nearest ties-to-even with gradual underflow. Some hardware may flush subnormals to zero earlier. This is separate from mathematical attenuation, which occurs even using exact arithmetic.

Compare 20 centered sigmoid layers (factor 0.25) to an active ReLU chain (factor 1), but note the inactive case is exactly zero and sigmoid with critical or expanding weights can preserve or amplify locally.

### 9.3 Random-width results / 随机多神经元网络

Measured medians, 30 paired seeds per depth/condition:

| Activation / scaling | Depth 20 median | Depth 50 median |
|---|---:|---:|
| Sigmoid / Xavier | 1.9446e-13 | 1.3575e-32 |
| Sigmoid / He | 6.7879e-11 | 3.2128e-26 |
| Tanh / Xavier | 0.14286 | 0.03811 |
| ReLU / Xavier | 5.4843e-4 | 2.2886e-9 |
| ReLU / He | 0.56159 | 0.07679 |

At depth 20, IQRs for Xavier sigmoid and He ReLU were [1.27e-13, 2.94e-13] and [0.239, 0.753], respectively. The plotted bands give the IQR, not error bars for a population estimate. Neither He ReLU nor tanh necessarily keeps the median norm at exactly 1. Raw values and zero fractions are available in [random_summary.csv](results/random_summary.csv).

Interpretation: random ReLU gates remove directions. Raising the variance scale from $1/d$ to $2/d$ addresses the approximate second-moment loss from half the gates being active in a symmetric initialization model. Under heuristic independence and symmetric preactivations, $E[\operatorname{ReLU}(z)^2]=E[z^2]/2$, so scale 2 offsets the factor 1/2 in expectation. This heuristic is not a proof of dynamical isometry; correlations, finite width, singular-value spread and depth still matter. The tested He-ReLU median declines with depth.

### 9.4 Training outcomes / 实际优化结果

Medians of 5 seeded runs at each configuration:

| Activation / scaling | Depth | First weight gradient at step 0 | Train BCE before → after 150 updates | Held-out accuracy after |
|---|---:|---:|---:|---:|
| Sigmoid / Xavier | 5 | 2.65e-4 | 0.7225 → 0.6888 | 50.0% |
| Sigmoid / Xavier | 20 | 4.31e-14 | 0.7233 → 0.6887 | 50.0% |
| Tanh / Xavier | 5 | 0.1575 | 0.7166 → 0.0112 | 93.75% |
| Tanh / Xavier | 20 | 0.0362 | 0.6926 → 0.0108 | 87.50% |
| ReLU / He | 5 | 0.1059 | 0.7426 → 0.0577 | 73.44% |
| ReLU / He | 20 | 0.0373 | 0.6944 → 0.5455 | 57.81% |

The sigmoid depth-20 run has very small early-layer gradients while its output-weight gradient median at initialization is 0.2823. This supports the mechanism that later layers can initially receive appreciable updates even as earlier layers barely learn. Tanh learns best under this deliberately simple smooth classification task and fixed optimizer budget; this does not establish universal superiority. He-ReLU at depth 20 still learns less effectively than at depth 5, despite improved gradient retention in the initialization probe experiment. Gradient magnitude is not the only determinant of trainability.

训练结果的重要结论：Sigmoid 深层网络的前层梯度几乎为零，而输出层初始梯度仍较大，说明梯度衰减会使较浅层难以调整参数。Tanh 在当前合成任务中表现较佳；深层 He-ReLU 仍有优化困难。不能据此断言某一激活函数在所有任务中最好。

### 9.5 Related work / 相关文献

- Glorot, X., & Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). AISTATS, PMLR 9:249–256. Investigates activation saturation and gradient propagation and motivates variance-aware initialization.
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852). ICCV. Motivates initialization adapted to rectifier nonlinearities.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR. Demonstrates the effectiveness of residual architectures for training deeper networks.

These papers provide the scientific context; this project does not reproduce their complete experiments or compare ImageNet results.

## 10. Research Limitations / 研究局限与未来方向

1. The zero-logit sigmoid chain is a local, deliberately constructed path. Exact equality $4^{-n}$ does not describe arbitrary networks, biases, inputs or trained weights.
2. A single random unit probe captures one propagated direction. It cannot measure the whole Jacobian spectrum, all singular directions, or worst-case gradient propagation. Compute full SVD for small width; for larger models, estimate dominant singular values using JVP/VJP power iterations and report effective rank.
3. Spectral-norm product bounds are sufficient and may be loose because different layers' singular vectors need not align. ReLU gates induce rank loss; even a norm-preserving direction does not imply all directions are preserved.
4. The random gradient experiment uses only one width and 30 seeds; the training pilot uses width 16, 5 seeds and a simple teacher. IQR is descriptive, no significance testing or broad generalization is claimed. Larger seed counts and paired bootstrap intervals would improve precision.
5. Training bundles combine activation and initialization. To isolate their separate causal effects during training, use a full factorial grid (activation × initialization × depth × width), predefine comparisons, share paired seeds and test under multiple learning rates. Report convergence distributions and failed runs rather than only best accuracy.
6. CPU float64 verification does not establish FP16/BF16/GPU behavior. Extend the precision study to mixed precision and compare loss scaling, rounding, subnormal handling and underflow frequency.
7. A synthetic binary task is not MNIST, Fashion-MNIST or an actual Transformer. No real dataset or large-scale model was trained here.
8. Gradient norm is not equivalent to optimization quality, predictive uncertainty or generalization. Future work can jointly measure layer Jacobian spectra, Hessian-vector products, gradient covariance and learning dynamics.

**Next-step experiment / 下一步研究建议:** On a fixed public dataset, compare plain MLPs and residual MLPs with matched widths and multiple seeds. Extend to a small Transformer with pre-norm vs post-norm, GELU vs SwiGLU where parameter budgets are accounted for, and measure per-layer gradient norm, singular-value estimates, Hessian spectral diagnostics, training loss and calibration. These are proposed studies, not completed results.

**Research acceptance criterion / 科研验收:** Reproduce the 42 scalar configurations, 900 random probes, 30 training runs, nine unit tests, and 114 independent autograd configurations; personally re-derive the chain rule and both scalar and matrix contraction proofs; explain why unit-weight active ReLU is a special case and why a zero float32 result is not proof of zero real derivative.
