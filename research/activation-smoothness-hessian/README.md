# Activation Smoothness and Hessian Spectral Dynamics in Neural Network Optimization
# 激活函数光滑性与神经网络优化中的 Hessian 谱动力学研究

**Research 2 · Reproducible mathematical and empirical research study / 可复现数学与实验研究**

**Scope / 范围:** Controlled small-network experiments, not a claim of new state-of-the-art performance or Transformer-scale validation. / 小型神经网络受控实验，不声称达到最先进性能，也未完成 Transformer 规模验证。

**Keywords / 关键词:** activation smoothness, Hessian, eigenvalues, generalized Gauss–Newton, learning-rate stability, Taylor approximation.

## 1. Abstract / 研究摘要

We investigate how activation derivatives influence the exact parameter Hessian, and whether its spectral behavior explains the stability of full-batch gradient descent. The Hessian is decomposed into a positive-semidefinite generalized Gauss–Newton term and a residual-weighted network-curvature term. We prove a local quadratic stability criterion and a second-order Taylor error bound under a Lipschitz Hessian; we show why neither smooth activations nor the instantaneous largest Hessian eigenvalue alone guarantees descent in a nonlinear, nonconvex network.

本研究探讨激活函数的导数如何影响损失函数的精确 Hessian，以及 Hessian 特征值谱能否解释全批量梯度下降的稳定性。我们推导 Hessian 的广义 Gauss–Newton 项与模型残差曲率项，证明局部二次模型的稳定条件及 Hessian 利普希茨条件下的泰勒余项界，并解释为什么激活函数光滑性或当前最大特征值均不能单独保证非线性非凸网络下降。

Experiments on synthetic two moons and binary handwritten digits (3 versus 8) compare six activation configurations, five initialization seeds and five learning-rate regimes (300 total runs, 80 updates each). All runs reached step 80 without the specified failure condition; finite-difference gradient and Hessian-vector checks agreed with the analytic implementation to better than $2\times10^{-11}$ absolute error. For two moons, 18 of 30 fixed-rate-4 runs had a loss increase; for digits, 5 of 30 did. Smooth Softplus with $\beta=1$ had larger mean initial maximum eigenvalues than ReLU on both tasks; a smooth activation is not synonymous with a flat loss landscape.

实验使用双月数据和手写数字 3/8 二分类，比较六种激活配置、五个初始化种子、五种学习率策略（300 次运行，每次 80 步）。所有运行均完成；解析梯度与 Hessian 向量积通过有限差分验证，绝对误差小于 $2\times10^{-11}$。双月数据中固定学习率 4 时 30 次运行有 18 次出现损失增加，数字数据中为 5 次。Softplus($\beta=1$) 初始平均最大特征值在两组数据上均高于 ReLU。光滑不等于平坦。

## 2. Introduction / 研究背景与问题

The optimization behavior of a neural network depends on the interaction between its parameterization, activation functions, loss, data and step size. Activation derivatives propagate into both gradient and curvature. ReLU is piecewise linear but the network is not jointly linear in all parameters, so ReLU does **not** imply that the parameter Hessian is zero.

神经网络优化由参数化形式、激活函数、损失函数、数据与学习率共同决定。ReLU 虽分段线性，但网络关于所有参数不是联合线性的，因此参数 Hessian 不一定为零。

**Research questions / 研究问题**

- RQ1: What is the mathematical connection between first/second activation derivatives and the Hessian spectrum? 激活函数一、二阶导数如何进入 Hessian 谱？
- RQ2: Does greater activation smoothness imply smaller curvature or better stability? 更光滑是否意味着曲率更小、训练更稳定？
- RQ3: Does initializing learning rate using the maximum Hessian eigenvalue explain subsequent loss oscillations? 根据初始最大特征值设定学习率能否解释后续振荡？
- RQ4: How do Softplus sharpness and perturbations of fixed norm affect local Hessian variation? Softplus 锐度和固定范数扰动如何影响 Hessian 变化？

Working hypotheses: smooth activations permit continuous Hessians in this architecture; high Softplus sharpness can increase local curvature sensitivity; the local quadratic threshold is informative but not sufficient to predict every nonlinear update. These are tested rather than presumed universally true.

## 3. Related Work / 相关论文与研究方法

Glorot, Bordes and Bengio [1] studied rectifying activations; Hendrycks and Gimpel [2] proposed GELU, whose Gaussian CDF yields smooth gating. Sagun et al. [3] analyzed neural-network Hessian spectra, motivating inspection beyond a single scalar. Cohen et al. [4] reported full-batch training near the edge of stability in their experiments. Pearlmutter [5] provides an efficient exact Hessian-vector product approach; Schraudolph [6] explains generalized curvature products. Instead of claiming to reproduce their large-network results, our study uses exact small-matrix eigenvalues and a Softplus sharpness ablation.

既有研究分别讨论整流激活、GELU、神经网络 Hessian 谱和稳定性边缘。Hessian 向量积及广义 Gauss–Newton 方法为规模化研究提供工具。本文通过小模型精确特征值分解和 Softplus 锐度消融隔离数学机制，不声称复现上述论文的大规模结果。

## 4. Mathematical Foundation / 完整数学推导

### 4.1 Definitions and notation / 数学定义与符号

Let the augmented input $x_i\in\mathbb{R}^{d}$ include a constant 1 for hidden bias. With $m$ hidden units define

$$
z_{ij}=w_j^T x_i,\qquad h_{ij}=\phi(z_{ij}),\qquad
f_i=\sum_{j=1}^m a_jh_{ij}+c.
$$

$$
L(\theta)=\frac{1}{n}\sum_{i=1}^n
\left[\log(1+e^{f_i})-y_i f_i\right],\qquad
\theta=(w_1,\ldots,w_m,a_1,\ldots,a_m,c).
$$

| Symbol | Definition / 含义 |
|---|---|
| $n,d,m,P$ | sample count, augmented dimension, hidden width, parameter count $P=m(d+1)+1$ / 样本数、增广输入维度、隐藏宽度、参数数 |
| $w_j,a_j,c$ | hidden weight including bias, output weight, output bias / 隐层权重、输出权重、偏置 |
| $f_i,p_i$ | scalar logit and sigmoid probability $p_i=1/(1+e^{-f_i})$ / logit 与预测概率 |
| $y_i,r_i$ | binary label and residual $r_i=p_i-y_i$ / 标签、残差 |
| $J_i$ | row Jacobian $\nabla f_i^T\in\mathbb{R}^{1\times P}$ / logit 雅可比 |
| $g,H$ | gradient $\nabla L$ and symmetric Hessian $\nabla^2 L$ / 梯度与 Hessian |
| $\lambda_{\max},\lambda_{\min}$ | extreme algebraic eigenvalues / 最大、最小代数特征值 |
| $\eta,\beta$ | learning rate, Softplus sharpness / 学习率、Softplus 锐度 |
| $s,M$ | parameter displacement, local Hessian Lipschitz bound / 参数位移、Hessian 局部利普希茨常数 |

### 4.2 Activation derivatives / 激活函数求导

**ReLU.** For $z\ne0$, $\phi(z)=\max(0,z)$, $\phi'(z)=\mathbf{1}_{z>0}$ and $\phi''(z)=0$. At zero the ordinary first derivative is undefined; implementations may choose a subgradient convention. An ordinary Hessian is only reported where it exists; our code uses the inactive branch at an exact zero.

**Tanh.** Set $q=e^{2z}$. Then $\tanh z=(q-1)/(q+1)$, and

$$
\begin{aligned}
\phi'(z)&=\frac{2q(q+1)-2q(q-1)}{(q+1)^2}
=\frac{4q}{(q+1)^2}=1-\tanh^2 z,\\
\phi''(z)&=-2\tanh z(1-\tanh^2 z).
\end{aligned}
$$

**Softplus.** Let $\beta>0$ and $u=\sigma(\beta z)$, where $\sigma$ is sigmoid.

$$
\begin{aligned}
\phi_\beta(z)&=\frac{\log(1+e^{\beta z})}{\beta},\\
\phi_\beta'(z)&=\frac{e^{\beta z}}{1+e^{\beta z}}=u,\\
\phi_\beta''(z)&=\beta u(1-u),\\
\phi_\beta'''(z)&=\beta^2 u(1-u)(1-2u).
\end{aligned}
$$

Since $u(1-u)=1/4-(u-1/2)^2$, $0\le\phi_\beta''(z)\le\beta/4$ with equality at zero. Also $|\phi_\beta'''(z)|\le\beta^2/4$. For fixed finite $\beta$ the function is smooth, yet increasing $\beta$ increases its maximum second derivative; its derivatives need not be uniformly bounded as $\beta\to\infty$. In fact $0\le\phi_\beta(z)-\max(0,z)\le\log(2)/\beta$.

**Exact GELU.** Write $\Phi$ for the standard Gaussian CDF and $\varphi$ for its density, where $\Phi'=\varphi$ and $\varphi'=-z\varphi$.

$$
\begin{aligned}
\phi(z)&=z\Phi(z),\\
\phi'(z)&=\Phi(z)+z\varphi(z),\\
\phi''(z)&=\varphi(z)+\varphi(z)+z(-z\varphi(z))
=(2-z^2)\varphi(z).
\end{aligned}
$$

ReLU 在零点不可微；Tanh、Softplus 与精确 GELU 光滑。Softplus 的二阶导数上界为 $\beta/4$，因此“光滑”不等于“二阶导数小”。上述结果通过链式法则、商法则和乘积法则逐步得到。

### 4.3 Loss Hessian: step-by-step derivation / 损失 Hessian 的逐步推导

For one observation write $\ell(f)=\log(1+e^f)-yf$.

$$
\frac{d\ell}{df}=\frac{e^f}{1+e^f}-y=p-y=r,\qquad
\frac{d^2\ell}{df^2}=p(1-p).
$$

Apply the multivariate chain rule to each parameter $\theta_k$:

$$
\frac{\partial\ell_i}{\partial\theta_k}=r_i\frac{\partial f_i}{\partial\theta_k}.
$$

Differentiate with respect to $\theta_l$ and use the product rule, retaining both terms:

$$
\begin{aligned}
\frac{\partial^2\ell_i}{\partial\theta_l\partial\theta_k}
&=\frac{\partial r_i}{\partial\theta_l}\frac{\partial f_i}{\partial\theta_k}
+r_i\frac{\partial^2 f_i}{\partial\theta_l\partial\theta_k}\\
&=p_i(1-p_i)\frac{\partial f_i}{\partial\theta_l}
\frac{\partial f_i}{\partial\theta_k}
+r_i\frac{\partial^2 f_i}{\partial\theta_l\partial\theta_k}.
\end{aligned}
$$

Collect the matrix entries and average:

$$
\boxed{H=G+R=\frac1n\sum_i p_i(1-p_i)J_i^T J_i+
\frac1n\sum_i r_i\nabla^2 f_i.}
$$

The first-order derivatives of the network itself are

$$
\nabla_{w_j}f_i=a_j\phi'(z_{ij})x_i,\qquad
\frac{\partial f_i}{\partial a_j}=\phi(z_{ij}),\qquad
\frac{\partial f_i}{\partial c}=1.
$$

The only potentially nonzero second derivative blocks are

$$
\begin{aligned}
\nabla^2_{w_jw_j}f_i&=a_j\phi''(z_{ij})x_ix_i^T,\\
\nabla^2_{w_ja_j}f_i&=\phi'(z_{ij})x_i,\\
\nabla^2_{a_jw_j}f_i&=\phi'(z_{ij})x_i^T.
\end{aligned}
$$

In particular the mixed $w_j,a_j$ block need not vanish for ReLU. For every $v\in\mathbb{R}^P$,

$$
v^TGv=\frac1n\sum_i p_i(1-p_i)(J_iv)^2\ge0.
$$

This proves $G$ is positive semidefinite. $R$ can be indefinite; it is weighted by signed residuals.

由损失的一阶导数 $r_i$ 出发，使用乘积法则可分解为 $G+R$。第一项为半正定的广义 Gauss–Newton 矩阵，第二项取决于残差与网络自身的二阶导数，可能非正定。ReLU 的混合偏导仍然存在，因此不能将参数 Hessian 误写为零矩阵。

### 4.4 Spectrum and perturbation stability / Hessian 谱与扰动

For a real symmetric Hessian, $H=Q\Lambda Q^T$ with orthonormal eigenvectors. The Rayleigh quotient gives

$$
\lambda_{\max}(H)=\max_{\|v\|_2=1}v^THv.
$$

Let $H_2=H_1+E$. Then for any unit vector $v$, $|v^TEv|\le\|E\|_2$. Taking the maximum over $v$ gives $\lambda_{\max}(H_2)\le\lambda_{\max}(H_1)+\|E\|_2$. Swapping $H_1,H_2$ proves

$$
|\lambda_{\max}(H_2)-\lambda_{\max}(H_1)|\le\|H_2-H_1\|_2.
$$

The same argument using minima works for the smallest eigenvalue. If $H$ is locally Lipschitz on a convex region containing the segment, then

$$
\|H(\theta+s)-H(\theta)\|_2\le M\|s\|_2,
$$

so extreme eigenvalues change by at most $M\|s\|_2$. Smooth Tanh, finite-$\beta$ Softplus and GELU networks with finite data have continuous third derivatives; on a compact convex parameter region their third derivative tensor is bounded. Integrating the derivative of the Hessian along the line establishes a finite local $M$. This is not a global uniform bound. ReLU lacks such a guarantee across activation boundaries.

特征值变化可由 Hessian 的谱范数变化控制。在有界凸区域，连续三阶导数可推出 Hessian 局部利普希茨连续，但不能直接推广到整个参数空间。ReLU 跨越激活边界时甚至可能不存在普通 Hessian。

### 4.5 Second-order Taylor remainder / 二阶泰勒余项证明

Define $q(t)=L(\theta+ts)$, $t\in[0,1]$. By chain rule,

$$
q'(t)=g(\theta+ts)^Ts,\qquad
q''(t)=s^TH(\theta+ts)s.
$$

Integrating twice,

$$
\begin{aligned}
L(\theta+s)&=L(\theta)+g^Ts+\int_0^1(1-t)s^TH(\theta+ts)s\,dt\\
&=L(\theta)+g^Ts+\frac12s^TH(\theta)s+R_2,\\
R_2&=\int_0^1(1-t)s^T[H(\theta+ts)-H(\theta)]s\,dt.
\end{aligned}
$$

Using Cauchy–Schwarz, the matrix norm bound and Lipschitz continuity:

$$
\begin{aligned}
|R_2|&\le\int_0^1(1-t)\|s\|_2^2 Mt\|s\|_2\,dt\\
&=M\|s\|_2^3\left(\frac12-\frac13\right)
=\boxed{\frac{M}{6}\|s\|_2^3}.
\end{aligned}
$$

For a gradient descent step $s=-\eta g$,

$$
\Delta L\le-\eta\|g\|_2^2+\frac{\eta^2}{2}g^THg+\frac{M\eta^3}{6}\|g\|_2^3.
$$

For $g\ne0$, a sufficient condition under the stated local assumptions is

$$
\frac{\eta\lambda_{\max}(H)}{2}+\frac{M\eta^2\|g\|_2}{6}<1.
$$

This is stronger than relying on the instantaneous quadratic term alone. A global smoothness bound on the gradient, if available, is a separate descent-lemma guarantee.

在 Hessian 局部利普希茨条件下，沿参数更新方向使用积分泰勒展开，计算 $\int_0^1 t(1-t)\,dt=1/6$，得到误差界。梯度下降是否真的下降还取决于高阶误差，而非仅依赖初始最大特征值。

### 4.6 Quadratic local stability / 二次模型稳定性的数学证明

For $L(\theta)=\tfrac12(\theta-\theta^*)^TH(\theta-\theta^*)$ with **constant positive-definite** $H$, set $e_k=\theta_k-\theta^*$ and $u_k=Q^Te_k$.

$$
\begin{aligned}
e_{k+1}&=e_k-\eta He_k=(I-\eta H)e_k,\\
u_{k+1}&=(I-\eta\Lambda)u_k,\\
u_{k+1,j}&=(1-\eta\lambda_j)u_{k,j}.
\end{aligned}
$$

Convergence from every initial point requires $|1-\eta\lambda_j|<1$ for every $j$. With $\lambda_j>0$, this is equivalent to $0<\eta\lambda_j<2$, hence

$$
\boxed{0<\eta<\frac{2}{\lambda_{\max}(H)}}.
$$

At equality, the largest eigenmode need not decay; for a negative eigenvalue, the corresponding multiplier exceeds one for all positive step sizes. For a nonquadratic neural network, $H$ changes with position, and the criterion is only a local frozen-Hessian diagnostic (or a linearization at a stationary point), not a universal stability theorem.

该定理严格适用于正定且固定的二次模型；非凸神经网络的 Hessian 可能存在负特征值，也会随训练更新。

### 4.7 Worked numerical examples / 经典数值计算例题

**Example A — Indefinite Hessian of a smooth binary classifier.** Use one input $x=1$, $f=a\tanh(w)$, label $y=1$, and $(w,a)=(0,1)$. Then $f=0$, $p=0.5$, $r=-0.5$, $\tanh(0)=0$, $\tanh'(0)=1$, $\tanh''(0)=0$.

$$
J=[1,0],\quad G=0.25\begin{bmatrix}1&0\\0&0\end{bmatrix},\quad
\nabla^2 f=\begin{bmatrix}0&1\\1&0\end{bmatrix}.
$$

$$
H=\begin{bmatrix}0.25&-0.5\\-0.5&0\end{bmatrix}.
$$

The characteristic equation is $\lambda^2-0.25\lambda-0.25=0$, so $\lambda=(0.25\pm\sqrt{1.0625})/2$, approximately $0.64039,-0.39039$. Thus even a smooth Tanh model has negative curvature. 光滑 Tanh 仍可产生不定 Hessian。

**Example B — Learning rates in a quadratic model.** Let $H=\mathrm{diag}(2,5)$ and $e_0=(1,1)^T$. The threshold is $2/5=0.4$. With $\eta=0.3$,

$$
e_1=(1-0.6,1-1.5)^T=(0.4,-0.5)^T;
\quad L_0=3.5,\quad L_1=0.16+0.625=0.785.
$$

With $\eta=0.5$, $e_1=(0,-1.5)^T$ and $L_1=5.625>3.5$. The second eigendirection grows in magnitude by factor 1.5 each step. 学习率越过二次模型阈值时，高曲率方向发生振荡放大。

**Example C — Softplus transition and GELU curvature.** At $z=0$, $u=0.5$, Softplus has $\phi'(0)=0.5$ and $\phi''(0)=\beta/4$; for $\beta=1,5,20$, these are $0.25,1.25,5$. GELU has $\phi''(0)=2/\sqrt{2\pi}\approx0.797885$. A smooth activation can have strong curvature near a gating boundary. 激活函数的平滑性与曲率大小是不同性质。

**Example D — Crossing a ReLU kink in binary cross-entropy.** Let $f=\max(0,w)$, $y=1$. For $w<0$, the loss is $\log 2$ so $L'=L''=0$. For $w>0$, $L'=\sigma(w)-1$, $L''=\sigma(w)(1-\sigma(w))$. As $w$ approaches zero from the two sides, the gradient tends to 0 and $-0.5$ respectively; the curvature tends to 0 and 0.25. Thus Hessian change divided by perturbation distance from $-\epsilon$ to $+\epsilon$ grows like $0.25/(2\epsilon)$. No finite Lipschitz-Hessian bound spans the kink. 注意此例在零点没有普通一阶导数或 Hessian。

**Example E — Taylor remainder for a scalar objective.** Let $L(\theta)=\theta^3$ near $\theta=2$, $s=0.1$. Then $g=12,H=12$:

$$
L(2+s)\approx8+12(0.1)+\frac12(12)(0.1)^2=9.26.
$$

The true value is $2.1^3=9.261$, so the absolute remainder is 0.001. Since $H(\theta)=6\theta$, $M=6$, the bound is $6(0.1)^3/6=0.001$ (exact here). 该例逐项验证二阶泰勒余项上界。

## 5. Methodology / 算法设计

1. Fit data preprocessing on training observations only, add bias input, initialize shared parameters for all activations with the same seed.
2. Compute logits, analytic gradient, full Hessian $H=G+R$, and symmetric eigenvalues with NumPy.
3. Run full-batch GD $\theta_{k+1}=\theta_k-\eta g_k$; monitor training loss at every step and the full spectrum at steps 0,10,...,80.
4. Compare fixed learning rates with rates scaled by the initial $\lambda_{\max}$, keeping those scaled rates fixed thereafter.
5. Measure Hessian change after a shared, unit-norm random displacement at initialization; vary Softplus $\beta$.
6. Verify the derivatives against central differences; provide optional independent PyTorch autograd verification.

先生成相同的初始参数，再使用精确 Hessian 进行特征值分解，逐步比较损失、负曲率、GGN、残差项、Taylor 预测误差及曲率扰动；固定或按初始曲率归一化学习率。未使用测试集调参。

**NumPy mapping / 公式与实现:**

```python
p = expit(f)
r = p - y
gradient = J.T @ r / n
G = J.T @ ((p * (1-p))[:,None] * J) / n
H = G + R
eigenvalues = np.linalg.eigvalsh(H)
```

Here $R$ is assembled using the explicit derivative blocks from §4.3. For future large models use HVP $Hv=\nabla_\theta(g^Tv)$ with constant $v$, then Lanczos for extremal eigenvalues; ordinary power iteration may select a large-magnitude negative mode rather than the largest algebraic eigenvalue.

## 6. Experimental Setup / 数据、超参数、随机种子

| Setting / 实验设置 | Value / 数值 |
|---|---|
| Synthetic dataset | two moons, 240 samples, noise 0.20, 180 train / 60 test |
| Real dataset | sklearn digits 3 vs 8, 357 samples, 267 train / 90 test |
| Features | moons 2; digits PCA 6 (train only); train-fit standardization |
| Split | stratified 75/25, random state 421, fixed across seeds |
| Model | one hidden layer, 6 units, scalar output; 25 / 49 parameters |
| Activations | ReLU, Tanh, exact GELU, Softplus $\beta=1,5,20$ |
| Initialization | hidden weights normal SD $1/\sqrt{d-1}$, hidden biases normal SD 0.1, output weights normal SD $1/\sqrt6$, output bias zero |
| Seeds | 11, 23, 37, 51, 71 (paired initializations) |
| Learning rates | fixed 1 or 4; $0.5/\lambda_{\max}(H_0)$, $1.5/\lambda_{\max}(H_0)$, $2.5/\lambda_{\max}(H_0)$ |
| Optimization | deterministic full-batch GD, 80 steps, float64 on CPU |
| Perturbation norms | $10^{-4},10^{-3},10^{-2},10^{-1}$; one unit direction per task/seed shared across activations |
| Failure | nonfinite loss/gradient or loss > $10^6$ |
| Metrics | BCE, test accuracy, Hessian spectrum extremes, negative eigenvalue fraction (threshold $-10^{-9}$), GGN max, residual spectral norm, $\eta\lambda_{\max}$, fraction of loss-increasing steps (tolerance $10^{-10}$), activation pre-sign changes, Taylor error |

All 300 settings are run; no model selection on the test set. Report means and sample SD across the five **initialization seeds**, not independent datasets or a population confidence interval. The largest Hessian eigenvalue observed at checkpoints is not necessarily its true maximum across all updates.

## 7. Results / 实际运行产生的实验结果

**Execution status:** 300/300 runs completed all 80 updates; 0 triggered failure. Four unit tests passed. All six activation gradient and HVP verification checks passed. PyTorch is not installed in the execution environment: the independent autograd script is supplied but its results are **not** claimed.

实际完成全部 300 次实验及 4 个单元测试；六种激活函数的解析梯度及 HVP 有限差分验证通过。当前环境未安装 PyTorch，因此仅提供可复算脚本，不声称已运行自动微分验证。

### 7.1 Fixed learning rate 4 / 固定学习率 4

Means of five runs; accuracy shown as mean ± sample SD in percentage points. Increase fraction is the share of 80 updates with rising training loss, averaged across seeds.

| Data | Activation | Initial max eigenvalue | Final BCE | Test accuracy (%) | Increase fraction (%) |
|---|---|---:|---:|---:|---:|
| moons | relu | 0.753 | 0.131 | 90.7 ± 7.9 | 19.8 |
| moons | tanh | 0.642 | 0.109 | 94.0 ± 1.5 | 5.5 |
| moons | gelu | 0.698 | 0.149 | 86.0 ± 8.9 | 10.5 |
| moons | softplus1 | 1.161 | 0.252 | 79.3 ± 2.5 | 2.0 |
| moons | softplus5 | 0.771 | 0.153 | 86.0 ± 11.8 | 10.5 |
| moons | softplus20 | 0.781 | 0.136 | 89.7 ± 8.3 | 16.5 |
| digits38 | relu | 0.654 | 0.013 | 99.1 ± 0.9 | 0.0 |
| digits38 | tanh | 0.503 | 0.015 | 97.8 ± 0.0 | 0.0 |
| digits38 | gelu | 0.607 | 0.012 | 98.9 ± 0.8 | 0.0 |
| digits38 | softplus1 | 1.146 | 0.020 | 98.4 ± 0.6 | 2.2 |
| digits38 | softplus5 | 0.689 | 0.013 | 98.9 ± 0.8 | 0.0 |
| digits38 | softplus20 | 0.681 | 0.013 | 98.9 ± 0.8 | 0.0 |

The initial curvature of Softplus-1 exceeds that of ReLU on both datasets, yet its average loss-increase fraction on moons is lower. This is clear evidence against treating smoothness, maximum curvature and actual loss oscillation as interchangeable. On digits most configurations exhibit no loss increases despite sampled values of $\eta\lambda_{\max}$ above two.

Softplus-1 初始曲率更大，但在双月数据上的损失增加比例反而更低。这说明光滑性、最大特征值与损失振荡不是同一指标。数字分类结果也表明，特征值阈值只能作为局部诊断。

### 7.2 Initial curvature-normalized learning rates / 以初始曲率归一化的学习率

| Data | Activation | Final BCE at ratio 0.5 | Final BCE at ratio 2.5 | Peak sampled ratio at 2.5 (mean) | Increase fraction at 2.5 (%) |
|---|---|---:|---:|---:|---:|
| moons | relu | 0.252 | 0.135 | 2.818 | 11.0 |
| moons | tanh | 0.293 | 0.107 | 2.700 | 13.2 |
| moons | gelu | 0.260 | 0.159 | 2.554 | 8.0 |
| moons | softplus1 | 0.294 | 0.275 | 2.500 | 0.5 |
| moons | softplus5 | 0.264 | 0.160 | 2.724 | 6.5 |
| moons | softplus20 | 0.255 | 0.132 | 2.794 | 7.0 |
| digits38 | relu | 0.029 | 0.013 | 2.500 | 0.0 |
| digits38 | tanh | 0.035 | 0.011 | 2.500 | 0.0 |
| digits38 | gelu | 0.028 | 0.012 | 2.500 | 0.0 |
| digits38 | softplus1 | 0.054 | 0.024 | 2.500 | 1.0 |
| digits38 | softplus5 | 0.031 | 0.014 | 2.500 | 0.0 |
| digits38 | softplus20 | 0.030 | 0.013 | 2.500 | 0.0 |

![Spectral dynamics and training loss](results/spectral_dynamics.svg)

The high initial ratio produced at least one nonmonotone step in 10/30 moons runs and 2/30 digits runs; the low initial ratio 0.5 did so in 0/30 on both tasks. Higher rates frequently attained lower loss within the finite 80-step budget; the local boundary of 2 is not an absolute prohibition. The figure shows means, not per-seed uncertainty bands; see raw checkpoints for individual trajectories.

初始比值 2.5 的双月实验中 10/30 次出现至少一次损失增加，数字实验为 2/30；初始比值 0.5 两个数据集均为 0/30。较大学习率在有限步数内常获得较低损失，因此不应将二次模型阈值理解为非凸训练的绝对上限。

### 7.3 Numerical verification / 数值验证

Central differences use $\epsilon=10^{-5}$ and a unit vector $v$:
$$
g^Tv\approx\frac{L(\theta+\epsilon v)-L(\theta-\epsilon v)}{2\epsilon},\qquad
Hv\approx\frac{g(\theta+\epsilon v)-g(\theta-\epsilon v)}{2\epsilon}.
$$
Across six activations, maximum directional-gradient error was $1.57\times10^{-11}$ (rounded upward), maximum HVP error $9.69\times10^{-12}$, and maximum entrywise Hessian asymmetry $2.78\times10^{-17}$. The ReLU verification point remained away from zero preactivations (minimum absolute preactivation about 0.000854).

所有激活函数的梯度和 Hessian 向量积数值误差接近浮点数精度；验证避开 ReLU 激活拐点。该检验局限于抽取的点和方向，不能代替一般证明。

## 8. Ablation Study / 消融实验

### 8.1 Softplus sharpness and Hessian variation

For $\delta>0$ and $\|v\|_2=1$ compute
$$
D(\delta)=\frac{\|H(\theta_0+\delta v)-H(\theta_0)\|_2}{\delta}.
$$
This is a sampled directional variation ratio, not an estimated global Lipschitz constant.

| Dataset | ReLU | Softplus 1 | Softplus 5 | Softplus 20 |
|---|---:|---:|---:|---:|
| Moons, $\delta=10^{-4}$ | 0.337 | 0.349 | 0.339 | 0.555 |
| Digits, $\delta=10^{-4}$ | 0.162 | 0.222 | 0.208 | 0.636 |
| Moons, $\delta=0.1$ | 0.424 | 0.356 | 0.340 | 0.404 |
| Digits, $\delta=0.1$ | 0.277 | 0.224 | 0.204 | 0.477 |

Values are medians across five paired initialization seeds. Softplus-20 showed larger directional ratios at the smallest displacement than Softplus-1 on both tasks. ReLU had no preactivation sign crossings at $10^{-4}$ across the five seeds, but all five seeds had crossings at $0.1$ on each task. A finite sampled ratio does not refute its theoretical discontinuity at kinks.

![Directional Hessian variation](results/hessian_variation.svg)

Softplus 锐度消融显示，在较小扰动下 $\beta=20$ 的 Hessian 变化比值明显高于 $\beta=1$，与更大二阶、三阶导数上界相符，但不能证明全空间的利普希茨常数。ReLU 在小扰动下未跨越拐点，大扰动下发生符号变化。

### 8.2 Learning-rate control / 学习率消融

| Regime | Moons: runs with ≥1 increase | Digits: runs with ≥1 increase |
|---|---:|---:|
| Fixed 1 | 0/30 | 0/30 |
| Fixed 4 | 18/30 | 5/30 |
| Initial ratio 0.5 | 0/30 | 0/30 |
| Initial ratio 1.5 | 1/30 | 0/30 |
| Initial ratio 2.5 | 10/30 | 2/30 |

A paired initialization design controls the initial weights but does **not** equalize activation output scale or derivative distribution. The curvature-normalized regime addresses part of this confound. These results describe the specific dataset split and architecture, not statistical significance across all datasets.

固定学习率与初始曲率归一化学习率的比较控制了初始权重，但激活函数输出尺度和导数分布仍不同。这是一个受控消融，而非普适因果结论。

## 9. Discussion / 实验解释与局限性

- **Smoothness vs sharpness:** A smooth activation permits local higher-order approximations but may still produce large parameter curvature through $G$ or $R$. Good optimization and low curvature are different objectives.
- **Local criterion:** Hessian spectra are static snapshots of a dynamic trajectory. A large eigenvalue does not guarantee immediate loss increase: gradient orientation matters, and the Hessian changes along the update.
- **ReLU boundaries:** The analytic matrix is the branchwise Hessian; crossing a boundary invalidates the smooth Taylor proof unless stronger local conditions are established.
- **Generalization:** Only two binary tasks, one hidden layer, six units, five seeds and one train/test split were studied. No claims are made about Transformer training, multi-class tasks, AdamW or stochastic optimization.
- **Confounds:** Identical parameter initialization is useful but not activation-wise variance matching. Softplus beta alters output scale as well as curvature. A future ablation could use centered/variance-matched activations and multiple data splits.
- **Sampling:** Spectra are measured every ten updates; unobserved spikes may occur. Raw results include Taylor error, minimum eigenvalue and residual norm, but the current report is descriptive and does not claim a validated predictive model or significance.
- **Complexity:** Dense Hessian construction/storage scales poorly ($O(P^2)$ storage; full eigendecomposition $O(P^3)$). Extend to HVP-based Lanczos with residual checks for extremal algebraic eigenvalues and uncertainty across minibatches.
- **Next research milestone:** Evaluate GELU/SiLU/ReLU/Softplus in modest Transformer blocks on a defined task, compare fixed and curvature-aware controllers against tuned baselines, monitor gradient-direction Rayleigh quotients and report compute costs as well as loss and calibration metrics.

**中文总结：** 光滑性保证局部微分性质，并非低曲率保证；训练稳定性同时依赖梯度方向、学习率、损失景观和沿更新路径的 Hessian。当前实验只有小型网络、固定划分和少量种子；Softplus 锐度同时改变输出尺度。下一阶段适合使用 HVP 与 Lanczos 在 Transformer 模型上开展计算成本和稳定性联合实验，并增加独立数据划分与方差匹配。

## 10. Conclusion / 研究结论

This study establishes explicit links between activation derivatives and parameter curvature through the Hessian decomposition, demonstrates that activation smoothness does not imply small Hessian eigenvalues, and distinguishes the local quadratic stability boundary from actual nonlinear loss behavior. The executed experiments provide reproducible supporting examples, not a universal ranking of activations.

研究从数学上建立激活函数导数和参数 Hessian 的联系。从真实运行的 300 次实验可以观察到激活光滑性并不意味着 Hessian 曲率较小，初始特征值阈值也不是非凸训练的充分稳定性判据。实验结论仅适用于本文设置，为后续 Transformer 优化研究提供可复现基础。

## 11. References / 学术参考文献

1. Glorot, X., Bordes, A., & Bengio, Y. (2011). Deep Sparse Rectifier Neural Networks. AISTATS, PMLR 15, 315–323. https://proceedings.mlr.press/v15/glorot11a.html
2. Hendrycks, D., & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415. https://arxiv.org/abs/1606.08415
3. Sagun, L., Evci, U., Güney, V. U., Dauphin, Y., & Bottou, L. (2017). Empirical Analysis of the Hessian of Over-Parametrized Neural Networks. arXiv:1706.04454. https://arxiv.org/abs/1706.04454
4. Cohen, J. M., Kaur, S., Li, Y., Kolter, J. Z., & Talwalkar, A. (2021). Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability. ICLR. https://arxiv.org/abs/2103.00065
5. Pearlmutter, B. A. (1994). Fast Exact Multiplication by the Hessian. Neural Computation, 6(1), 147–160. https://doi.org/10.1162/neco.1994.6.1.147
6. Schraudolph, N. N. (2002). Fast Curvature Matrix-Vector Products for Second-Order Gradient Descent. Neural Computation, 14(7), 1723–1738. https://nic.schraudolph.org/bib2html/b2hd-Schraudolph02.html
7. Scikit-learn. Digits dataset documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

---

## Reproduce / 复现实验

From this project directory with Python 3.10+:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_experiment
python experiment.py
python summarize.py
# Optional: independent float64 automatic differentiation check
python -m pip install torch
python verify_torch.py
```

- [Experiment](experiment.py): analytic derivatives, data split, training, perturbation and finite differences.
- [Summary script](summarize.py): aggregate descriptive statistics and regenerate vector figures.
- [Unit tests](test_experiment.py), [executed test log](results/test_log.txt), [optional PyTorch check](verify_torch.py).
- [All 300 run outcomes](results/runs.csv), [60 condition summaries](results/summary.csv), [perturbation raw data](results/perturbation.csv), [perturbation summary](results/perturbation_summary.csv), [finite-difference verification](results/verification.csv), [environment metadata](results/metadata.json).
- Per-checkpoint trajectories: `results/checkpoints_<task>_<regime>.csv` (ten files, checkpoints every 10 updates).
- Report values are descriptive, rounded from the stored CSVs. An independent PyTorch check is an optional follow-up, not an observed result.

### Ten mathematical research standards crosswalk / 数学科研十项标准对应

| Standard | Evidence |
|---|---|
| Mathematical Definition | §4.1–4.2 |
| Symbol Explanation | §4.1 |
| Step-by-Step Derivation | §4.2–4.6 |
| Intermediate Calculations | §4.3, 4.5, 4.7 |
| Mathematical Proof | §4.3–4.6 |
| Worked Numerical Examples | §4.7 (five examples) |
| NumPy Implementation | §5, experiment.py |
| PyTorch Verification | verify_torch.py, supplied but not executed |
| Experimental Analysis | §6–8, results |
| Research Limitations | §9 |
