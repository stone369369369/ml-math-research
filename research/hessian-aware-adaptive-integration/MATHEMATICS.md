# Mathematical Derivations and Proofs / 数学推导与证明

Companion to [the manuscript](README.md). Column vectors are used throughout. Assume sufficient differentiability whenever Taylor expansions or differential equations are used. A twice continuously differentiable scalar loss has a symmetric Hessian; third derivatives or locally Lipschitz Hessians are assumed for the stated third-order remainders.

## 1. Mathematical definitions / 数学定义

Let the loss be $L:\mathbb R^d\to\mathbb R$.

$$
\theta=(\theta_1,\ldots,\theta_d)^T,\qquad
g_i=\frac{\partial L}{\partial\theta_i},\qquad
H_{ij}=\frac{\partial^2L}{\partial\theta_i\partial\theta_j}.
$$

Here $g\in\mathbb R^{d\times1}$ and $H\in\mathbb R^{d\times d}$. The state derivative is a rate of parameter change per unit of continuous time:

$$
\dot\theta(t)=-g(\theta(t)).
$$

For $H=Q\Lambda Q^T$, $Q^TQ=I$, the eigenvectors are the columns of $Q$, and $\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$. The eigenvalue $\lambda_i$ is signed curvature in direction $q_i$. Thus $\rho(H)=\max_i|\lambda_i|$ and a positive-definite quadratic has condition number $\kappa=\lambda_{\max}/\lambda_{\min}$.

中文：$i,j$ 分别代表参数分量；$g_i$ 是一阶偏导，$H_{ij}$ 为二阶偏导；特征值的正负决定局部曲率的符号。$t$ 是连续优化时间，$h$ 是数值积分的离散时间步长，而不是另一个独立的模型参数。

## 2. Proof 1: Gradient-flow energy identity / 梯度流能量恒等式

The chain rule for a scalar function of a vector gives

$$
\frac{dL(\theta(t))}{dt}
=\sum_{i=1}^{d}\frac{\partial L}{\partial\theta_i}
\frac{d\theta_i}{dt}.
$$

Substitute the definition $d\theta_i/dt=-\partial L/\partial\theta_i$:

$$
\frac{dL}{dt}
=-\sum_{i=1}^{d}\left(\frac{\partial L}{\partial\theta_i}\right)^2
=-g^Tg
=-\lVert g\rVert_2^2.
$$

Every squared derivative is nonnegative, so $dL/dt\leq 0$. Integrate from $0$ to $T$:

$$
L(\theta(T))-L(\theta(0))
=-\int_0^T\lVert g(\theta(t))\rVert_2^2\,dt.
$$

This proves monotone energy decrease along any differentiable solution; equality at an instant happens exactly when the gradient is zero. It does not prove convergence to a global minimum for a nonconvex loss.

中文：链式法则先把总导数写为每个参数偏导与变化率的乘积之和。代入负梯度后，每项都是负的平方，因此精确梯度流不会增加损失。

## 3. Euler from Taylor expansion / 从泰勒展开推导 Euler

Start with scalar component $\theta_i(t+h)$:

$$
\theta_i(t+h)=\theta_i(t)+h\dot\theta_i(t)
+\frac{h^2}{2}\ddot\theta_i(t)+O(h^3).
$$

The second time derivative follows from the multivariable chain rule:

$$
\ddot\theta_i=-\frac{dg_i}{dt}
=-\sum_{j=1}^d\frac{\partial g_i}{\partial\theta_j}\dot\theta_j
=-\sum_{j=1}^d H_{ij}(-g_j)
=\sum_{j=1}^d H_{ij}g_j.
$$

Stack the components to obtain $\ddot\theta=Hg$. Hence

$$
\theta(t+h)=\theta(t)-hg+\frac{h^2}{2}Hg+O(h^3).
$$

Dropping terms from order $h^2$ gives forward Euler:

$$
\boxed{\theta_{k+1}=\theta_k-hg(\theta_k)}.
$$

It is exactly a full-batch gradient descent update with learning rate $h$. Note that $H$ is evaluated at the current state. The local state defect (exact minus Euler) is $\frac12h^2Hg+O(h^3)$. A large $\lVert Hg\rVert$ implies a potentially large error for a fixed step, providing a motivation for adaptation.

中文：对时间变量二阶求导后，Jacobian 链式法则产生 $Hg$。Euler 方法仅保留一阶项，因而忽略了与曲率相关的二阶变化。

## 4. Proof 2: Spectral stability of frozen positive-definite systems / 二次系统谱稳定性

Consider centered quadratic loss

$$
L(\theta)=\frac12(\theta-\theta_*)^TA(\theta-\theta_*),
\qquad A=A^T\succ0.
$$

Let $e=\theta-\theta_*$. Direct differentiation yields $g=Ae$ and $H=A$:

$$
\frac{\partial L}{\partial e_i}
=\frac12\sum_j A_{ij}e_j+\frac12\sum_j A_{ji}e_j
=\sum_j A_{ij}e_j.
$$

The exact flow solves $\dot e=-Ae$. Let $A=Q\Lambda Q^T$, define $z=Q^Te$ and multiply the ODE on the left by $Q^T$:

$$
\dot z=Q^T\dot e=-Q^TAQQ^Te=-\Lambda z.
$$

Each scalar equation $\dot z_i=-\lambda_i z_i$ separates, integrates, and gives

$$
z_i(t)=z_i(0)e^{-\lambda_it}.
$$

Euler updates the error by $e_{k+1}=(I-hA)e_k$, so

$$
z_{i,k+1}=(1-h\lambda_i)z_{i,k}.
$$

After $k$ fixed steps,

$$
z_{i,k}=(1-h\lambda_i)^k z_{i,0}.
$$

The mode contracts for all initial states exactly when

$$
|1-h\lambda_i|<1
$$

$$
-1<1-h\lambda_i<1
$$

$$
0<h\lambda_i<2.
$$

For all positive eigenvalues together, this is equivalent to

$$
\boxed{0<h<\frac{2}{\lambda_{\max}}}.
$$

Also,

$$
\lVert e_{k+1}\rVert_2^2=
\sum_i(1-h\lambda_i)^2z_{i,k}^2
\leq q^2\lVert e_k\rVert_2^2,
\quad q=\max_i|1-h\lambda_i|<1.
$$

For a variable-step sequence the error is a product of mode factors. Individual strict contraction is not, by itself, an asymptotic convergence guarantee if steps approach zero with finite total time.

**Two half steps:** On this same quadratic the accepted hybrid update is $z_{i,k+1}=(1-h\lambda_i/2)^2z_{i,k}$. Its own contraction interval is $0<h\lambda_i<4$. We deliberately cap the trial using the stricter full-step interval, because the full Euler step participates in the error estimator.

中文：对称矩阵可以正交对角化；每个特征方向成为独立的一维系统。精确衰减为指数函数，Euler 衰减系数为 $1-h\lambda_i$。该系数的绝对值必须小于 1，才不会放大扰动。两个半步具有更宽稳定区间，但本文保守地同时限制全步。若 Hessian 存在负特征值，精确梯度流在该方向也可能增长。

## 5. Proof 3: Conditional descent lemma / 条件下降引理

Suppose that on the entire segment $\theta-s hg(\theta)$ for $0\leq s\leq1$, the Hessian spectral norm is bounded above by $M$. Define $\phi(s)=L(\theta-shg)$. By the chain rule,

$$
\phi'(0)=-h g^Tg,
\qquad
\phi''(s)=h^2g^TH(\theta-shg)g.
$$

The spectral bound gives $\phi''(s)\leq h^2M\lVert g\rVert_2^2$.

Taylor's formula with integral remainder gives

$$
\phi(1)=\phi(0)+\phi'(0)+\int_0^1(1-s)\phi''(s)\,ds.
$$

Since $\int_0^1(1-s)ds=1/2$, substitute the bound:

$$
L(\theta-hg)
\leq L(\theta)-h\lVert g\rVert_2^2+
\frac{Mh^2}{2}\lVert g\rVert_2^2.
$$

Combine the coefficients:

$$
\boxed{L(\theta-hg)\leq L(\theta)
-h\left(1-\frac{Mh}{2}\right)\lVert g\rVert_2^2}.
$$

If $g\neq0$ and $0<h<2/M$ for $M>0$, the right-hand side is strictly below the original objective. For the accepted two-half-step state, apply this argument separately with step $h/2$ and with a bound along each subsegment. A bound evaluated only at the initial point is insufficient to invoke this proof.

This explains why a local spectral cap is paired with an explicit objective check; the check ensures nonincrease up to a stated numerical tolerance for accepted states, not a certificate of correct trajectory or global optimality.

中文：这里的 $M$ 必须覆盖整条试探路径的 Hessian，而非仅当前点。否则无法直接应用下降引理。非线性逻辑回归的当前点曲率可能很小，下一点曲率却很大。

## 6. Proof 4: Euler step-doubling estimator / 步长二分误差估计证明

For $g=g(\theta)$, define

$$
\theta_F=\theta-hg,\qquad
\theta_M=\theta-\frac h2g.
$$

Use a first-order multivariate Taylor expansion of the gradient:

$$
g(\theta_M)=g(\theta)+H(\theta)(\theta_M-\theta)+O(h^2).
$$

Insert $\theta_M-\theta=-hg/2$:

$$
g(\theta_M)=g-\frac h2Hg+O(h^2).
$$

The second half step is

$$
\theta_D=\theta_M-\frac h2g(\theta_M).
$$

Substitute both expressions:

$$
\theta_D=\theta-\frac h2g-\frac h2
\left(g-\frac h2Hg+O(h^2)\right)
$$

$$
\theta_D=\theta-hg+\frac{h^2}{4}Hg+O(h^3).
$$

Subtract the full step:

$$
\theta_D-\theta_F=\frac{h^2}{4}Hg+O(h^3).
$$

Compare to the exact flow from section 3:

$$
\theta(t+h)-\theta_D=\frac{h^2}{4}Hg+O(h^3).
$$

Thus, to leading order, the full vs two-half-step discrepancy estimates the two-half-step local defect. It can be an inaccurate estimate at large steps, when leading terms vanish, or when higher-order terms dominate.

The scaled error is a component-wise weighted root-mean-square. If its denominators change slowly and $E(h)\approx Ch^2$, we target $E(h_{\mathrm{new}})\approx1$:

$$
\frac{E(h_{\mathrm{new}})}{E(h)}\approx\frac{h_{\mathrm{new}}^2}{h^2}
$$

$$
1\approx E(h)\frac{h_{\mathrm{new}}^2}{h^2}
$$

$$
h_{\mathrm{new}}\approx hE(h)^{-1/2}.
$$

Multiply by 0.9 for safety and clamp the multiplicative factor between 0.2 and 2; the code also imposes a stricter shrinkage on rejection. The method targets local error, not directly the global error at $T$.

中文：全步 Euler 与两个半步 Euler 之间的差值主项为 $h^2Hg/4$，也恰好是两个半步的局部缺陷主项。因此控制器幂指数是 $-1/2$。误差估计并非严格上界。

## 7. Worked numerical examples / 三个机器学习与深度学习计算例题

### Example 1 — stiff quadratic linear least squares / 刚性线性最小二乘

Let

$$
X=\begin{bmatrix}1&0\\0&10\end{bmatrix},
\quad y=\begin{bmatrix}0\\0\end{bmatrix},
\quad \theta=\begin{bmatrix}1\\1\end{bmatrix}.
$$

Use the unaveraged half squared error:

$$
L=\frac12\lVert X\theta-y\rVert_2^2
=\frac12(\theta_1^2+100\theta_2^2)=50.5.
$$

Calculate derivatives:

$$
g=X^T(X\theta-y)=\begin{bmatrix}1\\100\end{bmatrix},
\qquad H=X^TX=\begin{bmatrix}1&0\\0&100\end{bmatrix}.
$$

The eigenvalues are 1 and 100, so the condition number is 100 and the Euler stability threshold is $h<0.02$. Select $h=0.018$ from $1.8/100$.

One full Euler step:

$$
\theta_F=\begin{bmatrix}1\\1\end{bmatrix}
-0.018\begin{bmatrix}1\\100\end{bmatrix}
=\begin{bmatrix}0.982\\-0.8\end{bmatrix}.
$$

$$
L(\theta_F)=\frac12(0.982^2+100\times0.64)=32.482162.
$$

Two half steps:

$$
\theta_M=\begin{bmatrix}0.991\\0.1\end{bmatrix},
\qquad
g(\theta_M)=\begin{bmatrix}0.991\\10\end{bmatrix}.
$$

$$
\theta_D=\begin{bmatrix}0.991\\0.1\end{bmatrix}
-0.009\begin{bmatrix}0.991\\10\end{bmatrix}
=\begin{bmatrix}0.982081\\0.01\end{bmatrix}.
$$

The difference is $(0.000081,0.81)^T$, because

$$
\frac{h^2}{4}Hg=0.000081\begin{bmatrix}1\\10000\end{bmatrix}.
$$

The exact flow after 0.018 time units is $(e^{-0.018},e^{-1.8})^T\approx(0.982161,0.165299)^T$. The large difference shows why an absolutely stable trial is not necessarily accurate, and why the controller would reject this trial at the default tolerance.

If $h=0.1$, the high-curvature factor is $1-0.1(100)=-9$. The first step becomes $(0.9,-9)^T$ and the loss is $4050.405>50.5$. This illustrates instability of fixed Euler, not instability of the exact gradient flow.

中文：特征值 100 对应高曲率方向；0.1 步长导致该方向振荡并扩大 9 倍。即使使用 0.018 稳定步长，误差依旧可能很大。

### Example 2 — logistic regression / 逻辑回归

One sample $x=2,y=1$, scalar parameter $\theta=0$, regularization $\beta=0.05$.

$$
z=x\theta,\qquad p=\sigma(z)=\frac1{1+e^{-z}}.
$$

$$
L(\theta)=\log(1+e^{x\theta})-yx\theta+\frac\beta2\theta^2.
$$

Derive:

$$
\frac{dL}{d\theta}
=\frac{e^{x\theta}}{1+e^{x\theta}}x-yx+\beta\theta
=x(p-y)+\beta\theta.
$$

Since $dp/d\theta=xp(1-p)$,

$$
\frac{d^2L}{d\theta^2}=x^2p(1-p)+\beta.
$$

At $\theta=0$, $p=0.5$, $g=-1$, $H=4(0.5)(0.5)+0.05=1.05$. Here $H\leq 1.05$ at all scalar states, because $p(1-p)\leq1/4$. The theoretical cap $1.8/1.05\approx1.7143$ is further restricted by the chosen maximum trial step.

For a trial $h=0.2$, the full step equals 0.2 and the first half step equals 0.1. At 0.1,

$$
p=\sigma(0.2)\approx0.549834,
\qquad g=2(0.549834-1)+0.05(0.1)=-0.895332.
$$

The two-half state is

$$
\theta_D=0.1-0.1(-0.895332)=0.1895332,
\qquad \theta_D-\theta_F=-0.0104668.
$$

The leading predicted discrepancy is $(0.2^2/4)(1.05)(-1)=-0.0105$, close to the computed discrepancy. With $\tau_a=10^{-6}$ and $\tau_r=10^{-3}$, the error indicator is approximately $0.0104668/0.0001905332\approx54.9$, so this stable trial would be rejected for accuracy.

For $n$ observations with feature matrix $X$, the full formulas used in NumPy are

$$
g=\frac1nX^T(p-y)+\beta\theta,
\qquad
H=\frac1nX^TWX+\beta I,
\quad W=\mathrm{diag}(p_i(1-p_i)).
$$

中文：该例说明 logistic sigmoid 的非线性产生参数相关的 Hessian。将 $p(1-p)$ 放在对角矩阵中即可得到完整 Hessian。

### Example 3 — nonlinear tanh network / tanh 神经网络

Model $f_\theta(x)=a\tanh(wx+b)+c$ and parameter vector $\theta=(a,w,b,c)^T$. Define

$$
u=\tanh(wx+b),\quad d_u=1-u^2,\quad r=au+c-y.
$$

For one observation,

$$
\ell=\frac12r^2+\frac\beta2\theta^T\theta.
$$

The output Jacobian row is

$$
J=\begin{bmatrix}u&a d_u x&a d_u&1\end{bmatrix}.
$$

The gradient by the product and chain rules is $g=rJ^T+\beta\theta$. Differentiate component $g_i=rJ_i+\beta\theta_i$ with respect to $\theta_j$:

$$
H_{ij}=\frac{\partial r}{\partial\theta_j}J_i+
r\frac{\partial J_i}{\partial\theta_j}+\beta\delta_{ij}
=J_iJ_j+r B_{ij}+\beta\delta_{ij},
$$

where $\delta_{ij}$ equals 1 for equal indices and 0 otherwise, and $B$ is the Hessian of $f_\theta(x)$. Since $\partial d_u/\partial w=-2ud_ux$ and $\partial d_u/\partial b=-2ud_u$, compute

$$
B=\begin{bmatrix}
0&d_ux&d_u&0\\
d_ux&-2au d_ux^2&-2au d_ux&0\\
d_u&-2au d_ux&-2au d_u&0\\
0&0&0&0
\end{bmatrix}.
$$

For a dataset, take the mean:

$$
H=\frac1n\sum_{i=1}^n(J_i^TJ_i+r_iB_i)+\beta I.
$$

Here $J_i^TJ_i$ is positive semidefinite, but the residual-weighted second derivative need not be. This matters in nonlinear networks.

Take $x=1,y=1,\theta=(1,0,0,0)^T,\beta=0.01$. Then $u=0$, $d_u=1$, $r=-1$, and $J=(0,1,1,1)$.

$$
g=\begin{bmatrix}0.01\\-1\\-1\\-1\end{bmatrix},
\qquad
H=\begin{bmatrix}
0.01&-1&-1&0\\
-1&1.01&1&1\\
-1&1&1.01&1\\
0&1&1&1.01
\end{bmatrix}.
$$

For the vector $v=(1,0,0,0)^T$,

$$
Hv=\begin{bmatrix}0.01\\-1\\-1\\0\end{bmatrix}.
$$

With the direction $z=(1,0.5,0.5,0)^T$, the quadratic form is $z^THz=-0.985$, proving that this Hessian is not positive semidefinite. A symmetric Hessian with negative quadratic form has a negative eigenvalue. Consequently, a frozen linearized mode may grow because the true flow can escape negative curvature.

中文：神经网络损失的 Hessian 不只是 Jacobian 的外积，还包含残差乘以输出二阶导数的项；该项可能使矩阵出现负特征值。这个例子给出了完整二阶导数矩阵、HVP 和负曲率验证。

## 8. NumPy implementation and PyTorch verification / 公式与代码对应

| Mathematics | NumPy / PyTorch implementation |
|---|---|
| $g=A\theta$ | `A @ p` |
| $H=X^TWX/n+\beta I$ | `X.T @ ((s*(1-s))[:,None]*X)/len(y)+reg*np.eye(2)` |
| $H=\sum(J_i^TJ_i+r_iB_i)/n+\beta I$ | `J.T@J/len(x) + np.mean(r[:,None,None]*B,axis=0)+reg*np.eye(4)` |
| $\rho(H)$ | `np.max(np.abs(np.linalg.eigvalsh(hess(p))))` |
| $\theta_F=\theta-hg$ | `full=p-step*g` |
| $\theta_D=\theta_M-hg(\theta_M)/2$ | `candidate=half-.5*step*grad(half)` |
| $g=\nabla L$ | `torch.autograd.grad(L(z), z, create_graph=True)[0]` |
| $H$ | `torch.autograd.functional.hessian(L,z)` |
| $Hv$ | `torch.autograd.grad(g@v,z)[0]` |

To see why the HVP expression works, for constant $v$,

$$
\frac{\partial(g^Tv)}{\partial\theta_j}
=\sum_i v_i\frac{\partial g_i}{\partial\theta_j}
=(H^Tv)_j=(Hv)_j.
$$

The final equality needs the symmetry of $H$ (continuous second partial derivatives). A large neural model can approximate dominant extreme eigenvalues using repeated HVPs rather than a dense Hessian; this does not guarantee an upper bound on spectral norm without further conditions.

The executed central-difference tests use

$$
g_i^{FD}=\frac{L(\theta+\epsilon e_i)-L(\theta-\epsilon e_i)}{2\epsilon}
$$

$$
H_{:i}^{FD}=\frac{g(\theta+\epsilon e_i)-g(\theta-\epsilon e_i)}{2\epsilon},
\qquad \epsilon=10^{-5}.
$$

Tests compare analytic gradients and Hessians for each objective, check symmetry, verify convergence/failure behavior against the exact quadratic, check accepted-state energy and evaluation accounting, and test tightening tolerances on the quadratic. They passed in NumPy. [PyTorch verification](verify_torch.py) is an independent runnable script but was not executed locally.

## 9. Experimental analysis and research limitations / 实验与局限

See [the complete research paper](README.md) for executed numerical results, ablation, comparison figures, descriptive statistics and limitations. Reproduce the results, explain each proof independently, and extend the matrix-free work before claiming a doctoral-level original contribution.
