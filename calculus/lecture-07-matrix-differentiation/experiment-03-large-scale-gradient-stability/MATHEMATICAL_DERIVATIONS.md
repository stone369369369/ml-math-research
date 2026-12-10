# Detailed Mathematical Derivations and Worked Calculations

Companion to [Matrix Differentiation, Trace Techniques and Numerical Stability in Large-Scale Neural Networks](README.md).

This appendix develops every major formula from its definition, shows intermediate numerical matrices, and verifies the results independently. The small deterministic examples use an **unaveraged** half-squared loss, whereas the million-parameter benchmark uses a **mean** half-squared loss. These two normalizations must not be confused.

## 1. Mathematical definitions and notation

Let $X\in\mathbb R^{m\times n}$ be a matrix parameter and $L(X)\in\mathbb R$ be a differentiable scalar loss. Its gradient has the same dimensions as $X$:

$$
\nabla_X L=\begin{bmatrix}
\frac{\partial L}{\partial X_{11}}&\cdots&\frac{\partial L}{\partial X_{1n}}\\
\vdots&\ddots&\vdots\\
\frac{\partial L}{\partial X_{m1}}&\cdots&\frac{\partial L}{\partial X_{mn}}
\end{bmatrix}.
$$

The matrix $E_{ij}$ has a one at row $i$, column $j$, and zero elsewhere. The scalar $h>0$ is a perturbation step, not a learning rate. For example,

$$
X=\begin{bmatrix}0.2&-0.4\\0.7&0.1\end{bmatrix},
\qquad E_{12}=\begin{bmatrix}0&1\\0&0\end{bmatrix}.
$$

$$
X+hE_{12}=\begin{bmatrix}0.2&-0.4+h\\0.7&0.1\end{bmatrix}.
$$

Only the selected parameter changes. The trace of a square matrix is the sum of diagonal elements. The Frobenius inner product and norm are

$$
\langle U,V\rangle_F=\operatorname{Tr}(U^TV)=\sum_{ij}U_{ij}V_{ij},
\qquad \|U\|_F=\sqrt{\sum_{ij}U_{ij}^2}.
$$

The differential is the first-order linear change of the loss:

$$
dL=\sum_{ij}\frac{\partial L}{\partial X_{ij}}dX_{ij}
=\operatorname{Tr}((\nabla_XL)^TdX).
$$

This identity allows us to read the matrix gradient directly from the coefficient of $dX$.

## 2. Trace differentiation: definition, proof and numerical example

Let $A\in\mathbb R^{n\times m}$ and $X\in\mathbb R^{m\times n}$. Define $L(X)=\operatorname{Tr}(AX)$.

**Step 1 — Expand the matrix product and trace.**

$$
(AX)_{kk}=\sum_{r=1}^{m}A_{kr}X_{rk}.
$$

$$
L(X)=\sum_{k=1}^{n}\sum_{r=1}^{m}A_{kr}X_{rk}.
$$

**Step 2 — Differentiate one element.** Only the term with $r=i$ and $k=j$ contains $X_{ij}$:

$$
\frac{\partial L}{\partial X_{ij}}=A_{ji}.
$$

**Step 3 — Collect the partial derivatives.**

$$
\boxed{\nabla_X\operatorname{Tr}(AX)=A^T}.
$$

An independent differential proof follows from $dL=\operatorname{Tr}(A\,dX)$ and the defining identity in Section 1: $(\nabla_X L)^T=A$.

### 2.1 Worked numerical calculation

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad X=\begin{bmatrix}0.2&-0.4\\0.7&0.1\end{bmatrix}.
$$

$$
AX=\begin{bmatrix}
1(0.2)+2(0.7)&1(-0.4)+2(0.1)\\
3(0.2)+4(0.7)&3(-0.4)+4(0.1)
\end{bmatrix}
=\begin{bmatrix}1.6&-0.2\\3.4&-0.8\end{bmatrix}.
$$

$$
L=1.6+(-0.8)=0.8.
$$

The symbolic expression is

$$
L=x_{11}+3x_{12}+2x_{21}+4x_{22}.
$$

$$
\frac{\partial L}{\partial x_{11}}=1,\quad
\frac{\partial L}{\partial x_{12}}=3,\quad
\frac{\partial L}{\partial x_{21}}=2,\quad
\frac{\partial L}{\partial x_{22}}=4.
$$

$$
\boxed{\nabla_X L=\begin{bmatrix}1&3\\2&4\end{bmatrix}}.
$$

For $h=10^{-5}$, perturb the second entry of the first row:

$$
L(X+hE_{12})=0.80003,\qquad L(X-hE_{12})=0.79997.
$$

$$
\frac{0.80003-0.79997}{2(0.00001)}
=\frac{0.00006}{0.00002}=3.
$$

The result is exact in real arithmetic because the trace objective is linear; floating-point arithmetic can still introduce rounding error.

## 3. Forward finite difference: full Taylor derivation

The definition of a partial derivative is

$$
\frac{\partial L}{\partial X_{ij}}=
\lim_{h\to0}\frac{L(X+hE_{ij})-L(X)}{h}.
$$

At nonzero $h$, the quotient approximates that limit. Define $f(t)=L(X+tE_{ij})$. Then $f(0)=L(X)$, $f'(0)=\partial L/\partial X_{ij}$ and $f''(0)=\partial^2 L/\partial X_{ij}^2$.

**Step 1 — Taylor expansion** (assuming bounded third derivative locally):

$$
\begin{aligned}
L(X+hE_{ij})={}&L(X)+h\frac{\partial L}{\partial X_{ij}}\\
&+\frac{h^2}{2}\frac{\partial^2L}{\partial X_{ij}^2}+O(h^3).
\end{aligned}
$$

**Step 2 — Subtract the original loss from both sides.**

$$
\begin{aligned}
L(X+hE_{ij})-L(X)={}&h\frac{\partial L}{\partial X_{ij}}\\
&+\frac{h^2}{2}\frac{\partial^2L}{\partial X_{ij}^2}+O(h^3).
\end{aligned}
$$

**Step 3 — Divide every term by $h$.**

$$
\begin{aligned}
\frac{L(X+hE_{ij})-L(X)}{h}
={}&\frac{\partial L}{\partial X_{ij}}\\
&+\frac h2\frac{\partial^2L}{\partial X_{ij}^2}+O(h^2).
\end{aligned}
$$

The first term is the exact derivative, the second is the leading truncation error, and the remainder is of higher order.

$$
\boxed{\frac{L(X+hE_{ij})-L(X)}{h}
=\frac{\partial L}{\partial X_{ij}}+O(h)}.
$$

If $f''(0)$ is nonzero, the dominant truncation error decreases approximately tenfold when $h$ decreases tenfold. If the coefficient vanishes, convergence can be faster.

## 4. Central finite difference: full Taylor derivation

Assume $f$ has five continuous derivatives locally. Expand at both positive and negative steps:

$$
\begin{aligned}
f(h)&=f(0)+hf'(0)+\frac{h^2}{2}f''(0)+\frac{h^3}{6}f'''(0)+\frac{h^4}{24}f^{(4)}(0)+O(h^5),\\
f(-h)&=f(0)-hf'(0)+\frac{h^2}{2}f''(0)-\frac{h^3}{6}f'''(0)+\frac{h^4}{24}f^{(4)}(0)+O(h^5).
\end{aligned}
$$

Subtract term by term. Constant, quadratic and quartic terms cancel:

$$
\begin{aligned}
f(h)-f(-h)
&=(h+h)f'(0)+\left(\frac{h^3}{6}+\frac{h^3}{6}\right)f'''(0)+O(h^5)\\
&=2hf'(0)+\frac{h^3}{3}f'''(0)+O(h^5).
\end{aligned}
$$

Divide by $2h$:

$$
\frac{f(h)-f(-h)}{2h}=f'(0)+\frac{h^2}{6}f'''(0)+O(h^4).
$$

Return to the original matrix variables:

$$
\boxed{
\frac{L(X+hE_{ij})-L(X-hE_{ij})}{2h}
=\frac{\partial L}{\partial X_{ij}}+O(h^2)
}.
$$

The cancellation of even terms explains second-order accuracy. With nonzero third derivative and negligible rounding, reducing $h$ by ten reduces the leading error by about one hundred.

### 4.1 A nonlinear scalar example with exact arithmetic

Let $f(t)=t^3$, $t=2$, and $h=0.1$. The exact derivative is $f'(2)=3(2)^2=12$.

$$
f(2.1)=9.261,\quad f(2)=8,\quad f(1.9)=6.859.
$$

$$
D_F=\frac{9.261-8}{0.1}=12.61,\qquad
D_C=\frac{9.261-6.859}{0.2}=12.01.
$$

Absolute errors are $0.61$ and $0.01$. Algebraically,

$$
\frac{(2+h)^3-8}{h}=12+6h+h^2,\quad
\frac{(2+h)^3-(2-h)^3}{2h}=12+h^2.
$$

This shows the first-order and second-order errors directly without floating-point calculations.

## 5. Numerical stability and optimal step size

Floating-point evaluation introduces errors $\delta_+$ and $\delta_-$ into the computed function values. For central differencing,

$$
\widehat D_C-D_C=\frac{\delta_+-\delta_-}{2h}.
$$

If both absolute evaluation errors are bounded by $C_2\epsilon$, the triangle inequality gives

$$
|\widehat D_C-D_C|\le \frac{|\delta_+|+|\delta_-|}{2h}\le \frac{C_2\epsilon}{h}.
$$

Here $\epsilon$ is machine epsilon and $C_2$ incorporates local scales and operation-dependent error. Parameter rounding can introduce additional error; this model is heuristic when used for a whole network.

Combine the two error sources:

$$
E_C(h)\approx C_1h^2+C_2\frac{\epsilon}{h},\quad C_1,C_2>0.
$$

Differentiate, set to zero, and solve:

$$
E_C'(h)=2C_1h-C_2\epsilon h^{-2}=0.
$$

$$
2C_1h=\frac{C_2\epsilon}{h^2}
\quad\Longrightarrow\quad 2C_1h^3=C_2\epsilon.
$$

$$
\boxed{h_C^*=\left(\frac{C_2\epsilon}{2C_1}\right)^{1/3}}.
$$

$$
E_C''(h)=2C_1+2C_2\epsilon h^{-3}>0,
$$

so the stationary point minimizes this positive-coefficient model. Similarly, for forward differencing,

$$
E_F(h)\approx A_1h+A_2\epsilon/h,\qquad
E_F'(h)=A_1-A_2\epsilon/h^2,
$$

$$
\boxed{h_F^*=\sqrt{A_2\epsilon/A_1}}.
$$

With all coefficients set to one, Float32 has $\epsilon=1.1920929\times10^{-7}$ and central reference step $3.90625\times10^{-3}$; Float64 has $\epsilon=2.2204460\times10^{-16}$ and reference step approximately $4.8062\times10^{-6}$. These are illustrations, not universal optimal steps. The actual observed minimum is selected from the tested grid.

## 6. Machine learning: multivariate linear regression

With fixed input $X$ and labels $Y$, let $W$ be the trainable matrix. Define

$$
\widehat Y=XW,\qquad R=XW-Y,\qquad L=\frac12\|R\|_F^2.
$$

Expand the norm as a trace:

$$
L=\frac12\operatorname{Tr}(R^TR).
$$

Apply the differential product rule:

$$
dL=\frac12\operatorname{Tr}(dR^TR+R^TdR).
$$

Since the two scalar traces are equal by transpose invariance,

$$
dL=\operatorname{Tr}(R^TdR).
$$

Because $dR=X\,dW$,

$$
dL=\operatorname{Tr}(R^TX\,dW)
=\operatorname{Tr}((X^TR)^TdW).
$$

Compare with the gradient differential definition:

$$
\boxed{\nabla_W L=X^T(XW-Y)}.
$$

### 6.1 Complete numerical example

$$
X=\begin{bmatrix}1&2\\-1&0.5\\0.3&-0.7\end{bmatrix},\quad
W=\begin{bmatrix}0.2&-0.4\\0.7&0.1\end{bmatrix},\quad
Y=\begin{bmatrix}0.4&-0.1\\0.2&0.8\\-0.3&0.2\end{bmatrix}.
$$

$$
XW=\begin{bmatrix}
0.2+1.4&-0.4+0.2\\
-0.2+0.35&0.4+0.05\\
0.06-0.49&-0.12-0.07
\end{bmatrix}=\begin{bmatrix}1.6&-0.2\\0.15&0.45\\-0.43&-0.19\end{bmatrix}.
$$

$$
R=\begin{bmatrix}1.2&-0.1\\-0.05&-0.35\\-0.13&-0.39\end{bmatrix}.
$$

$$
L=\frac12(1.44+0.01+0.0025+0.1225+0.0169+0.1521)=0.872.
$$

$$
\begin{aligned}
G_{11}&=1(1.2)-1(-0.05)+0.3(-0.13)=1.211,\\
G_{12}&=1(-0.1)-1(-0.35)+0.3(-0.39)=0.133,\\
G_{21}&=2(1.2)+0.5(-0.05)-0.7(-0.13)=2.466,\\
G_{22}&=2(-0.1)+0.5(-0.35)-0.7(-0.39)=-0.102.
\end{aligned}
$$

$$
\boxed{G=\begin{bmatrix}1.211&0.133\\2.466&-0.102\end{bmatrix}}.
$$

A coordinate central difference is exact in real arithmetic for this quadratic objective (the third derivative vanishes).

## 7. Deep learning: nonlinear tanh layer

Use the same $X,W,Y$ as Section 6, but define

$$
Z=XW,\qquad H=\tanh(Z),\qquad L=\frac12\|H-Y\|_F^2.
$$

Tanh and the square below act elementwise. The symbol $\odot$ denotes the Hadamard product.

### 7.1 Derive the activation derivative

$$
\tanh z=\frac{e^z-e^{-z}}{e^z+e^{-z}}.
$$

Let $u=e^z-e^{-z}$ and $v=e^z+e^{-z}$. Then $u'=v$ and $v'=u$. Apply the quotient rule:

$$
\frac{d}{dz}\frac uv=\frac{u'v-uv'}{v^2}
=\frac{v^2-u^2}{v^2}
=1-\left(\frac uv\right)^2.
$$

$$
\boxed{\tanh'(z)=1-\tanh^2 z}.
$$

### 7.2 Derive the loss gradient with the matrix chain rule

$$
L=\frac12\sum_{i,j}(H_{ij}-Y_{ij})^2.
$$

$$
\frac{\partial L}{\partial H_{ij}}
=\frac12\cdot2(H_{ij}-Y_{ij})=H_{ij}-Y_{ij}.
$$

$$
\frac{\partial L}{\partial Z_{ij}}
=\frac{\partial L}{\partial H_{ij}}\frac{\partial H_{ij}}{\partial Z_{ij}}
=(H_{ij}-Y_{ij})(1-H_{ij}^2).
$$

Collect all entries into the preactivation gradient:

$$
\Delta=(H-Y)\odot(1-H^2).
$$

For each trainable weight, expand $Z_{ij}=\sum_kX_{ik}W_{kj}$:

$$
\frac{\partial Z_{ij}}{\partial W_{ab}}=X_{ia}\,\mathbf{1}_{j=b}.
$$

Apply the multivariate chain rule and sum over the intermediate entries:

$$
\frac{\partial L}{\partial W_{ab}}
=\sum_{ij}\Delta_{ij}X_{ia}\mathbf{1}_{j=b}
=\sum_i X_{ia}\Delta_{ib}.
$$

The final expression is precisely entry $(a,b)$ of $X^T\Delta$. Equivalently, $dL=\operatorname{Tr}(\Delta^TX\,dW)$.

$$
\boxed{\nabla_WL=X^T[(H-Y)\odot(1-H^2)]}.
$$

### 7.3 Intermediate numerical matrices

First perform the forward pass:

$$
Z=\begin{bmatrix}1.6&-0.2\\0.15&0.45\\-0.43&-0.19\end{bmatrix}.
$$

For instance, $H_{11}=(e^{1.6}-e^{-1.6})/(e^{1.6}+e^{-1.6})\approx0.921668554406$.

$$
H\approx\begin{bmatrix}
0.921668554406&-0.197375320225\\
0.148885033623&0.421899005250\\
-0.405321308689&-0.187746205868
\end{bmatrix}.
$$

Subtract the target matrix:

$$
R=H-Y\approx\begin{bmatrix}
0.521668554406&-0.097375320225\\
-0.051114966377&-0.378100994750\\
-0.105321308689&-0.387746205868
\end{bmatrix}.
$$

The loss is half the sum of the six squared residuals:

$$
\begin{aligned}
L\approx\frac12(&0.521668554406^2+(-0.097375320225)^2\\
&+(-0.051114966377)^2+(-0.378100994750)^2\\
&+(-0.105321308689)^2+(-0.387746205868)^2).
\end{aligned}
$$

$$
L\approx0.2943164169466875.
$$

Compute the elementwise activation derivative. For instance, $1-H_{11}^2\approx1-0.921668554406^2=0.150527075818$.

$$
S=1-H^2\approx\begin{bmatrix}
0.150527075818&0.961042982966\\
0.977833246763&0.822001229369\\
0.835714636722&0.964751362182
\end{bmatrix}.
$$

Multiply the residual by the activation derivative at every entry:

$$
\Delta_{11}=0.521668554406(0.150527075818)\approx0.078525242041.
$$

$$
\Delta=R\odot S\approx\begin{bmatrix}
0.078525242041&-0.093581868216\\
-0.049981913530&-0.310799482510\\
-0.088018559231&-0.374078680292
\end{bmatrix}.
$$

Finally,

$$
X^T=\begin{bmatrix}1&-1&0.3\\2&0.5&-0.7\end{bmatrix}.
$$

Calculate each weight gradient separately:

$$
\begin{aligned}
G_{11}&=0.078525242041+0.049981913530-0.026405567769\\
&\approx0.102101587802,\\
G_{12}&=-0.093581868216+0.310799482510-0.112223604088\\
&\approx0.104994010206,\\
G_{21}&=0.157050484082-0.024990956765+0.061612991462\\
&\approx0.193672518779,\\
G_{22}&=-0.187163736432-0.155399741255+0.261855076204\\
&\approx-0.080708401483.
\end{aligned}
$$

$$
\boxed{
G\approx\begin{bmatrix}
0.102101587802&0.104994010206\\
0.193672518779&-0.080708401483
\end{bmatrix}}.
$$

Numbers displayed here are rounded; all error statistics use unrounded arrays.

### 7.4 Verify an individual partial derivative using central difference

Select $W_{12}=-0.4$, $h=10^{-5}$.

$$
W_+=\begin{bmatrix}0.2&-0.39999\\0.7&0.1\end{bmatrix},\qquad
W_-=\begin{bmatrix}0.2&-0.40001\\0.7&0.1\end{bmatrix}.
$$

For each perturbed matrix, recompute the entire forward pass and scalar loss. The first output column is unchanged; the second preactivation column changes by $\pm hX_{:1}$:

$$
Z_+=\begin{bmatrix}1.6&-0.19999\\0.15&0.44999\\-0.43&-0.189997\end{bmatrix},\qquad
Z_-=\begin{bmatrix}1.6&-0.20001\\0.15&0.45001\\-0.43&-0.190003\end{bmatrix}.
$$

$$
L_+=0.29431746698157624,\qquad
L_-=0.29431536710137120.
$$

$$
\begin{aligned}
D_C&=\frac{L_+-L_-}{2h}\\
&=\frac{0.00000209988020504}{0.00002}\\
&\approx0.104994010253.
\end{aligned}
$$

Compare with the analytical value $0.104994010206$. Their absolute difference is approximately $4.7\times10^{-11}$.

### 7.5 Independent PyTorch verification

The measured double-precision PyTorch gradient (rounded) is

$$
G_{\mathrm{torch}}\approx\begin{bmatrix}
0.102101587802&0.104994010206\\
0.193672518779&-0.080708401483
\end{bmatrix}.
$$

The relative gradient discrepancy is computed from unrounded values:

$$
e=\frac{\|G_{\mathrm{torch}}-G\|_F}{\|G\|_F}.
$$

$$
\|G\|_F=\sqrt{G_{11}^2+G_{12}^2+G_{21}^2+G_{22}^2}
\approx0.255873732554.
$$

The measured ratio is $9.595480057079397\times10^{-16}$. Rounded matrices alone cannot recover this discrepancy.

## 8. Comparative experiment: forward vs central difference

The deterministic example was re-run using NumPy 2.3.5 and PyTorch 2.10.0+cpu. Every coordinate was perturbed independently; loss values and weights use the selected floating-point dtype. The relative Frobenius error is

$$
e(h)=\frac{\|G_{\mathrm{FD}}(h)-G\|_F}{\|G\|_F}.
$$

| Step size | Float64 forward | Float64 central |
|---:|---:|---:|
| 1e-1 | 9.5849437795e-1 | 6.1374622643e-2 |
| 1e-2 | 9.1832495698e-2 | 6.3447289991e-4 |
| 1e-3 | 9.1284259917e-3 | 6.3468563572e-6 |
| 1e-4 | 9.1228129180e-4 | 6.3468955690e-8 |
| 1e-5 | 9.1222476895e-5 | 6.3018832788e-10 |
| 1e-6 | 9.1221308569e-6 | 1.3981289374e-10 |
| 1e-7 | 9.1023068743e-7 | 1.8220954949e-9 |
| 1e-8 | 9.5174467684e-8 | 1.8059533996e-8 |
| 1e-9 | 2.6099099659e-7 | 1.8026579723e-7 |
| 1e-10 | 2.3514422532e-6 | 1.7149243771e-6 |

To quantify the observed order between $h=10^{-3}$ and $10^{-4}$, use

$$
p=\frac{\log(e(h_1)/e(h_2))}{\log(h_1/h_2)}.
$$

$$
p_F=\log_{10}\left(\frac{9.1284259917\times10^{-3}}{9.1228129180\times10^{-4}}\right)\approx1.0003.
$$

$$
p_C=\log_{10}\left(\frac{6.3468563572\times10^{-6}}{6.3468955690\times10^{-8}}\right)\approx2.0000.
$$

The result supports first-order and second-order behavior in the truncation-dominated regime. Below the best tested central step $10^{-6}$, the observed error rises again, consistent with rounding effects.

![Measured forward and central finite-difference error, both precisions](worked-error-curves.svg)

The complete Float32/Float64 measurements are in [worked-results.csv](worked-results.csv). This coordinate-wise metric differs from the directional metric in the main large-model experiment.

## 9. Multi-layer backpropagation and scaling

Let $H^{(0)}=X$ and $H^{(l)}=\tanh(Z^{(l)})$, with $Z^{(l)}=H^{(l-1)}W^{(l)}$. If the input has $B$ rows and the final output has $q$ columns, the mean half-squared loss is

$$
L=\frac{1}{2Bq}\sum_{i,j}(H^{(K)}_{ij}-Y_{ij})^2.
$$

Differentiating the scalar sum:

$$
\frac{\partial L}{\partial H^{(K)}_{ij}}=\frac{H^{(K)}_{ij}-Y_{ij}}{Bq}.
$$

Apply the activation derivative:

$$
\Delta^{(K)}=\frac{H^{(K)}-Y}{Bq}\odot(1-(H^{(K)})^2).
$$

For layer $l$, the product rule yields

$$
dZ^{(l)}=dH^{(l-1)}W^{(l)}+H^{(l-1)}dW^{(l)}.
$$

Substitute into the gradient differential:

$$
\begin{aligned}
dL={}&\operatorname{Tr}((\Delta^{(l)})^TdH^{(l-1)}W^{(l)})\\
&+\operatorname{Tr}((\Delta^{(l)})^TH^{(l-1)}dW^{(l)}).
\end{aligned}
$$

Cycle the factors of the first trace, and match coefficients:

$$
\boxed{\nabla_{H^{(l-1)}}L=\Delta^{(l)}(W^{(l)})^T},
\qquad
\boxed{G^{(l)}=(H^{(l-1)})^T\Delta^{(l)}}.
$$

For $l>1$, multiply the propagated activation gradient by the previous layer's activation derivative:

$$
\boxed{\Delta^{(l-1)}=
[\Delta^{(l)}(W^{(l)})^T]\odot(1-(H^{(l-1)})^2)}.
$$

Induction from the output layer proves this recurrence for all hidden layers. For architecture $d\to d\to d\to16$ without biases, the parameter count is

$$
P=d^2+d^2+16d=2d^2+16d.
$$

At $d=1024$:

$$
P=2(1,048,576)+16,384=2,113,536.
$$

Coordinate-wise central differencing would need $2P=4,227,072$ loss evaluations. For a block direction $V=(V^{(1)},\ldots,V^{(K)})$ normalized by $\sqrt{\sum_l\|V^{(l)}\|_F^2}=1$, define $f(t)=L(W+tV)$. By the chain rule,

$$
f'(0)=\sum_l\sum_{i,j}\frac{\partial L}{\partial W^{(l)}_{ij}}V^{(l)}_{ij}
=\sum_l\operatorname{Tr}((G^{(l)})^TV^{(l)}).
$$

$$
\frac{L(W+hV)-L(W-hV)}{2h}=f'(0)+O(h^2).
$$

Only two loss evaluations are needed per direction, but one projection cannot prove that every gradient coordinate is correct. Full PyTorch gradient comparisons complement the directional checks.

The large-model normalized projection error uses the full gradient norm:

$$
e_V(h)=\frac{|D_V(h)-\sum_l\langle G^{(l)},V^{(l)}\rangle_F|}
{\sqrt{\sum_l\|G^{(l)}\|_F^2}}.
$$

For width 1024, gradient-direction Float64, the main experiment reports best-grid median forward error $1.8635626363\times10^{-8}$ and central error $3.2417354018\times10^{-12}$:

$$
\frac{1.8635626363\times10^{-8}}{3.2417354018\times10^{-12}}\approx5749.
$$

This is a ratio of retrospectively selected median errors, not a runtime speedup or a guarantee for every network.

## 10. Reproducibility and limitations

Run the deterministic calculation independently:

```bash
python -m pip install -r requirements.txt
python worked_calculations.py
```

The script prints intermediate matrices, losses, individual coordinate perturbations, and the PyTorch verification, then writes the error CSV and chart. [experiment.py](experiment.py) is the separate multi-seed large-model experiment. The deterministic example is not a training run. Three random seeds, synthetic inputs, CPU arithmetic and untrained tanh networks limit the generality of the larger study. The reported measurements are numerical verification of established mathematics, not a claim of algorithmic novelty.
