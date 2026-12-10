# Mathematical Appendix — Detailed Calculations and Derivations

Experiment 01: Numerical Stability of Matrix Gradient Estimation  
Lecture 07: Matrix Differentiation, Trace Techniques and Matrix Backpropagation

[Return to the research report](README.md)

## A.1. Definitions, notation and dimensions

A scalar loss $L:\mathbb R^{d\times k}\to\mathbb R$ depends on the entries of the weight matrix $W$. Throughout, all vectors are columns unless explicitly transposed.

| Symbol | Meaning | Dimension |
|---|---|---|
| $N$ | Number of samples | scalar |
| $d$ | Number of input features | scalar |
| $k$ | Hidden-layer width | scalar |
| $X$ | Input data | $N\times d$ |
| $W$ | Weight matrix | $d\times k$ |
| $v$ | Fixed output weights | $k\times 1$ |
| $y$ | Target vector | $N\times 1$ |
| $r$ | Prediction residual | $N\times 1$ |
| $G$ | Analytical matrix gradient | $d\times k$ |
| $E_{ij}$ | Matrix with a single unit entry at $(i,j)$ | $d\times k$ |
| $h$ | Positive finite-difference step | scalar |
| $\varepsilon$ | Machine epsilon | scalar |

By definition,

```math
G=\nabla_W L=
\begin{bmatrix}
\frac{\partial L}{\partial W_{11}}&\cdots&\frac{\partial L}{\partial W_{1k}}\\
\vdots&\ddots&\vdots\\
\frac{\partial L}{\partial W_{d1}}&\cdots&\frac{\partial L}{\partial W_{dk}}
\end{bmatrix}.
```

The total differential is

```math
dL=\sum_{i=1}^{d}\sum_{j=1}^{k}G_{ij}\,dW_{ij}.
```

For two matrices of the same shape, the diagonal entries of $G^\top dW$ are

```math
(G^\top dW)_{jj}=\sum_{i=1}^{d}G_{ij}\,dW_{ij}.
```

Summing over the diagonal yields

```math
\operatorname{tr}(G^\top dW)=\sum_{j=1}^{k}\sum_{i=1}^{d}G_{ij}\,dW_{ij}=dL.
```

This proves the gradient identification rule used in trace-based matrix differentiation.

## A.2. Central difference from the derivative definition

The forward and backward difference quotients are

```math
D_f(h)=\frac{f(x+h)-f(x)}{h},\qquad
D_b(h)=\frac{f(x)-f(x-h)}{h}.
```

If $f$ is differentiable at $x$, each converges to $f'(x)$ as $h\to0^+$.

Take their arithmetic mean:

```math
\begin{aligned}
D_c(h)&=\frac12[D_f(h)+D_b(h)]\\
&=\frac12\left[\frac{f(x+h)-f(x)}{h}+\frac{f(x)-f(x-h)}{h}\right]\\
&=\frac{f(x+h)-f(x)+f(x)-f(x-h)}{2h}\\
&=\frac{f(x+h)-f(x-h)}{2h}.
\end{aligned}
```

The denominator is the distance between the two evaluation points: $(x+h)-(x-h)=2h$. The average cancels the first-order truncation terms, as proved in A.4.

## A.3. From scalar differentiation to matrix differentiation

Define the scalar function $\phi(t)=L(W+tE_{ij})$. Write the perturbed matrix componentwise:

```math
U_{ab}(t)=W_{ab}+t(E_{ij})_{ab}.
```

Differentiate every entry:

```math
\frac{dU_{ab}}{dt}=(E_{ij})_{ab}=\begin{cases}1,&a=i,\ b=j,\\0,&\text{otherwise}.\end{cases}
```

Apply the multivariable chain rule:

```math
\begin{aligned}
\frac{d\phi}{dt}&=\sum_{a=1}^d\sum_{b=1}^k\frac{\partial L(U(t))}{\partial U_{ab}}\frac{dU_{ab}}{dt}\\
&=\sum_{a=1}^d\sum_{b=1}^k\frac{\partial L(U(t))}{\partial U_{ab}}(E_{ij})_{ab}\\
&=\frac{\partial L(U(t))}{\partial U_{ij}}.
\end{aligned}
```

At $t=0$, $U(0)=W$, therefore

```math
\phi'(0)=\frac{\partial L(W)}{\partial W_{ij}}.
```

Replace the scalar evaluations by their matrix definitions:

```math
\boxed{G_{ij}\approx D_{c,ij}(h)=\frac{L(W+hE_{ij})-L(W-hE_{ij})}{2h}.}
```

Repeat over all $dk$ coordinates to obtain the matrix estimator. Coordinate central differences require $2dk$ loss evaluations when evaluated without reuse.

## A.4. Taylor theorem and truncation-error proof

Assume $\phi$ has five continuous derivatives on an interval containing $[-h,h]$. Write the positive perturbation:

```math
\phi(h)=\phi(0)+h\phi'(0)+\frac{h^2}{2!}\phi''(0)+\frac{h^3}{3!}\phi'''(0)+\frac{h^4}{4!}\phi^{(4)}(0)+O(h^5).
```

Substitute $-h$ in the same Taylor formula. Because $(-h)^2=h^2$, $(-h)^3=-h^3$, and $(-h)^4=h^4$,

```math
\phi(-h)=\phi(0)-h\phi'(0)+\frac{h^2}{2!}\phi''(0)-\frac{h^3}{3!}\phi'''(0)+\frac{h^4}{4!}\phi^{(4)}(0)+O(h^5).
```

Subtract term by term:

```math
\begin{aligned}
\phi(h)-\phi(-h)
&=[\phi(0)-\phi(0)]\\
&+[h\phi'(0)+h\phi'(0)]\\
&+\left[\frac{h^2}{2}\phi''(0)-\frac{h^2}{2}\phi''(0)\right]\\
&+\left[\frac{h^3}{6}\phi'''(0)+\frac{h^3}{6}\phi'''(0)\right]\\
&+\left[\frac{h^4}{24}\phi^{(4)}(0)-\frac{h^4}{24}\phi^{(4)}(0)\right]+O(h^5)\\
&=2h\phi'(0)+\frac{h^3}{3}\phi'''(0)+O(h^5).
\end{aligned}
```

Divide every term by $2h$:

```math
\begin{aligned}
D_c(h)&=\frac{2h\phi'(0)}{2h}+\frac{h^3\phi'''(0)}{6h}+\frac{O(h^5)}{2h}\\
&=\phi'(0)+\frac{h^2}{6}\phi'''(0)+O(h^4).
\end{aligned}
```

Hence the signed truncation error is

```math
D_c(h)-\phi'(0)=\frac{h^2}{6}\phi'''(0)+O(h^4).
```

When the leading coefficient is nonzero and rounding is negligible, changing $h$ to $h/10$ reduces the leading term by $100$.

### A.4.1. Forward-difference comparison

```math
\begin{aligned}
\phi(h)-\phi(0)&=h\phi'(0)+\frac{h^2}{2}\phi''(0)+O(h^3),\\
D_f(h)&=\phi'(0)+\frac{h}{2}\phi''(0)+O(h^2).
\end{aligned}
```

Thus the forward method has first-order truncation while the central method has second-order truncation. These are asymptotic orders, not guaranteed nonzero leading terms.

### A.4.2. Explicit cubic example
Let $f(x)=x^3$, $x=2$. Analytical derivative:

```math
f'(x)=3x^2,\qquad f'(2)=12.
```

Using the binomial theorem,

```math
\begin{aligned}
f(2+h)&=8+12h+6h^2+h^3,\\
f(2-h)&=8-12h+6h^2-h^3,\\
D_c(h)&=\frac{24h+2h^3}{2h}=12+h^2.
\end{aligned}
```

Therefore the error is exactly $h^2$. For $h=0.1$, $f(2.1)=9.261$, $f(1.9)=6.859$, and

```math
D_c(0.1)=\frac{9.261-6.859}{0.2}=12.01.
```

For $h=0.01$, the exact-arithmetic estimate is $12.0001$. The errors are $0.01$ and $0.0001$, a factor of 100.

## A.5. Floating-point error and optimal step size

Suppose evaluated losses obey $\widehat\phi(\pm h)=\phi(\pm h)+\delta_\pm$, with $|\delta_\pm|\leq B\varepsilon$ locally. Ignoring additional arithmetic rounding in the quotient for this simplified model,

```math
\begin{aligned}
\widehat D_c(h)&=\frac{\widehat\phi(h)-\widehat\phi(-h)}{2h}\\
&=\frac{\phi(h)+\delta_+-\phi(-h)-\delta_-}{2h}\\
&=D_c(h)+\frac{\delta_+-\delta_-}{2h}.
\end{aligned}
```

By the triangle inequality,

```math
|\widehat D_c-D_c|\leq\frac{|\delta_+|+|\delta_-|}{2h}
\leq\frac{2B\varepsilon}{2h}=\frac{B\varepsilon}{h}.
```

The total error is bounded in this model by the sum of truncation and evaluation error:

```math
|\widehat D_c-\phi'(0)|\leq |D_c-\phi'(0)|+|\widehat D_c-D_c|
\leq Ah^2+\frac{B\varepsilon}{h},
```

where $A$ can be chosen as a local bound on the third derivative divided by six using Taylor's theorem. This simplified model does not explicitly account for rounded perturbations, denominator rounding or overflow/underflow.

For $A,B,\varepsilon>0$, let

```math
F(h)=Ah^2+B\varepsilon h^{-1}.
```

Differentiate:

```math
\begin{aligned}
F'(h)&=2Ah-B\varepsilon h^{-2},\\
0&=2Ah-\frac{B\varepsilon}{h^2},\\
2Ah&=\frac{B\varepsilon}{h^2},\\
2Ah^3&=B\varepsilon,\\
h^3&=\frac{B\varepsilon}{2A}.
\end{aligned}
```

Taking the positive cube root gives

```math
\boxed{h_*=\left(\frac{B\varepsilon}{2A}\right)^{1/3}.}
```

The second derivative is

```math
F''(h)=2A+2B\varepsilon h^{-3}>0.
```

Hence $F$ is strictly convex on $h>0$, so this stationary point is its unique global minimum. At the minimum, $B\varepsilon/h_*=2Ah_*^2$; the model's rounding contribution is twice its truncation contribution, not equal.

For forward difference, the analogous model $F_f(h)=A_fh+B_f\varepsilon/h$ yields

```math
F_f'(h)=A_f-B_f\varepsilon/h^2=0
\Rightarrow h_{*,f}=\sqrt{B_f\varepsilon/A_f}.
```

These formulas require nonzero positive leading coefficients. The quadratic central-difference control instead has zero exact truncation.

### A.5.1. Worked precision calculation
For illustration only, set $A=B=1$ in the central model:

```math
h_{*,32}=(1.1920929\times10^{-7}/2)^{1/3}\approx3.90625\times10^{-3},
```

```math
h_{*,64}=(2.2204460\times10^{-16}/2)^{1/3}\approx4.8062\times10^{-6}.
```

If $A$ and $B$ are unchanged between precisions, the step-size ratio is $(\varepsilon_{32}/\varepsilon_{64})^{1/3}=2^{29/3}\approx812.75$. These are illustrative model predictions, not fitted experimental optima. Machine epsilon is the gap from 1 to the next representable number; unit roundoff is half of it under round-to-nearest.

## A.6. Machine learning — linear network gradient by partial derivatives and trace

Let $\hat y=XWv$, $r=XWv-y$, and

```math
L=\frac1{2N}\sum_{n=1}^N r_n^2.
```

Expand each residual:

```math
r_n=\sum_{a=1}^d\sum_{b=1}^k X_{na}W_{ab}v_b-y_n.
```

Only the term with $a=i,b=j$ depends on $W_{ij}$:

```math
\frac{\partial r_n}{\partial W_{ij}}=X_{ni}v_j.
```

Apply the chain rule:

```math
\begin{aligned}
\frac{\partial L}{\partial W_{ij}}
&=\frac1{2N}\sum_{n=1}^N 2r_n\frac{\partial r_n}{\partial W_{ij}}\\
&=\frac1N\sum_{n=1}^N r_nX_{ni}v_j\\
&=\frac{v_j}{N}\sum_{n=1}^N X_{ni}r_n\\
&=\left(\frac1N X^\top rv^\top\right)_{ij}.
\end{aligned}
```

Therefore $G=X^\top rv^\top/N$.

Independently derive the same formula using trace. Since $X,v,y$ are fixed, $dr=X(dW)v$. The product rule gives

```math
\begin{aligned}
dL&=\frac1{2N}d(r^\top r)\\
&=\frac1{2N}[(dr)^\top r+r^\top dr]\\
&=\frac1N r^\top dr\\
&=\frac1N r^\top X(dW)v.
\end{aligned}
```

The two product-rule terms are equal because each is a scalar and the transpose of the other. A scalar equals its trace, and cyclic trace permits rotation of compatible factors:

```math
\begin{aligned}
dL&=\frac1N\operatorname{tr}(r^\top X(dW)v)\\
&=\operatorname{tr}\left(\frac1N vr^\top X\,dW\right)\\
&=\operatorname{tr}\left[\left(\frac1N X^\top rv^\top\right)^\top dW\right].
\end{aligned}
```

Compare with $dL=\operatorname{tr}(G^\top dW)$ for arbitrary $dW$ to obtain the same gradient. Dimensions: $(d\times N)(N\times1)(1\times k)=d\times k$.

### A.6.1. Exactness of central differences for quadratic loss
Let $q=XE_{ij}v=X_{:i}v_j$. Then

```math
r(W+hE_{ij})=r+hq,\quad r(W-hE_{ij})=r-hq.
```

Expand the squared norms:

```math
\begin{aligned}
L_+&=\frac{r^\top r+hr^\top q+hq^\top r+h^2q^\top q}{2N}\\
&=\frac{r^\top r+2hr^\top q+h^2q^\top q}{2N},\\
L_-&=\frac{r^\top r-2hr^\top q+h^2q^\top q}{2N}.
\end{aligned}
```

Therefore

```math
\begin{aligned}
L_+-L_-&=\frac{4hr^\top q}{2N}=\frac{2hr^\top q}{N},\\
D_c(h)&=\frac{2hr^\top q}{2hN}=\frac{r^\top q}{N}=G_{ij}.
\end{aligned}
```

For forward difference,

```math
\begin{aligned}
D_f(h)&=\frac{L_+-L(W)}{h}\\
&=\frac{2hr^\top q+h^2q^\top q}{2Nh}\\
&=G_{ij}+\frac{h}{2N}q^\top q.
\end{aligned}
```

The central result is exact in real arithmetic for every $h>0$; floating-point rounding may still create error.

### A.6.2. Full 2-by-2 numerical example

```math
X=I_2,\quad W=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
v=\begin{bmatrix}1\\1\end{bmatrix},\quad
y=\begin{bmatrix}1\\3\end{bmatrix},\quad N=2.
```

```math
XWv=\begin{bmatrix}1(1)+2(1)\\3(1)+4(1)\end{bmatrix}
=\begin{bmatrix}3\\7\end{bmatrix},\quad
r=\begin{bmatrix}2\\4\end{bmatrix}.
```

```math
L(W)=\frac14(2^2+4^2)=5.
```

```math
G=\frac12 I_2
\begin{bmatrix}2\\4\end{bmatrix}
\begin{bmatrix}1&1\end{bmatrix}
=\frac12\begin{bmatrix}2&2\\4&4\end{bmatrix}
=\begin{bmatrix}1&1\\2&2\end{bmatrix}.
```

For $W_{12}=2$, let $h=0.1$, $E_{12}=\begin{bmatrix}0&1\\0&0\end{bmatrix}$.

```math
W_+=\begin{bmatrix}1&2.1\\3&4\end{bmatrix},\qquad
W_-=\begin{bmatrix}1&1.9\\3&4\end{bmatrix}.
```

```math
r_+=\begin{bmatrix}2.1\\4\end{bmatrix},\quad
r_-=\begin{bmatrix}1.9\\4\end{bmatrix}.
```

```math
L_+=\frac{4.41+16}{4}=5.1025,\qquad
L_-=\frac{3.61+16}{4}=4.9025.
```

```math
D_c=\frac{5.1025-4.9025}{0.2}=1,\qquad
D_f=\frac{5.1025-5}{0.1}=1.025.
```

Repeat the same steps for every coordinate:

| Coordinate | Positive loss | Negative loss | Central estimate | Analytical gradient |
|---|---:|---:|---:|---:|
| $(1,1)$ | 5.1025 | 4.9025 | 1 | 1 |
| $(1,2)$ | 5.1025 | 4.9025 | 1 | 1 |
| $(2,1)$ | 5.2025 | 4.8025 | 2 | 2 |
| $(2,2)$ | 5.2025 | 4.8025 | 2 | 2 |

Thus $G_{\mathrm{FD}}=G$ in exact arithmetic.

## A.7. Deep learning — nonlinear matrix backpropagation

Define the forward pass:

```math
Z=XW,\quad A=\tanh(Z),\quad \hat y=Av,\quad r=\hat y-y,\quad L=\frac{r^\top r}{2N}.
```

### A.7.1. Derive the activation derivative
From $\tanh z=(e^z-e^{-z})/(e^z+e^{-z})$, set $p=e^z-e^{-z}$ and $q=e^z+e^{-z}$. Then $p'=q$ and $q'=p$. The quotient rule yields

```math
\frac{d}{dz}\tanh z=\frac{q^2-p^2}{q^2}=1-\left(\frac pq\right)^2=1-\tanh^2z.
```

### A.7.2. Chain rule through every layer

```math
\frac{\partial L}{\partial r_n}=\frac{r_n}{N},\qquad
r_n=\sum_{j=1}^k A_{nj}v_j-y_n.
```

```math
\frac{\partial r_n}{\partial A_{nj}}=v_j
\quad\Rightarrow\quad
\frac{\partial L}{\partial A_{nj}}=\frac{r_nv_j}{N}.
```

Since $A_{nj}=\tanh Z_{nj}$,

```math
\frac{\partial L}{\partial Z_{nj}}=\frac{r_nv_j}{N}(1-A_{nj}^2)=\Delta_{nj}.
```

Expand $Z_{nj}=\sum_{i=1}^d X_{ni}W_{ij}$, so

```math
\frac{\partial Z_{nj}}{\partial W_{ij}}=X_{ni}.
```

Sum all paths from $W_{ij}$ to the scalar loss:

```math
\begin{aligned}
G_{ij}&=\sum_{n=1}^N\frac{\partial L}{\partial Z_{nj}}\frac{\partial Z_{nj}}{\partial W_{ij}}\\
&=\frac1N\sum_{n=1}^N r_nv_j(1-A_{nj}^2)X_{ni}.
\end{aligned}
```

Recognize the matrix product:

```math
\Delta=\frac{rv^\top}{N}\odot(1-A\odot A),\qquad
\boxed{G=X^\top\Delta}.
```

The operator $\odot$ denotes elementwise multiplication, not a matrix product.

### A.7.3. Independent trace proof

```math
dZ=X\,dW,\quad dA=(1-A\odot A)\odot dZ,\quad dr=(dA)v.
```

```math
\begin{aligned}
dL&=r^\top(dA)v/N\\
&=\sum_{n,j}\frac{r_nv_j}{N}(1-A_{nj}^2)dZ_{nj}\\
&=\sum_{n,j}\Delta_{nj}dZ_{nj}\\
&=\operatorname{tr}(\Delta^\top dZ)\\
&=\operatorname{tr}(\Delta^\top XdW)\\
&=\operatorname{tr}[(X^\top\Delta)^\top dW].
\end{aligned}
```

Hence the trace and componentwise derivations agree.

### A.7.4. Full worked nonlinear network
Use

```math
X=\begin{bmatrix}1&2\\0&1\end{bmatrix},\quad
W=\begin{bmatrix}0.2&-0.4\\0.5&0.1\end{bmatrix},\quad
v=\begin{bmatrix}1\\-0.5\end{bmatrix},\quad
y=\begin{bmatrix}0.3\\-0.2\end{bmatrix}.
```

Step 1 — matrix multiplication:

```math
Z=\begin{bmatrix}
1(0.2)+2(0.5)&1(-0.4)+2(0.1)\\
0(0.2)+1(0.5)&0(-0.4)+1(0.1)
\end{bmatrix}=
\begin{bmatrix}1.2&-0.2\\0.5&0.1\end{bmatrix}.
```

Step 2 — apply the activation to each entry:

```math
A\approx\begin{bmatrix}0.83365461&-0.19737532\\0.46211716&0.09966799\end{bmatrix}.
```

Step 3 — calculate predictions:

```math
\hat y\approx\begin{bmatrix}
0.83365461+(-0.19737532)(-0.5)\\
0.46211716+0.09966799(-0.5)
\end{bmatrix}
=\begin{bmatrix}0.93234227\\0.41228316\end{bmatrix}.
```

Step 4 — subtract targets:

```math
r\approx\begin{bmatrix}0.63234227\\0.61228316\end{bmatrix}.
```

Step 5 — calculate scalar loss:

```math
L=\frac{0.63234227^2+0.61228316^2}{4}\approx0.1936868527.
```

Step 6 — calculate the gradient with respect to activation:

```math
\frac{rv^\top}{2}\approx\begin{bmatrix}
0.31617113&-0.15808557\\
0.30614158&-0.15307079
\end{bmatrix}.
```

Step 7 — calculate the elementwise activation derivative:

```math
1-A\odot A\approx\begin{bmatrix}0.30502000&0.96104298\\0.78644773&0.99006629\end{bmatrix}.
```

Step 8 — multiply corresponding entries:

```math
\Delta\approx\begin{bmatrix}
0.31617113(0.30502000)&-0.15808557(0.96104298)\\
0.30614158(0.78644773)&-0.15307079(0.99006629)
\end{bmatrix}
\approx\begin{bmatrix}0.09643852&-0.15192702\\0.24076435&-0.15155023\end{bmatrix}.
```

Step 9 — multiply by the transposed input:

```math
\begin{aligned}
G&=\begin{bmatrix}1&0\\2&1\end{bmatrix}\Delta\\
&\approx\begin{bmatrix}
1(0.09643852)+0(0.24076435)&1(-0.15192702)+0(-0.15155023)\\
2(0.09643852)+1(0.24076435)&2(-0.15192702)+1(-0.15155023)
\end{bmatrix}\\
&\approx\begin{bmatrix}0.09643852&-0.15192702\\0.43364139&-0.45540428\end{bmatrix}.
\end{aligned}
```

All displayed intermediate values are rounded; numerical verification uses unrounded float64 calculations.

Step 10 — verify coordinate $(1,2)$ with central differences. Set $h=0.01$:

```math
W_+=\begin{bmatrix}0.2&-0.39\\0.5&0.1\end{bmatrix},
\quad W_-=\begin{bmatrix}0.2&-0.41\\0.5&0.1\end{bmatrix}.
```

Their preactivations differ only at the first row, second column:

```math
Z_+=\begin{bmatrix}1.2&-0.19\\0.5&0.1\end{bmatrix},\qquad
Z_-=\begin{bmatrix}1.2&-0.21\\0.5&0.1\end{bmatrix}.
```

Explicit perturbed loss calculation:

```math
L_\pm=\frac14\left[(\tanh(1.2)-0.5\tanh(-0.2\pm0.01)-0.3)^2+
(\tanh(0.5)-0.5\tanh(0.1)+0.2)^2\right].
```

Numerically $L_+\approx0.192170423676445$ and $L_-\approx0.195208829155250$.

```math
\begin{aligned}
D_c(0.01)&=\frac{0.192170423676445-0.195208829155250}{0.02}\\
&\approx-0.1519202739403.
\end{aligned}
```

The analytical derivative is approximately $-0.1519270246588$, so the absolute error is approximately $6.750723\times10^{-6}$.

| $h$ | $L_+$ | $L_-$ | Central estimate | Absolute coordinate error |
|---:|---:|---:|---:|---:|
| 0.1 | 0.178837404833 | 0.209088496200 | -0.151255456834 | 6.715678e-4 |
| 0.01 | 0.192170423676 | 0.195208829155 | -0.151920273940 | 6.750723e-6 |
| 0.001 | 0.193534953468 | 0.193838807383 | -0.151926957152 | 6.751075e-8 |

These additional worked-example values were computed numerically. They are not the 20-seed aggregate results from the original experiment.

## A.8. Third derivative of the nonlinear scalar control
Let $a=\tanh w$ and $L(w)=a^2/2$. From A.7.1, $a'=1-a^2$.

```math
L'=aa'=a(1-a^2)=a-a^3.
```

```math
\begin{aligned}
L''&=a'-3a^2a'\\
&=(1-3a^2)(1-a^2)\\
&=1-a^2-3a^2+3a^4\\
&=1-4a^2+3a^4.
\end{aligned}
```

```math
\begin{aligned}
L'''&=-8aa'+12a^3a'\\
&=(-8a+12a^3)(1-a^2).
\end{aligned}
```

At $w=0.5$, $a\approx0.4621171573$, $L'\approx0.3634309907$, and $L'''\approx-1.9761097819$. Thus the leading signed central truncation error is approximately

```math
\frac{L'''}{6}h^2\approx-0.3293516303h^2.
```

For $h=0.01$ this predicts approximately $-3.2935163\times10^{-5}$ before higher-order and rounding terms.

## A.9. Relative gradient error, experimental convergence and interpretation

The Frobenius norm of an error matrix $M$ is obtained by summing squared entries and taking the square root:

```math
\|M\|_F=\sqrt{\sum_{i=1}^d\sum_{j=1}^k M_{ij}^2}.
```

The experiment uses

```math
e(h)=\frac{\|G_{\mathrm{FD}}(h)-G_{\mathrm{ref}}\|_F}{\max(\|G_{\mathrm{ref}}\|_F,10^{-30})}.
```

For an illustrative example (not aggregate data), take

```math
G_{\mathrm{ref}}=\begin{bmatrix}1&1\\2&2\end{bmatrix},\qquad
G_{\mathrm{FD}}=\begin{bmatrix}1.01&0.99\\2.02&1.98\end{bmatrix}.
```

```math
G_{\mathrm{FD}}-G_{\mathrm{ref}}=\begin{bmatrix}0.01&-0.01\\0.02&-0.02\end{bmatrix}.
```

```math
\|G_{\mathrm{FD}}-G_{\mathrm{ref}}\|_F
=\sqrt{0.0001+0.0001+0.0004+0.0004}=\sqrt{0.001}.
```

```math
\|G_{\mathrm{ref}}\|_F=\sqrt{1+1+4+4}=\sqrt{10},\quad
e=\sqrt{0.001/10}=0.01.
```

The relative gradient error is 1%.

Estimate the empirical convergence order $p$ when $e(h)\approx Ch^p$:

```math
\frac{e(h_1)}{e(h_2)}\approx\left(\frac{h_1}{h_2}\right)^p.
```

Taking logarithms and isolating $p$:

```math
p\approx\frac{\log(e(h_1)/e(h_2))}{\log(h_1/h_2)}.
```

The reported float64 tanh central-difference median errors at $h=10^{-2}$ and $h=10^{-3}$ are $6.8176\times10^{-5}$ and $6.8190\times10^{-7}$. Therefore

```math
p\approx\frac{\log(6.8176\times10^{-5}/(6.8190\times10^{-7}))}{\log(10)}
\approx1.99991.
```

This is consistent with second-order convergence over that interval. The observed best grid points are $10^{-2}$ for float32 and $10^{-5}$ for float64; these depend on the loss, inputs, grid and hardware. At very small steps, the error rises or plateaus due to limited representability and cancellation.

## A.10. Code correspondence, verification and limitations

| Mathematical operation | NumPy expression |
|---|---|
| $Z=XW$ | X @ W |
| $A=\tanh Z$ | np.tanh(z) |
| $r=Av-y$ | a @ v - y |
| $L=r^\top r/(2N)$ | np.mean(r * r) / 2 |
| $rv^\top/N$ | r[:, None] * v[None, :] / N |
| $1-A\odot A$ | 1 - a * a |
| $G=X^\top\Delta$ | X.T @ delta |
| $W+hE_{ij}$ | p = W.copy(); p[ij] += h |
| $W-hE_{ij}$ | m = W.copy(); m[ij] -= h |
| $D_{c,ij}$ | (fp - fm) / (2 * h) |

The original experiment compared analytic gradients with PyTorch reverse-mode automatic differentiation in float64 using 80 model/dtype/seed combinations, then performed the 2,560 finite-difference measurements. See [experiment.py](experiment.py), [results_excerpt.csv](results_excerpt.csv) and the [research report](README.md). The additional nonlinear worked example above was calculated with NumPy independently; it is not a new large-scale benchmark.

The proofs assume locally smooth objectives; they do not apply unchanged at nondifferentiable points. The simplified error model assumes bounded absolute loss evaluation error, and the optimum derived from it is not a universal hyperparameter. The experiments involve small deterministic synthetic networks, not full Transformer training. Future work may study adaptive coordinate steps and Richardson extrapolation with separately validated evaluation budgets.
