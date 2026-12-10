# Experiment 01 — Numerical Stability of Matrix Gradient Estimation

Lecture 07: Matrix Differentiation, Trace Techniques and Matrix Backpropagation

**[Detailed Mathematical Calculations and Derivations (English)](MATHEMATICAL_DERIVATIONS.md)** — complete intermediate algebra, proofs, matrix calculations and worked numerical examples.

## Abstract
This controlled numerical study examines truncation, cancellation and finite-precision error in coordinate-wise matrix gradient estimation. Across 20 deterministic random seeds, two models, two dtypes, two difference schemes and 16 step sizes, 2,560 relative Frobenius error measurements were executed in NumPy 2.3.5 and PyTorch 2.10.0 CPU. Analytic and automatic gradients agreed to a maximum absolute discrepancy of 8.88e-16. For the tanh network, central differences attained median relative errors of 7.48e-5 (float32, h=0.01) and 7.96e-11 (float64, h=1e-5). Smaller steps eventually degraded accuracy. A quadratic control separates rounding effects from nonlinear truncation. This is a reproducible educational numerical study, not a claim of a novel published algorithm.

## 1. Mathematical definition and symbols
Let $W\in\mathbb R^{d\times k}$, $L:\mathbb R^{d\times k}\to\mathbb R$ and $E_{ij}=e_i e_j^\top$ be the matrix with one at coordinate $(i,j)$ and zero elsewhere. The gradient $G=\nabla_W L$ has entries $G_{ij}=\partial L/\partial W_{ij}$. The Frobenius inner product is

```math
\langle A,B\rangle_F=\operatorname{tr}(A^\top B)=\sum_{i,j}A_{ij}B_{ij}.
```

The differential satisfies $dL=\langle G,dW\rangle_F$. Here $h>0$ is the coordinate perturbation, $\varepsilon$ denotes machine epsilon, $N$ is sample count, $d$ input dimension, $k$ hidden width, $X$ input matrix, $y$ target vector, and $v$ fixed output weights.

## 2. Research question and hypothesis
Does decreasing the finite-difference step always improve gradient accuracy? H1: nonlinear central differences exhibit second-order truncation at sufficiently large steps and a rounding-dominated regime at very small steps. H2: float64 permits smaller useful steps than float32. H3: the quadratic control has zero central truncation in exact arithmetic.

## 3. Step-by-step mathematical derivation
Define $\phi(t)=L(W+tE_{ij})$. Chain rule:

```math
\phi'(t)=\sum_{a=1}^d\sum_{b=1}^k
\frac{\partial L(W+tE_{ij})}{\partial W_{ab}}(E_{ij})_{ab}.
```

Only one summand survives, hence

```math
\phi'(0)=G_{ij}.
```

Assuming five continuous directional derivatives locally, Taylor expansion gives

```math
\phi(h)=\phi(0)+h\phi'(0)+\frac{h^2}{2}\phi''(0)+\frac{h^3}{6}\phi'''(0)+\frac{h^4}{24}\phi^{(4)}(0)+O(h^5).
```

```math
\phi(-h)=\phi(0)-h\phi'(0)+\frac{h^2}{2}\phi''(0)-\frac{h^3}{6}\phi'''(0)+\frac{h^4}{24}\phi^{(4)}(0)+O(h^5).
```

Subtract: the constant, quadratic and fourth-order terms cancel.

```math
\phi(h)-\phi(-h)=2h\phi'(0)+\frac{h^3}{3}\phi'''(0)+O(h^5).
```

Divide by $2h$:

```math
D_c(h)=\frac{L(W+hE_{ij})-L(W-hE_{ij})}{2h}
=G_{ij}+\frac{h^2}{6}\phi'''(0)+O(h^4).
```

For forward difference, subtract $\phi(0)$ from the positive Taylor expansion and divide by $h$:

```math
D_f(h)=\frac{\phi(h)-\phi(0)}{h}
=G_{ij}+\frac{h}{2}\phi''(0)+O(h^2).
```

Thus central truncation is $O(h^2)$, forward truncation $O(h)$. These are upper-order statements; leading coefficients may vanish.

### 3.1 Proof of error balance
Write computed function values as $\widehat\phi(\pm h)=\phi(\pm h)+\delta_\pm$. If $|\delta_\pm|\le B\varepsilon$, then

```math
\widehat D_c-D_c=\frac{\delta_+-\delta_-}{2h},\qquad
|\widehat D_c-D_c|\le \frac{B\varepsilon}{h}.
```

Under bounded local derivatives, the triangle inequality yields a model

```math
F(h)=Ah^2+\frac{B\varepsilon}{h}.
```

Here $A$ can bound the third derivative contribution locally, and $B$ includes function evaluation scale and accumulated errors. This model abstracts additional arithmetic and perturbation rounding; it is not a universal exact error law.

```math
F'(h)=2Ah-\frac{B\varepsilon}{h^2}=0
\Rightarrow 2Ah^3=B\varepsilon
\Rightarrow h_*=\left(\frac{B\varepsilon}{2A}\right)^{1/3}.
```

```math
F''(h)=2A+\frac{2B\varepsilon}{h^3}>0
```

for positive $A,B,\varepsilon,h$. Thus this model has a unique positive minimizer. Similarly, minimizing $Ah+B\varepsilon/h$ for forward differences gives $h_*=\sqrt{B\varepsilon/A}$. If $A=0$ these balances do not apply. IEEE binary32 and binary64 machine epsilons are approximately $1.19209\times10^{-7}$ and $2.22045\times10^{-16}$. Unit roundoff is half epsilon under rounding to nearest.

## 4. Machine learning: quadratic linear network and trace proof
Let $X\in\mathbb R^{N\times d}$, $W\in\mathbb R^{d\times k}$, $v\in\mathbb R^k$, $y\in\mathbb R^N$, and $r=XWv-y$.

```math
L(W)=\frac{1}{2N}r^\top r.
```

Since $dr=X(dW)v$,

```math
dL=\frac{1}{2N}(dr^\top r+r^\top dr)=\frac{1}{N}r^\top X(dW)v.
```

Use cyclic trace:

```math
dL=\frac1N\operatorname{tr}(vr^\top X\,dW)
=\operatorname{tr}\left(\left[\frac1N X^\top rv^\top\right]^\top dW\right).
```

Hence

```math
\boxed{G=\frac1N X^\top rv^\top.}
```

For a coordinate direction let $q=XE_{ij}v=v_j X_{:i}$. Then

```math
L(W\pm hE_{ij})=\frac{1}{2N}(r\pm hq)^\top(r\pm hq)
=\frac{r^\top r\pm 2h r^\top q+h^2 q^\top q}{2N}.
```

Subtract and divide by $2h$:

```math
D_c(h)=\frac{r^\top q}{N}=\frac{v_j X_{:i}^\top r}{N}=G_{ij}.
```

Thus central difference is exact for quadratic losses in real arithmetic for any nonzero $h$. Forward difference instead adds $h q^\top q/(2N)$.

### Worked numerical example
Take $N=2$, $X=I_2$, $W=\begin{bmatrix}1&2\\3&4\end{bmatrix}$, $v=(1,1)^\top$, $y=(1,3)^\top$. Then $r=(2,4)^\top$, $L=5$, and $G=\begin{bmatrix}1&1\\2&2\end{bmatrix}$. For coordinate $(1,2)$ and $h=0.1$, $q=(1,0)^\top$. The perturbed losses are $(2.1^2+4^2)/4=5.1025$ and $(1.9^2+4^2)/4=4.9025$. Central difference is $(5.1025-4.9025)/0.2=1$, equal to the analytic gradient. Forward difference is $1.025$.

## 5. Deep learning: nonlinear matrix backpropagation
Define $Z=XW$, $A=\tanh Z$, $\hat y=Av$, $r=\hat y-y$, $L=r^\top r/(2N)$.

```math
\frac{\partial L}{\partial r_n}=\frac{r_n}{N},\quad
\frac{\partial r_n}{\partial A_{nj}}=v_j,\quad
\frac{\partial A_{nj}}{\partial Z_{nj}}=1-A_{nj}^2,\quad
\frac{\partial Z_{nj}}{\partial W_{ij}}=X_{ni}.
```

Multiplication by the chain rule and summation over examples:

```math
G_{ij}=\frac1N\sum_{n=1}^N r_n v_j(1-A_{nj}^2)X_{ni}.
```

Define $\Delta=(rv^\top/N)\odot(1-A\odot A)$. Then

```math
\boxed{G=X^\top\Delta.}
```

Differential verification: $dZ=X\,dW$, $dA=(1-A\odot A)\odot dZ$, $dL=\langle\Delta,dZ\rangle_F=\operatorname{tr}(\Delta^\top X dW)=\langle X^\top\Delta,dW\rangle_F$.

### Worked scalar nonlinear example
With $N=d=k=1$, $X=v=1$, $y=0$, $W=w$, $L=\tfrac12\tanh^2 w$. Let $a=\tanh w$ and $a'=1-a^2$. Then

```math
L'=a(1-a^2),\quad L''=(1-3a^2)(1-a^2),\quad
L'''=(-8a+12a^3)(1-a^2).
```

The final line follows by expanding $L''=1-4a^2+3a^4$ and differentiating. At $w=0.5$, $a\approx0.462117$, $L'\approx0.363431$, $L'''\approx-1.976110$ (rounded). The leading central error is $h^2L'''/6$, so reducing $h$ tenfold reduces this leading error by a factor of 100 before rounding dominates.

## 6. NumPy implementation and code correspondence
In experiment.py, z = X @ W implements $Z=XW$; a = np.tanh(z) implements $A$; r = a @ v - y implements residuals; mean(r*r)/2 is $L$; delta = r[:,None]*v[None,:]/N forms the outer product; delta *= (1-a*a) applies the activation derivative; X.T @ delta is $G$. Coordinate perturbations copy W to avoid mutation and add/subtract h at ij. The finite-difference quotient implements section 3. The loss function currently also computes the analytic gradient when evaluating perturbed losses; this is redundant and no runtime-efficiency claims are made.

## 7. PyTorch verification
Compute the same scalar loss in float64, set requires_grad=True on W and invoke backward. For float32 trials the reference is computed at the same quantized inputs promoted to float64. Check np.allclose with rtol=atol=1e-12. All 80 model/dtype/seed checks passed. Maximum absolute analytic/autograd discrepancy: 8.881784197001252e-16. This is evidence of local implementation agreement, not proof of correct backpropagation for arbitrary architectures.

## 8. Experimental design
Twenty seeds 0–19; independent standard-normal arrays with shapes W=(4,3), X=(16,4), y=(16,), v=(3,). Both model variants share arrays per seed. Sweep h=10^-1 through 10^-16; float32 and float64; forward and central. Relative error is

```math
e=\frac{\|G_{\rm FD}-G_{\rm analytic64}\|_F}{\max(\|G_{\rm analytic64}\|_F,10^{-30})}.
```

Aggregate median and first/third quartiles over seeds. There are 20*2*2*2*16=2560 error measurements. The script writes raw_results.csv, summary.csv and two log-log PNG figures. The committed results excerpt records measured medians for the nonlinear model; rerunning generates the complete data and figures. No training or real-world dataset is involved.

## 9. Results and interpretation
| Model | Precision | Scheme | Best tested h | Minimum median relative error |
|---|---|---|---:|---:|
| linear | float32 | forward | 1e-3 | 4.2493938e-4 |
| linear | float32 | central | 1e-1 | 1.2580836e-6 |
| linear | float64 | forward | 1e-7 | 4.4510401e-8 |
| linear | float64 | central | 1e-1 | 2.4638220e-15 |
| tanh | float32 | forward | 1e-3 | 8.6784367e-4 |
| tanh | float32 | central | 1e-2 | 7.4837376e-5 |
| tanh | float64 | forward | 1e-7 | 6.4092954e-8 |
| tanh | float64 | central | 1e-5 | 7.9572378e-11 |

For float64 tanh central differences, median errors at h=0.1, 0.01, 0.001 and 0.0001 are 6.6805e-3, 6.8176e-5, 6.8190e-7 and 6.8183e-9, consistent with the predicted second-order regime. The error rises to 4.5647e-10 at h=1e-6 and 1.8193 at h=1e-16. Float32 central reaches median relative error 1 at h=1e-8, consistent with perturbations and/or losses becoming indistinguishable; error 1 alone does not establish that every coordinate is zero. The quadratic control is most accurate at the largest tested central step, consistent with exact cancellation of truncation. H1–H3 are supported within these settings. No significance test or generalization guarantee is claimed.

![Measured median errors](tanh_error.svg)

## 10. Limitations and future research
The architecture is small, smooth, synthetic and CPU-only. ReLU kink points, mixed precision, dropout, batch normalization, attention and large-scale losses require separate experiments. Absolute steps ignore coordinate scale. The central optimum is chosen retrospectively from a discrete grid and is not an independently validated adaptive policy. Coordinate-wise differences need 2dk loss evaluations, making them expensive for large models. A future study should compare directional finite differences against gradient inner products, scale-aware steps, Richardson extrapolation and Hessian-vector product checks, including deterministic Transformer blocks. The next research question is whether a local error estimator can choose h with fewer loss evaluations without access to the analytic gradient.

## Reproduction
Run python experiment.py with NumPy, PyTorch and matplotlib installed. The observed environment was NumPy 2.3.5 and PyTorch 2.10.0+cpu; platform differences can affect rounding. See results_excerpt.csv for the reported median curve. Relevant background: Nicholas Higham, Accuracy and Stability of Numerical Algorithms (2nd ed., SIAM, 2002); Andreas Griewank and Andrea Walther, Evaluating Derivatives (2nd ed., SIAM, 2008). These are background reading, not sources of the measured results.
