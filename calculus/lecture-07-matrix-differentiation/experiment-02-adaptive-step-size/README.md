# Experiment 02 — Adaptive Step-Size Selection for Numerically Stable Matrix Gradient Estimation

## Abstract

This controlled numerical study examines whether a reference-free perturbation selector improves finite-difference directional-gradient checks. It derives central differences, the truncation–rounding trade-off, Richardson extrapolation, matrix directional derivatives, and Hessian-vector products (HVPs), and tests an elementwise exponential matrix loss and a small single-head self-attention loss. Eight independent synthetic matrix/input/direction draws (seed 42) are evaluated in FP64, FP32, and CPU BF16 autocast (attention only). The adaptive selector reduces median absolute error relative to the fixed h=0.0001 baseline in all tested settings. Richardson improves several conditions but worsens FP64 attention and BF16 attention relative to adaptive central differences. The study is a reproducible pilot, not a claim of a novel or universally optimal algorithm.

## 1. Mathematical definitions and symbols

| Symbol | Meaning |
|---|---|
| $W\in\mathbb R^{d\times k}$ | Parameter matrix |
| $V$ | Perturbation direction, normalized to Frobenius norm one |
| $L(W)$ | Scalar differentiable loss |
| $G=\nabla_W L$ | Matrix of first partial derivatives |
| $h>0$ | Perturbation magnitude, not a training learning rate |
| $\phi(t)=L(W+tV)$ | Scalar restriction of the loss |
| $D(h)$ | Central finite-difference derivative |
| $R(h)$ | Richardson-extrapolated derivative |
| $\epsilon$ | Machine epsilon (spacing at one) |
| $H$ | Hessian with respect to vectorized parameters |
| $q>1$ | Ratio between consecutive step sizes |

## 2. Directional derivative and trace identity

For arbitrary changes in the entries of the matrix,

```math
dL=\sum_{i=1}^{d}\sum_{j=1}^{k}\frac{\partial L}{\partial W_{ij}}dW_{ij}.
```

Define $G_{ij}=\partial L/\partial W_{ij}$. Expanding the trace,

```math
\begin{aligned}
\operatorname{tr}(G^\top dW)
&=\sum_{j=1}^k(G^\top dW)_{jj}\\
&=\sum_{j=1}^k\sum_{i=1}^d G_{ij}dW_{ij}=dL.
\end{aligned}
```

For $U(t)=W+tV$, each entry satisfies $dU_{ij}/dt=V_{ij}$. The chain rule gives

```math
\begin{aligned}
\phi'(t)&=\sum_{i,j}\frac{\partial L(U(t))}{\partial U_{ij}}\frac{dU_{ij}}{dt}\\
&=\sum_{i,j}G_{ij}(U(t))V_{ij},\\
\phi'(0)&=\operatorname{tr}(G^\top V)=\langle G,V\rangle_F.
\end{aligned}
```

Setting $V=E_{ij}$ (one at entry i,j and zero elsewhere) retrieves one gradient entry. Using all coordinate directions reconstructs the gradient. A random unit direction instead checks one projection; passing a few such checks does not prove all entries are correct.

## 3. Central difference: complete derivation

Assume seven continuous derivatives locally. Taylor expansion on either side yields

```math
\begin{aligned}
\phi(h)&=\phi(0)+h\phi'(0)+\frac{h^2}{2}\phi''(0)+\frac{h^3}{6}\phi'''(0)
+\frac{h^4}{24}\phi^{(4)}(0)+\frac{h^5}{120}\phi^{(5)}(0)
+\frac{h^6}{720}\phi^{(6)}(0)+O(h^7),\\
\phi(-h)&=\phi(0)-h\phi'(0)+\frac{h^2}{2}\phi''(0)-\frac{h^3}{6}\phi'''(0)
+\frac{h^4}{24}\phi^{(4)}(0)-\frac{h^5}{120}\phi^{(5)}(0)
+\frac{h^6}{720}\phi^{(6)}(0)+O(h^7).
\end{aligned}
```

Subtract: all even powers cancel, and each odd term doubles.

```math
\phi(h)-\phi(-h)=2h\phi'(0)+\frac{h^3}{3}\phi'''(0)+\frac{h^5}{60}\phi^{(5)}(0)+O(h^7).
```

Divide by the distance between the perturbed points, $2h$:

```math
\boxed{D(h)=\frac{\phi(h)-\phi(-h)}{2h}=\phi'(0)+\frac{h^2}{6}\phi'''(0)+\frac{h^4}{120}\phi^{(5)}(0)+O(h^6).}
```

The leading truncation term is quadratic in h. Smaller h reduces truncation, but it can amplify floating-point error.

## 4. Adaptive step-size selection

Suppose the two loss evaluations have additive errors $\delta_+$ and $\delta_-$ bounded in magnitude by $B\epsilon$. Then

```math
\begin{aligned}
\widehat D(h)&=\frac{\phi(h)+\delta_+-\phi(-h)-\delta_-}{2h}\\
&=D(h)+\frac{\delta_+-\delta_-}{2h},\\
|\widehat D(h)-D(h)|&\leq\frac{|\delta_+|+|\delta_-|}{2h}\leq\frac{B\epsilon}{h}.
\end{aligned}
```

Under this simplified error model with positive local truncation coefficient A,

```math
F(h)=Ah^2+\frac{B\epsilon}{h}.
```

Differentiate and solve for the stationary point:

```math
\begin{aligned}
F'(h)&=2Ah-B\epsilon h^{-2},\\
0&=2Ah-\frac{B\epsilon}{h^2},\\
2Ah^3&=B\epsilon,\\
\boxed{h_*}&=\boxed{\left(\frac{B\epsilon}{2A}\right)^{1/3}}.
\end{aligned}
```

Since $F''(h)=2A+2B\epsilon/h^3>0$ for every positive h, the stationary point is the unique global minimum of this model. At that point the rounding contribution is twice the truncation contribution. If A vanishes, this balance no longer applies.

For illustration, with A=B=1, FP32 epsilon is approximately 1.1921e-7 and h* is 0.00390625. FP64 epsilon is approximately 2.2204e-16 and h* is 0.0000048062. These are model predictions, not measured optimum steps.

### 4.1 Reference-free estimator

The true derivative and A are not generally available. For consecutive grid steps h and h/q, write $D(h)=g+ah^2+O(h^4)$ and $D(h/q)=g+ah^2/q^2+O(h^4)$.

```math
\begin{aligned}
D(h)-D(h/q)&=ah^2(1-q^{-2})+O(h^4),\\
\frac{|D(h)-D(h/q)|}{q^2-1}&\approx |a|(h/q)^2.
\end{aligned}
```

Use this quantity as a local truncation proxy at the smaller step. The implemented score is

```math
\boxed{S(s)=\frac{|D(qs)-D(s)|}{q^2-1}+\frac{\epsilon\max(|\phi(s)|,|\phi(-s)|)}{s}.}
```

Choose the grid candidate with minimum score. The experiment uses 17 logarithmically spaced steps from 0.1 to 1e-9, so q is square root of 10. The score does not use analytical or autodiff gradients. It is a heuristic, not a certified bound; cancellation, quantized perturbations, or loss offsets can distort it.

## 5. Richardson extrapolation: proof of fourth-order truncation

Write $g=\phi'(0)$, $a=\phi'''(0)/6$, and $b=\phi^{(5)}(0)/120$.

```math
\begin{aligned}
D(h)&=g+ah^2+bh^4+O(h^6),\\
q^2D(h/q)&=q^2g+ah^2+\frac{bh^4}{q^2}+O(h^6),\\
q^2D(h/q)-D(h)&=(q^2-1)g+bh^4(q^{-2}-1)+O(h^6).
\end{aligned}
```

Divide by the coefficient of g and simplify:

```math
\boxed{R(h)=\frac{q^2D(h/q)-D(h)}{q^2-1}=g-\frac{b}{q^2}h^4+O(h^6).}
```

For q=2 this becomes $(4D(h/2)-D(h))/3$. The leading quadratic truncation cancels exactly in real arithmetic. Rounding errors may increase because the two estimated slopes are combined. With a separate model $A_R h^4+B_R\epsilon/h$, differentiation yields $4A_Rh^5=B_R\epsilon$, hence $h_{*,R}=(B_R\epsilon/(4A_R))^{1/5}$ for positive coefficients. The implemented Richardson ablation uses the central selector's chosen pair, not a separately tuned Richardson selector.

### 5.1 Worked numerical example

For $f(x)=x^5$ at x=1, the exact derivative is 5. By the binomial theorem,

```math
\begin{aligned}
(1+h)^5&=1+5h+10h^2+10h^3+5h^4+h^5,\\
(1-h)^5&=1-5h+10h^2-10h^3+5h^4-h^5,\\
D(h)&=\frac{10h+20h^3+2h^5}{2h}=5+10h^2+h^4.
\end{aligned}
```

For h=0.1, D=5.1001. For h/2=0.05, D=5.02500625.

```math
R(0.1)=\frac{4(5.02500625)-5.1001}{3}=4.999975.
```

The smaller-step central error is 0.02500625; Richardson reduces it to 0.000025 in exact arithmetic.

## 6. Matrix gradient and Hessian-vector products

Let $L(W)=\frac1{dk}\sum_{ij}e^{W_{ij}}$. Only one summand depends on each entry:

```math
G_{ij}=\frac{e^{W_{ij}}}{dk},\qquad
\frac{\partial G_{ij}}{\partial W_{ab}}=
\begin{cases}e^{W_{ij}}/(dk)&(a,b)=(i,j),\\0&\text{otherwise}.\end{cases}
```

Multiplying this diagonal Hessian by a vectorized direction and reshaping,

```math
H[V]_{ij}=\sum_{ab}\frac{\partial G_{ij}}{\partial W_{ab}}V_{ab}
=\frac{e^{W_{ij}}V_{ij}}{dk}.
```

Thus the exact directional derivative is $\sum_{ij}e^{W_{ij}}V_{ij}/(dk)$.

### 6.1 Worked matrix example

Take $W=\begin{bmatrix}0&\ln2\\\ln3&\ln4\end{bmatrix}$ and $V=E_{12}$.

```math
e^W\text{ (entrywise)}=\begin{bmatrix}1&2\\3&4\end{bmatrix},
\quad L(W)=\frac{1+2+3+4}{4}=\frac52,
\quad G=\frac14\begin{bmatrix}1&2\\3&4\end{bmatrix}.
```

Only the second entry in the first row changes along V. Consequently

```math
\begin{aligned}
\phi(h)&=(8+2e^h)/4,\\
\phi(-h)&=(8+2e^{-h})/4,\\
D(h)&=\frac{2(e^h-e^{-h})}{8h}=\frac{\sinh h}{2h}.
\end{aligned}
```

For h=0.1, D is approximately 0.5008337501, while the exact derivative is 0.5. The HVP is the matrix with 0.5 at (1,2) and zeros elsewhere.

### 6.2 Matrix-free HVP derivation

Write $\theta=\operatorname{vec}(W)$, $v=\operatorname{vec}(V)$, and $g(\theta)=\nabla_\theta L$. Apply the vector-valued chain rule componentwise:

```math
\frac{d}{dt}g_i(\theta+tv)\bigg|_{t=0}
=\sum_j\frac{\partial g_i}{\partial\theta_j}v_j=(Hv)_i.
```

Taylor-expand the gradient vector at both perturbations and subtract:

```math
g(\theta+hv)-g(\theta-hv)=2hHv+O(h^3).
```

Hence

```math
\boxed{Hv\approx\frac{g(\theta+hv)-g(\theta-hv)}{2h}.}
```

For twice continuously differentiable L, H is symmetric. Differentiating the scalar $g(\theta)^\top v$ with v fixed gives $H^\top v=Hv$. PyTorch can therefore obtain the exact autodiff HVP using two nested differentiation calls, without materializing a dense Hessian. Central gradient differences require two gradient evaluations.

## 7. Deep learning: attention gradient verification

This experiment isolates one attention mechanism rather than training an entire Transformer. Let X have n tokens of dimension d, and W be a d-by-d query projection. Keys and values are fixed at X.

```math
Q=XW,\quad S=\frac{QX^\top}{\sqrt d},\quad A_{ij}=\frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}},\quad O=AX,\quad L=\frac{\|O\|_F^2}{nd}.
```

First, differentiate the squared loss using the product rule:

```math
dL=\frac{2}{nd}\operatorname{tr}(O^\top dO)
=\frac{2}{nd}\operatorname{tr}(O^\top dA X).
```

The trace identity gives $B=\nabla_A L=2OX^\top/(nd)$. Next, for a fixed row i, the quotient rule gives

```math
\begin{aligned}
\frac{\partial A_{ij}}{\partial S_{ik}}
&=\frac{\delta_{jk}e^{S_{ij}}\sum_m e^{S_{im}}-e^{S_{ij}}e^{S_{ik}}}{(\sum_m e^{S_{im}})^2}\\
&=A_{ij}(\delta_{jk}-A_{ik}).
\end{aligned}
```

The cross-row derivatives are zero. Applying the chain rule for the scalar loss,

```math
\begin{aligned}
C_{ik}=\frac{\partial L}{\partial S_{ik}}
&=\sum_j B_{ij}A_{ij}(\delta_{jk}-A_{ik})\\
&=A_{ik}\left(B_{ik}-\sum_j B_{ij}A_{ij}\right).
\end{aligned}
```

Finally $dS=X(dW)X^\top/\sqrt d$. Therefore

```math
\begin{aligned}
dL&=\operatorname{tr}(C^\top dS)\\
&=\frac1{\sqrt d}\operatorname{tr}(C^\top X(dW)X^\top)\\
&=\operatorname{tr}\left[\left(\frac{X^\top C X}{\sqrt d}\right)^\top dW\right],\\
\boxed{\nabla_W L&=\frac{X^\top C X}{\sqrt d}.}
\end{aligned}
```

The directional check compares finite differences to $\langle\nabla_W L,V\rangle_F$, using FP64 PyTorch autograd as the reference in the numerical experiment.

## 8. NumPy implementation and PyTorch verification

See [study.py](study.py). NumPy computes exp, the analytical matrix gradient and the central grid; PyTorch supplies independent FP64 automatic derivatives and attention HVPs. The implementation uses the actual grid ratio rather than a hard-coded factor of two. The central estimate requires two forward evaluations per step; a complete coordinate estimate costs 2dk evaluations per step. A single directional check costs two evaluations per step independent of parameter count (each forward evaluation still depends on model size). The adaptive grid costs 34 forward evaluations per direction. Richardson reuses those evaluations. The fixed baseline could cost just two. The FP64 reference is used only for evaluation, not selection.

Reproduce:
```bash
python -m pip install numpy torch matplotlib
python study.py
```

The script writes results.json and error_curves.svg. See [measured summary](RESULTS.md).

## 9. Experimental protocol, ablation and analysis

Eight independently drawn 4-by-4 matrices with entries from N(0,0.5^2), unit random directions, and 5-by-4 standard-normal token matrices are used. All settings use the same draws for fair paired comparisons. Report median absolute directional error against the FP64 reference; report Euclidean HVP error separately. FP32 and CPU BF16 autocast results include the difference from the intended FP64 objective, not just finite-difference truncation. Compare fixed h=1e-4, reference-free adaptive central, and Richardson at the selected pair. The fixed baseline is deliberately common across precision settings, not optimally tuned per dtype. No claim of superiority to an optimized baseline follows.

## 10. Research limitations and extensions

- Eight synthetic draws are insufficient for statistical generalization; no hypothesis-test p-values are claimed.
- The attention block lacks multiple heads, learned keys/values, residuals, normalization, dropout and a training loop; no training-stability improvement has been demonstrated.
- BF16 autocast is a quantized computation and need not have a smooth real-arithmetic finite-difference response. Its epsilon is only a rough scale proxy. Loss rounding, perturbation rounding and accumulation precision are not fully modeled.
- The grid searches 17 steps and is more expensive than a fixed baseline. Compare evaluation-budget-matched early stopping and separately optimized Richardson selection in future work.
- Random directional checks can miss errors orthogonal to sampled directions. Add coordinate checks, multiple random probes, and controlled gradient corruption.
- Extend to larger multi-head models, real data, FP16/BF16 GPU settings, parameter-scale-aware perturbations and independent seeds. Compare manual attention gradient, autograd and finite differences directly.

## References for further study

- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002.
- Richard L. Burden and J. Douglas Faires, *Numerical Analysis*, numerical differentiation and extrapolation.
- Barak A. Pearlmutter, “Fast Exact Multiplication by the Hessian,” Neural Computation, 1994.

These standard techniques are used here in a small controlled study; the adaptive scoring heuristic is an experimental design choice rather than a claim of original theoretical discovery.
