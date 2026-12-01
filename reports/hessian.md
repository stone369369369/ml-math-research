# Neural Network Loss Landscape

**Reproducible technical report | Synthetic experiments**

## Research question
Can a small nonlinear neural network exhibit negative curvature near a saddle and positive curvature along a training trajectory?

## Mathematical derivation
Let $a_i=\tanh(wx_i)$, $r_i=va_i-y_i$, $L=\sum_i r_i^2/(2n)$. Define $d_i=x_i(1-a_i^2)$ and $q_i=-2x_i^2a_i(1-a_i^2)$. The residual gradient is $j_i=(vd_i,a_i)^T$. The loss gradient is $n^{-1}\sum_i r_i j_i$. Differentiating again:

$$H=\frac1n\sum_i\left[j_ij_i^T+r_i\begin{pmatrix}vq_i&d_i\\d_i&0\end{pmatrix}\right].$$

The symmetric Hessian's eigenvalues describe signed local curvature. At a stationary point, mixed positive and negative eigenvalues imply a saddle. Second-order Taylor expansion yields the Newton equation $Hp=-g$; a nonsingular indefinite Hessian does not guarantee a descent direction. The Hessian-vector product is $Hv=\nabla(\nabla L^Tv)$ for a constant vector v (using v here as a direction rather than the scalar weight).

## Experimental protocol
Generate 81 evenly spaced x values on [-2,2] with noiseless targets 1.5 tanh(1.2x). Evaluate the loss on a 101-by-101 parameter grid, start gradient descent at (0.15, 0.2), run 150 steps at learning rate 0.08, and track both eigenvalues. Compare analytic Hessian against central differences of gradients and PyTorch hessian; verify HVP independently.

## Interpretation and limitations
The origin is stationary: both residual-gradient components vanish. The mixed eigenvalues identify it as a saddle. The landscape exhibits parameter sign symmetry. This tiny two-parameter network permits exact Hessian calculation, unlike modern large networks. Do not extrapolate its geometry to deep models without further tests; matrix-free spectral estimation is an appropriate next step.

## Observed results

Loss falls from 0.630828 to 7.43e-05. The origin eigenvalues are -1.3188 and 1.3188; final eigenvalues are 0.0411 and 0.6982. The analytic Hessian agrees with finite differences to 3.95e-11.

![Experiment figure](../results/hessian.png)

```json
{
  "initial_loss": 0.6308284635859599,
  "final_loss": 7.433668629371888e-05,
  "final_parameters": [
    1.1437586841183904,
    1.5246436718551506
  ],
  "origin_eigenvalues": [
    -1.3187687704735085,
    1.3187687704735085
  ],
  "final_eigenvalues": [
    0.04111213215898467,
    0.6982113546008438
  ],
  "hessian_check_max_error": 3.9506203863837186e-11
}
```

## Reproduction

Run `python run_all.py` from the repository root; the corresponding module is `projects/hessian.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.
