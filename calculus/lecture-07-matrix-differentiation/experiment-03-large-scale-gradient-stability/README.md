# Matrix Differentiation, Trace Techniques and Numerical Stability in Large-Scale Neural Networks

## Detailed derivations and worked examples

**[Read the full mathematical derivation and calculation appendix](MATHEMATICAL_DERIVATIONS.md).** The appendix includes complete Taylor expansions, every intermediate matrix of the deterministic tanh example, coordinate-wise finite differences, measured NumPy/PyTorch comparison, numerical error calculations and derivations for the million-parameter model. See [worked_calculations.py](worked_calculations.py), [worked-results.csv](worked-results.csv) and [worked-error-curves.svg](worked-error-curves.svg) for the independent small-model reproduction.

## Abstract
This controlled numerical study extends elementary trace differentiation and single-layer backpropagation to three-layer tanh networks with up to 2,113,536 trainable weights. Manual NumPy gradients are compared with PyTorch automatic differentiation and directional forward/central differences at ten step sizes, using two precisions and three random seeds. The 960 directional records and 24 full-gradient comparisons reveal a precision- and direction-dependent optimum. The maximum relative discrepancy between manual and automatic gradients was 6.35e-7 in float32 and 1.57e-15 in float64. These are reproducible synthetic gradient-checking results, not evidence of training performance or a novel optimizer.

## 1. Research questions and hypotheses
Does central differencing improve the best tested normalized error? How does precision change the effective step size? Does the choice of direction affect the error metric? We expect second-order truncation for central differences, first-order truncation for forward differences, and deterioration under very small steps.

## 2. Mathematical definitions and notation
Let the Frobenius inner product be
$$\langle U,V\rangle_F=\operatorname{Tr}(U^TV)=\sum_{ij}U_{ij}V_{ij}.$$
For a scalar differentiable loss and matrix parameter W, the gradient G is characterized by
$$dL=\langle G,dW\rangle_F=\operatorname{Tr}(G^TdW).$$
The trace is the sum of diagonal entries. For compatible A and W,
$$\operatorname{Tr}(AW)=\sum_i\sum_j A_{ij}W_{ji}.$$
Differentiate each entry:
$$\frac{\partial\operatorname{Tr}(AW)}{\partial W_{kl}}=A_{lk},\qquad \nabla_W\operatorname{Tr}(AW)=A^T.$$

## 3. Step-by-step derivation of regression and backpropagation
Let X be the input, W the weight matrix, Y the target, and R=XW-Y the residual. With fixed X and Y,
$$L=\frac12\|R\|_F^2=\frac12\operatorname{Tr}(R^TR).$$
The product rule gives
$$dL=\frac12\operatorname{Tr}(dR^TR+R^TdR).$$
Trace invariance under transpose implies the terms agree, so
$$dL=\operatorname{Tr}(R^TdR)=\operatorname{Tr}(R^TXdW).$$
Matching coefficients of dW yields
$$\nabla_W L=X^TR=X^T(XW-Y).$$

For a network with K layers, batch B, output dimension q, and H^(0)=X, define
$$Z^{(l)}=H^{(l-1)}W^{(l)},\quad H^{(l)}=\tanh Z^{(l)},\quad L=\frac{1}{2Bq}\|H^{(K)}-Y\|_F^2.$$
Each activation is elementwise. Differentiation of the quotient (exp(z)-exp(-z))/(exp(z)+exp(-z)) gives
$$\tanh'(z)=\frac{(e^z+e^{-z})^2-(e^z-e^{-z})^2}{(e^z+e^{-z})^2}=1-\tanh^2 z.$$
The output loss differential is
$$dL=\frac{1}{Bq}\operatorname{Tr}[(H^{(K)}-Y)^TdH^{(K)}].$$
Define the preactivation gradient Delta:
$$\Delta^{(K)}=\frac{H^{(K)}-Y}{Bq}\odot(1-(H^{(K)})^2).$$
Here the square and Hadamard product are elementwise. For each layer, the product rule gives
$$dZ^{(l)}=dH^{(l-1)}W^{(l)}+H^{(l-1)}dW^{(l)}.$$
Substitute into the loss differential:
$$dL=\operatorname{Tr}[(\Delta^{(l)})^TdH^{(l-1)}W^{(l)}]+\operatorname{Tr}[(\Delta^{(l)})^TH^{(l-1)}dW^{(l)}].$$
Cyclic permutation inside the first trace and transposition of the coefficient in the second yield
$$\nabla_{H^{(l-1)}}L=\Delta^{(l)}(W^{(l)})^T,\qquad G^{(l)}=\nabla_{W^{(l)}}L=(H^{(l-1)})^T\Delta^{(l)}.$$
Applying the elementwise activation derivative recursively gives
$$\Delta^{(l-1)}=[\Delta^{(l)}(W^{(l)})^T]\odot(1-(H^{(l-1)})^2).$$
The recursion proves the manual reverse-mode algorithm by induction from the output layer.

## 4. Numerical examples and independent checks
For A=[[1,2],[3,4]], W=[[0.2,-0.4],[0.7,0.1]], AW=[[1.6,-0.2],[3.4,-0.8]], so Tr(AW)=0.8 and gradient=[[1,3],[2,4]].
For X=[[1,2],[-1,0.5],[0.3,-0.7]], Y=[[0.4,-0.1],[0.2,0.8],[-0.3,0.2]], XW=[[1.6,-0.2],[0.15,0.45],[-0.43,-0.19]], hence R=[[1.2,-0.1],[-0.05,-0.35],[-0.13,-0.39]].
$$L=\frac12(1.44+0.01+0.0025+0.1225+0.0169+0.1521)=0.872.$$
$$X^TR=\begin{bmatrix}1.2+0.05-0.039&-0.1+0.35-0.117\\2.4-0.025+0.091&-0.2-0.175+0.273\end{bmatrix}=\begin{bmatrix}1.211&0.133\\2.466&-0.102\end{bmatrix}.$$
For a single tanh layer with the unaveraged half-squared loss, replace R by tanh(XW)-Y and multiply elementwise by 1-tanh(XW)^2. The computed loss is 0.2943164169466875 and the gradient is [[0.10210159,0.10499401],[0.19367252,-0.08070840]]. Float64 coordinate central-difference checks at h=1e-5 produce relative errors 2.75e-12 (trace), 9.05e-12 (linear), and 6.30e-10 (tanh). These small checks use a different loss reduction from the large-scale experiment.

## 5. Directional finite differences and error analysis
Let theta concatenate all weights, v be a unit direction, and f(t)=L(theta+tv). By the chain rule,
$$f'(0)=\sum_l\langle G^{(l)},V^{(l)}\rangle_F.$$
Taylor expansion gives
$$f(h)=f(0)+hf'(0)+\frac{h^2}{2}f''(0)+\frac{h^3}{6}f'''(0)+O(h^4),$$
$$f(-h)=f(0)-hf'(0)+\frac{h^2}{2}f''(0)-\frac{h^3}{6}f'''(0)+O(h^4).$$
Subtract f(0) from the first equation and divide by h:
$$D_F=f'(0)+\frac h2 f''(0)+O(h^2).$$
Subtract the second expansion from the first and divide by 2h:
$$D_C=f'(0)+\frac{h^2}{6}f'''(0)+O(h^3).$$
Thus central differences cancel the even second-order Taylor term. For smooth functions with bounded fifth derivative the central remainder can be sharpened to O(h^4). With floating-point roundoff, a heuristic bound is
$$E_C(h)\approx C_1h^2+C_2\epsilon/h.$$
For positive coefficients, differentiating gives
$$E_C'(h)=2C_1h-C_2\epsilon/h^2=0,\quad h_*=(C_2\epsilon/(2C_1))^{1/3}.$$
Since the second derivative is positive for positive h, this is a minimum of the model. Forward differences analogously yield a square-root dependence on epsilon. These are scale-dependent heuristics, not universal optimal steps.

A coordinate-wise central check would require 2P forward evaluations for P parameters. At P=2,113,536 this is 4,227,072 evaluations; a directional check uses two. Directional checks cannot identify all coordinate errors, so full manual-vs-autograd comparison complements them.

## 6. Experimental protocol and implementation
Architecture d -> d -> d -> 16, all three activations tanh, no biases. Batch size 16; synthetic standard-normal inputs and targets. Weight entries are independent N(0,1/d). Widths 32,128,512,1024; seeds 0,1,2; float32/float64; two unit directions (Gaussian random and normalized float64 reference gradient). Inputs and weights are generated once per seed and cast to each dtype. Step sizes 10^-1 through 10^-10. CPU, one thread; Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, Matplotlib 3.10.8. Dot products and error reductions are accumulated in float64; loss evaluations and parameter perturbations use the tested dtype; finite-difference quotients use Python float arithmetic. This isolates loss/perturbation precision rather than simulating entirely float32 arithmetic.
$$e=\frac{|D-\sum_l\langle G^{(l)},V^{(l)}\rangle_F|}{\sqrt{\sum_l\|G^{(l)}\|_F^2}}.$$
The denominator is the full gradient norm (not the directional derivative, which can be near zero). PyTorch comparison uses the norm of the difference divided by the PyTorch gradient norm.
Code mapping: a[-1]@w computes Z; np.tanh computes H; delta=r/r.size computes the output loss derivative; delta*(1-a[k+1]**2) computes Delta; a[k].T@delta computes G; delta@ws[k].T propagates to the previous activation. PyTorch loss.backward computes the independent full reference. The script generates CSVs and plots. The 960 records are 4 widths x 3 seeds x 2 precisions x 2 directions x 2 methods x 10 steps; they are not 960 independent random samples.

## 7. Results
| Width | Parameters | FP32 central, gradient direction: best h / median error | FP64 central, gradient direction: best h / median error |
|---:|---:|---:|---:|
|32|2560|1e-3 / 3.169e-5|1e-5 / 1.978e-11|
|128|34816|1e-3 / 8.005e-6|1e-6 / 1.857e-11|
|512|532480|1e-3 / 3.167e-6|1e-6 / 2.731e-11|
|1024|2113536|1e-3 / 6.920e-6|1e-7 / 3.242e-12|

For the largest model, forward gradient-direction best median errors were 2.619e-4 at 1e-4 (FP32) and 1.864e-8 at 1e-8 (FP64). Central gradient-direction errors improved by about 38x and 5,750x respectively on this grid. Random-direction central best medians were 2.863e-7 at 1e-1 (FP32) and 9.889e-14 at 1e-4 (FP64). The FP32 random direction optimum is at the upper grid boundary and is not an interior optimum. Random projections can be small in high dimension, so their normalized errors should not be interpreted as superior full-gradient accuracy.
The maximum full-gradient relative discrepancies across all widths and seeds were 6.347664471831665e-7 (FP32) and 1.5743026015927773e-15 (FP64). These support the correctness of the manual implementation in the tested settings. Best steps are selected retrospectively by median across three seeds; the worst seed at that chosen step is included in summary.csv.

## 8. Visualization and reproduction
![Random direction error curves](random.svg)

![Gradient direction error curves](gradient.svg)

Plots show median normalized error and min-max seed range. Zero errors, if any, are clipped to 1e-20 only for plotting. Data: results.csv (960 observations), autograd.csv (24 checks), summary.csv (32 configurations), curves.csv (320 median points).
Run in this directory:
```bash
python -m pip install -r requirements.txt
python experiment.py
```

## 9. Limitations and future work
Only synthetic inputs, untrained three-layer tanh networks, 3 seeds, and CPU FP32/FP64 are tested. Parameter count is large relative to the original 2x2 demonstration, not comparable to modern foundation models. Width changes also alter input dimension, and direction effects confound curvature and projection magnitude. No training trajectories, biases, mixed precision, GPU kernels, Transformer architecture, or held-out step-selection evaluation are included. No runtime speedup was measured; evaluation counts are theoretical. Small derivative projections and finite-precision parameter perturbations can obscure failures. The experiment does not establish universal optimum steps, statistical significance or algorithmic novelty. Future work should evaluate more seeds and directions, trained models, attention, HVPs, and prospective adaptive step selection with independent validation.

## 10. Conclusion
Trace-based reverse-mode differentiation agrees closely with automatic differentiation at the tested scales. Directional finite differences avoid the coordinate-wise evaluation count but need complementary full-gradient checks. Central differences attain lower best tested errors for all matched settings in this experiment; precision and direction influence the selected step. The reproducible benchmark motivates adaptive gradient verification without claiming a new algorithm.

## References
- Nicholas J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd edition, SIAM, 2002.
- Jorge Nocedal and Stephen J. Wright, Numerical Optimization, 2nd edition, Springer, 2006.
- Matrix Cookbook, Petersen and Pedersen: https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf (background reference).
