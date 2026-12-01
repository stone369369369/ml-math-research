import json

REPORTS = {
'regression': ('Linear Regression from Scratch', r'''
## Research question
Can analytical partial derivatives reproduce the least-squares solution and independently checked numerical derivatives?

## Mathematical derivation
Let $X$ contain the feature and intercept columns, $\theta=(w,b)^T$, and $r=X\theta-y$.

$$L(\theta)=\frac{1}{2n}r^Tr$$

By differentiating each residual, $\partial L/\partial w=n^{-1}\sum_i r_i x_i$ and $\partial L/\partial b=n^{-1}\sum_i r_i$. In vector form $\nabla L=X^Tr/n$. Setting this gradient to zero gives $X^TX\theta=X^Ty$. When $X$ has full column rank, the solution is unique. The central difference check uses $(L(\theta+\epsilon e_j)-L(\theta-\epsilon e_j))/(2\epsilon)$, with truncation error of order $\epsilon^2$ for smooth functions.

## Experimental protocol
Generate 240 samples from y = 2x + 1 + Gaussian noise (SD 0.15), seed 42. Fit on 180 and evaluate on 60 held-out samples. Use 200 full-batch updates, learning rate 0.08, initialized at zero. Compare with NumPy least squares and central differences at epsilon 1e-5. Metrics: held-out MSE, objective trajectory, parameter agreement and gradient error.

## Interpretation and limitations
Agreement with least squares and finite differences validates this implementation on a well-conditioned synthetic problem. Test MSE includes irreducible noise. One synthetic distribution is not evidence of broad generalization; vary noise, conditioning and sample size in a follow-up study.
'''),
'optimizers': ('Optimization Benchmark', r'''
## Research question
How does learning rate interact with stochastic optimization on an anisotropic least-squares objective?

## Mathematical derivation
First-order Taylor expansion gives $L(\theta+d)\approx L(\theta)+g^Td$. Taking $d=-\eta g$ gives a local decrease of $\eta\|g\|^2$ when the step is sufficiently small. For batch index set B, $g_t=X_B^T(X_B\theta_t-y_B)/|B|$ is an unbiased estimate of the full gradient under uniform sampling with replacement.

SGD: $\theta_{t+1}=\theta_t-\eta g_t$.

Momentum (EMA convention): $m_t=0.9m_{t-1}+0.1g_t$, $\theta_{t+1}=\theta_t-\eta m_t$.

Adam: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Bias corrections divide by $1-\beta_1^t$ and $1-\beta_2^t$. Update with $\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ elementwise.

For deterministic GD on a positive-definite quadratic with Hessian H, the error recurrence is $e_{t+1}=(I-\eta H)e_t$. Diagonalizing H shows convergence iff $0<\eta<2/\lambda_{max}$; this does not assert the same bound for noisy SGD or Adam.

## Experimental protocol
Use 512 samples and two features scaled by 1 and sqrt(30), respectively. Run 800 updates with batch size 32, zero initialization, five paired seeds, and learning rates 0.002, 0.02, 0.05. Compare objective gap above the exact least-squares optimum. Plot median and interquartile band at 0.02; report endpoint statistics for the entire grid. All methods use identical data and batch streams per seed.

## Interpretation and limitations
Inspect the grid rather than asserting that one algorithm universally wins. Constant learning rates may leave a stochastic noise floor. EMA momentum and PyTorch's classical momentum differ by scaling, so the PyTorch smoke test is not an exact benchmark replication. Larger datasets, tuning budgets, and wall-clock comparisons would be needed for broader claims.
'''),
'autodiff': ('Automatic Differentiation Engine', r'''
## Research question
Can a scalar reverse-mode computation graph correctly accumulate gradients when intermediate values are reused?

## Mathematical derivation
For a node $z=f(u,v)$ with upstream derivative $\bar z=\partial L/\partial z$, accumulate $\bar u\mathrel{+}=\bar z\,\partial z/\partial u$ and likewise for v. Addition has local derivatives 1; multiplication has local derivatives v and u; tanh has derivative $1-\tanh^2 z$. Reverse topological order ensures all downstream contributions are accumulated before visiting a node.

For the test function $f(x,y)=\tanh(xy+x)+(x-y)^2$, define $a=\tanh(xy+x)$. Then $f_x=(1-a^2)(y+1)+2(x-y)$ and $f_y=(1-a^2)x-2(x-y)$. The shared x node must receive multiple contributions.

## Experimental protocol
Implement a scalar Value object with addition, multiplication, subtraction, constant powers and tanh. Sample 100 independent seeded Gaussian input pairs. Compare both derivatives against central differences (epsilon 1e-5). Plot agreement and the log error distribution. A unit test checks the repeated-node expression x*x+x and repeated backward calls. A separate PyTorch script compares independent reverse-mode gradients.

## Interpretation and limitations
Small finite-difference discrepancies support correct first-order graph accumulation. The engine resets reachable gradients on each backward call and supports scalar first-order operations only; it does not implement tensors, broadcasting, higher derivatives or production memory management.
'''),
'jacobian': ('Deep Network Gradient Analysis', r'''
## Research question
How does network depth affect input-output Jacobian spectral norms in plain and scaled residual tanh networks?

## Mathematical derivation
For $h_{k+1}=\tanh(W_kh_k)$, the layer Jacobian is $D_k=\operatorname{diag}(1-\tanh^2(W_kh_k))W_k$. The overall Jacobian is the ordered product $D_{d-1}\cdots D_0$. Its spectral norm is bounded above by the product of layer norms. If all layer norms are at most c < 1, the norm therefore decays at least geometrically in depth.

For a residual layer $h_{k+1}=h_k+\tanh(W_kh_k)/\sqrt d$, its Jacobian is $I+D_k/\sqrt d$. An identity path may improve gradient transport but does not guarantee stable gradients. For softmax $s_i=e^{z_i}/\sum_j e^{z_j}$, quotient differentiation gives $\partial s_i/\partial z_j=s_i(\delta_{ij}-s_j)$, so $J=\operatorname{diag}(s)-ss^T$.

## Experimental protocol
Use widths of 16, depths 1, 5, 10, 20, 40, 80, ten paired seeds, Gaussian weights scaled by 0.7/sqrt(width), and identical initial inputs. Compute exact layer products in NumPy and spectral norms by SVD. Plot medians and IQR. Validate the softmax Jacobian row sums and cross-check it using PyTorch jacrev.

## Interpretation and limitations
This experiment studies random initialization, not trained classifiers. The spectral norm measures maximal directional amplification, not all gradient directions. Residual scaling is part of the intervention and is confounded with identity connections; an ablation varying both factors independently is a natural follow-up. No claim about transformer training performance follows from this toy network.
'''),
'hessian': ('Neural Network Loss Landscape', r'''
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
''')}


def write_reports(root, results):
    r,o,a,j,h=(results[k] for k in ('regression','optimizers','autodiff','jacobian','hessian'))
    best=min(o,key=lambda k:o[k]['median_final_gap'])
    summaries={
        'regression': f"The fitted slope is {r['weights'][0]:.6f} and intercept {r['weights'][1]:.6f}. Held-out MSE is {r['test_mse']:.6f}; the maximum gradient discrepancy is {r['gradient_check_max_error']:.2e}. Both fitted coefficients agree closely with least squares.",
        'optimizers': f"At learning rate 0.02, median final gaps are {o['SGD lr=0.02']['median_final_gap']:.2e} (SGD), {o['Momentum lr=0.02']['median_final_gap']:.2e} (Momentum), and {o['Adam lr=0.02']['median_final_gap']:.2e} (Adam). The smallest observed grid endpoint median is {o[best]['median_final_gap']:.2e} for {best}. This is a descriptive comparison, not a statistical superiority claim.",
        'autodiff': f"Across {a['points']} inputs, median maximum component error is {a['median_abs_error']:.2e} and worst error is {a['max_abs_error']:.2e}; agreement supports correct shared-node accumulation.",
        'jacobian': f"At depth 80, the median spectral norm is {j['Plain tanh']['median_spectral_norm'][-1]:.2e} for plain tanh and {j['Residual (scaled)']['median_spectral_norm'][-1]:.3f} for scaled residual layers. This supports the hypothesis for these initialization settings only.",
        'hessian': f"Loss falls from {h['initial_loss']:.6f} to {h['final_loss']:.2e}. The origin eigenvalues are {h['origin_eigenvalues'][0]:.4f} and {h['origin_eigenvalues'][1]:.4f}; final eigenvalues are {h['final_eigenvalues'][0]:.4f} and {h['final_eigenvalues'][1]:.4f}. The analytic Hessian agrees with finite differences to {h['hessian_check_max_error']:.2e}."
    }
    for name,(title,body) in REPORTS.items():
        metrics=json.dumps(results[name],indent=2)
        report=f'# {title}\n\n**Reproducible technical report | Synthetic experiments**\n'+body
        report+=f'\n## Observed results\n\n{summaries[name]}\n\n![Experiment figure](../results/{name}.png)\n\n```json\n{metrics}\n```\n\n## Reproduction\n\nRun `python run_all.py` from the repository root; the corresponding module is `projects/{name}.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.\n'
        (root/'reports'/f'{name}.md').write_text(report)
