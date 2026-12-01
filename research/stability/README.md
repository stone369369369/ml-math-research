# Joint Jacobian–Hessian training stability

## Research question and hypotheses
Does an identity skip combined with depth-dependent scaling improve signal transport and held-out performance, and how does this relate to loss curvature? H1: scaled residual networks have smaller mean absolute log singular value than plain unscaled networks at initialization. H2: their held-out loss is lower after a fixed update budget. H3 (exploratory): initial isometry deviation and curvature may relate to outcomes; neither is assumed causal or equivalent.

## Mathematical derivation
For $h_{k+1}=s h_k+c\tanh(W_k h_k)$, the block derivative is $B_k=sI+c\operatorname{diag}(1-\tanh^2(W_kh_k))W_k$. The full hidden Jacobian is $J=B_D\cdots B_1$. Singular values measure directional stretching; all singular values equal to one imply local isometry. Mean absolute log singular value penalizes both contraction and expansion. This Jacobian excludes the scalar prediction head.

For prediction $f_i(\theta)$, residual $r_i=f_i-y_i$, and $G_i=\nabla_\theta f_i$, differentiating $L=\sum_i r_i^2/(2n)$ yields

$$\nabla L=\frac1n\sum_i r_iG_i,\qquad H=\frac1n\sum_i(G_iG_i^T+r_i\nabla^2 f_i).$$

The first Hessian term is positive semidefinite; the second need not be. The parameter Hessian differs from the hidden Jacobian. Negative eigenvalues indicate negative curvature, not necessarily a saddle unless the gradient also vanishes. For positive-definite quadratics, gradient descent is stable for $0<\eta<2/\lambda_{max}$, not a global guarantee for nonlinear networks.

## Controlled design
2×2 factorial: skip present/absent × scale c=1 or 1/sqrt(6). Width 4, depth 6, 100 parameters, six paired seeds, 128 synthetic training points and 64 held-out points; same initial parameter arrays and data per seed. Fit a nonlinear teacher using 120 full-batch gradient steps at rate 0.03. Measure all singular values for eight fixed training inputs and complete parameter Hessian at start and end. Cross-check Hessian-vector products; record per-layer gradient ratios, training curves, held-out loss, and negative curvature fraction.

## Reproduction

## Observed results

![Joint stability results](stability.png)

Median across six paired seeds:

| Architecture | Initial mean absolute log singular value | Initial maximum Hessian eigenvalue | Final maximum Hessian eigenvalue | Held-out half MSE |
|---|---:|---:|---:|---:|
| Plain | 6.047 | 0.617 | 0.802 | 0.27735 |
| Scaled plain | 11.275 | 0.00252 | 0.00251 | 0.35825 |
| Residual | 0.932 | 16.709 | 7.022 | 0.16508 |
| Scaled residual | 0.285 | 3.642 | 2.017 | 0.18774 |

H1 and H2 are supported descriptively for the specified comparison with the plain unscaled model. However, unscaled residual achieves the smallest median test loss despite larger isometry deviation and curvature. Scaling without identity connections yields smaller curvature but worse test loss; small Hessian eigenvalues alone are not evidence of effective optimization. All median loss-increase counts are zero at the selected learning rate. These observations motivate a learning-rate-by-architecture intervention; they do not establish causality between isometry, curvature and generalization. The teacher includes an even interaction term, while the bias-free network is odd-symmetric, limiting representational capacity. Six seeds and synthetic data limit generalizability. Full per-seed spectra and curves are available in `results.json`.

## Independent study questions

1. Derive B_k from the componentwise tanh derivative. Explain why J has shape 4×4 and H has shape 100×100.
2. Why does H contain a residual-weighted second derivative? When could the Gauss–Newton approximation be accurate?
3. Reproduce results with new seeds. Add biases to address the teacher's even term and compare with the original under matched initialization and update count.
4. Test a grid of learning rates and depths; choose hypotheses before inspecting test outcomes. Report paired differences with uncertainty and include failed runs.
5. Implement matrix-free power iteration for the largest-magnitude eigenvalue using HVP, then compare with exact eigenvalues. Distinguish largest magnitude from largest algebraic eigenvalue.

## Run instructions
Run `python research/stability/study.py` from the repository root. Outputs: `results.json`, `stability.png`. Exact Hessian is intentionally limited to a small network.

## Primary literature
- Pennington, Schoenholz & Ganguli (2017), [Resurrecting the sigmoid in deep learning through dynamical isometry](https://arxiv.org/abs/1711.04735).
- Tarnowski et al. (2019), [Dynamical isometry in residual networks](https://arxiv.org/abs/1809.08848).
- Sagun et al. (2017), [Empirical Analysis of the Hessian of Over-Parametrized Neural Networks](https://arxiv.org/abs/1706.04454).

This is a mechanism-focused synthetic pilot, not a full paper benchmark reproduction or proof of novelty. Next: vary depth, width, initialization and learning rate, use matrix-free Lanczos, and test on real held-out datasets under matched compute budgets.
