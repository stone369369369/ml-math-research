# Block Krylov and recycled posterior covariance queries

## Research question
Can block CG and recycled Galerkin initial guesses reduce the cost of joint predictive covariance queries without degrading posterior fidelity?

For SPD posterior precision A = G + lambda I, solve AX = B, where B contains predictive gradients. The covariance estimate is B^T X. Use positive damping and GGN rather than assuming the exact neural Hessian is positive definite.

## Derivation
With residual R = B - AX and search block P, impose P^T(R - AP alpha)=0. Thus alpha=(P^T AP)^(-1) R^T R when P^T R=R^T R. Set X_new=X+P alpha, R_new=R-AP alpha. The block recurrence is P_new=R_new+P beta, beta=(R^T R)^(-1)(R_new^T R_new). Near rank breakdown, switch to scalar residual correction rather than invert a singular block.

For an orthonormal recycled basis U, minimize the A-norm error over span(U): X0=U(U^T AU)^(-1)U^T B. This yields U^T(B-AX0)=0. The pilot uses previous solution columns, a limited form of subspace recycling, not full recycled block CG with augmented search directions.

HVP: differentiate g=grad L with respect to parameters, using grad(g^T v)=Hv for fixed v. The pilot compares this with a known dense quadratic Hessian.

## Reproduce
Run python statistics/block_krylov/study.py with PyTorch installed. Five deterministic seeds, float64, 64-dimensional SPD systems, four RHS, condition number 100. Assertions compare autograd HVP and block/recycled solves against references. Script prints JSON; these new tests have not yet been executed or measured.

## Real-data extension protocol
Reuse the ViT and official dataset splits from ../transformer_bayes/study.py. Compare independent CG, block CG and recycled warm starts at identical damping and curvature samples. Use batch sizes 1, 4, 8 and 16, at least five seeds, and held-out predictive queries with varying overlap. Count operator calls AND vector-equivalent products, setup cost, wall time, peak memory, maximum relative residual and covariance Frobenius error. Include unrelated queries as a negative control and explicitly handle dependent RHS.

For training comparisons, use AdamW, K-FAC (layerwise Kronecker Fisher approximation) and Shampoo (tensor-mode gradient second moments). Match architecture, data splits, training budget and tuning budget; record NLL, accuracy, calibration, training time and memory. Keep optimizer regularization and posterior damping distinct. Specify factor update frequency and damping for K-FAC, inverse-root frequency and epsilon for Shampoo. These optimizer implementations and real-data extension runs remain pending; the existing Transformer study already reports real-data and HVP results.

## References
- O'Leary (1980), The block conjugate gradient algorithm and related methods.
- Parks et al. (2006), Recycling Krylov subspaces for sequences of linear systems.
- Martens and Grosse (2015), Optimizing Neural Networks with Kronecker-factored Approximate Curvature, arXiv:1503.05671.
- Gupta et al. (2018), Shampoo: Preconditioned Stochastic Tensor Optimization, PMLR 80.
- Loshchilov and Hutter (2019), Decoupled Weight Decay Regularization, arXiv:1711.05101.

This is a numerical pilot and prospective experiment design, not evidence of speedup or a peer-reviewed contribution.
