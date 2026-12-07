# Experiment 05 — Query-Aware Adaptive Low-Rank Laplace Approximation for Transformers

## Abstract
We test whether a scalar query-calibrated residual covariance reduces the variance inflation of prior-only spectral truncation. A controlled exact-spectrum pilot (128 parameters, five independent pseudorandom seeds, two spectral regimes) compares prior, trace-mean and query-fitted tails at matched ranks. In-distribution errors improve, but a shift toward low-curvature directions exposes substantial residual anisotropy. This is a numerical mechanism study, not a newly trained Transformer benchmark or a novelty claim. The adjacent [Transformer study](../README.md) contains earlier empirical ViT results and matrix-free PyTorch implementations.

## 1. Mathematical derivations
Let the negative log joint be $\mathcal L(\theta)=\sum_i -\log p(y_i|x_i,\theta)+\alpha\|\theta\|^2/2$, with $\alpha>0$. At a MAP stationary point, Taylor expansion yields $\mathcal L(\theta^*+\delta)\approx \mathcal L(\theta^*)+\delta^T H\delta/2$. If $H$ is positive definite, normalizing this Gaussian gives $\Sigma=H^{-1}$. Write $H=G+\alpha I$, where $G$ is likelihood curvature only. For an indefinite neural Hessian use PSD generalized Gauss-Newton (GGN), not an unqualified Hessian inverse.

### 1.1 Matrix-free curvature
For logits $f_i$, $J_i=\partial f_i/\partial\theta$, probabilities $p_i=\mathrm{softmax}(f_i)$, the output Hessian is $S_i=\mathrm{diag}(p_i)-p_ip_i^T$. Derive $\partial p_a/\partial f_b=p_a(\delta_{ab}-p_b)$ by differentiating the softmax quotient. The chain rule gives exact likelihood Hessian $\sum_i[J_i^TS_iJ_i+\sum_c(p_{ic}-1[y_i=c])\nabla^2 f_{ic}]$. GGN discards the second term. For any vector $v$, evaluate $a_i=J_iv$ by JVP, $b_i=p_i\odot(a_i-p_i^Ta_i)$, then $Gv=\sum_i J_i^Tb_i$ by VJP. Since $v^TGv=\sum_i \mathrm{Var}_{c\sim p_i}[(J_iv)_c]\ge0$, $H$ is SPD. For the exact Hessian use $\nabla_\theta(\nabla_\theta\mathcal L^Tv)$ with constant $v$. Do not add prior twice.

### 1.2 Spectral truncation
Let $G=U\Lambda U^T$ with descending nonnegative eigenvalues, and $P=I-U_kU_k^T$. Then
$$\Sigma_k=U_k(\Lambda_k+\alpha I)^{-1}U_k^T+P/\alpha.$$
The omitted direction error is $1/\alpha-1/(\alpha+\lambda_j)=\lambda_j/[\alpha(\alpha+\lambda_j)]$. With exact eigenvectors the difference from the full inverse is PSD. Introduce $c=1/(\alpha+\tau)$ and replace $P/\alpha$ by $cP$. This is a full-rank covariance with compact representation, not a rank-k posterior. If omitted eigenvalues are identical, choosing that value for $\tau$ gives exact recovery.

### 1.3 Lanczos
Normalize $q_1$; initialize $q_0=0,\beta_0=0$. Compute $w=Gq_j-\beta_{j-1}q_{j-1}$, $a_j=q_j^Tw$, $r=w-a_jq_j$, $\beta_j=\|r\|$, $q_{j+1}=r/\beta_j$. In exact arithmetic symmetry gives orthogonality and $GQ_m=Q_mT_m+\beta_mq_{m+1}e_m^T$. Diagonalize $T_m z=\rho z$, so $u=Q_m z$ and residual norm is $|\beta_m e_m^Tz|$. Reorthogonalize twice in floating point; for reorthogonalized implementations compute Ritz residual directly. Handle breakdown rather than dividing by zero. Checkpoint and stop on independent validation covariance error and optionally Ritz residuals. With exact modes, the upper bound for c is $1/\alpha$, lower bound $1/(\alpha+\lambda_{k+1})$; a Ritz value alone is not a certified spectral bound.

### 1.4 Hutchinson trace and inverse tails
For independent Rademacher probes z, E[zz^T]=I; therefore E[z^TBz]=tr(B) by cyclicity. For symmetric B, variance is $2\sum_{i\ne j}B_{ij}^2$, divided by probe count for the sample mean. Estimate $tr(PGP)$ via $(Pz)^TG(Pz)$; divide by $d-k$ for mean omitted curvature. The inverse-trace alternative solves $Hs=Pz$ and estimates $c_{inv}=E[(Pz)^Ts]/(d-k)$. Jensen gives $1/(\alpha+\bar\lambda)\le \overline{1/(\alpha+\lambda)}$ for exact modes. A trace-mean precision is thus not generally a mean covariance.

### 1.5 Conjugate gradients
For $Hs=b$ minimize $\phi(s)=s^THs/2-b^Ts$. With $r=b-Hs$, $p=r$ initially, minimize along p to get $t=(r^Tr)/(p^THp)$; update $s'=s+tp$, $r'=r-tHp$, $p'=r'+(r'^Tr'/r^Tr)p$. Terminate at relative residual tolerance, check convergence, report HVP count. Since $H\succeq\alpha I$, solution error is bounded by $\|r\|/\alpha$, and query variance error by $\|b\|\|r\|/\alpha$. These are bounds, not observed errors.

### 1.6 Query-aware fitting
For scalar prediction gradient q, $v=q^T\Sigma q$, $h=\sum_{j\le k}(u_j^Tq)^2/(\alpha+\lambda_j)$, $b=\|Pq\|^2$. Approximation is $h+cb$. Minimize $\sum_i w_i(h_i+cb_i-v_i)^2$ with $w_i=1/\max(v_i,\epsilon)^2$. Differentiate: $2\sum_i w_i b_i(h_i+cb_i-v_i)=0$, giving $c^*=\sum_i w_i b_i(v_i-h_i)/\sum_i w_i b_i^2$. Second derivative is nonnegative. Clip to feasible positive interval; if denominator vanishes, tail is unidentifiable and use a declared fallback. Then $\tau=1/c-\alpha$. Use separate calibration, stopping and test queries. A query-specific covariance is not one coherent parameter posterior; fit a shared c to an explicit query distribution.

For multiclass contrast Jacobian J, $C=J\Sigma J^T=A+cB$, $A=JU_k(\Lambda_k+\alpha I)^{-1}U_k^TJ^T$, $B=JPJ^T$. Minimize weighted Frobenius error; the same normal equation becomes $c^*=\sum_i w_i\langle B_i,C_i-A_i\rangle_F/\sum_i w_i\|B_i\|_F^2$. Joint covariance captures cross-logit terms ignored by scalar variance. Linearized predictive probabilities integrate softmax over Gaussian logits, using shared antithetic samples for fair comparisons. Covariance fidelity is distinct from predictive NLL, Brier, accuracy and ECE.

### 1.7 Adaptive rank algorithm
Build incremental Krylov basis using GGN products. At ranks 4,8,16,32,64 estimate c using independent CG calibration queries; evaluate relative covariance error on a separate validation batch; stop at first rank meeting target, else flag budget exhaustion. Report actual basis dimension, products, residuals and elapsed time. Compact storage O(dk), orthogonalization O(dk^2); diagnostic CG costs additional products. Do not equate compact storage with peak memory. In the present controlled pilot exact eigenvectors are supplied, so rank selection is not a Lanczos runtime benchmark.

## 2. Executed controlled experiment
Run from this directory: node spectral_pilot.js. The code prints all 30 rows. Five seeds, 128 dimensions, alpha=2, 8 leading eigenvalues (80 down to 45); remaining curvature either constant 6 or heterogeneous 0.2+14(128-i)/120. Each seed uses 48 calibration, 48 validation, 128 independent test and 128 shifted queries, with uniform coordinates; shifted queries amplify the last 32 coordinates fivefold. Select rank by 5% mean absolute relative validation error for query fit, then compare all methods at that same rank. The trace baseline uses exact tail trace (an oracle, not a noisy Hutchinson estimate). The test is not used for selection.

| Spectrum | Method | Mean rank | Test relative error | Shifted relative error |
|---|---|---:|---:|---:|
| Diffuse | Prior | 4 | 310.28% | 301.40% |
| Diffuse | Trace | 4 | 13.34% | 15.46% |
| Diffuse | Query | 4 | 1.01% | 2.32% |
| Heterogeneous | Prior | 4 | 265.85% | 105.26% |
| Heterogeneous | Trace | 4 | 31.47% | 61.68% |
| Heterogeneous | Query | 4 | 4.03% | 43.89% |

The observed shift failure rejects the interpretation that a small in-distribution validation error guarantees general predictive fidelity. All methods use matched selected ranks; this does not establish superiority over independently tuned rank policies. Five seeds are descriptive only. No new neural model was trained in this pilot.

## 3. Planned Transformer extension and ablations
Reuse the parent study.py implementation of TinyViT, exact HVP, GGN, CG, joint covariance fitting and incremental Krylov. Run the commands below from repository root; use a new tag to preserve old results. The parent script does not yet implement a Hutchinson-tail comparison or shifted queries; these require an additional implementation before claiming those ablations. Use five seeds, separate calibration/stopping sets, held-out clean and controlled corruption images. Compare MAP, diagonal, matched-rank prior, trace mean, inverse trace, scalar and joint fit, and dense/dual reference where tractable. Record rank, validation failures, JVP/VJP/HVP counts, CG residual, peak memory and wall time; report paired seed differences and uncertainty intervals. Compare budgets and calibration sample sizes independently. For MNIST and Fashion-MNIST use official test sets, fixed training subset sizes and common model checkpoints.

    python -m unittest discover -s statistics/transformer_bayes -v
    python statistics/transformer_bayes/study.py --datasets MNIST FashionMNIST --seeds 11 22 33 44 55 --train 1200 --test 256 --curvature 12 --epochs 15 --budget 96 --diagnostic cg --tag experiment05_cg
    python statistics/transformer_bayes/study.py --datasets MNIST FashionMNIST --seeds 11 22 33 44 55 --train 1200 --test 256 --curvature 12 --epochs 15 --budget 96 --diagnostic dual --tag experiment05_dual

The existing parent study reports two-seed covariance errors of 3.17% MNIST and 6.90% Fashion-MNIST, but these are previous results, not a new run. It also reports no demonstrated benefit of calibrated tail at rank 64 and worse Laplace NLL than MAP. These negative findings motivate richer curvature spectra, larger curvature subsets and query-shift diagnostics.

## 4. References and integrity
Daxberger et al., Laplace Redux, NeurIPS 2021, https://arxiv.org/abs/2106.14806.
Hutchinson, A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines, 1989.
Lanczos, An iteration method for the solution of the eigenvalue problem of linear differential and integral operators, 1950.
Hestenes and Stiefel, Methods of conjugate gradients for solving linear systems, 1952.
The pilot is a controlled mechanism experiment. Novelty, neural-scale efficiency and calibration improvements remain unestablished. Independently reproduce and extend before using in graduate applications.

[Code](spectral_pilot.js) | [Raw results and summary](spectral_results.json)
