# Budget-Aware Matrix-Free Bayesian Inference: Certified Predictive Variance under Computational Constraints

## Abstract

This controlled numerical study examines residual-based bounds for the predictive variance of a local Gaussian posterior and compares conjugate gradient (CG) with Jacobi-preconditioned conjugate gradient (PCG). The benchmark contains 20 synthetic SPD operator settings, 640 generated query vectors and 7,680 solver runs. At the four-iteration cap, PCG attains a mean relative variance error of 0.0030563% using 2.6828 matrix-vector products on average, whereas CG attains 60.2713% using five products. All PCG queries satisfy the numerical certificate in this favorable operator family. These results concern synthetic diagonal-plus-rank-one curvature, not trained Transformer models.

## 1. Introduction and research questions

Experiment 05 motivates reducing the cost of reference inverse-quadratic-form calculations. We examine whether a residual-derived stopping rule can certify predictive variance accuracy without explicit inversion, how Jacobi preconditioning changes the error-cost tradeoff, and whether mean approximation error masks uncertified queries.

## 2. Research hypotheses

- H1: Under the positive spectral-floor assumption, the exact-arithmetic quadratic variance bounds contain the reference variance.
- H2: On the selected diagonally structured operator family, Jacobi PCG requires fewer products at comparable error.
- H3: A low aggregate mean relative error does not imply all queries meet the certificate.
- H4 (future work): A joint allocation of spectral rank, trace probes and reference-solve budgets improves the Pareto frontier on realistic neural curvature. H4 is not tested here.

## 3. Mathematical framework

Let the local posterior precision be symmetric positive definite with a known spectral floor:

```math
H=G+\alpha I,\qquad G\succeq0,\quad\alpha>0.

```

For a fixed predictive gradient, define the target and residual:

```math
s_*^2=g^TH^{-1}g,\qquad r_t=g-Hu_t.

```

Completing the square gives

```math
\begin{aligned}
L_t&=2g^Tu_t-u_t^THu_t,\\
s_*^2-L_t&=(H^{-1}g-u_t)^TH(H^{-1}g-u_t)\\
&=r_t^TH^{-1}r_t.
\end{aligned}

```

The spectral floor implies

```math
L_t\le s_*^2\le U_t=L_t+\frac{\|r_t\|_2^2}{\alpha}.

```

A sufficient relative accuracy criterion for positive lower bound is

```math
\frac{U_t-L_t}{L_t}\le\epsilon,\qquad \epsilon=0.01.

```

See [complete mathematical derivations](../theory/detailed_derivation.md), including PCG recurrence and worked calculations. The exact-arithmetic certificate is not rigorous floating-point interval arithmetic.

## 4. Methodology

The operator is diagonal plus rank one:

```math
H=D+vv^T,\qquad Hx=Dx+v(v^Tx).

```

D has geometrically spaced positive entries between 1 and the selected base spectral ratio. The rank-one vector has components proportional to the square root of the diagonal times a uniform random variate on [-1,1], divided by the square root of dimension. The lower spectral bound is 1. The Jacobi preconditioner is the exact diagonal of H, supplied analytically. The Sherman–Morrison oracle is used only for evaluation:

```math
s_*^2=\sum_i\frac{g_i^2}{D_{ii}}-
\frac{(\sum_i g_iv_i/D_{ii})^2}{1+\sum_i v_i^2/D_{ii}}.

```

Both methods use identical queries and budgets. Provisional stopping uses recursively updated residuals; reported certificates use an independently recomputed final residual. This final check adds one product, counted in all results.

| Factor | Values |
|---|---|
| Seed | 7, 17, 27, 37, 47 |
| Dimension | 64, 256 |
| Base diagonal spectral ratio | 100, 10000 (not the exact condition number of H) |
| Queries per setting | 32 |
| Maximum iterations | 4, 8, 16, 32, 64, 128 |
| Solvers | CG, Jacobi PCG |
| Random generator | 32-bit LCG |
| Numerical oracle containment tolerance | 1e-9 absolute |

There are 20 operator settings, 640 query instances, 12 solver/cap configurations per query, and 7,680 runs. Each row of results.csv aggregates 32 queries. Seeds are reused across dimensions and ratios; neither rows nor repeated caps are treated as independent replicates for inferential statistics.

## 5. Evaluation and descriptive statistics

Relative variance error, product cost, and certificate rate are evaluated separately:

```math
E=\frac1N\sum_{i=1}^N\frac{|L_i-s_{*,i}^2|}{s_{*,i}^2},
\qquad
C=\frac1N\sum_{i=1}^N c_i.

```

For each seed, average the four dimension/ratio cells. Across five seed means x_j, calculate

```math
\bar x=\frac15\sum_{j=1}^5x_j,\qquad
s_x=\sqrt{\frac1{4}\sum_{j=1}^5(x_j-\bar x)^2}.

```

The standard deviation describes variation between seed averages, not uncertainty across all individual queries. No hypothesis-test p-values or population confidence intervals are claimed.

## 6. Experimental results

Recomputed from the archived 240 rows. Error and seed SD are expressed as percentages (percentage points for SD).

| Solver | Cap | Mean relative error (%) | Seed SD (pp) | Mean HVP | Certified (%) |
|---|---:|---:|---:|---:|---:|
| CG | 4 | 60.271328 | 0.169863 | 5 | 0 |
| CG | 8 | 44.559805 | 0.117626 | 9 | 0 |
| CG | 16 | 30.557162 | 0.071387 | 17 | 1.25 |
| CG | 32 | 12.591983 | 0.031091 | 25.99375 | 50 |
| CG | 64 | 2.022724 | 0.032186 | 41.99375 | 50 |
| CG | 128 | 0.124004 | 0.002714 | 60.93125 | 75 |
| Jacobi PCG | 4, 8, 16, 32, 64, 128 (each) | 0.0030563 | 0.0007566 | 2.6828125 | 100 |

There are zero observed bound violations at the specified numerical tolerance. The full twelve-row [summary](../results_summary.csv) includes seed SD of product counts. [Raw data](../results.csv) are preserved unmodified.

## 7. Discussion

H1 is supported by the algebraic proof and the numerical containment checks, subject to the assumptions. H2 is supported descriptively on this operator family: the Jacobi PCG point dominates the displayed CG points in mean error and product count. It is not a general speedup result. H3 is illustrated by CG at cap 128: mean error 0.124004% but only 75% certified. Failure to certify does not necessarily mean actual error exceeds the tolerance, because the bound is conservative. H4 remains untested.

## 8. Limitations and threats to validity

The operator is deliberately favorable to diagonal preconditioning; the cost of obtaining a neural curvature diagonal is not measured. The benchmark uses no real images, trained Transformer, GPU, or wall-clock timing. Five seeds provide limited descriptive evidence; query-level dispersion cannot be reconstructed from aggregate rows. The LCG is a simple reproducibility mechanism. Repeated budgets share queries, and there is no statistical independence claim across all runs. The inverse quadratic form is a local Gaussian variance, not exact Bayesian posterior uncertainty or probability calibration. Lanczos, Hutch++, and joint rank/probe allocation remain proposed extensions.

## 9. Reproducibility and validation status

Run the original JavaScript arithmetic with Node.js: node run.js > reproduced.csv. The code has been documented without changing numerical operations. The archived data were re-aggregated for this revision, not replaced by new simulations. Expanded NumPy/PyTorch checks are supplied in verify.py; they have not been executed in this revision. Do not report them as passing until independently run.

## 10. Conclusion

The controlled pilot supports investigating certificate-aware preconditioned Krylov inference. The next stage should compare rotated and neural curvature operators, charge all setup costs, separate validation and test queries, and evaluate predictive calibration and end-to-end time. No novelty or publication-level validation claim is made.

## References for further study

- Hestenes and Stiefel (1952), Methods of Conjugate Gradients for Solving Linear Systems.
- Saad (2003), Iterative Methods for Sparse Linear Systems, second edition.
- Daxberger et al. (2021), Laplace Redux: Effortless Bayesian Deep Learning.
- Meyer et al. (2021), Hutch++: Optimal Stochastic Trace Estimation.
