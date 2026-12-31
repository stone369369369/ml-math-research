# Experimental Methodology / 详细科研方法

This protocol supplements the ten-standard [research manuscript](README.md). It distinguishes exact theory, measured residuals, and numerical artifacts.

## 1. Questions, hypotheses and falsifiers / 假设与可证伪性

- H1 (exact control): with the specified quadratic function, point and direction, the real-arithmetic remainder equals $\sqrt5\epsilon^2$. A computed float64 slope far from 2 on the prescribed reference interval, or disagreement with exact values, flags implementation or numerical problems.
- H2 (smooth nonlinear cases): if $b=D^2f(x)[v,v]\ne0$, $E_1/\epsilon^2\to\|b\|/2$. With a locally Lipschitz Hessian, the second-order correction reduces residual to $O(\epsilon^3)$. Not every finite-step fit is expected to equal 2 or 3.
- H3 (controls): affine prediction has zero exact error; cubic at zero has exponent 3; the convention-based ReLU remainder is first-order. A test expecting exponent 2 in all cases would be logically wrong.
- H4 (precision audit): very small perturbations can lose representability or yield cancellation; float32 should depart from exact behavior earlier than float64 in the primary case. Observed zero is not evidence of zero analytic remainder.
- H5 (independent verification): NumPy analytic derivatives and PyTorch AD should agree at each bounded-size smooth point. The non-differentiable ReLU check is only a framework-convention check.

## 2. Experimental units and controlled variables / 实验对象与控制变量

| Factor | Levels | Reason |
|---|---|---|
| Function class | quadratic, affine, sigmoid, cubic, ReLU, tanh | exact theory, positive/negative controls, ML relevance |
| Base input/direction | fixed per case; supplied primary values | isolate step dependence |
| Random initialized networks | 10 seeds, paired depths 1 and 3 | local smoothness across model instances |
| Width | two input/output and hidden units | exact verification feasible on CPU |
| Precision | NumPy float32, float64 | distinguish numerical errors from truncation |
| Nominal step | $10^{-1},10^{-2},\ldots,10^{-12}$ | span signal, asymptotic and rounding regimes |
| Approximation | first vs second order | paired evaluation using the same actual increment |
| AD backend | NumPy analytic, PyTorch reverse/forward/nested JVP | independent derivative implementation |

Five deterministic controls + 20 network instances = 25 cases. The sweep produces 600 rows (25 × 2 × 12). Each eligible row records both errors; ReLU E2 is intentionally missing. The PyTorch float64 verification additionally performs 25 per-case derivative comparisons and repeats the 12-step first-order sweep (300 comparisons). No data download, fitting of network weights, GPU or statistical train/test split. The random seed is an index of initialized inputs/weights, not a sample of data points or training runs.

Use NumPy PCG64 `default_rng(seed)`: for each seed draw two-dimensional $x$, then $v$ normalized by its Euclidean norm, then three 2×2 Gaussian weight matrices scaled by $.7/\sqrt2$. Pair depths by using the same first-layer weight, input and direction. Biases are zero. The deterministic primary direction remains unnormalized, exactly as specified by the user. Serialize float values to 12 significant digits; fit calculations use full precision in-memory. Float32 inputs, weights, epsilon and arithmetic are cast explicitly. The actual realized step norm is recorded independently of the nominal small step.

## 3. Algorithmic protocol / 逐步实验流程

1. **Define function and base point.** Preserve the parent quadratic example $f=(x_1^2+x_2,x_1x_2)$ and the supplied $x=(1,2),v=(1,-2)$. Define controls and extensions in `cases()`.
2. **Analytically calculate derivatives before perturbation.** At the base point evaluate $J_f(x)$ and $b$. Do not recalculate the Jacobian at $x+\epsilon v$, since it would change the model being tested. For tanh use the layerwise recurrences in the report; these avoid materializing a Hessian tensor.
3. **Evaluate baseline output once.** Cache $f_0=f(x)$ and $a=Jv$. This minimizes repeated work and ensures the same baseline for each step.
4. **Choose the step grid.** Start at $10^{-1}$ and decrease by a factor of ten until $10^{-12}$. The first four steps form a fixed fit window, selected for the user's original epsilon list. It is not selected from the measured outcomes.
5. **Create the perturbed input.** Cast $\epsilon$ to the target precision, compute $x_p=x+\epsilon v$. Record $\|x_p-x\|_2$ to detect complete collapse of the step. The ideal norm is $\epsilon\|v\|$; they may differ at finite precision.
6. **Measure actual output change.** Re-evaluate the original forward function at $x_p$, then subtract $f_0$. Do not substitute its Taylor formula here; that would make the test circular.
7. **Apply first-order model.** Compute $\hat\Delta_1=\epsilon a$. The residual vector is $r_1=\Delta f-\hat\Delta_1$. Preserve the component-wise sign until after the vector subtraction; then take Euclidean norm.
8. **Apply second-order model.** Use the *same* $\Delta f$, subtract $\hat\Delta_1+\tfrac12\epsilon^2 b$, and compute $E_2$. Skip at the ReLU kink. For exact affine and quadratic second-order truncation, observed errors reflect floating point, not a valid log-log truncation order.
9. **Derive normalized diagnostic.** Compute $C_{\mathrm{obs}}=E_1/\epsilon^2$ and compare with $C=\tfrac12\|b\|$. In exact quadratic arithmetic their ratio is exactly 1. In smooth maps it should tend to 1 only where $b\ne0$ and numerical noise is sufficiently small.
10. **Recover empirical slope.** On the fixed window solve ordinary least squares for $\log_{10}E=a+p\log_{10}\epsilon$. Reject a fit if any selected error is zero or non-finite; do not replace zeros, clip data to make a line, or choose a new window after seeing results. For exactly zero mathematical remainders (affine E1/E2, quadratic E2), report slope not applicable regardless of measured nonzero roundoff.
11. **Independently verify derivatives.** Rebuild native torch forward without NumPy derivatives, use both forward and reverse Jacobian, JVP, and nested JVP. Compare absolute max errors at base point and absolute differences of the 12 raw error norms. Absolute tolerance is appropriate for these bounded, tiny cases; relative tolerance could be ill-defined for zero derivatives.
12. **Save full data and summarize.** Write `sweep.csv`, `fits.csv`, `summary.json`, and `torch_verification.json`. Generate a figure on logarithmic axes. Zero values cannot appear on log axes but should remain in raw measurements. Report quartiles for repeated configurations as descriptive spread, not as sampling confidence intervals.
13. **Run tests and interpret failures.** Use the predeclared criteria below. Compare all results against the derivations. Record failures, including non-finite or zero errors; a failed fit can be an expected numerical finding rather than a defective algorithm.

## 4. Metrics / 评价指标

$$E_1=\|f(x+\epsilon v)-f(x)-\epsilon Jv\|_2,\quad
E_2=\|f(x+\epsilon v)-f(x)-\epsilon Jv-\epsilon^2 b/2\|_2.$$

$$R_k=E_1(\epsilon_k)/E_1(\epsilon_{k+1}),\quad p_k=\log_{10} R_k\quad\text{(tenfold reductions)}.$$

For the four-step float64 quadratic reference, compare $E_1$ to exact $\sqrt5\epsilon^2$ with relative error tolerance $10^{-6}$, fit $p$ to 2 within $10^{-6}$. For cubic and ReLU convention, fit to 3 and 1 respectively within $10^{-10}$ (float64; controlled exact powers). Affine maximum measured float64 error below $10^{-14}$; not a claim of exact floating-point equality. For smooth sigmoid and tanh at $10^{-4}$ require $E_2<E_1$ and a central-difference JVP within stated unit-test atol/rtol (atol $10^{-8}$, rtol $10^{-5}$); report slopes descriptively instead of forcing every random case into an arbitrary interval. Independent PyTorch check uses $10^{-12}$ absolute per metric. Unit tests include dtype consistency, deterministic regeneration and zero-fit handling.

## 5. Precision experiment interpretation / 数值稳定性

When $\epsilon$ becomes small, rounding affects $x_p$, the two forward evaluations, and their subtraction. A model $E_\mathrm{meas}\lesssim C\epsilon^p+Ku$ (heuristic for bounded scales) explains departure from the trend but not all zeros or irregular errors. In the primary case $Jv=0$, a zero output difference can yield an observed error of zero; this is not more accurate than the exact curve. In other cases $Jv\ne0$, input collapse can leave a nonzero artificial $\epsilon Jv$ prediction even when computed actual change is zero. A numerical Taylor test therefore has an interpretable intermediate regime rather than universally improving as step tends to zero.

## 6. Data dictionary / 数据字典

| File | Fields and interpretation |
|---|---|
| sweep.csv | case, family, dtype, epsilon (nominal), step_norm (realized), e1, e2, e1_over_eps2, curvature_coefficient, theoretical_e1 (primary quadratic only) |
| fits.csv | case, family, dtype, p1_fit, p2_fit (fixed interval or blank), errors and curvature diagnostic at 1e-4, first_collapsed_step (first encountered descending step or blank) |
| summary.json | versions, counts, reference reductions, network slope medians/ranges, selected control fits |
| torch_verification.json | runtime version/device/dtype, smooth-case max discrepancies, per-case comparisons and ReLU convention flag |
| unit_tests.txt | actual unit-test output |
| convergence.png | exact and observed quadratic, control orders, and paired network median/interquartile ranges |

Empty fields are not zeros; they mean inapplicable/unavailable (e.g. no collapse observed, non-differentiability, a zero in the fixed fit interval, or a theoretically zero residual). Do not read raw errors as percent differences; they are absolute Euclidean norms in output units.

## 7. Reproducibility and future extensions / 复现与深化

Run the commands in the manuscript. The scripts write results relative to their own directory; no data is required. To extend the study, preregister a more systematic unit-direction grid and trained-model checkpoints; add high-precision or symbolic benchmarks for non-quadratic examples, then compare directional Taylor order and HVP predictions in scalar loss optimization. Keep trained-network results separate from this initialization study. Do not tune the perturbation range in response to an inconvenient slope and report it as a predetermined test.
