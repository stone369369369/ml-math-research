# Detailed Research Methodology / 详细科研方法

## 1. Research design / 研究设计

A controlled mathematical/numerical validation study, not trained-model inference. The object is the local derivative of finite-logit Softmax; an analytical result is the ground truth for a symmetric family. General distributions validate independently proved invariants. This separates correctness of a formula from an empirical hypothesis about training.

研究采用控制变量法：固定非主导类别分配时改变主导概率；固定主导概率时改变尾部拆分；再用不同类别数、随机 logits 与独立自动微分检验数学结论的适用范围。

| Hypothesis | Testable prediction | Failure criteria |
|---|---|---|
| H1 / 半正定 | Every eigenvalue nonnegative within roundoff; an exact null direction | Minimum below -1e-12 or null residual >= 1e-12 |
| H2 / 解析特征值 | Closed form agrees with symmetric eigensolver | Absolute spectrum error >= 1e-12 |
| H3 / 非单调曲率 | K=3 largest eigenvalue peaks at a=.5; afterward shrinks | Peak mismatch or analytic comparisons fail |
| H4 / 置信度不充分 | Fixed dominant a=.75, uneven tail changes eigenvalues | All spectra identical within tolerance (would contradict the proposed differences) |
| H5 / Hessian 等价 | Native Softmax AD and CE Hessian equal manual J; HVP equal JVP | Any listed absolute error >= 1e-12 |

A deterministic pilot validates consistency; no statistical significance test is appropriate for exact identities. The threshold is an absolute numerical tolerance, not a relative accuracy certificate or formal machine-error bound.

## 2. Variables and controls / 实验变量与控制

| Category | Operational definition |
|---|---|
| Independent / 自变量 | dominant probability a; K; asymmetry t; raw-logit standard deviation multiplier |
| Dependent / 因变量 | sorted eigenvalues, trace, restricted condition, null residual, JVP error, AD discrepancies |
| Control / 控制变量 | same float64 CPU, same stable Softmax, unit probability mass, equal non-dominant probabilities in A |
| Baselines / 对照 | closed form; dense symmetric eigensolver; original five user anchor cases; native automatic differentiation |
| Seed / 随机性 | seeds 0–4; paired scale conditions reuse the same raw logits |
| Exclusions / 排除 | a=1 as a finite-logit point; zero-probability and masked rows in this finite-logit study |

## 3. Data generation / 数据生成

### 3.1 Anchor replication / 原始五点复现
Use the supplied a ∈ {1/3, .5, .75, .9, .99}. Set b=(1-a)/2. Use NumPy array [a,b,b]. Theoretical values and numerical values are saved separately without rounding; ordering is ascending. No random choices.

### 3.2 Experiment A — confidence × class count / 置信度与类别数
1. Fix K=3,5,10,32 in turn. For K=3, linspace(1/K,.999,201); otherwise 101 points.
2. Add [.5,.75,.9,.99,.9999,.999999,.99999999]; remove duplicates and sort. 532 total executed cases.
3. Set s=[a,b,...,b] with b=(1-a)/(K-1). Assert finite positive entries and sum to 1 within tolerance.
4. Build reference D=diag(s), outer product P=ss^T, J=D-P.
5. Compute ascending eigvalsh(J), retaining tiny negative computed values.
6. Compare all K eigenvalues to [0, b repeated K-2 times, Kab]. Save absolute max error, positive spectral extrema, trace, and restricted condition number λmax/λmin+ (for this finite and controlled family).
7. The analytic derivative of the predicted largest eigenvalue is K(1-2a)/(K-1); include a=.5 exactly so the observed maximum is not a grid artifact. Check near-one convergence without treating a=1 as finite logits.

Why: equality of the two tail probabilities removes confounding due to tail allocation, enabling an exact eigensystem. Extending K tests whether three-class findings transport to other class counts. Grid points are deterministic, not independent random draws.

### 3.3 Experiment B — asymmetry at fixed confidence / 固定置信度尾部拆分
1. Fix K=3 and a=.75 for every condition.
2. Use 99 equally spaced t in [.01,.99]. Construct s=[.75,.25t,.25(1-t)].
3. a remains the maximum for each t. At t=.5 this is the symmetric control.
4. Rebuild J, compute all eigenvalues and diagnostics; compare extrema to t=.5.
5. Plot the smallest positive and largest eigenvalues against t. This tests whether equal maximum probability implies equal spectrum. It does not: the allocation of residual mass matters. Exchanging tail coordinates is a permutation similarity, so t and 1-t have identical spectra in exact arithmetic.

### 3.4 Experiment C — random logits / 随机 logits 压力测试
1. Set seeds 0–4 via np.random.default_rng(seed).
2. For each seed and K∈{3,10,32}, draw 5 standard normal vectors; use the same vector under scale .1,1,5.
3. Compute z=scale×raw, then s=exp(z-max(z))/sum(exp(z-max(z))). Shift makes exponents nonpositive and avoids overflow.
4. Check PSD (within tolerance), null direction, trace, universal eigenvalue upper bound .5, JVP agreement.
5. Save each record with seed, K, trial, scale, dominant probability and metrics. 5×3×5×3=225 cases. This is a correlated paired stress test, not 225 independent population observations. No regression, p-values or significance claims.

## 4. Algorithm / 算法步骤（公式—代码对应）

For every NumPy probability vector:

~~~python
s = np.array(probabilities, dtype=np.float64)
D = np.diag(s)              # Step 1: diagonal of probabilities
P = np.outer(s, s)          # Step 2: outer product
J = D - P                   # Step 3: analytic derivative
ev = np.linalg.eigvalsh(J)  # Step 4: ascending symmetric eigenvalues
v = np.linspace(-1, 1, len(s))
dense = J @ v               # Step 5: dense directional product
free = s * (v - s @ v)      # Step 6: structured directional product
~~~

Step 1 yields D_ii=s_i; step 2 yields P_ij=s_i s_j; subtract to obtain each partial. Step 4 uses the symmetric eigenproblem Jv=λv, not numerical optimization or learning. Step 6 first computes scalar μ=s^Tv, broadcasts v-μ, then multiplies elementwise. It is O(K) and is a building block for later budgeted Lanczos. Dense construction O(K²) memory; generic dense eigendecomposition O(K³) operations. These are theoretical costs, not measured timing.

## 5. Metrics / 评价指标

Let sorted numerical eigenvalues be λhat and exact symmetric-family eigenvalues λ.
- E_spec=max_i |λhat_i−λ_i|. Absolute error avoids division by analytic zero.
- E_null=||J1||∞; verifies common logit shift invariance.
- E_trace=|Σ_i λhat_i−(1−s^Ts)|.
- E_JVP=||Jv−s⊙(v−s^Tv)||∞; v is deterministic linspace(-1,1,K).
- λmin≥−1e-12 (PSD within numerical tolerance), |λmin|<1e-12 (zero eigenvalue), λmax≤.5+1e-12 (universal bound).
- λmax and λmin+ report absolute curvature; κ+=λmax/λmin+ describes relative conditioning in the orthogonal complement, not full-space invertibility.
- For AD: entrywise max absolute Jacobian/Hessian error, sorted eigenvalue max absolute error, infinity norms for JVP/HVP/gradient errors.

Do not take absolute values or clip eigenvalues to manufacture PSD. Tiny negative values are expected when the exact value is zero; report them. In saturated cases, absolute tolerance may conceal relative errors, so do not infer reliable numerical rank from small eigenvalues. Exact rank follows the mathematical proof.

## 6. Independent PyTorch verification / 自动微分详细步骤

1. Input 25 designed cases (five original K=3, five each K=5/10/32, five fixed-confidence asymmetric splits) and 45 seeded random cases (five seeds × three K × three scales, one base vector per seed/K). The AD random draws are a separate test set; they need not be identical to the NumPy random sweep.
2. For designed probability vectors use z_i=log(s_i) so Σ exp(z)=1. For random conditions use the actual finite logits. Compute reference s with stable NumPy Softmax on the same z, avoiding conflating representation error with derivative error.
3. Create torch.float64 CPU x. Native Softmax forward f(x)=torch.softmax(x,dim=0).
4. Compute torch.func.jacrev(f)(x); no manual Jacobian is used in f. Compute torch.linalg.eigvalsh on this derivative.
5. Define native cross entropy via F.cross_entropy(x.unsqueeze(0), target). Use argmax and argmin labels as separate conditions; uniform ties may give identical targets. Compute torch.func.hessian(loss)(x).
6. Compute torch.func.jvp(f,(x,),(v,)) for Softmax JVP. For CE HVP, compute torch.func.jvp(torch.func.grad(loss),(x,),(v,)). Compare to NumPy matrix-free Jv. Check grad(loss)=s-y.
7. For CE metrics take maximum across the two target evaluations per case. Save case ID, K and six metrics. Fail if any error >=1e-12. Report maximum across 70 cases, 140 target evaluations. These are precision checks rather than independent statistical samples.

Why two labels? Softmax Jacobian and the CE logit Hessian are target-independent while CE gradient is target-dependent. This explicitly distinguishes tiny curvature from vanishing loss gradient for confident incorrect predictions.

## 7. Execution, reproducibility, and validation / 复现及验收

Requirements pinned to versions actually used (PyTorch CPU runtime 2.16.0+cpu). Python 3.12.16. No data download or GPU.

~~~bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python study.py
python -m unittest -v > results/unit_tests.txt 2>&1
OMP_NUM_THREADS=1 python verify_torch.py
python plot.py
~~~

Run from this directory. Seven tests verify anchor spectra, hand eigenvectors, general K family, variance identity, shift invariance and JVP, nonmonotone peak/restricted conditioning, and tail asymmetry. The Python scripts assert invariants and stop on failure. JSON summarizes observed worst errors; CSV preserves raw precision. SVG plots executed CSV data, not invented results.

| Output | Audit purpose |
|---|---|
| results/anchors.csv | Five original values and exact vs numerical |
| results/symmetric_sweep.csv | Full confidence/K sweep |
| results/asymmetric_tail.csv | Matched-a tail split |
| results/random_logits.csv | Seeded random stress |
| results/summary.json | NumPy run environment, counts, extrema, residuals |
| results/torch_checks.csv | Independent AD row-level checks |
| results/torch_verification.json | AD environment and worst errors |
| results/unit_tests.txt | Executed regression tests |
| results/spectrum.svg | Three diagnostic panels |

## 8. Results interpretation and future extension / 解释及延伸

The symmetric family has a provable nonmonotone top eigenvalue with exact maximum at a=.5. At a→1, both positive eigenvalues vanish, but the restricted condition number tends to K, not infinity. A fixed confidence does not guarantee fixed spectrum: asymmetry changes the smallest and largest eigenvalues. Output-space curvature is not prediction correctness or calibration. The full parameter Hessian includes model second derivatives and can be indefinite.

Next (proposed, not executed): implement residual-aware matrix-free Lanczos for logit Hessian, compare top-k Ritz values / relative errors / residual norms at K≥1,000 with explicit small-K references, and then evaluate CE parameter GGN vs full HVP in an existing Transformer study. Use matched data splits, model initializations, update budgets, and report calibration (NLL, Brier, ECE) separately from curvature. Avoid drawing conclusions about uncertainty or convergence from this synthetic pilot alone.
