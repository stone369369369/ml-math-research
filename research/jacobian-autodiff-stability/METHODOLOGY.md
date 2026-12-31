# Detailed Research Methodology / 详细科研方法

This protocol complements Sections 1–10 of the [main manuscript](README.md). The experiments are a mechanism-focused CPU pilot using deterministic synthetic networks rather than a trained-model benchmark. Below is the exact executed design, not a proposed dataset study.

## 1. Operationalizing the questions / 把研究问题转化为可检验指标

| Question | Intervention | Observable | Acceptance / interpretation |
|---|---|---|---|
| RQ1 derivative fidelity | Explicit Jacobian vs matrix-free JVP/VJP vs PyTorch | relative errors, adjoint residual, central difference | analytic/AD deviations below 1e-8 for this controlled grid |
| RQ2 signal transport | independently vary skip and branch scaling | largest/smallest singular value, numerical rank, unit-q VJP norm | descriptive paired comparisons; not generalization |
| RQ3 finite compute | iterate budget 1,4,16 | relative error vs explicit SVD, median/IQR/worst | no universal convergence threshold assumed |
| RQ4 numerical precision | dtype and derivative evaluation formula; direct product vs logs | derivative values, zeros, log gain error | stable expression expected to avoid cancellation until actual underflow |

These are design hypotheses based on algebra and prior work; the study is not preregistered. RQ1 is an implementation check, not proof of a universal correctness claim. RQ2–4 are controlled comparisons about the chosen networks, not hypotheses about population-level training performance.

## 2. Design and data generation / 实验设计与数据生成

### Step 1: define independent seed-width units
Use NumPy default_rng with SeedSequence([seed,width]), seeds 0 through 9, widths 8 and 32. For each seed-width:
1. Draw input x from independent standard normals, no input normalization.
2. Draw vectors v and q from independent standard normals; divide each by its Euclidean norm to produce unit probes.
3. Draw one depth-32 stack of independent Gaussian square weight matrices, multiply by 0.7/sqrt(width).
4. Use the first D matrices for each depth D in {2,8,32}. No bias, no tasks, labels, loss optimization or data filtering.

For identical seed-width-depth, reuse x,v,q and all W for every architectural condition. The 240 rows are 20 seed-width units observed under repeated conditions. The 10 seeds at each fixed width are the units for paired analysis. Never count probes or individual layer values as extra independent seeds.

### Step 2: choose orthogonal factors
For each unit and depth, execute all four conditions:
- skip=0, scaled=0: h=tanh(W h)
- skip=0, scaled=1: h=tanh(W h)/sqrt(D)
- skip=1, scaled=0: h=h+tanh(W h)
- skip=1, scaled=1: h=h+tanh(W h)/sqrt(D)

Depth scaling is fixed during differentiation (not a parameter). The two factors are crossed, so scaling can be compared while holding skip fixed and vice versa. The same W arrays do not imply the same activation states: changing architecture changes the forward trajectory, which is the total intervention studied here.

## 3. Derivative algorithm: dense reference and matrix-free operators / 核心算法

### Step 3: forward pass and cache
Initialize h=x. For each l from 1 to D:
1. z=W_l @ h
2. t=tanh(z)
3. a=exp(-2*abs(z)); d=4*a/(1+a)^2 elementwise
4. cache (W_l,d)
5. update h=s*h+c*t

The cache stores the exact evaluation trajectory used by the derivative calculation. Do not recompute derivatives using a perturbed or different forward state. Matrix-free means not materializing the global Jacobian, not eliminating all matrices.

### Step 4: explicit Jacobian reference
Set J_0=I (width × width).
For each l:
- Matrix A_l = diag(d).
- B_l = sI+c A_l W_l. In code A_l W_l is d[:,None]*W_l (rowwise).
- J_l = B_l @ J_(l-1).
Obtain final J_D. Use SVD in NumPy float64 as numerical reference. For wide/deep systems this is expensive, so the reference is intentionally small.

Compute numerical rank as count of singular values larger than width × machine-epsilon × sigma_max. Values below tolerance are not reliable evidence of true rank deficiency. Record all three quantities sigma_max, sigma_min and numerical_rank.

### Step 5: forward-mode JVP
Set u=v. For each cached (W,d), calculate temp=W@u, temp2=d*temp, u=s*u+c*temp2. Return u. Compare with J@v using relative vector norm error. At every step dimensions are width; no global Jacobian is used.

### Step 6: reverse-mode VJP
Set r=q. Iterate the cache in reverse: temp=d*r, temp2=W.T@temp, r=s*r+c*temp2. Return r. Compare with J.T@q. Under scalar loss L=q.T@f(x), r is exactly the analytic input gradient at x. q is fixed and unit-normalized. The output probe norm is 1, so norm(r) is the directional gain.

### Step 7: pair and independent difference check
Evaluate left=q.T@u and right=v.T@r; compare difference normalized by max(norm(u),norm(r),float64 tiny). This scale avoids unstable relative error when the scalar is nearly zero. Check central difference with v fixed:
1. Re-run only the forward computation at x+epsilon*v.
2. Re-run at x-epsilon*v.
3. Subtract and divide by 2*epsilon, epsilon=1e-5.
4. Compare the resulting vector against JVP, not against a different direction or independently sampled network.

Relative error definition: norm(estimate-reference)/max(norm(reference), float64 tiny). The norm uses max-abs rescaling before taking an ordinary Euclidean norm; this reduces premature square underflow. For a true zero reference, the relative-error scale must be interpreted cautiously.

## 4. Budgeted spectral diagnostic / 有限预算谱诊断

### Step 8: approximate the largest singular value
Using the already cached local derivatives and the same initial v:
1. Normalize initial v.
2. Compute a=JVP(v), then b=VJP(a), giving J.T@J@v.
3. If b is zero, stop and record zero for remaining checkpoints (the zero case is not an unconditional certificate of a zero operator).
4. Normalize v=b/norm(b).
5. At k=1,4,16 compute estimate=norm(JVP(v)), adding one checkpoint JVP each.
6. Compare with dense SVD sigma_max; absolute relative error = abs(estimate-sigma_max)/sigma_max.

One matrix-free run has 16 JVP/VJP pairs and three checkpoint JVPs, hence 35 calls. For independent budget b with one final estimate, count 2b+1 calls. These are operator-call counts, not measured runtime. Preserve all checkpoint errors in the same row, because independently restarting each iteration budget changes the sample.

Interpretation: spectral gap governs convergence; max singular value only measures one worst-case local stretching factor. A relative residual can diagnose an approximate eigenpair but by itself does not establish that it is the largest eigenpair. An improved future stopping criterion should test multiple starts and compare against known reference spectra.

## 5. Precision ablation / 精度实验

### Step 9: cancellation vs underflow in activation derivatives
For float32 and float64, evaluate z in {0,8,16,20,40,80,-20,-80}.
1. Form stable sigmoid forward p with sign-aware exponent.
2. Naive derivative = p*(1-p).
3. Stable derivative = exp(-abs(z))/(1+exp(-abs(z)))^2.
4. Naive tanh derivative = 1-tanh(z)^2.
5. Stable derivative = 4*exp(-2*abs(z))/(1+exp(-2*abs(z)))^2.
6. Record both raw numeric results, including exact zeros; do not delete saturation cases or replace them with arbitrary epsilon.

In real arithmetic the paired expressions agree; difference reflects evaluation in finite precision. Positive and negative sigmoid logits need not exhibit symmetric floating-point rounding even when mathematical derivatives are symmetric. Float64 is not arbitrary-precision ground truth.

### Step 10: direct product vs layerwise log rescaling
Use a scalar sigmoid chain with unit weight and zero logit at its reference point in every layer, feasible by using biases chosen to center each layer at the reference input. This realizes each derivative as exactly 0.25 in real arithmetic.
For depth {20,50,75,100,200,600} and each dtype:
- Direct: start g=1; multiply by 0.25 D times in dtype; record direct, including zero.
- Normalized: start s=1, logg=0; multiply s by 0.25, add log(abs(s)) in float64 accumulator, normalize s by abs(s) each step.
- Exact log10 reference: -D*log10(4).
- Compare absolute error in log units.

For vector networks, log_vjp likewise normalizes each reverse step and accumulates its norm's logarithm. The study compares log_vjp result and direction against ordinary VJP whenever the latter is nonzero (all pilot network rows). Record absolute log difference and relative direction error independently. When a zero occurs within a layer, the normalized method cannot distinguish mathematical from floating-point zero.

## 6. Independent automated verification / 独立验证

### Step 11: PyTorch
Use float64 CPU; convert the same NumPy arrays to PyTorch tensors. Define only the primal composition with torch.tanh; do not call the manual backward formulas. For each configuration:
- jacrev and jacfwd compute the full input Jacobian independently.
- jvp obtains the directional derivative for v.
- vjp returns a pullback; apply to q.
- grad differentiates scalar q.T@f(x).
- Compare all five outputs with the NumPy reference/control at identical x and weights.

Additional non-network checks: softmax Jacobian at (0,0,0), affine parameter gradient r x.T, affine HVP via jvp(grad(L)) vs A.T@(A@v). At z=20,40,80 in native float32/float64, record torch.sigmoid and torch.tanh autograd gradients separately. Native saturated AD is not the same computational expression as stable analytical derivatives; the separate results document the numerical difference rather than forcing false equality.

### Step 12: automated unit tests
Run seven checks: hand-computed two-layer Jacobian and products, adjoint identity, deep log rescaling, exact zero behavior, a known diagonal power iteration, float32 cancellation and scaled norm, and directional central difference. A failed test is a reproducibility blocker, not a result to discard.

## 7. Statistical reporting and audit trail / 统计分析与审计

Use one row per configuration in networks.csv; store factors, seed, all derivatives' diagnostic residuals, gain, numerical rank and power errors. For each width/depth/skip/scaled group, report median and quartiles over 10 seeds. For global numerical correctness report maxima across all 240 configurations, not averages only. Power budget summaries are descriptive across the mixed grid; group summaries and raw rows permit stratified analysis.

A paired descriptive example at width=32, depth=32:
- For each fixed seed compute log10(sigma_max of scaled residual) − log10(sigma_max of unscaled residual); median = -1.176, IQR [-1.238,-1.129]. All ten paired differences are negative.
- For each seed compute log10(probe gain of scaled residual) − log10(probe gain of plain unscaled); median = 5.390, IQR [5.258,5.502]. All ten differences are positive.

These comparisons are observed, not prespecified confirmatory inference. No p-values, independent-sample claims, or confidence intervals are presented. Repeat with new independent seeds before generalizing. The negative result (16-step worst error 8.05%) is kept, not removed.

## 8. Reproducibility checklist / 复现与下阶段验收

| Artifact | Purpose |
|---|---|
| study.py | forward/cache, explicit J, JVP, VJP, log VJP, spectral and precision experiments |
| verify_torch.py | independent autograd and HVP verification |
| test_study.py | deterministic regression and numerical checks |
| results/networks.csv | raw controlled trial records |
| results/precision.csv; chain.csv | finite-precision outputs including zeros |
| results/summary.json | aggregate results and environment |
| results/torch_verification.json | independent AD results and saturation checks |
| results/unit_tests.txt | actual recorded unit-test output |
| plot.py; results/diagnostics.svg | regenerate measured figure |

Run the commands in README. Confirm row count=240, all declared numerical checks pass and output JSON contains finite metrics. To extend: (i) use new seeds and broader widths/depths, (ii) benchmark CPU/GPU timing and memory against dense reference under identical dtype and model, (iii) test adaptive multistart estimates with held-out seeds and spectral error target, (iv) derive parameter Jacobians using functional_call and compare GGN to full HVP, (v) evaluate trained real-data networks and finally Transformer blocks. Do not conflate these proposed experiments with the completed pilot.
