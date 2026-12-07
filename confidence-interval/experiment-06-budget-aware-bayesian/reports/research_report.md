# Budget-aware certified predictive variance: controlled operator pilot

## Abstract
We study an exact-arithmetic residual-based interval for the quadratic inverse form and test adaptive CG versus Jacobi PCG under product budgets. Results demonstrate the benefit of a favorable diagonal preconditioner on a controlled SPD family, not a general Transformer speedup.

## Design
Five seeds 7,17,27,37,47; d=64,256; base diagonal condition ratios 100,10000; 32 independent uniform query vectors per operator; six iteration caps 4,8,16,32,64,128; two methods. 20 operator settings, 640 distinct queries, 7680 method/cap solves and 240 aggregate rows. H=D+vv^T, D geometrically spaced from 1 to base ratio, v_i=sqrt(D_ii)*(2U_i-1)/sqrt(d). A 32-bit LCG generates synthetic inputs. The base ratio is not the exact condition number of H. Use alpha=1 and relative certificate tolerance .01. Each cap counts solver iterations plus one final true-residual product; all reported costs include that product. Exact reference uses Sherman-Morrison. The benchmark was executed in JavaScript, and run.js reproduces the same algorithm. No dependency installation needed.

## Measured means across 20 operator settings
|Method|Cap|Relative variance error (%)|Mean HVP|Certified (%)|
|---|---:|---:|---:|---:|
|CG|4|60.271328|5|0|
|CG|16|30.557162|17|1.25|
|CG|64|2.022724|41.99375|50|
|CG|128|0.124004|60.93125|75|
|Jacobi PCG|4|0.0030563|2.6828125|100|
|Jacobi PCG|16|0.0030563|2.6828125|100|
|Jacobi PCG|64|0.0030563|2.6828125|100|
|Jacobi PCG|128|0.0030563|2.6828125|100|

No bound violations were observed under the numerical check tolerance of 1e-9 in absolute variance. This is a numerical sanity check, not a floating-point proof. PCG stops early because the benchmark diagonal captures almost all anisotropy. A low mean error does not guarantee that every query meets the tolerance. CG at cap 128 certifies only 75%, despite mean error below 1%.

## Cost–accuracy interpretation
The PCG point has lower mean error and fewer products than each shown CG point on this favorable operator family. Product counts exclude the analytic oracle and data generation; diagonal setup is cheap here and not equivalent to obtaining a neural GGN diagonal. No wall-clock claim. Compare rotated operators, correlated low-rank spectra, realistic neural GGN, measured setup costs and independent query sets before claiming general efficiency.

## Next experiments
Lanczos residual stopping, Hutch++ and query-aware allocation of reference-solve tolerances are derived but not executed. A cost-matched comparison should jointly optimize rank, probe count and CG budget on disjoint validation sets and include direct CG, diagonal and low-rank baselines. Full-network Transformer GGN, MNIST and Fashion-MNIST remain proposed. Supplied NumPy/PyTorch verification script has not been executed. The pilot is not a novel method or peer-reviewed finding.
