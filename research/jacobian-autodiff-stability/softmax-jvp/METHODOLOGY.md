# Detailed Methodology / 详细研究方法

Companion to [the ten-standard bilingual manuscript](README.md). Original measured values are archived without modification in [the CSV](results/softmax_jvp_results.csv).

## 1. Scope and hypotheses / 研究范围与假设

The unit of analysis is a single length-K Softmax directional derivative, not a full neural network. Compare dense end-to-end JVP (Softmax → construct diag(s) − ssᵀ → matrix-vector product) vs structured end-to-end JVP (Softmax → inner product → subtraction → multiplication). Primary comparisons are within the same K and same input pair. H1: increasing advantage in time; H2: quadratic vs linear storage; H3: agreement within Float64 tolerances; H4: successful structured execution through 100,000 dimensions, not general LLM speed.

## 2. Controlled environment / 控制变量

- AMD EPYC 9V45, CPU, Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu.
- Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS to 1 before imports and torch.set_num_threads(1).
- NumPy Float64, standard-normal random logits and perturbations generated independently by a fixed default_rng(42) stream; shared inputs across methods.
- K = 100, 500, 1000, 2000, 4000, 10000, 50000, 100000. Three distinct input pairs per K. This is one seed, not three independent seeds.
- Cap explicit allocation at K=4000; larger dimensions are structured-only with independent Torch verification. Avoid extrapolated dense timings.

## 3. Execution procedure / 逐步实验操作

1. Generate the frozen vectors z and v for each input pair. Use max-shifted Softmax to avoid exponent overflow for ordinary finite inputs.
2. Evaluate analytic matrix-free JVP. Independently call native PyTorch `torch.func.jvp` on `torch.softmax` with the same Float64 inputs.
3. Assert elementwise agreement with rtol=1e-8 and atol=1e-12. Also verify the sum of matrix-free components equals zero to absolute tolerance 1e-12.
4. For K≤4000, evaluate explicit dense result, assert the same tolerances, and record relative L2 discrepancy. Do not attempt a dense allocation above that threshold.
5. Measure each function independently using `tracemalloc.start()`, one function call, `get_traced_memory()[1]`, and `stop()` in a finally block. Inputs are created outside the tracing interval. Report maximum traced peak across three input pairs. Tracing is disabled during all time measurements.
6. Warm up each available function three times per input pair.
7. Time the complete function using `time.perf_counter_ns()` around the call. For each of 20 timed repetitions, alternate dense-first and matrix-free-first when both are present. Larger K executes only matrix-free. Random generation, Torch checks, memory tracking and printing are outside timed regions.
8. Pool 60 timings per method per dimension (3×20), convert ns to μs, and report median and interquartile range. There are 480 matrix-free timings, 300 dense timings, 24 independent input-pair comparisons with PyTorch, and 15 paired dense comparisons. These counts are not counts of independent timing observations because repeated calls share inputs and machine state.
9. Export the per-dimension aggregate rows to CSV. Missing dense values remain blank, not zero. The stored original CSV corresponds to the prior executed run. Additional runs use a different output file.

## 4. Evaluation metrics and acceptance / 评价指标与验收

| Metric | Definition / 定义 | Interpretation / 解释 |
|---|---|---|
| Dense/free median time | median over 60 timings, μs | End-to-end single JVP time; excludes setup |
| IQR | Q75 − Q25, μs | Timing dispersion, not a confidence interval |
| Speedup | dense median / free median | Only for dimensions with both methods |
| Relative L2 error | norm(dense-free)/max(norm(dense), float64.tiny) | Maximum across three input pairs; not meaningful if reference is essentially zero |
| Torch absolute error | max(abs(free − torch_ad)) | Maximum across vector components and three pairs |
| Traced peak | maximum of three separately traced function peaks, bytes | Additional tracked allocation, not process RSS |
| Theoretical dense/vector bytes | 8K² and 8K | Float64 array payloads only, no intermediates |

Correctness gate: NumPy dense/free and PyTorch AD/free elementwise checks pass at the stated tolerances wherever computed; probability conservation check passes. For near-zero analytic results, absolute tolerance is more informative than a relative error. Performance gate: report measured median ratio and IQR, without assuming a universal speedup. Scalability gate: code successfully evaluates matrix-free and independent AD through the largest tested K while omitting unmeasured dense values.

## 5. Interpretation / 结论边界

The observed end-to-end median ratio at K=4000 is 323.99× (dense 27721.797 μs vs free 85.5625 μs). The free IQR at that K is 101.33375 μs, so this is a noisy pilot ratio, not a certified performance guarantee. Execution conditions change after dense testing stops; the apparently faster K=10000 timing compared to K=4000 prevents interpreting the whole timing series as strictly increasing. Traced allocations at K=4000 are 256033440 and 96288 bytes respectively. Maximum relative L2 error over measured pairs is 7.80e-16; maximum absolute discrepancy to native Torch over all pairs is 2.78e-17. H1 and H3 are supported within the pilot, H2 is analytically established for these implementations, and H4 is supported only for isolated single-vector Softmax.

## 6. Reproduction and next experimental controls / 复现与下一步

```bash
python -m pip install -r requirements.txt
python softmax_jvp_benchmark.py --output reproduced_results.csv
# Optional short correctness smoke run, not a replacement for the archived benchmark:
python softmax_jvp_benchmark.py --trials 1 --repeats 1 --dense-max 500 --output smoke.csv
```

A stronger study should preregister multiple independently seeded input sets and independent process-level repeats, measure peak RSS (and allocated GPU memory for CUDA), distinguish cold vs warm cache, include a precomputed-dense baseline for repeated products, test different logits scales and near-constant directions, compare Float32 and reduced precision, and report batched attention measurements with confidence intervals. Analytic complexity and empirical performance must be reported separately. For further research, connect this module to JVP/VJP adjoint consistency, HVP and Lanczos; this run does not claim Transformer training improvements.
