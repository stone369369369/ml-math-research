# Query-Calibrated Spectral Tails for Neural Last-Layer Laplace

## Abstract

This pilot extends the [synthetic low-rank posterior study](../low_rank_posterior/README.md) to trained multilayer neural networks and real handwritten images. We investigate whether a compact full-rank covariance with a scalar CG-calibrated spectral tail preserves joint contrast-logit uncertainty, compare it with prior-tail truncation, diagonal residual, a K-FAC-style baseline and a dense predictive-subspace oracle, and test an explicit failure of directional rank selection. A joint-covariance diagnostic improves approximation fidelity at additional computational cost. This is a reproducible research hypothesis and empirical study, not a claim of priority or new state of the art.

## Reproduce

```bash
python -m pip install -r statistics/neural_laplace/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python statistics/neural_laplace/study.py
python -m unittest discover -s statistics/neural_laplace -v
python statistics/neural_laplace/analyze.py
```

The bundled scikit-learn digits dataset needs no downloads. Environment: NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, CPU single-threaded BLAS. Ten trained MLPs, 520 method/domain evaluations, five passing numerical tests. [Derivations](derivations.md) · [Literature and novelty assessment](literature.md) · [Implementation](study.py) · [Tests](test_study.py) · [Summary](summary.csv) · [Paired differences](paired.csv). Per-seed raw tables: [200 clean](raw_200_clean.csv), [200 corrupted](raw_200_corrupt.csv), [1000 clean](raw_1000_clean.csv), [1000 corrupted](raw_1000_corrupt.csv).

## Experimental design

Use the [UCI handwritten digits subset distributed with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html): 1,797 8x8 grayscale images and ten classes. Train two-hidden-layer MLPs (64 -> 64 -> 64 -> 10, tanh hidden activations) using L-BFGS. Freeze the learned feature extractor; refit a 585-parameter identifiable contrast-space final layer with proper isotropic Gaussian prior precision 2. This is a conditional last-layer posterior with point-estimated features, not an all-weights Bayesian neural network. Each of five repeated stratified split seeds uses n=200 or 1000 training examples, separate validation images and 360 held-out test images. The corrupted test set adds fixed-seed Gaussian pixel noise (standard deviation 0.35 in [0,1] scale), clipped to [0,1]; it represents one controlled corruption, not arbitrary out-of-distribution detection.

Estimate top 64 eigenpairs of the exact last-layer curvature by matrix-free Lanczos. Candidate ranks are 8,16,32,64, sharing the same basis. Use 24 clean validation images with random unit-contrast directions for calibration (ablate down to 4). Evaluate two rank-selection criteria, with independent held-out validation inputs (not test data): (i) 24 directional variance CG references; (ii) complete 9x9 contrast-logit covariance on four images using 36 CG solves. Both target mean relative error <=10%, with rank-64 fallback. Predict via common, antithetic 512 Gaussian samples per image. The centering basis removes the softmax common-logit direction. Dense reference is the exact covariance of the *last-layer Gaussian Laplace approximation*, not an exact Bayesian posterior. Report mean joint contrast covariance Frobenius error, predictive-probability MAE, epistemic statistic MAE, NLL, multiclass Brier, accuracy and ten equal-width confidence-bin ECE. All methods share the same trained features and MAP head.

## Research results

### 1. Matched-rank ablation (1000 examples, clean test, k=16)

| Method | Joint covariance error | Mean probability MAE vs full |
|---|---:|---:|
| Diagonal | 113.71% | 0.0262 |
| Prior-tail low rank | 168.40% | 0.0201 |
| Diagonal residual | 121.87% | 0.0141 |
| K-FAC-style dense solve | 56.61% | 0.0018 |
| Dense predictive-subspace oracle | 55.76% | 0.0058 |
| Calibrated, 4 queries | 19.56% | 0.0011 |
| Calibrated, 24 queries | 19.10% | 0.0011 |

Diagonal and K-FAC are not rank-16 models; these are contextual baselines. The rank-16 oracle is based on Faller & Martin's validation-set optimal subspace formula; it is rank restricted while the calibrated tail has full rank and compact storage. It is not a comparison of equivalent posterior rank or a reproduction of the authors' scalable variant. Four vs 24 probes yield similar errors in this setting, so more calibration probes do not necessarily buy much accuracy. Fixed 4-probe timing conservatively charges the shared 24-probe calibration run; the experiment does not measure four-probe runtime independently.

### 2. Diagnosing and correcting a failed selection criterion

Directional validation meets the 10% threshold on all ten fitted models, yet the joint covariance error on held-out examples is about 18-19%. This directly falsifies the premise that a scalar variance threshold controls the joint covariance. The revised joint criterion succeeds on all ten validation sets and lowers average test error:

| Training n | Test domain | Directional adaptive | Joint adaptive | Mean rank directional / joint |
|---:|---|---:|---:|---|
| 200 | Clean | 18.02% | 6.29% | 14.4 / 38.4 |
| 200 | Corrupted | 17.90% | 6.47% | 14.4 / 38.4 |
| 1000 | Clean | 19.10% | 1.66% | 16 / 64 |
| 1000 | Corrupted | 18.98% | 1.80% | 16 / 64 |

For n=1000 clean, paired joint-minus-directional covariance error is -0.17444 ± 0.00364 SE; corrupted is -0.17182 ± 0.00447. These are descriptive SEs across five repeated split seeds, not formal independent-sample confidence statements; split overlap limits inference. The joint criterion needs higher rank and more CG work, so this is a fidelity/storage/runtime tradeoff, not a free improvement. The 1000-example joint policy always chooses the maximum tested rank.

### 3. Calibration and predictive fidelity are distinct

| n | Test domain | MAP NLL | Full Laplace NLL | Joint adaptive NLL |
|---:|---|---:|---:|---:|
| 200 | Clean | 0.3131 | 0.4105 | 0.4126 |
| 200 | Corrupted | 0.7641 | 0.8395 | 0.8405 |
| 1000 | Clean | 0.1082 | 0.1397 | 0.1396 |
| 1000 | Corrupted | 0.6235 | 0.6293 | 0.6292 |

The joint adaptive method closely matches the Gaussian reference; the reference itself has worse NLL than MAP in these settings. At n=1000 clean, MAP accuracy is 97.06%, but after corruption it is 78.89%. This exposes an important limitation: approximating an imperfect uncertainty model faithfully does not guarantee better calibration or predictive risk. The fixed prior is not tuned for test performance. Report the negative outcome rather than claiming improved uncertainty calibration.

### 4. Resource costs

For n=1000, the dense covariance stores 2,737,800 bytes; rank-64 joint adaptive stores 300,040 bytes (~9.1x smaller compact representation), directional rank-16 stores 75,016 bytes. Mean CPU covariance build times were ~0.45 s for dense, ~0.81 s directional, ~1.00 s joint (shared rank-64 eigensolver, CG diagnostics). Timings exclude training, curvature object construction and prediction, include dense factor/inverse for full; K-FAC uses a dense solve, not its optimized factor implementation. Stored bytes describe compact representation, not measured peak RAM/GPU memory. These last-layer experiments do not establish a speedup or full-network scalability.

![Matched-rank covariance fidelity](comparison.svg)

## Novelty assessment and next experiments

The [literature review](literature.md) identifies established last-layer/subnetwork, low-rank, K-FAC, Nyström, variational LLA and predictive-subspace methods. In particular, Faller & Martin (AISTATS 2026) already target predictive covariance accuracy. The narrow candidate contribution is calibration of the discarded covariance tail using independent matrix-free queries, and the empirical demonstration that a directional rank threshold must be distinguished from a joint contrast-covariance criterion. The targeted search cannot certify originality, and the mathematical components are largely established. Establish priority only after a broader prior-art review and direct comparisons to ELLA and scalable Faller-Martin methods.

Next: automatic differentiation HVPs in PyTorch, PSD GGN for all network weights, several corruption types and true distribution shifts, larger MNIST/Fashion-MNIST or CIFAR datasets, convolutional and Transformer architectures, incremental Krylov rank stopping rather than precomputing maximum rank, optimized K-FAC and query-amortization/peak-memory profiling. Use independent seeds and data splits, validation-only prior tuning, a preregistered hypothesis and uncertainty analysis. Independently reproduce and explain this pilot before using it as evidence in a PhD application.
