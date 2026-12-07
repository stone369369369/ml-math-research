# Experiment 06 — Budget-Aware Matrix-Free Bayesian Inference

## Research scope

A reproducible controlled study of certified adaptive CG and Jacobi PCG for local Gaussian predictive variance. The experiment follows Experiment 05 and tests a synthetic SPD operator family, not trained Transformers.

## Research package

| File | Purpose |
|---|---|
| [theory/detailed_derivation.md](theory/detailed_derivation.md) | Ten mathematical perspectives, rendered equations, proofs and worked calculations |
| [reports/research_report.md](reports/research_report.md) | English academic manuscript: abstract, hypotheses, methodology, results, discussion and limitations |
| [results.csv](results.csv) | Preserved original 240 aggregate observations |
| [results_summary.csv](results_summary.csv) | Twelve method/budget summaries with descriptive seed-level SD |
| [run.js](run.js) | Reproducible numerical benchmark |
| [verify.py](verify.py) | Independent NumPy PCG and PyTorch HVP validation suite |

## Principal results

| Method / cap | Mean relative error | Mean products | Certified |
|---|---:|---:|---:|
| CG / 4 | 60.271328% | 5 | 0% |
| CG / 128 | 0.124004% | 60.93125 | 75% |
| Jacobi PCG / 4 | 0.0030563% | 2.6828125 | 100% |

The experiment comprises 7,680 solves on 640 generated queries across 20 operator settings. Zero numerical bound violations were observed at tolerance 1e-9. These findings are specific to the favorable diagonal-plus-rank-one family.

## Reproduce

```sh
node run.js > reproduced.csv
python -m pip install numpy torch
python verify.py
```

The JavaScript benchmark was executed previously and its arithmetic remains unchanged. The archived results were re-aggregated in the current revision. The expanded Python verification suite has not yet been executed.

## Data dictionary

results.csv contains seed, dimension (d), base diagonal spectral ratio (base_condition), method, maximum iteration count, mean absolute relative variance error (fraction), mean HVP count including final check, certified fraction, and numerical bound violation count. Each row averages 32 queries.

results_summary.csv reports means across five seed averages, each formed by averaging four dimension/ratio settings. Seed SD is descriptive sample standard deviation, not a confidence interval. Errors and rates are fractions; multiply by 100 for percentages.

## Research integrity

Preserve raw results, distinguish numerical experiments from theoretical examples, and report limitations. No claims of trained Transformer performance, actual wall-clock acceleration, novel algorithm, or peer-reviewed findings. Joint budget optimization, Lanczos and Hutch++ experiments remain future work.
