# Parameter Estimation

A reproducible study of maximum likelihood, maximum a posteriori estimation, method of moments, statistical efficiency, and prior sensitivity.

## Four levels
1. Understand the models and assumptions in [theory](theory/).
2. Reproduce the derivations independently.
3. Implement estimators in NumPy and verify derivatives in PyTorch.
4. Compare fixed and validation-selected shrinkage with MLE and an oracle; document limitations.

## Run from this directory
```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pytorch_verification.gradient_check
python -m pytorch_verification.hessian_check
python -m pytorch_verification.fisher_information
python -m experiments.ablation_study
```
The experiment writes CSV and PNG files under results/ and figures/. Synthetic observations are independent Bernoulli trials; validation observations are separate from estimation observations. See [research report](report/research_report.md). No empirical results are claimed before execution.