# Experiment 06 — Budget-Aware Matrix-Free Bayesian Inference

Controlled SPD operator pilot for certified adaptive CG/PCG predictive variance, following Experiment 05.

- [Detailed LaTeX mathematical derivations](theory/detailed_derivation.md)
- [English research report](reports/research_report.md)
- [Executed numerical results](results.csv)
- [Executable benchmark](run.js)
- [NumPy/PyTorch verification](verify.py)

Reproduce with Node.js: `node run.js > reproduced.csv`. Optional verification: install numpy and torch, then `python verify.py`. The optional verification script has not been executed in this delivery. The synthetic benchmark was actually executed; no trained Transformer or image dataset experiment is claimed. Lanczos, Hutch++, and joint budget allocation are mathematical extensions only. The analytic preconditioner is deliberately favorable; no general speedup or novelty claim.
