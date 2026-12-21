# Budget-Aware Adaptive Monte Carlo Inference for Bayesian Predictive Uncertainty in Transformers

**面向 Transformer 贝叶斯预测不确定性的计算预算感知自适应 Monte Carlo 推断**

Research preparation | Bayesian deep learning · numerical integration · statistical efficiency · Transformer inference

## Abstract

Bayesian predictive inference requires integration over uncertainty in model parameters. A fixed number of posterior samples per input can waste computation when different inputs have different integration variances. This study formulates a batch-level, budget-constrained Monte Carlo probability-estimation problem. It derives the continuous optimal allocation, proves an exact discrete allocation rule for unit costs, and establishes unbiasedness of a two-stage estimator using independent pilot and production samples. A pilot-free first-order softmax sensitivity proxy provides a second adaptive alternative. Evaluation includes an analytically tractable two-class experiment and a small, frozen two-head vision Transformer-style encoder with a trained Bayesian last layer on the scikit-learn handwritten digits dataset. All reported numerical results are reproducible CPU experiments; the full ViT, MNIST and CIFAR-10 evaluations are **future work**. The analysis distinguishes posterior approximation error, numerical integration error and calibration error. In particular, adaptation is not assumed to improve performance when the variance across queries is nearly homogeneous or pilot overhead is large.

## Research question and contribution

Given a fixed batch of Q queries and a total budget B of posterior predictive draws, can allocating different sample counts reduce average squared predictive-probability integration error without compromising the hard budget? How much of the potential reduction survives pilot sampling costs and imperfect variance estimates?

The contribution is a controlled application and critical experimental evaluation of established allocation ideas, not a claim of a new sampling theorem or a peer-reviewed breakthrough. The research separates theoretical oracle efficiency, practical two-stage adaptation, and deterministic delta-method adaptation. This is designed as graduate research training for a portfolio on scalable Bayesian Transformer uncertainty.

| Standard | Research evidence |
|---|---|
| 01 Mathematical Definition | [Sections 1–2](MATHEMATICS.md) |
| 02 Symbol Explanation | [Section 2](MATHEMATICS.md#2-symbol-explanation) |
| 03 Step-by-Step Derivation | [Section 3](MATHEMATICS.md#3-step-by-step-derivation) |
| 04 Intermediate Calculations | [Section 4](MATHEMATICS.md#4-intermediate-calculations) |
| 05 Mathematical Proof | [Section 5](MATHEMATICS.md#5-mathematical-proof) |
| 06 Worked Numerical Examples in ML/DL | [Section 6](MATHEMATICS.md#6-worked-numerical-examples-in-mldl) |
| 07 NumPy Implementation | [Section 7 and study.py](study.py) |
| 08 PyTorch Verification | [Independent verification script](verify_torch.py) |
| 09 Experimental Analysis | [Experiment report](EXPERIMENTS.md) |
| 10 Research Limitations | [Limitations and extensions](EXPERIMENTS.md#10-research-limitations) |

## Reproducibility

```bash
cd research/budget-aware-adaptive-mc-transformers
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python study.py
python -m unittest -v test_study
# Optional independent verification; requires PyTorch installation:
python -m pip install torch
python verify_torch.py
```

- [Numerical results](results/digits_summary.csv), [raw digits trials](results/digits_trials.csv), [raw controlled trials](results/toy_trials.csv), [pilot sensitivity](results/pilot_sensitivity.csv), [fit/data metadata](results/metadata.json) and [test log](results/tests.txt).
- [Mathematical manuscript](MATHEMATICS.md) contains typeset mathematical notation, not programming-language approximations of formulas.
- NumPy experiment and tests executed. PyTorch verification source is included and syntax checked; the PyTorch package was not available in the execution runtime, so its numerical checks remain pending.

![Accuracy of probability and mutual information integration under a fixed budget](results/budget_tradeoff.svg)

## Related research

- Dosovitskiy et al. (2021). [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). ICLR.
- Daxberger et al. (2021). [Laplace Redux — Effortless Bayesian Deep Learning](https://arxiv.org/abs/2106.14806). NeurIPS.
- Statistics Canada (2010). [Survey Methods and Practices](https://www150.statcan.gc.ca/n1/pub/12-587-x/12-587-x2003001-eng.pdf), sample size and allocation. The continuous rule below is a Neyman-type allocation for per-query estimation risk, with a cost adjustment.
- Houlsby et al. (2011). [Bayesian Active Learning for Classification and Preference Learning](https://arxiv.org/abs/1112.5745). Predictive entropy and information gain.
- Guo et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML.

**Scope:** this repository is a research-training study. Reproduce the results, defend the mathematical assumptions, and perform independent experiments before presenting the work as original research in a PhD application.
