# ML Mathematical Foundations: Five Reproducible Projects

A study portfolio connecting calculus, scientific Python, deep learning and research methodology. Intended as preparation for graduate-level ML research, not a claim of novel research or an official UT Austin admissions qualification.

**Gradient saturation and signal propagation:** [Bilingual research report, proofs, executed experiments and ablation study](research/gradient-saturation/README.md).

**Softmax and cross-entropy numerical stability:** [Bilingual research report, detailed methodology, derivations and executed factorial ablations](research/softmax-cross-entropy-stability/README.md) · [Measured results](research/softmax-cross-entropy-stability/results/summary.json) · [Stability figure](research/softmax-cross-entropy-stability/results/stability.svg).

**Experiment 1 — numerical gradient checking:** [Bilingual research report, mathematical proofs, detailed methodology and executed experiments](research/numerical-gradient-checking/README.md) · [Measured results](research/numerical-gradient-checking/results/summary.json) · [Precision and convergence figure](research/numerical-gradient-checking/results/error_curves.svg).

**Experiment 2 — numerical stability of Softplus, Softmax and BCE:** [Bilingual research manuscript, detailed mathematical methodology and ablations](research/numerical-stability-experiment-2/README.md) · [Measured results](research/numerical-stability-experiment-2/results/summary.json) · [Numerical stability figure](research/numerical-stability-experiment-2/results/stability.svg).



**Experiment 3 — vanishing gradients:** [Ten-standard bilingual research report, mathematical proofs, and executed experiments](research/vanishing-gradients-experiment-3/README.md) · [Results](research/vanishing-gradients-experiment-3/results/summary.json) · [PyTorch verification](research/vanishing-gradients-experiment-3/results/torch_verification.json) · [Gradient-decay figure](research/vanishing-gradients-experiment-3/results/gradient_decay.svg).

**Doctoral research program — scalable, efficient and reliable ML:** [Ten-standard bilingual manuscript, mathematical proofs, worked examples, and five-seed NumPy pilot](research/scalable-efficient-reliable-ml/README.md) · [Executed results](research/scalable-efficient-reliable-ml/results.json) · [Figure](research/scalable-efficient-reliable-ml/results.svg). PyTorch verification source is included; runtime verification remains pending.

**Jacobian-based automatic differentiation and numerical stability:** [Ten-standard bilingual manuscript](research/jacobian-autodiff-stability/README.md) · [Detailed experimental methodology](research/jacobian-autodiff-stability/METHODOLOGY.md) · [240 executed network configurations](research/jacobian-autodiff-stability/results/summary.json) · [240 independent PyTorch checks](research/jacobian-autodiff-stability/results/torch_verification.json) · [Diagnostic figure](research/jacobian-autodiff-stability/results/diagnostics.svg).

**First-order Jacobian linearization accuracy:** [Ten-standard bilingual study](research/jacobian-autodiff-stability/linear-approximation/README.md) · [Detailed methodology](research/jacobian-autodiff-stability/linear-approximation/METHODOLOGY.md) · [600 measured perturbation evaluations](research/jacobian-autodiff-stability/linear-approximation/results/summary.json) · [Independent PyTorch verification](research/jacobian-autodiff-stability/linear-approximation/results/torch_verification.json).

**Experiment 2 — explicit vs matrix-free Softmax JVP:** [Ten-standard bilingual research report](research/jacobian-autodiff-stability/softmax-jvp/README.md) · [Detailed methodology](research/jacobian-autodiff-stability/softmax-jvp/METHODOLOGY.md) · [Executed benchmark and PyTorch verification](research/jacobian-autodiff-stability/softmax-jvp/softmax_jvp_benchmark.py) · [Original measured CSV](research/jacobian-autodiff-stability/softmax-jvp/results/softmax_jvp_results.csv).

**Experiment 3 — Softmax Jacobian spectral analysis:** [Ten-standard bilingual research manuscript](research/jacobian-autodiff-stability/softmax-spectrum/README.md) · [Detailed methodology](research/jacobian-autodiff-stability/softmax-spectrum/METHODOLOGY.md) · [861 NumPy evaluations](research/jacobian-autodiff-stability/softmax-spectrum/results/summary.json) · [70 independent PyTorch checks](research/jacobian-autodiff-stability/softmax-spectrum/results/torch_verification.json) · [Spectrum figure](research/jacobian-autodiff-stability/softmax-spectrum/results/spectrum.svg).

## Continuous-time optimization

**Hessian-aware adaptive integration:** [Bilingual research manuscript](research/hessian-aware-adaptive-integration/README.md) · [Expanded 11-section research manuscript and 221 new experiments](research/hessian-aware-adaptive-integration/extension/README.md) · [Mathematical derivations and four proofs](research/hessian-aware-adaptive-integration/MATHEMATICS.md) · [Executed experiments](research/hessian-aware-adaptive-integration/results/summary.json) · [Work–accuracy figure](research/hessian-aware-adaptive-integration/results/work_accuracy.png).

## Statistical learning

**Long-term Bayesian deep learning research program:** [Scalable and uncertainty-aware Bayesian deep learning](research/scalable-bayesian-deep-learning/README.md) · [Mathematical derivations and six proofs](research/scalable-bayesian-deep-learning/MATHEMATICS.md) · [Executed pilots and limitations](research/scalable-bayesian-deep-learning/EXPERIMENTS.md) · [Doctoral roadmap](research/scalable-bayesian-deep-learning/ROADMAP.md).

**Budget-aware Monte Carlo Transformer inference:** [Research manuscript](research/budget-aware-adaptive-mc-transformers/README.md) · [Detailed mathematical derivations and proofs](research/budget-aware-adaptive-mc-transformers/MATHEMATICS.md) · [Reproducible experiments](research/budget-aware-adaptive-mc-transformers/EXPERIMENTS.md).

**Finite-sample coverage and curvature uncertainty:** [Research report](statistics/finite_sample_curvature/README.md) · [Mathematical derivations](statistics/finite_sample_curvature/DERIVATIONS.md) · [Reproducible experiment](statistics/finite_sample_curvature/study.py).

**Joint Hessian and gradient covariance research:** [Uncertainty-aware adaptive regularization for Transformers](statistics/joint_hessian_gradient/README.md) · [Detailed mathematical derivations](statistics/joint_hessian_gradient/DERIVATIONS.md) · [Experimental protocol and statistical analysis](statistics/joint_hessian_gradient/EXPERIMENTS.md).

**Transformer Bayesian inference:** [Adaptive Krylov stopping, matrix-free dual diagnostics, MNIST/Fashion-MNIST/CIFAR-10 and English manuscript](statistics/transformer_bayes/README.md).

**Neural Laplace research:** [Query-calibrated spectral tails, joint covariance diagnostics, real handwritten images and related-work baselines](statistics/neural_laplace/README.md).

**Scalable posterior uncertainty:** [Matrix-free low-rank Laplace, CG-calibrated covariance tails and rank selection](statistics/low_rank_posterior/README.md).

**Posterior uncertainty:** [Laplace approximation, Hessian geometry, numerical posterior fidelity and predictive risk](statistics/posterior_uncertainty/README.md).

**Maximum a posteriori estimation:** [Prior sensitivity, regularization, finite-sample risk and held-out generalization](statistics/map_estimation/README.md).

**Maximum likelihood estimation:** [Bernoulli and Gaussian MLE, BCE, gradient, Hessian, numerical validation and Monte Carlo experiments](statistics/mle/README.md).

## Probability and probabilistic learning — five additional studies

**Diagnostic trust-region research:** [Curvature scheduling and complete-epoch Transformer optimization](probability/diagnostic_trust/README.md).

**Adaptive Krylov and line search:** [Budgeted curvature diagnostics and AdamW-direction Armijo optimization](probability/adaptive_krylov/README.md).

**Uncertainty-aware optimization:** [Residual and probe-aware curvature-adaptive Transformer optimization on MNIST and Fashion-MNIST](probability/uncertainty_curvature/README.md).

**Matrix-free curvature research:** [Hessian-vector products, Lanczos spectral estimation and training dynamics in multi-head Transformers](probability/lanczos_transformer/README.md).

**Transformer research extension:** [Feature redundancy, predictive calibration and Hessian spectra](probability/transformer_geometry/README.md).

**New research extension:** [Feature dependence, calibration and Hessian geometry](probability/dependence/README.md).

The [probability research notebook](probability/README.md) develops Bayes classification, logistic regression, a small causal Transformer, a Gaussian VAE and REINFORCE/PPO from their mathematical objectives. Each has manual NumPy computation, matching PyTorch autograd implementation, counterfactual experiments and numerical tests. See the [derivations](probability/derivations.md), [pilot report](probability/report.md) and [comparison figure](probability/results/comparison.svg).

```bash
python -m probability.experiments
python -m unittest discover -s tests -v
```

| Project | Mathematical focus | Report | Figure |
|---|---|---|---|
| Linear Regression from Scratch | Partial derivatives | [Report](reports/regression.md) | [PNG](results/regression.png) |
| Optimization Benchmark | Gradient descent | [Report](reports/optimizers.md) | [PNG](results/optimizers.png) |
| Automatic Differentiation Engine | Chain rule | [Report](reports/autodiff.md) | [PNG](results/autodiff.png) |
| Deep Network Gradient Analysis | Jacobian | [Report](reports/jacobian.md) | [PNG](results/jacobian.png) |
| Neural Network Loss Landscape | Hessian | [Report](reports/hessian.md) | [PNG](results/hessian.png) |

## Quick start

Python 3.11 or newer; CPU is sufficient. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py
python -m unittest discover -s tests -v
python torch_checks.py
```

The five baseline projects use synthetic data generated locally with fixed seeds. `run_all.py` regenerates five figures, JSON metrics, and English reports; `torch_checks.py` provides independent PyTorch validations. No dataset download or GPU is required. Results may differ slightly across numerical-library versions.

## Four levels to master

**Adaptive Monte Carlo gradients:** [Adaptive variance reduction for VAE gradient estimators](research/adaptive-variance-reduction-vae/README.md) · [NumPy experiment](research/adaptive-variance-reduction-vae/experiment.py) · [PyTorch verification](research/adaptive-variance-reduction-vae/verify_torch.py).\n\n**Focused research:** [Joint Jacobian–Hessian training stability study](research/stability/README.md).

**Research extension:** [Chinese code-to-math guide](research/code_math_zh.md) · [Controlled studies](research/README.md) · [English extension report](research/technical_report.md) · [Comparison figure](research/comparison.png). Run `python research/experiments.py` to reproduce the extension studies.

1. Understand the concept and assumptions behind each derivative.
2. Re-derive each algorithm using the reports, without looking at the implementation.
3. Reimplement the modules and pass numerical checks.
4. Extend the experiments with new hypotheses, additional seeds, ablations and a critical report.

## Research integrity

These are pilot experiments, not peer-reviewed findings. Reproduce and independently extend the work, explain every mathematical step, report negative results, and distinguish verified results from proposed hypotheses.

## Suggested reading

- Goodfellow, Bengio and Courville, *Deep Learning*, chapters 4, 6 and 8 (2016).
- Boyd and Vandenberghe, *Convex Optimization* (2004).
- Kingma and Ba, *Adam: A Method for Stochastic Optimization* (2015), arXiv:1412.6980.
- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey* (2018).
- He et al., *Deep Residual Learning for Image Recognition* (2016).
