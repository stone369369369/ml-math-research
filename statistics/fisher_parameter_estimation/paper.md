# Adaptive Matrix-Free Parameter Estimation for Transformers via Joint Fisher Information and Predictive Uncertainty Diagnostics

## Abstract
We evaluate an inexact regularized model-Fisher optimizer in which a predictive-variance residual diagnostic sets a minimum Krylov budget for the gradient solve. We separate this joint training policy from a posterior-only certified stopping policy and compare both to fixed-budget baselines. A 189-parameter, two-head attention classifier is trained on a controlled synthetic Bernoulli task using three seeds and 16 full-batch updates. We evaluate ordinary and mean-shifted input distributions, use dense regularized Fisher solves as a numerical reference, and record observed Hessian and Fisher Ritz extrema. The joint training rule costs 92.7% more Fisher products than residual-only training without consistent predictive benefit. Inference-only adaptive stopping reduces product counts by 11.7% and 27.0% relative to four- and eight-step CG, respectively, with mean relative variance error 9.636e-6 and 100% final certificate coverage. These exploratory results favor separating optimization and inference budgets in this setting; the negative training result motivates shared Krylov methods rather than a claim of algorithmic superiority.

## 1. Introduction
Large neural estimators require curvature approximations and scalable inference. Model Fisher and generalized Gauss-Newton coincide for canonical Bernoulli logits; the observed Hessian contains additional nonlinear curvature. Matrix-free products avoid constructing full parameter-space curvature during the solver. Our earlier repository work studied joint predictive covariance diagnostics after optimization; this study asks whether a predictive query can also usefully control the cost of parameter estimation.

Research questions: (RQ1) Does query-aware stopping improve the training cost/prediction trade-off relative to fixed and residual-only CG? (RQ2) Can a residual bound reduce posterior variance computation at controlled numerical error? (RQ3) Do observed Hessian spectra differ from the regularized Fisher near finite-iteration estimates?

## 2. Related work
Vaswani et al. introduced attention-based sequence models. Pearlmutter established exact Hessian-vector multiplication without explicit Hessian construction. Martens analyzed natural gradient, model Fisher, and GGN, including distinctions from empirical Fisher. Immer et al. motivate predictive local linearization for GGN-based Bayesian neural networks; Daxberger et al. describe practical Laplace methods. We implement core equations in a small controlled setting; we do not claim reproduction of those papers' original benchmarks or an exhaustive novelty search. The residual certificate follows directly from SPD linear algebra. The empirical contribution here is a factorial comparison of a specific query-budget heuristic and a separate inference stopping policy.

## 3. Methods
See [derivations](derivations.md) for the likelihood, Gaussian-prior objective, exact Hessian decomposition, Fisher/GGN product, CG recurrence, Ritz variational characterization and predictive variance certificate.

All optimizers target the same summed BCE plus squared norm penalty (prior precision 1). Use fixed CG caps 4/8 (with numerical convergence exit), residual-only CG (max 8, relative residual .1), query-aware CG (max 8, residual .1 plus query variance condition), and Adam (learning rate .03). The four Fisher optimizers use identical Armijo backtracking. Query-aware training uses the gradient of the mean logit across four held-out unlabeled inputs; it separately solves for that query and then imposes its step count as a minimum for gradient CG, except numerical convergence. It does not share a Krylov basis. Hessian Ritz values are diagnostics, not a training controller.

For each trained model, approximate the local Gaussian posterior using inverse regularized Fisher precision and compute query variances by CG or dense solves. Compare point prediction, fixed CG-4, fixed CG-8, certified CG (cap 8), and dense-reference linearized prediction. For the certified solver use relative residual .1 and absolute variance error bound at most .1 of the estimated variance; verify against the true recomputed residual. Integrate the sigmoid of a Gaussian logit using 24-node quadrature. No posterior sampling or exact Bayesian inference is claimed.

## 4. Experimental setup
One residual attention block, two heads, hidden width 4, trainable position embeddings, Tanh feed-forward width 8, mean pooling and a scalar classifier; 189 parameters. Input contains four tokens with two real features. Draw independent standard Gaussian inputs and labels from Bernoulli(sigmoid(1.5*x[0,0]*x[2,1]+x[1,0]-x[3,1])). Shift inputs by +1 for the second test distribution while preserving the conditional law. Per seed: 96 training sequences, 4 separate unlabeled query sequences, 32 IID test sequences and 32 shifted test sequences. Seeds 0,1,2 control initialization and deterministic split-specific generators. No test labels enter optimization or posterior construction. Models share initialization and data within a seed. Run 16 full-batch outer iterations; all 16 accepted. Posterior centers are finite-iteration estimates, not proven local MAP optima.

Primary cost: all Fisher products used in CG, including verification of final residuals; query gradient cost, line-search forwards and spectral diagnosis are outside this counter. No wall-clock comparison is claimed to control for all resource use. Report summed training objective, test NLL, Brier score, accuracy, 10-bin positive-class ECE, mean relative predictive logit variance error and certificate coverage. Dense reference uses all training samples and all parameter directions, not a sketch. Dense reference error is zero by definition. The archived 150 rows form 15 trained model configurations x 5 posterior choices x 2 splits; rows are not independent replicates.

## 5. Results

### 5.1 Training (three-seed means)
| Method | Summed objective | Fisher products | IID point NLL | IID Brier |
|---|---:|---:|---:|---:|
| Adam | 65.24685 | n/a | .692566 | .249204 |
| Fixed-4 | 64.25535 | 80.00 | .687168 | .246837 |
| Fixed-8 | 64.25505 | 94.33 | .687186 | .246845 |
| Residual | 64.39533 | 68.33 | .684453 | .245620 |
| Joint | 64.38077 | 131.67 | .684555 | .245671 |

The joint method consumes 63.33 additional products per model. The per-seed joint-minus-residual count differences are +67,+69,+54. The small reduction in training objective is not a consistent predictive gain: IID point NLL is slightly worse on average. H1, a practical improvement in the training cost/prediction trade-off, is not supported by this pilot. Adam uses zero Fisher products but incurs gradients and other work, so the table is not a total-compute ranking.

### 5.2 Predictive variance accuracy and solver costs (15 model configurations)
| Method | Products for 64 queries | Mean relative variance error | Final criterion coverage |
|---|---:|---:|---:|
| Fixed-4 | 294.2667 | 1.48790e-6 | 99.896% |
| Fixed-8 | 356.0667 | 5.57239e-13 | 100% |
| Certified | 259.8000 | 9.63649e-6 | 100% |

Across 960 queries, the certified algorithm met the final bound threshold for every query. Its product savings versus fixed budgets are 11.71% and 27.04%; its numerical error is larger than both fixed baselines but extremely small for this model. The bound is conservative and does not ensure model calibration. These comparisons use the same trained parameter vectors for each posterior solver and include residual verification products. Fixed budgets can exit early at numerical convergence.

### 5.3 Predictive quality
| Predictor | IID NLL | Shift NLL | IID Brier | Shift Brier |
|---|---:|---:|---:|---:|
| Point prediction | .687186 | .729494 | .246835 | .263511 |
| Certified linearized Gaussian | .686833 | .719027 | .246688 | .260064 |
| Dense linearized Gaussian | .686833 | .719027 | .246688 | .260064 |

Means aggregate optimizers and seeds equally for descriptive purposes; they are not 15 independent datasets. Accuracy remains .59167 IID and .57917 shifted for both point and linearized Gaussian predictions. Positive-class ECE changes from .12980 to .12876 IID and .23826 to .23456 shifted. Small sample counts, weak classification performance and absence of inferential intervals preclude a calibration superiority claim. Numerical fidelity to the dense GGN approximation is not fidelity to the exact posterior.

### 5.4 Hessian geometry
Negative minimum observed-Hessian Ritz values are detected in 10 of 15 models. Average observed minimum Ritz values range from -1.94409 (Adam) to -0.04896 (fixed-8). Regularized Fisher minimum Ritz values are approximately 1 for all methods, consistent with prior precision. Thus the observed loss curvature and positive regularized model Fisher cannot be interchanged here. This is an eight-vector Krylov diagnostic, not an exact full spectral estimate; nonnegative Ritz values do not exclude additional negative eigenvalues.

## 6. Numerical verification
Five tests passed on CPU: FVP versus explicit Fisher matrix, CG versus dense solve and bound checks, HVP versus centered finite-difference gradient, Ritz interval versus exact regularized Fisher eigenvalues, and zero-variance quadrature versus point prediction. The main experiment additionally checks the Cauchy-Schwarz error inequality on all fixed/adaptive variance solves (with floating-point slack). See the archived test record and raw CSV.

## 7. Discussion and limitations
The query budget rule is an expensive heuristic: a separate query solve duplicates products; a mean-logit query can cancel sensitivities; gradient accuracy and predictive variance accuracy need not require identical iteration counts. The most direct next experiment is a robust Galerkin residual bound (derived but not implemented), followed by shared or recycled Krylov subspaces across gradient and multiple query directions. Compare amortized cost and certificate failure rate under fixed budgets. A matched-cost optimizer comparison with tuned AdamW and preconditioned CG is still needed. Larger Transformers, public real datasets, stronger predictive models, multiclass covariance, prior precision ablations, gradient convergence checks, distribution shift benchmarks, multiple seeds with paired uncertainty intervals and measurement of peak memory are all missing. Our synthetic data are not an established benchmark; the positive posterior result is a numerical finding within a single experimental design. Three seeds are insufficient to establish statistical significance or generalization to production LLMs. The selected diagnostic and title do not establish novelty.

## 8. Conclusion
A matrix-free Fisher optimizer and linearized Bayesian predictor can be built and checked end-to-end. The measured cost/error trade-off supports certified inference-only adaptation in this pilot, but not the proposed joint training policy. Separate these two outcomes. Future research should reduce diagnostic overhead and assess generalization at matched compute.

## References
1. Vaswani et al. (2017). [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). NeurIPS.
2. Pearlmutter (1994). [Fast Exact Multiplication by the Hessian](https://doi.org/10.1162/neco.1994.6.1.147). Neural Computation 6(1), 147–160.
3. Martens (2020). [New Insights and Perspectives on the Natural Gradient Method](https://jmlr.org/papers/v21/17-678.html). JMLR 21.
4. Immer, Korzepa and Bauer (2021). [Improving predictions of Bayesian neural nets via local linearization](https://proceedings.mlr.press/v130/immer21a.html). AISTATS.
5. Daxberger et al. (2021). [Laplace Redux — Effortless Bayesian Deep Learning](https://arxiv.org/abs/2106.14806). NeurIPS.

## Reproducibility statement
Recorded Python 3.13.5; PyTorch 2.10.0+cpu; NumPy 2.3.5; float64; single PyTorch thread. Raw output archived as results.csv.gz, with study and tests supplied. The English manuscript is an exploratory research report, not a peer-reviewed publication. The code and claims should be independently reproduced before inclusion in academic applications.
