# Pilot report: probabilistic objectives and learning stability

## Design

Three seeds (11, 22, 33), CPU, double precision. Every experiment is executed with explicit NumPy derivatives and again with independently differentiated PyTorch expressions. Initializations and random streams are matched across corresponding runs. Data generation is synthetic. Held-out data are not used during training. All results below are means over three seeds and are descriptive, not statistical evidence of generalization.

![Comparison of five studies](results/comparison.svg)

## Results

| Experiment | Baseline | Modification | Observed metric |
|---|---|---|---|
| Naive Bayes | Duplicate features | Deduplicate | Test NLL 0.28907 → 0.22918; accuracy 0.89667 in both |
| Logistic regression | No ridge | Ridge 0.05 | Hessian condition number 192.55 → 142.02; test NLL 0.43339 → 0.43843 |
| Causal Transformer | Attention disabled | Attention enabled | Test perplexity 8.38705 → 1.45338 |
| VAE | beta=1 | beta=0.1 | Reconstruction 2.39940 → 0.77919; KL 1.46378 → 6.62204 |
| Policy gradient | REINFORCE, one pass | PPO, four passes | Expected reward 0.81038 → 0.82850 |
| Matched policy ablation | Unclipped, four passes | PPO, four passes | Reward 0.82851 → 0.82850; mean update KL about 0.00058 for both |

### 1. Naive Bayes — duplicated evidence

**Hypothesis:** violating conditional independence by repeating features increases confidence more than discrimination. Six informative binary features are copied once. Both models train on 800 examples and test on 400. The unchanged accuracy with worse NLL supports the hypothesis in this particular construction. Deduplication is an elementary preprocessing intervention, not a new classifier. Real correlated data need not contain exact duplicates; extend to noisy copies and calibration curves with reliability bins and expected calibration error.

### 2. Logistic regression — Hessian conditioning

**Hypothesis:** ridge regularization improves local conditioning but may sacrifice predictive likelihood. Features have intentionally unequal scales; both models use 150 gradient-descent steps and the same learning rate. The lower Hessian condition number and slightly worse held-out likelihood match the proposed trade-off. Limitations: conditioning is evaluated at different fitted parameters, there are only three seeds, and the learning rate may not be optimal. A useful follow-up holds the parameter vector fixed and varies ridge strength, and separately controls feature scaling.

### 3. Mini Transformer — causal sequence learning

**Hypothesis:** causal attention helps copy a token two positions earlier. Eight-symbol sequences repeat the first two symbols; 384 sequences train and 128 test. Both variants share the same initialization except the disabled value projection, which stays zero; both train the same number of minibatches. The large perplexity decrease supports the attention mechanism on this toy task. The first prediction is intrinsically uncertain, so perfect sequence NLL is not expected. The model has one head, one block, a tanh MLP and non-affine normalization, not the scale of a contemporary LLM. Follow-up: increase copy distance, use unseen lengths and compare multiple heads and positional representations.

### 4. VAE — reconstruction versus regularization

**Hypothesis:** weaker KL weighting improves reconstruction at the cost of departing from the Gaussian prior. A linear two-dimensional latent process produces four-dimensional observations plus noise. The measured trade-off agrees with the hypothesis. Reconstruction is half squared error, not RMSE; KL is per sample. Evaluation uses one fixed noise draw per test point, so reconstruction remains a noisy estimator. The plotted training objectives have different beta weights and should not be compared directly as if identical losses. Extend using nonlinear encoders, multiple evaluation draws, latent diagnostics and a beta sweep.

### 5. REINFORCE and PPO — repeated policy updates

**Hypothesis:** clipping reduces overly aggressive repeated updates relative to an otherwise matched importance-ratio objective. The environment has three states, two actions and known Bernoulli reward probabilities. Each iteration draws 128 fresh decisions, and expected policy reward is calculated analytically rather than estimated from a test rollout. The theoretical optimal expected reward is (0.8+0.8+0.9)/3 = 0.83333. PPO approaches it faster than single-pass REINFORCE, but the matched unclipped baseline performs almost identically and the average update KL is nearly equal. Thus this pilot does **not** establish a benefit from clipping; the extra updates are a confound in the REINFORCE comparison. Test larger learning rates, more epochs, clipping rates and multi-step environments with a critic and GAE before making stronger claims.

## Verification and reproducibility

The five original repository tests and five additional probability tests passed locally. Tests compare finite differences with manual derivatives, verify PyTorch autograd independently, confirm Hessian structure, and check future-token masking. Both backends execute complete training runs; the largest discrepancy across recorded curves and metrics is stored in [backend_check.json](results/backend_check.json). Exact floating-point results can vary with library versions. All numeric curves are available in [metrics.json](results/metrics.json).

Limitations common to all studies: small synthetic data, limited seed count, no hyperparameter validation, and no claim of novel findings or real-world performance. The next research step is to preregister a hypothesis, vary one controlled factor at a time, collect more seeds, report uncertainty intervals and independently reproduce the results.

## Reading

- Bishop, *Pattern Recognition and Machine Learning* (2006), chapters 1, 2, 4.
- Goodfellow, Bengio & Courville, *Deep Learning* (2016), chapters 3, 6.
- Vaswani et al., *Attention Is All You Need* (2017), arXiv:1706.03762.
- Kingma & Welling, *Auto-Encoding Variational Bayes* (2014), arXiv:1312.6114.
- Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* (1992).
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017), arXiv:1707.06347.
