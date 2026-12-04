# Experimental protocol, reproducibility and statistical analysis

## Scope and hypotheses

This is an exploratory controlled synthetic classification experiment, not a benchmark claim. The proposed method is joint curvature-noise weighting (JCNAR, a working name). The primary comparison for future confirmatory work is joint versus equal subspace regularization on OOD negative log-likelihood (NLL). Secondary outcomes are Brier score, top-label ECE, ID/OOD accuracy and compute cost. The current pilot was not preregistered. Hypotheses about bootstrap parameter dispersion, causal mechanisms, and true large-model generalization remain untested.

## Data generating process

Draw binary labels uniformly with PyTorch's local CPU generator. The sequence consists of four binary tokens:
- Token 1 equals the label with probability 0.8 in all distributions.
- Token 2 equals the label with probability 0.95 during training and ID testing, 0.50 during OOD testing.
- Tokens 3 and 4 are independent uniformly random binary noise.

The label-flip draws are conditionally independent given the label. In code, noisy(p) is y XOR Bernoulli(1-p). Data sizes: 192 training examples, 2,000 ID test examples, 2,000 OOD test examples. For seed s in {0,1,2,3,4}, use data generator seeds 100+s, 200+s and 300+s respectively. There is no validation dataset. This is a single synthetic shift strength, not a realistic dataset.

## Model architecture and training

Input shape (batch,4). Learned token embedding (vocab 2, dim 8), learned position embedding (4,8); add to obtain Z. Single self-attention head:

$$Q=ZW_Q^T+b_Q,\quad K=ZW_K^T+b_K,\quad V=ZW_V^T+b_V,$$
$$A=\operatorname{softmax}(QK^T/\sqrt8),\qquad Z_1=\operatorname{LayerNorm}(Z+W_O(AV)+b_O).$$

The output projection above is understood as a linear map acting on the final feature axis. The feed-forward path is Linear(8,16), GELU, Linear(16,8), then residual and LayerNorm. Mean pool over four tokens and classify using Linear(8,2). There is no dropout or causal mask. This model has 666 trainable parameters: 16 token embedding +32 position +288 attention projections +32 LayerNorm +280 FFN +18 output classifier. The model has no full dense Hessian allocation during training.

| Setting | Value |
|---|---|
| Device | CPU, one torch thread |
| Seeds | 0 through 4 |
| Training loss | mean cross-entropy |
| Optimizer | AdamW with weight_decay=0 |
| Learning rate | 0.005 |
| Batch size | 32 |
| Shared warm-up | 8 epochs |
| Post-warm-up training | 24 epochs per arm |
| Mini-batch permutation | generator seed s+900; same schedule in all arms; restarted for warm-up and post-warm-up |
| Regularization coefficient rho | 0.15 |
| Damping delta | 0.1 |
| Weight epsilon | 1e-12 |
| Lanczos iterations | at most 12 |
| Ritz selection | at most 4 largest eigenvalues > 1e-5 |
| Covariance batches | 16 independent with-replacement batches of size 8 |
| Diagnostic updates | epochs 0,8,16 of post-warm-up training |
| Lanczos starting vector seed | s+epoch+1000 |
| Diagnostic batch generator seed | s+epoch+1500 |

Each seed starts one model with torch.manual_seed(s), warms up without regularization, saves its exact state and parameter anchor, and initializes every arm from that state. The optimizer is reset after warm-up for each arm. Diagnostics are computed separately for each arm along its own trajectory on the fixed full training objective. All four regularized arms use the same diagnostic procedure and rho but trajectories differ. The no-regularization arm does not run diagnostics; overhead is not matched. Mean-one weights match trace in a fixed k-dimensional subspace, not realized penalty magnitude or effective regularization. No checkpoints, per-epoch losses, diagnostic eigenvalues or timing measurements are retained in the original CSV; do not reconstruct such measurements as if observed.

## Algorithm (pseudocode)

1. Draw the training, ID, and OOD datasets using the seeds specified above.
2. Train a Transformer for eight epochs; save anchor and model state.
3. For each method, restore the state and initialize a fresh AdamW optimizer.
4. For e=0,...,23, if the arm is regularized and e mod 8=0:
   - compute a fixed full-training-loss HVP operator;
   - estimate Ritz values/vectors by Lanczos with double reorthogonalization;
   - retain up to four largest positive Ritz directions;
   - collect 16 projected batch gradients, center and form sample covariance;
   - compute equal, inverse-square curvature, noise, or joint scores, and normalize to mean one.
5. For each batch: compute cross-entropy; add the anchored projected quadratic penalty when a direction is retained; backpropagate; update parameters.
6. Compute final ID and OOD metrics, store one CSV row for each seed and arm.

## Evaluation metric derivations

For N test examples with predicted probabilities p and labels y,

$$\mathrm{Accuracy}=\frac1N\sum_i\mathbf1[\arg\max_k p_{ik}=y_i],\quad \mathrm{NLL}=-\frac1N\sum_i\log p_{i,y_i}.$$

The implementation clips probabilities at 1e-12 before the logarithm. Binary Brier score uses the positive-class probability, not the sum of both class components:

$$\mathrm{Brier}=\frac1N\sum_i(p_{i1}-y_i)^2.$$

Let confidence c_i=max_k p_ik, correctness a_i=1[argmax p_i=y_i]. Split [0,1] into ten equal-width bins; the final bin includes 1. Then

$$\mathrm{ECE}=\sum_{b:|I_b|>0}\frac{|I_b|}{N}\left|\frac{\sum_{i\in I_b}a_i}{|I_b|}-\frac{\sum_{i\in I_b}c_i}{|I_b|}\right|.$$

ECE is a sample- and bin-dependent estimate, not a proper scoring rule; NLL and Brier are proper scoring rules. Lower NLL, Brier, ECE and higher accuracy are desirable.

## Complete aggregated results

The following table is calculated from the uploaded 25-row CSV, showing mean ± sample SD over five seeds for every recorded metric. The arm name isotropic refers only to equal subspace weights.

| Method | id_acc | id_nll | id_brier | id_ece | ood_acc | ood_nll | ood_brier | ood_ece |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0.9489 ± 0.0119 | 0.1708 ± 0.0188 | 0.0443 ± 0.0069 | 0.0191 ± 0.0047 | 0.5051 ± 0.0233 | 1.2934 ± 0.1399 | 0.3881 ± 0.0255 | 0.4062 ± 0.0339 |
| isotropic | 0.9293 ± 0.0182 | 0.1825 ± 0.0147 | 0.0490 ± 0.0059 | 0.0287 ± 0.0134 | 0.5435 ± 0.0376 | 1.1512 ± 0.1368 | 0.3495 ± 0.0249 | 0.3546 ± 0.0377 |
| hessian | 0.9372 ± 0.0239 | 0.1804 ± 0.0225 | 0.0483 ± 0.0082 | 0.0281 ± 0.0042 | 0.5299 ± 0.0422 | 1.1515 ± 0.0800 | 0.3497 ± 0.0256 | 0.3541 ± 0.0512 |
| noise | 0.9489 ± 0.0119 | 0.1727 ± 0.0171 | 0.0450 ± 0.0068 | 0.0227 ± 0.0114 | 0.5051 ± 0.0233 | 1.2397 ± 0.1292 | 0.3743 ± 0.0224 | 0.3924 ± 0.0288 |
| joint | 0.9340 ± 0.0232 | 0.1828 ± 0.0142 | 0.0493 ± 0.0067 | 0.0334 ± 0.0146 | 0.5385 ± 0.0509 | 1.0969 ± 0.1623 | 0.3382 ± 0.0387 | 0.3495 ± 0.0411 |

## Paired statistical comparison

Joint minus equal-subspace OOD NLL, by seed:

| Seed | Difference |
|---:|---:|
| 0 | -0.15384173 |
| 1 | -0.10308981 |
| 2 | -0.05775905 |
| 3 | 0.02594781 |
| 4 | 0.01745069 |

Mean difference: -0.05425842. Sample SD: 0.07728006. Exploratory two-sided 95% paired t interval (df=4, t=2.776445): [-0.15021428, 0.04169745]. Joint wins in 3/5 pairs. The interval crosses zero; the evidence does not establish superiority. Pairing preserves the shared data and warm-up. Five seeds provide limited power and uncertain normality. No multiple-comparison correction or confirmatory inference is claimed.

## Numerical verification and limitations

See [verification.txt](verification.txt) for actual Monte Carlo and autodiff checks. These are numerical sanity checks, not proof of sampling covariance validity for the Transformer. Positive Ritz selection misses flat directions; only diagonal projected covariance is used; noisy weights can preserve spurious anchor features; synthetic OOD accuracy remains near chance. Add full-space L2/AdamW, random-subspace, fixed-diagnostic and full covariance baselines, compute-matched trials, independent validation, real datasets, bootstrap refits and more paired seeds before making a stronger research claim.

## Reproduce and inspect

From this directory run:

```bash
python -m pip install -r requirements.txt
python experiment.py
```

This overwrites results.csv and verification.txt, so retain the archived originals if comparing software versions. The prior report records PyTorch 2.10.0; exact NumPy and OS versions were not saved. Results may vary across environments. The raw CSV includes all 25 runs and all eight final ID/OOD metrics. See [DERIVATIONS.md](DERIVATIONS.md) for mathematical derivation and [README.md](README.md) for the report.
