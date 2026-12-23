# Data and reproduction guide

All tables have headers. The experiment scripts regenerate the results and figures. The default run uses 100 steps and seeds 7, 21, 42. The archived data are from that default run.

| File | Meaning |
|---|---|
| results/quadratic.csv | Step size, exact eigenmode prediction error, direct loss, continuous-time loss and state trajectory |
| results/logistic.csv | Nonlinear RK45 solution and frozen-Hessian comparison; exact local Hessian extrema |
| results/mlp.csv | XOR training checkpoint loss, dense Hessian extrema, gradient norm and negative eigenvalue count |
| results/transformer_steps.csv | A row per seed/method/update; pre/post full train BCE, test metrics, update-gradient norm, labels, controller estimate and monitor Ritz estimates. Blank spectral entries = no monitor at the step; not zero. |
| results/ritz_values.csv | All Ritz points for each ten-step monitoring projection; not a density estimator |
| results/run_summary.csv | Per-seed final metrics and HVP counts. Monitor and controller counts overlap when they use the same estimate. |
| results/aggregate.csv | Per-method mean and sample SD |
| results/diagnostic_prediction.csv | Pooled full-batch GD monitor diagnostic statistics. AUROC is undefined when all labels are identical. |
| results/metadata.json | Software versions, seed list, controller settings, dtype, device and verification checks |
| results/dense_spectrum_validation.csv | Independent exact 673×673 dense-Hessian reference and approximate extremal Ritz errors |
| figures/*.png | Generated figures, including dynamics and ablation comparison |
| run.log | Console log of completed training runs |

Labels: loss_increase = next full train BCE − current BCE > 1e-6; spike = increase > max(0.01, 0.05 × current BCE). Accuracy is stored in [0,1], not percentages. All losses use natural logarithms. Steps are zero-indexed for Transformer pre-update monitoring; the final recorded update is step 99. Timings include diagnostics and test evaluation; they are machine-specific.

To reproduce the exact pilot, run the two commands in README. The environment's exact dependency versions are in metadata.json. The standalone verification script expects transformer_steps.csv to exist first.
