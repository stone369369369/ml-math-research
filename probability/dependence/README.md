# Feature Dependence, Predictive Calibration, and Hessian Geometry in Bernoulli Naive Bayes

An extended mathematical study of redundant evidence, finite-sample estimation, and curvature in a weighted probabilistic classifier. The aim is to distinguish structural model error from estimation error through reproducible controlled experiments.

## Reproduction

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m probability.dependence.study
python -m unittest discover -s tests -v
```

| Experiment | Question | Control |
|---|---|---|
| 1 | How does copying evidence change NLL? | Multiplicity 1, 2, 4, 8, 16 |
| 2 | Is conditional mutual information associated with ECE? | Flip probabilities 0, .05, .1, .2, .3, .4, .5 |
| 3 | How do finite samples and smoothing affect bias and variance? | Training sizes 20, 100, 1000; smoothing 0, 1, 5 |
| 4 | Can learned evidence weights outperform temperature scaling? | NB, temperature, weighted NB, known-original oracle |
| 5 | How does feature dependence influence Hessian conditioning? | Noise sweep and ridge 0, .001, .01, .1 |

All reported data are generated locally. There are 20 paired seeds (0–19). Training, calibration and final testing use disjoint observations. The study uses NumPy for simulation and optimization, and independent PyTorch autograd and finite differences to validate the derivatives. The entire study runs on CPU.

- [Mathematical derivations](derivations.md)
- [English research report](report.md)
- [Implementation](study.py)
- [Raw per-seed results](raw.csv) and [aggregated statistics](summary.json)
- [Numerical tests](../../tests/test_dependence.py)

![Five controlled studies](comparison.svg)

This is a pilot study using a known synthetic data-generating process. It is not a claim of a novel algorithm or a peer-reviewed publication. The report distinguishes empirical observations, exact mathematical deductions and open hypotheses.
