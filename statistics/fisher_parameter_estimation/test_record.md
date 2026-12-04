# Executed numerical verification

Command: python -m unittest -v test_study

Environment: Python 3.13.5; PyTorch 2.10.0+cpu; NumPy 2.3.5.

Observed output:
```
test_cg_certificate (test_study.NumericalTests.test_cg_certificate) ... ok
test_fisher_product (test_study.NumericalTests.test_fisher_product) ... ok
test_hvp (test_study.NumericalTests.test_hvp) ... ok
test_predictive_zero_variance (test_study.NumericalTests.test_predictive_zero_variance) ... ok
test_ritz_bounds (test_study.NumericalTests.test_ritz_bounds) ... ok

Ran 5 tests in 0.770s

OK
```
The run also emitted a torch.jit.script deprecation warning from an installed PyTorch dependency; no test failed. Main study completed with Rows: 150. Timings are machine-dependent.

Git blob identifiers for the executed source and raw archive:
- study.py: 8739ddac4d3ee3b31975c573d88e0937949405de
- test_study.py: 046d97eb93784554c74387592dfabebd8edd1990
- results.csv.gz: ebb9513bec3a1b8af11ff4956b350311e6fc4aa3
Uncompressed CSV SHA (Git blob): 3b90a2e82aca0433576831f4bb1b41a425006889.
