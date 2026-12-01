# Automatic Differentiation Engine

**Reproducible technical report | Synthetic experiments**

## Research question
Can a scalar reverse-mode computation graph correctly accumulate gradients when intermediate values are reused?

## Mathematical derivation
For a node $z=f(u,v)$ with upstream derivative $\bar z=\partial L/\partial z$, accumulate $\bar u\mathrel{+}=\bar z\,\partial z/\partial u$ and likewise for v. Addition has local derivatives 1; multiplication has local derivatives v and u; tanh has derivative $1-\tanh^2 z$. Reverse topological order ensures all downstream contributions are accumulated before visiting a node.

For the test function $f(x,y)=\tanh(xy+x)+(x-y)^2$, define $a=\tanh(xy+x)$. Then $f_x=(1-a^2)(y+1)+2(x-y)$ and $f_y=(1-a^2)x-2(x-y)$. The shared x node must receive multiple contributions.

## Experimental protocol
Implement a scalar Value object with addition, multiplication, subtraction, constant powers and tanh. Sample 100 independent seeded Gaussian input pairs. Compare both derivatives against central differences (epsilon 1e-5). Plot agreement and the log error distribution. A unit test checks the repeated-node expression x*x+x and repeated backward calls. A separate PyTorch script compares independent reverse-mode gradients.

## Interpretation and limitations
Small finite-difference discrepancies support correct first-order graph accumulation. The engine resets reachable gradients on each backward call and supports scalar first-order operations only; it does not implement tensors, broadcasting, higher derivatives or production memory management.

## Observed results

Across 100 inputs, median maximum component error is 2.32e-11 and worst error is 6.66e-10; agreement supports correct shared-node accumulation.

![Experiment figure](../results/autodiff.png)

```json
{
  "points": 100,
  "max_abs_error": 6.656194484477851e-10,
  "median_abs_error": 2.3159585360588153e-11
}
```

## Reproduction

Run `python run_all.py` from the repository root; the corresponding module is `projects/autodiff.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.
