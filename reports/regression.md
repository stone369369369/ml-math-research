# Linear Regression from Scratch

**Reproducible technical report | Synthetic experiments**

## Research question
Can analytical partial derivatives reproduce the least-squares solution and independently checked numerical derivatives?

## Mathematical derivation
Let $X$ contain the feature and intercept columns, $\theta=(w,b)^T$, and $r=X\theta-y$.

$$L(\theta)=\frac{1}{2n}r^Tr$$

By differentiating each residual, $\partial L/\partial w=n^{-1}\sum_i r_i x_i$ and $\partial L/\partial b=n^{-1}\sum_i r_i$. In vector form $\nabla L=X^Tr/n$. Setting this gradient to zero gives $X^TX\theta=X^Ty$. When $X$ has full column rank, the solution is unique. The central difference check uses $(L(\theta+\epsilon e_j)-L(\theta-\epsilon e_j))/(2\epsilon)$, with truncation error of order $\epsilon^2$ for smooth functions.

## Experimental protocol
Generate 240 samples from y = 2x + 1 + Gaussian noise (SD 0.15), seed 42. Fit on 180 and evaluate on 60 held-out samples. Use 200 full-batch updates, learning rate 0.08, initialized at zero. Compare with NumPy least squares and central differences at epsilon 1e-5. Metrics: held-out MSE, objective trajectory, parameter agreement and gradient error.

## Interpretation and limitations
Agreement with least squares and finite differences validates this implementation on a well-conditioned synthetic problem. Test MSE includes irreducible noise. One synthetic distribution is not evidence of broad generalization; vary noise, conditioning and sample size in a follow-up study.

## Observed results

The fitted slope is 2.008875 and intercept 0.998820. Held-out MSE is 0.020397; the maximum gradient discrepancy is 9.18e-11. Both fitted coefficients agree closely with least squares.

![Experiment figure](../results/regression.png)

```json
{
  "weights": [
    2.008874920034651,
    0.9988197885374813
  ],
  "least_squares": [
    2.0088749286251524,
    0.9988198601149868
  ],
  "gradient_check_max_error": 9.182887783509841e-11,
  "test_mse": 0.020397152644239493,
  "initial_loss": 2.989134588382841,
  "final_loss": 0.011871682794707898
}
```

## Reproduction

Run `python run_all.py` from the repository root; the corresponding module is `projects/regression.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.
