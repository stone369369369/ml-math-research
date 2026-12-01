# Deep Network Gradient Analysis

**Reproducible technical report | Synthetic experiments**

## Research question
How does network depth affect input-output Jacobian spectral norms in plain and scaled residual tanh networks?

## Mathematical derivation
For $h_{k+1}=\tanh(W_kh_k)$, the layer Jacobian is $D_k=\operatorname{diag}(1-\tanh^2(W_kh_k))W_k$. The overall Jacobian is the ordered product $D_{d-1}\cdots D_0$. Its spectral norm is bounded above by the product of layer norms. If all layer norms are at most c < 1, the norm therefore decays at least geometrically in depth.

For a residual layer $h_{k+1}=h_k+\tanh(W_kh_k)/\sqrt d$, its Jacobian is $I+D_k/\sqrt d$. An identity path may improve gradient transport but does not guarantee stable gradients. For softmax $s_i=e^{z_i}/\sum_j e^{z_j}$, quotient differentiation gives $\partial s_i/\partial z_j=s_i(\delta_{ij}-s_j)$, so $J=\operatorname{diag}(s)-ss^T$.

## Experimental protocol
Use widths of 16, depths 1, 5, 10, 20, 40, 80, ten paired seeds, Gaussian weights scaled by 0.7/sqrt(width), and identical initial inputs. Compute exact layer products in NumPy and spectral norms by SVD. Plot medians and IQR. Validate the softmax Jacobian row sums and cross-check it using PyTorch jacrev.

## Interpretation and limitations
This experiment studies random initialization, not trained classifiers. The spectral norm measures maximal directional amplification, not all gradient directions. Residual scaling is part of the intervention and is confounded with identity connections; an ablation varying both factors independently is a natural follow-up. No claim about transformer training performance follows from this toy network.

## Observed results

At depth 80, the median spectral norm is 8.64e-14 for plain tanh and 1.938 for scaled residual layers. This supports the hypothesis for these initialization settings only.

![Experiment figure](../results/jacobian.png)

```json
{
  "Plain tanh": {
    "depths": [
      1,
      5,
      10,
      20,
      40,
      80
    ],
    "median_spectral_norm": [
      1.0206548055690101,
      0.2861909734878533,
      0.04867423237323196,
      0.000895482801670241,
      4.6226425820295275e-07,
      8.638459744110116e-14
    ],
    "q25": [
      1.010395929772585,
      0.20814644456472317,
      0.037999339980480544,
      0.0006168255630689209,
      3.174810331937352e-07,
      3.184990912507172e-14
    ],
    "q75": [
      1.0871607378476673,
      0.2996296912739552,
      0.06953245678979601,
      0.0012435224942551923,
      8.376411187520548e-07,
      1.5211168328955434e-13
    ]
  },
  "Residual (scaled)": {
    "depths": [
      1,
      5,
      10,
      20,
      40,
      80
    ],
    "median_spectral_norm": [
      1.78560425106539,
      1.8365529935532627,
      1.8392933846109945,
      1.978792604538608,
      1.9096311642208548,
      1.9379681963718385
    ],
    "q25": [
      1.7092814830476288,
      1.7886663588296736,
      1.8022281179449233,
      1.859819877880985,
      1.8045999358674656,
      1.8329249235949858
    ],
    "q75": [
      1.8808162017711412,
      1.9251643446781084,
      1.970407341601851,
      2.0308192899608195,
      1.9851279694092252,
      2.028793188956183
    ]
  },
  "softmax_row_sum_max": 5.551115123125783e-17
}
```

## Reproduction

Run `python run_all.py` from the repository root; the corresponding module is `projects/jacobian.py`. Run `python -m unittest discover -s tests -v` and `python torch_checks.py` for verification.
