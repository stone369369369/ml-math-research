# Sandwich covariance
For independent observations define $u_i=x_i(p_i-y_i)$ and $C=\sum_i u_i u_i^T$. Linearizing the estimating equation gives $\hat\theta-\theta_*\approx-H^{-1}\sum_i u_i$. Taking covariance leads to
$$\widehat V=H^{-1}CH^{-T}.$$
This HC0-style estimator targets the pseudo-true parameter under misspecification and appropriate regularity. It is not a cure for separation, small samples, dependent observations or singular Hessians. Under correct specification the expected score outer product equals expected information.
