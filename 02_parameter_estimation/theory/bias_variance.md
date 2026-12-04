# Bias, variance and risk
Write $\hat p-p=(\hat p-E[\hat p])+(E[\hat p]-p)$. Expanding the square and taking expectations eliminates the cross term, yielding MSE = variance + squared bias.

For fixed shrinkage $T=(K+\lambda m)/(n+\lambda)$, $K\sim\mathrm{Binomial}(n,p)$, so $E[K]=np$ and $\mathrm{Var}(K)=np(1-p)$.

$$B=\lambda(m-p)/(n+\lambda),\quad V=np(1-p)/(n+\lambda)^2.$$

$$R(\lambda)=\frac{\lambda^2(m-p)^2+np(1-p)}{(n+\lambda)^2}.$$

Differentiation gives $R'=2n[\lambda(m-p)^2-p(1-p)]/(n+\lambda)^3$. For interior true p and mismatched prior the oracle strength is $p(1-p)/(m-p)^2$. For an exactly matched prior the risk decreases toward zero as strength increases. The oracle uses unknown truth and is not deployable. Fixed-strength formulas do not apply unchanged to data-selected strengths.