# MLE asymptotic normality
Let $s_i(\theta)=\nabla\log p_\theta(X_i)$ and $S_n=\sum_i s_i$. At an interior consistent MLE, $S_n(\hat\theta)=0$. Taylor expansion around the true parameter yields
$$0=S_n(\theta_0)+\nabla S_n(\theta_0)(\hat\theta-\theta_0)+o_p(\sqrt n).$$
Under standard smoothness, identifiability and nonsingular information conditions, the CLT gives $S_n/\sqrt n\Rightarrow N(0,I)$ and the LLN gives $-\nabla S_n/n\to I$. Hence
$$\sqrt n(\hat\theta-\theta_0)\Rightarrow N(0,I^{-1}).$$
This is asymptotic, not a finite-sample guarantee; separation and boundary parameters violate regularity.
