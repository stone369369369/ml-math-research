# Mathematical derivations
Let G=X^T W X be the summed likelihood Hessian of a frozen encoder's logistic head, W=diag(p_i(1-p_i)), H=G+alpha I, alpha>0. MAP minimizes summed BCE plus alpha||beta||^2/2. H is SPD. For nonlinear full networks GGN is PSD but the exact Hessian also contains residual-weighted second derivatives; the present experiment is last-layer only.

## HVP
Associativity yields Gv=X^T(w*(Xv)), Hv=Gv+alpha v. No dense matrix is needed. Time O(nd) per product for stored features. For general differentiable losses differentiate grad(F)^T v to obtain Hv.

## Spectral tail
For exact eigenvectors U_k, P=U_k U_k^T. Full covariance is H^-1. Prior-tail approximation is U_k diag(1/(alpha+lambda_j)) U_k^T + (I-P)/alpha. Omitted-direction excess variance is lambda_j/[alpha(alpha+lambda_j)] >=0. Replacing the complement by c(I-P), c=1/(alpha+tau), gives SPD covariance for c>0. The exact tail error along direction j is c-1/(alpha+lambda_j), which can have either sign. This sign theorem for prior-tail assumes exact invariant subspaces, not arbitrary approximate Ritz vectors.

## Lanczos
K_m=span(q,Gq,...,G^(m-1)q). Start unit q_1 and beta_0=0. z=Gq_j-beta_(j-1)q_(j-1); a_j=q_j^Tz; r=z-a_j q_j; beta_j=||r||; q_(j+1)=r/beta_j. Symmetry and induction imply orthogonality to earlier basis vectors in exact arithmetic. Consequently GQ_m=Q_m T_m+beta_m q_(m+1)e_m^T, T_m symmetric tridiagonal. Solve T_m V=V diag(lambda); Ritz U=Q_m V. Residual norm of a Ritz pair equals |beta_m e_m^T v| in exact arithmetic. Full reorthogonalization costs O(dm^2) and storage O(dm); this implementation uses two passes, stops at breakdown, but does not log residuals. Retain largest k Ritz values clipped nonnegative.

## Hutchinson
Independent Rademacher z has E[zz^T]=I; E[z^TGz]=tr(G). For symmetric G, z^TGz=tr(G)+2 sum_(i<j) G_ij z_i z_j. Distinct pair products have zero covariance, so Var=4 sum_(i<j)G_ij^2; averaging M independent probes divides variance by M. Trace-tail precision=max(0,(estimated trace-sum retained Ritz values)/(d-k)). A scalar arithmetic mean of curvature is not the harmonic mean of posterior precision and is not query optimized. Subtracting noisy trace and leading eigenvalues can cause cancellation.

## CG
Minimize f(u)=u^THu/2-g^Tu; stationarity Hu=g. Start u=0,r=g,p=r. Along p minimize f(u+eta p): eta=p^Tr/(p^THp)=r^Tr/(p^THp) under CG orthogonality. Update u+=eta p, r_new=r-eta Hp. H-conjugacy yields beta=||r_new||^2/||r||^2; p_new=r_new+beta p. SPD ensures positive denominator before convergence. Exact arithmetic terminates in at most d iterations. Error norm bound 2[(sqrt(kappa)-1)/(sqrt(kappa)+1)]^t times initial H-norm error. Query reference r_i=g_i^T solve(H,g_i). CG relative residual is not itself a relative variance error guarantee; verify against dense reference in this pilot.

## Query regression
For frozen features g_i, a_i=sum_j (u_j^Tg_i)^2/(alpha+lambda_j), b_i=||g_i||^2-||U_k^Tg_i||^2. Predicted latent logit variance a_i+c b_i. Minimize sum_i (a_i+c b_i-r_i)^2. Derivative 2 sum_i b_i(a_i+c b_i-r_i); second derivative 2 sum_i b_i^2 >=0. Unconstrained c=sum b_i(r_i-a_i)/sum b_i^2. Clip c to [1e-10,1/alpha]; tau=1/c-alpha. If all b_i vanish the tail is unidentifiable; code floors denominator. This is absolute squared-error fitting, not relative-error fitting. A single global c per rank and seed is learned from validation queries, not separately from test queries. It can underestimate unseen directions. Choose smallest k with validation mean absolute relative error <=.05, otherwise minimum validation error. Same validation set fits c and selects k; test sets independent.
Numerical example alpha=1, a=(.2,.3), b=(2,1), r=(.8,.7): c=(2*.6+1*.4)/5=.32, tau=2.125; predictions .84,.62. Relative errors .05,.114286. This illustrates residual error even after fitting.

## Future experiments
For full-network logits, use GGN HVP J^T W J v + alpha v via JVP/VJP. For multiclass softmax W_i=diag(p_i)-p_i p_i^T. Predictive covariance J_* H^-1 J_*^T, not just scalar logit variance. Assess NLL, Brier, ECE and OOD separately from covariance fidelity. Compare amortized setup cost plus per-query cost against direct CG, projected-probe trace and diagonal baselines. Real MNIST and Fashion-MNIST image encoders and full-network inference remain unexecuted.
