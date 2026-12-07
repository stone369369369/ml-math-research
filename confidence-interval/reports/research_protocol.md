# Research protocol
Status: proposed, not executed.
H1: Wilson intervals improve coverage relative to Wald near Bernoulli boundaries, but may still under-cover at some probabilities.
H2: feature correlation reduces the smallest logistic Hessian eigenvalue and widens coefficient intervals.
H3: sandwich and inverse Hessian intervals approach comparable behavior under correct model specification; finite-sample differences are empirical questions.
Use fixed seeds, paired simulated datasets, sample size and correlation sweeps. Report per-coefficient coverage, width, Monte Carlo uncertainty, eigenvalues and failed fits. Conditional coverage among successful fits must be distinguished from coverage across all trials. Extend to misspecification only with an independently computed pseudo-true target. Future work: neural Laplace approximation, HVP and Lanczos, and predictive calibration on held-out data. Do not interpret parameter intervals as predictive intervals or Bayesian credible intervals. No novelty or experimental success is claimed.
