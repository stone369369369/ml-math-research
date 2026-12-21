"""Experiment 01: variance of unbiased Gaussian mean-gradient estimators."""
import argparse
import json
import numpy as np


def run(mu=1.0, sigma=2.0, n=1_000_000, seed=42):
    if sigma <= 0 or n <= 1:
        raise ValueError('Require sigma > 0 and at least 2 draws')
    eps = np.random.default_rng(seed).standard_normal(n)
    z = mu + sigma * eps
    s = eps / sigma
    baseline = mu**2 + 3*sigma**2
    estimators = {'pathwise': 2*z,
                  'score': z**2*s,
                  'score_optimal_constant_baseline': (z**2-baseline)*s}
    true = 2*mu
    exact_score = mu**4/sigma**2+14*mu**2+15*sigma**2
    variances = {'pathwise':4*sigma**2, 'score':exact_score,
                 'score_optimal_constant_baseline':exact_score-baseline**2/sigma**2}
    result = {'seed':seed, 'num_draws':n, 'mu':mu, 'sigma':sigma,
              'true_gradient':true, 'estimators':{}}
    for name, g in estimators.items():
        mean, var = float(np.mean(g)),float(np.var(g,ddof=1))
        result['estimators'][name] = {'mean':mean, 'bias_estimate':mean-true,
             'sample_variance':var, 'theoretical_variance':variances[name],
             'standard_error_of_mean':float(np.sqrt(var/n))}
    return result


def verify_torch(mu, sigma, seed):
    import torch
    torch.manual_seed(seed)
    m = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
    eps = torch.randn(1000, dtype=torch.float64)
    z = m + sigma*eps
    g_pw, = torch.autograd.grad(z.square().mean(),m)
    score_objective = (z.detach().square()*torch.distributions.Normal(m,sigma).log_prob(z.detach())).mean()
    g_sf, = torch.autograd.grad(score_objective,m)
    torch.testing.assert_close(g_pw, (2*z.detach()).mean())
    torch.testing.assert_close(g_sf, (z.detach().square()*eps/sigma).mean())
    print('PyTorch analytical-formula checks passed')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=1_000_000)
    p.add_argument('--mu',type=float,default=1.)
    p.add_argument('--sigma',type=float,default=2.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--verify-torch', action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.mu,a.sigma,a.n,a.seed),indent=2))
    if a.verify_torch: verify_torch(a.mu,a.sigma,a.seed)
