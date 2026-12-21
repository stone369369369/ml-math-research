"""Train an MNIST VAE and compare encoder-output gradient variance.

Dependencies: torch, torchvision, matplotlib. Use --help for settings.
The experiment uses deterministically binarized MNIST, a Bernoulli decoder,
a diagonal-Gaussian encoder and analytic KL divergence.
"""
import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 256), nn.ReLU())
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(),
                                     nn.Linear(256, 784))

    def encode(self, x):
        h = self.encoder(x.reshape(-1, 784))
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.decoder(z)  # logits, not probabilities

    @staticmethod
    def reparameterize(mu, logvar, eps=None):
        std = torch.exp(0.5 * logvar)
        if eps is None:
            eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


def recon_nll(logits, x):
    return F.binary_cross_entropy_with_logits(
        logits, x.reshape(-1, 784), reduction="none").sum(dim=-1)


def kl_div(mu, logvar):
    return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(dim=-1)


def train_epoch(model, loader, optimizer, device):
    model.train()
    totals = torch.zeros(3, device=device)
    n = 0
    for x, _ in loader:
        x = x.to(device)
        logits, mu, logvar = model(x)
        r, k = recon_nll(logits, x), kl_div(mu, logvar)
        loss = (r + k).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals += torch.stack(((r+k).detach().sum(), r.detach().sum(), k.detach().sum()))
        n += len(x)
    return dict(zip(("negative_elbo", "reconstruction_nll", "kl"), (totals/n).tolist()))


@torch.no_grad()
def evaluate(model, loader, device, samples=10):
    model.eval()
    totals = torch.zeros(3, device=device)
    n = 0
    for x, _ in loader:
        x = x.to(device)
        mu, logvar = model.encode(x)
        r = torch.stack([recon_nll(model.decode(model.reparameterize(mu, logvar)), x)
                         for _ in range(samples)]).mean(dim=0)
        k = kl_div(mu, logvar)
        totals += torch.stack(((r+k).sum(), r.sum(), k.sum()))
        n += len(x)
    return dict(zip(("negative_elbo", "reconstruction_nll", "kl"), (totals/n).tolist()))


def gradient_variance(model, x, repetitions=200):
    """Estimate trace(Cov(g)) for gradients wrt local outputs (mu, logvar).
    Fix network and input batch; use paired draws and analytic KL in both.
    This isolates latent sampling noise, not minibatch or optimizer randomness.
    """
    model.eval()
    with torch.no_grad():
        mu0, lv0 = model.encode(x)
    all_pw, all_sf = [], []
    for _ in range(repetitions):
        eps = torch.randn_like(mu0)
        for method, collector in (("pathwise", all_pw), ("score", all_sf)):
            mu = mu0.detach().requires_grad_(True)
            lv = lv0.detach().requires_grad_(True)
            z = model.reparameterize(mu, lv, eps)
            kl = kl_div(mu, lv)
            if method == "pathwise":
                loss = (recon_nll(model.decode(z), x) + kl).mean()
            else:
                # z must be fixed in the score calculation.
                z_fixed = z.detach()
                with torch.no_grad():
                    f = recon_nll(model.decode(z_fixed), x)
                logq = torch.distributions.Normal(mu, torch.exp(0.5*lv)) \
                    .log_prob(z_fixed).sum(dim=-1)
                loss = (f * logq + kl).mean()  # gradient surrogate, not an ELBO estimate
            grads = torch.autograd.grad(loss, (mu, lv))
            collector.append(torch.cat([g.flatten() for g in grads]).detach().cpu().double())
    pw, sf = torch.stack(all_pw), torch.stack(all_sf)
    vp, vs = pw.var(dim=0, unbiased=True).sum().item(), sf.var(dim=0, unbiased=True).sum().item()
    return {"repetitions": repetitions, "batch_size": len(x),
            "parameter_space": "local encoder outputs mu and logvar",
            "pathwise_covariance_trace": vp, "score_covariance_trace": vs,
            "score_to_pathwise_variance_ratio": vs/vp if vp > 0 else None,
            "estimated_gradient_mean_difference_l2": (pw.mean(0)-sf.mean(0)).norm().item()}


@torch.no_grad()
def visuals(model, loader, device, output, latent_dim):
    model.eval()
    xs, ys = next(iter(loader))
    xs = xs[:10].to(device)
    mu, _ = model.encode(xs)
    recon = torch.sigmoid(model.decode(mu)).reshape(-1, 28, 28).cpu()
    fig, ax = plt.subplots(2, len(xs), figsize=(12, 2.7), squeeze=False)
    for i in range(len(xs)):
        ax[0,i].imshow(xs[i].cpu().squeeze(), cmap="gray", vmin=0, vmax=1)
        ax[1,i].imshow(recon[i], cmap="gray", vmin=0, vmax=1)
        for j in range(2): ax[j,i].axis("off")
    ax[0,0].set_title("Input")
    ax[1,0].set_title("Decoder at mean")
    fig.savefig(output/"reconstructions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    if latent_dim == 2:
        means, labels = [], []
        for x, y in loader:
            means.append(model.encode(x.to(device))[0].cpu())
            labels.append(y)
        m, y = torch.cat(means).numpy(), torch.cat(labels).numpy()
        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(m[:,0], m[:,1], c=y, cmap="tab10", s=4, alpha=.5)
        fig.colorbar(scatter, ax=ax, ticks=range(10), label="Digit")
        ax.set(xlabel="Posterior mean coordinate 1", ylabel="Posterior mean coordinate 2")
        fig.savefig(output/"latent_space.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="./data")
    p.add_argument("--output", default="./vae_results")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-samples", type=int, default=10)
    p.add_argument("--variance-reps", type=int, default=200)
    p.add_argument("--no-download", action="store_true")
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.latent_dim,a.test_samples) < 1 or a.variance_reps < 2:
        p.error("epochs, batch size, latent dimension, test samples must be positive; variance reps >=2")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Lambda(lambda x: (x >= .5).float())])
    train = datasets.MNIST(a.data, train=True, download=not a.no_download, transform=transform)
    test = datasets.MNIST(a.data, train=False, download=not a.no_download, transform=transform)
    train_loader = DataLoader(train, batch_size=a.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(a.seed))
    test_loader = DataLoader(test, batch_size=a.batch_size, shuffle=False)
    model = VAE(a.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    history = []
    for epoch in range(1, a.epochs+1):
        row = {"epoch":epoch, **train_epoch(model,train_loader,optimizer,device)}
        history.append(row)
        print(row)
    test_metrics = evaluate(model, test_loader, device, a.test_samples)
    fixed_batch = next(iter(test_loader))[0][:32].to(device)
    gradient_metrics = gradient_variance(model, fixed_batch, a.variance_reps)
    results = {"config":vars(a), "device":str(device), "torch_version":torch.__version__,
               "train_size":len(train), "test_size":len(test),
               "units":"nats per image for loss metrics", "training_history":history,
               "held_out_test":test_metrics, "gradient_variance":gradient_metrics}
    (output/"results.json").write_text(json.dumps(results, indent=2))
    torch.save(model.state_dict(), output/"vae_state_dict.pt")
    visuals(model, test_loader, device, output, a.latent_dim)
    fig, ax = plt.subplots()
    for key in ("negative_elbo", "reconstruction_nll", "kl"):
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel="Epoch", ylabel="Nats per image")
    ax.legend()
    fig.savefig(output/"training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
