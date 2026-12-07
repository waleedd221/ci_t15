"""Variational autoencoder (VAE) for 64x64 RGB images.

Same encoder and decoder as src/models/autoencoder.py, plus:
  * a second dense layer that outputs log-variance (log sigma^2) next to the mean mu,
  * the reparameterisation trick z = mu + sigma * eps, eps ~ N(0, I),
  * a KL term that pulls every image's latent distribution towards N(0, I).

Design note: `self.encoder` is exactly the Encoder class of the plain autoencoder
(conv layers + dense -> mu). The log-variance layer lives OUTSIDE it
(`self.fc_logvar`). So the keys `encoder.*` in a saved VAE have the same names
and shapes as in a saved Autoencoder, and the probe / fine-tuning code that
loads `encoder.*` works unchanged: the classifiers use mu, the mean code.

Loss (negative ELBO, per image, averaged over the batch):
    recon = sum over the 12,288 pixel values of (x_hat - x)^2
    kl    = sum over latent numbers of  -0.5 * (1 + logvar - mu^2 - exp(logvar))
    loss  = recon + beta * kl
Summing (not averaging) over pixels keeps the reconstruction and KL terms on
comparable scales, the usual VAE convention. Per-pixel MSE is also reported so
the VAE can be compared with the plain autoencoder (Table 1.2).
"""

import torch
from torch import nn

from src.models.autoencoder import Decoder, Encoder


class VAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)                    # conv layers + dense -> mu
        self.fc_logvar = nn.Linear(128 * 8 * 8, latent_dim)   # dense -> log sigma^2
        self.decoder = Decoder(latent_dim)

    def encode(self, x):
        h = self.encoder.flatten(self.encoder.conv(x))       # shared 8,192 features
        return self.encoder.fc(h), self.fc_logvar(h)          # mu, logvar

    @staticmethod
    def reparameterise(mu, logvar):
        """z = mu + sigma * eps. The randomness is in eps, so gradients reach mu and logvar."""
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar) if self.training else mu   # no sampling at evaluation
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def sample(self, n, device="cpu"):
        """New images: decode random points from the prior N(0, I)."""
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)


def kl_per_image(mu, logvar):
    """KL( N(mu, sigma^2) || N(0, I) ), summed over latent numbers -> one value per image."""
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    """Returns (loss, recon, kl), each averaged over the batch (per image)."""
    recon = torch.sum((x_hat - x) ** 2, dim=(1, 2, 3))
    kl = kl_per_image(mu, logvar)
    return (recon + beta * kl).mean(), recon.mean(), kl.mean()


def active_units(mu, threshold=0.01):
    """Number of latent numbers that actually carry information: the variance of mu
    across images is above the threshold. Unused numbers (posterior collapse) have ~0."""
    return int((mu.var(dim=0) > threshold).sum().item())
