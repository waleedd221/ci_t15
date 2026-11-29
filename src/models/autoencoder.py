"""Convolutional autoencoder for 64x64 RGB images (Milestone 1, step 2).

Design (default, Run 1):
    Encoder: 3 convolutions (3x3, stride 2, ReLU) halve the grid each time
             while the channels grow:  64x64x3 -> 32x32x32 -> 16x16x64 -> 8x8x128,
             then flatten (8,192 numbers) and a dense layer down to the latent vector.
    Decoder: the mirror image: dense back to 8,192, reshape to 8x8x128, then
             3 transposed convolutions (3x3, stride 2) double the grid each time
             back to 64x64x3. A sigmoid keeps every output pixel in [0, 1].

Input pixels are scaled to [0, 1] (divide by 255), so the sigmoid output and
the target live on the same scale.

Loss: mean squared error (MSE) between the rebuilt and the original image,
averaged over all pixels. Reasons: it is the standard reconstruction error,
it is smooth and easy to optimise, it is easy to interpret (average squared
pixel error on a 0-1 scale), and it punishes large pixel errors more than
small ones. Its known weakness is blurry rebuilds, which we discuss in the report.

With latent_dim = 64 the network has 1,243,203 trainable parameters.
"""

import torch
from torch import nn


class Encoder(nn.Module):
    """(batch, 3, 64, 64) image in [0, 1]  ->  (batch, latent_dim) latent vector."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),    # -> 32 x 32 x 32
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),   # -> 64 x 16 x 16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # -> 128 x 8 x 8
            nn.ReLU(),
        )
        self.flatten = nn.Flatten()                                  # -> 8,192
        self.fc = nn.Linear(128 * 8 * 8, latent_dim)                 # -> latent_dim

    def forward(self, x):
        return self.fc(self.flatten(self.conv(x)))


class Decoder(nn.Module):
    """(batch, latent_dim) latent vector  ->  (batch, 3, 64, 64) image in [0, 1]."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)                 # -> 8,192
        self.deconv = nn.Sequential(
            # output_padding=1 makes each layer exactly double the grid: 8 -> 16 -> 32 -> 64
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),                                            # pixels in [0, 1]
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 128, 8, 8)                           # reshape, no weights
        return self.deconv(h)


class Autoencoder(nn.Module):
    """Encoder + decoder. forward() returns the rebuilt image."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_loss(rebuilt, original):
    """Mean squared error over every pixel and channel (images in [0, 1])."""
    return nn.functional.mse_loss(rebuilt, original)


def add_noise(x, std=0.1):
    """Denoising run (Run 4): Gaussian noise on the INPUT only, clipped back to [0, 1].
    The loss still compares the rebuild with the clean image."""
    return (x + std * torch.randn_like(x)).clamp(0.0, 1.0)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
