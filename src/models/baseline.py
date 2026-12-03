
import torch
from torch import nn

from src.models.autoencoder import Encoder


class BaselineClassifier(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        num_classes=10
    ):

        super().__init__()

        self.encoder = Encoder(
            latent_dim=latent_dim
        )

        self.head = nn.Linear(
            latent_dim,
            num_classes
        )

    def forward(self, x):

        features = self.encoder(x)

        logits = self.head(features)

        return logits
