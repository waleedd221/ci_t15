"""Small Vision Transformer (ViT) for 64x64 images, trained from scratch (Milestone 2, step 1).

Pipeline (slides 11-13):
    image 64x64x3
    -> cut into 8x8 patches            (64 patches)
    -> each patch -> one token          (linear layer, 192 numbers)
    -> add a class token + a learned position to every token  (65 tokens)
    -> 6 transformer encoder layers     (each: LayerNorm -> self-attention -> skip,
                                                LayerNorm -> MLP -> skip)
    -> take the class token -> LayerNorm -> Linear 192 -> 10  (logits; softmax is in the loss)

All weights start random: no pretrained weights are used.
"""

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Cuts the image into patch x patch squares and maps each square to a token.

    A Conv2d with kernel = stride = patch size is exactly "flatten each patch,
    then apply the same linear layer to it": it never looks across patch borders.
    """

    def __init__(self, image_size=64, patch_size=8, in_channels=3, dim=192):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                      # x: (B, 3, 64, 64)
        x = self.proj(x)                       # (B, dim, 8, 8)
        return x.flatten(2).transpose(1, 2)    # (B, 64, dim): one row per patch


class VisionTransformer(nn.Module):

    def __init__(
        self,
        image_size=64,
        patch_size=8,
        num_classes=10,
        dim=192,
        depth=6,
        heads=3,
        mlp_ratio=4,
        dropout=0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, 3, dim)
        n = self.patch_embed.num_patches

        # learned class token and one learned position vector per token (65 here)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.pos_drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,          # pre-LN, as in ViT: LN -> attention -> skip
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        tokens = self.patch_embed(x)                              # (B, 64, dim)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)      # (B, 1, dim)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed # (B, 65, dim)
        tokens = self.encoder(self.pos_drop(tokens))              # every token attends to every token
        return self.head(self.norm(tokens[:, 0]))                 # class token only -> 10 logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
