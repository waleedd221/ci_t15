"""Step 5: generated training images from the VAE, using ONLY the labelled 10 %.

Rule (slide 37): the VAE was trained without labels, so it may use every TRAIN image.
Anything that needs labels may use only the labelled 10 % (TRAIN10, 117 images per class).
So the class Gaussians are fitted on the latent codes (mu) of TRAIN10 only.

Steps
  1. encode the 1,170 TRAIN10 images (no augmentation) with the VAE encoder -> mu codes (128 numbers)
  2. per class: fit a Gaussian to its 117 codes
       117 codes < 128 dimensions, so the plain sample covariance is singular. We use a simple
       covariance as the slide asks: Ledoit-Wolf shrinkage (default), which blends the sample
       covariance with a scaled identity, or a diagonal covariance (option).
  3. per class: draw 117 codes z = mean + L eps (L = Cholesky factor), decode, clip to [0, 1]
  4. store as uint8 (N, 64, 64, 3), exactly like the real images, with labels = the class sampled
Result: 1,170 generated images, 117 per class (one generated image per labelled real image).
"""
import hashlib
import json

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from src.models.vae import VAE

LATENT_JITTER = 1e-5   # added to the covariance diagonal so the Cholesky factorisation is stable


def to_tensor(X):
    """(N, 64, 64, 3) uint8 -> (N, 3, 64, 64) float in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float().div(255.0)


def to_uint8_images(x):
    """(N, 3, 64, 64) float in [0, 1] -> (N, 64, 64, 3) uint8, the storage format of the real data."""
    x = x.clamp(0, 1).mul(255.0).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def load_vae(path, device="cpu", expected_sha256=None):
    if expected_sha256 is not None:
        digest = sha256_file(path)
        if digest != expected_sha256:
            raise ValueError(f"VAE SHA-256 mismatch: {digest[:12]}... vs {expected_sha256[:12]}...")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state" in state:          # a training checkpoint, not a bare state dict
        state = state["model_state"]
    vae = VAE(state["encoder.fc.weight"].shape[0])
    vae.load_state_dict(state, strict=True)
    return vae.to(device).eval()


@torch.no_grad()
def encode_mu(vae, X, device="cpu", batch=500):
    out = []
    for i in range(0, len(X), batch):
        mu, _ = vae.encode(to_tensor(X[i:i + batch]).to(device))
        out.append(mu.cpu())
    return torch.cat(out).double().numpy()


def fit_class_gaussians(codes, labels, num_classes=10, covariance="ledoit_wolf"):
    """Returns {class: dict(mean, cov, shrinkage, n)} fitted on the given (labelled 10 %) codes only."""
    fits = {}
    for c in range(num_classes):
        z = codes[labels == c]
        if len(z) < 2:
            raise ValueError(f"class {c} has {len(z)} codes")
        mean = z.mean(axis=0)
        if covariance == "ledoit_wolf":
            lw = LedoitWolf().fit(z)
            cov, shrink = lw.covariance_, float(lw.shrinkage_)
        elif covariance == "diagonal":
            cov, shrink = np.diag(z.var(axis=0, ddof=1)), None
        else:
            raise ValueError(covariance)
        fits[c] = dict(mean=mean, cov=cov, shrinkage=shrink, n=int(len(z)))
    return fits


@torch.no_grad()
def sample_class_images(vae, fits, per_class, seed, device="cpu"):
    """Draws `per_class` codes from every class Gaussian and decodes them.
    Returns (images uint8 (N,64,64,3), labels int64 (N,), codes float64 (N,128))."""
    rng = np.random.default_rng(seed)
    images, labels, codes = [], [], []
    for c, f in sorted(fits.items()):
        d = len(f["mean"])
        L = np.linalg.cholesky(f["cov"] + LATENT_JITTER * np.eye(d))
        z = f["mean"] + rng.standard_normal((per_class, d)) @ L.T          # z = mean + L eps
        x = vae.decoder(torch.from_numpy(z).float().to(device))
        images.append(to_uint8_images(x))
        labels.append(np.full(per_class, c, dtype=np.int64))
        codes.append(z)
    return np.concatenate(images), np.concatenate(labels), np.concatenate(codes)


def make_synthetic_set(vae, X, y, train10_idx, seed=42, covariance="ledoit_wolf", device="cpu"):
    """Full step: codes of TRAIN10 only -> class Gaussians -> one generated image per labelled real image."""
    codes = encode_mu(vae, X[train10_idx], device)
    labels = y[train10_idx]
    counts = np.bincount(labels, minlength=10)
    if len(set(counts.tolist())) != 1:
        raise ValueError(f"TRAIN10 is not balanced: {counts}")
    fits = fit_class_gaussians(codes, labels, covariance=covariance)
    images, gen_labels, gen_codes = sample_class_images(vae, fits, int(counts[0]), seed, device)
    info = dict(
        source="TRAIN10 codes only (labelled 10 %)", n_codes=int(len(codes)), per_class=int(counts[0]),
        n_generated=int(len(images)), covariance=covariance, jitter=LATENT_JITTER, seed=seed,
        shrinkage_per_class={int(c): f["shrinkage"] for c, f in fits.items()},
    )
    return images, gen_labels, info


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_synthetic_set(path, images, labels, info):
    np.savez_compressed(path, x=images, y=labels)
    info = dict(info, file=str(path), sha256=sha256_file(path))
    with open(str(path).replace(".npz", ".json"), "w") as f:
        json.dump(info, f, indent=2)
    return info
