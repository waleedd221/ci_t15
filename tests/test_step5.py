"""Offline tests of step 5 (usefulness of generated images at 10 % of the labels)."""
import numpy as np
import torch
import torch.nn.functional as F

from src.generation.step5_synthetic import fit_class_gaussians, make_synthetic_set
from src.models.small_resnet import SmallResNet18
from src.models.vae import VAE
from src.training.step5_usefulness import (augment_per_image_zeros, build_training_set,
                                           run_step5, summarise)


def loop_version(xb):
    """The step-2 notebook's augmentation, written with a Python loop."""
    B, C, H, W = xb.shape
    flip = torch.rand(B) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(dims=[3]), xb)
    pad = F.pad(xb, (4, 4, 4, 4), mode="constant", value=0.0)
    tops, lefts = torch.randint(0, 9, (B,)), torch.randint(0, 9, (B,))
    out = torch.empty_like(xb)
    for i in range(B):
        out[i] = pad[i, :, tops[i]:tops[i] + H, lefts[i]:lefts[i] + W]
    return out


def test_augmentation_identical_to_step2():
    x = torch.rand(16, 3, 64, 64)
    torch.manual_seed(7); a = loop_version(x)
    torch.manual_seed(7); b = augment_per_image_zeros(x)
    assert torch.equal(a, b)


def test_small_resnet_parameters():
    assert sum(p.numel() for p in SmallResNet18().parameters()) == 2_797_610


def fake_data(n_per_class=6):
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), n_per_class * 3)
    X = rng.integers(0, 256, (len(y), 64, 64, 3), dtype=np.uint8)
    idx = np.arange(len(y))
    train10 = np.concatenate([idx[y == c][:n_per_class] for c in range(10)])
    return X, y, train10


def test_class_gaussians_use_only_given_codes():
    codes = np.random.default_rng(1).normal(size=(117 * 10, 128))
    labels = np.repeat(np.arange(10), 117)
    fits = fit_class_gaussians(codes, labels)
    assert all(f["n"] == 117 for f in fits.values())
    for f in fits.values():                                   # positive definite after shrinkage
        np.linalg.cholesky(f["cov"] + 1e-5 * np.eye(128))
        assert 0 < f["shrinkage"] <= 1


def test_synthetic_set_one_per_real_image_equal_per_class():
    X, y, train10 = fake_data()
    vae = VAE(128).eval()
    imgs, labels, info = make_synthetic_set(vae, X, y, train10, seed=42)
    assert imgs.shape == (len(train10), 64, 64, 3) and imgs.dtype == np.uint8
    assert np.array_equal(np.bincount(labels, minlength=10), np.bincount(y[train10], minlength=10))
    assert info["source"].startswith("TRAIN10")
    imgs2, _, _ = make_synthetic_set(vae, X, y, train10, seed=42)
    assert np.array_equal(imgs, imgs2)                        # reproducible


def test_build_training_set_ratios():
    X, y, train10 = fake_data()
    Xs = np.zeros((len(train10), 64, 64, 3), np.uint8); ys = y[train10].copy()
    X0, y0 = build_training_set(X, y, train10, 0)
    X1, y1 = build_training_set(X, y, train10, 1, (Xs, ys))
    assert len(X0) == len(train10) and len(X1) == 2 * len(train10)


def test_run_and_summary(tmp_path):
    X, y, train10 = fake_data()
    val, test = np.arange(len(y))[::3], np.arange(len(y))[1::3]
    Xs = X[train10][::-1].copy(); ys = y[train10][::-1].copy()
    recs = []
    for ratio in (0, 1):
        Xtr, ytr = build_training_set(X, y, train10, ratio, (Xs, ys))
        for seed in (42, 43):
            recs.append(run_step5(f"t_r{ratio}_s{seed}", ratio, seed, Xtr, ytr, X[val], y[val], X[test], y[test],
                                  "cpu", tmp_path / "runs", tmp_path / "ckpt", "test", "test",
                                  max_steps=4, eval_every=2))
    assert all(r["status"] in ("completed", "early_stopped") for r in recs)
    assert recs[2]["n_generated"] == len(train10) and recs[0]["n_generated"] == 0
    s = summarise(recs)
    assert set(s["verdicts"]["best_val_f1"]) == {"gap_ratio1_minus_ratio0", "larger_sd", "verdict"}
