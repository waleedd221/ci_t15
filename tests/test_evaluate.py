"""End-to-end check of the one evaluation script on a tiny fake dataset."""
import csv

import numpy as np
import pytest
import torch
from torch import nn

from src.evaluate import evaluate_model
from src.make_checkpoint_index import FIELDS, build_index
from src.models.autoencoder import Autoencoder, Encoder
from src.models.baseline import BaselineClassifier
from src.models.vae import VAE


@pytest.fixture()
def setup(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 60
    X = (rng.random((n, 64, 64, 3)) * 255).astype(np.uint8)
    y = np.tile(np.arange(10), n // 10)
    np.savez_compressed(tmp_path / "data.npz", x=X, y=y)
    sd = tmp_path / "splits"; sd.mkdir()
    for name, idx in [("train", range(0, 40)), ("val", range(40, 50)), ("test", range(50, 60))]:
        np.savetxt(sd / f"{name}_idx.txt", np.array(list(idx)), fmt="%d")

    root = tmp_path / "weights"
    for sub in ["runs", "vae_runs", "classifiers/finetuned", "classifiers/vae", "baseline"]:
        (root / sub).mkdir(parents=True)
    ae = Autoencoder(128); torch.save(ae.state_dict(), root / "runs/run3_latent128_final.pt")
    torch.save(ae.state_dict(), root / "runs/run3_latent128_checkpoint.pt")      # must be skipped
    vae = VAE(128); torch.save(vae.state_dict(), root / "vae_runs/vae_default_final.pt")
    lin = nn.Sequential(); lin.head = nn.Linear(128, 10)
    torch.save({"head.weight": lin.head.weight, "head.bias": lin.head.bias}, root / "classifiers/linear_probe_check.pt")
    mlp = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10))
    torch.save({f"head.{k}": v for k, v in mlp.state_dict().items()}, root / "classifiers/vae/vae_mlp_probe_100_trial01.pt")
    torch.save(BaselineClassifier(128, 10).state_dict(), root / "classifiers/finetuned/finetuned_100_trial04.pt")
    torch.save(BaselineClassifier(128, 10).state_dict(), root / "baseline/baseline_100_official_trial01.pt")

    rows = build_index(root)
    index = tmp_path / "checkpoints.csv"
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    return dict(root=root, data=tmp_path / "data.npz", splits=sd, index=index, X=X, y=y, ae=ae, lin=lin)


def run(s, model_id, split="val"):
    return evaluate_model(model_id, split, s["root"], s["data"], s["index"], "cpu",
                          check_dataset=False, splits_dir=s["splits"])


def test_index_kinds_and_skips_resume_checkpoints(setup):
    rows = {r["model_id"]: r for r in csv.DictReader(open(setup["index"]))}
    assert "run3_latent128_checkpoint" not in rows
    assert rows["run3_latent128_final"]["kind"] == "autoencoder"
    assert rows["vae_default_final"]["kind"] == "vae"
    assert rows["linear_probe_check"]["frozen_encoder"] == "run3_latent128_final"
    assert rows["vae_mlp_probe_100_trial01"]["frozen_encoder"] == "vae_default_final"
    assert rows["finetuned_100_trial04"]["kind"] == "finetuned"
    assert rows["baseline_100_official_trial01"]["kind"] == "baseline"


def test_all_kinds_evaluate(setup):
    assert 0 < run(setup, "run3_latent128_final")["mse_per_pixel"] < 1
    v = run(setup, "vae_default_final")
    assert v["neg_elbo"] > 0 and 0 <= v["active_units"] <= 128
    for m in ["linear_probe_check", "vae_mlp_probe_100_trial01", "finetuned_100_trial04", "baseline_100_official_trial01"]:
        r = run(setup, m, "test")
        assert 0 <= r["accuracy"] <= 1 and 0 <= r["macro_f1"] <= 1 and r["images"] == 10


def test_probe_matches_training_procedure(setup):
    """Same standardisation (TRAIN mean/std) and head as in the probe notebooks."""
    s = setup
    enc = s["ae"].encoder.eval()
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)
    with torch.no_grad():
        ztr = enc(to_t(s["X"][:40])).numpy(); zte = enc(to_t(s["X"][50:60])).numpy()
        z = (zte - ztr.mean(0)) / (ztr.std(0) + 1e-8)
        pred = s["lin"].head(torch.from_numpy(z.astype(np.float32))).argmax(1).numpy()
    expected = (pred == s["y"][50:60]).mean()
    assert run(s, "linear_probe_check", "test")["accuracy"] == pytest.approx(expected)


def test_sha_mismatch_is_caught(setup):
    torch.save(BaselineClassifier(128, 10).state_dict(), setup["root"] / "baseline/baseline_100_official_trial01.pt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run(setup, "baseline_100_official_trial01")
