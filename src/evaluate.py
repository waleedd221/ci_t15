"""Evaluate ANY checkpoint listed in results/checkpoints.csv on VAL or TEST.

No training, no tuning: load the saved weights, check their SHA-256, measure.

    python -m src.evaluate --model finetuned_100_trial04 --split test \
        --weights-root "/content/drive/MyDrive/ci_t15" --data "/content/drive/MyDrive/ci_t15/Dataset (1)/t15_64.npz"

Kinds (column `kind` in the index):
    autoencoder, vae      -> reconstruction error per pixel (VAE also KL, -ELBO with beta=1, active units)
    linear_probe, mlp_probe -> frozen encoder (column `frozen_encoder`), latent vectors standardised with
                             TRAIN mean/std (exactly as in training), then accuracy / macro-F1 / loss
    finetuned, baseline   -> BaselineClassifier (encoder 128 + linear head), accuracy / macro-F1 / loss
    resnet18              -> ResNet-18 with ImageNet normalisation, accuracy / macro-F1 / loss
Classifier metrics use the shared src/training/metrics.evaluate, like every training run.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index(path):
    with open(path, newline="") as f:
        return {r["model_id"]: r for r in csv.DictReader(f)}


def verified_weights(entry, weights_root):
    path = Path(weights_root) / entry["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (check --weights-root)")
    digest = sha256(path)
    if digest != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {entry['model_id']}: file {digest[:12]}..., index {entry['sha256'][:12]}...")
    print(f"SHA-256 OK  {entry['model_id']}  ({entry['file']})")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_data(data_path, check_dataset=True, splits_dir=REPO / "data_splits"):
    if check_dataset:
        info = json.loads((REPO / "results/dataset/build_info.json").read_text())
        if sha256(data_path) != info["npz_sha256"]:
            raise ValueError("Dataset SHA-256 does not match results/dataset/build_info.json")
        print("Dataset SHA-256 OK")
    with np.load(data_path) as d:
        X, y = d["x"], d["y"]
    splits = {s: np.loadtxt(Path(splits_dir) / f"{s}_idx.txt", dtype=int) for s in ("train", "val", "test")}
    return X, y, splits


def to_tensor(X):
    """(N, 64, 64, 3) uint8 -> (N, 3, 64, 64) float in [0, 1], as in every training run."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255.0)


# ----------------------------------------------------------------- autoencoder / VAE
@torch.no_grad()
def eval_reconstruction(state, kind, X, idx, device):
    from src.models.autoencoder import Autoencoder
    from src.models.vae import VAE, kl_per_image
    latent = state["encoder.fc.weight"].shape[0]
    model = (VAE(latent) if kind == "vae" else Autoencoder(latent))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    sq = kl = 0.0
    mus = []
    for i in range(0, len(idx), 500):
        x = to_tensor(X[idx[i:i + 500]]).to(device)
        if kind == "vae":
            out, mu, logvar = model(x)              # eval mode decodes mu (no sampling)
            kl += kl_per_image(mu, logvar).sum().item()
            mus.append(mu)
        else:
            out = model(x)
        sq += ((out - x) ** 2).sum().item()
    n = len(idx)
    res = {"latent_dim": latent, "mse_per_pixel": sq / (n * 3 * 64 * 64)}
    if kind == "vae":
        mu_all = torch.cat(mus)
        res.update(recon_per_image=sq / n, kl_per_image=kl / n, neg_elbo=(sq + kl) / n,
                   active_units=int((mu_all.var(dim=0) > 0.01).sum().item()))
    return res


# ----------------------------------------------------------------- classifiers
def classifier_metrics(model, loader, device):
    from src.training.metrics import evaluate
    model.to(device).eval()
    m = evaluate(model, loader, nn.CrossEntropyLoss(), device, num_classes=10)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "loss": m["loss"]}


def eval_probe(state, entry, index, weights_root, X, y, splits, split, device):
    from src.models.autoencoder import Encoder
    enc_entry = index[entry["frozen_encoder"]]
    enc_state = verified_weights(enc_entry, weights_root)
    enc_state = {k[len("encoder."):]: v for k, v in enc_state.items() if k.startswith("encoder.")}
    latent = enc_state["fc.weight"].shape[0]
    encoder = Encoder(latent)
    encoder.load_state_dict(enc_state, strict=True)
    encoder.to(device).eval()

    @torch.no_grad()
    def encode(idx):
        return torch.cat([encoder(to_tensor(X[idx[i:i + 512]]).to(device)).cpu()
                          for i in range(0, len(idx), 512)]).numpy()

    z_train = encode(splits["train"])                  # standardiser fitted on TRAIN only
    mean, std = z_train.mean(axis=0), z_train.std(axis=0) + 1e-8
    z = (encode(splits[split]) - mean) / std

    if entry["kind"] == "linear_probe":
        head = nn.Linear(latent, 10)
        head.load_state_dict({k[len("head."):]: v for k, v in state.items()}, strict=True)
        model = nn.Sequential(head)
    else:
        hidden = state["head.0.weight"].shape[0]
        model = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, 10))
        model.load_state_dict({k[len("head."):]: v for k, v in state.items()}, strict=True)
    loader = DataLoader(TensorDataset(torch.from_numpy(z.astype(np.float32)),
                                      torch.from_numpy(y[splits[split]]).long()), batch_size=512)
    res = classifier_metrics(model, loader, device)
    res.update(latent_dim=latent, frozen_encoder=entry["frozen_encoder"],
               head_parameters=sum(p.numel() for p in model.parameters()))
    return res


def eval_image_classifier(state, kind, X, y, splits, split, device):
    from src.training.classification_data import T15Dataset
    from torchvision import transforms
    if kind == "resnet18":
        from src.models.resnet18 import IMAGENET_NORMALIZATION, build_resnet18
        model = build_resnet18(num_classes=10, pretrained=False)
        transform = transforms.Normalize(*IMAGENET_NORMALIZATION)
    else:
        from src.models.baseline import BaselineClassifier
        model = BaselineClassifier(latent_dim=state["encoder.fc.weight"].shape[0], num_classes=10)
        transform = None
    model.load_state_dict(state, strict=True)
    loader = DataLoader(T15Dataset(X, y, splits[split], transform), batch_size=128, shuffle=False)
    res = classifier_metrics(model, loader, device)
    res["parameters"] = sum(p.numel() for p in model.parameters())
    return res


# ----------------------------------------------------------------- main
def evaluate_model(model_id, split, weights_root, data_path, index_path=REPO / "results/checkpoints.csv",
                   device=None, check_dataset=True, splits_dir=REPO / "data_splits"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    index = load_index(index_path)
    if model_id not in index:
        raise KeyError(f"{model_id} is not in {index_path}")
    entry = index[model_id]
    state = verified_weights(entry, weights_root)
    X, y, splits = load_data(data_path, check_dataset, splits_dir)
    kind = entry["kind"]
    if kind in ("autoencoder", "vae"):
        res = eval_reconstruction(state, kind, X, splits[split], device)
    elif kind in ("linear_probe", "mlp_probe"):
        res = eval_probe(state, entry, index, weights_root, X, y, splits, split, device)
    elif kind in ("finetuned", "baseline", "resnet18"):
        res = eval_image_classifier(state, kind, X, y, splits, split, device)
    else:
        raise ValueError(f"Unknown kind {kind!r}")
    res.update(model_id=model_id, kind=kind, split=split.upper(), images=len(splits[split]))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model_id from results/checkpoints.csv")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--weights-root", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path, help="path to t15_64.npz")
    p.add_argument("--index", type=Path, default=REPO / "results/checkpoints.csv")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--skip-dataset-check", action="store_true")
    args = p.parse_args(argv)
    device = None if args.device == "auto" else args.device
    res = evaluate_model(args.model, args.split, args.weights_root, args.data, args.index,
                         device, not args.skip_dataset_check)
    print(f"\n===== {res['model_id']} ({res['kind']}) on {res['split']}, {res['images']} images =====")
    for k, v in res.items():
        if k in ("model_id", "kind", "split", "images"):
            continue
        if k in ("accuracy", "macro_f1"):
            print(f"{k:>16}: {v * 100:.2f}%")
        elif isinstance(v, float):
            print(f"{k:>16}: {v:.5f}")
        else:
            print(f"{k:>16}: {v}")
    print("No training performed.")
    return res


if __name__ == "__main__":
    main()
