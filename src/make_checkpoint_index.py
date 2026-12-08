"""Build results/checkpoints.csv: every model weight file with its SHA-256.

Run from the repository root (e.g. in Colab, after mounting Drive):

    python -m src.make_checkpoint_index --weights-root "/content/drive/MyDrive/ci_t15"

Expected layout under --weights-root (paths in the CSV are relative to it):
    runs/run*_final.pt                      autoencoder runs (Table 1.2)
    vae_runs/vae_*_final.pt                 VAE runs (VAE table)
    classifiers/linear_probe_*.pt           AE probes        (frozen encoder: runs/run3_latent128_final.pt)
    classifiers/mlp_probe_*.pt
    classifiers/vae/vae_linear_probe_*.pt   VAE probes       (frozen encoder: vae_runs/vae_default_final.pt)
    classifiers/vae/vae_mlp_probe_*.pt
    classifiers/finetuned/finetuned_*.pt    fine-tuned AE encoder
    classifiers/vae_finetuned/vae_finetuned_*.pt
    baseline/baseline_*.pt                  supervised baseline (copy from Hana's folder)
    resnet18/resnet18_*.pt                  ResNet-18 (copy from Maghraby's folder)
Resume checkpoints (*_checkpoint.pt) are skipped: they are not models in the tables.
"""

import argparse
import csv
import hashlib
from pathlib import Path

AE_ENCODER = "run3_latent128_final"
VAE_ENCODER = "vae_default_final"

# (filename prefix, kind, frozen encoder for probes). Longer prefixes first.
RULES = [
    ("vae_linear_probe_", "linear_probe", VAE_ENCODER),
    ("vae_mlp_probe_", "mlp_probe", VAE_ENCODER),
    ("vae_finetuned_", "finetuned", ""),
    ("linear_probe_", "linear_probe", AE_ENCODER),
    ("mlp_probe_", "mlp_probe", AE_ENCODER),
    ("finetuned_", "finetuned", ""),
    ("baseline_", "baseline", ""),
    ("resnet18_", "resnet18", ""),
    ("vae_", "vae", ""),
    ("run", "autoencoder", ""),
]
FIELDS = ["model_id", "kind", "file", "sha256", "frozen_encoder", "size_mb"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(stem):
    for prefix, kind, encoder in RULES:
        if stem.startswith(prefix):
            return kind, encoder
    return None, None


def build_index(weights_root):
    root = Path(weights_root)
    rows = []
    for path in sorted(root.rglob("*.pt")):
        if path.stem.endswith("_checkpoint"):
            continue
        kind, encoder = classify(path.stem)
        if kind is None:
            print(f"skipped (unknown name): {path.relative_to(root)}")
            continue
        rows.append(dict(model_id=path.stem, kind=kind, file=str(path.relative_to(root)),
                         sha256=sha256(path), frozen_encoder=encoder,
                         size_mb=round(path.stat().st_size / 2**20, 2)))
    ids = [r["model_id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate model ids (same file name in two folders): {sorted(dupes)}")
    known = set(ids)
    for r in rows:
        if r["frozen_encoder"] and r["frozen_encoder"] not in known:
            print(f"warning: {r['model_id']} needs encoder {r['frozen_encoder']}, which is not in the index")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights-root", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("results/checkpoints.csv"))
    args = p.parse_args(argv)
    rows = build_index(args.weights_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"{len(rows)} checkpoints written to {args.out}: {counts}")


if __name__ == "__main__":
    main()
