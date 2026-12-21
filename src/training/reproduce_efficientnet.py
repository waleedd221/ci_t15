import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.efficientnet import build_efficientnet
from src.training.classification_data import make_loaders
from src.training.metrics import evaluate
from src.training.experiment_io import calculate_sha256
from src.training.efficientnet_experiments import train_efficientnet_trial


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", default="data_splits")
    parser.add_argument("--config", default="configs/efficientnet.json")
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--mode", choices=["train", "val", "test"],
                        default="val")
    parser.add_argument("--trial", type=int, choices=[1, 2, 3, 4],
                        default=1)
    parser.add_argument("--member")
    parser.add_argument("--commit")

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with np.load(args.data) as data:
        X = data["x"]
        y = data["y"].reshape(-1)

    splits = Path(args.splits)

    train_idx = np.loadtxt(splits / "train_idx.txt", dtype=int)
    val_idx = np.loadtxt(splits / "val_idx.txt", dtype=int)
    test_idx = np.loadtxt(splits / "test_idx.txt", dtype=int)

    if args.mode == "train":

        if not args.member or not args.commit:
            parser.error("Training requires member and commit.")

        settings = json.loads(Path(args.config).read_text())

        train_efficientnet_trial(
            X, y, train_idx, val_idx, test_idx,
            config=settings["shared_settings"],
            trials=settings["trials"],
            trial_number=args.trial,
            device=device,
            member=args.member,
            commit=args.commit,
            results_dir=args.runs,
            checkpoint_dir=args.checkpoints
        )

        return

    run_id = f"efficientnet_100_trial{args.trial:02d}"

    record = json.loads(
        (Path(args.runs) / f"{run_id}.json").read_text()
    )

    checkpoint = Path(args.checkpoints) / f"{run_id}.pt"

    if calculate_sha256(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch.")

    model = build_efficientnet(num_classes=10).to(device)

    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )

    model.eval()

    _, val_loader, test_loader = make_loaders(
        X, y, train_idx, val_idx, test_idx,
        batch_size=record["config"]["batch_size"],
        seed=record["seed"],
        augment=False,
        normalization=None
    )

    loader = val_loader if args.mode == "val" else test_loader

    metrics = evaluate(
        model, loader, nn.CrossEntropyLoss(), device, 10
    )

    print("Run:", run_id)
    print("Split:", args.mode.upper())
    print("Device:", device)
    print("Checkpoint verified: True")
    print(f"Accuracy: {100 * metrics['accuracy']:.4f}%")
    print(f"Macro-F1: {100 * metrics['macro_f1']:.4f}%")
    print(f"Loss: {metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
