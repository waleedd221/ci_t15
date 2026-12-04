
import argparse
import csv
import json
import numpy as np
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader

from src.models.baseline import BaselineClassifier
from src.training.classification_data import T15Dataset
from src.training.metrics import evaluate
from src.training.experiment_io import calculate_sha256


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", required=True)

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument("--data", required=True)

    parser.add_argument(
        "--checkpoint-dir",
        required=True
    )

    parser.add_argument(
        "--index",
        default="results/baseline_checkpoints.csv"
    )

    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # Find the requested checkpoint

    with open(args.index) as f:
        rows = list(csv.DictReader(f))

    entry = next(
        (
            row for row in rows
            if row["run_id"] == args.run_id
        ),
        None
    )

    if entry is None:
        raise ValueError("Run ID not found.")

    checkpoint = (
        Path(args.checkpoint_dir)
        / entry["checkpoint_filename"]
    )

    # Verify checkpoint integrity

    assert calculate_sha256(checkpoint) == \
        entry["sha256"], "Checkpoint hash mismatch"

    # Load the dataset

    with np.load(args.data) as data:

        X = data["x"]
        y = data["y"]

    indices = np.loadtxt(
        repo / "data_splits"
        / f"{args.split}_idx.txt",
        dtype=int
    )

    dataset = T15Dataset(
        X, y, indices, transform=None
    )

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False
    )

    # Reconstruct the baseline architecture

    model = BaselineClassifier(
        latent_dim=128,
        num_classes=10
    )

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)

    # Evaluate without training

    results = evaluate(
        model,
        loader,
        nn.CrossEntropyLoss(),
        device,
        num_classes=10
    )

    print("\n========== EVALUATION ==========")

    print("Run:", args.run_id)
    print("Split:", args.split.upper())
    print("Images:", len(dataset))
    print("Device:", device)
    print("Checkpoint verified: True")

    print(
        f"Accuracy: "
        f"{results['accuracy'] * 100:.4f}%"
    )

    print(
        f"Macro-F1: "
        f"{results['macro_f1'] * 100:.4f}%"
    )

    print(f"Loss: {results['loss']:.4f}")


if __name__ == "__main__":
    main()
