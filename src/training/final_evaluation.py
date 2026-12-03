
import torch

from torch import nn

from src.training.metrics import evaluate
from src.training.benchmark import measure_inference


def evaluate_checkpoint(
    model,
    checkpoint_path,
    loader,
    device
):

    # Load the saved trained weights
    weights = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)

    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    # Calculate accuracy, macro-F1 and loss
    results = evaluate(
        model,
        loader,
        criterion,
        device,
        num_classes=10
    )

    # Measure prediction speed
    inputs, _ = next(iter(loader))

    sample = inputs[:1]

    inference_results = measure_inference(
        model,
        sample,
        device
    )

    results.update(inference_results)

    return results
