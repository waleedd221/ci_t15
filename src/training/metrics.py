
import torch
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(
    targets, predictions, num_classes=10
):

    accuracy = accuracy_score(
        targets, predictions
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1)
    }


@torch.no_grad()
def evaluate(
    model, loader, criterion, device,
    num_classes=10
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    for inputs, labels in loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)

        loss = criterion(logits, labels)

        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        all_targets.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

    metrics = classification_metrics(
        all_targets,
        all_predictions,
        num_classes
    )

    metrics["loss"] = total_loss / total_samples

    return metrics
