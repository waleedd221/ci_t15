
import time
import torch

from torch import nn
from src.training.metrics import evaluate


def train_model(
    model,
    train_loader,
    val_loader,
    config,
    device
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    max_steps = config["max_steps"]
    val_interval = config["val_interval"]
    patience = config["patience"]

    best_f1 = -1.0
    best_state = None
    best_metrics = None
    best_step = 0

    patience_counter = 0
    history = []

    running_loss = 0.0
    running_samples = 0

    train_iterator = iter(train_loader)

    device = torch.device(device)

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()

    model.train()

    for step in range(1, max_steps + 1):

        # Get the next training batch

        try:

            inputs, labels = next(train_iterator)

        except StopIteration:

            train_iterator = iter(train_loader)

            inputs, labels = next(train_iterator)

        inputs = inputs.to(device)
        labels = labels.to(device)

        # Clear previous gradients

        optimizer.zero_grad(set_to_none=True)

        # Forward propagation

        logits = model(inputs)

        # Calculate classification loss

        loss = criterion(logits, labels)

        # Backpropagation

        loss.backward()

        # Update trainable weights

        optimizer.step()

        # Record training loss

        running_loss += loss.item() * labels.size(0)
        running_samples += labels.size(0)

        # Validation

        if step % val_interval == 0 or step == max_steps:

            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
                config["num_classes"]
            )

            train_loss = running_loss / running_samples

            record = {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"]
            }

            history.append(record)

            print(
                f"Step {step}/{max_steps} | "
                f"Train Loss: {train_loss:.4f} | "
                f"VAL Loss: {val_metrics['loss']:.4f} | "
                f"VAL Acc: {val_metrics['accuracy']:.4f} | "
                f"VAL F1: {val_metrics['macro_f1']:.4f}"
            )

            running_loss = 0.0
            running_samples = 0

            # Save the best model weights

            if val_metrics["macro_f1"] > best_f1:

                best_f1 = val_metrics["macro_f1"]

                best_step = step

                best_metrics = val_metrics.copy()

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value
                    in model.state_dict().items()
                }

                patience_counter = 0

            else:

                patience_counter += 1

            # Early stopping

            if patience_counter >= patience:

                print("Early stopping triggered.")

                break

            model.train()

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

    else:

        peak_memory_mb = None

    training_time = time.perf_counter() - start_time

    # Restore the best model, not the last model

    model.load_state_dict(best_state)

    model.eval()

    results = {
        "best_step": best_step,
        "actual_steps": step,
        "best_val_metrics": best_metrics,
        "training_time_seconds": training_time,
        "peak_gpu_memory_mb": peak_memory_mb,
        "total_parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "history": history
    }

    return model, results
