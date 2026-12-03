
import time
import torch
import numpy as np


@torch.inference_mode()
def measure_inference(
    model,
    sample,
    device,
    warmup=20,
    repeats=100
):

    device = torch.device(device)

    model = model.to(device)
    model.eval()

    sample = sample.to(device)

    def synchronize():

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warm-up runs
    for _ in range(warmup):

        model(sample)

    synchronize()

    times = []

    # Measure prediction time
    for _ in range(repeats):

        synchronize()

        start = time.perf_counter()

        model(sample)

        synchronize()

        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000

        times.append(
            elapsed_ms / sample.shape[0]
        )

    return {
        "inference_mean_ms": float(np.mean(times)),
        "inference_std_ms": float(np.std(times)),
        "inference_batch_size": sample.shape[0],
        "inference_repeats": repeats
    }
