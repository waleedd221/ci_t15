
import json
import hashlib
import torch

from pathlib import Path
from datetime import datetime, timezone


def save_json(record, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(path, "w") as f:

        json.dump(record, f, indent=4)


def calculate_sha256(path):

    with open(path, "rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def save_checkpoint(model, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    weights = {
        key: value.detach().cpu()
        for key, value
        in model.state_dict().items()
    }

    torch.save(weights, path)

    return calculate_sha256(path)


def create_run_record(
    run_id,
    model_name,
    label_fraction,
    seed,
    config,
    member,
    commit
):

    record = {

        "run_id": run_id,

        "model": model_name,

        "label_fraction": label_fraction,

        "seed": seed,

        "member": member,

        "commit": commit,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),

        "config": config.copy(),

        "status": "running"
    }

    return record
