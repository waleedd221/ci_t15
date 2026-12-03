
from pathlib import Path

from src.training.trainer import train_model

from src.training.experiment_io import (
    create_run_record,
    save_json,
    save_checkpoint
)


def run_experiment(
    model,
    train_loader,
    val_loader,
    config,
    device,
    run_id,
    model_name,
    label_fraction,
    seed,
    member,
    commit,
    results_dir,
    checkpoint_dir
):

    json_path = (
        Path(results_dir) / f"{run_id}.json"
    )

    checkpoint_path = (
        Path(checkpoint_dir) / f"{run_id}.pt"
    )

    if json_path.exists() or checkpoint_path.exists():

        raise FileExistsError(
            f"Run {run_id} already exists."
        )

    record = create_run_record(
        run_id,
        model_name,
        label_fraction,
        seed,
        config,
        member,
        commit
    )

    save_json(record, json_path)

    try:

        model, results = train_model(
            model,
            train_loader,
            val_loader,
            config,
            device
        )

        record.update(results)

        checkpoint_hash = save_checkpoint(
            model, checkpoint_path
        )

        record["checkpoint"] = str(
            checkpoint_path
        )

        record["checkpoint_sha256"] = (
            checkpoint_hash
        )

        record["status"] = "completed"

        save_json(record, json_path)

        print("Results saved:", json_path)

        print("Checkpoint saved:", checkpoint_path)

        return model, record

    except (Exception, KeyboardInterrupt) as error:

        record["status"] = (
            "interrupted"
            if isinstance(error, KeyboardInterrupt)
            else "failed"
        )

        record["error"] = str(error)

        save_json(record, json_path)

        raise
