from copy import deepcopy

from src.models.efficientnet import build_efficientnet
from src.training.classification_data import make_loaders
from src.training.reproducibility import set_seed
from src.training.runner import run_experiment


def train_efficientnet_trial(
    X, y, train_idx, val_idx, test_idx,
    config, trials, trial_number, device,
    member, commit, results_dir, checkpoint_dir
):
    if not 1 <= trial_number <= 4:
        raise ValueError("Only four trials are allowed.")

    seed = 42
    set_seed(seed)

    run_config = deepcopy(config)
    run_config.update(trials[trial_number - 1])
    run_config["trial_number"] = trial_number

    train_loader, val_loader, _ = make_loaders(
        X, y,
        train_idx, val_idx, test_idx,
        batch_size=run_config["batch_size"],
        seed=seed,
        augment=True,
        normalization=None
    )

    model = build_efficientnet(
        num_classes=run_config["num_classes"]
    )

    run_id = f"efficientnet_100_trial{trial_number:02d}"

    return run_experiment(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=run_config,
        device=device,
        run_id=run_id,
        model_name="efficientnet_b0_scratch",
        label_fraction=1.0,
        seed=seed,
        member=member,
        commit=commit,
        results_dir=results_dir,
        checkpoint_dir=checkpoint_dir
    )
