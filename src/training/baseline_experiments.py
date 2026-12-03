
from src.models.baseline import BaselineClassifier
from src.training.classification_data import make_loaders
from src.training.reproducibility import set_seed
from src.training.runner import run_experiment


def train_baseline(
    X,
    y,
    train_indices,
    val_indices,
    test_indices,
    config,
    device,
    run_id,
    seed,
    label_fraction,
    member,
    commit,
    checkpoint_dir
):

    run_config = config.copy()

    run_config["latent_dim"] = 128
    run_config["classification_head"] = "linear"
    run_config["initialization"] = "random"

    # Control randomness before creating the model
    set_seed(seed)

    # Prepare the data
    train_loader, val_loader, _ = make_loaders(
        X,
        y,
        train_indices,
        val_indices,
        test_indices,
        batch_size=run_config["batch_size"],
        seed=seed,
        augment=True
    )

    # Create a NEW randomly initialized model
    model = BaselineClassifier(
        latent_dim=128,
        num_classes=10
    )

    # Train and save results
    model, record = run_experiment(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=run_config,
        device=device,
        run_id=run_id,
        model_name="supervised_baseline",
        label_fraction=label_fraction,
        seed=seed,
        member=member,
        commit=commit,
        results_dir="results/runs",
        checkpoint_dir=checkpoint_dir
    )

    return model, record
