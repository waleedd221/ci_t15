"""Vision transformer (ViT) trials for Milestone 2, step 1, using the shared T15 pipeline.

Same rules as every classifier: the shared config (AdamW, batch 128, max 3,000 steps,
VAL every 100 steps, patience 5, selection by VAL macro-F1), the same augmentation
(flip + random crop, padding 4), pixels in [0, 1], random initial weights.
At most 4 trials at 100 % of the labels; every trial is reported.
"""
from copy import deepcopy

from src.models.vit import VisionTransformer, count_parameters
from src.training.classification_data import make_loaders
from src.training.reproducibility import set_seed
from src.training.runner import run_experiment

# Default architecture (slide 12): 8x8 patches, 192-number tokens, 6 layers, 3 heads.
DEFAULT_ARCH = dict(patch_size=8, dim=192, depth=6, heads=3, mlp_ratio=4, dropout=0.1)

# Trials 1-3 are fixed in advance. Trial 4 is chosen after seeing 1-3 and is
# recorded here (with the reason) before it is run.
TRIALS = {
    1: dict(learning_rate=1e-3, weight_decay=1e-4),   # the shared default setting
    2: dict(learning_rate=3e-4, weight_decay=1e-4),   # smaller lr: transformers are known to be lr-sensitive
    3: dict(learning_rate=3e-4, weight_decay=5e-2),   # + the stronger weight decay usual for ViTs
    4: None,                                          # to be decided from trials 1-3
}


def train_vit(X, y, train_indices, val_indices, test_indices, config, device,
              trial_number, member, commit, results_dir, checkpoint_dir,
              arch_overrides=None, seed=42, label_fraction=1.0, run_id=None):
    trial = TRIALS.get(trial_number)
    if trial is None:
        raise ValueError(f"Trial {trial_number} is not defined in TRIALS yet")

    arch = dict(DEFAULT_ARCH, **(arch_overrides or {}))
    run_config = deepcopy(config)
    run_config.update(trial)
    run_config.update({
        "architecture": "vision_transformer",
        "vit": arch,
        "initialization": "random",
        "classification_head": "LayerNorm + linear 192 to 10 on the class token",
        "trial_number": trial_number,
        "labels_percent": int(round(label_fraction * 100)),
    })
    run_id = run_id or f"vit_{run_config['labels_percent']}_trial{trial_number:02d}"

    set_seed(seed)                                   # before the model is built
    train_loader, val_loader, _ = make_loaders(
        X, y, train_indices, val_indices, test_indices,
        batch_size=run_config["batch_size"], seed=seed, augment=True,
    )
    model = VisionTransformer(num_classes=run_config["num_classes"], **arch)
    print(f"{run_id}: {count_parameters(model):,} parameters, "
          f"lr {run_config['learning_rate']}, wd {run_config['weight_decay']}, arch {arch}")

    return run_experiment(
        model=model, train_loader=train_loader, val_loader=val_loader,
        config=run_config, device=device, run_id=run_id,
        model_name="vision_transformer", label_fraction=label_fraction, seed=seed,
        member=member, commit=commit, results_dir=results_dir,
        checkpoint_dir=checkpoint_dir,
    )
