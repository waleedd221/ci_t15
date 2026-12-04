"""ResNet-18 full-label experiments using the shared T15 pipeline."""
from copy import deepcopy
from src.models.resnet18 import build_resnet18, IMAGENET_NORMALIZATION
from src.training.classification_data import make_loaders
from src.training.reproducibility import set_seed
from src.training.runner import run_experiment

TRIALS = (
    (0.001, 0.0001),
    (0.0003, 0.0001),
    (0.0001, 0.0001),
    (0.0003, 0.001),
)


def train_resnet18_reference(X, y, train_indices, val_indices, test_indices,
                             config, device, run_id, member, commit,
                             results_dir, checkpoint_dir, trial_number=1):
    if not 1 <= trial_number <= len(TRIALS):
        raise ValueError('Invalid trial number')
    run_config = deepcopy(config)
    lr, wd = TRIALS[trial_number - 1]
    run_config.update({
        'learning_rate': lr, 'weight_decay': wd,
        'architecture': 'resnet18', 'initialization': 'ImageNet-1k',
        'pretrained_weights': 'IMAGENET1K_V1', 'fine_tuning': 'all_layers',
        'classification_head': 'linear_512_to_10', 'num_workers': 0,
        'normalization': {'mean': list(IMAGENET_NORMALIZATION[0]),
                          'std': list(IMAGENET_NORMALIZATION[1])},
        'labels_percent': 100, 'trial_number': trial_number,
    })
    seed = 42
    set_seed(seed)
    train_loader, val_loader, _ = make_loaders(
        X, y, train_indices, val_indices, test_indices,
        batch_size=run_config['batch_size'], seed=seed, augment=True,
        normalization=IMAGENET_NORMALIZATION,
    )
    model = build_resnet18(num_classes=run_config['num_classes'])
    return run_experiment(
        model=model, train_loader=train_loader, val_loader=val_loader,
        config=run_config, device=device, run_id=run_id,
        model_name='pretrained_resnet18', label_fraction=1.0, seed=seed,
        member=member, commit=commit, results_dir=results_dir,
        checkpoint_dir=checkpoint_dir,
    )
