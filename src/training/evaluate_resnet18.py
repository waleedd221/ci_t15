"""Reproduce T15 ResNet-18 checkpoint metrics without training or tuning.

Run from the repository root with python -m src.training.evaluate_resnet18.
TEST is restricted to the checkpoint locked by the validation selection file.
"""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn

from src.models.resnet18 import build_resnet18, IMAGENET_NORMALIZATION
from src.training.classification_data import make_loaders
from src.training.experiment_io import calculate_sha256
from src.training.final_evaluation import evaluate_checkpoint
from src.training.metrics import evaluate
from src.training.reproducibility import set_seed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(argv=None):
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint-dir', required=True, type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--run-id', help='Default: locked winning trial; other runs allowed on VAL only.')
    parser.add_argument('--index', type=Path, default=repo / 'results/resnet18_checkpoints.csv')
    parser.add_argument('--selection', type=Path, default=repo / 'configs/resnet18_final_selection.json')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--benchmark', action='store_true', help='Also benchmark VAL. TEST always includes benchmarking.')
    args = parser.parse_args(argv)

    selection = json.loads(args.selection.read_text())
    require(selection['model'] == 'pretrained_resnet18', 'Unexpected selection model.')
    require(selection['selection_metric'] == 'val_macro_f1', 'Unexpected selection criterion.')
    require(selection['test_used_for_selection'] is False, 'Invalid TEST selection flag.')
    run_id = args.run_id or selection['run_id']
    require(args.split != 'test' or run_id == selection['run_id'],
            'TEST is restricted to the locked winning trial.')
    with args.index.open(newline='', encoding='utf-8') as f:
        matches = [r for r in csv.DictReader(f) if r['run_id'] == run_id]
    require(len(matches) == 1, 'Expected exactly one matching checkpoint index entry.')
    entry = matches[0]
    require(entry['model'] == 'pretrained_resnet18' and int(entry['labels_percent']) == 100,
            'Unexpected checkpoint model or label fraction.')
    seed = int(entry['seed'])
    require(seed == 42, 'Unexpected reference seed.')
    filename = entry['checkpoint_filename']
    require(Path(filename).name == filename, 'Checkpoint index must contain a filename, not a path.')
    checkpoint = args.checkpoint_dir / filename
    digest = calculate_sha256(checkpoint)
    require(digest == entry['checkpoint_sha256'], 'Checkpoint SHA-256 mismatch.')
    if run_id == selection['run_id']:
        require(digest == selection['checkpoint_sha256'] and filename == selection['checkpoint_filename'],
                'Checkpoint does not match locked selection.')
        require(entry['commit'] == selection['training_commit'] and seed == selection['seed'],
                'Training metadata does not match locked selection.')

    info = json.loads((repo / 'results/dataset/build_info.json').read_text())
    dataset_digest = calculate_sha256(args.data)
    require(dataset_digest == info['npz_sha256'], 'Dataset SHA-256 mismatch.')
    # The official evaluation record, when present, provides an independent hash check.
    final_path = repo / 'results/evaluation/resnet18_final_evaluation.json'
    if final_path.exists():
        saved = json.loads(final_path.read_text())
        require(dataset_digest == saved['dataset_sha256'], 'Dataset differs from final evaluation.')
        require(selection['run_id'] == saved['run_id'] and
                selection['checkpoint_sha256'] == saved['checkpoint_sha256'],
                'Selection differs from final evaluation.')

    with np.load(args.data, allow_pickle=False) as data:
        X, y = data['x'], data['y']
    require(X.shape == (13500, 64, 64, 3) and X.dtype == np.uint8,
            'Unexpected dataset image shape or dtype.')
    require(y.shape == (13500,) and np.issubdtype(y.dtype, np.integer),
            'Unexpected dataset label shape or dtype.')
    require(np.array_equal(np.unique(y), np.arange(10)), 'Expected labels 0–9.')
    splits = [np.loadtxt(repo / 'data_splits' / f'{name}_idx.txt', dtype=int).reshape(-1)
              for name in ('train', 'val', 'test')]
    for indices, size, per_class in zip(splits, (11700, 1300, 500), (1170, 130, 50)):
        require(len(indices) == size and np.all((indices >= 0) & (indices < len(y))),
                'Invalid split indices or size.')
        require(np.all(np.bincount(y[indices], minlength=10) == per_class),
                'Unexpected class counts in split.')
    require(np.array_equal(np.sort(np.concatenate(splits)), np.arange(len(y))),
            'Split overlap, duplicate or missing sample.')

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA requested but unavailable.')
    set_seed(seed)
    model = build_resnet18(num_classes=10, pretrained=False)
    require(sum(p.numel() for p in model.parameters()) == 11_181_642, 'Unexpected architecture.')
    _, val_loader, test_loader = make_loaders(X, y, *splits, batch_size=128,
                                               seed=seed, augment=False,
                                               normalization=IMAGENET_NORMALIZATION)
    loader = val_loader if args.split == 'val' else test_loader
    if args.benchmark or args.split == 'test':
        metrics = evaluate_checkpoint(model, checkpoint, loader, device)
    else:
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.to(device)
        metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, num_classes=10)

    print('\n========== EVALUATION ==========')
    print('Run:', run_id)
    print('Split:', args.split.upper())
    print('Images:', len(loader.dataset))
    print('Device:', device)
    print('GPU:', torch.cuda.get_device_name(device) if device.type == 'cuda' else 'None (CPU)')
    print('Python:', platform.python_version())
    print('PyTorch:', torch.__version__)
    print('Torchvision:', torchvision.__version__)
    print('CUDA:', torch.version.cuda)
    print('Checkpoint verified: True')
    print('Dataset verified: True')
    print(f"Accuracy: {metrics['accuracy'] * 100:.4f}%")
    print(f"Macro-F1: {metrics['macro_f1'] * 100:.4f}%")
    print(f"Loss: {metrics['loss']:.6f}")
    if 'inference_mean_ms' in metrics:
        print(f"Inference: {metrics['inference_mean_ms']:.4f} ± {metrics['inference_std_ms']:.4f} ms/image")
        print(f"Benchmark: batch {metrics['inference_batch_size']}; 20 warm-ups; {metrics['inference_repeats']} repeats")
        print('Latency is a new measurement; compare only under equivalent hardware/software conditions.')
    print('No training performed; original records unchanged.')
    return metrics


if __name__ == '__main__':
    main()
