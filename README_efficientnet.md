# Milestone 2 - EfficientNet Classifier

## Overview

We implemented EfficientNet-B0 as the efficient network
classifier required in Milestone 2, Task 1. The model was
trained from scratch without pretrained weights and evaluated
using the fixed dataset splits and shared classification
pipeline from Milestone 1.

## Architecture

- EfficientNet-B0 architecture.
- Random weight initialization.
- Input dimensions: 3 x 64 x 64.
- Initial convolution stride changed from 2 to 1 to preserve
  spatial information.
- MBConv blocks with depthwise convolutions and
  squeeze-and-excitation.
- Global average pooling.
- Linear classification head with 10 outputs.
- Total trainable parameters: 4,020,358.

![Architecture](results/figures/efficientnet_architecture.png)

## Dataset and Training Settings

| Setting | Value |
|---|---|
| Training images | 11,700 |
| Validation images | 1,300 |
| Test images | 500 |
| Training label fraction | 100% |
| Number of classes | 10 |
| Image size | 64 x 64 |
| Optimizer | AdamW |
| Loss | Cross-entropy |
| Batch size | 128 |
| Maximum steps | 3000 |
| Validation interval | 100 steps |
| Early stopping patience | 5 validation intervals |
| Random seed | 42 |
| Horizontal flip probability | 0.5 |
| Random crop padding | 4 |
| Pixel scaling | [0, 1] |
| Selection metric | Validation macro-F1 |

Horizontal flipping and random cropping were applied only
to the training set.

## Hyperparameter Experiments

Four trials were conducted using the same architecture,
dataset splits, random seed and training budget.

| Trial | Learning Rate | Weight Decay | VAL Accuracy (%) | VAL Macro-F1 (%) |
|---|---:|---:|---:|---:|
| 1 | 0.001 | 0.0001 | 82.08 | 81.90 |
| 2 | 0.0003 | 0.0001 | 75.38 | 75.39 |
| 3 | 0.0001 | 0.0001 | 67.85 | 67.71 |
| 4 | 0.001 | 0.001 | 81.77 | 81.78 |

Trial 1 was selected because it achieved the highest
validation macro-F1. Lower learning rates converged more
slowly within the fixed training budget. Increasing weight
decay produced competitive results but did not outperform
Trial 1.

![Training curves](results/figures/efficientnet_learning_curves.png)

![Trial comparison](results/figures/efficientnet_trial_comparison.png)

## Final Evaluation

The TEST set was evaluated after selecting the best trial
using validation macro-F1.

| Metric | Result |
|---|---:|
| Selected trial | 1 |
| Best training step | 3000 |
| VAL accuracy | 82.0769% |
| VAL macro-F1 | 81.8996% |
| VAL loss | 0.6197 |
| TEST accuracy | 79.40% |
| TEST macro-F1 | 79.1345% |
| TEST loss | 0.6993 |
| Training time | 779.18 seconds |
| Peak GPU memory | 3800.39 MB |
| Parameters | 4,020,358 |

Compared with the supervised baseline from Milestone 1,
EfficientNet improved test accuracy from 61.60% to 79.40%.
This improvement required additional parameters, GPU memory
and training time.

## Reproducibility

The implementation uses the shared classification pipeline.

- `src/models/efficientnet.py`: model architecture.
- `src/training/efficientnet_experiments.py`: training experiments.
- `src/training/reproduce_efficientnet.py`: training and evaluation CLI.
- `configs/efficientnet.json`: training configuration.
- `results/runs/`: individual experiment records.
- `results/efficientnet_trials.csv`: experiment comparison.
- `results/efficientnet_final_evaluation.json`: selected model results.
- `results/efficientnet_checkpoints.csv`: checkpoint links and SHA256 hashes.

Download the required checkpoint from the Google Drive folder
listed in the checkpoint index.

Run from the repository root:

    python -m src.training.reproduce_efficientnet --data /path/to/t15_64.npz --checkpoints /path/to/checkpoints --mode val --trial 1

To evaluate TEST, replace `--mode val` with `--mode test`.

The script verifies the checkpoint SHA256 hash before evaluation.

To reproduce a training trial, use `--mode train`, provide
`--member` and `--commit`, and specify unused output directories
using `--runs` and `--checkpoints`.

Original training code commit:
`e7ab118bd0109041575266acc8721ddb0547a61a`

## Integration with Milestone 2

The EfficientNet results should be compared with the residual
network and vision transformer using validation macro-F1.

If EfficientNet is selected as the best classifier among the
three architectures, it should be used for the subsequent
optimizer experiments and generated-image evaluation as
specified by the project requirements.

The four trained checkpoints are stored externally on Google
Drive. All trial records are retained for reproducibility.
