# Milestone 1 — ImageNet-pretrained ResNet-18 reference

**Course:** Computational Intelligence (CSE473)  
**Team:** T15 | **Semester:** Fall 2026  
**Contribution:** Full-label pretrained reference classifier, hyperparameter tuning, final evaluation and reproducible checkpoint handoff.

## 1. Objective and scope

ResNet-18 is the externally pretrained reference ceiling for the five full-label classifiers. Its role is to show the performance achievable using ImageNet initialization, not to determine the best eligible classifier among the linear probe, MLP probe, fine-tuned AE encoder and supervised baseline. This reference uses 100% of TRAIN labels only. Its ImageNet pretraining overlaps with the original training images from which the project TRAIN/VAL splits were derived, so VAL is used internally for hyperparameter selection and is **not comparable** to the other classifiers. Compare this model against the other classifiers on TEST only. The term reference ceiling describes its role, not a mathematical upper bound.

Completed: dataset/split verification, architecture and offline checkpoint tests, shared pipeline integration, four official tuning runs, selection on VAL, checkpoint verification and VAL reproduction, final TEST evaluation, inference benchmarking, CSV tables, and figures. The final selected checkpoint is Trial 3. The development notebook is not needed for the code handoff.

## 2. Dataset and preprocessing

The original team dataset was reused without modification or resplitting. RGB conversion, bicubic resize of the short side to 64, then center crop to 64×64 were performed by the team dataset builder. The NPZ contains 13,500 RGB uint8 images (`x`, shape `(13500,64,64,3)`), labels (`y`) and names. Original indices are in `data_splits/`. The data split seed is 474; the classifier seed is 42.

| Split | Images | Per class | Usage |
|---|---:|---:|---|
| TRAIN | 11,700 | 1,170 | Fine-tune all layers |
| VAL | 1,300 | 130 | Hyperparameter selection and early stopping |
| TEST | 500 | 50 | Final selected checkpoint only |

Original TRAIN/VAL are derived from the ImageNet training set; TEST comes from the official ImageNet validation set. Do not use the fixed 10% subset for this reference. Preserve the source label mapping, original split indices and shared dataset metadata. NPZ SHA-256:

```text
c07bd6f6da50e11738e0b1dbf31324ebade017fa0dab60ece389cf325bcb5abc
```

The shared loader converts HWC uint8 to CHW float32 in [0,1]. TRAIN only: horizontal flip (p=0.5), then random 64×64 crop with padding 4. VAL and TEST are unaugmented, not shuffled. All splits use ImageNet normalization (mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`). This is required for the chosen pretrained initialization and is explicitly recorded. Input resolution remains 64×64; no 224×224 resize or alternative spatial augmentation was used. Batch size is 128, workers=0, TRAIN is shuffled with a seeded generator, and the final incomplete batch is retained.

## 3. Architecture and training protocol

`src/models/resnet18.py` initializes standard torchvision ResNet-18 with `ResNet18_Weights.IMAGENET1K_V1`, replaces the original FC layer with `nn.Linear(512, 10)` and enables gradients on all parameters. The standard stem and residual stages are unchanged. The head has 5,130 parameters; total and trainable parameters are both **11,181,642**. There is no AE encoder or decoder in this model. Each trial independently starts from the pretrained backbone and a newly initialized classification head, not another trial's trained checkpoint.

| Setting | Value |
|---|---|
| Model | torchvision ResNet-18, ImageNet-1K V1 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss on ten logits |
| Batch size | 128 |
| Maximum optimizer updates | 3,000 |
| Validation frequency | Every 100 updates |
| Early stopping | 5 consecutive validation checks without strictly higher Macro-F1 |
| Selection metric | Highest VAL Macro-F1 |
| Official trials | 4 (within maximum 8) |
| Training seed | 42 |
| Scheduler | None in shared trainer |
| Device | Single NVIDIA Tesla T4 (Colab) |

All experiments use `configs/classification.json` and the shared loader, seed setup, trainer, metrics, runner and checkpoint writer. The seed controls Python, NumPy, PyTorch and CUDA. Deterministic operations are requested with `warn_only=True`; exact reproduction across releases or hardware is not guaranteed. One step is an optimizer update, not an epoch. The trainer restores the best VAL checkpoint, rather than the weights from the stopping step. Training time includes periodic validation; peak GPU memory is `torch.cuda.max_memory_allocated` divided by 2²⁰ (MiB), not total system/GPU usage.

## 4. Hyperparameter tuning and selection

A five-step development smoke test verified the pipeline before official trials; it was not eligible for selection and its weights were not reused. The four official trials each use all TRAIN images, seed 42 and the same common training settings. A smaller learning rate was investigated to preserve useful pretrained features while adapting to the ten target classes; increasing weight decay was investigated separately at LR 0.0003.

| Trial | LR | WD | VAL acc. (%) | VAL macro-F1 (%) | VAL loss | Best step | Stop step | Time (s) | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.001 | 0.0001 | 80.9231 | 81.0074 | 0.6146 | 300 | 800 | 72.0280 | 496.8066 |
| 2 | 0.0003 | 0.0001 | 86.3077 | 86.2434 | 0.5441 | 700 | 1200 | 106.4650 | 498.1816 |
| **3 (selected)** | **0.0001** | **0.0001** | **87.3846** | **87.3224** | **0.4497** | **700** | **1200** | **104.6883** | **498.1816** |
| 4 | 0.0003 | 0.001 | 86.0000 | 85.9306 | 0.5082 | 600 | 1100 | 100.7696 | 453.6001 |

- LR comparison at WD 0.0001: Trial 3 exceeded Trial 1 by 6.315 percentage points in VAL Macro-F1 and Trial 2 by 1.079 points. The smallest tested LR performed best; the results do not establish a globally optimal learning rate.
- WD comparison at LR 0.0003: increasing WD tenfold reduced Macro-F1 by 0.313 points (Trial 4 vs Trial 2), while validation loss decreased from 0.5441 to 0.5082. The pre-agreed selection criterion is Macro-F1, not loss.
- All trials early-stopped. Trial 3 peaked at update 700; the next five checks did not exceed its best F1. The checkpoint restored from step 700 was used for final evaluation.
- Only one seed was required for this reference. The small differences are descriptive, not statistically significant findings. The GPU quota temporarily blocked continuation after the first three trials; saved records/checkpoints were recovered, and Trial 4 was completed after access returned. No Kaggle migration was used. No need to repeat completed experiments.

The selection was locked in `configs/resnet18_final_selection.json` before TEST. All four checkpoint SHA-256 values were verified. Preserve original full-precision JSON and CSV values; the table above is rounded. The saved tuning table and convergence curves support the analysis.

## 5. Final evaluation and efficiency

The selected state dict was loaded into the same architecture with `pretrained=False` (no weight download), strict loading and ImageNet normalization. The dataset hash and split indices were checked, and the saved VAL metrics were reproduced before TEST. No training or tuning was performed during final evaluation. Only the selected checkpoint was evaluated on TEST.

| Metric | Result |
|---|---:|
| Internal VAL accuracy | 87.3846% |
| Internal VAL macro-F1 | 87.3224% |
| Internal VAL cross-entropy | 0.449680 |
| TEST accuracy | **85.6000% (428/500)** |
| TEST macro-F1 | **85.4905%** |
| TEST cross-entropy | 0.471423 |
| Training time | 104.6883 s |
| Peak GPU allocation | 498.1816 MiB |
| Total parameters | 11,181,642 |
| Trainable parameters | 11,181,642 |
| Inference latency (mean ± population SD) | 5.2489 ± 0.8838 ms/image |
| Training/evaluation GPU | Tesla T4 / Tesla T4 |

The TEST accuracy and Macro-F1 are respectively 1.7846 and 1.8319 percentage points below VAL. This is consistent with a validation-to-test gap; its cause cannot be established from these results alone. VAL remains non-comparable because of pretraining exposure. Macro-F1 averages class-wise F1 over all ten classes; the shared metric includes all classes with zero-division handling.

Inference benchmarking uses the shared `measure_inference` function through `evaluate_checkpoint`: first image of the first unshuffled evaluation batch, batch size 1, 20 warm-up calls, 100 timed forward passes, evaluation/inference mode and CUDA synchronization before/after each call. The sample is moved to the GPU before timing; preprocessing and transfer are excluded. Report per-image mean and population SD (variation across calls, not seed variability). Timing varies with hardware/software/system load, even on the same GPU type.

Final evaluation environment recorded: Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0. Training and evaluation source commit: `97f63d8ed4eb93a9458043461015ae3a6fd2c3f0`. The recorded final evaluation timestamp is `2026-12-05T15:01:30.161050+00:00`.

### Table 1.3 contribution

| Model | Labels | VAL acc. | VAL F1 | TEST acc. | TEST F1 | Total/trainable params | Train (s) | Peak (MiB) | Inference (ms/image) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ImageNet-pretrained ResNet-18 (reference) | 100% | N/A | N/A | 85.6000% | 85.4905% | 11,181,642 / 11,181,642 | 104.6883 | 498.1816 | 5.2489 |

Use the saved `resnet18_table_1_3.csv` for integration. Do not include this model in the three-seed/10%-labels comparison or select it as the best eligible classifier for the team confusion matrix.

## 6. Checkpoints and reproducibility

All four official state-dict checkpoints are stored outside GitHub in the [ResNet-18 checkpoints folder](https://drive.google.com/drive/folders/13pVl62HQaW8EKqnWyfx9YzSeQ3j6E6js?usp=drive_link). Confirm authorized access before submission. Each is approximately 42.73 MiB. The full hash for every checkpoint is stored in `results/resnet18_checkpoints.csv`; do not substitute abbreviated hashes shown in notebook tables.

Selected checkpoint: `resnet18_100_official_trial03.pt`.

```text
0b38a7ab214055f5c2107c615e187c45919931b167b9ba439356e8c4a2ced81c
```

### 6.1 Reproduce VAL (without training)

From the repository root, with the shared dependencies installed and the original data/checkpoints available locally:

```bash
python -m src.training.evaluate_resnet18 --split val --data /path/to/t15_64.npz --checkpoint-dir /path/to/checkpoints
```

The default run is read from the locked selection file. Expected: VAL accuracy 87.3846%, Macro-F1 87.3224%, loss approximately 0.449680. The script verifies full dataset/checkpoint hashes, original split integrity and the model architecture. It can evaluate a different official run on VAL with `--run-id`, but disallows TEST on nonselected checkpoints. Use `--device cuda` to require GPU, or `--device cpu` for accuracy verification only; CPU latency is not comparable to GPU latency.

### 6.2 Reproduce the already reported TEST results

```bash
python -m src.training.evaluate_resnet18 --split test --device cuda --data /path/to/t15_64.npz --checkpoint-dir /path/to/checkpoints
```

Expected TEST accuracy 85.6000%, Macro-F1 85.4905%, loss approximately 0.471423. This command also benchmarks inference via the existing shared helper. Exact measured latency will vary. The standalone script does not overwrite original metrics or train anything. Do not use this command to make new model selection decisions.

### 6.3 Reproduce training only if explicitly requested

`src/training/resnet18_experiments.py` defines `TRIALS` and `train_resnet18_reference(...)`. It accepts the dataset arrays, original splits, shared config, device, unique run ID, member, actual source commit, results and checkpoint directories, and `trial_number=1..4`. Use a new run ID and separate output paths for any authorized reproduction; do not overwrite official records. It downloads the original ImageNet weights when starting training. Re-running the official training experiments is not necessary for the handoff.

## 7. Repository files and handoff

All paths are relative to the existing team repository. Do not replace the team repository with an older ZIP.

| Path | Contents |
|---|---|
| `src/models/resnet18.py` | Architecture and ImageNet normalization (already committed) |
| `src/training/resnet18_experiments.py` | Official training wrapper (already committed) |
| `tests/test_resnet18.py` | Architecture and checkpoint round-trip tests (already committed) |
| `results/resnet18_predictions.md` | Pre-experiment predictions (already committed) |
| `src/training/evaluate_resnet18.py` | New standalone checkpoint evaluation entry point |
| `configs/resnet18_final_selection.json` | Locked winning configuration |
| `results/runs/resnet18_100_official_trial01.json` through `...trial04.json` | Original complete run records |
| `results/evaluation/resnet18_final_evaluation.json` | Original final VAL/TEST and benchmark record |
| `results/tables/resnet18_tuning.csv` | All four configurations |
| `results/tables/resnet18_final_results.csv` | Full final metrics |
| `results/tables/resnet18_table_1_3.csv` | Team comparison row; VAL N/A |
| `results/figures/resnet18_100_official_trial01_curves.png` through `...trial04_curves.png` | Per-trial curves |
| `results/figures/resnet18_hyperparameter_comparison.png` | Tuning comparison |
| `results/figures/resnet18_convergence_comparison.png` | VAL convergence comparison |
| `results/figures/resnet18_final_test_performance.png` | TEST performance figure |
| `results/resnet18_checkpoints.csv` | Four full checkpoint hashes and storage link |
| `README_resnet18.md` | This handoff |

Preserve the development smoke-test config, summary and history separately, labeled development and excluded from model selection; its checkpoint remains outside Git. The original code and predictions were committed before official experiments. Keep all teammate files and the original root README; add a link to this README if coordinating a shared update. Do not commit the ImageNet dataset, NPZ, checkpoint weights, extracted old repository, caches or temporary files. Keep dataset access restricted to authorized users.

## 8. What the team should do next

- Merge the ResNet row into Table 1.3 using the common units and actual values, keeping VAL N/A. Compare pretrained reference performance on TEST only.
- Merge the four checkpoint index entries into the team-wide checkpoint index, retaining the exact filenames, full hashes, storage link and selected flag. Verify access with an authorized teammate; keep the individual index for the standalone command.
- Select the best eligible full-label classifier from the four non-ResNet methods using VAL Macro-F1, and report that model's TEST confusion matrix and most confused class pair. Do not choose using TEST scores.
- Complete/integrate the required 10% three-seed comparison for the linear probe, fine-tuned encoder and supervised baseline. ResNet-18 has no 10% or three-seed requirement.
- Preserve all experimental records and code provenance. The original shared trainer/runner stores the best state dict at the end of training, not the optimizer/RNG/sampler state required for exact interrupted-run resume. If resume support is required by the overall brief, implement and test it separately; do not alter the historical experimental source or claim exact resume was already available.
- Resolve any remaining team-level brief discrepancies with the teaching staff and use the final agreed requirements. This individual handoff covers the pretrained reference, not completion of all team deliverables.

The standalone script passed a syntax check and an integration check using the shared modules, original split structure, synthetic image data and a randomly initialized synthetic checkpoint on CPU (VAL and TEST paths, including the benchmark). These checks are not real model results. Run the script against the real selected checkpoint once on VAL before marking that reproduction verified. The original notebook evaluation is already complete; reproducing it is a code handoff check, not another experiment.
