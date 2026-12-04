# Milestone 1 — Shared Training Pipeline and Supervised Baseline

**Course:** Computational Intelligence (CSE473, as named in the project brief)  
**Team:** T15 | **Contributor:** Hana Alaa  
**Semester:** Fall 2026

This README documents my contribution to Milestone 1: the shared classification training and evaluation pipeline, the supervised baseline trained from scratch, hyperparameter selection, limited-label experiments, final evaluation and checkpoint documentation. It also describes how the remaining classifiers should use the same pipeline and what the team still needs to finish.

The original team README contains the dataset builder and autoencoder instructions and should be kept. Add a link to this file there, or merge these sections into the root README after coordinating with the team.

## 1. Objective and completed work

The project investigates whether an encoder trained to reconstruct images without labels can improve later classification, particularly when only a small fraction of the training labels is available. The supervised baseline is the control experiment: it uses exactly the same encoder architecture and classification head as the fine-tuned encoder, but starts from random weights. It learns exclusively from labelled TRAIN images.

Completed in my part:

- Reused the team's existing dataset, encoder architecture and fixed splits; no new split or subset was generated.
- Implemented the shared PyTorch Dataset/DataLoader, augmentation, configuration and seed control.
- Implemented classification metrics, step-based training, early stopping and best-checkpoint selection.
- Implemented the baseline, experiment runner, JSON logging, checkpoint saving and SHA-256 verification.
- Implemented inference benchmarking and standalone checkpoint evaluation.
- Tested the modules using synthetic inputs and checked the real image-to-model dimensions.
- Completed six official full-label tuning trials, selected the best configuration on VAL, and trained three independent 10% labelled runs.
- Evaluated the four selected checkpoints on TEST and generated the baseline confusion matrix, comparison tables and loss/label-efficiency plots (see expected output paths below).
- Indexed ten completed checkpoints, including the preliminary run, and reproduced the selected model's VAL results using the standalone script.

**Main result:** TEST Macro-F1 decreased from **61.47%** with all labels to **38.57 ± 1.69%** with 10% labels. The AE-based classifiers are needed before concluding whether pretraining improves label efficiency.

## 2. Dataset and fixed protocol

The existing `t15_64.npz` contains arrays `x`, `y` and `names`. The image array is `(13500, 64, 64, 3)` in RGB uint8 format. The classification loader converts images to CHW float32 tensors in `[0, 1]`, and labels to integer tensors suitable for cross-entropy.

| Label | WordNet ID | Class |
|---:|---|---|
| 0 | n02110806 | Basenji |
| 1 | n02110958 | Pug |
| 2 | n02120505 | Grey fox |
| 3 | n02132136 | Brown bear |
| 4 | n02177972 | Weevil |
| 5 | n02841315 | Binoculars |
| 6 | n03376595 | Folding chair |
| 7 | n03529860 | Home theater |
| 8 | n04404412 | Television |
| 9 | n07860988 | Dough |

| Split | Images | Per class | File |
|---|---:|---:|---|
| TRAIN | 11,700 | 1,170 | `data_splits/train_idx.txt` |
| VAL | 1,300 | 130 | `data_splits/val_idx.txt` |
| TEST | 500 | 50 | `data_splits/test_idx.txt` |
| TRAIN 10% | 1,170 | 117 | `data_splits/train10_idx.txt` |

TRAIN/VAL are derived from the ImageNet training set, and TEST uses the official validation images. The dataset split seed is **474**. It is separate from the classifier training seeds (42, 43, 44). The 10% subset is already stratified and fixed. Every model must use the same indices, including in Milestone 2. VAL and TEST remain unchanged in the limited-label study.

The existing dataset builder converts grayscale/CMYK images to RGB, resizes the short side to 64 pixels using bicubic interpolation and center-crops to 64 × 64. The original dataset report records 226 conversions and no exclusions. Refer to `results/dataset/` for Table 1.1 and conversion details.

### Rebuild the dataset (existing team instructions)

On Kaggle with the ImageNet Object Localization Challenge data attached:

```bash
python src/data/build_subset.py \
    --raw /kaggle/input/competitions/imagenet-object-localization-challenge \
    --out /kaggle/working/t15
```

Use authorized ImageNet access; do not commit or redistribute the dataset. Keep the generated NPZ in approved storage and the split index files in the repository. The expected NPZ SHA-256 is stored in `results/dataset/build_info.json`. Check this against the local file before running experiments. The baseline data shape and split checks passed; the final dataset hash and independent filename-to-label audit were not explicitly recorded in the handoff, so confirm them rather than assume they passed.

```python
import hashlib, json
from pathlib import Path

repo = Path.cwd()  # run from repository root
npz = Path('/path/to/t15_64.npz')
expected = json.loads((repo / 'results/dataset/build_info.json').read_text())['npz_sha256']
with npz.open('rb') as f:
    actual = hashlib.file_digest(f, 'sha256').hexdigest()
assert actual == expected, 'Dataset hash mismatch'
```

## 3. Selected AE and baseline architecture

The team has confirmed the deterministic AE with latent dimension 128, and the linear classification head. The existing AE settings table (`results/table_1_2.csv`) reports:

| AE run | Latent dimension | Denoising | VAL reconstruction MSE |
|---|---:|---|---:|
| Default | 64 | No | 0.01400 |
| Smaller | 32 | No | 0.01891 |
| **Selected** | **128** | **No** | **0.01018** |
| Denoising | 64 | Yes | 0.01425 |

The selected AE achieved the lowest reconstruction MSE. This does not guarantee the best classification features; the classification experiments test that separately. The original AE was trained without labels using reconstruction MSE. The classifier does not use the decoder.

The baseline imports `Encoder` from `src/models/autoencoder.py` and adds `nn.Linear(128, 10)`. It never loads AE weights.

```text
Input (B, 3, 64, 64)
    -> Conv2d(3, 32, 3, stride=2, padding=1) + ReLU
    -> Conv2d(32, 64, 3, stride=2, padding=1) + ReLU
    -> Conv2d(64, 128, 3, stride=2, padding=1) + ReLU
    -> Flatten (B, 8192)
    -> Linear(8192, 128)
    -> Linear(128, 10)
    -> logits (B, 10)
```

| Layer | Output (excluding batch) | Parameters |
|---|---|---:|
| Conv 1 | 32 × 32 × 32 | 896 |
| Conv 2 | 64 × 16 × 16 | 18,496 |
| Conv 3 | 128 × 8 × 8 | 73,856 |
| Flatten | 8192 | 0 |
| Encoder FC | 128 | 1,048,704 |
| Linear head | 10 | 1,290 |
| **Total** | | **1,143,242** |

All 1,143,242 parameters are trainable. There is no softmax in `forward()` because `CrossEntropyLoss` expects logits. Predictions use `argmax(dim=1)`. The fine-tuned encoder must have the same architecture and parameter count; only the initial encoder weights differ.

## 4. Shared classification settings (confirmed by the team)

These settings are stored in `configs/classification.json`. The trainer currently implements AdamW and cross-entropy directly. The augmentation settings in the loader are fixed to the values below; changing only the JSON augmentation metadata does not change the transform implementation.

| Parameter | Setting | Reason |
|---|---|---|
| Framework / hardware | PyTorch / Google Colab NVIDIA Tesla T4 | Common GPU environment |
| Image size | 64 × 64 RGB | Existing dataset and encoder input |
| Pixel scaling | uint8 → float32 / 255 | Matches AE input range |
| Batch size | 128 | Common batch size and reasonable GPU usage |
| Optimizer | AdamW | Adaptive updates and decoupled weight decay |
| Initial LR | 0.001 | Starting point for full-label tuning |
| Initial weight decay | 0.0001 | Regularization starting point |
| Loss | CrossEntropyLoss | Ten-class classification |
| Maximum optimizer steps | 3,000 | Same update budget, not same number of epochs |
| Validation interval | 100 steps | Consistent monitoring |
| Early stopping patience | 5 validation checks | Stop after five checks without strict VAL Macro-F1 improvement |
| Selection metric | VAL Macro-F1 | All classes weighted equally |
| Training seeds | 42 (100%); 42, 43, 44 (10%) | Reproducibility and variability |
| TRAIN augmentation | Horizontal flip p=0.5; random crop 64 with padding 4 (zero fill) | Mild spatial variation |
| VAL/TEST augmentation | None | Deterministic evaluation |
| DataLoader | TRAIN shuffled, VAL/TEST not shuffled; workers=0; last batch retained | Consistent input order and seed control |
| Maximum tuning trials | 8 per model, all at 100% labels | Project restriction |
| LR scheduler | None in the current baseline implementation | Constant LR within each run |

For the baseline, tuning selected LR **0.001** and WD **0.0001**. Other classifiers can tune their own hyperparameters within the project budget; they must use the agreed step limit, validation/early-stopping rule and identical augmentation for image-trained models. Once selected on full-label VAL, reuse each model's settings unchanged at 10%. Do not retune on the 10% subset or on TEST.

One step = one optimizer update. There are 92 batches per full-label epoch and 10 per limited-label epoch at batch size 128. Therefore the same 3,000-step maximum corresponds to about 32.6 versus 300 epochs. Early stopping can end both earlier. The repeated exposure to the small dataset is one reason for the strong overfitting observed at 10% labels.

Seed control covers Python, NumPy, PyTorch and CUDA; the TRAIN loader uses a seeded generator. The existing deterministic settings use `warn_only=True`, so exact results across different software/hardware are not guaranteed. Seed 42 reproduced the preliminary training trajectory at the displayed precision in the official run.

## 5. File structure and responsibilities

All paths below are relative to the team repository root unless otherwise stated. Existing team files remain in place.

```text
configs/
    classification.json          # shared settings
src/
    data/build_subset.py         # existing team dataset builder
    models/
        autoencoder.py           # existing AE and Encoder
        baseline.py              # randomly initialized classifier
    training/
        __init__.py
        classification_data.py   # T15Dataset, make_loaders
        reproducibility.py       # set_seed
        metrics.py               # classification_metrics, evaluate
        trainer.py               # train_model: training, VAL, early stopping
        experiment_io.py         # run records, checkpoint save, SHA-256
        runner.py                # run_experiment: train + log + save
        benchmark.py             # measure_inference
        baseline_experiments.py  # train_baseline: baseline-specific wrapper
        final_evaluation.py      # evaluate_checkpoint
        evaluate_baseline.py     # standalone VAL/TEST checkpoint evaluation
results/
    dataset/                    # existing dataset documentation
    runs/                       # individual experiment JSON records
    tables/                     # baseline CSV results
    figures/                    # baseline figures and existing team plots
    baseline_checkpoints.csv    # my checkpoint index, to merge into team index
    predictions.md              # existing shared team predictions file
    table_1_2.csv               # existing AE settings table
baseline_predictions.md         # my predictions and chronology note
README_baseline.md               # this handoff
```

The development notebook is not needed to import these modules. Keep existing team notebooks and tests. The team repository still needs to meet the project brief's overall directory/report requirements. A standalone final baseline notebook is not part of this individual handoff.

### Training loop

Each iteration fetches a TRAIN batch, computes logits and cross-entropy, clears gradients, backpropagates and updates trainable weights using AdamW. Every 100 steps, the model enters evaluation mode and VAL metrics are calculated without gradients. Strictly better VAL Macro-F1 resets patience and saves a copy of the best model in memory. After stopping, the trainer restores the best weights and the runner saves them to Drive, not the last training step's weights.

`metrics.py` reports top-1 accuracy and macro-F1 across all ten classes. Macro-F1 is the mean of class-wise F1 scores (harmonic mean of precision and recall). Cross-entropy is minimized during training; VAL Macro-F1 is maximized for model selection. Accuracy and F1 in the JSON are fractions, not percentages.

## 6. Full-label hyperparameter tuning

All six official runs used 11,700 labelled images, seed 42, identical architecture, augmentation and maximum steps. No TEST data was used to choose a configuration.

| Trial | LR | WD | VAL accuracy (%) | VAL Macro-F1 (%) | Best step | Stop step | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 (selected)** | **0.001** | **0.0001** | **66.6923** | **66.6164** | 2100 | 2600 | 107.4805 |
| 2 | 0.0003 | 0.0001 | 62.0000 | 61.8735 | 3000 | 3000 | 127.3065 |
| 3 | 0.003 | 0.0001 | 63.6154 | 63.5808 | 1500 | 2000 | 80.7113 |
| 4 | 0.001 | 0.001 | 66.6154 | 66.2011 | 3000 | 3000 | 122.2537 |
| 5 | 0.0003 | 0.001 | 60.3846 | 60.1602 | 1900 | 2400 | 96.5959 |
| 6 | 0.003 | 0.001 | 63.6154 | 63.3323 | 1500 | 2000 | 80.1009 |

The moderate LR of 0.001 achieved the best VAL Macro-F1 within the agreed budget. The smallest LR learned more slowly; the largest LR plateaued earlier. Lower weight decay performed better for the tested seed at each LR. Trial 1 is selected by the pre-agreed criterion; its advantage over trial 4 is only 0.42 percentage points, not proof of a statistically reliable difference.

A preliminary development run used the same hyperparameters as Trial 1 and reproduced the same metrics. It is retained under `baseline_100_trial01.json` with commit `development`, excluded from the official six-trial table, and counted conservatively toward the limit. Total full-label attempts = 7, including development. The official training commit recorded in the results is `89d8cda346803871c67da9901035fb6ef90109c0`. Do not rewrite this history when adding later utilities.

Selected checkpoint: `baseline_100_official_trial01.pt`. It reached 66.6164% VAL Macro-F1 at step 2100 and stopped at 2600 after five checks without improvement. We keep the best checkpoint without retraining it.

## 7. Limited-label study and final results

Each run starts from fresh random weights and uses exactly the same `train10_idx.txt` indices. The selected full-label settings are reused without tuning. Neither the 100% baseline nor the pretrained AE weights are loaded.

| Labels | Seed | VAL acc. (%) | VAL F1 (%) | TEST acc. (%) | TEST F1 (%) | Best step | Stop step | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 42 | 66.6923 | 66.6164 | 61.60 | 61.4658 | 2100 | 2600 | 107.4805 |
| 10% | 42 | 44.0000 | 43.7274 | 39.60 | 39.0020 | 500 | 1000 | 37.7780 |
| 10% | 43 | 42.3077 | 42.5100 | 40.00 | 39.9992 | 1000 | 1500 | 57.4071 |
| 10% | 44 | 40.6154 | 40.8042 | 37.00 | 36.6982 | 700 | 1200 | 45.5251 |

### Baseline entries for Tables 1.3 and 1.4

| Metric | 100% labels (seed 42) | 10% labels (mean ± sample SD, n=3) |
|---|---:|---:|
| VAL accuracy (%) | 66.69 | 42.31 ± 1.69 |
| VAL Macro-F1 (%) | 66.62 | 42.35 ± 1.47 |
| TEST accuracy (%) | 61.60 | 38.87 ± 1.63 |
| TEST Macro-F1 (%) | 61.47 | 38.57 ± 1.69 |
| Training time (s) | 107.48 | 46.90 ± 9.89 |
| Peak GPU allocated memory (MiB) | 116.40 | 94.09 ± 0.00 |
| Inference time (ms/image) | 0.9780 | 0.9746 ± 0.3501 |
| Total / trainable parameters | 1,143,242 / 1,143,242 | Same |

The 100% results are single-seed values; no full-label SD was measured. Limited-label SD uses `ddof=1`. GPU memory is measured with `max_memory_allocated / 1024**2`; the original CSV header says MB, but the units are MiB. Other live GPU tensors may contribute to the first full-label run's peak; later trials cleared old models. The lower limited-label measurement should not be taken as evidence of lower model capacity. Training time includes validation within the training loop. Inference is GPU-synchronized model execution only (batch size 1, 20 warm-up calls, 100 timed calls; excludes preprocessing and transfer). Runtime noise affects latency. Use the same timing protocol and explicitly report encoder feature extraction cost for frozen probes; do not compare head-only timings against end-to-end image models as if equivalent.

### Discussion

- Removing 90% of TRAIN labels reduces VAL Macro-F1 by 24.27 percentage points and TEST Macro-F1 by 22.90 points. TEST accuracy falls by 22.73 points.
- All three limited-label runs show overfitting: VAL loss is lowest at step 200, then rises overall while training loss decreases. The network has 1.14M trainable parameters and only 117 labelled images per class. This is consistent with limited generalization rather than a failed training loop.
- Best Macro-F1 checkpoints can occur after minimum VAL loss because cross-entropy also measures confidence. The early-stopping rule was intentionally based on F1 rather than loss.
- The 100% model predicts 308 of the 500 TEST images correctly. Its strongest classes by recall are Weevil (44/50, 88%) and Brown bear (39/50, 78%). Television is weakest (21/50, 42%). Television is confused with Home theater 12 times and the reverse occurs 9 times; this is the largest combined off-diagonal pair (21 errors). Similar appearances may explain this, but image-level inspection is needed to establish the reason.
- The baseline results establish a reference for pretraining; they do not yet prove that the AE helps. Compare with the actual fine-tuned and frozen-probe results using the identical splits. For the three-seed comparisons, apply the slides' rule: only call a model better when the gap exceeds the larger of the two SDs; this is a practical rule, not a formal significance test.
- TEST has already been evaluated for these four final checkpoints. Do not tune, select models, change architecture or repeat trials based on these TEST scores.

## 8. Reproduce the work without the development notebook

Run from the repository root using Python/PyTorch. Dependencies used by the baseline are `torch`, `torchvision`, `numpy`, `scikit-learn`, `pandas` and `matplotlib`. Colab with a T4 GPU is recommended. Install compatible PyTorch/torchvision versions for your hardware and record the versions used. The original environment displayed PyTorch 2.14.1+cu130; other package versions were not captured in this handoff.

Example Google Drive layout (adjust paths to your own authorized dataset/checkpoint locations):

```text
CI_T15/
    ci_t15-main/     # repository
    t15_64.npz      # dataset (never commit)
    checkpoints/    # trained weights (never commit)
```

### 8.1 Evaluate an existing checkpoint (no training)

The baseline weights are stored in the [baseline checkpoint folder](https://drive.google.com/drive/folders/1BRhbLdtYJ7MR521-dUN5xEeNcAMkQg92?usp=drive_link). Request authorized viewer access if needed. Download or make the checkpoint directory available locally. `results/baseline_checkpoints.csv` contains the file names, folder link, full SHA-256 hashes, seeds and original commit IDs for all ten runs. The folder link does not guarantee access; confirm sharing with the team and teaching staff.

```bash
python -m src.training.evaluate_baseline \
    --run-id baseline_100_official_trial01 \
    --split val \
    --data /path/to/t15_64.npz \
    --checkpoint-dir /path/to/checkpoints \
    --index results/baseline_checkpoints.csv
```

Verified output from Colab:

```text
========== EVALUATION ==========
Run: baseline_100_official_trial01
Split: VAL
Images: 1300
Device: cuda
Checkpoint verified: True
Accuracy: 66.6923%
Macro-F1: 66.6164%
Loss: 1.0252
```

The script also accepts `--split test` and any baseline run ID in the index. For example, `baseline_10_seed42` loads that independent limited-label classifier. Use TEST only for final reporting or reproducing already reported results, not for development.

### 8.2 Reproduce the tuning table directly from the JSON records

This code does not train models and does not touch TEST. Run it from the repository root:

```python
import json
from pathlib import Path
import pandas as pd

rows = []
for trial in range(1, 7):
    run_id = f'baseline_100_official_trial{trial:02d}'
    r = json.loads(Path(f'results/runs/{run_id}.json').read_text())
    assert r['status'] == 'completed'
    rows.append({
        'Trial': trial,
        'Learning Rate': r['config']['learning_rate'],
        'Weight Decay': r['config']['weight_decay'],
        'VAL Accuracy (%)': 100 * r['best_val_metrics']['accuracy'],
        'VAL Macro-F1 (%)': 100 * r['best_val_metrics']['macro_f1'],
        'Best Step': r['best_step'],
        'Actual Steps': r['actual_steps'],
        'Training Time (s)': r['training_time_seconds'],
        'GPU Memory (MB)': r['peak_gpu_memory_mb'],
    })
table = pd.DataFrame(rows).sort_values('VAL Macro-F1 (%)', ascending=False)
print(table.to_string(index=False))
```

The winning trial must be Trial 1. Use the actual JSON values for calculations, not rounded README numbers.

### 8.3 Reproduce a training run, if requested

This is an optional reproduction example; **the required baseline experiments are already completed**. Do not run new official trials or overwrite existing records. If a reproduction is requested, use a separate run ID and keep the original records. Obtain the actual current commit hash first, and use code that matches that commit. The example below works in a Colab code cell or Python session started from the repo root after mounting Drive if needed.

```python
from pathlib import Path
import json
import numpy as np
import torch
from src.training.baseline_experiments import train_baseline

root = Path('/content/drive/MyDrive/CI_T15')  # adjust as needed
with np.load(root / 't15_64.npz') as data:
    X, y = data['x'], data['y']
train = np.loadtxt('data_splits/train_idx.txt', dtype=int)
val = np.loadtxt('data_splits/val_idx.txt', dtype=int)
test = np.loadtxt('data_splits/test_idx.txt', dtype=int)
train10 = np.loadtxt('data_splits/train10_idx.txt', dtype=int)
config = json.loads(Path('configs/classification.json').read_text())
config.update(learning_rate=0.001, weight_decay=0.0001)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Use only for a requested reproduction, with unique ID and valid commit.
model, record = train_baseline(
    X=X, y=y,
    train_indices=train, val_indices=val, test_indices=test,
    config=config, device=device,
    run_id='baseline_reproduction_unique_id',
    seed=42, label_fraction=1.0,
    member='YOUR_NAME', commit='ACTUAL_CODE_COMMIT_HASH',
    checkpoint_dir=root / 'checkpoints',
)
```

For a 10% reproduction, pass `train10` instead of `train`, set `label_fraction=0.1` and use the required seed and a different unique run ID. The `test_indices` argument is accepted by the loader wrapper but TEST is not consumed by training. Each call creates a fresh model. Do not load the 100% checkpoint into a 10% baseline.

## 9. Instructions for the remaining classifier owners

The team should reuse the shared modules instead of writing different training loops. The actual progress of teammates' newer files is not known from this handoff; the following checklist covers required work that must be completed or verified.

### A. Frozen encoder: Linear probe and MLP probe

- Load the selected 128-dimensional AE encoder weights. Freeze all encoder parameters and set it to evaluation mode. Use unaugmented `[0,1]` images and `torch.no_grad()` for feature extraction.
- Extract each required split's features once, keeping the labels and original sample indices aligned. Use cached `(N, 128)` features for the probes; do not apply image augmentation to feature tensors. Keep TEST features/evaluation separate until model choices are frozen.
- Linear probe: `nn.Linear(128, 10)` (1,290 trainable head parameters).
- MLP probe: one hidden layer with a nonlinear activation and ten logits. Choose and document the hidden dimension during full-label tuning; it is not specified by the baseline implementation. Count parameters for the head and the entire deployed encoder + head separately.
- Train both at 100% labels; train only the linear probe at 10% with seeds 42, 43, 44 using the same fixed subset. Reuse the linear probe's best full-label settings.
- Wrap cached features and labels in `TensorDataset` / `DataLoader` and pass them to `run_experiment`. Report feature-extraction time separately and report end-to-end inference latency (encoder plus head), not only the head latency.

### B. Fine-tuned AE encoder

- Use the same `BaselineClassifier(latent_dim=128, num_classes=10)` structure, or an exactly equivalent model. Initialize its encoder from the selected AE, with a newly initialized linear head.
- Train the entire encoder and head; verify 1,143,242 total and trainable parameters. No decoder in the classifier.
- Train at 100% labels, selecting hyperparameters on VAL only. Run the three 10% seeds with the same fixed subset and the selected settings. Reload the original pretrained encoder and initialize a new head for each run. Do not fine-tune the full-label classifier again at 10%.
- Use the same image augmentation, step limit, validation interval and early stopping as the baseline. Compare its results against the baseline to isolate the benefit of starting from AE weights.

Example integration with the existing code (AE path must be set to the selected checkpoint, and checkpoint keys inspected before loading):

```python
from src.models.baseline import BaselineClassifier
from src.training.classification_data import make_loaders
from src.training.reproducibility import set_seed
from src.training.runner import run_experiment

seed = 42
set_seed(seed)
model = BaselineClassifier(latent_dim=128, num_classes=10)
# Load only the selected AE's encoder state into model.encoder here.
# The head must remain newly initialized. Inspect the AE checkpoint format.
assert all(p.requires_grad for p in model.parameters())

train_loader, val_loader, _ = make_loaders(
    X, y, train, val, test, batch_size=128, seed=seed, augment=True
)
# After loading the AE encoder and defining a valid unique run ID,
# call run_experiment(model, train_loader, val_loader, config, device, ...)
# with label_fraction, member, commit, results_dir and checkpoint_dir.
```

`run_experiment()` accepts any compatible PyTorch model returning ten logits and loaders yielding `(inputs, labels)`. Its `config` controls the LR, WD, validation interval and step budget. It logs a record before training, then saves the best model and final record on completion. Set the seed **before** creating the model and loaders, not after.

### C. ImageNet-pretrained ResNet-18 reference

- Use a ResNet-18 with ImageNet-1k pretrained weights, replace its final FC with ten outputs and fine-tune on full TRAIN. The reference is the only classifier in this study allowed to use external ImageNet-pretrained weights.
- State the actual input resolution and preprocessing. Use the pretrained model's appropriate normalization; `make_loaders(..., normalization=(mean, std))` supports this. If a different input size is necessary, implement/document the resize without silently changing the shared spatial augmentation protocol. Use the common step/validation budget and record all hyperparameter trials.
- Train with 100% labels only. Its pretraining already saw the ImageNet TRAIN/VAL source images, so its VAL performance is optimistic. Compare with the other classifiers on TEST only; do not include it when selecting the best eligible classifier.
- Record the full architecture, parameter count, training time, peak memory and inference latency under the same timing conventions.

### D. Dataset/AE and latent analysis owner

- Verify the shared dataset hash, class mapping, split sizes, per-class counts and no split overlap. Resolve any ambiguous image annotations using source records, not TEST performance. Preserve the dataset builder, conversion log, split files and Table 1.1.
- Keep the selected AE checkpoint and mark latent 128 explicitly in Table 1.2. Confirm all AE training records have valid metadata and cloud hashes. Preserve the original metadata where missing; do not invent historical commit hashes.
- Complete/verify the latent projection on VAL (t-SNE or UMAP colored by class), dimension traversals through the decoder, and cross-class interpolations. Discuss class overlap with examples. Include reconstruction loss curves and original/reconstructed VAL images for all classes.
- The team is currently following the dedicated AE slides (four deterministic AE runs). The general project PDF describes a VAE and six runs with KL-related measurements. These are different requirements; confirm the applicable version with the teaching staff and document the answer. Do not label a deterministic AE as a VAE or invent KL results.

### Required experiment matrix

| Classifier | 100% labels | 10% labels (42, 43, 44) | Encoder starts from | Encoder trainable |
|---|---|---|---|---|
| Linear probe | Required | Required | Selected AE | No |
| MLP probe | Required | Not required | Selected AE | No |
| Fine-tuned encoder | Required | Required | Selected AE | Yes |
| Supervised baseline | **Completed** | **Completed** | Random | Yes |
| ResNet-18 reference | Required | Not required | ImageNet-1k | Yes |

The AE pretraining itself always uses every TRAIN image, without labels. All three limited-label methods use the same 1,170 labelled samples. Seeds change the initial weights, shuffle and augmentation randomness, not the fixed subset. Report mean and sample SD for both VAL and TEST at 10%.

## 10. Results files and final upload checklist

The following baseline files should be present before the final commit. Run records and figures already generated during the experiments should be preserved; if a final summary plot was not saved, generate it from the existing JSON/CSV, not by retraining. Do not upload fabricated or missing results.

| Path | Contents |
|---|---|
| `results/runs/baseline_100_trial01.json` | Preliminary run, original `development` metadata |
| `results/runs/baseline_100_official_trial01.json` through `...trial06.json` | Six official tuning records |
| `results/runs/baseline_10_seed42.json`, `...43.json`, `...44.json` | Three limited-label records |
| `results/tables/baseline_tuning.csv` | Full-label trial comparison |
| `results/tables/baseline_10_seeds.csv` | Limited-label VAL scores and costs |
| `results/tables/baseline_final_results.csv` | Final per-run VAL/TEST and efficiency metrics |
| `results/tables/baseline_summary.csv` | Full-label value vs limited-label mean and SD |
| `results/figures/baseline_tuning.png` | Hyperparameter grid comparison |
| `results/figures/baseline_label_efficiency_val.png` | VAL F1 at 100% vs 10% |
| `results/figures/baseline_label_efficiency_test.png` | TEST F1 at 100% vs 10% |
| `results/figures/baseline_all_loss_curves.png` | Selected full-label and three limited-label loss curves |
| `results/figures/baseline_confusion_matrix.png` | Selected baseline TEST confusion matrix |
| `results/figures/baseline_100_trial01_curves.png` | Optional preliminary training curves |
| `results/baseline_checkpoints.csv` | Ten verified checkpoint filenames, links and SHA-256 hashes |
| `src/training/evaluate_baseline.py` | Standalone evaluation script; verified on VAL |
| `README_baseline.md` | This document |

The initial code and predictions were committed before the official experiments. Add the new evaluation script, run records, tables, figures, checkpoint index and this README to the existing private repository, preserving their paths. Do not overwrite teammates' files or upload the full old ZIP on top of newer work. The raw dataset, `.pt` weights, cache directories and temporary files stay out of Git. The baseline development notebook is not necessary for this handoff.

### Team-wide submission tasks

- [ ] Merge the individual checkpoint indexes into `results/checkpoints.csv`, retaining model type, run ID, file link/name and full SHA-256. Verify each referenced file and sharing access. Preserve `baseline_checkpoints.csv` if the baseline evaluation script still uses it.
- [ ] Provide a team-wide checkpoint evaluation entry point or documented model-specific commands. The baseline command is tested; other model types need support too.
- [ ] Generate Tables 1.1 (dataset), 1.2 (AE settings), 1.3 (all five classifiers) and 1.4 (three label-efficiency methods) from stored records. For the pretrained reference, mark VAL as non-comparable and compare on TEST only. Record total/trainable parameters, training/inference time and peak GPU memory.
- [ ] Select the best eligible full-label classifier by VAL Macro-F1, excluding ResNet-18, and include its TEST confusion matrix and most confused class pair in the report. The baseline matrix is available but may not be the team's final selected matrix.
- [ ] Preserve all training records, including failures and abandoned attempts. No hidden trials. The maximum is eight full-label tuning trials per model; 10% repeats are separate. The baseline has seven full-label attempts counting development, and no additional tuning is needed.
- [ ] Add periodic resumable checkpoints to the training pipeline. **Current limitation:** `trainer.py` and `runner.py` save the best weights at the end and log errors, but do not save or restore optimizer state, step/epoch, sampler/RNG state, early-stopping state or cumulative runtime. A hard runtime stop may leave a `running` record. The general brief requires resume support. Implement and test this separately with synthetic data; keep the completed experimental code version and original run records intact. If adding a scheduler later, also preserve its state. This is not a claim that resume is already implemented.
- [ ] Add repeatable automated tests under `tests/` for the shared loader, metrics, runner, baseline dimensions and checkpoint reload. Interactive smoke tests passed, but a committed automated test suite for the baseline has not been established in this handoff.
- [ ] Merge the baseline hypotheses into `results/predictions.md` without replacing the existing AE predictions. Include contributor name and honest chronology: the initial development run preceded the saved predictions file; the official main study followed the recorded code/prediction commit. Record remaining predictions before starting new studies.
- [ ] Assemble the team report PDF under `report/` with summary, data/splits, methods, architecture diagrams, protocol, all results and interpretations, discussion, contribution report and AI-tool disclosure. Include Git-generated contribution table and weekly commit chart, with the command/script used to generate them.
- [ ] Disclose that ChatGPT assisted with code drafting, explanations, debugging and README preparation; verify the exact disclosure against the team's actual use and include it in the report.
- [ ] Each member commits their own work from their own GitHub account. Keep the repository private, preserve authorship and history, avoid force-push or squash/rebase merges under the project's rules. Coordinate the final `m1-final` tag once the entire team is ready.

## 11. References and scope

- `Milestone 1 Slides - Autoencoder.pdf`, especially slides 31–46 (classifiers, shared protocol, seed comparisons, tables and figures).
- `CSE474s - Project Description - Fall 26.pdf` (dataset rules, experimental constraints, reproducibility, checkpointing and submission requirements).
- `Team T15 - Assignment Card.pdf` and the team's original README, `src/models/autoencoder.py`, `results/dataset/build_info.json`, `results/table_1_2.csv`.
- Baseline experiment JSON records, final evaluation tables and figures generated in Colab.

The numerical baseline results in this README are from the completed experiments; teammate classifier scores have intentionally not been invented. Verify current repository contents and cloud access before submission.
