# Milestone 2 — Image generation and adversarial fine-tuning (Tasks 3–4)

## Merge into the team repository

Extract this archive and merge the contents into the root of the existing CI_T15 repository, preserving all teammate files. This package does not replace the main README, existing predictions, model implementations or classifier training results. The existing `src/models/vae.py`, `src/models/autoencoder.py` and `data_splits/` are required. Add the contents of `results/generation/predictions_generation.md` to the team's existing `results/predictions.md` without removing earlier predictions. The original results and figures are included; no weights or dataset are included.

- `src/generation/`: standalone module entry points for evaluation, adversarial fine-tuning and checkpoint indexing.
- `results/runs/`: original completed and incomplete GAN/decoder trial records and histories.
- `results/tables/`: original CSV exports, per-sample agreement predictions and full-precision final comparison.
- `results/generation/`: fitted Gaussian parameters, full-TRAIN latent codes, saved agreement metadata, and the original prediction text.
- `results/figures/generation/`: original generation grids, visual comparisons, training curves, nearest-neighbor pairs and agreement figures.

## Setup in Colab

Mount Drive and change directory to the latest repository root before running the commands below. Install dependencies in the environment if absent: `numpy pandas matplotlib scikit-learn torch torchvision torchmetrics[image] torch-fidelity`. Use matching PyTorch/torchvision versions and record package versions from the runtime. CUDA is recommended for FID and training. The Inception network used by TorchMetrics is for evaluation only, not for any loss or classifier training.

Example paths from the experiments:

```bash
SHARED="/content/drive/MyDrive/ci_t15"
WORK="/content/drive/MyDrive/CI_T15/Milestone2"
DATA="$SHARED/Dataset (1)/t15_64.npz"
ORIGINAL="$SHARED/vae_runs/vae_default_final.pt"
CKPT="$WORK/checkpoints"
CLASSIFIER="$CKPT/Copy of opt_sgd_nesterov_lr0p01_s42_best.pt"
```

In Colab, shell variables must be defined in the same `%%bash` cell as the command, or use absolute paths. Change the classifier path if the file has been renamed. The SHA-256 is checked on loading. The data split files must be the official train/val/test index files.

### Reproduce evaluation without retraining

Run from the team repository root, using a **new output directory**:

```bash
python -m src.generation.reproduce \
  --data "$DATA" --splits data_splits --original "$ORIGINAL" \
  --checkpoints "$CKPT" --classifier "$CLASSIFIER" \
  --stats results/generation --out "$WORK/reproduced_generation" --fid
```

Omit `--fid` for faster agreement, reconstruction, generation grids and nearest-neighbor checks. The archived Gaussian fits are used by default. Use `--refit` to fit all 11,700 TRAIN encodings again. The reduced-D-LR Gaussian archive was recreated later on the saved final checkpoint; numerical differences across environments or refits are possible. All outputs go to a fresh directory. The evaluation script compares the same 500 samples per class and keeps the classifier fixed. Its restored reconstruction figure uses the first VAL example per class; the original figures and original CSV evidence remain unchanged.

### Repeat training only if requested

Each of the following settings starts from the same original VAE with a fresh discriminator. Run the module with a different output directory for each run:

```bash
python -m src.generation.train_vaegan \
  --data "$DATA" --splits data_splits --original "$ORIGINAL" \
  --lambda-adv 20 --lr-d 0.0001 \
  --commit "$(git rev-parse HEAD)" --out "$WORK/retrain_lambda20"
```

Other settings: `--lambda-adv 5 --lr-d 0.0001` and `--lambda-adv 20 --lr-d 0.00001`. Original runs used 20 epochs, seed 42, batch size 128, Adam with betas (0.5, 0.999), generator LR 0.0001, beta 1.0, and no augmentation. The discriminator has 694,241 parameters; VAE has 3,340,547. Training scripts replicate the archived batch algorithm with spectral normalization, BCE-with-logits, and separate alternating generator/discriminator updates. The generated script is a reconstruction from the recorded notebook code, not a replacement for the historical source commit. Exact retraining results may differ across software/GPU versions. The CPU-only authoring environment could not execute the PyTorch modules; syntax was checked.

### Checkpoint index (complete before submitting)

Use the actual shared Drive folder links, verify access for the assessors, and calculate hashes from the real files in Colab:

```bash
python -m src.generation.checkpoint_index \
  --original "$ORIGINAL" --original-url "PASTE_ACTUAL_VAE_FOLDER_URL" \
  --checkpoints "$CKPT" --checkpoint-url "PASTE_ACTUAL_GAN_FOLDER_URL" \
  --out results/generation_checkpoint_index.csv
```

The script includes the original VAE, GAN final/state/resume weights, and agreement classifier. The existing classifier SHA is verified in the archived evaluation JSON; other checkpoint hashes and original Git commits cannot be recovered from the results ZIP. Do not invent historical commits or hashes. Add the verified original commit information to the team run index where available.

## Results

All FID values use TorchMetrics 2048-dimensional Inception features, 5,000 generated samples per method, 11,700 real TRAIN samples, 8-bit RGB and seed 43; lower is better. Small-sample FID may be biased and is interpreted comparatively. Agreement uses the validated seed-42 SGD Nesterov ResNet18 (VAL accuracy 84.2308%, Macro-F1 84.1542%), not the seed-44 checkpoint which was unavailable. This is a deviation from the project instruction to use the highest validation seed. The classifier is tested on quantized generated images, not used for GAN training.

| Generator | Standard FID | Fitted FID | Class FID | Agreement (%) | VAL pixel MSE | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Original VAE | 230.98 | 245.93 | 247.22 | 17.00 | 0.013109 | 31.80 |
| VAE-GAN lambda 20 | 263.03 | 278.60 | 275.55 | 18.14 | 0.013456 | 155.53 |
| VAE-GAN lambda 5 | 285.96 | 299.55 | 295.73 | 18.90 | 0.013086 | 151.46 |
| VAE-GAN reduced D LR | 273.32 | 301.40 | 298.84 | 17.18 | 0.013119 | 146.23 |

Times for GANs are additional fine-tuning times, excluding original VAE training. Select the original VAE for Task 5 because it achieved the lowest FID. Lambda 5 yielded the highest classifier agreement, but the gain was only 1.90 percentage points; it did not improve FID. Class agreement was weak and highly uneven. Task 5 must fit new class Gaussians using ONLY the labeled 10% training subset (diagonal or shrinkage covariance); do not reuse these full-TRAIN labeled class fits or their labels. The VAE itself was trained without labels on TRAIN.

## Historical record notes

The ZIP includes the original status fields. The lambda-5 record ending 022631 and the experimental resize decoder record ending 200807 were left marked "running" without completed histories. The separate lambda-5 record ending 022633 is the completed trial. No performance claims are made for the incomplete records; retain them and annotate their actual interruption reasons if known. The reduced-D-LR FID table in the export has full precision; the separate full-precision final CSV uses it instead of rounding to two decimals. The original exported final table is untouched. The original VAE training time (31.8 s) is sourced from the team's `results/vae/vae_default.json`, not from a new run.

No GitHub upload is performed by this package. Commit the merged files with their actual author, and maintain the team-wide contribution history. Task 5 and the final team report/tag are separate.
