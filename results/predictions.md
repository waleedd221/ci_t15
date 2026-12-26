## Autoencoder runs (written before running) — Waleed
- Latent 128 will give the lowest VAL MSE and latent 32 the highest,
  because a bigger latent vector can store more detail of the photo.

## Milestone 2 · Step 1 · Vision transformer — Waleed
**Prediction (made before the runs, written down afterwards):**
- With 11,700 images and 3,000 steps, the ViT will score below the CNNs, because it has
  no built-in idea that nearby pixels belong together and must learn it from data.
- lr 3e-4 will beat 1e-3: transformers are sensitive to large learning rates.

**Outcome:**
- lr 3e-4 beat 1e-3 (VAL F1 58.88 vs 53.43), as predicted.
- Weight decay 1e-4 vs 5e-2 made no difference (58.88 vs 58.75); no overfitting was seen.
- Not predicted: 4x4 patches gave the largest gain (64.85 VAL F1, +6 points), at 3.7x the time and GPU memory.
- The ViT ranked last: ResNet 83.85 > EfficientNet 81.90 > ViT 64.85 (VAL F1), as predicted.

## Milestone 2 · Step 5 · Generated images at 10 % of the labels — Waleed
**Prediction (made before the six runs; committed afterwards by mistake):**
ratio 1 will not clearly beat ratio 0, because the VAE samples are blurry and only 17 % are
recognised by the best classifier as their intended class. Expected: no real difference,
possibly a small drop.

**Outcome:**
- VAL macro-F1: 58.05 ± 2.12 (ratio 0) vs 55.03 ± 4.07 (ratio 1): gap −3.02 < larger SD 4.07 → no real difference.
- TEST macro-F1: 54.85 ± 2.55 vs 47.05 ± 3.32: gap −7.80 > larger SD 3.32 → generated images harm.
- Direction correct; the TEST drop was larger than predicted.
