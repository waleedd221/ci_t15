
# Milestone 1 - Supervised Baseline Predictions

## Full-label experiment
The supervised baseline is expected to learn useful
classification features using 100% of the labelled data.

## Limited-label experiment
Using only 10% of the labelled data is expected to
reduce accuracy and macro-F1 and increase overfitting.

## Comparison with the fine-tuned encoder
Autoencoder pretraining is expected to provide a
greater benefit when labelled data is limited.

## Random seeds
Different seeds are expected to produce variations
in performance. Mean and standard deviation will
be reported for the limited-label experiments.

## Experimental fairness
- Latent dimension: 128
- Classification head: Linear (128 to 10)
- Baseline initialization: Random weights
- Fine-tuned initialization: Pretrained AE weights
- Identical architecture and shared training conditions.

## Documentation note
These hypotheses were discussed before the preliminary
development run but documented in this file afterward,
before the remaining tuning experiments.
