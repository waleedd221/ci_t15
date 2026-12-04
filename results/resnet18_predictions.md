# ResNet-18 reference: hypotheses for the official experiments

Written after the five-step development smoke test and before the planned official full-label study. These are hypotheses, not measured official results.

- ImageNet initialization is expected to provide a strong reference relative to the autoencoder-based and random-initialized models on TEST. TRAIN/VAL overlap with ImageNet pretraining makes VAL scores optimistic and unsuitable for cross-model ranking of this reference.
- LR 0.0003 or 0.0001 may preserve useful pretrained features better than the default 0.001, although slower convergence could hurt performance within the fixed 3,000-step budget.
- Increasing weight decay from 0.0001 to 0.001 at LR 0.0003 may reduce overfitting; it could also reduce useful adaptation.
- The official study will use the original full TRAIN split, seed 42, shared augmentation, ImageNet normalization, and shared early stopping. Select the configuration by VAL Macro-F1 only, then evaluate the selected model on TEST.

The separate development smoke test used a custom pipeline, five optimizer steps, LR 0.001, WD 0.0001, and seed 42. It is not an official trial or a source of final reported performance. Preserve its original records and count it conservatively against the eight-attempt budget.
