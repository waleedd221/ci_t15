# CSE473 Project – Team T15
Learning ImageNet Representations with Autoencoders.

## Classes
basenji, pug, grey fox, brown bear, weevil, binoculars,
folding chair, home theater, television, dough (labels 0-9, see the assignment card)

## Rebuild the dataset
Run on Kaggle with the "ImageNet Object Localization Challenge" data attached:

    python src/data/build_subset.py \
        --raw /kaggle/input/competitions/imagenet-object-localization-challenge \
        --out /kaggle/working/t15

This writes t15_64.npz (kept on Google Drive, not in git), the split index
files (data_splits/) and Table 1.1 (results/dataset/). The SHA-256 of the npz
must match results/dataset/build_info.json.

## Preprocessing
Every image is converted to RGB (grayscale and CMYK files are converted; see
results/dataset/conversions.csv), resized so its short side is 64 px with
bicubic interpolation, then centre-cropped to 64 x 64. Resizing the short side
keeps the aspect ratio, and ImageNet objects are usually near the centre.
VAL is a stratified 10 % of each class (seed 474); TEST is the 50 official
validation images per class. All 13,500 images were checked visually by the
team; none were removed.

## Reproduce a table
Table 1.2 (autoencoder runs): open notebooks/train_autoencoder.ipynb in Colab
(T4 GPU), set DATA_DIR to the folder with t15_64.npz and the index files, and
run all cells. Results and run records are written to results/.

## Tests
    python -m pytest tests/
