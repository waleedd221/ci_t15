"""Build the Team T15 ImageNet subset (64x64 RGB) and its split index files.

Run on Kaggle with the "ImageNet Object Localization Challenge" data attached:

    python src/data/build_subset.py \
        --raw /kaggle/input/imagenet-object-localization-challenge \
        --out /kaggle/working/t15

Outputs (in --out):
    t15_64.npz              images (N,64,64,3 uint8), labels, file names  -> Google Drive, NOT git
    splits/train_idx.txt    row indices into the npz                      -> commit to git
    splits/val_idx.txt
    splits/test_idx.txt
    splits/train10_idx.txt  stratified 10 % of TRAIN (label-efficiency subset)
    report/table_1_1.csv    images per class and split                    -> commit to git
    report/conversions.csv  every file converted (grayscale/CMYK/...) or rejected, with reason
    report/build_info.json  settings, library versions, SHA-256 of the npz

Preprocessing (documented choice): convert to RGB, resize so the SHORT side is
64 px with bicubic interpolation (Pillow applies antialiasing when shrinking),
then centre-crop to 64x64. This keeps the aspect ratio and the centre of the
photo, where ImageNet objects usually are.
"""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as PIL_VERSION

# ---- Assignment card, Team T15 (label number -> WordNet ID, name) ----------
CLASSES = [
    ("n02110806", "basenji"),
    ("n02110958", "pug"),
    ("n02120505", "grey fox"),
    ("n02132136", "brown bear"),
    ("n02177972", "weevil"),
    ("n02841315", "binoculars"),
    ("n03376595", "folding chair"),
    ("n03529860", "home theater"),
    ("n04404412", "television"),
    ("n07860988", "dough"),
]
WNID_TO_LABEL = {wnid: i for i, (wnid, _) in enumerate(CLASSES)}

# Files removed by hand (e.g. offensive images, see the assignment card).
# Add file names here so the dataset stays reproducible.
EXCLUDE = set()

SIZE = 64
SEED = 474  # fixed seed for every random split
VAL_FRACTION = 0.10
LABEL_FRACTION = 0.10


def load_image(path):
    """Return (64x64x3 uint8 array, conversion note) or (None, rejection reason)."""
    try:
        with Image.open(path) as im:
            im.load()
            mode = im.mode
            note = "" if mode == "RGB" else f"converted {mode}->RGB"
            im = im.convert("RGB")
            w, h = im.size
            scale = SIZE / min(w, h)
            new_w, new_h = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
            im = im.resize((new_w, new_h), Image.BICUBIC)
            left, top = (new_w - SIZE) // 2, (new_h - SIZE) // 2
            im = im.crop((left, top, left + SIZE, top + SIZE))
            return np.asarray(im, dtype=np.uint8), note
    except Exception as e:  # corrupt or unreadable file
        return None, f"rejected: {type(e).__name__}: {e}"


def train_files(raw):
    root = raw / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    items = []
    for wnid, _ in CLASSES:
        files = sorted((root / wnid).glob("*.JPEG"))
        if not files:
            raise FileNotFoundError(f"No training images found in {root / wnid}")
        items += [(f, WNID_TO_LABEL[wnid]) for f in files]
    return items


def test_files(raw):
    """Official ILSVRC-2012 validation images of our classes (our TEST split)."""
    root = raw / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    items = []
    with open(raw / "LOC_val_solution.csv", newline="") as f:
        for row in csv.DictReader(f):
            wnid = row["PredictionString"].split()[0]  # all boxes share one class
            if wnid in WNID_TO_LABEL:
                items.append((root / f"{row['ImageId']}.JPEG", WNID_TO_LABEL[wnid]))
    return sorted(items, key=lambda t: t[0].name)


def stratified_pick(indices, labels, fraction, rng):
    """Pick round(fraction * n) indices from every class, sorted."""
    picked = []
    for c in range(len(CLASSES)):
        cls = indices[labels[indices] == c]
        k = int(round(fraction * len(cls)))
        picked.extend(rng.choice(cls, size=k, replace=False))
    return np.sort(np.array(picked, dtype=np.int64))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path, help="folder containing ILSVRC/ and LOC_val_solution.csv")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    (args.out / "splits").mkdir(parents=True, exist_ok=True)
    (args.out / "report").mkdir(parents=True, exist_ok=True)

    sources = [(f, y, "trainval") for f, y in train_files(args.raw)]
    sources += [(f, y, "test") for f, y in test_files(args.raw)]

    images, labels, names, origin, log = [], [], [], [], []
    for i, (path, y, src) in enumerate(sources):
        if path.name in EXCLUDE:
            log.append((path.name, CLASSES[y][1], src, "rejected: excluded by hand"))
            continue
        arr, note = load_image(path)
        if note:
            log.append((path.name, CLASSES[y][1], src, note))
        if arr is None:
            continue
        images.append(arr)
        labels.append(y)
        names.append(path.name)
        origin.append(src)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(sources)} images processed")

    x = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    origin = np.array(origin)
    names = np.array(names)

    # ---- splits -----------------------------------------------------------
    rng = np.random.default_rng(SEED)
    trainval = np.where(origin == "trainval")[0]
    test = np.where(origin == "test")[0]
    val = stratified_pick(trainval, y, VAL_FRACTION, rng)
    train = np.setdiff1d(trainval, val)
    train10 = stratified_pick(train, y, LABEL_FRACTION, rng)

    for name, idx in [("train", train), ("val", val), ("test", test), ("train10", train10)]:
        np.savetxt(args.out / "splits" / f"{name}_idx.txt", idx, fmt="%d")

    npz_path = args.out / "t15_64.npz"
    np.savez_compressed(npz_path, x=x, y=y, names=names)

    # ---- Table 1.1 and logs ------------------------------------------------
    with open(args.out / "report" / "table_1_1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "wnid", "class", "train", "val", "test", "train10", "converted", "rejected"])
        for c, (wnid, cname) in enumerate(CLASSES):
            conv = sum(1 for r in log if r[1] == cname and r[3].startswith("converted"))
            rej = sum(1 for r in log if r[1] == cname and r[3].startswith("rejected"))
            w.writerow([c, wnid, cname, (y[train] == c).sum(), (y[val] == c).sum(),
                        (y[test] == c).sum(), (y[train10] == c).sum(), conv, rej])
        w.writerow(["", "", "total", len(train), len(val), len(test), len(train10),
                    sum(r[3].startswith("converted") for r in log),
                    sum(r[3].startswith("rejected") for r in log)])

    with open(args.out / "report" / "conversions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "source", "action"])
        w.writerows(log)

    info = {
        "size": SIZE, "seed": SEED, "val_fraction": VAL_FRACTION, "label_fraction": LABEL_FRACTION,
        "resize": "RGB convert, short side -> 64 bicubic, centre crop 64x64",
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "n_train10": int(len(train10)),
        "excluded": sorted(EXCLUDE),
        "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL_VERSION,
        "npz_sha256": sha256(npz_path),
    }
    with open(args.out / "report" / "build_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
