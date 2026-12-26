"""Step 5: does adding generated images help at 10 % of the labels?

Ratio 0: the selected classifier on the 1,170 labelled real images (TRAIN10) only.
Ratio 1: the same 1,170 real images + 1,170 generated images (117 per class).
Everything else is fixed to the best step-2 setting and the step-1/2 protocol, copied from
notebooks/m2_optimizers.ipynb so the runs are comparable:
  SmallResNet18 (dropout 0), SGD with Nesterov momentum 0.9, lr 0.01, weight decay 1e-4,
  batch 128, constant lr, FP32, max 3,000 steps, VAL (full 1,300 images) every 100 steps,
  stop after 5 checks without improvement, best checkpoint by VAL macro-F1,
  per-image horizontal flip (p = 0.5) + random crop after 4-pixel zero padding, pixels in [0, 1].
The same augmentation is applied to real and generated images. Each ratio is run with
seeds 42, 43 and 44; TEST is evaluated once per run, on its best (VAL-selected) checkpoint.
"""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from src.models.small_resnet import SmallResNet18

SETTING = dict(
    model="SmallResNet18", dropout=0.0, optimizer="SGD_Nesterov", momentum=0.9, nesterov=True,
    lr=0.01, weight_decay=1e-4, batch_size=128, max_steps=3000, eval_every=100, patience_checks=5,
    lr_schedule="constant", precision="fp32", loss="plain_cross_entropy", pixel_range="0-1",
    augmentation="per_image_hflip_crop4_zeros", selection="best VAL macro-F1",
    setting_source="step 2 winner (opt_sgd_nesterov_lr0p01_s42)",
)
SEEDS = (42, 43, 44)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_float_nchw(X):
    """(N, 64, 64, 3) uint8 -> (N, 3, 64, 64) float32 in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2).float().div(255.0)


def augment_per_image_zeros(xb):
    """Same random draws, in the same order, as the step-2 notebook (flip mask, tops, lefts),
    with the crop done by indexing instead of a Python loop: identical output, faster."""
    B, C, H, W = xb.shape
    flip_mask = torch.rand(B, device=xb.device) < 0.5
    xb = torch.where(flip_mask[:, None, None, None], xb.flip(dims=[3]), xb)
    xb_pad = F.pad(xb, (4, 4, 4, 4), mode="constant", value=0.0)
    tops = torch.randint(0, 9, (B,), device=xb.device)
    lefts = torch.randint(0, 9, (B,), device=xb.device)
    rows = (tops[:, None] + torch.arange(H, device=xb.device))[:, None, :, None]    # (B,1,H,1)
    cols = (lefts[:, None] + torch.arange(W, device=xb.device))[:, None, None, :]   # (B,1,1,W)
    b = torch.arange(B, device=xb.device)[:, None, None, None]
    c = torch.arange(C, device=xb.device)[None, :, None, None]
    return xb_pad[b, c, rows, cols]


@torch.no_grad()
def evaluate_fp32(model, X_v, y_v, batch_size=256):
    model.eval()
    preds, loss_sum, n = [], 0.0, len(X_v)
    for i in range(0, n, batch_size):
        xb, yb = X_v[i:i + batch_size], y_v[i:i + batch_size]
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        preds.append(logits.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds)
    targets = y_v.cpu().numpy()
    return loss_sum / n, float(accuracy_score(targets, preds)), float(f1_score(targets, preds, average="macro"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_training_set(X, y, train10_idx, ratio, synthetic=None):
    """Ratio 0 -> TRAIN10 real images. Ratio 1 -> TRAIN10 + one generated image per real image."""
    X_tr, y_tr = X[train10_idx], y[train10_idx]
    if ratio == 0:
        return X_tr, y_tr
    if ratio != 1:
        raise ValueError("only ratio 0 and ratio 1 are part of step 5")
    Xs, ys = synthetic
    if len(Xs) != len(X_tr) or not np.array_equal(np.bincount(ys, minlength=10), np.bincount(y_tr, minlength=10)):
        raise ValueError("ratio 1 needs one generated image per labelled real image, equal per class")
    return np.concatenate([X_tr, Xs]), np.concatenate([y_tr, ys])


def run_step5(run_id, ratio, seed, X_train, y_train, X_val, y_val, X_test, y_test, device,
              runs_dir, ckpt_dir, member, commit, synthetic_info=None, max_steps=None, eval_every=None):
    s = dict(SETTING)
    if max_steps: s["max_steps"] = max_steps          # only for quick tests
    if eval_every: s["eval_every"] = eval_every
    runs_dir, ckpt_dir = Path(runs_dir), Path(ckpt_dir)
    runs_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    json_path = runs_dir / f"{run_id}.json"
    if json_path.exists():
        rec = json.loads(json_path.read_text())
        if rec.get("status") in ("completed", "early_stopped"):
            print(f"[{run_id}] already done - skipping"); return rec

    Xtr, ytr = to_float_nchw(X_train), torch.from_numpy(y_train).long()
    Xv, yv = to_float_nchw(X_val).to(device), torch.from_numpy(y_val).long().to(device)
    Xte, yte = to_float_nchw(X_test).to(device), torch.from_numpy(y_test).long().to(device)

    set_seed(seed)
    model = SmallResNet18(num_classes=10, dropout=s["dropout"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=s["lr"], momentum=s["momentum"],
                          nesterov=s["nesterov"], weight_decay=s["weight_decay"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    record = dict(member=member, commit=commit, status="running", run_id=run_id, step=5, ratio=ratio,
                  seed=seed, labels_percent=10,
                  n_real=int(len(y_train) if ratio == 0 else len(y_train) // 2),
                  n_generated=0 if ratio == 0 else int(len(y_train) // 2), n_train_total=int(len(y_train)),
                  setting=s, synthetic=synthetic_info if ratio == 1 else None)
    json_path.write_text(json.dumps(record, indent=2))          # a cut-off run leaves a 'running' record

    t0 = time.time()
    best_f1, best_acc, best_step, no_imp = -1.0, 0.0, 0, 0
    history = {"steps": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    ckpt_path = ckpt_dir / f"{run_id}_best.pt"
    n, step, tr_sum, tr_cnt, status = len(Xtr), 0, 0.0, 0, "completed"
    while step < s["max_steps"]:
        perm = torch.randperm(n)
        for i in range(0, n, s["batch_size"]):
            if step >= s["max_steps"]:
                break
            idx = perm[i:i + s["batch_size"]]
            xb = augment_per_image_zeros(Xtr[idx].to(device, non_blocking=True))
            yb = ytr[idx].to(device, non_blocking=True)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            step += 1; tr_sum += loss.item(); tr_cnt += 1
            if step % s["eval_every"] == 0 or step == s["max_steps"]:
                vl, va, vf = evaluate_fp32(model, Xv, yv)
                history["steps"].append(step); history["train_loss"].append(round(tr_sum / max(tr_cnt, 1), 5))
                history["val_loss"].append(round(vl, 5)); history["val_acc"].append(round(va, 5))
                history["val_f1"].append(round(vf, 5)); tr_sum, tr_cnt = 0.0, 0
                if vf > best_f1:
                    best_f1, best_acc, best_step, no_imp = vf, va, step, 0
                    torch.save(model.state_dict(), ckpt_path)
                else:
                    no_imp += 1
                if no_imp >= s["patience_checks"]:
                    status, step = "early_stopped", s["max_steps"]
                    break
    train_time = round(time.time() - t0, 2)
    mem = round(torch.cuda.max_memory_allocated() / 2 ** 20, 2) if torch.cuda.is_available() else None

    # TEST once, on the VAL-selected checkpoint of this run
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    tl, ta, tf = evaluate_fp32(model, Xte, yte)
    target_90 = 0.90 * best_acc
    steps_90 = next((st for st, a in zip(history["steps"], history["val_acc"]) if a >= target_90), None)

    record.update(status=status, best_step=best_step, steps_to_90pct_best_val_acc=steps_90,
                  best_val_acc=round(best_acc, 5), best_val_f1=round(best_f1, 5),
                  test_loss=round(tl, 5), test_acc=round(ta, 5), test_f1=round(tf, 5),
                  train_time_sec=train_time, peak_gpu_mem_mb=mem,
                  checkpoint=ckpt_path.name, checkpoint_sha256=sha256_file(ckpt_path), history=history)
    json_path.write_text(json.dumps(record, indent=2))
    print(f"[{run_id}] ratio {ratio} seed {seed} | VAL F1 {100*best_f1:.2f} acc {100*best_acc:.2f} "
          f"(step {best_step}, {status}) | TEST F1 {100*tf:.2f} acc {100*ta:.2f} | {train_time}s", flush=True)
    return record


def summarise(records):
    """Mean +- sample SD per ratio, and the slide-38 rule: a gap counts only if it exceeds the larger SD."""
    out = {}
    for r in (0, 1):
        rs = sorted([x for x in records if x["ratio"] == r], key=lambda x: x["seed"])
        row = {"seeds": [x["seed"] for x in rs]}
        for k in ("best_val_acc", "best_val_f1", "test_acc", "test_f1"):
            v = np.array([100 * x[k] for x in rs])
            row[k] = dict(values=[round(float(a), 2) for a in v], mean=round(float(v.mean()), 2),
                          sd=round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0)
        out[f"ratio{r}"] = row
    verdicts = {}
    for k in ("best_val_f1", "test_f1", "best_val_acc", "test_acc"):
        a, b = out["ratio0"][k], out["ratio1"][k]
        gap = round(b["mean"] - a["mean"], 2)
        larger_sd = max(a["sd"], b["sd"])
        verdicts[k] = dict(gap_ratio1_minus_ratio0=gap, larger_sd=larger_sd,
                           verdict=("helps" if gap > larger_sd else "harms" if -gap > larger_sd else "no real difference"))
    out["verdicts"] = verdicts
    return out
