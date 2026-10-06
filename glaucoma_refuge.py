"""
glaucoma_refuge_saturation.py

Trains ResNet18, ResNet50, EfficientNet-B0, and MobileNetV3 for binary
glaucoma detection on the REFUGE fundus-photo dataset, evaluating on the
validation set after EVERY epoch (not just at the end). One run with a
generous --epochs ceiling gives you the full accuracy/AUC-vs-epoch curve, so
you can find the saturation point (where more training stops helping)
without manually re-running the script at different epoch counts.

Expected layout:
  REFUGE/train/<images_subdir>/*.jpg   REFUGE/train/index.json
  REFUGE/val/<images_subdir>/*.jpg     REFUGE/val/index.json
  REFUGE/test/<images_subdir>/*.jpg    REFUGE/test/index.json   (unlabeled, excluded)
  index.json: {"0": {"ImgName": ..., "Label": 0/1}, ...}

Outputs (in --output_dir):
  epoch_curve.csv        one row per (fold, model, device, epoch) — the learning curve
  saturation_summary.csv per (model, device): best epoch, best AUC, and the
                          earliest epoch reaching --saturation_tol of that best
  classification_reports.txt   full report for the final epoch of each run

Example:
    python glaucoma_refuge_saturation.py --refuge_dir /path/to/REFUGE \\
        --epochs 40 --batch_size 16 --cv_folds 5
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

def load_refuge_split(refuge_dir, split, index_path, images_subdir, require_label=True):
    candidates = [
        index_path,
        os.path.join(refuge_dir, split, "index.json"),
        os.path.join(refuge_dir, f"index_{split}.json"),
        os.path.join(refuge_dir, split, f"index_{split}.json"),
    ]
    resolved = next((p for p in candidates if os.path.isfile(p)), None)
    if resolved is None:
        print(f"  [{split}] index file not found — checked: {candidates}")
        return pd.DataFrame(columns=["path", "label"])

    with open(resolved, "r") as f:
        index = json.load(f)

    img_dir = os.path.join(refuge_dir, split, images_subdir)
    rows, skipped = [], 0
    for entry in index.values():
        if "Label" not in entry:
            skipped += 1
            continue
        rows.append({"path": os.path.join(img_dir, entry["ImgName"]), "label": int(entry["Label"])})

    if skipped:
        print(f"  [{split}] skipped {skipped} entries with no Label")
    return pd.DataFrame(rows)


def assemble_dataset(args):
    train_df = load_refuge_split(args.refuge_dir, "train", args.refuge_index_train, args.refuge_images_subdir)
    val_df = load_refuge_split(args.refuge_dir, "val", args.refuge_index_val, args.refuge_images_subdir)
    full = pd.concat([train_df, val_df], ignore_index=True)
    if not len(full):
        raise ValueError("No REFUGE rows loaded — check --refuge_dir and index file locations.")

    full["label"] = pd.to_numeric(full["label"], errors="raise").astype(int)
    before = len(full)
    full = full[full["path"].apply(os.path.isfile)].reset_index(drop=True)
    print(f"Loaded {before} labeled rows -> {len(full)} with images found on disk.")
    print(full["label"].value_counts().rename("count"))
    return full

_RESIZED_IMAGE_CACHE = {}


def _load_resized(path, img_size):
    key = (path, img_size)
    img = _RESIZED_IMAGE_CACHE.get(key)
    if img is None:
        img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        _RESIZED_IMAGE_CACHE[key] = img
    return img


class GlaucomaImageDataset(Dataset):
    def __init__(self, df, transform, img_size):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform
        self.img_size = img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = _load_resized(self.paths[idx], self.img_size)
        img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label


def make_transforms():
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def build_loaders(train_df, val_df, img_size, batch_size, num_workers):
    train_tf, val_tf = make_transforms()
    train_ds = GlaucomaImageDataset(train_df, train_tf, img_size)
    val_ds = GlaucomaImageDataset(val_df, val_tf, img_size)
    kwargs = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **kwargs)
    return train_loader, val_loader

def build_model(name):
    if name == "ResNet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "ResNet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif name == "MobileNetV3":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    else:
        raise ValueError(f"Unknown model name: {name}")
    return m


@torch.inference_mode()
def evaluate(model, val_loader, device, criterion=None):
    model.eval()
    all_probs, all_labels = [], []
    for imgs, labels in val_loader:
        imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
        logits = model(imgs)
        probs = torch.sigmoid(logits).float().cpu().squeeze(1).numpy()
        all_probs.extend(np.atleast_1d(probs))
        all_labels.extend(labels.numpy().astype(int))
    all_probs, all_labels = np.array(all_probs), np.array(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    acc = accuracy_score(all_labels, preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, preds, average="binary", zero_division=0
    )
    return {
        "accuracy": acc, "roc_auc": auc, "precision": precision, "recall": recall, "f1": f1,
        "labels": all_labels, "preds": preds,
    }

def run_with_curve(model_name, train_loader, val_loader, device_str, epochs, lr=1e-4, pos_weight=None):
    device = torch.device(device_str)
    model = build_model(model_name).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pw = torch.tensor([pos_weight], device=device) if pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    use_amp = device_str == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    curve = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.unsqueeze(1).to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        elapsed = time.perf_counter() - start
        metrics = evaluate(model, val_loader, device)
        curve.append({
            "epoch": epoch,
            "accuracy": metrics["accuracy"],
            "roc_auc": metrics["roc_auc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "cumulative_time_s": elapsed,
        })

    final_report = classification_report(
        metrics["labels"], metrics["preds"], target_names=["Healthy", "Glaucoma"], zero_division=0
    )
    final_cm = confusion_matrix(metrics["labels"], metrics["preds"])
    return curve, final_report, final_cm

def train_and_log_one(args, model_name, device_str, fold_i, train_loader, val_loader, pos_weight, n_fold):
    print(f"\nTraining {model_name} on {device_str.upper()} (fold {fold_i}) for up to {args.epochs} epochs"
          + (f" | pos_weight={pos_weight:.2f}" if pos_weight else "") + "...")
    rows = []
    try:
        curve, report, cm = run_with_curve(model_name, train_loader, val_loader, device_str,
                                            args.epochs, args.lr, pos_weight=pos_weight)
    except Exception as e:
        print(f"  !! FAILED: {model_name} on {device_str.upper()} (fold {fold_i}): {e}")
        rows.append({"Fold": fold_i, "N": n_fold, "Model": model_name, "Device": device_str.upper(),
                     "Epoch": None, "Status": f"ERROR: {e}"})
        return rows, None

    for pt in curve:
        rows.append({
            "Fold": fold_i, "N": n_fold, "Model": model_name, "Device": device_str.upper(),
            "Epoch": pt["epoch"],
            "Accuracy": round(pt["accuracy"], 4),
            "ROC-AUC": round(pt["roc_auc"], 4),
            "Precision": round(pt["precision"], 4),
            "Recall": round(pt["recall"], 4),
            "F1": round(pt["f1"], 4),
            "CumulativeTime(s)": round(pt["cumulative_time_s"], 1),
            "Status": "OK",
        })

    best = max(curve, key=lambda p: p["roc_auc"])
    print(f"  Best epoch: {best['epoch']}  ROC-AUC={best['roc_auc']:.4f}  "
          f"(final epoch {curve[-1]['epoch']}: ROC-AUC={curve[-1]['roc_auc']:.4f})")
    print(report)
    print(f"  Confusion matrix (final epoch):\n{cm}")

    report_text = f"Fold {fold_i} | {model_name} | {device_str.upper()} (epoch {curve[-1]['epoch']})\n{report}\n"
    return rows, report_text

def summarize_saturation(curve_df, tol):
    ok = curve_df[curve_df["Status"] == "OK"]
    if not len(ok):
        return pd.DataFrame()

    per_epoch = ok.groupby(["Model", "Device", "Epoch"])["ROC-AUC"].mean().reset_index()
    rows = []
    for (model_name, device), grp in per_epoch.groupby(["Model", "Device"]):
        grp = grp.sort_values("Epoch")
        best_idx = grp["ROC-AUC"].idxmax()
        best_epoch = int(grp.loc[best_idx, "Epoch"])
        best_auc = grp.loc[best_idx, "ROC-AUC"]
        threshold = best_auc - tol
        saturating = grp[grp["ROC-AUC"] >= threshold]
        saturation_epoch = int(saturating["Epoch"].min())
        rows.append({
            "Model": model_name, "Device": device,
            "BestEpoch": best_epoch, "BestAUC": round(best_auc, 4),
            "SaturationEpoch": saturation_epoch,
            f"AUC@SaturationEpoch": round(grp.loc[grp["Epoch"] == saturation_epoch, "ROC-AUC"].iloc[0], 4),
        })
    return pd.DataFrame(rows).sort_values(["Model", "Device"])

def get_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
        print(f"CUDA available: {torch.cuda.get_device_name(0)}\n")
    else:
        print("CUDA not available — CPU only\n")
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--refuge_dir", required=True, help="Path to REFUGE dataset root")
    parser.add_argument("--refuge_images_subdir", default="Images")
    parser.add_argument("--refuge_index_train", default=None, help="Defaults to <refuge_dir>/train/index.json")
    parser.add_argument("--refuge_index_val", default=None, help="Defaults to <refuge_dir>/val/index.json")

    parser.add_argument("--models", nargs="+",
                         default=["ResNet18", "ResNet50", "EfficientNet-B0", "MobileNetV3"])
    parser.add_argument("--epochs", type=int, default=40,
                         help="Max epochs. Validation runs after every epoch, so set this generously "
                              "high — the saturation point will be found within the curve, you don't "
                              "need to guess it ahead of time.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=0,
                         help="DataLoader workers. Default 0 keeps the image cache single-process "
                              "and fully shared across folds/models.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--cv_folds", type=int, default=1,
                         help="1 = single stratified train/val split. >1 = StratifiedKFold.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Used only when --cv_folds is 1.")

    parser.add_argument("--pos_weight", choices=["auto", "none"], default="auto",
                         help="'auto' weights BCEWithLogitsLoss by n_negative/n_positive per fold.")
    parser.add_argument("--saturation_tol", type=float, default=0.01,
                         help="Absolute AUC tolerance below the best epoch's AUC to still count as "
                              "'saturated' — the earliest such epoch is reported as the suggested "
                              "epoch count.")

    parser.add_argument("--output_dir", default="./refuge_saturation_results")
    args = parser.parse_args()

    if not args.refuge_index_train:
        args.refuge_index_train = os.path.join(args.refuge_dir, "train", "index.json")
    if not args.refuge_index_val:
        args.refuge_index_val = os.path.join(args.refuge_dir, "val", "index.json")

    warnings.filterwarnings("ignore", category=UserWarning)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    full_df = assemble_dataset(args)
    devices = get_devices()

    if args.cv_folds <= 1:
        train_df, val_df = train_test_split(
            full_df, test_size=args.test_size, stratify=full_df["label"], random_state=args.seed
        )
        splits = [(0, train_df.reset_index(drop=True), val_df.reset_index(drop=True))]
    else:
        skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
        splits = [
            (fold_i, full_df.iloc[tr].reset_index(drop=True), full_df.iloc[va].reset_index(drop=True))
            for fold_i, (tr, va) in enumerate(skf.split(full_df, full_df["label"]))
        ]

    results = []
    detail_lines = []
    curve_csv = os.path.join(args.output_dir, "epoch_curve.csv")
    reports_txt = os.path.join(args.output_dir, "classification_reports.txt")

    for fold_i, train_df, val_df in splits:
        print(f"\n{'='*60}\nFOLD {fold_i} | train={len(train_df)}  val={len(val_df)}\n{'='*60}")
        train_loader, val_loader = build_loaders(train_df, val_df, args.img_size, args.batch_size, args.num_workers)

        pos_weight = None
        if args.pos_weight == "auto":
            n_pos = int(train_df["label"].sum())
            n_neg = len(train_df) - n_pos
            pos_weight = (n_neg / n_pos) if n_pos else None

        for model_name in args.models:
            for device_str in devices:
                rows, report_line = train_and_log_one(
                    args, model_name, device_str, fold_i, train_loader, val_loader, pos_weight, len(full_df)
                )
                results.extend(rows)
                if report_line:
                    detail_lines.append(report_line)
                if device_str == "cuda":
                    torch.cuda.empty_cache()

                pd.DataFrame(results).to_csv(curve_csv, index=False)
                with open(reports_txt, "w") as f:
                    f.write("\n".join(detail_lines))

    curve_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("SATURATION SUMMARY")
    print("=" * 60)
    sat_df = summarize_saturation(curve_df, args.saturation_tol)
    print(sat_df.to_string(index=False))
    sat_csv = os.path.join(args.output_dir, "saturation_summary.csv")
    sat_df.to_csv(sat_csv, index=False)

    print(f"\nSaved: {curve_csv}")
    print(f"Saved: {sat_csv}")
    print(f"Saved: {reports_txt}")

if __name__ == "__main__":
    main()