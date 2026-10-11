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

# Data assembly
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

# Image loading with caching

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

# Models

_ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "gelu": lambda: nn.GELU(),
    "tanh": lambda: nn.Tanh(),
    "leaky_relu": lambda: nn.LeakyReLU(0.1, inplace=True),
}


def _init_linear(layer, scheme):
    # "default" leaves PyTorch's own nn.Linear init (kaiming_uniform) untouched —
    # this keeps build_model's default call identical to the pre-sweep behavior.
    if scheme == "default":
        return
    if scheme == "xavier":
        nn.init.xavier_uniform_(layer.weight)
    elif scheme == "kaiming":
        nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    elif scheme == "normal":
        nn.init.normal_(layer.weight, mean=0.0, std=0.01)
    else:
        raise ValueError(f"Unknown weight_init scheme: {scheme}")
    nn.init.zeros_(layer.bias)


def _make_head(in_features, dropout_rate, dense_size, activation, weight_init):
    # No dense_size and no dropout requested -> the ORIGINAL single-linear head,
    # unchanged from before the hyperparameter sweep was added.
    if dense_size is None and dropout_rate == 0.0:
        fc = nn.Linear(in_features, 1)
        _init_linear(fc, weight_init)
        return fc

    hidden = dense_size or 128
    fc1 = nn.Linear(in_features, hidden)
    fc2 = nn.Linear(hidden, 1)
    _init_linear(fc1, weight_init)
    _init_linear(fc2, weight_init)
    return nn.Sequential(fc1, _ACTIVATIONS[activation](), nn.Dropout(dropout_rate), fc2)


def build_model(name, dropout_rate=0.0, dense_size=None, activation="relu", weight_init="default"):
    def head(in_features):
        return _make_head(in_features, dropout_rate, dense_size, activation, weight_init)

    if name == "ResNet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = head(m.fc.in_features)
    elif name == "ResNet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = head(m.fc.in_features)
    elif name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = head(m.classifier[1].in_features)
    elif name == "MobileNetV3":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[3] = head(m.classifier[3].in_features)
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


# Train while evaluating after every epoch — this is the learning curve

def run_with_curve(model_name, train_loader, val_loader, device_str, epochs, lr=1e-4, pos_weight=None,
                    dropout_rate=0.0, dense_size=None, activation="relu", weight_init="default"):
    device = torch.device(device_str)
    model = build_model(
        model_name, dropout_rate=dropout_rate, dense_size=dense_size,
        activation=activation, weight_init=weight_init,
    ).to(device, memory_format=torch.channels_last)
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

# One (fold, model, device) cell: run the full curve, log every epoch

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


# Saturation analysis

def summarize_saturation(curve_df, tol, group_cols=("Model", "Device")):
    """Per group (default: each Model/Device pair; the hyperparameter sweep passes
    a wider group_cols so saturation is also broken out by hyperparameter/value),
    find the best epoch/AUC and the earliest epoch within `tol` AUC of that best."""
    group_cols = list(group_cols)
    ok = curve_df[curve_df["Status"] == "OK"]
    if not len(ok):
        return pd.DataFrame()

    per_epoch = ok.groupby(group_cols + ["Epoch"])["ROC-AUC"].mean().reset_index()
    rows = []
    for key, grp in per_epoch.groupby(group_cols):
        grp = grp.sort_values("Epoch")
        best_idx = grp["ROC-AUC"].idxmax()
        best_epoch = int(grp.loc[best_idx, "Epoch"])
        best_auc = grp.loc[best_idx, "ROC-AUC"]
        threshold = best_auc - tol
        saturating = grp[grp["ROC-AUC"] >= threshold]
        saturation_epoch = int(saturating["Epoch"].min())
        key_tuple = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key_tuple))
        row.update({
            "BestEpoch": best_epoch, "BestAUC": round(best_auc, 4),
            "SaturationEpoch": saturation_epoch,
            "AUC@SaturationEpoch": round(grp.loc[grp["Epoch"] == saturation_epoch, "ROC-AUC"].iloc[0], 4),
        })
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)



# Hyperparameter sensitivity sweep (one hyperparameter at a time)

HPARAM_BASELINE = {
    "lr": 1e-4,
    "batch_size": 16,
    "dropout_rate": 0.2,
    "dense_size": 128,
    "activation": "relu",
    "weight_init": "default",
}

HPARAM_GRID = {
    "lr": [1e-5, 1e-4, 1e-3, 1e-2],
    "batch_size": [8, 16, 32, 64],
    "dropout_rate": [0.0, 0.2, 0.5, 0.7],
    "dense_size": [64, 128, 256, 512],
    "activation": ["relu", "gelu", "tanh", "leaky_relu"],
    "weight_init": ["default", "xavier", "kaiming", "normal"],
}


def run_hparam_sweep(args, full_df):
    devices = get_devices()
    n_cells = sum(len(v) for v in HPARAM_GRID.values()) * len(args.models) * len(devices)
    print(f"\nHyperparameter sweep: models={args.models}  devices={[d.upper() for d in devices]}  "
          f"epoch ceiling={args.hparam_epochs}  baseline={HPARAM_BASELINE}")
    print(f"Total cells to train: {n_cells} (hyperparameter values x models x devices)\n")

    train_df, val_df = train_test_split(
        full_df, test_size=args.hparam_test_size, stratify=full_df["label"], random_state=args.seed
    )
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    pos_weight = None
    if args.pos_weight == "auto":
        n_pos = int(train_df["label"].sum())
        n_neg = len(train_df) - n_pos
        pos_weight = (n_neg / n_pos) if n_pos else None

    rows = []
    curve_csv = os.path.join(args.output_dir, "hparam_epoch_curve.csv")
    sat_csv = os.path.join(args.output_dir, "hparam_saturation_summary.csv")

    for hparam, values in HPARAM_GRID.items():
        for value in values:
            config = dict(HPARAM_BASELINE)
            config[hparam] = value
            is_baseline = value == HPARAM_BASELINE[hparam]

            train_loader, val_loader = build_loaders(
                train_df, val_df, args.img_size, config["batch_size"], args.num_workers
            )

            for model_name in args.models:
                for device_str in devices:
                    print(f"[hparam sweep] {hparam}={value} | {model_name} / {device_str.upper()} "
                          f"(rest at baseline)...")
                    try:
                        curve, report, cm = run_with_curve(
                            model_name, train_loader, val_loader, device_str, args.hparam_epochs,
                            lr=config["lr"], pos_weight=pos_weight,
                            dropout_rate=config["dropout_rate"], dense_size=config["dense_size"],
                            activation=config["activation"], weight_init=config["weight_init"],
                        )
                        for pt in curve:
                            rows.append({
                                "Hyperparameter": hparam, "Value": value, "IsBaseline": is_baseline,
                                "Model": model_name, "Device": device_str.upper(),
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
                        print(f"  -> best epoch {best['epoch']}  ROC-AUC={best['roc_auc']:.4f}  "
                              f"(final epoch {curve[-1]['epoch']}: ROC-AUC={curve[-1]['roc_auc']:.4f})")
                    except Exception as e:
                        print(f"  !! FAILED: {hparam}={value} | {model_name}/{device_str.upper()}: {e}")
                        rows.append({
                            "Hyperparameter": hparam, "Value": value, "IsBaseline": is_baseline,
                            "Model": model_name, "Device": device_str.upper(),
                            "Epoch": None, "Status": f"ERROR: {e}",
                        })

                    if device_str == "cuda":
                        torch.cuda.empty_cache()

                    pd.DataFrame(rows).to_csv(curve_csv, index=False)

    curve_df = pd.DataFrame(rows)
    sat_df = summarize_saturation(
        curve_df, args.saturation_tol, group_cols=["Hyperparameter", "Value", "Model", "Device"]
    )
    sat_df.to_csv(sat_csv, index=False)

    print(f"\nSaved: {curve_csv}")
    print(f"Saved: {sat_csv}")
    return curve_df, sat_df


# Orchestration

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

    parser.add_argument("--hparam_sweep", action="store_true",
                         help="Run a one-at-a-time hyperparameter sensitivity sweep "
                              "(lr, batch size, dropout rate, dense-layer size, activation, "
                              "weight init) across all --models and both CPU/CUDA, instead of "
                              "the main saturation study.")
    parser.add_argument("--hparam_epochs", type=int, default=40,
                         help="Epoch ceiling per (hyperparameter value, model, device) cell. "
                              "Validation runs after every epoch same as the main study, so each "
                              "cell's own saturation point can be read off, not just its final-epoch "
                              "score. Lower this if the full sweep (hyperparameter values x models x "
                              "devices) is too slow to run at the full ceiling.")
    parser.add_argument("--hparam_test_size", type=float, default=0.2,
                         help="Single stratified train/val split reused across the whole sweep "
                              "(no cross-validation folds here — the grid is already large).")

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

    if args.hparam_sweep:
        run_hparam_sweep(args, full_df)
        return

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
