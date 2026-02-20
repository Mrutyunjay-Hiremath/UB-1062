#!/usr/bin/env python3
import os
import json
import math
import time
import random
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from torch.utils.tensorboard import SummaryWriter

# ---------------------------
# Utilities
# ---------------------------
def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def exists_dir(p):
    return Path(p).exists() and Path(p).is_dir()

def has_subdirs(p, names):
    p = Path(p)
    return all(exists_dir(p / n) for n in names)

def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Data
# ---------------------------
def build_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.1,0.1,0.1,0.05)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    return train_tf, eval_tf

def build_dataloaders(data_dir, img_size=224, batch_size=32, val_split=0.15, test_split=0.15, num_workers=2):
    data_dir = Path(data_dir)

    train_tf, eval_tf = build_transforms(img_size)

    # Case A: user provided train/val/(test)
    if has_subdirs(data_dir, ["train", "val"]) or has_subdirs(data_dir, ["train", "valid"]):
        train_root = data_dir / "train"
        val_root = data_dir / ("val" if exists_dir(data_dir / "val") else "valid")
        test_root = data_dir / "test" if exists_dir(data_dir / "test") else None

        train_ds = datasets.ImageFolder(train_root, transform=train_tf)
        val_ds = datasets.ImageFolder(val_root, transform=eval_tf)
        test_ds = datasets.ImageFolder(test_root, transform=eval_tf) if test_root else None

    # Case B: single folder with real/ and fake/ -> auto split
    else:
        base_ds = datasets.ImageFolder(data_dir, transform=train_tf)
        class_to_idx = base_ds.class_to_idx
        n = len(base_ds)

        print("Total images:", len(base_ds), "val_split:", val_split, "test_split:", test_split)

        n_test = int(math.floor(n * test_split))
        n_val = int(math.floor(n * val_split))
        n_train = n - n_val - n_test

        train_ds, val_ds, test_ds = random_split(
            base_ds, [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42)
        )
        # Swap transform for eval subsets
        val_ds.dataset.transform = eval_tf
        if test_ds is not None:
            test_ds.dataset.transform = eval_tf

        # Wrap to mimic ImageFolder-like attrs
        train_ds.class_to_idx = class_to_idx
        val_ds.class_to_idx = class_to_idx
        if test_ds is not None:
            test_ds.class_to_idx = class_to_idx

    # Build loaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True) if test_ds else None

    # Build idx_to_class map
    if hasattr(train_ds, "dataset") and hasattr(train_ds.dataset, "class_to_idx"):
        c2i = train_ds.dataset.class_to_idx
    elif hasattr(train_ds, "class_to_idx"):
        c2i = train_ds.class_to_idx
    else:
        # Fallback
        c2i = {"fake": 0, "real": 1}
    idx_to_class = {v: k for k, v in c2i.items()}

    return train_loader, val_loader, test_loader, idx_to_class

# ---------------------------
# Model
# ---------------------------
def build_model(num_classes=2, freeze_backbone=True):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
    # Replace classifier
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_feats, num_classes)
    )
    return m

# ---------------------------
# Train & Eval
# ---------------------------
def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    all_preds, all_probs, all_labels = [], [], []
    running_loss = 0.0

    for imgs, labels in loader:
        imgs = imgs.to(device(), non_blocking=True)
        labels = labels.to(device(), non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(imgs)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        all_probs.extend(probs.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    try:
        if len(set(all_labels)) == 2:
            auc = roc_auc_score(all_labels, all_probs)
        else:
            auc = float("nan")
    except Exception:
        auc = float("nan")

    return avg_loss, acc, auc, (all_labels, all_preds)

def train_model(args):
    seed_everything(42)
    os.makedirs(args.out_dir, exist_ok=True)

    train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(
        args.data_dir, img_size=args.img_size, batch_size=args.batch_size,
        val_split=args.val_split, test_split=args.test_split, num_workers=args.num_workers
    )

    model = build_model(num_classes=2, freeze_backbone=args.freeze_backbone).to(device())
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=1e-4)

    best_val = 0.0
    patience_ctr = 0

    writer = SummaryWriter(os.path.join(args.out_dir, "logs"))

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_auc, _ = run_epoch(model, train_loader, criterion, optimizer)
        # Skip validation if empty
        if val_loader is None or len(val_loader.dataset) == 0:
             va_loss, va_acc, va_auc = 0.0, 0.0, float('nan')
        else:
            va_loss, va_acc, va_auc, _ = run_epoch(model, val_loader, criterion, optimizer=None)

        writer.add_scalar("Loss/train", tr_loss, epoch)
        writer.add_scalar("Loss/val", va_loss, epoch)
        writer.add_scalar("Accuracy/train", tr_acc, epoch)
        writer.add_scalar("Accuracy/val", va_acc, epoch)
        
        elapsed = time.time() - t0
        print(f"[Epoch {epoch:02d}] "
              f"train_loss={tr_loss:.4f} acc={tr_acc:.4f} auc={tr_auc:.4f} | "
              f"val_loss={va_loss:.4f} acc={va_acc:.4f} auc={va_auc:.4f} | "
              f"{elapsed:.1f}s")

        score = va_acc if math.isnan(va_auc) else (0.7*va_acc + 0.3*va_auc)
        if score > best_val:
            best_val = score
            patience_ctr = 0
            torch.save(model.state_dict(), Path(args.out_dir) / "model.pt")
            meta = {
                "idx_to_class": idx_to_class,
                "img_size": args.img_size,
                "normalize_mean": [0.485,0.456,0.406],
                "normalize_std": [0.229,0.224,0.225],
                "backbone": "resnet18",
                "freeze_backbone": args.freeze_backbone
            }
            with open(Path(args.out_dir) / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  -> Saved best model to {Path(args.out_dir) / 'model.pt'}")
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print("Early stopping.")
                break

    # Load best for final eval
    best_path = Path(args.out_dir) / "model.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device()))

    # Evaluate on test (if present)
    if test_loader is not None:
        te_loss, te_acc, te_auc, (y_true, y_pred) = run_epoch(model, test_loader, criterion, optimizer=None)
        print(f"[Test] loss={te_loss:.4f} acc={te_acc:.4f} auc={te_auc:.4f}")
        print(classification_report(y_true, y_pred, target_names=[idx_to_class[0], idx_to_class[1]]))
    else:
        print("No held-out test set; used train/val split.")

    writer.close()

def evaluate_only(args):
    # Evaluate saved model on the test (or val) split
    _, val_loader, test_loader, idx_to_class = build_dataloaders(
        args.data_dir, img_size=args.img_size, batch_size=args.batch_size,
        val_split=args.val_split, test_split=args.test_split, num_workers=args.num_workers
    )
    model = build_model(num_classes=2, freeze_backbone=True).to(device())
    model_path = Path(args.out_dir) / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device()))
    criterion = nn.CrossEntropyLoss()

    loader = test_loader if test_loader is not None else val_loader
    loss, acc, auc, (y_true, y_pred) = run_epoch(model, loader, criterion, optimizer=None)
    print(f"[Eval] loss={loss:.4f} acc={acc:.4f} auc={auc:.4f}")
    print(classification_report(y_true, y_pred, target_names=[idx_to_class[0], idx_to_class[1]]))

def predict_image(args):
    # Load meta
    meta_path = Path(args.out_dir) / "meta.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)
    idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}

    # Build model & load weights
    model = build_model(num_classes=2, freeze_backbone=True).to(device())
    model.load_state_dict(torch.load(Path(args.out_dir) / "model.pt", map_location=device()))
    model.eval()

    # Transforms for single image
    tf = transforms.Compose([
        transforms.Resize((meta["img_size"], meta["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=meta["normalize_mean"], std=meta["normalize_std"]),
    ])

    img = Image.open(args.predict).convert("RGB")
    x = tf(img).unsqueeze(0).to(device())
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().tolist()
        pred_idx = int(torch.argmax(logits, dim=1).item())

    label = idx_to_class[pred_idx]
    print(json.dumps({
        "image": str(args.predict),
        "pred_label": label,          # "real" or "fake"
        "prob_real": probs[1],
        "prob_fake": probs[0]
    }, indent=2))

# ---------------------------
# CLI
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Fake Image Detection using GAN Technology (ResNet18)")
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    p.add_argument("--data_dir", type=str, default=None, help="Path to dataset (folder with real/ and fake/ OR pre-split).")
    p.add_argument("--out_dir", type=str, default="outputs", help="Where to save models and metadata. (Default: ./outputs)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val_split", type=float, default=0.15)
    p.add_argument("--test_split", type=float, default=0.15)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--freeze_backbone", action="store_true", help="Freeze ResNet backbone for small datasets.")
    p.add_argument("--evaluate", action="store_true", help="Only evaluate saved model.")
    p.add_argument("--predict", type=str, default=None, help="Path to a single image to classify.")
    return p.parse_args()

def main():
    args = parse_args()
    if args.predict:
        predict_image(args)
    elif args.evaluate:
        if args.data_dir is None:
            raise ValueError("--data_dir is required for evaluation")
        evaluate_only(args)
    else:
        if args.data_dir is None:
            raise ValueError("--data_dir is required for training")
        train_model(args)

if __name__ == "__main__":
    main()