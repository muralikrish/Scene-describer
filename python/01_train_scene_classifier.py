"""
Step 1: Scene Classifier Training
Uses MobileNetV2 with transfer learning on 20 accessibility-focused
scene categories. Dataset must follow ImageFolder structure:

  dataset/train/intersection/img1.jpg ...
  dataset/train/restaurant/img1.jpg   ...
  dataset/val/intersection/img1.jpg   ...
  ...

Recommended dataset: MIT Places365-Standard subset
http://places2.csail.mit.edu/
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from pathlib import Path
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display needed (works on all machines)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_DIR     = Path("./dataset")
MODEL_SAVE_PATH = Path("./scene_classifier.pt")
RESULTS_DIR     = Path("./results")   # all output graphs/reports saved here
IMAGE_SIZE      = 224       # MobileNetV2 native input size
BATCH_SIZE      = 32
EPOCHS          = 10
LEARNING_RATE   = 0.001
FREEZE_BACKBONE = True      # Only train the classifier head (faster, less data needed)

# 20 scene categories meaningful for visually impaired users.
# These must match the subfolder names in your dataset.

"""
SCENE_CATEGORIES = [
    "intersection", "restaurant",  "supermarket",  "atm",
    "hospital",     "park",        "office",       "library",
    "coffee_shop",  "bus_station", "parking_lot",  "staircase",
    "elevator",     "bathroom",    "kitchen",      "living_room",
    "gym",          "pharmacy",    "classroom",    "street",
]
"""
SCENE_CATEGORIES = [
    "coffee_shop", "bus_station",
    "elevator", "bathroom", 
    "gym", "classroom"
]

# ── Data Transforms ────────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet stats
                         std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Model ─────────────────────────────────────────────────────────────────────
def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """
    MobileNetV2 is chosen for CoreML deployment because:
      - Small footprint (~14 MB)
      - Explicitly optimized for Apple's Neural Engine
      - < 50 ms inference on iPhone 12+
    """
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace the ImageNet 1000-class head with our scene head
    in_features = model.classifier[1].in_features   # 1280 for MobileNetV2
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += outputs.detach().argmax(1).eq(labels).sum().item()
        total   += images.size(0)

        if (idx + 1) % 20 == 0:
            print(f"  Batch {idx+1}/{len(loader)} | "
                  f"Loss: {running_loss/total:.4f} | Acc: {100*correct/total:.1f}%")

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            running_loss += criterion(outputs, labels).item() * images.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total   += images.size(0)
    return running_loss / total, correct / total


def per_class_accuracy(model, loader, class_names, device):
    """Print accuracy broken down by each scene class."""
    model.eval()
    class_correct = [0] * len(class_names)
    class_total   = [0] * len(class_names)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(1)
            for label, pred in zip(labels, preds):
                class_total[label.item()]   += 1
                class_correct[label.item()] += int(pred == label)
    print("\n  Per-class accuracy (validation):")
    for i, name in enumerate(class_names):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            bar = '█' * int(acc // 5) + '░' * (20 - int(acc // 5))
            print(f"    {name:<15} {bar} {acc:5.1f}%  ({class_correct[i]}/{class_total[i]})")
        else:
            print(f"    {name:<15} no samples")


# ── Evaluation helpers ────────────────────────────────────────────────────────
def get_all_predictions(model, loader, device):
    """Return (true_labels, predicted_labels) lists for an entire DataLoader."""
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
    return all_labels, all_preds


# ── Plotting helpers ───────────────────────────────────────────────────────────
def plot_training_curves(history, save_dir: Path):
    """Save side-by-side loss and accuracy curves as training_curves.png."""
    epochs = [h["epoch"]  for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, [h["tr_loss"] for h in history], label="Train", marker="o")
    ax1.plot(epochs, [h["vl_loss"] for h in history], label="Val",   marker="s")
    ax1.set_title("Loss vs Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [h["tr_acc"] for h in history], label="Train", marker="o")
    ax2.plot(epochs, [h["vl_acc"] for h in history], label="Val",   marker="s")
    ax2.set_title("Accuracy vs Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out = save_dir / "training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_confusion_matrix(cm, class_names, save_dir: Path):
    """Save an annotated confusion matrix heatmap as confusion_matrix.png."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (Validation Set)")

    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    out = save_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def plot_per_class_metrics(report_dict, class_names, save_dir: Path):
    """Save a grouped bar chart (precision / recall / F1) as per_class_metrics.png."""
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        values = [report_dict[cls][metric] for cls in class_names]
        ax.bar(x + i * width, values, width, label=metric.capitalize())

    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision / Recall / F1 (Validation Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = save_dir / "per_class_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device(
        "mps"  if torch.backends.mps.is_available()   # Apple Silicon
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    if not (DATASET_DIR / "train").exists():
        print(
            f"\nERROR: Dataset not found at '{DATASET_DIR}'.\n"
            "Please download the MIT Places365 dataset subset and arrange it as:\n"
            "  dataset/train/<scene_category>/image.jpg\n"
            "  dataset/val/<scene_category>/image.jpg\n"
            "See README for download instructions."
        )
        return

    train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_transforms)
    val_ds   = datasets.ImageFolder(DATASET_DIR / "val",   transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")
    print(f"Classes ({len(train_ds.classes)}): {train_ds.classes}")

    # Persist class order — needed during CoreML conversion and in the iOS app
    with open("class_labels.json", "w") as f:
        json.dump({i: name for i, name in enumerate(train_ds.classes)}, f, indent=2)
    print("Saved class_labels.json")

    model     = build_model(len(train_ds.classes), FREEZE_BACKBONE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_val_acc = 0.0
    history = []  # track all epoch results for summary table
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        flag = ""
        print(f"  Train: loss={tr_loss:.4f} acc={100*tr_acc:.1f}% | "
              f"Val: loss={vl_loss:.4f} acc={100*vl_acc:.1f}% | "
              f"Time: {elapsed:.0f}s")

        # Overfitting warning: train acc >> val acc by more than 15%
        gap = tr_acc - vl_acc
        if gap > 0.15:
            print(f"  ⚠ Overfitting gap: train={100*tr_acc:.1f}% vs val={100*vl_acc:.1f}% (gap={100*gap:.1f}%)")

        history.append({
            "epoch": epoch + 1,
            "tr_loss": tr_loss, "tr_acc": 100 * tr_acc,
            "vl_loss": vl_loss, "vl_acc": 100 * vl_acc,
        })

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            flag = " ✓ best"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_acc": vl_acc,
                "classes": train_ds.classes,
            }, MODEL_SAVE_PATH)
            print(f"  ✓ New best saved ({100*vl_acc:.1f}%)")

    # ── Final summary table ────────────────────────────────────────────────
    print("\n" + "─" * 65)
    print(f"  {'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>7}")
    print("─" * 65)
    for h in history:
        marker = " ←best" if h["vl_acc"] == 100 * best_val_acc else ""
        print(f"  {h['epoch']:>5}  {h['tr_loss']:>10.4f}  {h['tr_acc']:>8.1f}%  "
              f"{h['vl_loss']:>8.4f}  {h['vl_acc']:>6.1f}%{marker}")
    print("─" * 65)
    print(f"  Best validation accuracy: {100*best_val_acc:.1f}%")
    print(f"  Model saved → {MODEL_SAVE_PATH}")

    # ── Load best checkpoint for all final evaluation ────────────────────────
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    class_names = train_ds.classes

    per_class_accuracy(model, val_loader, class_names, device)

    # Collect all predictions in one pass (used for every sklearn metric)
    all_labels, all_preds = get_all_predictions(model, val_loader, device)

    # ── Classification report (precision / recall / F1) ───────────────────────
    RESULTS_DIR.mkdir(exist_ok=True)
    report_str  = classification_report(all_labels, all_preds, target_names=class_names)
    report_dict = classification_report(all_labels, all_preds, target_names=class_names,
                                        output_dict=True)
    print("\n  Classification Report:")
    print(report_str)
    with open(RESULTS_DIR / "classification_report.txt", "w") as f:
        f.write(report_str)
    print(f"  Saved → {RESULTS_DIR / 'classification_report.txt'}")

    # ── Save training history JSON ─────────────────────────────────────────────
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Saved → {RESULTS_DIR / 'training_history.json'}")

    # ── Generate plots ────────────────────────────────────────────────────────
    print("\nGenerating research plots...")
    cm = confusion_matrix(all_labels, all_preds)
    plot_training_curves(history, RESULTS_DIR)           # training_curves.png
    plot_confusion_matrix(cm, class_names, RESULTS_DIR)  # confusion_matrix.png
    plot_per_class_metrics(report_dict, class_names, RESULTS_DIR)  # per_class_metrics.png

    print(f"\nAll results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
