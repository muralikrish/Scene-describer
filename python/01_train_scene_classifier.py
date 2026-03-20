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

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_DIR     = Path("./dataset")
MODEL_SAVE_PATH = Path("./scene_classifier.pt")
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
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"  Train: loss={tr_loss:.4f} acc={100*tr_acc:.1f}% | "
              f"Val: loss={vl_loss:.4f} acc={100*vl_acc:.1f}% | "
              f"Time: {time.time()-t0:.0f}s")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_acc": vl_acc,
                "classes": train_ds.classes,
            }, MODEL_SAVE_PATH)
            print(f"  ✓ New best saved ({100*vl_acc:.1f}%)")

    print(f"\nBest validation accuracy: {100*best_val_acc:.1f}%")
    print(f"Model saved → {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
