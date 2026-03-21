# 01_train_scene_classifier.py — Line by Line Walkthrough

---

## Section 1 — Imports

```python
import torch                            # Core deep learning library — tensors, autograd
import torch.nn as nn                   # Neural network building blocks (layers, loss functions)
import torch.optim as optim             # Optimizers — Adam, SGD, etc.
from torch.utils.data import DataLoader # Batches data + parallel loading
from torchvision import models, transforms, datasets  # Pre-trained models, image transforms, dataset loaders
from pathlib import Path                # Clean file path handling
import json                             # Save/load class label mappings
import time                             # Measure how long each epoch takes
```

Nothing special — standard PyTorch imports. `torchvision` is the key one: it contains MobileNetV2 and the dataset/transform utilities.

---

## Section 2 — Configuration Constants

```python
DATASET_DIR     = Path("./dataset")            # Where your images live
MODEL_SAVE_PATH = Path("./scene_classifier.pt") # Where to save the trained model
IMAGE_SIZE      = 224   # MobileNetV2 was designed for 224×224 inputs — must match
BATCH_SIZE      = 32    # Process 32 images at once; higher = faster but needs more RAM
EPOCHS          = 10    # Full passes over the training data
LEARNING_RATE   = 0.001 # How big each weight update step is
FREEZE_BACKBONE = True  # Don't touch the pre-trained backbone — only train new head
```

**Why 224?** — MobileNetV2 was originally trained on 224×224 images. Sending a different size would produce garbage.

**Why freeze backbone?** — The backbone already learned great visual features from ImageNet. Re-training it would:
1. Require vastly more images
2. Risk "forgetting" what it already knows (called catastrophic forgetting)
3. Take much longer

You only need to teach the new 6-class head.

---

## Section 3 — Scene Categories

```python
SCENE_CATEGORIES = [
    "coffee_shop", "bus_station",
    "elevator", "bathroom",
    "gym", "classroom"
]
```

These strings must **exactly match your folder names** in `dataset/train/`. The order here defines the class index (coffee_shop=0, bus_station=1, etc.).

---

## Section 4 — Data Transforms

This is where you define what happens to each image before it enters the model.

### Training transforms (augmentation applied):

```python
transforms.Resize(256)             # Scale image so shortest side = 256px
transforms.RandomCrop(224)         # Randomly cut a 224×224 patch — teaches spatial variety
transforms.RandomHorizontalFlip()  # 50% chance of mirror flip — doubles effective dataset size
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
                                   # Randomly adjust colors — teaches lighting invariance
transforms.ToTensor()              # Convert PIL image → PyTorch tensor (values 0→1)
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],    # ImageNet channel means (R, G, B)
    std=[0.229, 0.224, 0.225]      # ImageNet channel std deviations
)
# Normalize shifts pixel values to roughly -2 to +2 range
# Required because MobileNetV2's backbone was trained expecting these exact statistics
```

**Why augmentation only on training, not validation?**
Validation measures real-world accuracy. Randomly cropping/flipping validation images would make the score unreliable. Augmentation is always training-only.

### Validation transforms (no augmentation):

```python
transforms.Resize(256)      # Same resize
transforms.CenterCrop(224)  # Always take the centre — deterministic, no randomness
transforms.ToTensor()
transforms.Normalize(...)   # Same normalization — must match training
```

---

## Section 5 — `build_model()` Function

```python
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
# Downloads pre-trained MobileNetV2 weights from PyTorch servers (first run only)
# Cached in ~/.cache/torch/ after that
```

```python
if freeze_backbone:
    for param in model.features.parameters():
        param.requires_grad = False
# model.features = the backbone (all the conv layers)
# requires_grad = False means: "don't calculate gradients for these"
# → They won't be updated during training — locked in place
```

```python
in_features = model.classifier[1].in_features   # = 1280
# model.classifier[1] is the original final Linear layer
# in_features tells us how many numbers the backbone outputs (always 1280 for MobileNetV2)
```

```python
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),                    # Randomly zero out 20% of neurons during training
                                          # Prevents overfitting — forces model to rely on many features
    nn.Linear(in_features, num_classes),  # 1280 → 6
                                          # This is the only layer being trained
)
```

**Dropout analogy:** Like studying for an exam while randomly ignoring 20% of your notes each time — forces you to truly understand the material rather than memorizing specific patterns.

---

## Section 6 — `train_epoch()` Function

```python
model.train()
# Activates training mode — enables Dropout, BatchNorm behaves differently
```

```python
for idx, (images, labels) in enumerate(loader):
    # loader yields batches of 32 images + their correct class indices
    # images shape: [32, 3, 224, 224]  (batch, channels, height, width)
    # labels shape: [32]               (one integer per image: 0–5)
```

```python
    images, labels = images.to(device), labels.to(device)
    # Move data to GPU/MPS/CPU — must be on same device as model
```

```python
    optimizer.zero_grad()
    # Clear gradients from the previous batch
    # PyTorch accumulates gradients by default — must reset manually each step
```

```python
    outputs = model(images)
    # Forward pass — model makes predictions
    # outputs shape: [32, 6]  — raw scores (logits) for each of the 6 classes
```

```python
    loss = criterion(outputs, labels)
    # CrossEntropyLoss: measures how wrong the predictions are
    # High loss = very wrong, low loss = nearly correct
    # Internally applies softmax then calculates negative log likelihood
```

```python
    loss.backward()
    # Backpropagation — calculates how much each weight contributed to the loss
    # Fills .grad attribute on every trainable parameter
```

```python
    optimizer.step()
    # Adam optimizer uses the gradients to nudge weights in the direction that reduces loss
    # This is the actual "learning" step
```

```python
    correct += outputs.detach().argmax(1).eq(labels).sum().item()
    # argmax(1) = pick the class with the highest score → predicted class
    # .eq(labels) = compare to correct answer → True/False per image
    # .sum().item() = count correct predictions in this batch
```

---

## Section 7 — `validate()` Function

```python
model.eval()           # Disables Dropout — all neurons active for consistent evaluation
with torch.no_grad():  # Don't calculate gradients — saves memory and computation
    # Same forward pass as training, but no backward pass
    # Just measures: how accurate is the model right now?
```

---

## Section 8 — `main()` Function

```python
device = torch.device(
    "mps"  if torch.backends.mps.is_available()   # Apple Silicon (M1/M2/M3 GPU)
    else "cuda" if torch.cuda.is_available()       # NVIDIA GPU
    else "cpu"                                     # Fallback — slowest
)
```

```python
train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_transforms)
# ImageFolder scans the folder structure:
# dataset/train/bathroom/    → class 0
# dataset/train/bus_station/ → class 1
# Automatically assigns integer labels based on alphabetical folder order
```

```python
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
# shuffle=True  — randomise order each epoch (prevents model memorising order)
# num_workers=4 — 4 parallel CPU threads pre-loading next batches while GPU trains
```

```python
with open("class_labels.json", "w") as f:
    json.dump({i: name for i, name in enumerate(train_ds.classes)}, f, indent=2)
# Saves: {"0": "bathroom", "1": "bus_station", ...}
# CRITICAL — CoreML conversion script and iOS app need this exact same mapping
# If you skip this, the model might say "coffee shop" when it means "gym"
```

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    # filter() ensures only non-frozen parameters are passed to optimizer
    # The frozen backbone parameters are excluded
    lr=LEARNING_RATE,
    weight_decay=1e-4   # L2 regularization — penalizes very large weights, reduces overfitting
)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
# Every 3 epochs, multiply learning rate by 0.5
# Epoch 1-3: lr=0.001 | Epoch 4-6: lr=0.0005 | Epoch 7-9: lr=0.00025
# Why? Early training needs big steps; later training needs fine-tuning with small steps
```

```python
if vl_acc > best_val_acc:
    best_val_acc = vl_acc
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),  # All learned weights
        "val_acc": vl_acc,
        "classes": train_ds.classes,             # Class names baked in
    }, MODEL_SAVE_PATH)
# Only saves when validation accuracy improves — "best model wins"
# Prevents saving a worse model from a later epoch (models can slightly regress)
```

---

## The Big Picture — What Happens Each Epoch

```
For each batch of 32 images:
  1. Forward pass  → model guesses classes
  2. Loss          → measure how wrong it is
  3. Backward pass → calculate which weights caused the mistakes
  4. Optimizer     → nudge those weights to be less wrong

After all batches:
  Run validation → measure accuracy on unseen data
  If best so far → save the model
  Reduce learning rate every 3 epochs
```

After 10 epochs of this loop, `scene_classifier.pt` contains:
- MobileNetV2 backbone (unchanged from ImageNet pre-training)
- A new 6-class head trained specifically on your scene images
