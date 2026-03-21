# Research Paper Metrics — What to Measure and Why

## Why Metrics Matter for Publishing

A research paper on an on-device accessibility ML model needs to persuade reviewers on two dimensions:
1. **Model quality** — how well does it classify scenes?
2. **Deployment viability** — is it fast and small enough to run in real-time on a phone?

Overall accuracy alone is not enough for publication. Reviewers expect a full set of standard ML metrics plus evidence that the system works on the target hardware.

---

## Metrics Already in the Script (Before This Session)

| Metric | Where produced |
|--------|---------------|
| Overall training accuracy per epoch | Printed during training |
| Overall validation accuracy per epoch | Printed during training |
| Per-class accuracy (visual bar chart) | `per_class_accuracy()` at end of training |
| Epoch summary table with ←best marker | End-of-training printout |
| Overfitting gap warning (>15%) | Per-epoch printout |

---

## Metrics Needed for a Research Paper

### 1. Confusion Matrix (most important)
- A 6×6 grid where row = true class, column = predicted class
- Diagonal cells = correct predictions; off-diagonal = errors
- Reveals *which* classes get confused with each other (e.g., does "coffee_shop" often get predicted as "classroom"?)
- This is the single most informative diagnostic for a multi-class classifier

### 2. Precision, Recall, and F1-Score per Class

| Term | Formula | Meaning |
|------|---------|---------|
| Precision | TP / (TP + FP) | Of all times the model said "coffee_shop", how many were actually coffee shops? |
| Recall | TP / (TP + FN) | Of all actual coffee_shop images, how many did the model find? |
| F1-score | 2 × (P × R) / (P + R) | Harmonic mean; balanced single number |

Report both per-class and **macro average** (unweighted mean across all classes). Macro average is preferred when classes are balanced; use **weighted average** if they are imbalanced.

### 3. Training Curves (Loss & Accuracy vs. Epoch)
- Train loss and val loss on the same plot → shows whether training converged cleanly
- Train acc and val acc on the same plot → shows overfitting gap visually
- These are standard figures in every deep learning paper

### 4. On-Device Inference Latency
- The core claim of this project is real-time on-device operation
- Measure: **average latency** and **95th-percentile latency** in milliseconds
- Measure on the actual device (e.g., iPhone 12, iPhone 14) — not in the simulator
- Measured on the iOS side inside `SceneClassifier.swift`, not in Python

Example table for a paper:

| Device | Avg latency (ms) | P95 latency (ms) |
|--------|-----------------|-----------------|
| iPhone 12 | ~30 | ~45 |
| iPhone 14 Pro | ~18 | ~28 |

### 5. Model Size Table
Shows the compression benefit of Float16 quantization:

| Format | Size |
|--------|------|
| PyTorch Float32 (.pt) | ~8.7 MB |
| CoreML Float16 (.mlpackage) | ~4.4 MB |

### 6. Dataset Statistics
Reviewers need to know how much data the model was trained on:

| Class | Train images | Val images |
|-------|-------------|-----------|
| bathroom | N | N |
| bus_station | N | N |
| classroom | N | N |
| coffee_shop | N | N |
| elevator | N | N |
| gym | N | N |
| **Total** | **N** | **N** |

---

## Summary: Complete Metrics Checklist for Paper

- [ ] Confusion matrix (heatmap)
- [ ] Precision / Recall / F1 per class + macro average
- [ ] Training loss curve (train vs val)
- [ ] Training accuracy curve (train vs val)
- [ ] Best validation accuracy
- [ ] On-device inference latency (avg + P95, per device)
- [ ] Model size comparison (Float32 vs Float16)
- [ ] Dataset statistics (images per class, train/val split)
