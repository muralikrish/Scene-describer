# MobileNetV2 — Size, Source & How It's Included

---

## MobileNetV2 is NOT a separate library — it lives inside `torchvision`

From `requirements.txt`:
```
torch>=2.1.0
torchvision>=0.16.0   ← MobileNetV2 is in here
```

`torchvision` is a PyPI package (`pip install torchvision`) that ships dozens of pre-built model architectures — MobileNetV2, ResNet, EfficientNet, VGG, etc. — along with their pre-trained weights.

In the training script, it's just one line:
```python
from torchvision import models

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
#                                     ↑ downloads pre-trained weights automatically on first run
```

---

## Sizes at Each Stage

| Stage | What it is | Size |
|---|---|---|
| MobileNetV2 pre-trained weights (download) | ImageNet-trained backbone from torchvision | ~14 MB |
| `scene_classifier.pt` (your output) | Same backbone + your new 6-class head, saved after training | ~8.7 MB |
| `SceneDescriber.mlpackage` (CoreML) | Converted to Float16, preprocessing baked in | ~7 MB |

The size actually **shrinks** at each step — Float16 quantization during CoreML conversion cuts it roughly in half.

---

## How it Flows Into the Project

```
pip install torchvision
        ↓
torchvision downloads MobileNetV2 weights (~14MB) from PyTorch servers
        ↓
01_train_scene_classifier.py — freeze backbone, train new head → scene_classifier.pt
        ↓
02_convert_to_coreml.py — convert to CoreML → SceneDescriber.mlpackage
        ↓
Drag .mlpackage into Xcode → runs on iPhone Neural Engine
```

---

## What Gets Committed to the Repo?

The pre-trained weights are **never committed** — `torchvision` downloads them automatically into a local cache (`~/.cache/torch/`) the first time you run the training script.

Only your fine-tuned output `scene_classifier.pt` (~8.7MB) is committed, because it contains the result of your specific training and is needed by the conversion script.
