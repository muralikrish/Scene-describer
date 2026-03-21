# 02_convert_to_coreml.py — Walkthrough

## What This Script Does

Takes your trained PyTorch model (`scene_classifier.pt`) and converts it into Apple's CoreML format so the iPhone can run it. It runs in 4 steps:

```
scene_classifier.pt  →  TorchScript  →  CoreML Float16  →  SceneDescriber.mlpackage
```

---

## Section 1 — `load_trained_model()`

```python
checkpoint = torch.load(path, map_location="cpu")
classes    = checkpoint["classes"]       # ["bathroom", "bus_station", ...]
```
Loads the `.pt` file saved by the training script. `map_location="cpu"` means load the weights into CPU memory regardless of what device trained it — safe for conversion work.

```python
model = models.mobilenet_v2(weights=None)
# weights=None → don't download ImageNet weights this time
# We're about to overwrite them anyway with your trained weights
```

```python
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, num_classes),
)
model.load_state_dict(checkpoint["model_state_dict"])
```
Rebuilds the exact same architecture from training (must match perfectly), then loads your trained weights into it.

```python
model.eval()   # ← Critical before tracing
```
**Why critical?** `eval()` permanently disables Dropout before tracing. If you forget this, the trace captures Dropout randomly zeroing neurons — and that randomness gets frozen into the model permanently. Your iPhone model would make different predictions every time on the same frame.

---

## Section 2 — `trace_model()`

### Why TorchScript?

CoreML tools can't read raw PyTorch directly. It needs a serialized, static representation. TorchScript converts the model into a format that has no Python dependencies — it's pure math operations.

### The Softmax Wrapper

```python
class ModelWithSoftmax(nn.Module):
    def forward(self, x):
        return self.softmax(self.base(x))
```

**Why wrap at all?** Your trained model outputs raw **logits** (unbounded numbers, e.g. `[-2.1, 0.4, 3.7, -0.8, 1.2, 0.1]`). These are meaningless to the iOS app — it needs probabilities that sum to 1 (e.g. `[2%, 4%, 67%, 8%, 14%, 5%]`).

Softmax does this conversion:

$$P(class_i) = \frac{e^{logit_i}}{\sum_j e^{logit_j}}$$

**Why not rely on ClassifierConfig?** CoreML tools has a `ClassifierConfig` that's supposed to add softmax automatically, but with PyTorch 2.8+ it's unreliable — it sometimes doesn't apply it, leaving raw logits reaching the iOS app. Baking it in explicitly guarantees it always works.

```python
dummy  = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
traced = torch.jit.trace(wrapped, dummy)
```

`torch.jit.trace` runs one forward pass with a dummy input and **records every operation**. The result is a frozen graph of math operations — no Python, no classes, no control flow. Just: *"take these numbers, do these operations in this order, return these numbers."*

---

## Section 3 — `convert()`

This is the most important section — three key decisions are made here.

### Decision 1: Bake Preprocessing Into the Model

```python
image_input = ct.ImageType(
    scale=1.0 / (255.0 * 0.226),
    bias=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    color_layout=ct.colorlayout.RGB,
)
```

MobileNetV2 was trained expecting ImageNet-normalized pixels. Without normalization, it would get completely wrong inputs and produce garbage predictions.

**The math it bakes in:**
```
normalized = (pixel_value / 255 - mean) / std

For Red channel:   (R/255 - 0.485) / 0.229
For Green channel: (G/255 - 0.456) / 0.224
For Blue channel:  (B/255 - 0.406) / 0.225
```

By embedding this in the model itself, the Swift code can feed raw `CVPixelBuffer` frames directly from the camera — no math required in iOS code at all.

### Decision 2: ClassifierConfig

```python
classifier_config=ct.ClassifierConfig(class_labels=class_labels)
```

This does two things:
1. Tells Xcode to auto-generate a typed Swift class with `.classLabel` (String) and `.classLabelProbs` ([String: Double]) outputs
2. Labels the 6 output scores with their class names

Without this, the output would just be an unnamed array of 6 floats — you'd have to manually map index 0 → "bathroom" in Swift.

### Decision 3: Float16 Quantization

```python
compute_precision=ct.precision.FLOAT16
```

| | Float32 | Float16 |
|---|---|---|
| Size | ~28 MB | ~14 MB |
| Speed | GPU / CPU | **Neural Engine** |
| Accuracy loss | baseline | negligible (<0.1%) |

Float16 is the key to getting the model to run on the **Apple Neural Engine (ANE)** — the dedicated ML chip that's 10× faster and more energy-efficient than the GPU. The ANE only accepts Float16 operations.

---

## Section 4 — `add_metadata()`

```python
spec         = mlmodel.get_spec()
output_names = [o.name for o in spec.description.output]
```

**Why introspect output names?** Different versions of coremltools rename the output tensors differently (e.g. `classLabelProbs` might become `var_824`). The code reads the actual names from the compiled spec rather than hardcoding them — prevents crashes when the tool version changes.

```python
if feature.type.WhichOneof("Type") == "dictionaryType":
    # This is the probability dictionary → {"bathroom": 0.87, ...}
else:
    # This is the top label string → "bathroom"
```

Adds human-readable descriptions to both outputs — visible in Xcode's model inspector.

---

## The Full Transformation

```
scene_classifier.pt
  (PyTorch weights, Python-dependent, Float32, 6 raw logit outputs)
           ↓  load + rebuild architecture
  PyTorch model in memory
           ↓  wrap with Softmax + torch.jit.trace
  TorchScript (static graph, no Python, Float32, softmax outputs)
           ↓  ct.convert() with ImageType + ClassifierConfig + FLOAT16
  SceneDescriber.mlpackage
  (Apple format, preprocessing embedded, Float16, named outputs,
   runs on Neural Engine, Swift class auto-generated by Xcode)
```

---

## What Xcode Does With the `.mlpackage`

When you drag `SceneDescriber.mlpackage` into Xcode, it automatically generates a Swift class:

```swift
let model = SceneDescriber()
let result = try model.prediction(image: pixelBuffer)

result.classLabel       // → "coffee_shop"
result.classLabelProbs  // → ["coffee_shop": 0.87, "bathroom": 0.04, ...]
```

All the complexity — normalization, softmax, class name mapping — is invisible in Swift because you baked it all in during conversion.
