# Implementation Guide: Real-Time Scene Describer (CoreML + iOS)

This document covers the complete implementation of the Scene Describer app — a real-time accessibility tool that classifies a user's surroundings and speaks the result aloud. It follows the three-step CoreML deployment workflow.

## Demo

[![Scene Describer Demo](https://img.youtube.com/vi/BLjqw0zvxbg/0.jpg)](https://youtube.com/shorts/BLjqw0zvxbg?feature=share)

---

## Project Structure

```
Manning-Project/
├── docs/                          ← Markdown documentation (this folder)
├── python/
│   ├── requirements.txt           ← Python dependencies
│   ├── 01_train_scene_classifier.py   ← Step 1: Train MobileNetV2
│   └── 02_convert_to_coreml.py       ← Step 2: Export to .mlpackage
└── ios/
    └── SceneDescriber/
        ├── SceneDescriberApp.swift    ← App entry point
        ├── ContentView.swift          ← Main SwiftUI view
        ├── Info.plist                 ← Camera + speech permissions
        ├── Camera/
        │   ├── CameraManager.swift    ← AVCaptureSession wrapper
        │   └── CameraPreviewView.swift ← UIViewRepresentable bridge
        ├── ML/
        │   └── SceneClassifier.swift  ← Vision + CoreML pipeline
        └── Speech/
            └── SpeechManager.swift    ← AVSpeechSynthesizer wrapper
```

---

## The Three-Step CoreML Workflow

### Step 1 — Model Creation (Python)

**File:** `python/01_train_scene_classifier.py`

#### What it does

Trains a **MobileNetV2** image classifier using PyTorch transfer learning on 20 accessibility-focused scene categories.

#### Why MobileNetV2

| Property | Value |
|---|---|
| Model size | ~14 MB |
| Inference speed | <50 ms on iPhone 12+ Neural Engine |
| ImageNet pretrained | Yes — strong feature extraction from day one |
| ANE optimized | Explicitly — Apple designed ANE for this architecture |

#### Architecture change

The original MobileNetV2 has a 1000-class ImageNet head. We replace it with a 20-class scene head:

```python
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(1280, num_classes),   # 1280 = MobileNetV2 feature width
)
```

With `FREEZE_BACKBONE = True`, only this final layer trains. The backbone's pretrained weights are frozen — this means you need far less data and far less training time.

#### 20 Scene Categories

```
intersection   restaurant    supermarket   atm
hospital       park          office        library
coffee_shop    bus_station   parking_lot   staircase
elevator       bathroom      kitchen       living_room
gym            pharmacy      classroom     street
```

#### Training loop highlights

- **Optimizer:** Adam with weight decay (`1e-4`) to prevent overfitting
- **Scheduler:** `StepLR` — halves the learning rate every 3 epochs
- **Best checkpoint:** Only the weights with the highest validation accuracy are saved
- **Device priority:** Apple Silicon MPS → CUDA → CPU

#### Output files

| File | Description |
|---|---|
| `scene_classifier.pt` | PyTorch checkpoint with weights + class list |
| `class_labels.json` | Index → class name mapping |

---

### Step 2 — Conversion & Optimization (Python → CoreML)

**File:** `python/02_convert_to_coreml.py`

#### The conversion pipeline

```
PyTorch model (.pt)
       │
       ▼  torch.jit.trace()
TorchScript (.pts)
       │
       ▼  coremltools.convert()
CoreML model (.mlpackage)
  ├── Float16 quantized
  ├── Preprocessing embedded
  └── ClassifierConfig applied
```

#### Key conversion decisions

**Float16 Quantization**  
```python
compute_precision=ct.precision.FLOAT16
```
- Shrinks model from ~28 MB → ~14 MB
- Routes computation to the Neural Engine (ANE)
- Negligible accuracy loss for scene classification

**Embedded Preprocessing**  
```python
image_input = ct.ImageType(
    scale=1.0 / (255.0 * 0.226),
    bias=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    color_layout=ct.colorlayout.RGB,
)
```
ImageNet normalization is baked into the model. The Swift side passes a raw camera frame — no math required.

**ClassifierConfig**  
```python
classifier_config=ct.ClassifierConfig(class_labels=class_labels)
```
Adds a softmax output layer and tells Xcode the model is a classifier. Xcode auto-generates a Swift class with a typed `classLabel: String` output.

#### Output

| File | Description |
|---|---|
| `SceneDescriber.mlpackage` | Apple-native model, drag into Xcode |

---

### Step 3 — iOS Integration (Swift)

**Location:** `ios/SceneDescriber/`

The iOS app is built with SwiftUI and wires three independent managers together.

#### Data flow diagram

```
Camera frame (CVPixelBuffer)
        │
        ▼
 CameraManager.onFrame ─────────────────► frameQueue
        │                                      │
        ▼                                      ▼
SceneClassifier.classify()      VNImageRequestHandler.perform()
        │                                      │
        │                         [centerCrop → 224×224 resize]
        │                                      │
        ▼                                      ▼
  VNCoreMLRequest          SceneDescriber.mlpackage (ANE, Float16)
        │                                      │
        ▼                                      ▼
handleResults()  ◄──── VNClassificationObservation (label, confidence)
        │
        │  DispatchQueue.main.async
        ▼
currentPrediction @Published
        │
        ├──► ContentView re-renders prediction card
        │
        └──► SpeechManager.speak() → AVSpeechSynthesizer → speaker
```

#### `CameraManager.swift`

Owns the `AVCaptureSession`. Key decisions:

- **`kCVPixelFormatType_32BGRA`** — Vision's native pixel format. Zero conversion overhead.
- **`alwaysDiscardsLateVideoFrames = true`** — Guarantees the freshest frame is processed. Older frames are dropped rather than queued.
- **`videoOrientation = .portrait`** — Locks orientation so Vision receives correctly-oriented frames without needing EXIF correction.

#### `CameraPreviewView.swift`

A `UIViewRepresentable` bridge. Hosts `AVCaptureVideoPreviewLayer` inside SwiftUI by wrapping it in a `UIView` subclass that pins the layer to its bounds in `layoutSubviews()`.

#### `SceneClassifier.swift`

Wraps `VNCoreMLModel` + `VNCoreMLRequest`. Key decisions:

- **`inferenceInterval = 1.0s`** — Runs inference at most once per second. Matches the speech synthesizer's natural pacing and prevents ANE saturation.
- **`confidenceThreshold = 0.40`** — Predictions below 40% confidence are silently discarded. Prevents low-confidence guesses from being spoken aloud.
- **`imageCropAndScaleOption = .centerCrop`** — Vision crops the centre square from the camera frame before resizing to 224×224. Matches the `CenterCrop` used in training's validation transforms.
- **`computeUnits = .all`** — Priority order: ANE → GPU → CPU. The model always runs on the fastest available hardware.

#### `SpeechManager.swift`

Wraps `AVSpeechSynthesizer`. Key decisions:

- **`repeatInterval = 4.0s`** — The same scene label won't be re-announced within 4 seconds. Prevents a stationary user from hearing the same announcement on repeat.
- **`.duckOthers`** — Background audio (music, podcasts) is lowered while speech plays, then restored. Standard iOS accessibility behaviour.
- **`rate = defaultRate × 0.9`** — Slightly slower than default for clarity.

#### `ContentView.swift`

Three controls on the bottom bar:

| Button | Action |
|---|---|
| Speaker icon | Mute / unmute speech |
| Counterclockwise arrow | Replay last spoken description |
| Chart bar icon | Toggle confidence bar visibility |

The confidence bar changes colour based on the score:
- **Green** — ≥75% confidence
- **Yellow** — 50–74%
- **Orange** — 40–49%

#### `Info.plist` required keys

```xml
<key>NSCameraUsageDescription</key>
<string>Scene Describer uses the camera to identify your surroundings and describe them aloud.</string>

<key>NSSpeechRecognitionUsageDescription</key>
<string>Scene Describer announces scene information using on-device text-to-speech.</string>
```

---

## Design Decisions Summary

| Decision | Reason |
|---|---|
| MobileNetV2 backbone | <14 MB, ANE-optimized, <50 ms on iPhone 12+ |
| Float16 quantization | 50% smaller, same ANE execution path, negligible accuracy loss |
| Preprocessing embedded in model | Swift code requires zero normalization math |
| `alwaysDiscardsLateVideoFrames` | Fresh frame always processed; no memory accumulation |
| 1-second inference throttle | Matches speech pacing; avoids overwhelming the ANE |
| 40% confidence threshold | Suppresses uncertain predictions from being spoken |
| 4-second repeat suppression | Same scene won't be announced on every inference cycle |
| Vision framework (not raw CoreML) | Handles resize, crop, orientation, and CVPixelBuffer conversion automatically |
