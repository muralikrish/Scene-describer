# Scene Describer — Project Overview

## What is Scene Describer?

An **iOS accessibility app** for visually impaired users. You point your iPhone camera at a room or environment, and the app **automatically announces what it sees** — out loud — in real time. No internet required. Everything runs on-device.

---

## The Problem It Solves

Visually impaired people need to understand their surroundings quickly and privately. Cloud-based solutions are:
- **Too slow** (network round-trip latency)
- **Privacy concerns** (camera frames uploaded to servers)

This app solves both by running the AI model **directly on the iPhone's Neural Engine** — giving results in under 50ms with zero data leaving the device.

---

## What Scenes Can It Recognize?

6 classes, focused on accessibility-critical everyday environments:
1. Bathroom
2. Bus Station
3. Classroom
4. Coffee Shop
5. Elevator
6. Gym

---

## The Full Pipeline (How Data Flows)

There are **two separate phases** — training (done once, on your Mac) and inference (runs live on iPhone).

---

### Phase 1 — Training the Model (Python, on your Mac)

**Script:** `python/01_train_scene_classifier.py`

- Uses **MobileNetV2** — a lightweight neural network pre-trained on 1 million ImageNet images
- The pre-trained backbone already "knows" general visual features (edges, textures, shapes)
- You replace only the final classification layer: the original 1000-class output → your 6 classes
- Train only the new head (backbone stays frozen) — this is called **transfer learning**
- Training dataset: `python/dataset/train/<class_name>/` folders with images
- Validation dataset: `python/dataset/val/<class_name>/` folders
- Runs 10 epochs, uses Apple Silicon GPU (MPS) if available
- Output: `scene_classifier.pt` (the trained weights file, ~8.7MB)

**Why MobileNetV2?**
- Only ~14MB — fits comfortably in an app
- Explicitly optimized for Apple's Neural Engine (ANE)
- Inference under 50ms on iPhone 12+

---

**Script:** `python/02_convert_to_coreml.py`

Converts the PyTorch model to Apple's CoreML format so Xcode and iPhone can use it:

```
scene_classifier.pt  →  TorchScript  →  SceneDescriber.mlpackage
```

Three important optimizations happen during conversion:

1. **Float16 quantization** — halves the model size, routes computation to the Neural Engine
2. **Preprocessing baked in** — ImageNet normalization math is embedded in the model itself, so the Swift code just passes raw camera frames directly
3. **ClassifierConfig** — adds a softmax layer and tells Xcode to auto-generate a typed Swift class with `.classLabel` and `.classLabelProbs` outputs

Output: `SceneDescriber.mlpackage` — dragged directly into Xcode.

---

### Phase 2 — The iOS App (Swift, runs on iPhone)

The app has **3 independent managers** wired together in SwiftUI:

```
Camera → Classifier → Speech
```

**CameraManager**
- Opens the rear camera at 1280×720 @ 30fps
- Delivers raw `CVPixelBuffer` frames (Apple's native pixel format — no conversion overhead)
- Setting `alwaysDiscardsLateVideoFrames = true` ensures the classifier always gets the *freshest* frame, never a stale one
- Runs on a dedicated background thread

**SceneClassifier**
- Receives frames from the camera
- **Throttles to 1 inference per second** — faster would saturate the Neural Engine and outpace the speech output anyway
- Passes frames to Apple's **Vision framework**, which crops and resizes to 224×224 (what the model expects)
- Vision runs the CoreML model on the frame
- If the top prediction confidence is **≥40%**, it publishes the result
- If below 40%, it stays silent — no announcement for uncertain predictions

**SpeechManager**
- Receives the prediction label and confidence score
- **Deduplication:** Won't repeat the same scene within 4 seconds (avoids annoying repetition when you're standing still)
- **Audio ducking:** Automatically lowers music or podcasts while speaking, then restores them
- Speaks at 90% of normal rate (slightly slower for clarity)
- Announces: *"You are likely in a Coffee Shop. 87 percent confidence."*

**ContentView (UI)**
- Shows the live camera feed full-screen
- Overlays a prediction card with the scene name and confidence bar
- Three control buttons: **Mute**, **Replay last announcement**, **Toggle confidence display**
- Wires the pipeline: camera's `onFrame` → classifier's `classify()` → speech's `speak()`

---

## Full Data Flow Summary

```
iPhone Camera (30fps)
     ↓
CameraManager delivers CVPixelBuffer frames
     ↓
SceneClassifier throttles to 1/sec
     ↓
Vision Framework crops & resizes to 224×224
     ↓
CoreML model (MobileNetV2, on Neural Engine)
     ↓
Top prediction + confidence score
     ↓ (only if ≥ 40% confident)
SpeechManager checks deduplication (4s window)
     ↓
AVSpeechSynthesizer speaks aloud
"You are likely in a Coffee Shop. 87 percent confidence."
```

---

## Tech Stack Summary

| Layer | Technology |
|---|---|
| ML Training | Python, PyTorch, MobileNetV2 |
| Model Conversion | coremltools, TorchScript |
| On-device inference | CoreML, Apple Vision framework |
| Hardware acceleration | Apple Neural Engine (ANE) |
| Camera | AVFoundation (AVCaptureSession) |
| Speech | AVSpeechSynthesizer |
| UI | SwiftUI |
| Model format | .mlpackage |

---

## Key Design Decisions

1. **On-device only** — privacy + speed, no cloud dependency
2. **Transfer learning** — didn't train from scratch; leveraged ImageNet pre-training
3. **Float16 quantization** — 50% smaller model, routes to Neural Engine automatically
4. **Preprocessing baked into the model** — Swift code stays clean, normalization is the model's job
5. **40% confidence threshold** — silence is better than a wrong announcement
6. **4-second deduplication** — prevents the app from being annoying when stationary
7. **1fps throttle** — matches human speech pacing, conserves battery
