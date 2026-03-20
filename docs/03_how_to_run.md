# How to Run the Scene Describer Project

This guide walks through every step from a fresh checkout to a working app on an iPhone.

---

## Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.10+ | `brew install python` |
| PyTorch | 2.1+ | via `pip` (below) |
| coremltools | 7.1+ | via `pip` (below) |
| Xcode | 15+ | Mac App Store |
| iPhone | iOS 16+ | Physical device or Simulator |

---

## Step 1: Set Up the Python Environment

```bash
cd Manning-Project/python

# Create an isolated virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

**Verify the install:**
```bash
pip list | grep -E "torch|coremltools"
```
Expected output:
```
coremltools    7.x.x
torch          2.x.x
torchvision    0.x.x
```

---

## Step 2: Prepare the Dataset

Download the **MIT Places365 Small (256×256)** subset:

```bash
# From inside Manning-Project/python/
mkdir -p dataset/train dataset/val
```

Arrange images with this exact folder structure:

```
python/dataset/
├── train/
│   ├── restaurant/
│   │   ├── img_001.jpg
│   │   ├── img_002.jpg
│   │   └── ...          (aim for 500–1000 images per class)
│   ├── park/
│   ├── street/
│   └── ...              (repeat for all 20 categories)
└── val/
    ├── restaurant/
    │   └── ...          (aim for 100–200 images per class)
    └── ...
```

> **Folder names must exactly match** the `SCENE_CATEGORIES` list in `01_train_scene_classifier.py`:
> `intersection`, `restaurant`, `supermarket`, `atm`, `hospital`, `park`, `office`, `library`, `coffee_shop`, `bus_station`, `parking_lot`, `staircase`, `elevator`, `bathroom`, `kitchen`, `living_room`, `gym`, `pharmacy`, `classroom`, `street`

---

## Step 3: Train the Model

```bash
# Still inside Manning-Project/python/ with .venv active
python 01_train_scene_classifier.py
```

**What to watch in the output:**

```
Device: mps                        ← Apple Silicon GPU (fast)
Train: 14000 samples | Val: 3000 samples
Classes (20): ['atm', 'bathroom', ...]

Epoch 1/10
  Batch 20/437 | Loss: 1.8432 | Acc: 42.3%
  Batch 40/437 | Loss: 1.4211 | Acc: 58.1%
  ...
  Train: loss=0.9234 acc=71.2% | Val: loss=0.8891 acc=73.4% | Time: 142s
  ✓ New best saved (73.4%)
```

- `Device: mps` = training on Apple Silicon GPU (fast). `cpu` = slow but works.
- `✓ New best saved` confirms the checkpoint is being updated each time validation accuracy improves.
- Expect **70–85% validation accuracy** after 10 epochs with a representative dataset subset.

**Outputs produced in `python/`:**

| File | Description |
|---|---|
| `scene_classifier.pt` | Trained PyTorch weights + class list |
| `class_labels.json` | Index → class name mapping |

---

## Step 4: Convert to CoreML

```bash
python 02_convert_to_coreml.py
```

**Expected output:**
```
===================================================
CoreML Conversion Pipeline — Scene Describer
===================================================

[1/4] Loading PyTorch model…
Loaded: 20 classes → ['atm', 'bathroom', ...]

[2/4] Tracing to TorchScript…
Traced to TorchScript ✓

[3/4] Converting → CoreML (Float16)…

[4/4] Writing metadata + saving…

✓  Saved: SceneDescriber.mlpackage
   Input : image (224×224 RGB, preprocessing embedded)
   Output: classLabel (String) + classLabelProbs ([String: Double])
   Classes: 20

Next → drag 'SceneDescriber.mlpackage' into your Xcode project navigator.
```

**Sanity check — inspect the model spec:**
```python
import coremltools as ct
m = ct.models.MLModel("SceneDescriber.mlpackage")
print(m.get_spec().description)
```
You should see:
- `input: image` with shape `[1, 3, 224, 224]`
- `output: classLabel` (string)
- `output: classLabelProbs` (dictionary)

**Output produced:**

| File | Description |
|---|---|
| `SceneDescriber.mlpackage` | Apple-native model, ready for Xcode |

---

## Step 5: Create the Xcode Project

### Option A — Automated (XcodeGen)

```bash
brew install xcodegen
cd Manning-Project
./setup_xcode_project.sh
```

### Option B — Manual (Xcode UI)

1. Open Xcode → **File → New → Project**
2. Choose: **iOS → App**
3. Fill in:
   - Product Name: `SceneDescriber`
   - Bundle ID: `com.manning.scenedescriber`
   - Interface: `SwiftUI`
   - Language: `Swift`
4. Save into: `Manning-Project/ios/`
5. Delete the auto-generated `ContentView.swift` placeholder
6. In the Project Navigator: right-click → **Add Files to "SceneDescriber"** → select all `.swift` files from `ios/SceneDescriber/`
7. Add the `Info.plist` keys (camera + speech permissions)

---

## Step 6: Add the CoreML Model to Xcode

1. In Finder, locate `python/SceneDescriber.mlpackage`
2. Drag it into the **Xcode Project Navigator** (below the Swift files)
3. In the dialog: check **"Copy items if needed"** and **"Add to target: SceneDescriber"**
4. Click the `.mlpackage` in the navigator — Xcode shows the model inspector:
   - **Inputs:** `image` (Color Image, 224 × 224)
   - **Outputs:** `classLabel` (String), `classLabelProbs` (Dictionary)
   - Xcode auto-generates the `SceneDescriber` Swift class — this is what `SceneClassifier.swift` uses.

---

## Step 7: Run on Device

1. Connect your iPhone via USB
2. In Xcode: **Signing & Capabilities** → set Team (free Apple ID works — see deployment options doc)
3. Select your iPhone in the toolbar destination picker
4. Press **Cmd+R** (or the ▶ Run button)

**What to check on device:**

| Check | Expected |
|---|---|
| Camera permission prompt | Appears on first launch |
| Header status dot | Turns **green** once model loads (~1 second) |
| Point at a restaurant | Card shows `Restaurant` + confidence % |
| App speaks aloud | *"You are likely in a Restaurant. 87 percent confidence."* |
| Mute button | Silences future announcements |
| Replay button | Re-speaks the current label |
| Confidence bar colour | Green ≥75%, Yellow 50–74%, Orange 40–49% |

---

## Running on the iOS Simulator (No iPhone)

The Simulator has no camera. The camera preview will be black and the prediction card will show "Scanning scene…" indefinitely. However, you can verify:

- The app builds without errors
- The model loads (status dot turns green)
- The UI layout is correct
- Buttons respond correctly

**To test classification in the Simulator,** temporarily add a static test image to the project named `test_scene.jpg` and call:

```swift
// Add temporarily to SceneClassifier for Simulator testing
func classifyTestImage() {
    guard let image   = UIImage(named: "test_scene"),
          let cgImage = image.cgImage,
          let request = classificationRequest else { return }
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try? handler.perform([request])
}
```

Call `classifier.classifyTestImage()` from `ContentView.onAppear` during Simulator testing.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Dataset not found` error in training | `dataset/` folder missing or misspelled | Check folder names match `SCENE_CATEGORIES` exactly |
| `FileNotFoundError` in conversion | `scene_classifier.pt` missing | Run training script first |
| Status dot stays orange | `.mlpackage` not added to Xcode target | Re-add with target membership checked |
| App crashes on launch | Missing `Info.plist` permission keys | Add `NSCameraUsageDescription` key |
| `Device: cpu` during training | MPS not available | Normal on Intel Mac; training will be slower |
| No speech output | Audio session conflict | Check silent mode switch on iPhone |
