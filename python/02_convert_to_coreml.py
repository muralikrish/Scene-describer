"""
Step 2: PyTorch → CoreML (.mlpackage)
Converts the trained MobileNetV2 to Apple's format with:
  - Float16 quantization  → 50% smaller, ANE-optimised
  - Embedded preprocessing → no normalization needed in Swift
  - ClassifierConfig      → Xcode auto-generates typed Swift output
"""

import torch
import torch.nn as nn
from torchvision import models
import coremltools as ct
import json
from pathlib import Path

PYTORCH_MODEL_PATH = Path("./scene_classifier.pt")
OUTPUT_MLPACKAGE   = Path("./SceneDescriber.mlpackage")
IMAGE_SIZE         = 224


# ── Reconstruct the architecture and load weights ──────────────────────────────
def load_trained_model(path: Path) -> tuple:
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'.\n"
            "Run 01_train_scene_classifier.py first."
        )

    checkpoint  = torch.load(path, map_location="cpu")
    classes     = checkpoint["classes"]
    num_classes = len(classes)

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()   # ← Critical before tracing

    print(f"Loaded: {num_classes} classes → {classes}")
    return model, list(classes)


# ── Trace to TorchScript ───────────────────────────────────────────────────────
def trace_model(model: nn.Module) -> torch.jit.ScriptModule:
    """
    coremltools requires TorchScript. We use tracing (not scripting) because
    MobileNetV2 has no data-dependent control flow.

    Softmax is wrapped explicitly here because PyTorch 2.8+ with coremltools
    does not reliably apply the softmax from ClassifierConfig, causing raw
    logits (unbounded values) to reach the iOS app instead of probabilities.
    """
    class ModelWithSoftmax(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base    = base
            self.softmax = nn.Softmax(dim=1)
        def forward(self, x):
            return self.softmax(self.base(x))

    wrapped = ModelWithSoftmax(model).eval()
    dummy   = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    traced  = torch.jit.trace(wrapped, dummy)
    print("Traced to TorchScript (with softmax) ✓")
    return traced


# ── Convert to CoreML ─────────────────────────────────────────────────────────
def convert(traced_model, class_labels: list) -> ct.models.MLModel:
    """
    Key decisions:
      ImageType bias/scale  → preprocessing baked in; Swift code stays clean
      ClassifierConfig      → adds softmax + returns (label, probDict)
      FLOAT16               → Neural Engine path, ~2× faster than FLOAT32
    """
    image_input = ct.ImageType(
        name="image",
        shape=(1, 3, IMAGE_SIZE, IMAGE_SIZE),
        # Bake in ImageNet normalisation: pixel → (pixel/255 - mean) / std
        # scale = 1/(255 * ~avg_std),  bias = -mean/std
        scale=1.0 / (255.0 * 0.226),
        bias=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        color_layout=ct.colorlayout.RGB,
    )

    mlmodel = ct.convert(
        traced_model,
        inputs=[image_input],
        classifier_config=ct.ClassifierConfig(class_labels=class_labels),
        compute_precision=ct.precision.FLOAT16,         # ← Quantisation
        minimum_deployment_target=ct.target.iOS16,
    )
    return mlmodel

"""
# ── Metadata ──────────────────────────────────────────────────────────────────
def add_metadata(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    mlmodel.short_description = (
        "Real-time scene classifier for accessibility. "
        "20 semantic categories assist visually impaired users."
    )
    mlmodel.author  = "Manning CoreML Tutorial"
    mlmodel.license = "MIT"
    mlmodel.version = "1.0"
    mlmodel.input_description["image"] = (
        f"RGB image {IMAGE_SIZE}×{IMAGE_SIZE}. Preprocessing is embedded."
    )
    mlmodel.output_description["classLabel"] = "Top-1 scene category."
    mlmodel.output_description["classLabelProbs"] = (
        "All scene categories mapped to confidence scores (0–1)."
    )
    return mlmodel
"""

    # ── Metadata ──────────────────────────────────────────────────────────────────
def add_metadata(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    mlmodel.short_description = (
        "Real-time scene classifier for accessibility. "
        "Scene categories assist visually impaired users."
    )
    mlmodel.author  = "Manning CoreML Tutorial"
    mlmodel.license = "MIT"
    mlmodel.version = "1.0"
    mlmodel.input_description["image"] = (
        f"RGB image {IMAGE_SIZE}×{IMAGE_SIZE}. Preprocessing is embedded."
    )

    # Introspect actual output names — coremltools may rename outputs
    # (e.g. 'classLabelProbs' → 'var_824') depending on the torch version.
    spec         = mlmodel.get_spec()
    output_names = [o.name for o in spec.description.output]
    print(f"   Detected outputs: {output_names}")

    for name in output_names:
        feature = next(o for o in spec.description.output if o.name == name)
        if feature.type.WhichOneof("Type") == "dictionaryType":
            mlmodel.output_description[name] = (
                "All scene categories mapped to confidence scores (0–1)."
            )
        else:
            mlmodel.output_description[name] = "Top-1 scene category."

    return mlmodel


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("CoreML Conversion Pipeline — Scene Describer")
    print("=" * 55)

    print("\n[1/4] Loading PyTorch model…")
    model, class_labels = load_trained_model(PYTORCH_MODEL_PATH)

    print("\n[2/4] Tracing to TorchScript…")
    traced = trace_model(model)

    print("\n[3/4] Converting → CoreML (Float16)…")
    mlmodel = convert(traced, class_labels)

    print("\n[4/4] Writing metadata + saving…")
    mlmodel = add_metadata(mlmodel)
    mlmodel.save(str(OUTPUT_MLPACKAGE))

    print(f"\n✓  Saved: {OUTPUT_MLPACKAGE}")
    print(f"   Input : image ({IMAGE_SIZE}×{IMAGE_SIZE} RGB, preprocessing embedded)")
    print(f"   Output: classLabel (String) + classLabelProbs ([String: Double])")
    print(f"   Classes: {len(class_labels)}")
    print(f"\nNext → drag '{OUTPUT_MLPACKAGE.name}' into your Xcode project navigator.")


if __name__ == "__main__":
    main()
