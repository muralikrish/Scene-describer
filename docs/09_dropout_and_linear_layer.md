# Understanding `model.classifier` — Dropout & Linear Layer

## The Code

```python
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, num_classes),  # 1280 → 6
)
```

This replaces MobileNetV2's original final layer (which outputs 1000 ImageNet classes) with your own 2-layer head that outputs 6 scene classes.

---

## `nn.Sequential`

Just a container that runs layers **in order**, one after another. Input goes into the first layer, output of the first layer goes into the second layer.

```
1280 numbers → [Dropout] → [Linear] → 6 numbers
```

---

## Layer 1: `nn.Dropout(p=0.2)`

### What it physically does

During each training forward pass, it randomly picks 20% of the 1280 incoming numbers and **sets them to zero**. Different neurons are zeroed each time — it's random every batch.

```
Before Dropout:  [0.8, 1.2, 0.3, 0.9, 0.5, 1.1, ...]  ← 1280 values
After Dropout:   [0.8, 0.0, 0.3, 0.0, 0.5, 0.0, ...]  ← ~256 randomly zeroed
```

### Why this prevents overfitting

**Overfitting** = the model memorizes the training images instead of learning general patterns. It gets 99% on training data but fails on new images it hasn't seen.

Imagine studying for an exam by memorizing *"Question 3 always has answer B"* — that's overfitting. You learned the specific data, not the concept.

Dropout forces the model to **never rely on any specific neuron being available**. Because any neuron might be zeroed out on any given pass, the model must spread its learning across many neurons. It can't say *"neuron 47 always tells me it's a coffee shop"* — neuron 47 might be gone this batch.

The result: every neuron learns to be **independently useful**, making the whole network more robust.

### Important: Dropout is ONLY active during training

```python
model.train()  # Dropout ON  — random zeroing during training
model.eval()   # Dropout OFF — all 1280 neurons active during inference
```

During prediction on your iPhone, all neurons contribute. Dropout only acts as a training regularizer.

**The analogy:** Like studying for an exam while randomly ignoring 20% of your notes each time — forces you to truly understand the material rather than memorizing specific patterns.

---

## Layer 2: `nn.Linear(1280, 6)`

### What it physically does

A fully connected layer. Every one of the 1280 inputs is connected to every one of the 6 outputs.

Mathematically:
$$output = W \cdot input + b$$

Where:
- $W$ = a weight matrix of shape **[6 × 1280]** — 7,680 learnable numbers
- $b$ = a bias vector of shape **[6]** — 6 learnable numbers
- Total: **7,686 trainable parameters** — the only weights being updated during training

```
Input:  [x₁, x₂, x₃, ... x₁₂₈₀]   ← 1280 feature values from backbone

Output: [score_bathroom,
         score_bus_station,
         score_classroom,
         score_coffee_shop,
         score_elevator,
         score_gym]                  ← 6 raw scores (logits)
```

Each output score is the dot product of its row in W with the full input vector. The model learns: *"if these specific backbone features are active, raise the coffee_shop score."*

### Why 1280?

That's the fixed output width of MobileNetV2's backbone — it always compresses any image down to 1280 numbers representing what it "sees." You can't change this without redesigning the backbone.

### The scores are NOT probabilities yet

The 6 outputs are raw **logits** (unbounded numbers, can be negative). `CrossEntropyLoss` during training and `softmax` during inference convert them to probabilities that sum to 1.

---

## The Full Picture

```
Camera frame
     ↓
MobileNetV2 backbone (FROZEN — 3.4M parameters, unchanged)
     ↓
1280 visual feature values
     ↓
Dropout (zeros 20% during training only)
     ↓
Linear 1280 → 6  (TRAINABLE — only 7,686 parameters)
     ↓
[0.12, 0.04, 0.67, 0.08, 0.05, 0.04]  ← raw scores (logits)
     ↓
Softmax
     ↓
[12%, 4%, 67%, 8%, 5%, 4%]  ← probabilities
     ↓
"classroom — 67% confidence"
```

---

## Why This Design is Smart

| | Training from scratch | Transfer learning (this approach) |
|---|---|---|
| Parameters to learn | ~3.4 million | **7,686** |
| Images needed | Millions | Hundreds per class |
| Training time | Days/weeks | Minutes |
| Risk of overfitting | Very high | Low |

You're essentially saying: *"The backbone already knows how to see the world — I just need to teach it a new 6-answer quiz."* The Linear layer is that quiz scorer, and Dropout makes sure it learns the concepts rather than cheat off specific neurons.
