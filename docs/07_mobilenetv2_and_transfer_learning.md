# What is MobileNetV2 & Why We Train Again

---

## What is MobileNetV2?

MobileNetV2 is a neural network architecture developed by Google, pre-trained on **ImageNet** — a dataset of **1.2 million images across 1,000 categories** (cats, dogs, cars, furniture, food, etc.). Google spent weeks training it on massive hardware so you don't have to.

Think of it as a network that has already learned to **see** — it can detect edges, corners, textures, shapes, and complex visual patterns from all that training.

---

## Why Train Again If It's Already Trained?

Because the original MobileNetV2 answers the wrong question.

| | Original MobileNetV2 | Your Model |
|---|---|---|
| **Question** | "Is this a cat, car, guitar, or 997 other things?" | "Is this a bathroom, gym, coffee shop, or 5 other scenes?" |
| **Output** | 1,000 classes | 6 classes |
| **Domain** | General objects | Indoor scenes |

The pre-trained model has never seen a "coffee shop" or "elevator" as a category — those aren't in ImageNet.

---

## What Actually Happens — The Two Parts

MobileNetV2 is made of two parts:

```
┌─────────────────────────────────────────────┐
│  BACKBONE (Feature Extractor)               │
│  ~150 layers                                │
│  Learned from 1.2M ImageNet images          │
│  Detects: edges → textures → shapes → parts │
│                                             │
│  → Outputs: 1280 numbers describing the     │
│    visual "essence" of the image            │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│  HEAD (Classifier)                          │
│  1 layer                                    │
│  Originally: 1280 → 1000 (ImageNet classes) │
│  You REPLACE this with: 1280 → 6 (yours)   │
└─────────────────────────────────────────────┘
```

**You freeze the backbone** (don't touch it — keep all that ImageNet knowledge), and **only train the new head** on your 6 scene categories.

---

## The Analogy

Imagine hiring an experienced photographer who has spent years learning how to read light, composition, and detail in photos. You don't re-teach them photography — you just give them a **new checklist**:

> "Instead of identifying 1,000 random objects, I need you to tell me which of these 6 rooms you're looking at."

They use all their existing visual knowledge, just applied to your specific task. That's transfer learning.

---

## Why This Is Powerful

- **You need far fewer images** — hundreds per class instead of millions
- **Training takes minutes/hours** instead of weeks
- **Better accuracy** than training from scratch on a small dataset
- The backbone's visual knowledge transfers perfectly — a "coffee shop" has tables, chairs, warm lighting — features the backbone already knows how to detect
