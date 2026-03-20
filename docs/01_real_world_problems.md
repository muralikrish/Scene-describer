# Real-World Problems Solvable with the CoreML Workflow

The CoreML workflow (Python training → coremltools conversion → Swift integration) is best suited for problems that require **on-device inference** — where privacy sensitivity, offline requirements, or low-latency demands make a cloud-based approach impractical.

---

## 1. Document Intelligence

**Problem:** A user photographs a stack of paper documents. The app instantly classifies each one (driver's license, passport, pay stub, tax form, utility bill) and routes it to the correct folder — no manual tagging, no cloud upload.

**Why CoreML fits:** Financial and identity documents are too sensitive to send to a server. On-device inference keeps PII local.

**Recommended dataset:** [RVL-CDIP](https://adamharley.com/rvl-cdip/) — 400,000 grayscale document images across 16 classes.

---

## 2. Skin Condition Triage

**Problem:** A user photographs a mole or rash. The app classifies it as benign, suspicious, or urgent, prompting an immediate dermatologist appointment if needed.

**Why CoreML fits:** Medical imagery is HIPAA-sensitive. The Neural Engine runs inference in under 100 ms, giving real-time feedback with the camera still open.

**Recommended dataset:** [ISIC Archive](https://www.isic-archive.com/) — the largest publicly available dermoscopy image collection.

---

## 3. Retail Shelf Audit

**Problem:** A store employee walks the aisle with their iPhone. The app detects which product slots are empty or misplaced and logs restocking tasks automatically.

**Why CoreML fits:** Retail environments often have poor connectivity. Offline-first inference is essential.

**Recommended dataset:** [SKU-110K](https://github.com/eg4000/SKU110K_CVPR19) — densely packed retail shelf images.

---

## 4. Plant Disease Detection

**Problem:** A farmer photographs a crop leaf. The app identifies the disease (e.g., powdery mildew, bacterial blight) and severity, then recommends a treatment — no internet required in a field.

**Why CoreML fits:** Rural environments have no reliable connectivity, and sub-second response time affects triage decisions.

**Recommended dataset:** [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) — 54,000+ images across 38 plant/disease classes.

---

## 5. ★ Accessibility: Real-Time Scene Description *(chosen for this project)*

**Problem:** A visually impaired user points their iPhone at an environment. The app classifies what is in front of them (intersection, restaurant, ATM, crowd) and speaks the result aloud via the device speaker.

**Why CoreML fits:** Cloud round-trip latency (500 ms+) makes this unusable for real-time assistance. The Neural Engine achieves <50 ms, making speech output feel natural and immediate.

**Recommended dataset:** [MIT Places365](http://places2.csail.mit.edu/) — 1.8 million images across 365 scene categories (use a 20-category subset).

---

## 6. Food Logging / Calorie Estimation

**Problem:** A user photographs their plate before eating. The app classifies the dish (pasta carbonara, Caesar salad, burger), estimates portion size, and auto-fills a nutrition log.

**Why CoreML fits:** Privacy (eating habits are personal data), and users want instant feedback before they start eating — no acceptable latency for a round-trip.

**Recommended dataset:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) — 101,000 images across 101 food categories.

---

## Comparison Matrix

| Problem | Dataset Availability | Model Complexity | Privacy Sensitivity | Best for Beginners |
|---|---|---|---|---|
| Document Classification | Good | Low | High | Yes |
| **Scene Description** | **Excellent** | **Low** | **Medium** | **Yes** |
| Plant Disease | Excellent | Low–Medium | Low | Yes |
| Food Logging | Good | Medium | Medium | Yes |
| Retail Shelf Audit | Limited | Medium–High | Low | No |
| Skin Condition | Restricted | High | Very High | No |

---

## Why Scene Description Was Chosen

- The MIT Places365 dataset is publicly available and well-structured
- MobileNetV2 transfer learning is sufficient — no complex architecture needed
- The privacy argument is real: no cloud upload of a user's physical environment
- The output (spoken scene label) is immediately useful and testable
- Maps directly to the three-step CoreML workflow without edge cases
