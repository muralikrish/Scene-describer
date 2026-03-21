# Adding Research Metrics and Graphs to the Training Script

## What Was Changed

Two files were updated to produce publication-ready metrics and graphs automatically after every training run.

---

## `requirements.txt` — Two New Dependencies

```
scikit-learn>=1.3.0
matplotlib>=3.8.0
```

Install them before re-running training:

```bash
cd python
pip install scikit-learn matplotlib
```

---

## `01_train_scene_classifier.py` — What Was Added

### New Imports

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display needed (works on all machines)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
```

`matplotlib.use("Agg")` is important — it tells matplotlib to write to files instead of trying to open a GUI window. This means the script works on headless servers (cloud, CI) as well as your local machine.

### New Config Variable

```python
RESULTS_DIR = Path("./results")
```

All output files (graphs, reports, JSON) are saved here. The folder is created automatically at the end of training.

---

### New Functions

#### `get_all_predictions(model, loader, device)`
Runs the best model over the entire validation set in one pass and returns two lists: `all_labels` (true) and `all_preds` (predicted). These lists are reused for every sklearn metric so the model only evaluates the dataset once.

#### `plot_training_curves(history, save_dir)`
- Produces a **side-by-side** figure: Loss vs Epoch (left) and Accuracy vs Epoch (right)
- Both plots have Train and Val lines so overfitting is immediately visible
- Saved as `results/training_curves.png`

#### `plot_confusion_matrix(cm, class_names, save_dir)`
- Produces an annotated heatmap using `imshow` with a "Blues" colormap
- Each cell contains the raw count; white text on dark cells, black text on light cells
- Saved as `results/confusion_matrix.png`

#### `plot_per_class_metrics(report_dict, class_names, save_dir)`
- Produces a **grouped bar chart** with three bars per class: Precision, Recall, F1
- Y-axis is 0–1.0 (proportion, not percentage)
- Saved as `results/per_class_metrics.png`

---

### Changes to `main()` — End of Training

After the epoch loop and summary table, the script now:

1. Loads the best checkpoint (same as before)
2. Calls `per_class_accuracy()` (visual bar chart in the terminal — same as before)
3. Calls `get_all_predictions()` once — produces `all_labels` / `all_preds`
4. Calls `classification_report()` twice:
   - Once for the printable text string (also saved to `results/classification_report.txt`)
   - Once with `output_dict=True` for the bar chart
5. Saves `history` list to `results/training_history.json`
6. Generates and saves all three PNG graphs

---

## Output Files After Training

All outputs land in `python/results/`:

| File | Contents | Use in paper |
|------|---------|-------------|
| `training_curves.png` | Loss & accuracy vs epoch (Train/Val) | Figure: convergence and overfitting |
| `confusion_matrix.png` | 6×6 annotated heatmap | Figure: which classes are confused |
| `per_class_metrics.png` | Grouped bar chart (P/R/F1 per class) | Figure: per-class performance |
| `classification_report.txt` | Full precision/recall/F1 table + macro avg | Table in paper |
| `training_history.json` | Raw epoch numbers | Regenerate any plot later |

---

## Example Terminal Output at End of Training

```
Loading best model for final evaluation...

  Per-class accuracy (validation):
    bathroom        ████████████████░░░░ 82.0%  (41/50)
    bus_station     ██████████████░░░░░░ 70.0%  (35/50)
    classroom       ██████████████████░░ 90.0%  (45/50)
    coffee_shop     ████████████░░░░░░░░ 62.0%  (31/50)
    elevator        ████████████████████ 96.0%  (48/50)
    gym             ██████████████████░░ 88.0%  (44/50)

  Classification Report:
                 precision    recall  f1-score   support
       bathroom       0.84      0.82      0.83        50
    bus_station       0.74      0.70      0.72        50
      classroom       0.88      0.90      0.89        50
    coffee_shop       0.67      0.62      0.64        50
       elevator       0.94      0.96      0.95        50
            gym       0.91      0.88      0.89        50
       accuracy                           0.81       300
      macro avg       0.83      0.81      0.82       300
   weighted avg       0.83      0.81      0.82       300

  Saved → results/classification_report.txt
  Saved → results/training_history.json

Generating research plots...
  Saved → results/training_curves.png
  Saved → results/confusion_matrix.png
  Saved → results/per_class_metrics.png

All results saved to results/
```
