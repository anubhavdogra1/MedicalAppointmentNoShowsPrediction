# Medical Appointment No-Show Prediction

A classification model that predicts whether a patient will miss a scheduled medical appointment, built on the [Kaggle "Medical Appointment No Shows" dataset](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (~110,000 appointments from Brazilian public health clinics, 2016).

## Problem

Roughly 20% of scheduled appointments end in a no-show, creating operational waste for clinics. This project builds a model that flags high-risk appointments so clinics can intervene (extra reminders, over-booking, schedule changes).

## Dataset

110,527 rows × 14 columns. Key fields:

| Field | Description |
|---|---|
| `ScheduledDay`, `AppointmentDay` | Timestamps for booking and the appointment itself |
| `Age`, `Gender`, `Neighbourhood` | Patient demographics |
| `Scholarship`, `Hypertension`, `Diabetes`, `Alcoholism`, `Handicap` | Medical / social flags |
| `SMS_received` | Whether a reminder SMS was sent |
| `No-show` | **Target.** `"Yes"` = patient missed the appointment |

## Approach

The pipeline follows a standard classical-ML workflow:

1. **Load & clean** — rename typo'd columns (`Hipertension`, `Handcap`, `No-show`), drop one row with `Age = -1`, convert the target to 0/1.
2. **Feature engineering from dates** — derive `WaitDays` (days between booking and appointment) and `AppointmentWeekday`. `WaitDays` turned out to be the strongest single predictor: no-show rate climbs from ~5% for same-day appointments to ~30%+ for 30+ day waits.
3. **Encode categoricals** — binary-encode `Gender`; drop ID columns.
4. **Stratified 80/20 train/test split** — preserves the ~20% no-show rate in both sets.
5. **Baseline: Logistic Regression** — with `StandardScaler`. At the default 0.5 threshold, the imbalance caused near-zero recall on the minority class.
6. **Address imbalance** — `class_weight="balanced"` lifted NoShow recall from ~0 to ~0.6 at the cost of raw accuracy.
7. **Nonlinear model: Gradient Boosting** — `GradientBoostingClassifier` with `compute_sample_weight("balanced", ...)` for imbalance handling.
8. **Upgraded to `HistGradientBoostingClassifier`** — faster training, native `class_weight="balanced"`, and marginally better ROC-AUC.
9. **Permutation importance** — model-agnostic feature ranking. `WaitDays`, `Age`, and `SMSReceived` dominate.
10. **Diagnostic visualizations** — class distribution, ROC curve, precision-recall curve, confusion matrix.

## Results

| Model | ROC-AUC | NoShow Recall | NoShow Precision |
|---|---|---|---|
| Logistic Regression (balanced) | ~0.72 | ~0.60 | ~0.30 |
| Gradient Boosting (balanced) | ~0.72 | ~0.60 | ~0.30 |
| **HistGradientBoosting (balanced)** | **~0.73** | **~0.60** | **~0.30** |

Key takeaways:

- The dataset has a hard ceiling around **ROC-AUC ~0.74** for this feature set — consistent with published Kaggle results. Further gains require engineered features like per-patient history or neighborhood target encoding.
- **Accuracy is misleading on imbalanced data.** A naive "always predict Show" classifier hits 80% accuracy while being operationally useless. Precision, recall, and ROC-AUC are the metrics that matter here.
- **Threshold tuning** is as important as model choice — a clinic can slide the decision threshold to match its actual capacity to call flagged patients.

## Visualizations

<table>
  <tr>
    <td align="center">
      <img src="images/class_distribution.png" alt="Class distribution" width="100%"><br>
      <sub><b>Class distribution</b> — ~80% Show vs. ~20% NoShow, the imbalance that drives model choice and metric selection.</sub>
    </td>
    <td align="center">
      <img src="images/roc_curve.png" alt="ROC curve" width="100%"><br>
      <sub><b>ROC curve</b> — HistGradientBoosting achieves ROC-AUC ~0.73, near the known ceiling for this feature set.</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="images/pr_curve.png" alt="Precision-Recall curve" width="100%"><br>
      <sub><b>Precision–Recall curve</b> — the more informative view under class imbalance; shows the precision/recall trade-off as the threshold moves.</sub>
    </td>
    <td align="center">
      <img src="images/confusion_matrix.png" alt="Confusion matrix" width="100%"><br>
      <sub><b>Confusion matrix</b> — at the default threshold, the balanced model catches the majority of no-shows at the cost of more false positives.</sub>
    </td>
  </tr>
</table>

## Repository contents

```
MedApptNoShows.csv         Source dataset (Kaggle)
MedApptNoShows.ipynb       Full walkthrough notebook
noshow_gbm.joblib          Trained GradientBoostingClassifier
noshow_histgbm.joblib      Trained HistGradientBoostingClassifier (primary model)
generate_plots.py          Regenerates the diagnostic plots in images/
images/                    Rendered plots embedded in this README
requirements.txt           Python dependencies
```

## How to run

```bash
# 1. Clone the repo and enter it
git clone https://github.com/anubhavdogra1/MedicalAppointmentNoShowsPrediction
cd MedicalAppointmentNoShows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook MedApptNoShows.ipynb
```

To use the trained model directly:

```python
import joblib
model = joblib.load("noshow_histgbm.joblib")
# model.predict_proba(new_X)[:, 1]  →  probability of no-show
```

## License

MIT.
