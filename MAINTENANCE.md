# Maintenance Plan — Customer Churn Model

## 1. When / how to retrain
- **Trigger points:** every quarter, OR whenever test accuracy on fresh data drops
  more than ~5 points below the current 0.7888 baseline, OR whenever the input
  data schema changes (new plan types, new payment methods, etc.).
- **How:** replace `customer_churn_dataset-training-master.csv` with an updated
  export of current customer data, keep the exact same column names, then run:
  ```
  python retrain.py
  ```
  This overwrites `model.pkl`, `encoders.pkl`, `feature_columns.pkl`, and
  `churn_classes.pkl`. Restart the API/Streamlit app afterward to pick up the
  new files.

## 2. What to monitor
- **Data drift:** watch the distribution of `tenure`, `MonthlyCharges`,
  `TotalCharges`, and `Contract` over time (these were the top predictive
  features) — a big shift in their averages vs. training data is a warning sign.
- **Prediction drift:** check `/stats` on the API periodically — if the ratio of
  predicted "Yes" churners suddenly jumps or crashes vs. the training baseline
  (~26.5% churn rate), investigate.
- **Failures:** check `logs/api.log` and `logs/batch.log` for repeated errors
  (usually caused by an unseen category value that the saved `LabelEncoder`
  doesn't recognize — this means new categories appeared in production data).
- **Log files to check regularly:**
  - `logs/predictions.log` — every Streamlit prediction
  - `logs/api.log` — every API request/response and error
  - `logs/batch.log` — batch scoring run results

## 3. Versioning future updates
- Keep each retrained model set in a dated folder, e.g. `models/2026-08-18/`
  containing `model.pkl`, `encoders.pkl`, `feature_columns.pkl`,
  `churn_classes.pkl`, plus a copy of the training CSV used.
- Record in a simple `CHANGELOG.md`: date, data source, accuracy, and any
  pipeline changes (e.g. "added a new payment method category").
- Never overwrite an old model set — point the app/API at the latest folder
  instead, so you can roll back instantly if a new model underperforms.
