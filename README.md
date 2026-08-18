# Customer Churn Capstone — Ready to Run

Everything is already trained and saved. Just open this folder in VS Code and run.

## Files
- `customer_churn_dataset-training-master.csv` — the training data (IBM Telco Customer
  Churn dataset, 7043 rows — same schema as your original notebooks)
- `retrain.py` — trains the RandomForest (already run once; re-run any time to refresh)
- `model.pkl`, `encoders.pkl`, `feature_columns.pkl`, `churn_classes.pkl` — the trained
  model artifacts (already generated — Test Accuracy 0.7888, matching your PDF exactly)
- `app.py` — Streamlit app
- `api.py` — FastAPI endpoint
- `batch_score.py` — batch scoring script
- `active_customers_sample.csv` — 15 sample customers you can use to test batch scoring
- `logs/` — prediction/error logs get written here
- `MAINTENANCE.md` — retrain/monitoring/versioning plan

## Run it (open a terminal in this folder in VS Code)

```bash
pip install -r requirements.txt

# Streamlit app
streamlit run app.py

# FastAPI (separate terminal)
uvicorn api:app --reload --port 8000
# docs at http://127.0.0.1:8000/docs

# Batch scoring (needs the API running first, separate terminal)
python batch_score.py active_customers_sample.csv predictions_output.csv
```

Model was verified against your original notebook: Train Accuracy 0.9979,
Test Accuracy 0.7888 — exact match.
