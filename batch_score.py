"""
Batch scoring: reads active customers from a CSV, calls the running API
once per customer, writes predictions to an output CSV.

Prerequisite: api.py must already be running (uvicorn api:app --port 8000)

USAGE:
    python batch_score.py active_customers.csv predictions_output.csv
"""
import sys
import logging
import requests
import pandas as pd
import joblib

API_URL = "http://127.0.0.1:8000/predict"

logging.basicConfig(
    filename="logs/batch.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def main(input_csv, output_csv):
    feature_columns = joblib.load("feature_columns.pkl")
    df = pd.read_csv(input_csv)

    results = []
    for i, row in df.iterrows():
        record = {col: row[col] for col in feature_columns if col in df.columns}
        try:
            resp = requests.post(API_URL, json={"data": record}, timeout=10)
            resp.raise_for_status()
            result = resp.json()
            results.append({**record, "churn_prediction": result["churn_prediction"],
                             "probability": result["probability"]})
            logging.info(f"row={i} OK result={result}")
        except Exception as e:
            results.append({**record, "churn_prediction": "ERROR", "probability": None})
            logging.error(f"row={i} FAILED error={str(e)}")

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    print(f"Scored {len(out_df)} customers -> {output_csv}")
    print(f"Errors: {(out_df['churn_prediction'] == 'ERROR').sum()}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python batch_score.py <input_csv> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
