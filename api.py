"""
FastAPI churn prediction endpoint.
Run: uvicorn api:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs
"""
import logging
from datetime import datetime
from typing import Dict, Union

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")
feature_columns = joblib.load("feature_columns.pkl")
churn_classes = joblib.load("churn_classes.pkl")

logging.basicConfig(
    filename="logs/api.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

app = FastAPI(title="Customer Churn Prediction API")

# stats kept in memory for the /stats endpoint (simple, no DB)
stats = {"total_predictions": 0, "churn_yes": 0, "churn_no": 0, "errors": 0}


class CustomerData(BaseModel):
    data: Dict[str, Union[str, int, float]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def get_stats():
    return stats


@app.post("/predict")
def predict(payload: CustomerData):
    try:
        row = {}
        for col_name in feature_columns:
            if col_name not in payload.data:
                raise ValueError(f"Missing required field: {col_name}")
            val = payload.data[col_name]
            if col_name in encoders:
                val = encoders[col_name].transform([str(val)])[0]
            row[col_name] = val

        X_new = pd.DataFrame([row])[feature_columns]
        pred = int(model.predict(X_new)[0])
        proba = model.predict_proba(X_new)[0].tolist()
        label = churn_classes[pred]

        stats["total_predictions"] += 1
        stats["churn_yes" if label == "Yes" else "churn_no"] += 1

        logging.info(f"prediction=OK input={payload.data} result={label} proba={proba}")
        return {"churn_prediction": label, "probability": proba[pred]}

    except Exception as e:
        stats["errors"] += 1
        logging.error(f"prediction=FAILED input={payload.data} error={str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
