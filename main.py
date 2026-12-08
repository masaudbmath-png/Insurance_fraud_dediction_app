"""
Insurance Fraud Detection — FastAPI.
Run locally:  uvicorn main:app --reload
Deploy free:  Render (free tier) — see README.
Needs model.pkl + metadata.json in this folder (run train_model.py once).

Example:
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"total_claim_amount": 25000, "policy_annual_premium": 900,
         "days_policy_to_incident": 12, "police_report_available": "NO",
         "num_witnesses": 0, "incident_severity": "Major Damage"}'
Only the fields you send are used; the rest default to training
medians / modes from metadata.json. The 3 engineered features are
recomputed here, exactly as in train_model.py.
"""
import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Insurance Fraud Detection API", version="1.0.0")

model = joblib.load("model.pkl")
with open("metadata.json") as f:
    META = json.load(f)
THRESHOLD = META["best_threshold"]
DEFAULTS = META["defaults"]
FEATURES = META["numeric_features"] + META["categorical_features"]


class Claim(BaseModel):
    # All optional: missing fields fall back to training defaults.
    # Numeric
    age: float | None = None
    customer_tenure_months: float | None = None
    policy_annual_premium: float | None = None
    policy_deductible: float | None = None
    umbrella_limit: float | None = None
    capital_gains: float | None = None
    capital_loss: float | None = None
    num_vehicles_insured: float | None = None
    insured_credit_score: float | None = None
    auto_year: float | None = None
    num_witnesses: float | None = None
    bodily_injuries: float | None = None
    num_vehicles_involved: float | None = None
    days_policy_to_incident: float | None = None
    days_incident_to_claim: float | None = None
    injury_claim: float | None = None
    property_claim: float | None = None
    vehicle_claim: float | None = None
    total_claim_amount: float | None = None
    # Categorical
    gender: str | None = None
    education_level: str | None = None
    occupation: str | None = None
    relationship: str | None = None
    state: str | None = None
    policy_type: str | None = None
    auto_make: str | None = None
    incident_type: str | None = None
    collision_type: str | None = None
    incident_severity: str | None = None
    authorities_contacted: str | None = None
    incident_state: str | None = None
    police_report_available: str | None = None
    property_damage: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"], "threshold": THRESHOLD,
            "roc_auc": META["roc_auc"]}


@app.get("/")
def root():
    return {"message": "Insurance Fraud Detection API — POST /predict, GET /docs for Swagger UI"}


@app.post("/predict")
def predict(claim: Claim):
    data = dict(DEFAULTS)
    for k, v in claim.model_dump(exclude_none=True).items():
        if k != "threshold":
            data[k] = v
    # Engineered features — must match train_model.py
    data["claim_to_premium_ratio"] = (
        float(data["total_claim_amount"]) / float(data["policy_annual_premium"])
    )
    data["is_new_policy"] = int(float(data["days_policy_to_incident"]) < 30)
    data["no_report_no_witness"] = int(
        data["police_report_available"] == "NO" and float(data["num_witnesses"]) == 0
    )
    X = pd.DataFrame([data])[FEATURES]
    proba = float(model.predict_proba(X)[0, 1])
    thr = claim.threshold if claim.threshold is not None else THRESHOLD
    return {
        "fraud_probability": round(proba, 4),
        "is_fraud": bool(proba >= thr),
        "threshold_used": thr,
        "risk": "high" if proba >= thr else ("medium" if proba >= 0.15 else "low"),
        "note": "Flag for human review only — do not auto-deny a claim on this score.",
    }
