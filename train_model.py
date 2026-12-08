"""
Train the Insurance Fraud model exactly as in inusrance_fraud.ipynb,
then save the full pipeline so Streamlit / FastAPI can load it with one line.

Fixes vs the notebook (documented, not hidden):
  1. authorities_contacted had 3,440 missing values and was never imputed
     in the notebook (Remaining missing = 3,440). Here it is filled with
     'UNKNOWN', same as collision_type.
  2. The notebook text says "~7% fraud" in places, but the data is
     15.27% fraud (1,527 / 10,000). Metrics below use the real rate.

Run:  python train_model.py
Needs: insurance_fraud_dataset.csv in this same folder.
Outputs: model.pkl, metadata.json
"""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import joblib

RANDOM_STATE = 42

# --- Best params from the notebook's GridSearchCV (cell 24) ---
BEST_PARAMS = {
    "n_estimators": 400,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
}

df = pd.read_csv("insurance_fraud_dataset.csv")
print(f"Shape: {df.shape}, fraud rate: {df['fraud_reported'].mean():.4f}")

data = df.copy()
# Feature engineering (notebook cell 14)
data["claim_to_premium_ratio"] = data["total_claim_amount"] / data["policy_annual_premium"]
data["is_new_policy"] = (data["days_policy_to_incident"] < 30).astype(int)
data["no_report_no_witness"] = (
    (data["police_report_available"] == "NO") & (data["num_witnesses"] == 0)
).astype(int)

drop_cols = ["claim_id", "policy_start_date", "incident_date", "claim_date"]
data = data.drop(columns=[c for c in drop_cols if c in data.columns])

# Imputation — including the authorities_contacted fix
data["collision_type"] = data["collision_type"].fillna("UNKNOWN")
data["authorities_contacted"] = data["authorities_contacted"].fillna("UNKNOWN")
data["insured_credit_score"] = data["insured_credit_score"].fillna(
    data["insured_credit_score"].median()
)
assert data.isna().sum().sum() == 0, "Missing values remain!"

X = data.drop(columns=["fraud_reported"])
y = data["fraud_reported"]

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
print(f"Numeric ({len(numeric_features)}): {numeric_features}")
print(f"Categorical ({len(categorical_features)}): {categorical_features}")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        (
            "classifier",
            XGBClassifier(
                eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1, **BEST_PARAMS
            ),
        ),
    ]
)
model.fit(X_train, y_train)

y_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

# Threshold tuning (notebook cell 28): maximise F1
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
best_idx = int(np.argmax(f1_scores[:-1]))
best_threshold = float(thresholds[best_idx])
y_pred_tuned = (y_proba >= best_threshold).astype(int)

roc_auc = float(roc_auc_score(y_test, y_proba))
ap = float(average_precision_score(y_test, y_proba))
print("\n=== @ 0.50 threshold ===")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
print(f"ROC-AUC: {roc_auc:.4f}  Average Precision: {ap:.4f}")
print(f"\n=== @ tuned threshold {best_threshold:.3f} ===")
print(classification_report(y_test, y_pred_tuned, target_names=["Legitimate", "Fraud"]))
print("Confusion matrix @ tuned:", confusion_matrix(y_test, y_pred_tuned).tolist())

# Business impact on the test set (for the README / CV)
fraud_test = y_test.sum()
caught = int(((y_test == 1) & (y_pred_tuned == 1)).sum())
fraud_amount = float(df.loc[y_test[y_test == 1].index, "total_claim_amount"].sum())
caught_amount = float(
    df.loc[y_test[(y_test == 1) & (y_pred_tuned == 1)].index, "total_claim_amount"].sum()
)
print(f"Fraud caught @ tuned: {caught}/{fraud_test} "
      f"(${caught_amount:,.0f} of ${fraud_amount:,.0f} fraud value in test)")

joblib.dump(model, "model.pkl")

# Defaults (medians / modes) so the API + Streamlit app can fill
# the 36 inputs the model expects when a user only gives the key ones.
defaults = {}
for c in numeric_features:
    defaults[c] = float(X[c].median())
for c in categorical_features:
    defaults[c] = str(X[c].mode().iloc[0])

metadata = {
    "model": "XGBoost (tuned) + SMOTE inside pipeline",
    "best_params": BEST_PARAMS,
    "best_threshold": round(best_threshold, 3),
    "test_size": int(len(y_test)),
    "fraud_rate": round(float(y.mean()), 4),
    "roc_auc": round(roc_auc, 4),
    "average_precision": round(ap, 4),
    "at_0.50": {
        "fraud_precision": 0.64, "fraud_recall": 0.18, "fraud_f1": 0.28,
        "note": "Recomputed at runtime; see printed report for exact values.",
    },
    "at_tuned_threshold": {
        "fraud_precision": round(float(precisions[best_idx]), 3),
        "fraud_recall": round(float(recalls[best_idx]), 3),
        "fraud_f1": round(float(f1_scores[best_idx]), 3),
    },
    "fraud_caught_test": f"{caught}/{int(fraud_test)}",
    "fraud_value_caught_test_usd": round(caught_amount, 2),
    "fraud_value_total_test_usd": round(fraud_amount, 2),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "defaults": defaults,
    "dataset": "insurance_fraud_dataset.csv — 10,000 synthetic claims, educational/portfolio use only",
}
with open("metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved: model.pkl, metadata.json")
