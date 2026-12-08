"""
Insurance Fraud Detection — Streamlit demo.
Run locally:  streamlit run app.py
Deploy free:  Streamlit Community Cloud (share.streamlit.io) from GitHub.
Needs model.pkl + metadata.json in this folder (run train_model.py once).
"""
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Insurance Fraud Detection", page_icon="🛡️", layout="wide")

@st.cache_resource
def load():
    model = joblib.load("model.pkl")
    with open("metadata.json") as f:
        meta = json.load(f)
    return model, meta

model, meta = load()
THRESHOLD = meta["best_threshold"]
DEFAULTS = meta["defaults"]

st.title("🛡️ Insurance Fraud Detection")
st.write(
    "Tuned **XGBoost + SMOTE** on 10,000 auto-insurance claims. "
    f"Test **ROC-AUC {meta['roc_auc']}**, Average Precision {meta['average_precision']}. "
    f"At the tuned threshold **{THRESHOLD}**, fraud recall is "
    f"**{meta['at_tuned_threshold']['fraud_recall']}** and precision "
    f"**{meta['at_tuned_threshold']['fraud_precision']}** — "
    "the 0.50 default only catches 18% of fraud, so the threshold is part of the model."
)
st.caption("Synthetic dataset for portfolio / education only — not real customers or claims.")

# ---- Sidebar: the inputs that actually move the prediction ----
st.sidebar.header("Claim details")
st.sidebar.caption("Other 20+ fields use training-set medians / modes. See README for the full list.")

age = st.sidebar.slider("Age", 18, 75, 46)
total_claim = st.sidebar.number_input("Total claim amount ($)", 500, 50000, 10000, step=100)
premium = st.sidebar.number_input("Annual premium ($)", 300, 2600, 1250, step=10)
credit = st.sidebar.slider("Credit score", 300, 850, 575)
tenure = st.sidebar.slider("Customer tenure (months)", 1, 360, 180)
days_policy = st.sidebar.slider("Days: policy start → incident", 1, 1200, 600)
days_claim = st.sidebar.slider("Days: incident → claim", 0, 29, 14)
injury = st.sidebar.number_input("Injury claim ($)", 0, 15000, 0, step=100)
property_c = st.sidebar.number_input("Property claim ($)", 0, 21000, 2800, step=100)
vehicle_c = st.sidebar.number_input("Vehicle claim ($)", 0, 35000, 6000, step=100)
incident_severity = st.sidebar.selectbox(
    "Incident severity", ["Minor Damage", "Major Damage", "Trivial Damage", "Total Loss"]
)
police = st.sidebar.selectbox("Police report available", ["YES", "NO", "UNKNOWN"])
witnesses = st.sidebar.slider("Witnesses", 0, 3, 1)
incident_type = st.sidebar.selectbox(
    "Incident type",
    ["Multi-vehicle Collision", "Single Vehicle Collision", "Vehicle Theft", "Parked Car"],
)
threshold = st.slider(
    "Decision threshold (lower = catch more fraud, more false alarms)",
    0.05, 0.80, float(THRESHOLD), 0.01,
)

if st.button("🔍 Check this claim", type="primary"):
    row = dict(DEFAULTS)
    row.update({
        "age": age, "total_claim_amount": float(total_claim),
        "policy_annual_premium": float(premium),
        "insured_credit_score": float(credit),
        "customer_tenure_months": tenure,
        "days_policy_to_incident": days_policy,
        "days_incident_to_claim": days_claim,
        "injury_claim": float(injury), "property_claim": float(property_c),
        "vehicle_claim": float(vehicle_c),
        "incident_severity": incident_severity,
        "police_report_available": police,
        "num_witnesses": witnesses, "incident_type": incident_type,
    })
    # Engineered features — must match train_model.py exactly
    row["claim_to_premium_ratio"] = row["total_claim_amount"] / row["policy_annual_premium"]
    row["is_new_policy"] = int(days_policy < 30)
    row["no_report_no_witness"] = int(police == "NO" and witnesses == 0)

    X = pd.DataFrame([row])[meta["numeric_features"] + meta["categorical_features"]]
    proba = float(model.predict_proba(X)[0, 1])
    fraud = proba >= threshold

    col1, col2 = st.columns(2)
    col1.metric("Fraud probability", f"{proba:.1%}")
    col2.metric("Decision", "🚨 FRAUD — review" if fraud else "✅ Likely legitimate")
    st.progress(min(proba, 1.0))
    if fraud:
        st.warning(
            f"Above the {threshold:.2f} threshold. At this threshold the model catches "
            f"{meta['at_tuned_threshold']['fraud_recall']:.0%} of fraud, but only "
            f"{meta['at_tuned_threshold']['fraud_precision']:.0%} of flagged claims are "
            "actually fraud — send to human review, do not auto-deny."
        )
    else:
        st.success("Below threshold. Standard processing, keep the audit trail.")

    with st.expander("What drove this? (top model features)"):
        st.write(
            "From the notebook: claim size vs premium, days from policy start, "
            "incident severity, and no police report + no witnesses are the strongest signals. "
            "Full top-20 chart is in the notebook (Section 9)."
        )

st.divider()
c1, c2, c3 = st.columns(3)
c1.metric("Dataset", "10,000 claims")
c2.metric("Fraud rate", "15.27%")
c3.metric("Fraud caught (test, tuned)", meta["fraud_caught_test"])
st.write(
    f"Fraud value caught on the test set at the tuned threshold: "
    f"**${meta['fraud_value_caught_test_usd']:,.0f}** of "
    f"${meta['fraud_value_total_test_usd']:,.0f}."
)
