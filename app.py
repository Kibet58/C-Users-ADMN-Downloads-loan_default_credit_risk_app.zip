import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"

st.set_page_config(page_title="Credit Risk Intelligence", page_icon="📊", layout="wide")

st.title("Loan Default Prediction & Credit Risk Assessment")
st.caption("Explainable machine-learning decision support • Human review remains essential")

st.warning(
    "This prototype estimates patterns learned from the Give Me Some Credit dataset. "
    "It is not a lending decision, does not establish creditworthiness on its own, "
    "and must be validated on representative local data before operational use."
)

if not MODEL_PATH.exists():
    st.error("No trained model found. Follow the README: add the dataset to data/ and run `python train.py`.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
features = bundle["features"]
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
importance = pd.read_csv(IMPORTANCE_PATH) if IMPORTANCE_PATH.exists() else pd.DataFrame()

def risk_band(probability):
    # Illustrative thresholds only; tune using validation data and institutional policy.
    if probability < 0.10:
        return "LOW"
    if probability < 0.25:
        return "MEDIUM"
    return "HIGH"

def show_prediction(probability):
    band = risk_band(probability)
    c1, c2 = st.columns(2)
    c1.metric("Estimated default probability", f"{probability:.1%}")
    c2.metric("Illustrative risk band", band)
    if band == "HIGH":
        st.error("Higher estimated risk: refer for careful human review and consider supportive early engagement.")
    elif band == "MEDIUM":
        st.warning("Moderate estimated risk: review the applicant's circumstances and verify the information.")
    else:
        st.success("Lower estimated risk within this model: normal verification and human review still apply.")

tab1, tab2, tab3 = st.tabs(["Single borrower assessment", "Batch assessment", "Model performance"])

with tab1:
    st.subheader("Enter borrower information")
    st.write("Fields follow the public Give Me Some Credit dataset. Enter realistic, verified values.")
    defaults = {
        "RevolvingUtilizationOfUnsecuredLines": 0.35,
        "age": 35,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.30,
        "MonthlyIncome": 50000.0,
        "NumberOfOpenCreditLinesAndLoans": 5,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }
    values = {}
    cols = st.columns(2)
    for i, feature in enumerate(features):
        with cols[i % 2]:
            if feature == "age":
                values[feature] = st.number_input(feature, min_value=18, max_value=110, value=int(defaults.get(feature, 0)))
            elif feature in ("MonthlyIncome", "DebtRatio", "RevolvingUtilizationOfUnsecuredLines"):
                values[feature] = st.number_input(feature, min_value=0.0, value=float(defaults.get(feature, 0.0)), format="%.4f")
            else:
                values[feature] = st.number_input(feature, min_value=0, value=int(defaults.get(feature, 0)), step=1)

    if st.button("Assess borrower risk", type="primary"):
        row = pd.DataFrame([values], columns=features)
        probability = float(pipeline.predict_proba(row)[0, 1])
        show_prediction(probability)
        st.info(
            "Interpretation: the probability is a model estimate based on historical training patterns, "
            "not a guarantee that the borrower will or will not default."
        )
        if not importance.empty:
            st.markdown("**Factors the model relied on most across its evaluation data**")
            st.dataframe(importance.head(8), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Assess multiple borrowers")
    st.write("Upload a CSV containing the ten predictor columns. The target column is not required.")
    uploaded = st.file_uploader("Choose borrower CSV", type=["csv"], key="batch")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            missing = [c for c in features if c not in batch.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                probabilities = pipeline.predict_proba(batch[features])[ :, 1]
                results = batch.copy()
                results["estimated_default_probability"] = probabilities
                results["risk_band"] = [risk_band(float(p)) for p in probabilities]
                st.dataframe(results, use_container_width=True)
                st.download_button(
                    "Download assessment results",
                    results.to_csv(index=False).encode("utf-8"),
                    file_name="borrower_risk_assessments.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

with tab3:
    st.subheader("Training and evaluation results")
    if metrics:
        cols = st.columns(4)
        for col, key, label in zip(
            cols,
            ["roc_auc", "average_precision", "recall", "precision"],
            ["ROC-AUC", "PR-AUC / Average precision", "Recall", "Precision"],
        ):
            value = metrics.get(key)
            col.metric(label, f"{value:.3f}" if isinstance(value, (int, float)) else "N/A")
        st.caption(f"Selected model: {metrics.get('selected_model', 'Not recorded')}")
        st.write("Metrics are measured on a held-out test set. PR-AUC and recall are important because default cases are relatively uncommon.")
    else:
        st.info("Run train.py to generate evaluation metrics.")
    if not importance.empty:
        st.subheader("Global feature importance (permutation importance)")
        st.bar_chart(importance.set_index("feature")["importance_mean"])
        st.dataframe(importance, use_container_width=True, hide_index=True)

st.divider()
st.caption("Research prototype. Do not use for automated approval, rejection, pricing, or adverse action.")
