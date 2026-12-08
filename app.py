import os
import joblib
import streamlit as st
from src.codeswitch import analyze_code_switch

st.set_page_config(page_title="LinguaScope Ultra v2", layout="wide")
st.title("LinguaScope Ultra v2 — Hierarchical Orthographic-Entropic Ensemble")
st.caption("106+ Language Identification • Low-Resource Dialect Disambiguation • Code-Switch Span Detection")

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/linguascope_ultra.joblib")

@st.cache_resource
def load_artifact():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

bundle = load_artifact()
if bundle is None:
    st.warning("Model artifact not found. Run `python -m src.train_evaluate` first.")
else:
    model = bundle["model"]
    metrics = bundle["metrics"]
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{metrics['accuracy_pct']:.2f}%")
    cols[1].metric("Macro F1", f"{metrics['macro_f1_pct']:.2f}%")
    cols[2].metric("Weighted F1", f"{metrics['weighted_f1_pct']:.2f}%")
    cols[3].metric("Macro Precision", f"{metrics['macro_precision_pct']:.2f}%")
    cols[4].metric("Macro Recall", f"{metrics['macro_recall_pct']:.2f}%")

    text = st.text_area("Enter text (supports multilingual, dialectal, and Hinglish/code-switched input):", height=140)
    if st.button("Analyze Text") and text.strip():
        result = analyze_code_switch(text, model=model)
        st.subheader("Prediction & Calibration")
        st.json(result["sentence_prediction"])
        st.subheader("Code-Switch & Token Analysis")
        st.json({
            "is_code_switched": result["is_code_switched"],
            "code_mixing_index": result["code_mixing_index"],
            "token_distribution": result["token_distribution"],
        })
