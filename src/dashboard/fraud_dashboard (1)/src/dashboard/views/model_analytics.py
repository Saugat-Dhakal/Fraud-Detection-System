import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components import ui
from services import data


def render():
    ui.header("Model Performance & Analytics", "Held-out test results for the final Random Forest at threshold 0.40, plus the validation evidence behind the choices.")
    st.subheader("Test-set metrics")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, ui.TEST.items()):
        with col: ui.card(k, f"{v*100:.2f}%", ui.EXPLAIN[k])
    a, b = st.columns(2)
    a.plotly_chart(ui.confusion(), width="stretch")
    with b:
        st.write("")
        ui.card("Reading the matrix", "71 caught · 24 missed",
                "4 legitimate transactions were wrongly flagged out of 56,651. Held-out test set, historical data.")
    st.subheader("Model comparison (validation)")
    cmp = data.model_comparison()
    if cmp is None:
        st.info("Validation comparison not available. Add data/processed/model_comparison.csv with columns "
                "model, precision, recall, f1, pr_auc (values from compare_models.py) to display Logistic Regression, "
                "Random Forest and Random Forest with class weights here.")
    else:
        m = cmp.melt(id_vars="model", var_name="metric")
        f = go.Figure()
        for met in m.metric.unique():
            s = m[m.metric == met]
            f.add_bar(x=s.model, y=s.value, name=met)
        st.plotly_chart(ui.style(f, 360), width="stretch")
    st.subheader("Threshold analysis (validation)")
    st.plotly_chart(ui.threshold_chart(), width="stretch")
    st.markdown("Validation F1 peaks at **0.40** (0.8966). Lower thresholds catch more fraud but flag more legitimate "
                "transactions; higher ones are more precise but miss more fraud. These are validation numbers and differ from the test results above.")
    st.dataframe(pd.DataFrame(ui.THRESHOLDS, columns=["Threshold", "Precision", "Recall", "F1"]).style.format("{:.4f}"),
                 hide_index=True, width="stretch")
