import plotly.express as px
import streamlit as st
from components import ui
from services import data


def render():
    ui.header("Dataset Explorer", "The public credit card fraud dataset, after duplicate removal.")
    df = data.load_dataset()
    if df is None:
        st.warning("data/raw/creditcard.csv not found. Place the dataset there to enable this page.")
        return
    c = st.columns(3)
    with c[0]: ui.card("Rows", f"{len(df):,}")
    with c[1]: ui.card("Columns", str(df.shape[1]), "Time, V1–V28, Amount, Class")
    with c[2]: ui.card("Missing values", str(int(df.isna().sum().sum())))
    st.info("V1–V28 are anonymized PCA components. They have no direct financial meaning. Class 1 = fraud, 0 = legitimate.")
    t1, t2, t3, t4 = st.tabs(["Class balance", "Amount & time", "PCA features", "Correlation"])
    lab = df.Class.map({0: "Legitimate", 1: "Fraud"})
    with t1:
        st.plotly_chart(ui.donut(["Legitimate", "Fraud"], df.Class.value_counts().sort_index().tolist(), [ui.CYAN, ui.ROSE], "Class distribution"), width="stretch")
        st.caption("Fraud is a tiny minority, so accuracy is misleading. Precision, recall and PR-AUC matter more.")
    with t2:
        f = px.histogram(df.assign(Class=lab), x="Amount", color="Class", nbins=60, log_y=True, barmode="overlay",
                         color_discrete_map={"Legitimate": ui.CYAN, "Fraud": ui.ROSE})
        st.plotly_chart(ui.style(f), width="stretch")
        f = px.histogram(df.assign(Class=lab), x="Time", color="Class", nbins=60, barmode="overlay",
                         color_discrete_map={"Legitimate": ui.CYAN, "Fraud": ui.ROSE})
        st.plotly_chart(ui.style(f), width="stretch")
    with t3:
        v = st.selectbox("Feature", [f"V{i}" for i in range(1, 29)])
        f = px.histogram(df.assign(Class=lab), x=v, color="Class", nbins=80, histnorm="probability density", barmode="overlay",
                         color_discrete_map={"Legitimate": ui.CYAN, "Fraud": ui.ROSE})
        st.plotly_chart(ui.style(f), width="stretch")
    with t4:
        corr = data.correlations()
        f = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(ui.style(f, 600), width="stretch")
        st.caption("Computed on a 20,000-row random sample for speed.")
