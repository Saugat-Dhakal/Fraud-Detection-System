import streamlit as st
from components import ui
from services import api_client, data


def render():
    ui.header("Fraud Detection Platform", "An end-to-end machine learning system: data exploration, a tuned Random Forest, "
              "a FastAPI service and this dashboard. Academic prototype on a historical, anonymized dataset.")
    ok, info = api_client.health()
    st.markdown(f'<span class="pill {"ok" if ok else "bad"}">API {"connected" if ok else "unreachable"}</span> '
                f'<span class="k-note">{api_client.API_URL}</span>', unsafe_allow_html=True)
    st.write("")
    df = data.load_dataset()
    if df is not None:
        total, fraud = len(df), int(df.Class.sum())
        note = "Measured from data/raw/creditcard.csv after duplicate removal"
    else:
        total, fraud, note = 283726, 473, "Static project figures (dataset file not found)"
    c = st.columns(4)
    with c[0]: ui.card("Transactions", f"{total:,}", note)
    with c[1]: ui.card("Legitimate", f"{total-fraud:,}")
    with c[2]: ui.card("Fraudulent", f"{fraud:,}")
    with c[3]: ui.card("Fraud share", f"{fraud/total*100:.3f}%", "Highly imbalanced")
    st.write("")
    c = st.columns(3)
    with c[0]: ui.card("Algorithm", "Random Forest", "Chosen after comparing Logistic Regression and tuning")
    with c[1]: ui.card("Threshold", "0.40", "Chosen by validation F1 optimization")
    with c[2]: ui.card("Input features", "30", "Time, Amount and V1–V28 (PCA)")
    st.write("")
    a, b = st.columns(2)
    a.plotly_chart(ui.donut(["Legitimate", "Fraud"], [total - fraud, fraud], [ui.CYAN, ui.ROSE], "Class distribution"), width="stretch")
    b.plotly_chart(ui.metric_bars(), width="stretch")
    st.caption("Metrics are held-out test-set results, not live operational performance.")
    st.subheader("What the metrics mean")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, ui.TEST.items()):
        with col: ui.card(k, f"{v*100:.2f}%", ui.EXPLAIN[k])
