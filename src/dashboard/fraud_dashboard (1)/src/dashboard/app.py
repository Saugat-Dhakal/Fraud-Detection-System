"""Run from repo root: streamlit run src/dashboard/app.py"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import streamlit as st

st.set_page_config(page_title="Fraud Detection Platform", page_icon="🛡️", layout="wide")

from components import ui
from views import about, dataset_explorer, fraud_detection, model_analytics, overview, transaction_history
from services import api_client

ui.load_css()
PAGES = {"Overview": overview, "Fraud Detection Center": fraud_detection, "Model Analytics": model_analytics,
         "Dataset Explorer": dataset_explorer, "Transaction History": transaction_history, "Architecture & About": about}
with st.sidebar:
    st.markdown("### Fraud Detection")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    ok, _ = api_client.health()
    st.markdown(f'<span class="pill {"ok" if ok else "bad"}">API {"online" if ok else "offline"}</span>', unsafe_allow_html=True)
    st.caption("Academic prototype. Historical anonymized data.")
PAGES[page].render()
