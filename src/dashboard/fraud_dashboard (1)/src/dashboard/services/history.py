"""Session-backed history. Swap these two functions for a DB to persist later."""
from datetime import datetime
import pandas as pd
import streamlit as st

COLS = ["Timestamp", "Amount", "Fraud score", "Threshold", "Classification"]


def add(amount, score, threshold, is_fraud):
    st.session_state.setdefault("history", []).append({
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Amount": amount,
        "Fraud score": score, "Threshold": threshold,
        "Classification": "Potential fraud" if is_fraud else "Likely legitimate"})


def frame():
    return pd.DataFrame(st.session_state.get("history", []), columns=COLS)


def clear():
    st.session_state["history"] = []
