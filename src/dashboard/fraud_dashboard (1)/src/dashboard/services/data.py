import os
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CSV = os.path.join(ROOT, "data", "raw", "creditcard.csv")
COMPARE = os.path.join(ROOT, "data", "processed", "model_comparison.csv")


@st.cache_data(show_spinner="Loading dataset…")
def load_dataset():
    if not os.path.exists(CSV):
        return None
    return pd.read_csv(CSV).drop_duplicates().reset_index(drop=True)


@st.cache_data
def correlations(n=20000):
    df = load_dataset()
    if df is None:
        return None
    return df.sample(min(n, len(df)), random_state=42).corr()


def sample_row(fraud: bool):
    df = load_dataset()
    if df is None:
        return None
    return df[df.Class == int(fraud)].sample(1).iloc[0].drop("Class").to_dict()


@st.cache_data
def model_comparison():
    """Optional CSV: model,precision,recall,f1,pr_auc (validation). None if absent."""
    return pd.read_csv(COMPARE) if os.path.exists(COMPARE) else None
