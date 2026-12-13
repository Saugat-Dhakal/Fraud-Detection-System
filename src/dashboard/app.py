
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="FraudGuard AI | Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://localhost:8001"

# DISPLAY MODE
if "display_mode" not in st.session_state:
    st.session_state.display_mode = "System"

display_mode = st.sidebar.selectbox(
    "☀️ Display Brightness",
    ["System", "Light", "Dark"],
    key="display_mode"
)

if display_mode == "System":
    theme = "dark"
else:
    theme = display_mode.lower()
# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

# --------------------------------------------------
# ADAPTIVE THEME CSS
# --------------------------------------------------

if theme == "dark":
    colors = {
        "bg": "#080E1A",
        "sidebar": "#0D1728",
        "card": "#14243B",
        "card2": "#111E30",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "border": "#263B56",
        "accent": "#38BDF8",
        "hero": "linear-gradient(120deg,#102544,#142D4A,#10213B)"
    }
else:
    colors = {
        "bg": "#F1F5F9",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "card2": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#64748B",
        "border": "#DCE4EF",
        "accent": "#2563EB",
        "hero": "linear-gradient(120deg,#DBEAFE,#EFF6FF,#E0F2FE)"
    }

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --bg: {colors["bg"]};
    --sidebar: {colors["sidebar"]};
    --card: {colors["card"]};
    --card2: {colors["card2"]};
    --text: {colors["text"]};
    --muted: {colors["muted"]};
    --border: {colors["border"]};
    --accent: {colors["accent"]};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background: var(--bg);
    color: var(--text);
}}

[data-testid="stSidebar"] {{
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}}

[data-testid="stSidebar"] * {{
    color: var(--text);
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}}

.hero {{
    background: {colors["hero"]};
    border: 1px solid var(--border);
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 25px;
}}

.hero h1 {{
    font-size: 34px;
    font-weight: 800;
    color: {colors["text"]};
    margin: 0;
}}

.hero p {{
    color: {colors["muted"]};
    margin-top: 8px;
}}

.metric-card {{
    background: var(--card);
    border: 1px solid var(--border);
    padding: 22px;
    border-radius: 15px;
    min-height: 135px;
}}

.metric-label {{
    color: var(--muted);
    font-size: 13px;
    font-weight: 600;
}}

.metric-value {{
    color: var(--text);
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}}

.metric-note {{
    color: var(--accent);
    font-size: 12px;
    margin-top: 5px;
}}

.section-title {{
    font-size: 21px;
    font-weight: 750;
    color: var(--text);
    margin: 22px 0 15px 0;
}}

.info-card {{
    background: var(--card2);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 14px;
    color: var(--text);
}}

.info-card h3,
.info-card strong {{
    color: var(--text);
}}

.info-card p,
.info-card li {{
    color: var(--muted);
}}

div.stButton > button {{
    background: linear-gradient(90deg,#2563EB,#0EA5E9);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 700;
}}

div.stButton > button:hover {{
    background: #1D4ED8;
    color: white;
}}

h1, h2, h3, p, label {{
    color: var(--text);
}}

[data-testid="stMetric"] {{
    background: var(--card2);
    padding: 15px;
    border: 1px solid var(--border);
    border-radius: 12px;
}}

hr {{
    border-color: var(--border);
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: 12px;
}}

</style>
""", unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark" if theme == "dark" else "plotly_white"


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("INTELLIGENT FRAUD DETECTION")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Fraud Detection",
            "Model Analytics",
            "Dataset Explorer",
            "Transaction History",
            "System Architecture"
        ]
    )

    st.divider()
    st.markdown("### SYSTEM STATUS")

    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        if response.ok:
            st.success("API Connected")
        else:
            st.warning("API Unavailable")
    except requests.RequestException:
        st.error("API Disconnected")

    st.caption("Random Forest Classification")
    st.caption("Decision Threshold: 0.40")

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>Fraud Detection Intelligence</h1>
    <p>Monitor, analyze and identify potentially fraudulent
    credit card transactions using Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# REUSABLE METRIC CARD
# --------------------------------------------------
def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
if page == "Overview":

    st.markdown("## Executive Overview")
    st.caption("Historical dataset and held-out test performance")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL RECORDS", "284,807", "Original dataset")

    with c2:
        metric_card("FRAUD RECORDS", "492", "Before duplicate removal")

    with c3:
        metric_card("TEST RECALL", "74.74%", "Threshold 0.40")

    with c4:
        metric_card("TEST PRECISION", "94.67%", "Threshold 0.40")

    st.markdown('<div class="section-title">Transaction Distribution</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure(data=[
            go.Pie(
                labels=["Legitimate", "Fraudulent"],
                values=[283253, 473],
                hole=0.72,
                marker=dict(colors=["#2563EB", "#F43F5E"]),
                textinfo="percent"
            )
        ])

        fig.update_layout(
            title="Dataset Class Distribution (After Deduplication)",
            template="plotly_dark",
            paper_bgcolor="#111E30",
            plot_bgcolor="#111E30",
            font_color="#E5E7EB"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=["Precision", "Recall", "F1 Score"],
            y=[94.67, 74.74, 83.53],
            marker_color=["#38BDF8", "#34D399", "#A78BFA"],
            text=["94.67%", "74.74%", "83.53%"],
            textposition="outside"
        ))

        fig.update_layout(
            title="Random Forest Test Performance",
            yaxis_title="Score (%)",
            yaxis_range=[0, 110],
            template="plotly_dark",
            paper_bgcolor="#111E30",
            plot_bgcolor="#111E30"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Model Summary")

    st.markdown("""
    <div class="info-card">
    <h3>Random Forest Classifier</h3>
    <p>Selected model with a decision threshold of 0.40,
    chosen using validation F1-score optimization.</p>
    <ul>
        <li>Precision: 94.67%</li>
        <li>Recall: 74.74%</li>
        <li>F1 Score: 83.53%</li>
        <li>False Positives: 4</li>
        <li>False Negatives: 24</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FRAUD DETECTION
# --------------------------------------------------
elif page == "Fraud Detection":

    st.markdown("## Transaction Detection Center")
    st.caption("Submit transaction features to the trained model.")

    with st.form("prediction_form"):

        st.markdown("### Transaction Information")

        col1, col2 = st.columns(2)

        with col1:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0
            )

        with col2:
            time_value = st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                value=10000.0
            )

        st.markdown("### Anonymized PCA Features")
        st.caption("Enter V1–V28. Default values are zero for demonstration.")

        features = {}

        cols = st.columns(4)

        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                features[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f",
                    key=f"feature_{i}"
                )

        submitted = st.form_submit_button(
            "🔍 Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        payload = {
            "Time": time_value,
            "Amount": amount,
            **features
        }

        try:
            with st.spinner("Analyzing transaction..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=15
                )

            if response.ok:
                result = response.json()

                prediction = result["prediction"]
                score = result["fraud_probability"]

                st.divider()
                st.markdown("### Analysis Result")

                if prediction == 1:
                    st.error("⚠️ Potential Fraudulent Transaction")
                else:
                    st.success("✓ Likely Legitimate Transaction")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Fraud-class Score", f"{score:.4%}")

                with col2:
                    st.metric("Decision Threshold", f"{result['threshold']:.2f}")

                with col3:
                    st.metric("Prediction", str(prediction))

                st.caption(
                    "The fraud-class score is the model output; "
                    "it is not necessarily a calibrated probability."
                )

                st.session_state.history.append({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Amount": amount,
                    "Score": score,
                    "Prediction": result["result"]
                })

            else:
                st.error(f"API Error: {response.text}")

        except requests.RequestException as e:
            st.error(f"Could not connect to prediction API: {e}")


# --------------------------------------------------
# MODEL ANALYTICS
# --------------------------------------------------
elif page == "Model Analytics":

    st.markdown("## Model Performance Laboratory")
    st.caption("Evaluation using held-out test data at threshold 0.40")

    c1, c2, c3 = st.columns(3)

    c1.metric("Precision", "94.67%")
    c2.metric("Recall", "74.74%")
    c3.metric("F1 Score", "83.53%")

    st.markdown("### Confusion Matrix")

    cm = np.array([
        [56647, 4],
        [24, 71]
    ])

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Legitimate", "Predicted Fraud"],
        y=["Actual Legitimate", "Actual Fraud"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111E30",
        plot_bgcolor="#111E30"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Model Comparison (Validation Set)")

    comparison = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest - No Weights",
            "Random Forest - Class Weights"
        ],
        "Precision": [0.054357, 0.954545, 0.901408],
        "Recall": [0.894737, 0.828947, 0.842105],
        "F1 Score": [0.102487, 0.887324, 0.870748],
        "PR-AUC": [0.813653, 0.870746, 0.874184],
        "ROC-AUC": [0.974787, 0.959103, 0.962152]
    })

    st.dataframe(
        comparison.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "PR-AUC": "{:.4f}",
            "ROC-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------
elif page == "Dataset Explorer":

    st.markdown("## Dataset Intelligence Explorer")

    st.markdown("""
    <div class="info-card">
    <h3>Credit Card Fraud Detection Dataset</h3>
    <p>284,807 original transactions with 30 input features
    and one target column.</p>
    <ul>
        <li>Time: Seconds elapsed from the first transaction</li>
        <li>V1–V28: Anonymized PCA-transformed features</li>
        <li>Amount: Transaction amount</li>
        <li>Class: 0 = Legitimate, 1 = Fraud</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Class Distribution")

    df = pd.DataFrame({
        "Transaction Type": ["Legitimate", "Fraud"],
        "Records": [283253, 473]
    })

    fig = px.bar(
        df,
        x="Transaction Type",
        y="Records",
        color="Transaction Type",
        color_discrete_map={
            "Legitimate": "#2563EB",
            "Fraud": "#F43F5E"
        },
        text="Records"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111E30",
        plot_bgcolor="#111E30",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "To explore actual transaction distributions and feature "
        "correlations, we will connect this page to your processed dataset."
    )


# --------------------------------------------------
# TRANSACTION HISTORY
# --------------------------------------------------
elif page == "Transaction History":

    st.markdown("## Transaction Activity History")

    st.caption("Predictions stored during the current Streamlit session.")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        fraud_count = sum(
            1 for item in st.session_state.history
            if item["Prediction"] != "Likely Legitimate"
        )

        col1, col2 = st.columns(2)
        col1.metric("Analyzed Transactions", len(history_df))
        col2.metric("Potential Fraud Flags", fraud_count)

        if st.button("Clear Session History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No transactions analyzed in this session yet.")


# --------------------------------------------------
# SYSTEM ARCHITECTURE
# --------------------------------------------------
elif page == "System Architecture":

    st.markdown("## System Architecture")

    steps = [
        ("01", "Dataset Collection", "Credit card transaction dataset"),
        ("02", "Data Preprocessing", "Duplicate removal, scaling and splitting"),
        ("03", "Model Training", "Random Forest classification"),
        ("04", "Threshold Optimization", "Validation F1-score optimization"),
        ("05", "Model Persistence", "Joblib model artifact"),
        ("06", "FastAPI Backend", "Prediction API"),
        ("07", "Streamlit Frontend", "Interactive fraud detection dashboard")
    ]

    for number, title, description in steps:

        st.markdown(f"""
        <div class="info-card" style="margin-bottom:12px;">
            <span style="color:#38BDF8;font-weight:800;">{number}</span>
            <strong style="color:white;font-size:17px;">　{title}</strong>
            <p style="color:#94A3B8;margin:8px 0 0 32px;">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    st.write(
        "Python · Pandas · NumPy · Scikit-learn · "
        "Random Forest · FastAPI · Streamlit · Plotly · Joblib"
    )

    st.warning(
        "Academic prototype using a historical anonymized dataset. "
        "It is not a production banking fraud detection service."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.caption(
    "FraudGuard AI | Academic End-to-End Machine Learning Project | "
    "Random Forest Fraud Detection"
)
