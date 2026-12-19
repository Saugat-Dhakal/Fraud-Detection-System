
import os
from datetime import datetime
import random
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudGuard AI ",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8001"
).rstrip("/")

THRESHOLD = 0.40

# Historical dataset statistics
TOTAL_RECORDS = 284807
ORIGINAL_FRAUD = 492
CLEAN_LEGITIMATE = 283253
CLEAN_FRAUD = 473

# Held-out test metrics
PRECISION = 0.9467
RECALL = 0.7474
F1_SCORE = 0.8353
ROC_AUC = 0.960446
PR_AUC = 0.783972

# Test confusion matrix:
# TN = 56647, FP = 4, FN = 24, TP = 71


# ============================================================
# 2. DARK THEME CSS
# ============================================================

st.markdown(
    """
    <style>
    @import url(
      'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --background: #080E1A;
        --sidebar: #0B1424;
        --card: #111E30;
        --card-hover: #172940;
        --border: #24364D;
        --text: #F1F5F9;
        --muted: #94A3B8;
        --accent: #38BDF8;
        --green: #34D399;
        --red: #FB7185;
        --purple: #A78BFA;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Header */

    .hero {
        background:
            radial-gradient(
                circle at 85% 20%,
                rgba(56,189,248,0.16),
                transparent 35%
            ),
            linear-gradient(
                120deg,
                #10223A,
                #142B46,
                #101C30
            );
        border: 1px solid #29415D;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 25px;
    }

    .hero-label {
        color: #38BDF8;
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .hero h1 {
        color: #F8FAFC;
        font-size: 32px;
        font-weight: 800;
        margin: 0;
    }

    .hero p {
        color: #A9BBD0;
        font-size: 13px;
        margin-top: 10px;
        margin-bottom: 0;
    }

    /* Cards */

    .metric-card {
        background: linear-gradient(
            145deg,
            #14243A,
            #101D30
        );
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px;
        min-height: 135px;
        transition: 0.2s ease;
    }

    .metric-card:hover {
        border-color: #3B82F6;
        transform: translateY(-2px);
    }

    .metric-label {
        color: var(--muted);
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.7px;
        text-transform: uppercase;
    }

    .metric-value {
        color: var(--text);
        font-size: 27px;
        font-weight: 800;
        margin-top: 13px;
    }

    .metric-note {
        color: var(--accent);
        font-size: 11px;
        margin-top: 5px;
    }

    .section-heading {
        font-size: 20px;
        font-weight: 750;
        color: var(--text);
        margin: 25px 0 15px 0;
    }

    .section-description {
        color: var(--muted);
        font-size: 12px;
        margin-top: -8px;
        margin-bottom: 18px;
    }

    .info-card {
        background: var(--card);
        border: 1px solid var(--border);
        padding: 20px;
        border-radius: 13px;
        margin-bottom: 12px;
    }

    .info-card h3 {
        color: var(--text);
        font-size: 16px;
    }

    .info-card p,
    .info-card li {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.7;
    }

    /* Sidebar */

    .brand {
        padding: 10px 0 22px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 20px;
    }

    .brand-title {
        color: #F8FAFC;
        font-size: 20px;
        font-weight: 800;
    }

    .brand-caption {
        color: #38BDF8;
        font-size: 9px;
        letter-spacing: 1.7px;
        font-weight: 700;
        margin-top: 5px;
    }

    /* Inputs */

    input, textarea {
        border-radius: 8px !important;
    }

    div[data-baseweb="input"] {
        border-radius: 8px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: linear-gradient(
            90deg,
            #2563EB,
            #0284C7
        );
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        min-height: 42px;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #1D4ED8;
        color: white;
        border: none;
    }

    /* Native Streamlit metrics */

    [data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    [data-testid="stMetricValue"] {
        color: var(--text);
    }

    /* Tables */

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    /* Divider */

    hr {
        border-color: var(--border);
    }

    /* Alerts */

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Footer */

    .footer {
        color: #64748B;
        font-size: 11px;
        text-align: center;
        padding-top: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. PLOTLY DARK THEME
# ============================================================

PLOTLY_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "#111E30",
    "plot_bgcolor": "#111E30",
    "font": {
        "family": "Inter",
        "color": "#E2E8F0",
    },
    "margin": {
        "l": 20,
        "r": 20,
        "t": 55,
        "b": 20,
    },
}


def apply_chart_theme(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ============================================================
# 4. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []


# ============================================================
# 5. REUSABLE COMPONENTS
# ============================================================

def metric_card(label, value, note, icon=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{icon} {label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, description=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True,
    )

    if description:
        st.markdown(
            f'<div class="section-description">{description}</div>',
            unsafe_allow_html=True,
        )


def hero(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-label">
                FRAUDGUARD AI / INTELLIGENCE PLATFORM
            </div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 6. API HEALTH CHECK
# ============================================================

@st.cache_data(ttl=15)
def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3,
        )

        if response.ok:
            return True, "Connected"

        return False, "Unavailable"

    except requests.RequestException:
        return False, "Disconnected"


api_online, api_message = check_api()


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-title">🛡️ FraudGuard AI</div>
            <div class="brand-caption">
                INTELLIGENT FRAUD DETECTION
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Fraud Detection",
            "Model Analytics",
            "Dataset Explorer",
            "Transaction History",
            "System Architecture",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if api_online:
        st.success("● API Connected")
    else:
        st.error("● API Disconnected")

    st.caption(f"Backend: {API_URL}")

    if st.button("↻ Refresh API Status", use_container_width=True):
        check_api.clear()
        st.rerun()

    st.divider()

    st.markdown("### MODEL CONFIGURATION")
    st.caption("Algorithm: Random Forest")
    st.caption(f"Decision threshold: {THRESHOLD:.2f}")

    st.divider()

    st.caption("FraudGuard AI")
    st.caption("Academic ML Project")


# ============================================================
# 8. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    hero(
        "Fraud Detection Intelligence",
        "Monitor, analyze and identify potentially fraudulent "
        "credit card transactions using machine learning.",
    )

    section_heading(
        "Executive Overview",
        "Historical dataset statistics and held-out test performance.",
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Total Transactions",
            "284,807",
            "Original dataset",
            "▦",
        )

    with c2:
        metric_card(
            "Original Fraud Records",
            "492",
            "Before deduplication",
            "⚠",
        )

    with c3:
        metric_card(
            "Test Recall",
            "74.74%",
            "Threshold 0.40",
            "↗",
        )

    with c4:
        metric_card(
            "Test Precision",
            "94.67%",
            "Threshold 0.40",
            "✓",
        )

    section_heading("Transaction Distribution")

    col1, col2 = st.columns(2)

    with col1:

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Legitimate", "Fraudulent"],
                    values=[
                        CLEAN_LEGITIMATE,
                        CLEAN_FRAUD,
                    ],
                    hole=0.72,
                    marker=dict(
                        colors=[
                            "#38BDF8",
                            "#FB7185",
                        ]
                    ),
                    textinfo="percent",
                    hovertemplate=(
                        "%{label}<br>"
                        "Records: %{value:,}<br>"
                        "%{percent}<extra></extra>"
                    ),
                )
            ]
        )

        fig.update_layout(
            title="Cleaned Dataset Class Distribution",
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.12,
            ),
        )

        apply_chart_theme(fig)

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with col2:

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=[
                    "Precision",
                    "Recall",
                    "F1 Score",
                ],
                y=[
                    PRECISION * 100,
                    RECALL * 100,
                    F1_SCORE * 100,
                ],
                marker_color=[
                    "#38BDF8",
                    "#34D399",
                    "#A78BFA",
                ],
                text=[
                    "94.67%",
                    "74.74%",
                    "83.53%",
                ],
                textposition="outside",
            )
        )

        fig.update_layout(
            title="Random Forest Test Performance",
            yaxis_title="Score (%)",
            yaxis_range=[0, 110],
            showlegend=False,
        )

        apply_chart_theme(fig)

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    section_heading("Model Summary")

    st.markdown(
        """
        <div class="info-card">
            <h3>🌲 Random Forest Classifier</h3>
            <p>
                Selected classification model using a decision
                threshold of 0.40, chosen through validation
                F1-score optimization.
            </p>
            <ul>
                <li>Precision: 94.67%</li>
                <li>Recall: 74.74%</li>
                <li>F1 Score: 83.53%</li>
                <li>ROC-AUC: 0.9604</li>
                <li>PR-AUC: 0.7840</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Performance figures are based on the held-out test set. "
        "This is an academic prototype, not a production banking system."
    )




# ============================================================
# 9. FRAUD DETECTION - TRANSACTION NUMBER INPUT
# ============================================================



elif page == "Fraud Detection":

    hero(
        "Transaction Detection Center",
        "Select a real transaction and evaluate it using the trained Random Forest model."
    )

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    @st.cache_data
    def load_transaction_dataset():
        return pd.read_csv("data/raw/creditcard.csv")

    try:
        dataset = load_transaction_dataset()

    except Exception as error:
        st.error(f"Unable to load transaction dataset: {error}")
        st.stop()

    required_columns = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "Class"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in dataset.columns
    ]

    if missing_columns:
        st.error(f"Missing dataset columns: {missing_columns}")
        st.stop()

    # --------------------------------------------------------
    # 2. TRANSACTION SELECTION
    # --------------------------------------------------------

    section_heading(
        "Transaction Selection",
        "Choose a transaction from the original credit card dataset."
    )

    col1, col2 = st.columns(2)

    with col1:
        transaction_type = st.selectbox(
            "Select Transaction Category",
            ["All Transactions", "Legitimate", "Fraudulent"]
        )

    if transaction_type == "Legitimate":
        available_transactions = dataset[
            dataset["Class"] == 0
        ]

    elif transaction_type == "Fraudulent":
        available_transactions = dataset[
            dataset["Class"] == 1
        ]

    else:
        available_transactions = dataset

    available_transactions = available_transactions.reset_index(
        names="Original Row"
    )

    with col2:
        st.metric(
            "Available Transactions",
            f"{len(available_transactions):,}"
        )

    if len(available_transactions) == 0:
        st.warning("No transactions available in this category.")
        st.stop()

    selected_position = st.number_input(
        "Transaction Record Number",
        min_value=0,
        max_value=len(available_transactions) - 1,
        value=0,
        step=1
    )

    selected_transaction = available_transactions.iloc[
        int(selected_position)
    ]

    actual_class = int(selected_transaction["Class"])

    st.divider()

    # --------------------------------------------------------
    # 3. DISPLAY SELECTED TRANSACTION
    # --------------------------------------------------------

    section_heading("Selected Transaction Information")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Dataset Row",
        int(selected_transaction["Original Row"])
    )

    c2.metric(
        "Transaction Amount",
        f"{float(selected_transaction['Amount']):,.2f}"
    )

    c3.metric(
        "Transaction Time",
        f"{float(selected_transaction['Time']):,.2f} sec"
    )

    if actual_class == 1:
        st.warning("Actual Dataset Label: Fraudulent Transaction")
    else:
        st.success("Actual Dataset Label: Legitimate Transaction")

    with st.expander("View Transaction Features"):
        feature_display = pd.DataFrame({
            "Feature": ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"],
            "Value": [
                float(selected_transaction[col])
                for col in (
                    ["Time"]
                    + [f"V{i}" for i in range(1, 29)]
                    + ["Amount"]
                )
            ]
        })

        st.dataframe(
            feature_display,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # 4. MODEL PREDICTION
    # --------------------------------------------------------

    st.divider()

    if st.button(
        "Analyze Selected Transaction",
        use_container_width=True,
        disabled=not api_online
    ):

        feature_columns = (
            ["Time"]
            + [f"V{i}" for i in range(1, 29)]
            + ["Amount"]
        )

        payload = {
            col: float(selected_transaction[col])
            for col in feature_columns
        }

        try:

            with st.spinner("Analyzing transaction with Random Forest..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30
                )

            if not response.ok:
                st.error(f"API Error: {response.text}")

            else:

                result = response.json()

                prediction = int(result["prediction"])
                score = float(result["fraud_probability"])
                threshold = float(result["threshold"])

                if prediction not in (0, 1):
                    st.error("The API returned an invalid prediction.")
                    st.stop()

                if not 0 <= score <= 1:
                    st.error("The API returned an invalid fraud score.")
                    st.stop()

                # ------------------------------------------------
                # 5. PREDICTION RESULT
                # ------------------------------------------------

                section_heading("Model Prediction")

                if prediction == 1:
                    st.error("⚠️ Potential Fraudulent Transaction")
                else:
                    st.success("✓ Likely Legitimate Transaction")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Fraud-class Score",
                    f"{score:.2%}"
                )

                c2.metric(
                    "Decision Threshold",
                    f"{threshold:.2%}"
                )

                c3.metric(
                    "Model Prediction",
                    "Fraud" if prediction == 1 else "Legitimate"
                )

                st.progress(score)

                st.caption(
                    "The fraud-class score is the model's estimated "
                    "score for class 1. It is not necessarily a calibrated probability."
                )

                # ------------------------------------------------
                # 6. COMPARE WITH ACTUAL DATASET LABEL
                # ------------------------------------------------

                section_heading("Prediction Verification")

                actual_label = (
                    "Fraudulent"
                    if actual_class == 1
                    else "Legitimate"
                )

                predicted_label = (
                    "Fraudulent"
                    if prediction == 1
                    else "Legitimate"
                )

                c1, c2 = st.columns(2)

                c1.metric("Actual Dataset Label", actual_label)
                c2.metric("Model Prediction", predicted_label)

                if prediction == actual_class:
                    st.success(
                        "Correct prediction: the model prediction "
                        "matches the dataset label."
                    )
                else:
                    st.error(
                        "Incorrect prediction: the model prediction "
                        "does not match the dataset label."
                    )

                # ------------------------------------------------
                # 7. SAVE HISTORY
                # ------------------------------------------------

                st.session_state.history.insert(
                    0,
                    {
                        "Date & Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Dataset Row": int(
                            selected_transaction["Original Row"]
                        ),
                        "Amount": float(
                            selected_transaction["Amount"]
                        ),
                        "Actual Label": actual_label,
                        "Fraud-class Score": score,
                        "Threshold": threshold,
                        "Prediction": predicted_label,
                        "Correct": prediction == actual_class
                    }
                )

        except requests.RequestException as error:
            st.error(f"API connection error: {error}")

        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Invalid API response: {error}")

    # --------------------------------------------------------
    # 8. IMPORTANT INFORMATION
    # --------------------------------------------------------

    st.divider()

    st.info(
        "This page compares individual predictions with the original "
        "dataset labels. Some selected records may have been used during "
        "model training, so individual correctness is not an independent "
        "measure of model performance. Use the held-out test set for "
        "formal model evaluation."
    )



elif page == "Model Analytics":

    hero(
        "Model Performance Laboratory",
        "Evaluate classification performance and understand "
        "the Random Forest model.",
    )

    section_heading(
        "Test Set Performance",
        "Evaluation at the selected decision threshold of 0.40.",
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", "94.67%")
    c2.metric("Recall", "74.74%")
    c3.metric("F1 Score", "83.53%")
    c4.metric("ROC-AUC", "0.9604")

    section_heading("Confusion Matrix")

    cm = np.array(
        [
            [56647, 4],
            [24, 71],
        ]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=[
            "Predicted Legitimate",
            "Predicted Fraud",
        ],
        y=[
            "Actual Legitimate",
            "Actual Fraud",
        ],
        color_continuous_scale=[
            "#10213B",
            "#2563EB",
            "#38BDF8",
        ],
        aspect="auto",
    )

    fig.update_layout(
        title="Random Forest Confusion Matrix",
        coloraxis_showscale=False,
    )

    apply_chart_theme(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Rows represent actual classes; columns represent predicted classes."
    )

    section_heading("Model Comparison")

    comparison = pd.DataFrame(
        {
            "Model": [
                "Logistic Regression",
                "Random Forest - No Weights",
                "Random Forest - Class Weights",
            ],
            "Precision": [
                0.054357,
                0.954545,
                0.901408,
            ],
            "Recall": [
                0.894737,
                0.828947,
                0.842105,
            ],
            "F1 Score": [
                0.102487,
                0.887324,
                0.870748,
            ],
            "PR-AUC": [
                0.813653,
                0.870746,
                0.874184,
            ],
            "ROC-AUC": [
                0.974787,
                0.959103,
                0.962152,
            ],
        }
    )

    st.dataframe(
        comparison.style.format(
            {
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}",
                "PR-AUC": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "The selected final model is Random Forest without class weights. "
        "The final threshold was selected using validation F1-score."
    )

    section_heading("Classification Metrics")

    metric_data = pd.DataFrame(
        {
            "Metric": [
                "Precision",
                "Recall",
                "F1 Score",
            ],
            "Score": [
                PRECISION,
                RECALL,
                F1_SCORE,
            ],
        }
    )

    fig = px.bar(
        metric_data,
        x="Metric",
        y="Score",
        color="Metric",
        text_auto=".2%",
        color_discrete_sequence=[
            "#38BDF8",
            "#34D399",
            "#A78BFA",
        ],
    )

    fig.update_layout(
        title="Test Classification Metrics",
        yaxis_range=[0, 1.1],
        showlegend=False,
    )

    apply_chart_theme(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# 11. DATASET EXPLORER PAGE
# ============================================================

elif page == "Dataset Explorer":

    hero(
        "Dataset Intelligence Explorer",
        "Explore the structure and class distribution of the "
        "historical credit card fraud dataset.",
    )

    section_heading("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Records", "284,807")
    c2.metric("Original Features", "30")
    c3.metric("Target Column", "Class")

    st.markdown(
        """
        <div class="info-card">
            <h3>📊 Credit Card Fraud Detection Dataset</h3>
            <p>
                The dataset contains anonymized credit card transactions
                with 30 input features and one target column.
            </p>
            <ul>
                <li><b>Time:</b> Seconds elapsed from the first transaction.</li>
                <li><b>V1–V28:</b> Anonymized PCA-transformed features.</li>
                <li><b>Amount:</b> Transaction amount.</li>
                <li><b>Class:</b> 0 = Legitimate, 1 = Fraud.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_heading(
        "Cleaned Dataset Distribution",
        "After duplicate removal.",
    )

    distribution = pd.DataFrame(
        {
            "Transaction Type": [
                "Legitimate",
                "Fraud",
            ],
            "Records": [
                CLEAN_LEGITIMATE,
                CLEAN_FRAUD,
            ],
        }
    )

    fig = px.bar(
        distribution,
        x="Transaction Type",
        y="Records",
        color="Transaction Type",
        text="Records",
        color_discrete_map={
            "Legitimate": "#38BDF8",
            "Fraud": "#FB7185",
        },
    )

    fig.update_layout(
        title="Class Distribution After Deduplication",
        showlegend=False,
    )

    apply_chart_theme(fig)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    fraud_percentage = (
        CLEAN_FRAUD /
        (CLEAN_FRAUD + CLEAN_LEGITIMATE)
    ) * 100

    st.metric(
        "Fraud Percentage After Deduplication",
        f"{fraud_percentage:.3f}%",
    )

    st.warning(
        "The original CSV is not loaded by this dashboard. "
        "These statistics are the recorded project dataset figures."
    )


# ============================================================
# 12. TRANSACTION HISTORY PAGE
# ============================================================

elif page == "Transaction History":

    hero(
        "Transaction Activity History",
        "Review the predictions generated during this dashboard session.",
    )

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        section_heading("Prediction Summary")

        total = len(history_df)

        fraud_count = sum(
            item["Prediction"] != "Likely Legitimate"
            for item in history
        )

        legitimate_count = total - fraud_count

        c1, c2, c3 = st.columns(3)

        c1.metric("Analyzed Transactions", total)
        c2.metric("Potential Fraud Flags", fraud_count)
        c3.metric("Likely Legitimate", legitimate_count)

        section_heading("Recent Transactions")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Transaction History",
            data=csv,
            file_name="fraudguard_transaction_history.csv",
            mime="text/csv",
        )

        if st.button(
            "Clear Session History",
            type="secondary",
        ):
            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No transactions analyzed yet. "
            "Visit Fraud Detection to make your first prediction."
        )


# ============================================================
# 13. SYSTEM ARCHITECTURE PAGE
# ============================================================

elif page == "System Architecture":

    hero(
        "System Architecture",
        "End-to-end machine learning workflow of FraudGuard AI.",
    )

    steps = [
        (
            "01",
            "Dataset Collection",
            "Credit card transaction dataset",
        ),
        (
            "02",
            "Data Preprocessing",
            "Duplicate removal, scaling and data splitting",
        ),
        (
            "03",
            "Class Imbalance Handling",
            "SMOTE applied to training data",
        ),
        (
            "04",
            "Model Training",
            "Random Forest classification",
        ),
        (
            "05",
            "Threshold Optimization",
            "Validation F1-score optimization",
        ),
        (
            "06",
            "Model Persistence",
            "Joblib model artifact",
        ),
        (
            "07",
            "FastAPI Backend",
            "Transaction prediction API",
        ),
        (
            "08",
            "Streamlit Frontend",
            "Interactive fraud detection dashboard",
        ),
    ]

    section_heading("Proposed System Workflow")

    for number, title, description in steps:

        st.markdown(
            f"""
            <div class="info-card">
                <span style="
                    color:#38BDF8;
                    font-weight:800;
                    font-size:12px;
                ">
                    STEP {number}
                </span>
                <h3 style="margin-top:8px;">
                    {title}
                </h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section_heading("Technology Stack")

    technologies = [
        ("Programming Language", "Python"),
        ("Data Processing", "Pandas, NumPy"),
        ("Machine Learning", "Scikit-learn"),
        ("Imbalance Handling", "SMOTE"),
        ("Backend", "FastAPI"),
        ("Frontend", "Streamlit"),
        ("Visualization", "Plotly"),
        ("Model Persistence", "Joblib"),
    ]

    tech_df = pd.DataFrame(
        technologies,
        columns=[
            "Component",
            "Technology",
        ],
    )

    st.dataframe(
        tech_df,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "FraudGuard AI is an academic prototype using a historical "
        "anonymized dataset. It is not a production banking service."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🛡️ FraudGuard AI |
        End-to-End Machine Learning Project |
        Random Forest Fraud Detection
    </div>
    """,
    unsafe_allow_html=True,
)
