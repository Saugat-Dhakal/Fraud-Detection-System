import streamlit as st
from components import ui

STEPS = ["Dataset", "Preprocessing", "Feature scaling", "Model training", "Evaluation", "Threshold optimization",
         "Model persistence", "FastAPI", "Streamlit dashboard", "Prediction"]


def render():
    ui.header("System Architecture & About", "How the pieces fit together, and what this prototype can and cannot do.")
    st.markdown('<div class="flow">' + '<span class="a">→</span>'.join(f'<span class="s">{s}</span>' for s in STEPS) + '</div>', unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        ui.card("Why Random Forest", "Strong on tabular data", "It outperformed Logistic Regression in the project's comparison and was tuned with RandomizedSearchCV.")
        st.write("")
        ui.card("Why imbalance matters", "0.167% fraud", "A model that always says legitimate would be 99.8% accurate yet useless, so recall and precision drive evaluation.")
    with b:
        ui.card("Precision vs. recall", "A trade-off", "Precision limits false alarms; recall limits missed fraud. The right balance depends on the cost of each.")
        st.write("")
        ui.card("Threshold optimization", "0.40", "The decision cutoff was tuned on validation data for the best F1, instead of defaulting to 0.50.")
    st.subheader("Can and cannot")
    st.markdown("- **Can:** score a transaction's feature vector and flag it for review against a tuned threshold.\n"
                "- **Cannot:** confirm fraud, guarantee a transaction is safe, or reflect live production performance. It was trained on a historical, anonymized dataset.")
    st.subheader("Technology")
    st.markdown("Python · Pandas · NumPy · Scikit-learn · Joblib · FastAPI · Pydantic · Streamlit · Plotly · Requests · Pytest")
