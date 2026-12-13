import streamlit as st
from components import ui
from services import history


def render():
    ui.header("Transaction History", "Predictions made in this browser session.")
    st.warning("History is session-based: no database is connected, so it is lost when the session ends.")
    df = history.frame()
    if df.empty:
        st.info("No predictions yet. Analyze a transaction in the Fraud Detection Center.")
        return
    c = st.columns([2, 2, 2])
    q = c[0].text_input("Search")
    flt = c[1].selectbox("Filter", ["All", "Potential fraud", "Likely legitimate"])
    sort = c[2].selectbox("Sort by", df.columns.tolist(), index=0)
    if flt != "All":
        df = df[df.Classification == flt]
    if q:
        df = df[df.astype(str).apply(lambda r: r.str.contains(q, case=False).any(), axis=1)]
    df = df.sort_values(sort, ascending=sort != "Timestamp")
    st.dataframe(df, hide_index=True, width="stretch")
    b = st.columns([1, 1, 4])
    b[0].download_button("Download CSV", df.to_csv(index=False), "prediction_history.csv", "text/csv")
    b[1].button("Clear history", on_click=history.clear)
