import streamlit as st
from components import ui
from services import api_client, data, history

GROUPS = [("V1–V7", 1, 7), ("V8–V14", 8, 14), ("V15–V21", 15, 21), ("V22–V28", 22, 28)]


def _init():
    for k in api_client.FEATURES:
        st.session_state.setdefault(k, 0.0)


def _load(fraud):
    row = data.sample_row(fraud)
    if row is None:
        st.session_state["notice"] = "Dataset file not found, so no sample could be loaded."
        return
    for k in api_client.FEATURES:
        st.session_state[k] = float(row[k])
    st.session_state["notice"] = f"Loaded a real {'fraud-labelled' if fraud else 'legitimate'} row from the dataset."


def _reset():
    for k in api_client.FEATURES:
        st.session_state[k] = 0.0
    st.session_state.pop("result", None)


def render():
    _init()
    ui.header("Fraud Detection Center", "Send a transaction to the model API and see its fraud-class score against the decision threshold.")
    b = st.columns([1, 1, 1, 3])
    b[0].button("Sample: legitimate", on_click=_load, args=(False,))
    b[1].button("Sample: fraud-labelled", on_click=_load, args=(True,))
    b[2].button("Reset inputs", on_click=_reset)
    if st.session_state.get("notice"):
        st.caption(st.session_state["notice"])
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.expander("Transaction details", expanded=True):
            c1, c2 = st.columns(2)
            c1.number_input("Time (seconds since first transaction)", key="Time", min_value=0.0, format="%.2f")
            c2.number_input("Amount", key="Amount", min_value=0.0, format="%.2f")
        st.caption("V1–V28 are anonymized PCA components, not customer attributes.")
        for name, lo, hi in GROUPS:
            with st.expander(f"PCA features {name}"):
                cols = st.columns(4)
                for i in range(lo, hi + 1):
                    cols[(i - lo) % 4].number_input(f"V{i}", key=f"V{i}", format="%.4f")
        go = st.button("Analyze transaction", type="primary")
    if go:
        vals = {k: float(st.session_state[k]) for k in api_client.FEATURES}
        with st.spinner("Contacting model API…"):
            res, err = api_client.predict(vals)
        if err:
            st.session_state["result"] = {"error": err}
        else:
            st.session_state["result"] = res
            if res["score"] is not None and res["threshold"] is not None:
                history.add(vals["Amount"], res["score"], res["threshold"], res["is_fraud"])
    with right:
        r = st.session_state.get("result")
        if not r:
            ui.card("No analysis yet", "—", "Fill in a transaction or load a sample, then analyze.")
        elif "error" in r:
            st.error(r["error"])
        else:
            fraud = r["is_fraud"]
            label, cls = ("Potential fraud", "fraud") if fraud else ("Likely legitimate", "legit")
            st.markdown(f'<div class="result {cls}"><div class="k-label">Model decision</div>'
                        f'<div class="k-value">{label}</div></div>', unsafe_allow_html=True)
            if r["score"] is not None and r["threshold"] is not None:
                st.plotly_chart(ui.gauge(r["score"], r["threshold"]), width="stretch")
                st.markdown(f"Fraud-class score **{r['score']:.4f}** vs. threshold **{r['threshold']:.2f}**. "
                            f"{'The score is at or above the threshold.' if fraud else 'The score is below the threshold.'}")
            else:
                st.json(r["raw"])
            st.info("This is a model score, not confirmed fraud. A low score does not guarantee a transaction is safe; "
                    "the model missed about 25% of fraud cases in held-out testing.")
