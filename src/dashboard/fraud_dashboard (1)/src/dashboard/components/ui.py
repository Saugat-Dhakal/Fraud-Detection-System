import os
import plotly.graph_objects as go
import streamlit as st

CYAN, VIOLET, EMERALD, ROSE, AMBER = "#22D3EE", "#8B5CF6", "#10B981", "#F43F5E", "#FBBF24"
CSS = os.path.join(os.path.dirname(__file__), "..", "styles", "theme.css")

# Static results copied from the project's held-out test evaluation (threshold 0.40).
TEST = {"Precision": 0.9467, "Recall": 0.7474, "F1-score": 0.8353, "PR-AUC": 0.7840, "ROC-AUC": 0.9604}
CM = [[56647, 4], [24, 71]]
THRESHOLDS = [(0.1, .795181, .868421, .830189), (0.2, .891892, .868421, .88), (0.3, .904110, .868421, .885906),
              (0.4, .942029, .855263, .896552), (0.5, .954545, .828947, .887324), (0.6, .952381, .789474, .863309),
              (0.7, .965517, .736842, .835821), (0.8, 1.0, .644737, .784), (0.9, 1.0, .421053, .592593)]
EXPLAIN = {
    "Precision": "Of transactions flagged as fraud, the share that really were fraud.",
    "Recall": "Of all real fraud, the share the model caught.",
    "F1-score": "A single balance of precision and recall.",
    "PR-AUC": "Quality across all thresholds when fraud is rare. Most informative here.",
    "ROC-AUC": "How well the model ranks fraud above legitimate overall.",
}


def load_css():
    with open(CSS) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def card(label, value, note=""):
    st.markdown(f'<div class="card"><div class="k-label">{label}</div><div class="k-value">{value}</div>'
                f'<div class="k-note">{note}</div></div>', unsafe_allow_html=True)


def header(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def style(fig, h=340):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", color="#B8C3DB"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#18243A", zeroline=False)
    fig.update_yaxes(gridcolor="#18243A", zeroline=False)
    return fig


def donut(labels, values, colors, title):
    f = go.Figure(go.Pie(labels=labels, values=values, hole=.68, marker=dict(colors=colors, line=dict(color="#070B14", width=3)),
                         textinfo="percent", sort=False))
    f.update_layout(title=title)
    return style(f)


def metric_bars(title="Held-out test metrics"):
    f = go.Figure(go.Bar(x=list(TEST), y=[v * 100 for v in TEST.values()], marker_color=[CYAN, VIOLET, EMERALD, AMBER, "#38BDF8"],
                         text=[f"{v*100:.2f}%" for v in TEST.values()], textposition="outside"))
    f.update_layout(title=title, yaxis=dict(range=[0, 110], ticksuffix="%"))
    return style(f)


def confusion(h=340):
    f = go.Figure(go.Heatmap(z=[[0.15, 1], [1, 0.15]] if False else [[1, .08], [.4, .85]], x=["Predicted legitimate", "Predicted fraud"],
                             y=["Actual legitimate", "Actual fraud"], showscale=False,
                             colorscale=[[0, "#0E1524"], [1, "#0891B2"]], xgap=4, ygap=4))
    for i, row in enumerate(CM):
        for j, v in enumerate(row):
            f.add_annotation(x=j, y=i, text=f"<b>{v:,}</b>", showarrow=False, font=dict(size=20, color="#F2F5FB"))
    f.update_yaxes(autorange="reversed")
    f.update_layout(title="Confusion matrix (test set)")
    return style(f, h)


def threshold_chart():
    t = [r[0] for r in THRESHOLDS]
    f = go.Figure()
    for i, (n, c) in enumerate([("Precision", CYAN), ("Recall", VIOLET), ("F1", EMERALD)]):
        f.add_scatter(x=t, y=[r[i + 1] for r in THRESHOLDS], name=n, mode="lines+markers", line=dict(color=c, width=3))
    f.add_vline(x=0.4, line=dict(color=AMBER, dash="dash"), annotation_text="Selected 0.40")
    f.update_layout(title="Validation metrics by threshold", xaxis_title="Classification threshold")
    return style(f, 380)


def gauge(score, thr):
    f = go.Figure(go.Indicator(mode="gauge+number", value=score * 100, number=dict(suffix="%", font=dict(size=40)),
                               gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ROSE if score >= thr else EMERALD),
                                          bgcolor="#0E1524", borderwidth=0,
                                          threshold=dict(line=dict(color=AMBER, width=4), value=thr * 100))))
    return style(f, 240)
