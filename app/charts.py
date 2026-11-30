"""Interactive Plotly charts for the report (built from the tables in results/)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, GRAY, TEXT, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#e6e6e6"
FONT = dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color=TEXT)


def _layout(fig: go.Figure, title: str, height: int = 340, **kw) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), font=FONT, height=height,
                      plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=20, t=50, b=40),
                      hoverlabel=dict(bgcolor="white", font_size=12), bargap=0.35, **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#bbbbbb")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#bbbbbb")
    return fig


def model_comparison(cv: pd.DataFrame, test: pd.DataFrame) -> go.Figure:
    """Grouped bars: CV RMSLE (with ±1 SD) and test RMSLE per model."""
    fig = go.Figure()
    fig.add_bar(name="5-fold CV (±1 SD)", x=cv["model"], y=cv["rmsle"], marker_color=GRAY,
                error_y=dict(type="data", array=cv["rmsle_sd"], color="#555555", thickness=1.5, width=4),
                hovertemplate="%{x}<br>CV RMSLE %{y:.3f}<extra></extra>",
                text=cv["rmsle"].map("{:.3f}".format), textposition="outside")
    fig.add_bar(name="Test set", x=test["model"], y=test["rmsle"], marker_color=BLUE,
                customdata=test[["mae_usd", "r2_log"]],
                hovertemplate="%{x}<br>Test RMSLE %{y:.3f}<br>MAE $%{customdata[0]:.2f}"
                              "<br>R² (log) %{customdata[1]:.3f}<extra></extra>",
                text=test["rmsle"].map("{:.3f}".format), textposition="outside")
    fig.update_traces(marker_line_width=0)
    fig.update_yaxes(title="RMSLE (lower is better)", range=[0, 0.75])
    return _layout(fig, "Prediction error by model", legend=dict(orientation="h", y=-0.15))


def shap_groups(groups: pd.DataFrame) -> go.Figure:
    g = groups.sort_values("mean_abs_shap")
    fig = go.Figure(go.Bar(x=g["mean_abs_shap"], y=g["group"], orientation="h", marker_color=BLUE,
                           text=g["mean_abs_shap"].map("{:.3f}".format), textposition="outside",
                           hovertemplate="%{y}<br>mean |SHAP| = %{x:.3f} log units<extra></extra>"))
    fig.update_xaxes(title="mean |SHAP| (log-price units)", range=[0, g["mean_abs_shap"].max() * 1.2])
    return _layout(fig, "Which kind of information drives the price? (LightGBM)", height=330)


def feature_effects(effects: pd.DataFrame) -> go.Figure:
    e = effects.sort_values("effect_present")
    colors = [BLUE if v > 0 else ORANGE for v in e["effect_present"]]
    fig = go.Figure(go.Bar(x=e["effect_present"] * 100, y=e["label"], orientation="h", marker_color=colors,
                           customdata=e["share"] * 100,
                           text=(e["effect_present"] * 100).map("{:+.1f}%".format), textposition="outside",
                           hovertemplate="%{y}<br>price effect when present: %{x:+.1f}%"
                                         "<br>share of items: %{customdata:.1f}%<extra></extra>"))
    fig.add_vline(x=0, line_color="#555555", line_width=1)
    fig.update_xaxes(title="average price effect when the feature is present (%)", range=[-35, 50])
    return _layout(fig, "Price effect of selected features (SHAP; blue = higher, orange = lower)", height=430)


def psm_effect(s: dict) -> go.Figure:
    labels = ["Naive (all items)", "After matching (ATT)"]
    vals = [s["naive_pct"] * 100, s["att_pct"] * 100]
    err_plus = [0, (s["att_ci_high_pct"] - s["att_pct"]) * 100]
    err_minus = [0, (s["att_pct"] - s["att_ci_low_pct"]) * 100]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[GRAY, BLUE],
                           error_y=dict(type="data", array=err_plus, arrayminus=err_minus, color="#555555",
                                        thickness=1.5, width=6),
                           text=[f"{v:+.1f}%" for v in vals], textposition="inside", insidetextanchor="start",
                           textfont=dict(color="white", size=14),
                           hovertemplate="%{x}<br>price difference %{y:+.1f}%<extra></extra>"))
    fig.add_hline(y=0, line_color="#555555", line_width=1)
    fig.update_yaxes(title="price difference (%)", range=[-25, 2])
    return _layout(fig, "Free shipping price gap before and after matching (95% CI)", height=330)


def conformal_tradeoff(conf: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for (_, r), color in zip(conf.iterrows(), [BLUE, ORANGE]):
        fig.add_scatter(x=[r["median_width_usd"]], y=[r["coverage"] * 100], mode="markers+text", name=r["method"],
                        marker=dict(size=14, color=color, line=dict(color="white", width=2)),
                        text=[r["method"]], textposition="top center",
                        hovertemplate=f"{r['method']}<br>coverage %{{y:.1f}}%<br>median width $%{{x:.1f}}<extra></extra>")
    fig.add_hline(y=90, line_dash="dash", line_color="#555555", annotation_text="90% target",
                  annotation_position="bottom right")
    fig.update_xaxes(title="median range width ($)", range=[30, 46])
    fig.update_yaxes(title="test-set coverage (%)", range=[85, 95])
    return _layout(fig, "Coverage vs width of the 90% price ranges", height=320, showlegend=False)


def topic_prices(topics: pd.DataFrame) -> go.Figure:
    t = topics[topics["topic"] >= 0].sort_values("median_price")
    fig = go.Figure(go.Bar(x=t["median_price"], y=t["label"], orientation="h", marker_color=BLUE,
                           customdata=t[["topic_words", "items", "mean_price"]],
                           text=t["median_price"].map("${:.0f}".format), textposition="outside",
                           hovertemplate="%{y}<br>top words: %{customdata[0]}<br>items: %{customdata[1]:,}"
                                         "<br>median $%{x:.0f} · mean $%{customdata[2]:.2f}<extra></extra>"))
    fig.update_xaxes(title="median price ($)", range=[0, 30])
    return _layout(fig, "Median price by dominant description topic (NMF)", height=400)
