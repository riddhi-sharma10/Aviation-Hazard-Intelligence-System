"""Plotly figure builders. Every function returns a `plotly.graph_objects.Figure` and takes the theme mode ('dark' or 'light').

Conventions (docs/DASHBOARD.md): the four forecast models always use the same colour and line style; the base rate is always drawn as a
dashed line; lines are labelled directly as well as by colour; intervals are 95% bootstrap intervals read from the saved result tables.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import theme
from .forecast_view import GROUPS, MODELS, pretty_category

READER_COLORS = {"tfidf_logreg": "#38BDF8", "distilbert": "#2DD4BF", "distilbert_512": "#5EEAD4", "keyword_rules": "#7C8DA6",
                 "prevalence": "#4B5E78"}


def _fig(mode: str, **extra) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**theme.plotly_layout(mode, **extra))
    return fig


# ---- forecast ---------------------------------------------------------------------------------------------------------------------

def forecast_lines(frame: pd.DataFrame, base_series: float, base_pooled: float | None, groups=GROUPS, mode: str = "dark",
                   title: str = "") -> go.Figure:
    """Probability of an elevated month per test month for each model group, the base rate as a dashed line, elevated months marked."""
    fig = _fig(mode, title=title, height=420, yaxis_title="Probability of an elevated month", xaxis_title="Month",
               hovermode="x unified", legend=dict(orientation="h", y=-0.2, bgcolor="rgba(0,0,0,0)"))
    for g in groups:
        if g not in frame.columns:
            continue
        fig.add_trace(go.Scatter(x=frame["month"], y=frame[g], mode="lines+markers", name=theme.MODEL_NAMES[g],
                                 line=dict(color=theme.MODEL_COLORS[g], dash=theme.MODEL_DASH[g], width=3 if g == "B" else 2),
                                 marker=dict(size=5)))
    el = frame[frame["target"] == 1]
    if not el.empty:
        fig.add_trace(go.Scatter(x=el["month"], y=[0.0] * len(el), mode="markers", name="Elevated month (actual)",
                                 marker=dict(symbol="triangle-up", size=11, color=theme.palette(mode)["text"],
                                             line=dict(color=theme.palette(mode)["bg"], width=1)),
                                 hovertemplate="%{x}: this month was elevated<extra></extra>"))
    col = theme.base_rate_color(mode)
    fig.add_hline(y=base_series, line=dict(color=col, dash="dash", width=1.5),
                  annotation_text=f"base rate before the test period {base_series:.0%}", annotation_position="top left",
                  annotation_font_color=col)
    if base_pooled is not None:
        fig.add_hline(y=base_pooled, line=dict(color=col, dash="dot", width=1),
                      annotation_text=f"pooled test base rate {base_pooled:.0%}", annotation_position="bottom right",
                      annotation_font_color=col)
    top = max(0.5, float(pd.concat([frame[g] for g in groups if g in frame.columns]).max()) * 1.15)
    fig.update_yaxes(range=[-0.04, min(1.0, top)], tickformat=".0%")
    fig.update_xaxes(tickangle=-45)
    return fig


def pooled_metric(pooled: pd.DataFrame, metric: str = "pr_auc", mode: str = "dark") -> go.Figure:
    """Dot-and-interval chart of one pooled metric for every model and group, with the no-skill reference for that metric."""
    if metric not in ("pr_auc", "roc_auc", "brier"):
        raise ValueError("metric must be pr_auc, roc_auc or brier")
    names = {"pr_auc": "PR-AUC (higher is better)", "roc_auc": "ROC-AUC (higher is better)", "brier": "Brier score (lower is better)"}
    p = theme.palette(mode)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=[MODELS["logreg"], MODELS["hgb"]], horizontal_spacing=0.04)
    for ci, model in enumerate(("logreg", "hgb"), start=1):
        d = pooled[(pooled["model"] == model) & (pooled["group"].isin(GROUPS))].set_index("group").reindex(list(GROUPS))
        for g in GROUPS:
            r = d.loc[g]
            fig.add_trace(go.Scatter(x=[r[metric]], y=[theme.MODEL_NAMES[g]], mode="markers", name=theme.MODEL_NAMES[g],
                                     showlegend=False, marker=dict(size=11, color=theme.MODEL_COLORS[g]),
                                     error_x=dict(type="data", symmetric=False, array=[r[metric + "_hi"] - r[metric]],
                                                  arrayminus=[r[metric] - r[metric + "_lo"]], color=theme.MODEL_COLORS[g], thickness=2),
                                     hovertemplate=f"{g}: %{{x:.3f}} [{r[metric + '_lo']:.3f}, {r[metric + '_hi']:.3f}]<extra></extra>"),
                          row=1, col=ci)
        ref = None
        if metric == "pr_auc":
            ref, text = float(pooled["base_rate"].iloc[0]), "no skill (= base rate)"
        elif metric == "roc_auc":
            ref, text = 0.5, "no skill"
        else:
            br = float(pooled["base_rate"].iloc[0])
            ref, text = br * (1 - br), "constant that knew the base rate"
        fig.add_vline(x=ref, line=dict(color=p["text"], dash="dash", width=1.5), row=1, col=ci,
                      annotation_text=text, annotation_font_color=p["text"], annotation_position="top")
    fig.update_layout(**theme.plotly_layout(mode, height=380, title=names[metric], margin=dict(l=40, r=20, t=90, b=40)))
    fig.update_yaxes(autorange="reversed")
    for a in fig.layout.annotations:
        a.font.color = p["text"]
    return fig


def forest(df: pd.DataFrame, label_col: str, mode: str = "dark", title: str = "", facet_col: str | None = None, color_col: str | None = None,
           zero_label: str = "no difference") -> go.Figure:
    """Differences with 95% intervals (columns diff, lo, hi). A line at 0 marks no difference. Intervals that cross 0 are 'not detectable'."""
    p = theme.palette(mode)
    facets = list(dict.fromkeys(df[facet_col])) if facet_col else [None]
    fig = make_subplots(rows=1, cols=len(facets), shared_yaxes=True, subplot_titles=[str(f) for f in facets] if facet_col else None,
                        horizontal_spacing=0.06)
    for ci, f in enumerate(facets, start=1):
        d = df if f is None else df[df[facet_col] == f]
        for _, r in d.iterrows():
            crosses = r["lo"] <= 0 <= r["hi"]
            col = theme.MODEL_COLORS["B"] if color_col is None else theme.MODEL_COLORS.get(str(r[color_col]), p["primary"])
            fig.add_trace(go.Scatter(x=[r["diff"]], y=[r[label_col]], mode="markers", showlegend=False,
                                     marker=dict(size=11, color=col, symbol="circle" if crosses else "diamond"),
                                     error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["diff"]], arrayminus=[r["diff"] - r["lo"]],
                                                  color=col, thickness=2),
                                     hovertemplate=f"{r[label_col]}: %{{x:+.4f}} [{r['lo']:+.4f}, {r['hi']:+.4f}]<extra></extra>"),
                          row=1, col=ci)
        fig.add_vline(x=0, line=dict(color=p["text"], dash="dash", width=1.5), row=1, col=ci)
    fig.update_layout(**theme.plotly_layout(mode, height=max(300, 60 + 34 * len(df) // len(facets)), title=title,
                                            margin=dict(l=40, r=20, t=80, b=50)))
    fig.update_yaxes(autorange="reversed")
    fig.add_annotation(text=f"0 = {zero_label}. Circle: the interval contains 0. Diamond: it does not.", xref="paper", yref="paper", x=0, y=-0.18,
                       showarrow=False, font=dict(color=p["muted"], size=12), xanchor="left")
    for a in fig.layout.annotations:
        a.font.color = p["text"] if a.text and not a.text.startswith("0 =") else p["muted"]
    return fig


def probability_bars(probs: dict[str, float], base_series: float | None, base_pooled: float | None, mode: str = "dark") -> go.Figure:
    """One forecast row from the assistant: each model's probability beside the base rates. Always includes the base rate."""
    p = theme.palette(mode)
    items = list(probs.items())
    if base_series is not None:
        items.append(("base rate, this series (before test)", base_series))
    if base_pooled is not None:
        items.append(("base rate, all series (test period)", base_pooled))
    fig = _fig(mode, height=70 + 46 * len(items), margin=dict(l=10, r=20, t=10, b=30), xaxis=dict(range=[0, 1], tickformat=".0%"))
    colors = [theme.MODEL_COLORS["A+"]] * len(probs) + [p["muted"]] * (len(items) - len(probs))
    fig.add_trace(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h", marker_color=colors,
                         text=[f"{v:.0%}" for _, v in items], textposition="outside", hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    return fig


# ---- graph ------------------------------------------------------------------------------------------------------------------------

def graph_figure(G: nx.DiGraph, pos: dict[str, tuple[float, float]], edges: pd.DataFrame, path: list[str] | None = None,
                 mode: str = "dark", show_labels: bool = True) -> go.Figure:
    """Nodes on a circle grouped by axis, the chosen edges as faint lines and the path (if any) as a thick line with arrow heads."""
    p = theme.palette(mode)
    fig = _fig(mode, height=720, showlegend=True, margin=dict(l=10, r=10, t=10, b=10),
               xaxis=dict(visible=False, range=[-1.55, 1.55]), yaxis=dict(visible=False, range=[-1.35, 1.35], scaleanchor="x"),
               legend=dict(orientation="h", y=-0.02, bgcolor="rgba(0,0,0,0)"))
    ex, ey = [], []
    for _, e in edges.iterrows():
        x0, y0 = pos[e["source"]]
        x1, y1 = pos[e["target"]]
        ex += [x0, x1, None]
        ey += [y0, y1, None]
    if ex:
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=theme.hex_to_rgba(p["muted"], 0.35), width=1), hoverinfo="skip",
                                 name="strongest edges", showlegend=True))
    path = path or []
    on_path = set(path)
    if len(path) > 1:
        px, py = [], []
        for u, v in zip(path, path[1:]):
            (x0, y0), (x1, y1) = pos[u], pos[v]
            px += [x0, x1, None]
            py += [y0, y1, None]
            fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3,
                               arrowsize=1.6, arrowwidth=3, arrowcolor=p["primary"], standoff=9)
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color=p["primary"], width=4), name="path", hoverinfo="skip"))
    for axis in dict.fromkeys(d.get("axis") for _, d in G.nodes(data=True)):
        nodes = [n for n in G.nodes if G.nodes[n].get("axis") == axis]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text" if show_labels else "markers",
            name=axis.replace("_", " "), marker=dict(size=[18 if n in on_path else 11 for n in nodes], color=theme.AXIS_COLORS.get(axis, p["muted"]),
                                                      line=dict(color=p["text"] if on_path else p["bg"], width=2)),
            text=[G.nodes[n]["label"] if (show_labels and (not on_path or n in on_path)) else "" for n in nodes],
            textposition=["top center" if pos[n][1] > 0 else "bottom center" for n in nodes], textfont=dict(size=10, color=p["text"]),
            customdata=[[G.nodes[n]["label"], G.nodes[n].get("n_reports", 0)] for n in nodes],
            hovertemplate="%{customdata[0]}<br>%{customdata[1]:,} reports<extra></extra>"))
    return fig


def step_chain(labels: list[str], probs: list[float], mode: str = "dark") -> go.Figure:
    """A path drawn as a left-to-right chain; each arrow shows P(next label | previous label) among reports with the previous label."""
    p = theme.palette(mode)
    n = len(labels)
    fig = _fig(mode, height=180, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False, range=[-0.5, n - 0.5]),
               yaxis=dict(visible=False, range=[-1, 1]), showlegend=False)
    fig.add_trace(go.Scatter(x=list(range(n)), y=[0] * n, mode="markers+text", text=labels, textposition="top center",
                             marker=dict(size=22, color=p["primary"], line=dict(color=p["bg"], width=2)), hoverinfo="skip",
                             textfont=dict(color=p["text"], size=12)))
    for i, pr in enumerate(probs):
        fig.add_annotation(x=i + 1, y=0, ax=i, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=3,
                           arrowcolor=p["primary"], standoff=14, startstandoff=14)
        fig.add_annotation(x=i + 0.5, y=-0.35, text=f"{pr:.0%} also carry it", showarrow=False, font=dict(color=p["muted"], size=11))
    return fig


# ---- trends -----------------------------------------------------------------------------------------------------------------------

CATEGORY_COLORS = {"procedural_deviation": "#38BDF8", "altitude_track_deviation": "#2DD4BF", "runway_ground_safety": "#FB7185",
                   "airspace_atc_conflict": "#A78BFA", "equipment_problem": "#94A3B8"}


def trend_lines(counts: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    fig = _fig(mode, title=title, height=400, yaxis_title="Reports filed", xaxis_title="Month", hovermode="x unified",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    for c in counts.columns:
        fig.add_trace(go.Scatter(x=counts.index, y=counts[c], mode="lines", name=pretty_category(c),
                                 line=dict(color=CATEGORY_COLORS.get(c), width=2)))
    fig.update_xaxes(tickangle=-45)
    return fig


def heatmap(matrix: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    p = theme.palette(mode)
    fig = _fig(mode, title=title, height=60 + 42 * len(matrix))
    fig.add_trace(go.Heatmap(z=matrix.values, x=[pretty_category(c) for c in matrix.columns], y=list(matrix.index),
                             colorscale=[[0, p["surface"]], [1, p["primary"]]], text=matrix.values, texttemplate="%{text}",
                             hovertemplate="%{y}, %{x}: %{z} reports<extra></extra>", showscale=False))
    fig.update_yaxes(autorange="reversed")
    return fig


def share_lines(long: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    fig = _fig(mode, title=title, height=400, yaxis_title="Share of reports", xaxis_title="Year", hovermode="x unified",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(tickformat=".0%")
    for f, g in long.groupby("factor"):
        fig.add_trace(go.Scatter(x=g["year"], y=g["share"], mode="lines+markers", name=f))
    return fig


# ---- reader and evaluation --------------------------------------------------------------------------------------------------------

def f1_bars(f1: pd.DataFrame, axis: str, metric: str = "micro_f1", mode: str = "dark") -> go.Figure:
    """F1 of every reader on one axis with its 95% interval (the lo and hi columns of the same metric)."""
    p = theme.palette(mode)
    d = f1[f1["axis"] == axis].sort_values(metric)
    lo, hi = metric.replace("_f1", "_lo"), metric.replace("_f1", "_hi")
    fig = _fig(mode, height=60 + 52 * len(d), xaxis=dict(range=[0, 1], title=f"{'Micro' if metric == 'micro_f1' else 'Macro'} F1 vs analysts' codes",
                                                          gridcolor=p["border"]), margin=dict(l=10, r=30, t=10, b=50))
    fig.add_trace(go.Bar(x=d[metric], y=d["system_name"], orientation="h", marker_color=[READER_COLORS.get(s, p["muted"]) for s in d["system"]],
                         error_x=dict(type="data", symmetric=False, array=(d[hi] - d[metric]).tolist(), arrayminus=(d[metric] - d[lo]).tolist(),
                                      color=p["text"], thickness=1.5),
                         text=[f"{v:.3f}" for v in d[metric]], textposition="inside", insidetextanchor="start", hoverinfo="skip"))
    return fig


def flip_bars(rob: pd.DataFrame, mode: str = "dark") -> go.Figure:
    """Robustness: share of reports whose predicted label set changed after an edit that should not change it (ideal 0)."""
    p = theme.palette(mode)
    fig = _fig(mode, height=420, barmode="group", yaxis=dict(title="Flip rate (ideal 0)", tickformat=".0%", gridcolor=p["border"]),
               xaxis_title="Label axis", legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    cols = {"reword": "#38BDF8", "entities": "#2DD4BF", "typos": "#A78BFA", "all": "#94A3B8"}
    for edit, g in rob.groupby("edit", sort=False):
        fig.add_trace(go.Bar(x=g["axis"].str.replace("_", " "), y=g["flip"], name=edit, marker_color=cols.get(edit),
                             error_y=dict(type="data", symmetric=False, array=(g["flip_hi"] - g["flip"]).tolist(),
                                          arrayminus=(g["flip"] - g["flip_lo"]).tolist(), color=p["text"], thickness=1.2)))
    return fig


def citation_bars(prec: dict[str, tuple[int, int]], mode: str = "dark") -> go.Figure:
    """Supported citations out of the decided ones, per kind. Good/bad colours are for check results only."""
    p = theme.palette(mode)
    kinds = [k for k in prec if k != "all"]
    sup = [prec[k][0] for k in kinds]
    bad = [prec[k][1] - prec[k][0] for k in kinds]
    fig = _fig(mode, height=60 + 60 * len(kinds), barmode="stack", margin=dict(l=10, r=20, t=10, b=40), xaxis_title="Citations shown")
    fig.add_trace(go.Bar(y=kinds, x=sup, orientation="h", name="supported by the analysts' codes", marker_color=p["good"]))
    fig.add_trace(go.Bar(y=kinds, x=bad, orientation="h", name="not in the analysts' codes", marker_color=p["bad"]))
    fig.update_layout(legend=dict(orientation="h", y=-0.4, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(autorange="reversed")
    return fig
