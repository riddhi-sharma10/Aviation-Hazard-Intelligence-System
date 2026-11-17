"""Plotly figure builders. Every function returns a `plotly.graph_objects.Figure` and takes the theme mode ('dark' or 'light').

Conventions (spec section 4): the forecast models keep one colour and line style everywhere, B visually distinct; the base rate is always a
dashed line; lines are labelled directly as well as by colour; intervals are the 95% intervals read from the saved result tables; green and red
appear only for check results.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import theme
from .forecast import GROUPS, MODELS, pretty_category

READER_BAR_COLORS = {"tfidf_logreg": "#38BDF8", "distilbert": "#2DD4BF", "distilbert_512": "#5EEAD4", "mini_transformer_small": "#A78BFA",
                     "mini_transformer_base": "#C4B5FD", "keyword_rules": "#7C8DA6", "prevalence": "#4B5E78"}
CATEGORY_COLORS = {"procedural_deviation": "#38BDF8", "altitude_track_deviation": "#2DD4BF", "runway_ground_safety": "#FB7185",
                   "airspace_atc_conflict": "#A78BFA", "equipment_problem": "#94A3B8"}
EDIT_COLORS = {"reword": "#38BDF8", "entities": "#2DD4BF", "typos": "#A78BFA", "all": "#94A3B8"}


def _fig(mode: str, **extra) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**theme.plotly_layout(mode, **extra))
    return fig


# ---- forecast ---------------------------------------------------------------------------------------------------------------------

def forecast_lines(frame: pd.DataFrame, base_series: float, base_pooled: float | None, groups=GROUPS, mode: str = "dark", title: str = "") -> go.Figure:
    """Probability of an elevated month per test month for each model, the expert rules if the frame has them, the base rate as a dashed
    line, and the elevated months marked on the floor of the chart."""
    cols = [g for g in (*groups, "rules") if g in frame.columns and frame[g].notna().any()]
    fig = _fig(mode, title=title, height=440, yaxis_title="Probability of an elevated month", xaxis_title="Month", hovermode="x unified",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    for g in cols:
        fig.add_trace(go.Scatter(x=frame["month"], y=frame[g], mode="lines+markers", name=theme.MODEL_NAMES[g],
                                 line=dict(color=theme.MODEL_COLORS[g], dash=theme.MODEL_DASH[g], width=3 if g == "B" else 2), marker=dict(size=5)))
    el = frame[frame["target"] == 1]
    if not el.empty:
        p = theme.palette(mode)
        fig.add_trace(go.Scatter(x=el["month"], y=[0.0] * len(el), mode="markers", name="Elevated month (actual)",
                                 marker=dict(symbol="triangle-up", size=11, color=p["text"], line=dict(color=p["bg"], width=1)),
                                 hovertemplate="%{x}: this month was elevated<extra></extra>"))
    col = theme.base_rate_color(mode)
    fig.add_hline(y=base_series, line=dict(color=col, dash="dash", width=1.5), annotation_text=f"base rate before the test period {base_series:.0%}",
                  annotation_position="top left", annotation_font_color=col)
    if base_pooled is not None:
        fig.add_hline(y=base_pooled, line=dict(color=col, dash="dot", width=1), annotation_text=f"pooled test base rate {base_pooled:.0%}",
                      annotation_position="bottom right", annotation_font_color=col)
    top = max(0.5, float(pd.concat([frame[g] for g in cols]).max()) * 1.15) if cols else 0.5
    fig.update_yaxes(range=[-0.04, min(1.0, top)], tickformat=".0%")
    fig.update_xaxes(tickangle=-45)
    return fig


def pooled_metric(pooled: pd.DataFrame, metric: str = "pr_auc", mode: str = "dark", include_rules: bool = False) -> go.Figure:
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
            fig.add_trace(go.Scatter(x=[r[metric]], y=[theme.MODEL_NAMES[g]], mode="markers", showlegend=False, marker=dict(size=11, color=theme.MODEL_COLORS[g]),
                                     error_x=dict(type="data", symmetric=False, array=[r[metric + "_hi"] - r[metric]], arrayminus=[r[metric] - r[metric + "_lo"]],
                                                  color=theme.MODEL_COLORS[g], thickness=2),
                                     hovertemplate=f"{g}: %{{x:.3f}} [{r[metric + '_lo']:.3f}, {r[metric + '_hi']:.3f}]<extra></extra>"), row=1, col=ci)
        br = float(pooled["base_rate"].iloc[0])
        ref, text = {"pr_auc": (br, "no skill (= base rate)"), "roc_auc": (0.5, "no skill"), "brier": (br * (1 - br), "constant that knew the base rate")}[metric]
        fig.add_vline(x=ref, line=dict(color=p["text"], dash="dash", width=1.5), row=1, col=ci, annotation_text=text, annotation_font_color=p["text"],
                      annotation_position="top")
    fig.update_layout(**theme.plotly_layout(mode, height=380, title=names[metric], margin=dict(l=40, r=20, t=90, b=40)))
    fig.update_yaxes(autorange="reversed")
    for a in fig.layout.annotations:
        a.font.color = p["text"]
    return fig


def forest(df: pd.DataFrame, label_col: str, mode: str = "dark", title: str = "", facet_col: str | None = None, color_col: str | None = None,
           zero_label: str = "no difference") -> go.Figure:
    """Differences with 95% intervals (columns diff, lo, hi). A dashed line at 0 marks no difference. Circle: the interval contains 0. Diamond: it does not."""
    p = theme.palette(mode)
    facets = list(dict.fromkeys(df[facet_col])) if facet_col else [None]
    fig = make_subplots(rows=1, cols=len(facets), shared_yaxes=True, subplot_titles=[str(f) for f in facets] if facet_col else None, horizontal_spacing=0.06)
    for ci, f in enumerate(facets, start=1):
        d = df if f is None else df[df[facet_col] == f]
        for _, r in d.iterrows():
            crosses = r["lo"] <= 0 <= r["hi"]
            col = theme.MODEL_COLORS["B"] if color_col is None else theme.MODEL_COLORS.get(str(r[color_col]), p["primary"])
            fig.add_trace(go.Scatter(x=[r["diff"]], y=[r[label_col]], mode="markers", showlegend=False,
                                     marker=dict(size=11, color=col, symbol="circle" if crosses else "diamond"),
                                     error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["diff"]], arrayminus=[r["diff"] - r["lo"]], color=col, thickness=2),
                                     hovertemplate=f"{r[label_col]}: %{{x:+.4f}} [{r['lo']:+.4f}, {r['hi']:+.4f}]<extra></extra>"), row=1, col=ci)
        fig.add_vline(x=0, line=dict(color=p["text"], dash="dash", width=1.5), row=1, col=ci)
    fig.update_layout(**theme.plotly_layout(mode, height=max(300, 90 + 34 * len(df) // len(facets)), title=title, margin=dict(l=40, r=20, t=80, b=60)))
    fig.update_yaxes(autorange="reversed")
    for a in fig.layout.annotations:
        a.font.color = p["text"]
    fig.add_annotation(text=f"0 = {zero_label}. Circle: the interval contains 0. Diamond: it does not.", xref="paper", yref="paper", x=0, y=-0.2,
                       showarrow=False, font=dict(color=p["muted"], size=12), xanchor="left")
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
    fig.add_trace(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h", marker_color=colors, text=[f"{v:.0%}" for _, v in items],
                         textposition="outside", hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    return fig


def level_bars(levels: pd.DataFrame, base_rate: float, mode: str = "dark") -> go.Figure:
    """Elevated rate at each expert-rule level (LOW, MEDIUM, HIGH) beside the base rate. Bars are not ordered by value: the levels keep their own order."""
    p = theme.palette(mode)
    fig = _fig(mode, height=300, yaxis=dict(range=[0, 0.5], tickformat=".0%", title="Elevated rate", gridcolor=p["border"]), margin=dict(l=40, r=20, t=20, b=40))
    fig.add_trace(go.Bar(x=levels["level"], y=levels["elevated_rate"], marker_color=theme.MODEL_COLORS["rules"],
                         text=[f"{r:.0%} ({int(e)} of {int(n)})" for r, e, n in zip(levels["elevated_rate"], levels["elevated"], levels["rows"])], textposition="outside"))
    fig.add_hline(y=base_rate, line=dict(color=theme.base_rate_color(mode), dash="dash", width=1.5), annotation_text=f"base rate {base_rate:.1%}",
                  annotation_font_color=theme.base_rate_color(mode))
    return fig


# ---- graph ------------------------------------------------------------------------------------------------------------------------

def graph_figure(G: nx.DiGraph, pos: dict[str, tuple[float, float]], edges: pd.DataFrame, path: list[str] | None = None, mode: str = "dark",
                 show_labels: bool = True, highlight: str | None = None) -> go.Figure:
    """Nodes on a circle grouped by axis, the chosen edges as faint lines, the path (if any) as a thick line with arrow heads, one node ringed."""
    p = theme.palette(mode)
    fig = _fig(mode, height=720, showlegend=True, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False, range=[-1.55, 1.55]),
               yaxis=dict(visible=False, range=[-1.35, 1.35], scaleanchor="x"), legend=dict(orientation="h", y=-0.02, bgcolor="rgba(0,0,0,0)"))
    ex, ey = [], []
    for _, e in edges.iterrows():
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        ex += [x0, x1, None]
        ey += [y0, y1, None]
    if ex:
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=theme.hex_to_rgba(p["muted"], 0.35), width=1), hoverinfo="skip", name="strongest edges"))
    path = path or []
    on_path = set(path) | ({highlight} if highlight else set())
    if len(path) > 1:
        px, py = [], []
        for u, v in zip(path, path[1:]):
            (x0, y0), (x1, y1) = pos[u], pos[v]
            px += [x0, x1, None]
            py += [y0, y1, None]
            fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.6,
                               arrowwidth=3, arrowcolor=p["primary"], standoff=9)
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color=p["primary"], width=4), name="path", hoverinfo="skip"))
    for axis in dict.fromkeys(d.get("axis") for _, d in G.nodes(data=True)):
        nodes = [n for n in G.nodes if G.nodes[n].get("axis") == axis]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text" if show_labels else "markers", name=str(axis).replace("_", " "),
            marker=dict(size=[18 if n in on_path else 11 for n in nodes], color=theme.AXIS_COLORS.get(axis, p["muted"]),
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
    fig = _fig(mode, height=180, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False, range=[-0.5, n - 0.5]), yaxis=dict(visible=False, range=[-1, 1]),
               showlegend=False)
    fig.add_trace(go.Scatter(x=list(range(n)), y=[0] * n, mode="markers+text", text=labels, textposition="top center",
                             marker=dict(size=22, color=p["primary"], line=dict(color=p["bg"], width=2)), hoverinfo="skip", textfont=dict(color=p["text"], size=12)))
    for i, pr in enumerate(probs):
        fig.add_annotation(x=i + 1, y=0, ax=i, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=3,
                           arrowcolor=p["primary"], standoff=14, startstandoff=14)
        fig.add_annotation(x=i + 0.5, y=-0.35, text=f"{pr:.0%} also carry it", showarrow=False, font=dict(color=p["muted"], size=11))
    return fig


def nodes_expanded(res: pd.DataFrame, mode: str = "dark") -> go.Figure:
    """Nodes expanded by each search on one query (fewer is better); only the searches that found a path."""
    ok = res[res["found"]]
    fig = _fig(mode, height=320, title="Nodes expanded (fewer is better)")
    fig.add_trace(go.Bar(x=ok["algorithm"], y=ok["nodes expanded"], marker_color=theme.palette(mode)["primary"]))
    return fig


# ---- trends -----------------------------------------------------------------------------------------------------------------------

def trend_lines(counts: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    fig = _fig(mode, title=title, height=400, yaxis_title="Reports filed", xaxis_title="Month", hovermode="x unified",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    for c in counts.columns:
        fig.add_trace(go.Scatter(x=counts.index, y=counts[c], mode="lines", name=pretty_category(c), line=dict(color=CATEGORY_COLORS.get(c), width=2)))
    fig.update_xaxes(tickangle=-45)
    return fig


def heatmap(matrix: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    p = theme.palette(mode)
    fig = _fig(mode, title=title, height=80 + 42 * len(matrix))
    fig.add_trace(go.Heatmap(z=matrix.values, x=[pretty_category(c) for c in matrix.columns], y=list(matrix.index), colorscale=[[0, p["surface"]], [1, p["primary"]]],
                             text=matrix.values, texttemplate="%{text}", hovertemplate="%{y}, %{x}: %{z} reports<extra></extra>", showscale=False))
    fig.update_yaxes(autorange="reversed")
    return fig


def share_lines(long: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    fig = _fig(mode, title=title, height=400, yaxis_title="Share of reports", xaxis_title="Year", hovermode="x unified",
               legend=dict(orientation="h", y=-0.22, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(tickformat=".0%")
    for f, g in long.groupby("factor"):
        fig.add_trace(go.Scatter(x=g["year"], y=g["share"], mode="lines+markers", name=f))
    return fig


def share_compare(long_reader: pd.DataFrame, long_analysts: pd.DataFrame, mode: str = "dark", title: str = "") -> go.Figure:
    """Figure 2 of the report: the share of reports carrying each factor by year, analysts' codes (solid) against the classifier (dashed), one colour per factor."""
    palette = ["#38BDF8", "#34D399", "#A78BFA", "#FB7185", "#F5A524", "#94A3B8", "#2DD4BF", "#E879F9"]
    factors = list(dict.fromkeys(list(long_analysts["factor"]) + list(long_reader["factor"])))
    fig = _fig(mode, title=title, height=420, yaxis_title="Share of reports", xaxis_title="Year", hovermode="x unified",
               legend=dict(orientation="h", y=-0.28, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(tickformat=".0%")
    for i, f in enumerate(factors):
        col = palette[i % len(palette)]
        for src, df, dash in (("analysts", long_analysts, "solid"), ("classifier", long_reader, "dash")):
            g = df[df["factor"] == f]
            if not g.empty:
                fig.add_trace(go.Scatter(x=g["year"], y=g["share"], mode="lines+markers", name=f"{f} ({src})", line=dict(color=col, dash=dash, width=2)))
    return fig


def trend_intervals(trend: pd.DataFrame, mode: str = "dark") -> go.Figure:
    """The descriptive trend per category: change in monthly reports per year with its approximate 95% interval."""
    d = trend.dropna(subset=["change_per_year"]).copy()
    d["name"] = d["category"].map(pretty_category)
    d["diff"], d["lo"], d["hi"] = d["change_per_year"], d["lo"], d["hi"]
    return forest(d, "name", mode, "Change in reports per month, per year (descriptive)", zero_label="no trend")


# ---- reader and evaluation --------------------------------------------------------------------------------------------------------

def f1_bars(f1: pd.DataFrame, axis: str, metric: str = "micro_f1", mode: str = "dark") -> go.Figure:
    """F1 of every reader on one axis with its 95% interval (the lo and hi columns of the same metric)."""
    p = theme.palette(mode)
    d = f1[f1["axis"] == axis].sort_values(metric)
    lo, hi = metric.replace("_f1", "_lo"), metric.replace("_f1", "_hi")
    fig = _fig(mode, height=70 + 52 * len(d), xaxis=dict(range=[0, 1], title=f"{'Micro' if metric == 'micro_f1' else 'Macro'} F1 against the analysts' codes", gridcolor=p["border"]),
               margin=dict(l=10, r=30, t=10, b=50))
    fig.add_trace(go.Bar(x=d[metric], y=d["system_name"], orientation="h", marker_color=[READER_BAR_COLORS.get(s, p["muted"]) for s in d["system"]],
                         error_x=dict(type="data", symmetric=False, array=(d[hi] - d[metric]).tolist(), arrayminus=(d[metric] - d[lo]).tolist(), color=p["text"], thickness=1.5),
                         text=[f"{v:.3f}" for v in d[metric]], textposition="inside", insidetextanchor="start", hoverinfo="skip"))
    return fig


def per_class_bars(pc: pd.DataFrame, axis: str, mode: str = "dark") -> go.Figure:
    """F1 per label for the chosen reader on one axis, with the number of gold reports (support) beside each label."""
    p = theme.palette(mode)
    d = pc[pc["axis"] == axis].sort_values("f1")
    fig = _fig(mode, height=80 + 30 * len(d), xaxis=dict(range=[0, 1.05], title="F1 against the analysts' codes", gridcolor=p["border"]), margin=dict(l=10, r=30, t=10, b=50))
    fig.add_trace(go.Bar(x=d["f1"], y=[f"{l} (n={int(s)})" for l, s in zip(d["label"], d["support"])], orientation="h", marker_color=theme.AXIS_COLORS.get(axis, p["primary"]),
                         text=[f"{v:.2f}" for v in d["f1"]], textposition="outside", hoverinfo="skip"))
    return fig


def probability_chips(df: pd.DataFrame, analysts: set[str], mode: str = "dark") -> go.Figure:
    """The reader's probability for every label of one axis on one report. Labels the analysts coded are marked with a ring."""
    p = theme.palette(mode)
    d = df.sort_values("prob")
    fig = _fig(mode, height=60 + 26 * len(d), xaxis=dict(range=[0, 1.05], tickformat=".0%", gridcolor=p["border"]), margin=dict(l=10, r=30, t=10, b=30))
    fig.add_trace(go.Bar(x=d["prob"], y=d["label"], orientation="h",
                         marker=dict(color=[theme.READER_COLORS["reader"] if v else theme.hex_to_rgba(theme.READER_COLORS["reader"], 0.35) for v in d["predicted"]],
                                     line=dict(color=[theme.READER_COLORS["analysts"] if l in analysts else "rgba(0,0,0,0)" for l in d["label"]], width=2)),
                         text=[f"{v:.0%}" for v in d["prob"]], textposition="outside", hoverinfo="skip"))
    return fig


def group_f1(tab: pd.DataFrame, axis: str, overall: float | None, mode: str = "dark") -> go.Figure:
    """Micro F1 per group with its interval, for one axis, with the overall F1 as a dashed line. Groups with a flagged gap are drawn as diamonds."""
    p = theme.palette(mode)
    d = tab[tab["axis"] == axis].copy()
    fig = _fig(mode, height=90 + 38 * len(d), xaxis=dict(title="Micro F1 against the analysts' codes", gridcolor=p["border"]), margin=dict(l=10, r=30, t=10, b=50))
    for _, r in d.iterrows():
        flagged = bool(r["flag"])
        fig.add_trace(go.Scatter(x=[r["f1"]], y=[f"{r['group']} (n={r['n']:,})"], mode="markers", showlegend=False,
                                 marker=dict(size=11, symbol="diamond" if flagged else "circle", color=theme.AXIS_COLORS.get(axis, p["primary"])),
                                 error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["f1"]], arrayminus=[r["f1"] - r["lo"]], color=theme.AXIS_COLORS.get(axis, p["primary"]), thickness=2),
                                 hovertemplate=f"{r['group']}: {r['f1']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}], gap {r['gap']:+.3f} {r['flag']}<extra></extra>"))
    if overall is not None:
        fig.add_vline(x=overall, line=dict(color=p["text"], dash="dash", width=1.5), annotation_text=f"all reports {overall:.3f}", annotation_font_color=p["text"])
    fig.update_yaxes(autorange="reversed")
    return fig


def flip_bars(rob: pd.DataFrame, mode: str = "dark") -> go.Figure:
    """Robustness: share of reports whose predicted label set changed after an edit that should not change it (ideal 0)."""
    p = theme.palette(mode)
    fig = _fig(mode, height=420, barmode="group", yaxis=dict(title="Flip rate (ideal 0)", tickformat=".0%", gridcolor=p["border"]), xaxis_title="Label axis",
               legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"))
    for edit, g in rob.groupby("edit", sort=False):
        fig.add_trace(go.Bar(x=g["axis"].str.replace("_", " "), y=g["flip"], name=g["edit_name"].iloc[0], marker_color=EDIT_COLORS.get(edit),
                             error_y=dict(type="data", symmetric=False, array=(g["flip_hi"] - g["flip"]).tolist(), arrayminus=(g["flip"] - g["flip_lo"]).tolist(),
                                          color=p["text"], thickness=1.2)))
    return fig


def citation_bars(prec: dict[str, tuple[int, int]], mode: str = "dark") -> go.Figure:
    """Supported citations out of the decided ones, per kind. Good/bad colours are for check results only."""
    p = theme.palette(mode)
    kinds = [k for k in prec if k != "all"]
    fig = _fig(mode, height=70 + 60 * len(kinds), barmode="stack", margin=dict(l=10, r=20, t=10, b=40), xaxis_title="Citations shown")
    fig.add_trace(go.Bar(y=kinds, x=[prec[k][0] for k in kinds], orientation="h", name="supported by the analysts' codes", marker_color=p["good"]))
    fig.add_trace(go.Bar(y=kinds, x=[prec[k][1] - prec[k][0] for k in kinds], orientation="h", name="not in the analysts' codes", marker_color=p["bad"]))
    fig.update_layout(legend=dict(orientation="h", y=-0.4, bgcolor="rgba(0,0,0,0)"))
    fig.update_yaxes(autorange="reversed")
    return fig


def stability_bars(stab: pd.DataFrame, mode: str = "dark") -> go.Figure:
    """Share of the base plan's items still chosen after one setting moves (1 = the plan did not change)."""
    p = theme.palette(mode)
    d = stab.copy()
    d["name"] = d["change"] + ": " + d["from"].astype(str) + " to " + d["to"].astype(str)
    fig = _fig(mode, height=80 + 30 * len(d), xaxis=dict(range=[0, 1.05], tickformat=".0%", title="Items kept from the base plan", gridcolor=p["border"]),
               margin=dict(l=10, r=30, t=10, b=50))
    fig.add_trace(go.Bar(x=d["items kept"], y=d["name"], orientation="h", marker_color=p["primary"], text=[f"{v:.0%}" for v in d["items kept"]], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    return fig


def model_lab_diagram(steps: list[str], mode: str = "dark") -> go.Figure:
    """The from-scratch Transformer as stacked boxes, top to bottom. A drawing of the code, not of saved weights (none are saved)."""
    p = theme.palette(mode)
    n = len(steps)
    fig = _fig(mode, height=90 * n, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False, range=[0, 1]), yaxis=dict(visible=False, range=[-0.5, n - 0.5]), showlegend=False)
    for i, s in enumerate(steps):
        y = n - 1 - i
        fig.add_shape(type="rect", x0=0.05, x1=0.95, y0=y - 0.36, y1=y + 0.36, line=dict(color=p["primary"], width=2), fillcolor=theme.hex_to_rgba(p["primary"], 0.10))
        fig.add_annotation(x=0.5, y=y, text=s, showarrow=False, font=dict(color=p["text"], size=13), width=700)
        if i < n - 1:
            fig.add_annotation(x=0.5, y=y - 0.4, ax=0.5, ay=y - 0.02, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor=p["muted"])
    return fig
