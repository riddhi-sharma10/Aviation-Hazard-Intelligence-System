"""The priority score of a candidate item (D-35). A transparent weighted sum whose every part is shown with the item:

    score = w_excess * (excess over the series' own baseline in SD, between 0 and the cap, divided by the cap)
          + w_theme  * (the largest rise in the share of one classifier label against the series' earlier months)
          + w_graph  * (strength of one graph path from that label to the hazard category; 0 unless switched on)

It is a rule under stated assumptions. It is NOT a measure of risk, it does not use forecast probabilities (weak, D-25; ranking series by them is forbidden
by docs/results/phase3_forecast.md), and nothing here has been validated against real investigations. A graph path shows association, never causation.
"""

from __future__ import annotations

from .candidates import Item


def components(item: Item, cap: float) -> dict:
    return {"excess": min(max(item.excess_sd, 0.0), cap) / cap if item.baseline_ok else 0.0,
            "theme": item.theme_share if item.baseline_ok else 0.0,
            "graph": item.graph_strength if item.baseline_ok else 0.0}


def score_item(item: Item, weights: dict, cap: float) -> float:
    c = components(item, cap)
    return weights["excess_sd"] * c["excess"] + weights["theme_share"] * c["theme"] + weights["graph_path"] * c["graph"]


def score_items(items: list[Item], cfg: dict, graph=None) -> list[Item]:
    """Set `score` and `components` on every item (in place) and return them. `graph` is an optional label graph (networkx) used only when w_graph > 0."""
    pc = cfg["planner"]
    w, cap = pc["weights"], pc["cap_excess_sd"]
    if w["graph_path"] > 0 and graph is not None:
        for it in items:
            if it.theme_label and it.baseline_ok:
                it.graph_strength, it.graph_path = graph_strength(graph, it.theme_label, it.category)
    for it in items:
        it.components = components(it, cap)
        it.score = score_item(it, w, cap)
    return items


def graph_strength(G, theme_label: str, category: str) -> tuple[float, list[str] | None]:
    """Strength (the smallest conditional probability along the path, 0 to 1) of the A* path from the theme label to the hazard category, and the path
    as labels; (0.0, None) when there is none. Uses the same graph evidence the assistant cites."""
    from ..assistant import graph_evidence
    ev = graph_evidence.link(theme_label, f"hazard:{category}", G=G)
    if ev is None:
        return 0.0, None
    steps = ev.payload["steps"]
    return float(min(s["cond_prob"] for s in steps)), [steps[0]["from"]] + [s["to"] for s in steps]
