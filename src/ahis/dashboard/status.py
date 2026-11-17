"""The data status panel (spec section 1): which gitignored artifacts are on this machine and what each missing one blocks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..demo.flow import ARTIFACTS as DEMO_ARTIFACTS
from .mdtables import ROOT

# (path, what it is, how to build it, the pages that stop without it)
_BLOCKS = {
    "data/interim/asrs_clean.csv": "Reports and Reader, Trends, Assistant (citation check), Planner",
    "data/processed/labels/labels_long.csv": "Reports and Reader, Planner",
    "data/processed/graph/ahis_graph.json": "Knowledge Graph, Assistant (link questions), Home tile",
    "data/processed/assistant/meta.csv": "Assistant, Knowledge Graph (report snippets)",
    "data/processed/assistant/embeddings.npy": "Assistant",
    "data/processed/forecast/predictions.csv": "Forecast, Assistant (forecast questions)",
}
EXTRA = [
    ("data/processed/labels/region_month_shares.csv", "the region-month factor shares", "python scripts/label_corpus.py (or the shared Drive copy)",
     "Trends (factor shares)"),
    ("data/processed/forecast/expert_predictions.csv", "the expert-rule probabilities per series-month (optional)",
     "python scripts/make_expert_predictions.py", "Forecast (the expert-rules line on the series chart)"),
]


def artifact_list() -> list[tuple[str, str, str, str]]:
    """Every artifact the dashboard can use: (path, what, how to get it, what stops without it)."""
    rows = [(p, what, how, _BLOCKS.get(p, "a page that needs it")) for p, what, how in DEMO_ARTIFACTS]
    return rows + EXTRA


def check(root: Path | None = None) -> pd.DataFrame:
    """One row per artifact: present or not, its size, what it is, and what stops without it."""
    base = root or ROOT
    rows = []
    for rel, what, how, blocks in artifact_list():
        p = base / rel
        rows.append({"file": rel, "what": what, "present": p.exists(), "size_mb": round(p.stat().st_size / 1e6, 2) if p.exists() else None,
                     "blocks when missing": blocks, "how to get it": how})
    return pd.DataFrame(rows)


def missing(rels: list[str], root: Path | None = None) -> list[str]:
    base = root or ROOT
    return [r for r in rels if not (base / r).exists()]


def info(rel: str) -> tuple[str, str]:
    """(what it is, how to get it) for a path, with a generic answer for an unknown one."""
    for p, what, how, _ in artifact_list():
        if p == rel:
            return what, how
    return "a required file", "see docs/DEMO.md, 'Before you start'"


def summary(frame: pd.DataFrame) -> str:
    n, ok = len(frame), int(frame["present"].sum())
    return f"{ok} of {n} data files present"
