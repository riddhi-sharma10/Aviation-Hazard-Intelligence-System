"""Data for the Features and Limits page (spec page 9): the 15 features, the known limitations, the decision log and how to reproduce."""

from __future__ import annotations

import pandas as pd

from . import mdtables as md
from . import status

AUDIT_MD = "docs/FEATURE_AUDIT.md"
LIMITATIONS_MD = "docs/KNOWN_LIMITATIONS.md"
DECISIONS_MD = "docs/decisions.md"

# The page where each of the 15 features lives (spec page 9: "the page where it lives").
FEATURE_PAGE = {1: "Reports and Reader", 2: "Reports and Reader", 3: "Reports and Reader; Evaluation and Robustness", 4: "Knowledge Graph",
                5: "Knowledge Graph", 6: "Trends", 7: "Forecast", 8: "Forecast", 9: "Forecast; Evaluation and Robustness", 10: "Planner",
                11: "Assistant", 12: "Assistant", 13: "Forecast", 14: "Reports and Reader (the LLM experiment)",
                15: "Reports reader (bias by group); Evaluation and Robustness"}
FEATURE_PAGE[15] = "Reports and Reader (bias by group); Evaluation and Robustness"
SKIPPED = {11: "Skipped on purpose (D-42): the LLM and LangChain answer layer was not built. The answer is a fixed template over retrieved evidence."}

REPRODUCE = [
    ("Run every test", "python -m pytest -q"),
    ("Run only the dashboard tests", "python -m pytest -q -k dashboard"),
    ("Run the end-to-end demo", "python scripts/demo.py --auto"),
    ("Start this dashboard", "streamlit run app/Home.py"),
    ("Build the expert-rule probabilities (optional, for the Forecast chart)", "python scripts/make_expert_predictions.py"),
]
DOWNLOAD_ONCE = ("The MiniLM embedding weights must be downloaded once, with the internet on: HF_HUB_OFFLINE=0 python scripts/ask.py \"test\". "
                 "After that the dashboard works offline.")


def feature_table(path: str = AUDIT_MD) -> pd.DataFrame:
    """The 15 features of the audit with a page column. Feature 11 says it was skipped on purpose (D-42)."""
    t = md.find_table(path, "The 15 features", must_have="Feature")
    t = t[t["#"].str.fullmatch(r"\d+")].copy()
    t["number"] = t["#"].astype(int)
    for c in ("Status", "Evidence", "What is missing or weak", "Feature"):
        t[c] = t[c].map(md.strip_md)
    t["page"] = t["number"].map(FEATURE_PAGE)
    t["note"] = t["number"].map(SKIPPED).fillna("")
    return t[["number", "Feature", "Status", "page", "Evidence", "What is missing or weak", "note"]].reset_index(drop=True)


def limitations(path: str = LIMITATIONS_MD) -> list[tuple[int, str, str]]:
    """The numbered limitations as (number, short title, full text). The title is the bold lead of the item."""
    out = []
    for n, text in md.numbered_list(md.read_text(path)):
        import re
        m = re.match(r"\*\*(.+?)\*\*\s*(.*)$", text)
        title = md.strip_md(m.group(1)).rstrip(".") if m else md.strip_md(text)[:80]
        out.append((n, title, md.strip_md(text)))
    return out


def decisions(path: str = DECISIONS_MD) -> pd.DataFrame:
    return md.decision_log(md.read_text(path))


def search_decisions(log: pd.DataFrame, query: str) -> pd.DataFrame:
    """Decisions whose id, title or text contains every word of `query` (case-insensitive). An empty query returns them all."""
    words = [w for w in query.lower().split() if w]
    if not words:
        return log
    hay = (log["id"] + " " + log["title"] + " " + log["text"]).str.lower()
    mask = pd.Series(True, index=log.index)
    for w in words:
        mask &= hay.str.contains(w, regex=False)
    return log[mask]


def not_in_git() -> pd.DataFrame:
    """The data files that are not in git (gitignored) and how to get each."""
    return pd.DataFrame([{"file": p, "what": what, "how to get it": how} for p, what, how, _ in status.artifact_list()])


# The from-scratch Transformer (D-43) as the code builds it (src/ahis/reader/mini_transformer.py). Drawn as boxes; no weights are saved, so no attention heatmap.
MODEL_LAB_STEPS = [
    "Narrative words -> word ids (vocabulary built from the training narratives)",
    "Token embedding + learned position embedding",
    "Repeat N times: multi-head scaled dot-product self-attention (with a padding mask) + residual + layer norm",
    "Repeat N times: position-wise feed-forward layer + residual + layer norm",
    "Masked mean pooling over the real tokens",
    "One linear head per label axis (anomaly, contributing factor, primary problem, human factor)",
]
MODEL_LAB_SIZES = {"small": "128 wide, 2 layers", "base": "256 wide, 4 layers"}
