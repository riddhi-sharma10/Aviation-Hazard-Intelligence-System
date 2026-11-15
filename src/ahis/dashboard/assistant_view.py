"""Glue for the Assistant page: ask one question, check its citations, and turn the result into display-ready pieces.

The assistant itself is `ahis.assistant.compose.answer` (rule-based router, retrieval over a local embedding index, fixed templates).
Nothing here generates text. The citation check is `ahis.assistant.verify.check_answer` against the analysts' codes.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from ..assistant.types import Answer

SHOW_REPORT_CARDS = 5

EXAMPLES = {
    "Reports about fatigue": "Show me reports where fatigue was a factor.",
    "Reports about ground excursions": "Find reports about ground excursions.",
    "Link: fatigue and workload": "How is fatigue associated with workload?",
    "Does staffing cause workload?": "Does staffing cause workload problems?",
    "Forecast: Eastern, March 2025": "What was the forecast for procedural deviation reports in the Eastern region in March 2025?",
    "Forecast for Alaska": "What is the forecast for procedural deviations in Alaska in February 2025?",
    "Which region is most dangerous?": "Which region is the most dangerous?",
    "Known failure: satellite": "Show me reports about a satellite colliding with a spacecraft.",
}

REFUSAL_MEANING = {
    "no_evidence": "Too few reports are similar enough to the question, so nothing is shown rather than something weak.",
    "not_in_data": "The question asks for something the reports do not contain.",
    "unknown_label": "The question names a label that is not in the taxonomy.",
    "no_path": "The two labels do not co-occur on enough reports (at least 20, and more often than chance) to form an edge.",
    "dropped_region": "No forecast exists for that region (D-19).",
    "month_out_of_range": "Forecasts exist only for 2024-01 to 2026-05; earlier months were used to fit the models.",
    "future_month": "There is no data after the last month.",
    "series_not_viable": "That region and category do not have enough reports to forecast.",
    "series_month_not_covered": "The elevated flag is undefined for that month.",
    "ranking_request": "Series are never ranked: each has only 5 to 9 elevated months, far too few to call one strongest or weakest.",
    "out_of_scope": "This kind of question is outside what the assistant answers.",
    "unclear_forecast": "A forecast question needs a region, a hazard category and a month.",
}

_STATUS_KIND = {"supported": "good", "not_supported": "bad", "cannot_tell": "muted"}


def ask(question: str, corpus, item_id: int, answer_fn=None, check_fn=None) -> dict:
    """Answer one question. Returns {id, question, answer, verdicts}; `verdicts` is None when no corpus was given for the check.

    `answer_fn` and `check_fn` are injectable for tests. Errors that mean 'a file is missing' become a refused Answer with a clear reason."""
    if answer_fn is None:
        from ..assistant.compose import answer as answer_fn
    if check_fn is None:
        from ..assistant.verify import check_answer as check_fn
    try:
        ans = answer_fn(question)
    except (RuntimeError, FileNotFoundError) as e:
        ans = Answer(text=f"I cannot answer yet: {e}", citations=[], refused=True, reason="no_evidence")
    verdicts = check_fn(ans, corpus) if corpus is not None and not ans.refused else None
    return {"id": item_id, "question": question, "answer": ans, "verdicts": verdicts}


def verdict_summary(verdicts) -> list[tuple[str, int, str]]:
    """[(status, count, badge kind)] for the statuses that occur, in a fixed order."""
    c = Counter(v.status for v in verdicts)
    return [(s, c[s], _STATUS_KIND[s]) for s in ("supported", "not_supported", "cannot_tell") if c[s]]


def verdict_frame(verdicts) -> pd.DataFrame:
    return pd.DataFrame([{"unit": v.unit, "kind": v.kind, "claim": v.claim, "status": v.status.replace("_", " "), "why": v.reason} for v in verdicts])
