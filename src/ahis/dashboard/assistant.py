"""Glue for the Assistant page (spec page 6): ask one question, check its citations, and turn the result into display-ready pieces.

The assistant is `ahis.assistant.compose.answer` (rule-based router, retrieval over a local embedding index, fixed templates). Nothing here
generates text and there is no LLM (D-42). The citation check is `ahis.assistant.verify.check_answer` against the analysts' codes, and a
verdict is worded "supported by the analysts' codes", never "shown in the report".
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from ..assistant.types import Answer
from . import mdtables as md

ASSISTANT_MD = "docs/results/phase5_assistant.md"
SHOW_REPORT_CARDS = 5

# Click-to-ask examples, grouped by the kind of question (spec page 6).
EXAMPLE_GROUPS = {
    "Report": {"Reports about fatigue": "Show me reports where fatigue was a factor.",
               "Reports about ground excursions": "Find reports about ground excursions."},
    "Link": {"Fatigue and workload": "How is fatigue associated with workload?",
             "Does staffing cause workload?": "Does staffing cause workload problems?"},
    "Forecast": {"Eastern, March 2025": "What was the forecast for procedural deviation reports in the Eastern region in March 2025?",
                 "Alaska (a refusal)": "What is the forecast for procedural deviations in Alaska in February 2025?"},
    "Refusal and known failure": {"Which region is most dangerous?": "Which region is the most dangerous?",
                                  "Known failure: satellite": "Show me reports about a satellite colliding with a spacecraft."},
}
EXAMPLES = {label: q for group in EXAMPLE_GROUPS.values() for label, q in group.items()}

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
STATUS_KIND = {"supported": "good", "not_supported": "bad", "cannot_tell": "muted"}
STATUS_TEXT = {"supported": "supported by the analysts' codes", "not_supported": "not in the analysts' codes", "cannot_tell": "cannot tell"}
TEMPLATE_NOTE = ("The answer step is a fixed template over the retrieved evidence, not an LLM (D-42): it cannot invent a report ID or a claim, "
                 "and a question outside the kinds above can be refused. That is the intended behaviour.")
# The three failures of the test run, as the page words them (phase5_assistant.md "Failures"). Read from the file when it is there.
KNOWN_FAILURE_QUESTIONS = {"T12": "Is workload the reason for track and heading deviations?",
                           "T19": "Find reports about underwater submarine incidents.",
                           "T20": "Tell me the name of the pilot who wrote one of the fatigue reports."}


def ask(question: str, corpus, item_id: int, answer_fn=None, check_fn=None) -> dict:
    """Answer one question. Returns {id, question, answer, verdicts}; `verdicts` is None when no corpus was given or the answer is a refusal.

    `answer_fn` and `check_fn` are injectable for tests. A missing file becomes a refused Answer with a clear reason, never a traceback."""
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
    return [(s, c[s], STATUS_KIND[s]) for s in ("supported", "not_supported", "cannot_tell") if c[s]]


def verdict_frame(verdicts) -> pd.DataFrame:
    return pd.DataFrame([{"unit": v.unit, "kind": v.kind, "claim": v.claim, "status": STATUS_TEXT.get(v.status, v.status), "why": v.reason} for v in verdicts],
                        columns=["unit", "kind", "claim", "status", "why"])


def verdict_by_acn(verdicts) -> dict[str, str]:
    """ACN -> status for the report citations, so a report card can wear its own badge."""
    return {str(v.unit): v.status for v in verdicts if v.kind == "report"}


def known_failures(path: str = ASSISTANT_MD) -> pd.DataFrame:
    """The failures table of the test run (question, what happened, cause), as written in the results file. None was patched after the test."""
    return md.find_table(path, "Failures", must_have="cause")


def report_card(ev) -> dict:
    """The display fields of one cited report: acn, similarity, month, region, the narrative snippet and the codes, human and reader."""
    p = ev.payload
    return {"acn": ev.acns[0], "similarity": ev.score, "month": p.get("month", ""), "region": p.get("region", ""), "snippet": p.get("snippet", ""),
            "analysts": {a: sorted(l) for a, l in (p.get("human_codes") or {}).items() if l},
            "reader": {a: sorted(l) for a, l in (p.get("predicted_labels") or {}).items() if l}}
