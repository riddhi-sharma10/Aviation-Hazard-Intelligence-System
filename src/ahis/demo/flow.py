"""The demo flow: report -> labels -> graph -> forecast -> assistant -> citation check -> the negative result (D-36).

Each step is a `Step(key, title, notice, run)`; `run()` returns the text to print. The steps are built from injected providers so the tests
can drive them with hand-made fixtures. Nothing here calls an LLM or a network service: the assistant is the rule-based Phase 5 one.
Artifacts the demo needs are listed in ARTIFACTS; `missing_artifacts()` names each absent one with the command that builds it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[3]

# (path relative to the repo, what it is, the command that builds it or where it comes from)
ARTIFACTS = [
    ("data/interim/asrs_clean.csv", "the cleaned ASRS reports",
     "python scripts/load_asrs.py --raw-dir data/raw/asrs --out data/interim/asrs_clean.csv (or the shared Drive copy)"),
    ("data/processed/labels/labels_long.csv", "the out-of-fold reader labels", "python scripts/label_corpus.py (or the shared Drive copy)"),
    ("data/processed/graph/ahis_graph.json", "the knowledge graph", "python scripts/build_graph.py"),
    ("data/processed/assistant/meta.csv", "the retrieval index (metadata)", "python scripts/build_index.py"),
    ("data/processed/assistant/embeddings.npy", "the retrieval index (embeddings)", "python scripts/build_index.py"),
    ("data/processed/forecast/predictions.csv", "the pinned Phase 3 predictions",
     "unzip data/processed/forecast/predictions_phase3_pinned.zip (D-31, D-26)"),
]

QUESTIONS = {
    "report": "Show me reports where fatigue was a factor.",
    "link": "How is fatigue associated with workload?",
    "forecast": "What was the forecast for procedural deviation reports in the Eastern region in March 2025?",
    "refusal": "What is the forecast for procedural deviations in Alaska in February 2025?",
    "ranking": "Which region is the most dangerous?",
    "failure": "Show me reports about a satellite colliding with a spacecraft.",
    "causal": "Does staffing cause workload problems?",
}

NEGATIVE_FILE = "docs/results/phase3_forecast.md"


@dataclass
class Step:
    key: str
    title: str
    notice: str                   # what the audience should notice
    run: Callable[[], str]


def missing_artifacts(root: Path = ROOT) -> list[str]:
    """One line per absent artifact: what it is and how to get it. Empty when the demo can run."""
    return [f"{rel} ({what}) is missing. Build it with: {how}" for rel, what, how in ARTIFACTS if not (root / rel).exists()]


def pick_report(labels, corpus, acn: str | None = None, min_chars: int = 400, max_chars: int = 900) -> str:
    """A real report to show. Given `acn`, that one. Otherwise the first test-split ACN (sorted) with a short narrative and a human code on
    each axis shown, skipping ACNs that start with 9 (synthetic test data). Test-split labels are out-of-fold (D-17), so honest."""
    if acn:
        if str(acn) not in corpus:
            raise ValueError(f"ACN {acn} is not in the corpus")
        return str(acn)
    test = labels[(labels["split"] == "test") & (labels["predicted"] == 1)]
    for a in sorted(str(x) for x in test["acn"].unique()):
        if a.startswith("9") or a not in corpus:
            continue
        n = corpus.narrative(a) or ""
        if min_chars <= len(n) <= max_chars and corpus.codes(a, "contributing_factor") and corpus.codes(a, "human_factor"):
            return a
    raise ValueError("no suitable report found")


def label_comparison(acn: str, labels, corpus, axes=("contributing_factor", "human_factor")) -> str:
    """The reader's labels next to the analysts' codes for one report, per axis, with what is shared and what differs."""
    sub = labels[labels["acn"].astype(str) == str(acn)]
    lines = [f"Report ACN {acn}", "", (corpus.narrative(acn) or "")[:900], ""]
    for axis in axes:
        reader = set(sub[(sub["axis"] == axis) & (sub["predicted"] == 1)]["label"])
        human = corpus.codes(acn, axis) or set()
        lines.append(f"{axis.replace('_', ' ')}:")
        lines.append(f"  reader (TF-IDF, out-of-fold): {', '.join(sorted(reader)) or 'none'}")
        lines.append(f"  analysts' codes:              {', '.join(sorted(human)) or 'none'}")
        lines.append(f"  agree on: {', '.join(sorted(reader & human)) or 'nothing'}; reader only: {', '.join(sorted(reader - human)) or 'none'}; "
                     f"analysts only: {', '.join(sorted(human - reader)) or 'none'}")
    lines += ["", "The analysts' codes are noisy too, so the two are compared; neither is a perfect truth."]
    return "\n".join(lines)


def render_answer(ans) -> str:
    out = [ans.text, ""]
    if ans.refused:
        out.append(f"[refused, reason code: {ans.reason}]")
    for ev in ans.citations:
        acns = ", ".join(ev.acns[:6]) + (" ..." if len(ev.acns) > 6 else "")
        out.append(f"[{ev.kind}] {ev.claim}" + (f"  ACNs: {acns}" if acns else ""))
    return "\n".join(out)


def citation_check(ans, corpus, check_answer) -> str:
    """The checker's verdict for each citation shown in `ans`, with the standing reading of what 'not supported' means."""
    verdicts = check_answer(ans, corpus)
    if not verdicts:
        return "No citations to check (the answer was a refusal or cited nothing)."
    out = [f"{v.status.upper():14s} {v.unit}  {v.claim}" for v in verdicts]
    n = {s: sum(v.status == s for v in verdicts) for s in ("supported", "not_supported", "cannot_tell")}
    out += ["", f"{n['supported']} supported, {n['not_supported']} not supported, {n['cannot_tell']} cannot tell.",
            "'Supported' means the label is in the analysts' codes for that report. 'Not supported' means it is not in the codes; the hand-check "
            "found the codes miss labels that a reading of the narrative shows, so it does not mean the report is wrong."]
    return "\n".join(out)


def negative_result(root: Path = ROOT) -> str:
    """The Phase 3 headline and the paired B vs A+ rows, read from the write-up so the demo cannot drift from it."""
    text = (root / NEGATIVE_FILE).read_text(encoding="utf-8")
    m = re.search(r"Result in one sentence: (.+?)\n\n", text, re.S)
    one = " ".join(m.group(1).split()).replace("**", "") if m else f"(headline not found in {NEGATIVE_FILE})"
    rows = [ln for ln in text.splitlines() if re.match(r"\| (logreg|hgb) \| B vs A\+ \|", ln)]
    return "\n".join([one, "", "B vs A+ (Brier difference, PR-AUC difference; every interval contains 0):", *rows, "",
                      f"Source: {NEGATIVE_FILE}. This is a negative result and is reported as one."])


def build_steps(*, answer, corpus, labels, check_answer, planner_text: Callable[[], str] | None = None, acn: str | None = None,
                root: Path = ROOT) -> list[Step]:
    """The ordered demo steps. `answer(question) -> Answer`, `check_answer(answer, corpus) -> [Verdict]`."""
    cache: dict = {}

    def ask(key):
        if key not in cache:
            cache[key] = answer(QUESTIONS[key])
        return cache[key]

    def q_run(key):
        return lambda: f"Question: {QUESTIONS[key]}\n\n{render_answer(ask(key))}"

    steps = [
        Step("report", "1. One real report and the labels the reader gives it",
             "The reader's labels and the analysts' codes overlap but are not identical. Both are imperfect.",
             lambda: label_comparison(pick_report(labels, corpus, acn), labels, corpus)),
        Step("graph", "2. A graph question: an A* path with its supporting reports",
             "Every step names reports. The wording is 'associated with', never 'causes'.", q_run("link")),
        Step("forecast", "3. A forecast, shown with its base rate and caveat",
             "The model is only slightly better than the base rate. Model B is never shown alone; no series is ranked.", q_run("forecast")),
        Step("reports", "4. The assistant answering a report question with ACN citations",
             "Each report is cited by ACN and shows its similarity.", q_run("report")),
        Step("refusal", "5. Refusals: no forecast for a dropped region, no ranking of regions",
             "The assistant says why it will not answer instead of making something up, and gives a reason code.",
             lambda: q_run("refusal")() + "\n\n" + q_run("ranking")()),
        Step("causal", "6. A causal question, answered as an association",
             "It does not say 'cause'; it shows the association path instead.", q_run("causal")),
        Step("check", "7. The citation check: a report answer and a graph answer",
             "Report citations pass by construction (the filter uses the same codes). Graph citations often do not (72% on the test set); we report that.",
             lambda: "Report answer (step 4):\n" + citation_check(ask("report"), corpus, check_answer)
             + "\n\nGraph answer (step 2):\n" + citation_check(ask("link"), corpus, check_answer)),
        Step("negative", "8. The headline result of the experiment: a negative result",
             "The text signal did not beat raw report counts. We say so.", lambda: negative_result(root)),
    ]
    steps.append(Step("failure", "9. A known failure, shown on purpose",
                      "This question has no answer in the data, but the assistant answers it: similarity cannot tell a missing topic from a related one "
                      "(D-29, dev question D13). We did not patch it.", q_run("failure")))
    if planner_text is not None:
        steps.append(Step("planner", "10. (Optional) The investigation planner, a method demonstration",
                          "Illustrative limits, no ground truth, not a risk ranking.", planner_text))
    return steps
