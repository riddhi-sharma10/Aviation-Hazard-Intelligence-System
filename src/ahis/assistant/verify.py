"""The citation checker (Phase 5, D-31): does each citation really support the claim it is cited for?

    check(evidence, corpus, table=None, similarity=None) -> list[Verdict]      one verdict per cited unit
    summarize(verdicts) -> dict                                                counts and citation precision

Signal 1 decides. A report cited for a label is `supported` if the label is in that report's HUMAN ASRS codes on the cited axis,
`not_supported` if the codes exist and the label is absent, and `cannot_tell` if the report has no codes on that axis, is not in the
corpus, or was cited without a label claim. The classifier's predicted labels never decide: they are what the graph and the label
filter were built from, so using them would check the assistant against itself. They are only recorded (`in_predicted`) so the
write-up can separate an assistant error from classifier noise.

Signal 2 is informational and never changes a status: the TF-IDF cosine between the cited narrative and the centroid of the TRAIN
reports that carry the label in their human codes, with its percentile among those reports (the cited report is left out of its own
centroid). It exists so the write-up can say how often the two signals agree.

Graph paths: each supporting ACN of each edge is checked against BOTH end labels with the same rule (a hazard-category end is derived
from the human anomaly codes, D-18). A low score here mixes assistant errors with classifier noise (micro F1 about 0.69 and 0.50),
which only the hand-check can separate. Forecast rows: `supported` if the probabilities, outcome and base rates match the pinned
predictions file.

The human codes are read from the clean ASRS table (`loader.read_clean`), not from the retrieval index, so the check does not depend on
the code it checks. ACNs are strings everywhere (the clean table has text, labels_long.csv has integers).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from ..asrs import taxonomy
from ..reader import data as reader_data
from .types import Answer, Evidence

SUPPORTED, NOT_SUPPORTED, CANNOT_TELL = "supported", "not_supported", "cannot_tell"
STATUSES = (SUPPORTED, NOT_SUPPORTED, CANNOT_TELL)
HAZARD_AXIS = "hazard"
SHOWN_PER_STEP = 3          # compose.py lists the first 3 supporting ACNs of each graph step in the answer text
SCOPES = ("shown", "cited", "all")
AXES = tuple(reader_data.AXES)


@dataclass
class Verdict:
    unit: str                       # the ACN, or "forecast:region|category|month"
    kind: str                       # "report" | "graph_edge" | "forecast"
    claim: str                      # what the citation is cited for, in words
    status: str                     # supported | not_supported | cannot_tell
    reason: str = ""
    edge: int | None = None         # step number for a graph-path citation
    in_human: bool | None = None    # claimed label in the human codes (None when it could not be looked up)
    in_predicted: bool | None = None  # claimed label in the classifier's labels, as carried by the evidence (never decides)
    signals: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")


# ---- the corpus of human codes ---------------------------------------------------------------------------------------------

class Corpus:
    """Human ASRS codes (canonical labels per axis), hazard categories, month and narrative for every report, keyed by string ACN."""

    def __init__(self, codes: dict[str, dict[str, set[str]]], hazards: dict[str, set[str]], months: dict[str, str],
                 narratives: dict[str, str] | None = None):
        self._codes, self._hazards, self._months = codes, hazards, months
        self._narratives = narratives or {}

    @classmethod
    def from_frame(cls, df: pd.DataFrame, keep_narratives: bool = True) -> "Corpus":
        """`df` is the clean table (ahis.asrs.loader.read_clean) or a hand-made frame with the same columns."""
        tax = taxonomy.load_taxonomy()
        d = reader_data.usable(df)
        codes, hazards, months, narr = {}, {}, {}, {}
        for _, r in d.iterrows():
            acn = str(r["acn"]).strip()
            codes[acn] = reader_data.gold_labels(r, tax)
            hazards[acn] = set(r["hazard_categories"])
            months[acn] = str(r["month"])
            if keep_narratives:
                narr[acn] = str(r["narrative"])
        return cls(codes, hazards, months, narr)

    @classmethod
    def from_clean(cls, path=None, keep_narratives: bool = True) -> "Corpus":
        from ..asrs import loader
        from ..config import load_config, resolve
        path = path or load_config()["data"]["clean_path"]
        return cls.from_frame(loader.read_clean(resolve(path)), keep_narratives)

    def __len__(self) -> int:
        return len(self._codes)

    def __contains__(self, acn) -> bool:
        return str(acn).strip() in self._codes

    def codes(self, acn, axis: str) -> set[str] | None:
        """Human labels of one report on one axis, or None if the ACN is unknown."""
        a = str(acn).strip()
        if a not in self._codes:
            return None
        if axis == HAZARD_AXIS:
            return set(self._hazards[a])
        return set(self._codes[a].get(axis, set()))

    def month(self, acn) -> str | None:
        return self._months.get(str(acn).strip())

    def narrative(self, acn) -> str | None:
        return self._narratives.get(str(acn).strip())

    def acns(self) -> list[str]:
        return list(self._codes)


# ---- signal 2: narrative similarity (informational) ------------------------------------------------------------------------

class Similarity:
    """TF-IDF cosine of a cited narrative to the centroid of the train reports that carry the label in their human codes."""

    def __init__(self, corpus: Corpus, train_acns: Iterable[str], min_df: int = 2, max_features: int | None = 30000,
                 sample: int = 1000, seed: int = 0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.corpus = corpus
        self.train = [a for a in map(str, train_acns) if corpus.narrative(a)]
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=min_df, max_features=max_features)
        self.X = self.vec.fit_transform([corpus.narrative(a) for a in self.train])
        self.row = {a: i for i, a in enumerate(self.train)}
        self.sample, self.rng = sample, np.random.default_rng(seed)
        self._label_rows: dict[tuple[str, str], np.ndarray] = {}
        self._label_set: dict[tuple[str, str], set] = {}
        self._sum: dict[tuple[str, str], np.ndarray] = {}

    def _rows(self, axis: str, label: str) -> np.ndarray:
        key = (axis, label)
        if key not in self._label_rows:
            self._label_rows[key] = np.array([i for i, a in enumerate(self.train) if label in (self.corpus.codes(a, axis) or set())], dtype=int)
            self._label_set[key] = set(self._label_rows[key].tolist())
        return self._label_rows[key]

    def score(self, acn, axis: str, label: str) -> dict | None:
        """{"cosine", "percentile", "n_label_reports"} or None when the label has fewer than 3 train reports or the narrative is unknown."""
        text = self.corpus.narrative(acn)
        rows = self._rows(axis, label)
        if not text or len(rows) < 3:
            return None
        key = (axis, label)
        if key not in self._sum:
            self._sum[key] = np.asarray(self.X[rows].sum(axis=0)).ravel()
        total, n = self._sum[key], len(rows)
        v = self.vec.transform([text])
        own = self.row.get(str(acn).strip())
        if own is not None and own in self._label_set[key]:
            total = total - np.asarray(self.X[own].todense()).ravel()
            n -= 1
        norm = np.linalg.norm(total)
        if n < 2 or norm == 0:
            return None
        centroid = total / norm
        cos = float(v.dot(centroid)[0])
        pool = rows if len(rows) <= self.sample else self.rng.choice(rows, self.sample, replace=False)
        sims = np.asarray(self.X[pool].dot(centroid)).ravel()
        return {"cosine": cos, "percentile": float((sims <= cos).mean()), "n_label_reports": int(n)}


# ---- signal 1 -----------------------------------------------------------------------------------------------------------------

def _node(node_id: str) -> tuple[str, str]:
    axis, label = node_id.split(":", 1)
    return axis, label


def _lookup(corpus: Corpus, acn, axis: str, label: str) -> tuple[str, str, bool | None]:
    """(status, reason, in_human) for one report cited for one label."""
    codes = corpus.codes(acn, axis)
    if codes is None:
        return CANNOT_TELL, "the ACN is not in the corpus", None
    if not codes:
        return CANNOT_TELL, f"the report has no human codes on the {axis} axis", None
    if label in codes:
        return SUPPORTED, "the label is in the report's human codes", True
    return NOT_SUPPORTED, f"the label is not among the human codes {sorted(codes)}", False


def _report(ev: Evidence, corpus: Corpus, similarity: Similarity | None) -> list[Verdict]:
    p = ev.payload
    axis, label = p.get("axis"), p.get("label")
    out = []
    for acn in ev.acns:
        if not label or not axis:
            out.append(Verdict(acn, "report", ev.claim, CANNOT_TELL, "cited without a label claim (a free-text match only)"))
            continue
        status, why, in_h = _lookup(corpus, acn, axis, label)
        pred = (p.get("predicted_labels") or {}).get(axis)
        v = Verdict(acn, "report", f"{acn} carries {label} ({axis})", status, why, in_human=in_h,
                    in_predicted=(label in pred) if pred is not None else None)
        v.signals["axis"], v.signals["label"] = axis, label                       # the claim in structured form (the hand-check reads it)
        stated = (p.get("human_codes") or {}).get(axis)
        have = corpus.codes(acn, axis)
        if stated is not None and have is not None:
            v.signals["payload_codes_agree"] = sorted(stated) == sorted(have)    # integrity: the evidence reports the same codes
        if similarity is not None and axis != HAZARD_AXIS:
            s = similarity.score(acn, axis, label)
            if s:
                v.signals["similarity"] = s
        out.append(v)
    return out


def _graph(ev: Evidence, corpus: Corpus, scope: str = "cited", shown: set[str] | None = None) -> list[Verdict]:
    """scope "cited": only the supporting ACNs the evidence cites (`ev.acns`). scope "all": every supporting ACN stored on each step
    (up to 20), to measure how good an edge is, not what the answer cited. scope "shown": only the first SHOWN_PER_STEP ACNs of each
    step that appear in the answer text (`shown`), i.e. what the user is actually given as proof."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    cited = {str(a).strip() for a in ev.acns} if scope == "cited" and ev.acns else None
    out = []
    for i, step in enumerate(ev.payload.get("steps", [])):
        ends = [_node(step["source"]), _node(step["target"])]
        stored = [str(a).strip() for a in step.get("acns", [])]
        if scope == "shown":
            stored = [a for a in stored[:SHOWN_PER_STEP] if shown is not None and a in shown]
        for acn in stored:
            if cited is not None and acn not in cited:
                continue
            parts = [(ax, lab, *_lookup(corpus, acn, ax, lab)) for ax, lab in ends]
            statuses = [s for _, _, s, _, _ in parts]
            status = NOT_SUPPORTED if NOT_SUPPORTED in statuses else (CANNOT_TELL if CANNOT_TELL in statuses else SUPPORTED)
            why = "; ".join(f"{lab}: {r}" for _, lab, _, r, _ in parts)
            claim = f"{acn} carries both {ends[0][1]} and {ends[1][1]} (edge {i + 1})"
            out.append(Verdict(str(acn), "graph_edge", claim, status, why, edge=i,
                               in_human=all(h for *_, h in parts) if all(h is not None for *_, h in parts) else None,
                               signals={"ends": [{"axis": ax, "label": lab, "status": s} for ax, lab, s, _, _ in parts]}))
    return out


def _forecast(ev: Evidence, table) -> list[Verdict]:
    p = ev.payload
    unit = f"forecast:{p.get('region')}|{p.get('category')}|{p.get('month')}"
    row = table.lookup(p.get("region"), p.get("category"), p.get("month"))
    if row is None:
        return [Verdict(unit, "forecast", ev.claim, CANNOT_TELL, "there is no such row in the predictions file")]
    q, bad = row.payload, []
    for m, v in (p.get("probabilities_raw") or {}).items():
        if abs(float(v) - q["probabilities_raw"].get(m, np.nan)) > 1e-9 or m not in q["probabilities_raw"]:
            bad.append(f"probability {m}")
    if p.get("actual") != q["actual"]:
        bad.append("actual outcome")
    for k in ("base_rate_series", "base_rate_pooled"):
        if p.get(k) is None or abs(float(p[k]) - q[k]) > 1e-9:
            bad.append(k)
    if not (p.get("probabilities_raw") or {}):
        bad.append("probabilities missing")
    return [Verdict(unit, "forecast", ev.claim, NOT_SUPPORTED if bad else SUPPORTED,
                    ("differs from the predictions file: " + ", ".join(bad)) if bad else "matches the predictions file")]


def check(evidence: Evidence, corpus: Corpus | None = None, table=None, similarity: Similarity | None = None,
          scope: str = "cited", shown: set[str] | None = None) -> list[Verdict]:
    """One verdict per cited unit of this evidence (a report, a supporting ACN of a graph edge, or a forecast row).
    `scope` only matters for graph paths (see _graph); `shown` is the set of ACNs in the answer text (scope "shown")."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    if evidence.kind == "report":
        return _report(evidence, _need(corpus), similarity)
    if evidence.kind == "graph_path":
        return _graph(evidence, _need(corpus), scope, shown)
    if evidence.kind == "forecast":
        if table is None:
            from . import forecast_evidence
            table = forecast_evidence.default_table()
        return _forecast(evidence, table)
    raise ValueError(f"unknown evidence kind {evidence.kind!r}")


def _need(corpus):
    if corpus is None:
        raise ValueError("a Corpus of human codes is needed to check report and graph citations (Corpus.from_clean())")
    return corpus


def check_all(evidences: Iterable[Evidence], corpus: Corpus | None = None, table=None, similarity: Similarity | None = None,
              scope: str = "cited") -> list[Verdict]:
    return [v for ev in evidences for v in check(ev, corpus, table, similarity, scope)]


_ACN_LIST = re.compile(r"\bACN\s+(\d{5,8}(?:\s*,\s*\d{5,8})*)")


def shown_acns(text: str) -> set[str]:
    """The ACNs an answer text names ("ACN 1234567" or "ACN 1234567, 1234568, 1234569")."""
    return {a for m in _ACN_LIST.findall(text or "") for a in re.findall(r"\d{5,8}", m)}


def check_answer(answer: Answer, corpus: Corpus | None = None, table=None, similarity: Similarity | None = None,
                 scope: str = "shown") -> list[Verdict]:
    """Verdicts for one answer. scope "shown" (default) scores what the user is given: the reports named in the text, the first
    SHOWN_PER_STEP supporting ACNs of each graph step named in the text, and every forecast row. "cited" scores `Evidence.acns`;
    "all" scores every ACN stored on a graph step. A refused answer cites nothing and has no verdicts."""
    if answer.refused:
        return []
    shown = shown_acns(answer.text)
    out = []
    for ev in answer.citations:
        if scope == "shown" and ev.kind == "report" and not (ev.acns and ev.acns[0] in shown):
            continue                                                     # retrieved but not listed in the answer
        out += check(ev, corpus, table, similarity, scope, shown)
    return out


# ---- summaries --------------------------------------------------------------------------------------------------------------

def precision(verdicts: Iterable[Verdict]) -> float | None:
    """supported / (supported + not_supported); `cannot_tell` is left out here and reported separately. None if nothing was decidable."""
    c = Counter(v.status for v in verdicts)
    decided = c[SUPPORTED] + c[NOT_SUPPORTED]
    return c[SUPPORTED] / decided if decided else None


def summarize(verdicts: Iterable[Verdict]) -> dict:
    """Counts per kind and status, the citation precision, its lower bound (cannot_tell counted as wrong) and its upper bound (dropped),
    and how often the classifier's labels agree with the human codes on the decided report citations."""
    vs = list(verdicts)
    out = {"n": len(vs), "by_kind": {}}
    for kind in ("report", "graph_edge", "forecast"):
        sub = [v for v in vs if v.kind == kind]
        c = Counter(v.status for v in sub)
        n = len(sub)
        out["by_kind"][kind] = {"n": n, **{s: c[s] for s in STATUSES},
                                "precision": precision(sub),
                                "lower_bound": c[SUPPORTED] / n if n else None,
                                "upper_bound": precision(sub)}
    dec = [v for v in vs if v.kind == "report" and v.in_human is not None and v.in_predicted is not None]
    out["classifier_vs_human"] = {"n": len(dec), "both": sum(v.in_human and v.in_predicted for v in dec),
                                  "human_only": sum(v.in_human and not v.in_predicted for v in dec),
                                  "predicted_only": sum((not v.in_human) and v.in_predicted for v in dec),
                                  "neither": sum((not v.in_human) and not v.in_predicted for v in dec)}
    return out
