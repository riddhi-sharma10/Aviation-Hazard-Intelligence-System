"""Search over the embedded ASRS narratives, plus the refusal rule (Phase 5, decision D-29).

    hits = search("pilot fatigue on a long duty day", k=10, region="Southern", months=("2024-01", "2026-05"))
    ok, reason = enough_evidence(hits)        # False -> the assistant must refuse and say why

A hit is a ReportHit. `hit.payload()` is the dict the report evidence carries, in the shape Riddhi's citation
checker reads: acn (a STRING), axis, label, snippet, human_codes and predicted_labels.

Search is exact (a dot product over L2-normalised vectors): at about 51k reports x 384 dimensions this takes
milliseconds, so no approximate index (faiss) is needed, and filters are plain boolean masks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..asrs import taxonomy
from ..config import load_config, resolve
from . import index as index_mod

LABEL_SOURCES = ("human", "predicted", "either")


@dataclass
class ReportHit:
    acn: str                       # always text
    score: float                   # cosine similarity between the query and the narrative
    month: str
    region: str
    split: str
    snippet: str                   # start of the narrative (never the synopsis)
    human_codes: dict[str, list[str]] = field(default_factory=dict)       # axis -> labels the analysts coded
    predicted_labels: dict[str, list[str]] = field(default_factory=dict)  # axis -> labels our TF-IDF reader predicted
    hazard_categories: list[str] = field(default_factory=list)

    def payload(self, axis: str | None = None, label: str | None = None) -> dict:
        """Evidence payload. `axis`/`label` name the claim this report is cited for (None for a free-text query)."""
        return {"acn": self.acn, "axis": axis, "label": label, "snippet": self.snippet,
                "human_codes": self.human_codes, "predicted_labels": self.predicted_labels,
                "month": self.month, "region": self.region, "split": self.split,
                "hazard_categories": self.hazard_categories, "score": self.score}


class ReportIndex:
    def __init__(self, embeddings: np.ndarray, meta: pd.DataFrame, info: dict | None = None):
        if embeddings.shape[0] != len(meta):
            raise ValueError("embeddings and metadata have different lengths")
        self.emb = embeddings
        self.meta = meta.reset_index(drop=True)
        self.info = info or {}
        self._by_label: dict[str, dict[str, np.ndarray]] | None = None

    @classmethod
    def load(cls, index_dir: str | Path) -> "ReportIndex":
        emb, meta, info = index_mod.load_index(Path(index_dir))
        return cls(emb, meta, info)

    def __len__(self) -> int:
        return len(self.meta)

    # ------------------------------------------------------------------ label filter
    def _label_rows(self) -> dict[str, dict[str, np.ndarray]]:
        """normalised label -> {'human': row numbers, 'predicted': row numbers}. Built once, on first use."""
        if self._by_label is None:
            acc: dict[str, dict[str, list[int]]] = {}
            for col, source in (("human_codes", "human"), ("predicted_labels", "predicted")):
                for i, text in enumerate(self.meta[col]):
                    for labels in json.loads(text or "{}").values():
                        for lab in labels:
                            acc.setdefault(taxonomy.normalize(lab), {"human": [], "predicted": []})[source].append(i)
            self._by_label = {k: {s: np.unique(np.array(v, dtype=int)) for s, v in d.items()} for k, d in acc.items()}
        return self._by_label

    def _candidates(self, region: str | None, months: tuple[str | None, str | None] | None,
                    label: str | None, label_source: str) -> np.ndarray:
        """Row numbers that pass every filter."""
        mask = np.ones(len(self), dtype=bool)
        if region is not None:
            mask &= (self.meta["region"] == region).to_numpy()
        if months is not None:
            lo, hi = months
            if lo is not None:
                mask &= (self.meta["month"] >= lo).to_numpy()
            if hi is not None:
                mask &= (self.meta["month"] <= hi).to_numpy()
        rows = np.flatnonzero(mask)
        if label is not None:
            if label_source not in LABEL_SOURCES:
                raise ValueError(f"label_source must be one of {LABEL_SOURCES}")
            found = self._label_rows().get(taxonomy.normalize(label))
            if found is None:
                return np.array([], dtype=int)          # an unknown label matches nothing
            sources = ("human", "predicted") if label_source == "either" else (label_source,)
            allowed = np.unique(np.concatenate([found[s] for s in sources]))
            rows = np.intersect1d(rows, allowed)
        return rows

    # ------------------------------------------------------------------ search
    def search_vector(self, query_vec: np.ndarray, k: int = 10, region: str | None = None,
                      months: tuple[str | None, str | None] | None = None, label: str | None = None,
                      label_source: str = "either") -> list[ReportHit]:
        rows = self._candidates(region, months, label, label_source)
        if rows.size == 0 or k <= 0:
            return []
        scores = self.emb[rows] @ np.asarray(query_vec, dtype=np.float32).reshape(-1)
        k = min(k, rows.size)
        top = np.argpartition(-scores, k - 1)[:k]
        # highest score first; ties broken by ACN so results are reproducible
        order = sorted(top, key=lambda j: (-float(scores[j]), self.meta["acn"].iat[rows[j]]))
        return [self._hit(int(rows[j]), float(scores[j])) for j in order]

    def _hit(self, i: int, score: float) -> ReportHit:
        m = self.meta.iloc[i]
        return ReportHit(acn=str(m["acn"]), score=score, month=m["month"], region=m["region"], split=m["split"],
                         snippet=m["snippet"], human_codes=json.loads(m["human_codes"] or "{}"),
                         predicted_labels=json.loads(m["predicted_labels"] or "{}"),
                         hazard_categories=json.loads(m["hazard_categories"] or "[]"))


# ---------------------------------------------------------------------- module-level convenience API
_cache: dict[str, object] = {}


def _settings() -> dict:
    return load_config()["assistant"]["retrieval"]


def default_index() -> ReportIndex:
    if "index" not in _cache:
        _cache["index"] = ReportIndex.load(resolve(_settings()["index_dir"]))
    return _cache["index"]  # type: ignore[return-value]


def default_encoder():
    if "encoder" not in _cache:
        s = _settings()
        _cache["encoder"] = index_mod.SentenceTransformerEncoder(s["embedding_model"], s["batch_size"])
    return _cache["encoder"]


def search(query: str, k: int | None = None, region: str | None = None,
           months: tuple[str | None, str | None] | None = None, label: str | None = None,
           label_source: str = "either", *, index: ReportIndex | None = None, encoder=None) -> list[ReportHit]:
    """Top-k reports for a free-text query, optionally restricted by region, months (inclusive 'YYYY-MM' pair) or label.

    `index` and `encoder` are injectable so tests can use a tiny corpus and a fake encoder.
    """
    index = index or default_index()
    encoder = encoder or default_encoder()
    k = k if k is not None else _settings()["default_k"]
    q = np.asarray(encoder([query]), dtype=np.float32)[0]
    return index.search_vector(q, k=k, region=region, months=months, label=label, label_source=label_source)


def enough_evidence(hits: list[ReportHit], min_hits: int | None = None,
                    min_score: float | None = None) -> tuple[bool, str]:
    """The refusal rule. Returns (ok, reason); reason is empty when ok.

    Refuse unless at least `min_hits` retrieved reports have similarity >= `min_score`. The defaults come from
    configs/project.yaml (assistant.retrieval) and are placeholders until they are chosen on the dev questions.
    """
    if min_hits is None or min_score is None:
        s = _settings()
        min_hits = s["min_hits"] if min_hits is None else min_hits
        min_score = s["min_score"] if min_score is None else min_score
    if not hits:
        return False, "no reports matched the question and its filters"
    strong = [h for h in hits if h.score >= min_score]
    if len(strong) < min_hits:
        best = max(h.score for h in hits)
        return False, (f"only {len(strong)} retrieved report(s) reach similarity {min_score:.2f} "
                       f"(best {best:.2f}); at least {min_hits} are needed")
    return True, ""
