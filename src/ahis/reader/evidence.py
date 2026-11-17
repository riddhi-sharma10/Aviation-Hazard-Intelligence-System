"""Phase 4 (feature 3): evidence quotes and a verification score for the TF-IDF reader's labels.

The original plan had an LLM return, for every factor, a supporting quote and a verification verdict. The free TF-IDF reader returns labels
with no evidence. This module adds both, without any LLM, from the trained model itself:

  evidence quote   the one sentence of the narrative whose words push the label's logistic regression up the most: for each sentence, the sum of
                   (the label's coefficient x the report's own TF-IDF weight) over the terms that sentence contains (a linear attribution, so the
                   quote is chosen by exactly what the model computed).
  support score    the model's probability for the label when it reads ONLY the evidence sentence ("is this one sentence enough?").
  deletion drop    the fall in the label's probability when the evidence sentence is removed from the narrative (does the model rely on it?).

A label is `verified` when its support score reaches a threshold chosen on the dev set. This is a cheap proxy for the LLM verification pass:
it checks that the model's own decision is grounded in a specific sentence, not that a human would accept that sentence as proof.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .data import AXES

_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str, min_words: int = 3) -> list[str]:
    """Narratives use ';' where a comma was, so only ., ! and ? end a sentence. Very short fragments are dropped."""
    parts = [p.strip() for p in _SPLIT.split(text.strip()) if p and p.strip()]
    keep = [p for p in parts if len(p.split()) >= min_words]
    return keep or ([text.strip()] if text.strip() else [])


@dataclass
class Evidence:
    axis: str
    label: str
    sentence: str
    index: int            # position of the sentence in the narrative
    contribution: float   # linear attribution of the sentence to the label's score
    support: float        # P(label | evidence sentence alone)
    prob_full: float      # P(label | whole narrative)
    drop: float           # P(label | whole) - P(label | narrative without the sentence)


class EvidenceFinder:
    """Wraps a fitted TfidfBaseline (see reader/baselines.py). Never fits or changes it."""

    def __init__(self, model):
        self.m = model

    def _label_column(self, axis: str, label: str) -> int | None:
        labs = list(self.m.mlb[axis])
        return labs.index(label) if label in labs else None

    def _coef(self, axis: str, j: int) -> np.ndarray | None:
        est = self.m.models[axis][j]
        return None if isinstance(est, float) else est.coef_[0]

    def _proba_label(self, axis: str, texts: list[str], j: int) -> np.ndarray:
        X = self.m.vec.transform(texts)
        return self.m._proba(axis, X)[:, j]

    def find(self, text: str, axis: str, label: str) -> Evidence | None:
        """Evidence for one (axis, label) of one narrative, or None if the label has no learned coefficients."""
        j = self._label_column(axis, label)
        if j is None:
            return None
        coef = self._coef(axis, j)
        if coef is None:
            return None
        sents = split_sentences(text)
        if not sents:
            return None
        x_doc = self.m.vec.transform([text])
        contrib = []
        for s in sents:
            mask = (self.m.vec.transform([s]) != 0).astype(float)
            contrib.append(float(x_doc.multiply(mask).dot(coef)[0]))
        k = int(np.argmax(contrib))
        reduced = " ".join(s for i, s in enumerate(sents) if i != k)
        p_full = float(self._proba_label(axis, [text], j)[0])
        p_only, p_without = (float(v) for v in self._proba_label(axis, [sents[k], reduced if reduced else ""], j))
        return Evidence(axis, label, sents[k], k, contrib[k], p_only, p_full, p_full - p_without)

    def random_drop(self, text: str, axis: str, label: str, rng: np.random.Generator) -> float | None:
        """Fall in P(label) when ONE RANDOM sentence is removed: the control for the deletion test."""
        j = self._label_column(axis, label)
        if j is None or self._coef(axis, j) is None:
            return None
        sents = split_sentences(text)
        if len(sents) < 2:
            return None
        k = int(rng.integers(len(sents)))
        reduced = " ".join(s for i, s in enumerate(sents) if i != k)
        p_full, p_without = (float(v) for v in self._proba_label(axis, [text, reduced], j))
        return p_full - p_without

    def verify(self, text: str, predicted: dict[str, set[str]], threshold: float) -> dict[str, dict[str, Evidence | None]]:
        """Evidence for every predicted label of every axis; callers compare `.support` to `threshold`."""
        return {ax: {lab: self.find(text, ax, lab) for lab in sorted(predicted.get(ax, ()))} for ax in AXES}
