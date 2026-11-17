"""Analyse one narrative: the reader's labels with the sentence behind each, similar past reports, related factors, a stability check.

This is the core job of the workbench. A user pastes a report (their own, or any narrative); the system returns
  * the labels the reader predicts on each axis, each with its probability and the sentence that supports it;
  * the most similar reports in the ASRS corpus (local MiniLM embeddings), with the analysts' codes beside each;
  * the factors that most often appear with the labels found (graph edges, association only) and the reports behind each edge;
  * on request, whether the labels survive rewording, swapped entities and typos (the robustness audit, on this one report).
It never claims the labels are right: they are a classifier's reading, with micro F1 of about 0.69 on contributing factors and 0.53
on human factors against analysts' codes that are themselves noisy.
"""

from __future__ import annotations

import re

import numpy as np

from ..asrs import taxonomy
from ..reader import robustness
from . import ASSOCIATION
from .reader_model import AXES, Reader

MIN_WORDS_WARN = 40
LONG_WORDS_WARN = 600
EMBED_TOKENS = 256            # MiniLM reads only about the first 256 tokens (D-29)
SIMILAR_K = 8
CONFIDENCE_NOTE = ("These labels are a classifier's reading of the narrative: about 0.69 micro F1 on contributing factors and 0.53 on human factors "
                   "against the analysts' own codes, which are noisy too. Treat them as a starting point for a person to check.")


def _words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def hazard_categories(anomalies: list[str]) -> list[str]:
    """The hazard categories implied by the predicted anomaly labels (the same mapping the corpus uses)."""
    return sorted(taxonomy.map_hazard_categories(anomalies))


class Analyzer:
    """Wires the reader, the embedding index and encoder, the graph and the store. Every piece is injectable, so tests use tiny stand-ins."""

    def __init__(self, reader: Reader, index, encoder, graph=None, store=None):
        self.reader, self.index, self.encoder, self.graph, self.store = reader, index, encoder, graph, store

    # ---- similar reports --------------------------------------------------------------------------------------------
    def similar(self, text: str, k: int = SIMILAR_K, region: str | None = None, months: tuple[str | None, str | None] | None = None,
                label: str | None = None, label_source: str = "human", hazard: str | None = None) -> list[dict]:
        q = np.asarray(self.encoder([text]), dtype=np.float32)[0]
        hits = self.index.search_vector(q, k=k, region=region, months=months, label=label, label_source=label_source, hazard=hazard)
        return [self._hit_dict(h) for h in hits]

    @staticmethod
    def _hit_dict(h) -> dict:
        return {"acn": h.acn, "score": round(float(h.score), 4), "month": h.month, "region": h.region, "snippet": h.snippet,
                "human_codes": h.human_codes, "predicted": h.predicted_labels, "hazard_categories": h.hazard_categories}

    # ---- the analysis -------------------------------------------------------------------------------------------------
    def analyze(self, text: str, region: str | None = None, k: int = SIMILAR_K, with_related: bool = True) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("the narrative is empty")
        labels = self.reader.label_one(text, with_evidence=True)
        warnings = []
        n = _words(text)
        if n < MIN_WORDS_WARN:
            warnings.append(f"Only {n} words: short narratives carry little for the reader, and its labels on them are less reliable "
                            "(the shortest quarter of reports scores lowest, docs/results/phase4_subgroups.md).")
        if n > LONG_WORDS_WARN:
            warnings.append(f"{n} words: the similarity search reads only about the first {EMBED_TOKENS} tokens, so matches rest on the opening of the narrative.")
        predicted = {ax: [r["label"] for r in labels[ax] if r["predicted"]] for ax in AXES}
        out = {"words": n, "labels": labels, "predicted": predicted, "hazard_categories": hazard_categories(predicted["anomaly"]),
               "similar": self.similar(text, k=k, region=region), "warnings": warnings, "note": CONFIDENCE_NOTE, "region": region}
        if with_related and self.graph is not None:
            pairs = [(ax, lab) for ax in ("contributing_factor", "human_factor") for lab in predicted[ax]]
            out["related"] = self.graph.related_to_labels(pairs, per_label=3)
            out["related_note"] = ASSOCIATION
        return out

    # ---- stability of the labels --------------------------------------------------------------------------------------
    def stability(self, text: str, seed: int = 0) -> dict:
        """Relabel the narrative after reworded wording, swapped entities and typos, and report which labels change.

        The edits are the ones of the Phase 4 robustness audit (rule-based, one reader, one seed per call), so a change here is a
        sign the label depends on surface wording, not a measured error rate.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("the narrative is empty")
        base = self.reader.predicted_sets([text])[0]
        variants = {}
        for name, fn in robustness.PERTURBATIONS.items():
            edited = fn(text, seed=seed)
            pred = self.reader.predicted_sets([edited])[0]
            per_axis = {}
            for ax in AXES:
                gone, added = sorted(set(base[ax]) - set(pred[ax])), sorted(set(pred[ax]) - set(base[ax]))
                per_axis[ax] = {"changed": bool(gone or added), "lost": gone, "gained": added}
            variants[name] = {"text": edited, "unchanged_text": edited == text, "axes": per_axis,
                              "any_change": any(v["changed"] for v in per_axis.values())}
        axes_stable = {ax: all(not v["axes"][ax]["changed"] for v in variants.values()) for ax in AXES}
        return {"seed": seed, "base": {ax: sorted(base[ax]) for ax in AXES}, "variants": variants, "stable": axes_stable,
                "note": ("Across the project's 200 dev reports, combined edits changed the contributing-factor labels of 15% of reports and the "
                         "human-factor labels of 25% (docs/results/phase4_robustness.md). This shows one report, one seed.")}
