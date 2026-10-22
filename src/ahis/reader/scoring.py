"""Score any system's predictions against ASRS gold labels and build the Phase 1 F1 table.

Prediction file format (JSONL, one line per report):
    {"acn": "1234567", "system": "tfidf_logreg", "pred": {"anomaly": [...], "contributing_factor": [...],
     "primary_problem": [...], "human_factor": [...]}}

LLM extraction records (schemas/extraction_record.schema.json) convert to this format with
records_to_predictions(), optionally dropping factors below a verification-score threshold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..asrs import taxonomy
from ..eval import metrics
from .data import AXES


# ---------------------------------------------------------------- prediction files

def write_predictions(path: str | Path, system: str, acns: list[str], preds: list[dict[str, Iterable[str]]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for acn, p in zip(acns, preds):
            f.write(json.dumps({"acn": str(acn), "system": system,
                                "pred": {ax: sorted(p.get(ax, [])) for ax in AXES}}) + "\n")


def read_predictions(path: str | Path) -> tuple[str, dict[str, dict[str, set[str]]]]:
    """(system name, {acn: {axis: set(labels)}})."""
    system, out = None, {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            system = system or r.get("system", Path(path).stem)
            out[str(r["acn"])] = {ax: set(r["pred"].get(ax, [])) for ax in AXES}
    return system or Path(path).stem, out


def records_to_predictions(records: list[dict], min_score: float | None = None) -> dict[str, dict[str, set[str]]]:
    """Extraction records -> {acn: {axis: labels}}. Factors with verification score < min_score are
    dropped (min_score=None keeps everything, i.e. "verification off")."""
    out = {}
    for r in records:
        pred = {ax: set() for ax in AXES}
        for f in r.get("factors", []):
            if min_score is not None and f.get("verification", {}).get("score", 0.0) < min_score:
                continue
            if f.get("axis") in pred:
                pred[f["axis"]].add(f["label"])
        out[str(r["acn"])] = pred
    return out


# ---------------------------------------------------------------- scoring

def score_system(gold: dict[str, dict[str, set[str]]], pred: dict[str, dict[str, set[str]]],
                 acns: list[str], tax: dict | None = None, n_boot: int = 1000) -> dict:
    """Per-axis scores over `acns`. A report with no prediction counts as predicting nothing.

    human_factor is scored twice: on all reports, and on reports where ASRS coded at least one
    human factor ("human_factor_coded") - an empty Human Factors field may mean "not coded"
    rather than "no human factor was involved".
    """
    tax = tax or taxonomy.load_taxonomy()
    empty = {ax: set() for ax in AXES}
    out = {"n_missing_predictions": sum(a not in pred for a in acns)}
    for axis in AXES:
        variants = [(axis, acns)]
        if axis == "human_factor":
            variants.append(("human_factor_coded", [a for a in acns if gold[a][axis]]))
        for name, ids in variants:
            labels = taxonomy.axis_labels(axis, tax)
            y_true = [gold[a][axis] for a in ids]
            y_pred = [pred.get(a, empty)[axis] for a in ids]
            full = metrics.multilabel_prf(y_true, y_pred, labels=labels)
            ci = metrics.bootstrap_prf_ci(y_true, y_pred, labels, n_boot=n_boot)
            out[name] = {"n": len(ids), "micro": full["micro"], "macro_supported": full["macro_supported"],
                         "per_class": full["per_class"], **ci}
    return out


def compare(gold, pred_a, pred_b, acns: list[str], tax: dict | None = None, n_boot: int = 1000) -> dict:
    """Paired bootstrap of (A - B) micro/macro F1 per axis, on the same reports."""
    tax = tax or taxonomy.load_taxonomy()
    empty = {ax: set() for ax in AXES}
    return {axis: metrics.paired_bootstrap_prf(
                [gold[a][axis] for a in acns], [pred_a.get(a, empty)[axis] for a in acns],
                [pred_b.get(a, empty)[axis] for a in acns], taxonomy.axis_labels(axis, tax), n_boot=n_boot)
            for axis in AXES}


# ---------------------------------------------------------------- report

ROWS = AXES[:3] + ["human_factor", "human_factor_coded"]


def _fmt(v: float, ci: tuple) -> str:
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def markdown_table(results: dict[str, dict]) -> str:
    """results: {system: score_system(...)}. One block per axis, one row per system."""
    L = []
    for axis in ROWS:
        n = next(iter(results.values()))[axis]["n"]
        L += [f"### {axis} (n={n})", "", "| system | micro P | micro R | micro F1 [95% CI] | macro F1 [95% CI] |",
              "|---|---|---|---|---|"]
        for sys_name, r in results.items():
            a = r[axis]
            L.append(f"| {sys_name} | {a['micro']['precision']:.3f} | {a['micro']['recall']:.3f} | "
                     f"{_fmt(a['micro_f1'], a['micro_ci'])} | {_fmt(a['macro_f1'], a['macro_ci'])} |")
        L.append("")
    return "\n".join(L)


def per_class_table(result: dict, axis: str) -> str:
    L = ["| label | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for lab, v in sorted(result[axis]["per_class"].items(), key=lambda kv: -kv[1]["support"]):
        L.append(f"| {lab} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
    return "\n".join(L)
