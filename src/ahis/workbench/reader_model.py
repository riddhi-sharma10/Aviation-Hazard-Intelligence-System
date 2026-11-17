"""The saved reader: the TF-IDF + logistic regression classifier of D-16, fitted once on the train split and kept on disk.

Phase 2 labelled the corpus out-of-fold and threw the fitted models away. The workbench has to label text the project has
never seen (a pasted narrative, a client's upload), so it needs one fitted model. This is that model: the same classifier,
the same train and validation split (train up to `splits.train_end`, thresholds tuned on the validation months), which is
also the model that labels the validation and test reports in the corpus. Its held-out scores are therefore the Phase 1
numbers (docs/results/phase1_f1_table.md), and nothing newer than the train split ever reaches it.

Input is the narrative only (CLAUDE.md): never the synopsis, never the ACN.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..reader import baselines
from ..reader import data as reader_data
from ..reader.evidence import EvidenceFinder

AXES = list(reader_data.AXES)
SUPPORT_TAU = 0.10          # the support threshold chosen on the dev set (docs/results/phase4_evidence.md, D-41)
POSSIBLE_MIN_PROB = 0.10    # labels below the decision threshold but at least this likely are shown as "possible", never as predicted
MAX_POSSIBLE = 3


def train_final_reader(cfg: dict | None = None, limit: int | None = None, log=print):
    """Fit the reader on the train split. Returns (model, info). `limit` subsamples the reports (smoke tests only)."""
    from ..asrs import loader, taxonomy
    from ..config import load_config, resolve

    cfg = cfg or load_config()
    tax = taxonomy.load_taxonomy()
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in AXES}
    df = reader_data.usable(loader.read_clean(resolve(cfg["data"]["clean_path"]))).reset_index(drop=True)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=cfg["extraction"]["random_seed"]).reset_index(drop=True)
    s = cfg["splits"]
    months = df["month"].astype(str)
    train, val = df[months <= s["train_end"]], df[(months > s["train_end"]) & (months <= s["val_end"])]
    log(f"training the reader on {len(train):,} reports (months up to {s['train_end']}); thresholds tuned on {len(val):,} validation reports")
    gold = lambda part: [reader_data.gold_labels(r, tax) for _, r in part.iterrows()]   # noqa: E731
    t0 = time.time()
    model = baselines.TfidfBaseline(seed=cfg["extraction"]["random_seed"]).fit(
        train["narrative"].tolist(), gold(train), val["narrative"].tolist(), gold(val), labels)
    import sklearn
    info = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0), "n_train": int(len(train)), "n_val": int(len(val)),
            "train_end": s["train_end"], "val_end": s["val_end"], "sklearn": sklearn.__version__,
            "thresholds": {ax: (None if np.isnan(model.threshold[ax]) else float(model.threshold[ax])) for ax in AXES},
            "labels": {ax: [str(x) for x in model.mlb[ax]] for ax in AXES}}
    log(f"fitted in {info['seconds']}s")
    return model, info


def save_reader(model, info: dict, path: str | Path) -> None:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "info": info}, path, compress=3)


def load_reader(path: str | Path) -> "Reader":
    import joblib
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build it with: python scripts/build_workbench.py")
    blob = joblib.load(path)
    return Reader(blob["model"], blob["info"])


@dataclass
class Reader:
    model: object
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.finder = EvidenceFinder(self.model)

    # ---- labelling ------------------------------------------------------------------------------------------------
    def label(self, texts: list[str]) -> list[dict[str, list[dict]]]:
        """Per text, per axis: the predicted labels and a few 'possible' ones, each {label, prob, predicted}, most likely first."""
        scored = self.model.score(list(texts))
        out: list[dict[str, list[dict]]] = [{} for _ in texts]
        for ax in AXES:
            labs, proba, pred = scored[ax]
            for i in range(len(texts)):
                order = np.argsort(-proba[i])
                rows = [{"label": labs[j], "prob": round(float(proba[i, j]), 4), "predicted": True} for j in order if pred[i, j]]
                maybe = [{"label": labs[j], "prob": round(float(proba[i, j]), 4), "predicted": False}
                         for j in order if not pred[i, j] and proba[i, j] >= POSSIBLE_MIN_PROB][:MAX_POSSIBLE]
                out[i][ax] = sorted(rows, key=lambda r: -r["prob"]) + maybe
        return out

    def label_one(self, text: str, with_evidence: bool = True) -> dict[str, list[dict]]:
        result = self.label([text])[0]
        if with_evidence:
            for ax in AXES:
                for row in result[ax]:
                    row["evidence"] = self.evidence(text, ax, row["label"]) if row["predicted"] else None
        return result

    def evidence(self, text: str, axis: str, label: str) -> dict | None:
        ev = self.finder.find(text, axis, label)
        if ev is None:
            return None
        start = text.find(ev.sentence)
        return {"sentence": ev.sentence, "sentence_index": ev.index, "start": start if start >= 0 else None,
                "end": start + len(ev.sentence) if start >= 0 else None, "support": round(ev.support, 4),
                "drop": round(ev.drop, 4), "verified": bool(ev.support >= SUPPORT_TAU)}

    def predicted_sets(self, texts: list[str]) -> list[dict[str, set[str]]]:
        """The plain predicted label sets (what the pipeline's other modules expect)."""
        return self.model.predict(list(texts))

    def label_names(self) -> dict[str, list[str]]:
        return {ax: [str(x) for x in self.model.mlb[ax]] for ax in AXES}
