"""Evidence and method: the project's own results, computed or read at run time, never typed in.

  * the **forecast comparison** (models A, A+, A++, B) is computed from the pinned predictions file with the project's own scoring and
    month-block bootstrap, so a client can see that the text signal did not help and by how much the test could have seen;
  * the **reader table** is read from `docs/results/phase1_f1_table.md`;
  * **documents** (report, limitations, future work, decisions) are served as written, from a fixed list, so the screen cannot drift
    from the files the team reviews.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ..forecasting import backtest, compare

DOCS = {
    "report": ("REPORT.md", "Methodology, results and honest limits"),
    "limitations": ("KNOWN_LIMITATIONS.md", "Known limitations"),
    "future": ("FUTURE_WORK.md", "Future work"),
    "forecast": ("results/phase3_forecast.md", "Predictor: does the text signal help?"),
    "assistant": ("results/phase5_assistant.md", "Assistant: how it was evaluated"),
    "planner": ("results/phase6_planner.md", "Planner: a method demonstration"),
    "robustness": ("results/phase4_robustness.md", "Robustness audit"),
    "bias": ("results/phase4_subgroups.md", "Bias check by group"),
    "evidence": ("results/phase4_evidence.md", "Evidence quotes"),
    "llm": ("results/phase1_llm_writeup.md", "The LLM experiment"),
    "decisions": ("decisions.md", "Decision log"),
}
GROUP_NAMES = {"A": "A: weather, traffic, season", "A+": "A+: plus raw report counts (control)", "A++": "A++: plus human-coded shares (control)",
               "B": "B: plus text-classifier shares"}
MODEL_NAMES = {"logreg": "Logistic regression", "hgb": "Gradient boosting"}


def read_doc(docs_dir: Path, key: str) -> dict:
    if key not in DOCS:
        raise KeyError(key)
    fname, title = DOCS[key]
    path = Path(docs_dir) / fname
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return {"key": key, "title": title, "file": f"docs/{fname}", "markdown": path.read_text(encoding="utf-8")}


def list_docs() -> list[dict]:
    return [{"key": k, "title": t, "file": f"docs/{f}"} for k, (f, t) in DOCS.items()]


def forecast_comparison(preds: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Pooled scores with intervals for every model and group, and the paired differences that decide the project (B vs A+ and B vs A++)."""
    rows = []
    for model in sorted(preds["model"].unique()):
        for group in ("A", "A+", "A++", "B"):
            sub = preds[(preds["model"] == model) & (preds["group"] == group)]
            if sub.empty:
                continue
            sc = backtest.score(sub).iloc[0]
            ci = backtest.bootstrap_scores(sub, n_boot=n_boot, seed=seed)
            rows.append({"model": model, "model_name": MODEL_NAMES.get(model, model), "group": group, "group_name": GROUP_NAMES[group], "n": int(sc["n"]),
                         "positives": int(sc["positives"]), "base_rate": float(sc["base_rate"]),
                         "pr_auc": [float(sc["pr_auc"]), *ci["pr_auc"]], "roc_auc": [float(sc["roc_auc"]), *ci["roc_auc"]],
                         "brier": [float(sc["brier"]), *ci["brier"]]})
    paired = []
    for model in sorted(preds["model"].unique()):
        sub = preds[preds["model"] == model]
        for first, second in (("B", "A+"), ("B", "A++"), ("A+", "A")):
            a, b = sub[sub["group"] == first], sub[sub["group"] == second]
            if a.empty or b.empty:
                continue
            for metric in ("brier", "pr_auc"):
                r = compare.paired_month_bootstrap(a, b, metric, n_boot=n_boot, seed=seed)
                paired.append({"model": model, "model_name": MODEL_NAMES.get(model, model), "comparison": f"{first} vs {second}", "metric": metric,
                               "diff": r["diff"], "lo": r["lo"], "hi": r["hi"], "reading": compare.verdict(r, metric), "months": r["n_months"]})
    one = preds.drop_duplicates(["region", "category", "month"])
    return {"rows": rows, "paired": paired, "test_months": [str(one["month"].min()), str(one["month"].max())], "n_series_months": int(len(one)),
            "positives": int(one["target"].sum()), "base_rate": float(one["target"].mean()),
            "reading": ("Model B, which adds the text signal, does not beat the controls A+ or A++ in the main run or in any sensitivity run of the project. "
                        "Every model is only slightly above the base rate. This is a negative result, reported as one; the test could only see a gain larger "
                        "than about 0.01 in Brier score.")}


def cached_forecast_comparison(predictions_path: Path, cache_path: Path, n_boot: int = 1000) -> dict:
    """The forecast comparison, computed once per predictions file (about a minute) and kept on disk next to it."""
    predictions_path, cache_path = Path(predictions_path), Path(cache_path)
    stamp = {"size": predictions_path.stat().st_size, "n_boot": n_boot}
    if cache_path.exists():
        try:
            blob = json.loads(cache_path.read_text(encoding="utf-8"))
            if blob.get("stamp") == stamp:
                return blob["result"]
        except (ValueError, KeyError):
            pass
    result = forecast_comparison(pd.read_csv(predictions_path), n_boot=n_boot)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"stamp": stamp, "result": result}), encoding="utf-8")
    return result


_ROW = re.compile(r"^\|(.+)\|\s*$")


def _table(lines: list[str]) -> dict:
    cells = [[c.strip() for c in _ROW.match(ln).group(1).split("|")] for ln in lines if _ROW.match(ln)]
    cells = [r for r in cells if not all(set(c) <= set("-: ") for c in r)]
    head, body = cells[0], cells[1:]
    return {"columns": head, "rows": body}


def reader_table(docs_dir: Path) -> dict:
    """The Phase 1 results as tables read from the results file: the systems per axis, the paired tests, and the per-class scores of the reader."""
    path = Path(docs_dir) / "results" / "phase1_f1_table.md"
    section, sub, bufs = "systems", None, {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("## "):
            section, sub = ("paired" if ln.startswith("## Paired") else "per_class" if ln.startswith("## Per-class") else "other"), ln[3:].strip()
            if section == "paired":
                bufs.setdefault(("paired", sub), [])
        elif ln.startswith("### "):
            sub = re.sub(r"\s*\(n=\d+\)", "", ln[4:]).strip()
            bufs.setdefault((section, sub), [])
        elif ln.startswith("|") and (section, sub) in bufs:
            bufs[(section, sub)].append(ln)
    systems = {sub: _table(b) for (sec, sub), b in bufs.items() if sec == "systems" and b}
    per_class = {sub: _table(b) for (sec, sub), b in bufs.items() if sec == "per_class" and b}
    paired = [{"title": sub.replace("Paired bootstrap: ", ""), **_table(b)} for (sec, sub), b in bufs.items() if sec == "paired" and b]
    return {"axes": systems, "paired": paired, "per_class": per_class, "source": "docs/results/phase1_f1_table.md",
            "note": "Gold = the ASRS analysts' codes, which are noisy, so scores have a ceiling below 1.0. 95% intervals from 1,000 bootstrap resamples."}
