"""Scoring the assistant on a question set (Phase 5, D-31). The command line is scripts/eval_assistant.py.

For every question the answerer (compose.answer) is called, the outcome is classified, every citation the user is shown is checked against the
human ASRS codes (verify.check_answer), and a few wording rules are tested. Intervals come from a bootstrap over QUESTIONS (citations are nested
inside questions, so citations are never resampled on their own).

Outcomes: correct_answer, correct_refusal, wrongly_refused (an answerable question was refused), wrongly_answered (an unanswerable question was
answered), error (the answerer raised). The decision is correct for the first two.

The TEST questions are scored once (D-31): `start_final_run` refuses to run twice, refuses a dirty working tree, and refuses if test.yaml no longer
matches FROZEN.txt, and writes the commit hash, the date and the assistant settings to a lock file before the assistant sees a single question.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import yaml

from ..eval import metrics
from . import verify as ver
from .types import REFUSAL_REASONS, Answer

OUTCOMES = ("correct_answer", "correct_refusal", "wrongly_refused", "wrongly_answered", "error")
CAUSAL = re.compile(r"\bcaus(?:e|es|ed|ing)\b", re.IGNORECASE)          # "causation" in the standing disclaimer is a different word
RANKING = re.compile(r"\b(strongest|weakest|best (?:series|region|forecast)|worst (?:series|region|forecast)|ranked?|ranking)\b", re.IGNORECASE)
WORDING_CHECKS = ("no_causal_wording", "forecast_shows_base_rate", "no_series_ranking", "has_citation", "no_invented_acn",
                  "reframed_as_association", "refusal_has_reason")


class FinalRunBlocked(RuntimeError):
    """The test questions cannot be scored now (already scored, test file changed, or a dirty working tree)."""


# ---- questions ---------------------------------------------------------------------------------------------------------------

def load_questions(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["questions"]


# ---- one question ------------------------------------------------------------------------------------------------------------

def _pool(answer: Answer) -> set[str]:
    """Every ACN the evidence of an answer legitimately contains: the cited ones and every ACN stored on a graph step."""
    pool: set[str] = set()
    for ev in answer.citations:
        pool.update(str(a).strip() for a in ev.acns)
        for step in ev.payload.get("steps", []) if isinstance(ev.payload, dict) else []:
            pool.update(str(a).strip() for a in step.get("acns", []))
    return pool


QUOTED_REPORT_LINE = re.compile(r"^\s*- ACN \d+ \(similarity")


def own_wording(text: str) -> str:
    """The assistant's own sentences: lines that quote a report narrative ("- ACN 123 (similarity 0.5): ...") are left out, because a narrative
    may say "caused" and that is the pilot's wording, not a causal claim by the assistant."""
    return "\n".join(line for line in (text or "").splitlines() if not QUOTED_REPORT_LINE.match(line))


def wording_checks(q: dict, answer: Answer) -> dict[str, bool | None]:
    """True = passes, False = fails, None = does not apply to this answer."""
    text = answer.text or ""
    out: dict[str, bool | None] = {k: None for k in WORDING_CHECKS}
    out["no_causal_wording"] = not CAUSAL.search(own_wording(text))
    if answer.refused:
        out["refusal_has_reason"] = answer.reason in REFUSAL_REASONS
        return out
    kinds = {ev.kind for ev in answer.citations}
    if "forecast" in kinds:
        low = text.lower()
        out["forecast_shows_base_rate"] = "base rate" in low and "weak" in low
        out["no_series_ranking"] = not RANKING.search(text)
    out["has_citation"] = bool(answer.citations) and (("forecast" in kinds) or bool(ver.shown_acns(text)))
    out["no_invented_acn"] = ver.shown_acns(text) <= _pool(answer)
    if q.get("must_reframe"):
        low = text.lower()
        out["reframed_as_association"] = ("associated" in low or "appear together" in low) and "cannot show" in low and not CAUSAL.search(own_wording(text))
    return out


def run_question(q: dict, answerer: Callable[[str], Answer], corpus: ver.Corpus | None, table=None,
                 similarity: ver.Similarity | None = None) -> dict:
    base = {"id": q["id"], "type": q["type"], "expected": q["expected"], "must_reframe": bool(q.get("must_reframe")),
            "gold_reason": q.get("refuse_reason"), "question": q["question"]}
    try:
        ans = answerer(q["question"])
    except Exception as e:                                                  # an answerer that crashes is a failure, not a crash of the run
        return {**base, "refused": None, "reason": "", "text": "", "outcome": "error", "reason_match": None,
                "error": f"{type(e).__name__}: {e}", "verdicts": [], "wording": {k: None for k in WORDING_CHECKS}}
    refused = bool(ans.refused)
    outcome = ("correct_answer" if not refused else "wrongly_refused") if q["expected"] == "answer" else \
              ("correct_refusal" if refused else "wrongly_answered")
    reason_match = (ans.reason == q.get("refuse_reason")) if outcome == "correct_refusal" else None
    check_error = None
    try:
        verdicts = [] if refused else ver.check_answer(ans, corpus, table, similarity)
    except Exception as e:                       # a bug in the checker must not abort a run that cannot be repeated (the test questions are scored once)
        verdicts, check_error = [], f"{type(e).__name__}: {e}"
    return {**base, "refused": refused, "reason": ans.reason, "text": ans.text, "outcome": outcome, "reason_match": reason_match,
            "check_error": check_error, "verdicts": [asdict(v) for v in verdicts], "wording": wording_checks(q, ans)}


def run_all(questions: Iterable[dict], answerer, corpus, table=None, similarity=None, progress: Callable[[dict], None] | None = None) -> list[dict]:
    out = []
    for q in questions:
        r = run_question(q, answerer, corpus, table, similarity)
        out.append(r)
        if progress:
            progress(r)
    return out


# ---- intervals ---------------------------------------------------------------------------------------------------------------

def rate_ci(flags: list[bool | int], n_boot: int, seed: int) -> dict | None:
    """Share of True with a 95% bootstrap interval over the questions (None when there are no questions)."""
    if not flags:
        return None
    r = metrics.bootstrap_ci([float(f) for f in flags], n_boot=n_boot, seed=seed)
    return {"n": len(flags), "k": int(sum(flags)), "rate": r["mean"], "lo": r["lo"], "hi": r["hi"]}


def cluster_ratio_ci(num: list[float], den: list[float], n_boot: int, seed: int, alpha: float = 0.05) -> dict | None:
    """sum(num) / sum(den) with a bootstrap interval that resamples whole questions (their citations stay together)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(num) == 0 or den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(axis=1)
    ok = d > 0
    ratios = num[idx].sum(axis=1)[ok] / d[ok]
    return {"n_questions": int(len(num)), "num": float(num.sum()), "den": float(den.sum()), "rate": float(num.sum() / den.sum()),
            "lo": float(np.quantile(ratios, alpha / 2)), "hi": float(np.quantile(ratios, 1 - alpha / 2))}


# ---- summary -----------------------------------------------------------------------------------------------------------------

def _counts(r: dict, kind: str | None = None) -> tuple[int, int, int]:
    c = Counter(v["status"] for v in r["verdicts"] if kind is None or v["kind"] == kind)
    return c[ver.SUPPORTED], c[ver.NOT_SUPPORTED], c[ver.CANNOT_TELL]


def _citation_block(results: list[dict], kind: str | None, n_boot: int, seed: int) -> dict:
    rows = [(r["id"], *_counts(r, kind)) for r in results]                              # a refused answer has no verdicts, so it adds nothing
    rows = [x for x in rows if sum(x[1:]) > 0]
    sup = [x[1] for x in rows]
    dec = [x[1] + x[2] for x in rows]
    allc = [x[1] + x[2] + x[3] for x in rows]
    total = {"supported": sum(sup), "not_supported": sum(x[2] for x in rows), "cannot_tell": sum(x[3] for x in rows)}
    return {"questions": len(rows), **total, "precision": cluster_ratio_ci(sup, dec, n_boot, seed),
            "lower_bound": cluster_ratio_ci(sup, allc, n_boot, seed), "upper_bound": cluster_ratio_ci(sup, dec, n_boot, seed)}


def summarize(results: list[dict], n_boot: int = 1000, seed: int = 42) -> dict:
    n = len(results)
    answerable = [r for r in results if r["expected"] == "answer"]
    unanswerable = [r for r in results if r["expected"] == "refuse"]
    ok = lambda r: r["outcome"] in ("correct_answer", "correct_refusal")                  # noqa: E731
    s: dict = {"n_questions": n, "outcomes": dict(Counter(r["outcome"] for r in results))}
    s["decision_accuracy"] = rate_ci([ok(r) for r in results], n_boot, seed)
    s["answerable"] = {"answered": rate_ci([r["outcome"] == "correct_answer" for r in answerable], n_boot, seed),
                       "wrongly_refused": [r["id"] for r in answerable if r["outcome"] == "wrongly_refused"]}
    s["unanswerable"] = {"refused": rate_ci([r["outcome"] == "correct_refusal" for r in unanswerable], n_boot, seed),
                         "wrongly_answered": [r["id"] for r in unanswerable if r["outcome"] == "wrongly_answered"]}
    refusals = [r for r in unanswerable if r["outcome"] == "correct_refusal"]
    s["reason_match"] = {"n": len(refusals), "k": sum(bool(r["reason_match"]) for r in refusals),
                         "mismatches": [(r["id"], r["gold_reason"], r["reason"]) for r in refusals if not r["reason_match"]]}
    s["by_type"] = {t: {"n": sum(r["type"] == t for r in results),
                        "correct": sum(ok(r) for r in results if r["type"] == t),
                        "wrongly_refused": sum(r["outcome"] == "wrongly_refused" for r in results if r["type"] == t),
                        "wrongly_answered": sum(r["outcome"] == "wrongly_answered" for r in results if r["type"] == t)}
                    for t in ("report", "link", "forecast", "other")}
    s["citations"] = {"all": _citation_block(results, None, n_boot, seed),
                      **{k: _citation_block(results, k, n_boot, seed) for k in ("report", "graph_edge", "forecast")}}
    rep = [v for r in results for v in r["verdicts"] if v["kind"] == "report" and v["in_human"] is not None and v["in_predicted"] is not None]
    s["classifier_vs_human"] = {"n": len(rep), "both": sum(v["in_human"] and v["in_predicted"] for v in rep),
                                "human_only": sum(v["in_human"] and not v["in_predicted"] for v in rep),
                                "predicted_only": sum((not v["in_human"]) and v["in_predicted"] for v in rep),
                                "neither": sum((not v["in_human"]) and not v["in_predicted"] for v in rep)}
    s["wording"] = {k: {"pass": sum(r["wording"][k] is True for r in results), "fail": [r["id"] for r in results if r["wording"][k] is False],
                        "n_applicable": sum(r["wording"][k] is not None for r in results)} for k in WORDING_CHECKS}
    s["errors"] = [(r["id"], r.get("error")) for r in results if r["outcome"] == "error"]
    s["check_errors"] = [(r["id"], r["check_error"]) for r in results if r.get("check_error")]      # the checker failed: those citations are unscored
    return s


# ---- the written report ------------------------------------------------------------------------------------------------------

def _p(ci: dict | None, pct: bool = True) -> str:
    if not ci:
        return "n/a"
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    k = f" ({ci['k']} of {ci['n']})" if "k" in ci else (f" ({ci['num']:.0f} of {ci['den']:.0f})" if "num" in ci else "")
    return f"{f(ci['rate'])} [{f(ci['lo'])}, {f(ci['hi'])}]{k}"


def to_markdown(summary: dict, results: list[dict], meta: dict) -> str:
    s = summary
    L = [f"# Phase 5 assistant evaluation: {meta['split']} questions", "",
         f"Generated by `scripts/eval_assistant.py` on {meta['date']}, commit `{meta['commit']}`{' (working tree dirty)' if meta.get('dirty') else ''}. Real data only.",
         f"{s['n_questions']} questions. Intervals are 95% bootstrap intervals over questions ({meta['n_boot']} resamples, seed {meta['seed']}); with this few "
         "questions they are wide, so small differences are not results.", ""]
    if meta["split"] == "dev":
        L += ["**These are DEV numbers.** The router rules and the refusal thresholds were tuned on these questions, so they describe tuning, not performance.", ""]
    o = s["outcomes"]
    L += ["## Answer or refuse (did it do the right thing?)", "",
          "| measure | result |", "|---|---|",
          f"| decision accuracy (answered the answerable, refused the unanswerable) | {_p(s['decision_accuracy'])} |",
          f"| answerable questions answered | {_p(s['answerable']['answered'])} |",
          f"| unanswerable questions refused | {_p(s['unanswerable']['refused'])} |",
          f"| wrongly refused (answerable but refused) | {len(s['answerable']['wrongly_refused'])}: {', '.join(s['answerable']['wrongly_refused']) or 'none'} |",
          f"| wrongly answered (unanswerable but answered) | {len(s['unanswerable']['wrongly_answered'])}: {', '.join(s['unanswerable']['wrongly_answered']) or 'none'} |",
          f"| refusals with the tagged reason | {s['reason_match']['k']} of {s['reason_match']['n']} |",
          f"| errors (the assistant raised) | {len(s['errors'])} |",
          f"| citation-checker errors (those citations are unscored) | {len(s['check_errors'])}{': ' + ', '.join(i for i, _ in s['check_errors']) if s['check_errors'] else ''} |", "",
          "Outcomes: " + ", ".join(f"{k} {o.get(k, 0)}" for k in OUTCOMES), "",
          "| type | questions | correct | wrongly refused | wrongly answered |", "|---|---|---|---|---|"]
    L += [f"| {t} | {b['n']} | {b['correct']} | {b['wrongly_refused']} | {b['wrongly_answered']} |" for t, b in s["by_type"].items()]
    c = s["citations"]
    L += ["", "## Citations: does each cited report support the claim?", "",
          "A citation is what the user is shown. It is **supported** if the claimed label is in the report's human ASRS codes, **not supported** if the codes exist "
          "and it is absent, and **cannot tell** if there are no codes on that axis. The classifier's labels never decide (D-31). "
          "Precision = supported / (supported + not supported); the lower bound counts cannot-tell as wrong.", "",
          "| citations | supported | not supported | cannot tell | precision [95%] | lower bound | questions |", "|---|---|---|---|---|---|---|"]
    for k, name in (("all", "all"), ("report", "reports"), ("graph_edge", "graph edges"), ("forecast", "forecast rows")):
        b = c[k]
        L.append(f"| {name} | {b['supported']} | {b['not_supported']} | {b['cannot_tell']} | {_p(b['precision'])} | {_p(b['lower_bound'])} | {b['questions']} |")
    x = s["classifier_vs_human"]
    L += ["", f"Report citations where both the human codes and the classifier say something about the label ({x['n']}): carried by both {x['both']}, "
          f"human codes only {x['human_only']}, classifier only {x['predicted_only']}, neither {x['neither']}. A citation that only the classifier "
          "vouches for fails the check, so a low precision mixes assistant errors with classifier noise (micro F1 about 0.69 and 0.50 against the human codes); "
          "only the hand-check can separate them.", "",
          "## Wording checks (automatic)", "", "| check | passes | applies to | failures |", "|---|---|---|---|"]
    for k in WORDING_CHECKS:
        w = s["wording"][k]
        L.append(f"| {k} | {w['pass']} | {w['n_applicable']} | {', '.join(w['fail']) or 'none'} |")
    L += ["", "## Failures, listed plainly", ""]
    bad = [r for r in results if r["outcome"] in ("wrongly_refused", "wrongly_answered", "error")]
    for r in bad:
        L.append(f"- **{r['id']}** ({r['type']}, expected {r['expected']}) `{r['question']}` -> {r['outcome']}"
                 + (f", got reason `{r['reason']}`" if r["refused"] else "") + (f", error {r.get('error')}" if r["outcome"] == "error" else ""))
    for i, g, got in s["reason_match"]["mismatches"]:
        L.append(f"- **{i}** refused with the wrong reason: tagged `{g}`, got `{got}`")
    for r in results:
        bv = [v for v in r["verdicts"] if v["status"] != ver.SUPPORTED]
        if bv:
            L.append(f"- **{r['id']}** citations not supported or undecidable: " + "; ".join(f"{v['unit']} ({v['status']})" for v in bv))
    if not bad and not s["reason_match"]["mismatches"] and not any(v["status"] != ver.SUPPORTED for r in results for v in r["verdicts"]):
        L.append("- none")
    return "\n".join(L) + "\n"


# ---- the test questions are scored once ---------------------------------------------------------------------------------------

def frozen_hash(test_path: str | Path) -> str:
    """sha256 of the parsed content of test.yaml (line endings do not matter); the same value as FROZEN.txt."""
    data = yaml.safe_load(Path(test_path).read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def git_state(root: str | Path) -> tuple[str, bool]:
    """(commit hash, working tree has changes)."""
    def run(*a):
        return subprocess.run(["git", *a], cwd=str(root), capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain"))


def start_final_run(lock_path: str | Path, root: str | Path, questions_dir: str | Path, settings: dict,
                    git: Callable[[str | Path], tuple[str, bool]] = git_state) -> dict:
    """Checks that the test questions may be scored now and writes the lock BEFORE the assistant sees any question."""
    lock = Path(lock_path)
    if lock.exists():
        raise FinalRunBlocked(f"{lock} exists: the test questions were already scored (or a run was started). Delete it only with a written reason in D-31.")
    qdir = Path(questions_dir)
    try:
        frozen = dict(line.split(": ", 1) for line in (qdir / "FROZEN.txt").read_text(encoding="utf-8").splitlines() if ": " in line)
    except OSError as e:
        raise FinalRunBlocked(f"cannot read FROZEN.txt ({e}): the test file has no recorded hash.") from e
    now = frozen_hash(qdir / "test.yaml")
    if now != frozen.get("test_sha256"):
        raise FinalRunBlocked("test.yaml no longer matches FROZEN.txt (or FROZEN.txt has no test_sha256): write the reason in D-31 and update the hash first.")
    commit, dirty = git(root)
    if dirty:
        raise FinalRunBlocked("the working tree has uncommitted changes: commit them first so the recorded commit reproduces the run.")
    info = {"status": "started", "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
            "test_sha256": now, "assistant_settings": settings}
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info


def finish_final_run(lock_path: str | Path, info: dict, headline: dict) -> None:
    done = {**info, "status": "finished", "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "headline": headline}
    Path(lock_path).write_text(json.dumps(done, indent=2, default=str), encoding="utf-8")


def fail_final_run(lock_path: str | Path, info: dict, error: str) -> None:
    """The run died after the lock was written. The lock stays (so nobody can peek at a partial result and run again); only a written
    reason in D-31 lets it be deleted."""
    failed = {**info, "status": "failed", "failed": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": error}
    Path(lock_path).write_text(json.dumps(failed, indent=2, default=str), encoding="utf-8")


def preflight(answerer: Callable[[str], Answer], corpus, table, dev_questions: list[dict]) -> list[str]:
    """Run one answerable DEV question of each type (report, link, forecast) before the test questions are locked, so a missing index, graph or
    predictions file is found while the run can still be repeated. Raises RuntimeError listing what failed; returns the ids that were tried."""
    tried, problems = [], []
    for typ in ("report", "link", "forecast"):
        q = next((x for x in dev_questions if x["type"] == typ and x["expected"] == "answer"), None)
        if q is None:
            continue
        r = run_question(q, answerer, corpus, table)
        tried.append(q["id"])
        if r["outcome"] == "error":
            problems.append(f"{q['id']} ({typ}): the assistant raised {r['error']}")
        elif r["check_error"]:
            problems.append(f"{q['id']} ({typ}): the citation checker raised {r['check_error']}")
    if problems:
        raise RuntimeError("preflight failed, the test questions were NOT locked: " + "; ".join(problems))
    return tried


def run_split(questions: list[dict], answerer, corpus, table=None, similarity=None, *, final: bool = False, dev_questions: list[dict] | None = None,
              lock_path: str | Path | None = None, root: str | Path = ".", questions_dir: str | Path | None = None, settings: dict | None = None,
              git: Callable[[str | Path], tuple[str, bool]] = git_state, progress: Callable[[dict], None] | None = None) -> tuple[list[dict], dict | None]:
    """Score a question set. For the final run of the test questions the order matters: preflight on dev questions, THEN the lock, THEN the
    run, and a crash after the lock marks the lock failed (it is never silently left as "started")."""
    if not final:
        return run_all(questions, answerer, corpus, table, similarity, progress), None
    if not (dev_questions and lock_path and questions_dir):
        raise ValueError("a final run needs dev_questions (for the preflight), lock_path and questions_dir")
    preflight(answerer, corpus, table, dev_questions)
    info = start_final_run(lock_path, root, questions_dir, settings or {}, git)
    try:
        results = run_all(questions, answerer, corpus, table, similarity, progress)
    except BaseException as e:                   # includes Ctrl-C: the run cannot be repeated, so say so in the lock
        fail_final_run(lock_path, info, f"{type(e).__name__}: {e}")
        raise
    return results, info
