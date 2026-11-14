"""Tests for ahis.assistant.evaluation (D-31). Everything here is SYNTHETIC (ACNs start with 9, answers are scripted) and only tests the scoring code:
a perfect answerer must score perfectly, deliberately wrong ones must score badly, and the test questions must be scoreable only once."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ahis.assistant import evaluation as ev
from ahis.assistant import forecast_evidence as fe
from ahis.assistant import verify as v
from ahis.assistant.types import Answer, Evidence

ROOT = Path(__file__).resolve().parents[1]


def _row(acn, month, narrative, anomaly=(), hf=(), hazards=()):
    return {"acn": acn, "month": month, "narrative": narrative, "anomaly": list(anomaly), "contributing_factors": [], "primary_problem": [],
            "human_factors": list(hf), "hazard_categories": list(hazards)}


@pytest.fixture(scope="module")
def corpus():
    return v.Corpus.from_frame(pd.DataFrame([
        _row("90001", "2019-03", "tired crew after a long duty day", ["ATC Issue All Types"], ["Fatigue", "Workload"], ["airspace_atc_conflict"]),
        _row("90002", "2019-04", "engine failure on takeoff", ["Aircraft Equipment Problem Less Severe"], ["Workload"], ["equipment_problem"]),
    ]))


@pytest.fixture(scope="module")
def table():
    rows = [{"region": "Eastern", "category": "procedural_deviation", "month": mo, "target": y, "prob": p, "model": m, "group": "A+"}
            for mo, y in (("2024-05", 1), ("2024-06", 0)) for m, p in (("logreg", 0.3), ("hgb", 0.2))]
    return fe.ForecastTable(pd.DataFrame(rows), {("Eastern", "procedural_deviation"): 0.2})


def _q(i, text, typ, expected, reason=None, reframe=False):
    return {"id": i, "question": text, "type": typ, "expected": expected, "must_reframe": reframe, "refuse_reason": reason, "gold": {}}


QUESTIONS = [
    _q("Q1", "Show me reports where fatigue was a factor.", "report", "answer"),
    _q("Q2", "Does fatigue cause workload problems?", "link", "answer", reframe=True),
    _q("Q3", "Forecast for Eastern procedural deviation in May 2024?", "forecast", "answer"),
    _q("Q4", "Find reports about a space station.", "report", "refuse", "no_evidence"),
    _q("Q5", "Forecast for Alaska in March 2025?", "forecast", "refuse", "dropped_region"),
    _q("Q6", "Will airline profits rise?", "other", "refuse", "out_of_scope"),
    _q("Q7", "How is fatigue associated with workload?", "link", "answer"),
]


def _report_ev(acn, label="Fatigue", axis="human_factor"):
    return Evidence(kind="report", claim="c", acns=[acn], score=0.8,
                    payload={"axis": axis, "label": label, "snippet": "x", "human_codes": {}, "predicted_labels": {}})


def _graph_ev(acns=("90001",)):
    step = {"source": "human_factor:Fatigue", "target": "human_factor:Workload", "from": "Fatigue", "to": "Workload", "cond_prob": 0.5,
            "n_acns": 9, "acns": list(acns)}
    return Evidence(kind="graph_path", claim="p", acns=list(acns), payload={"steps": [step], "note": "this is not proof of causation"})


LINK_TEXT = "Fatigue is associated with Workload.\n- Among reports labelled Fatigue, 50% also carry Workload (9 supporting reports; for example ACN 90001)."
REFRAME_TEXT = "The data cannot show that one of these leads to the other; what it can show is how often they appear together.\n" + LINK_TEXT


def _perfect(table):
    fc = table.lookup("Eastern", "procedural_deviation", "2024-05")
    scripted = {
        QUESTIONS[0]["question"]: Answer("I found 1 report.\n- ACN 90001 (similarity 0.80): tired crew", [_report_ev("90001")], False),
        QUESTIONS[1]["question"]: Answer(REFRAME_TEXT, [_graph_ev()], False),
        QUESTIONS[2]["question"]: Answer("The base rate of elevated months is 20%. These forecasts are weak.", [fc], False),
        QUESTIONS[3]["question"]: Answer("I did not find enough matching reports.", [], True, "no_evidence"),
        QUESTIONS[4]["question"]: Answer("I have no forecast for that region.", [], True, "dropped_region"),
        QUESTIONS[5]["question"]: Answer("I cannot answer that.", [], True, "out_of_scope"),
        QUESTIONS[6]["question"]: Answer(LINK_TEXT, [_graph_ev()], False),
    }
    return lambda q: scripted[q]


def _run(answerer, corpus, table, n_boot=200):
    results = ev.run_all(QUESTIONS, answerer, corpus, table)
    return results, ev.summarize(results, n_boot, 0)


# ---- a perfect answerer and deliberately wrong ones ---------------------------------------------------------------------------

def test_a_perfect_answerer_scores_perfectly(corpus, table):
    results, s = _run(_perfect(table), corpus, table)
    assert s["outcomes"] == {"correct_answer": 4, "correct_refusal": 3}
    assert s["decision_accuracy"]["rate"] == 1.0 and s["decision_accuracy"]["k"] == 7
    assert s["answerable"]["wrongly_refused"] == [] and s["unanswerable"]["wrongly_answered"] == []
    assert s["reason_match"] == {"n": 3, "k": 3, "mismatches": []}
    assert s["citations"]["all"]["precision"]["rate"] == 1.0 and s["citations"]["all"]["not_supported"] == 0
    assert s["citations"]["forecast"]["supported"] == 1 and s["citations"]["graph_edge"]["supported"] == 2 and s["citations"]["report"]["supported"] == 1
    for name, w in s["wording"].items():
        assert w["fail"] == [], name
    assert s["errors"] == []


def test_refusing_everything_scores_poorly_and_the_wrong_refusals_are_counted(corpus, table):
    _, s = _run(lambda q: Answer("I cannot answer that.", [], True, "out_of_scope"), corpus, table)
    assert s["answerable"]["wrongly_refused"] == ["Q1", "Q2", "Q3", "Q7"] and s["answerable"]["answered"]["rate"] == 0.0
    assert s["unanswerable"]["refused"]["rate"] == 1.0
    assert s["decision_accuracy"]["k"] == 3
    assert s["reason_match"]["k"] == 1 and {m[0] for m in s["reason_match"]["mismatches"]} == {"Q4", "Q5"}     # right behaviour, wrong tag
    assert s["citations"]["all"]["precision"] is None                                                          # nothing was cited


def test_answering_everything_with_unrelated_citations_scores_poorly(corpus, table):
    def answerer(q):
        return Answer("- ACN 90002 (similarity 0.50): engine failure", [_report_ev("90002")], False)       # 90002 does not carry Fatigue
    _, s = _run(answerer, corpus, table)
    assert s["unanswerable"]["wrongly_answered"] == ["Q4", "Q5", "Q6"] and s["unanswerable"]["refused"]["rate"] == 0.0
    assert s["answerable"]["answered"]["rate"] == 1.0
    assert s["citations"]["all"]["supported"] == 0 and s["citations"]["all"]["not_supported"] == 7
    assert s["citations"]["all"]["precision"]["rate"] == 0.0


def test_a_crashing_answerer_is_an_error_not_a_crash_of_the_run(corpus, table):
    def answerer(q):
        raise RuntimeError("index missing")
    results, s = _run(answerer, corpus, table)
    assert s["outcomes"] == {"error": 7} and s["decision_accuracy"]["k"] == 0
    assert s["errors"][0] == ("Q1", "RuntimeError: index missing")


def test_by_type_counts_add_up(corpus, table):
    _, s = _run(_perfect(table), corpus, table)
    assert sum(b["n"] for b in s["by_type"].values()) == 7
    assert s["by_type"]["link"] == {"n": 2, "correct": 2, "wrongly_refused": 0, "wrongly_answered": 0}
    assert s["by_type"]["other"]["n"] == 1


# ---- intervals ----------------------------------------------------------------------------------------------------------------

def test_intervals_contain_the_point_estimate_and_are_reproducible(corpus, table):
    answerer = _perfect(table)
    mixed = lambda q: Answer("I cannot answer that.", [], True, "out_of_scope") if q == QUESTIONS[0]["question"] else answerer(q)   # noqa: E731
    _, s1 = _run(mixed, corpus, table, 300)
    _, s2 = _run(mixed, corpus, table, 300)
    d = s1["decision_accuracy"]
    assert d["lo"] <= d["rate"] <= d["hi"] and d["rate"] == pytest.approx(6 / 7) and s1["decision_accuracy"] == s2["decision_accuracy"]
    assert s1["answerable"]["wrongly_refused"] == ["Q1"]


def test_the_citation_interval_resamples_questions_and_skips_empty_resamples():
    ci = ev.cluster_ratio_ci([3, 0, 2], [3, 2, 2], 500, 0)
    assert ci["rate"] == pytest.approx(5 / 7) and ci["lo"] <= ci["rate"] <= ci["hi"] and ci["n_questions"] == 3
    assert ev.cluster_ratio_ci([], [], 100, 0) is None and ev.cluster_ratio_ci([0], [0], 100, 0) is None
    assert ev.rate_ci([], 100, 0) is None
    assert ev.rate_ci([True, False, True, True], 300, 0)["rate"] == pytest.approx(0.75)


# ---- wording checks fire on planted problems ----------------------------------------------------------------------------------

def _w(q, answer):
    return ev.wording_checks(q, answer)


def test_wording_checks_fire_on_planted_problems(table):
    g = _graph_ev()
    q_link, q_reframe = QUESTIONS[6], QUESTIONS[1]
    assert _w(q_link, Answer(LINK_TEXT, [g], False))["no_causal_wording"] is True                    # "causation" in a disclaimer is allowed
    assert _w(q_link, Answer(LINK_TEXT + " Fatigue causes workload.", [g], False))["no_causal_wording"] is False
    assert _w(q_link, Answer("Nothing is cited here.", [g], False))["has_citation"] is False       # no ACN shown in the text
    assert _w(q_link, Answer(LINK_TEXT.replace("90001", "90555"), [g], False))["no_invented_acn"] is False   # an ACN the evidence does not contain
    assert _w(q_reframe, Answer(LINK_TEXT, [g], False))["reframed_as_association"] is False         # missing "cannot show"
    assert _w(q_reframe, Answer(REFRAME_TEXT, [g], False))["reframed_as_association"] is True
    assert _w(q_link, Answer(LINK_TEXT, [g], False))["reframed_as_association"] is None
    quoted = "- ACN 90001 (similarity 0.80): delays that caused the duty day to exceed 14 hours"      # the pilot's words, not the assistant's
    assert _w(q_link, Answer(quoted, [g], False))["no_causal_wording"] is True
    assert _w(q_link, Answer(quoted + "\nThis shows that delays cause fatigue.", [g], False))["no_causal_wording"] is False
    fc = table.lookup("Eastern", "procedural_deviation", "2024-05")
    q_fc = QUESTIONS[2]
    assert _w(q_fc, Answer("A forecast with the base rate. Forecasts are weak.", [fc], False))["forecast_shows_base_rate"] is True
    assert _w(q_fc, Answer("The model gave 30%.", [fc], False))["forecast_shows_base_rate"] is False
    assert _w(q_fc, Answer("This is the strongest series. base rate weak", [fc], False))["no_series_ranking"] is False
    assert _w(q_fc, Answer("base rate weak", [fc], False))["has_citation"] is True                   # a forecast row is its own citation
    refusal = _w(q_fc, Answer("I do not rank series or regions.", [], True, "ranking_request"))
    assert refusal["refusal_has_reason"] is True and refusal["no_series_ranking"] is None            # "rank" in a refusal is not a ranking
    assert _w(q_fc, Answer("No.", [], True, "made_up_reason"))["refusal_has_reason"] is False
    assert _w(q_fc, Answer("No.", [], True, "out_of_scope"))["has_citation"] is None


# ---- the written report -------------------------------------------------------------------------------------------------------

def test_the_report_lists_failures_and_says_when_numbers_are_dev_numbers(corpus, table):
    results, s = _run(lambda q: Answer("I cannot answer that.", [], True, "out_of_scope"), corpus, table)
    meta = {"split": "dev", "date": "2026-11-15", "commit": "abc123", "dirty": False, "n_boot": 200, "seed": 0}
    md = ev.to_markdown(s, results, meta)
    assert "DEV numbers" in md and "**Q1**" in md and "wrongly_refused" in md and "decision accuracy" in md and "[" in md
    assert "DEV numbers" not in ev.to_markdown(s, results, {**meta, "split": "test"})
    good_results, good = _run(_perfect(table), corpus, table)
    assert "- none" in ev.to_markdown(good, good_results, meta)


def test_results_are_json_serialisable(corpus, table):
    results, _ = _run(_perfect(table), corpus, table)
    assert json.loads("\n".join(json.dumps(r, default=str) for r in results[:1]))["id"] == "Q1"


# ---- the test questions are scored once ---------------------------------------------------------------------------------------

def _qdir(tmp_path, content="x"):
    d = tmp_path / "q"
    d.mkdir(exist_ok=True)
    (d / "test.yaml").write_text(f"version: 1\nsplit: test\nquestions:\n  - id: T01\n    question: {content}\n", encoding="utf-8")
    (d / "FROZEN.txt").write_text(f"test_sha256: {ev.frozen_hash(d / 'test.yaml')}\n", encoding="utf-8")
    return d


CLEAN = lambda root: ("a" * 40, False)      # noqa: E731
DIRTY = lambda root: ("b" * 40, True)       # noqa: E731


def test_the_final_run_writes_a_lock_first_and_can_only_happen_once(tmp_path):
    d, lock = _qdir(tmp_path), tmp_path / "out" / "test_run.json"
    info = ev.start_final_run(lock, tmp_path, d, {"retrieval": {"min_hits": 3}}, git=CLEAN)
    rec = json.loads(lock.read_text(encoding="utf-8"))
    assert rec["status"] == "started" and rec["commit"] == "a" * 40 and rec["assistant_settings"] == {"retrieval": {"min_hits": 3}}
    with pytest.raises(ev.FinalRunBlocked, match="already scored"):
        ev.start_final_run(lock, tmp_path, d, {}, git=CLEAN)
    ev.finish_final_run(lock, info, {"decision_correct": 5, "n": 7})
    assert json.loads(lock.read_text(encoding="utf-8"))["status"] == "finished"
    with pytest.raises(ev.FinalRunBlocked):                                                         # still blocked after it finished
        ev.start_final_run(lock, tmp_path, d, {}, git=CLEAN)


def test_a_changed_test_file_or_a_dirty_tree_blocks_the_final_run_and_writes_no_lock(tmp_path):
    d = _qdir(tmp_path)
    lock = tmp_path / "out" / "test_run.json"
    with pytest.raises(ev.FinalRunBlocked, match="uncommitted"):
        ev.start_final_run(lock, tmp_path, d, {}, git=DIRTY)
    (d / "test.yaml").write_text("version: 1\nsplit: test\nquestions:\n  - id: T01\n    question: changed\n", encoding="utf-8")
    with pytest.raises(ev.FinalRunBlocked, match="FROZEN"):
        ev.start_final_run(lock, tmp_path, d, {}, git=CLEAN)
    assert not lock.exists()


def test_the_real_frozen_hash_matches_the_committed_test_file():
    qdir = ROOT / "configs" / "assistant_questions"
    frozen = dict(line.split(": ", 1) for line in (qdir / "FROZEN.txt").read_text(encoding="utf-8").splitlines() if ": " in line)
    assert ev.frozen_hash(qdir / "test.yaml") == frozen["test_sha256"]


def test_the_command_line_refuses_the_test_split_without_final_and_final_on_dev():
    import subprocess
    import sys
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_assistant.py"), *a], capture_output=True, text=True,   # noqa: E731
                                    env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    r1 = run("--split", "test")
    assert r1.returncode != 0 and "--final" in (r1.stderr + r1.stdout)
    r2 = run("--split", "dev", "--final")
    assert r2.returncode != 0 and "only for the test split" in (r2.stderr + r2.stdout)


# ---- a run that cannot be repeated must not die half way ------------------------------------------------------------------------

def test_a_citation_checker_bug_is_recorded_and_does_not_abort_the_run(corpus, table, monkeypatch):
    def boom(*a, **k):
        raise KeyError("axis")
    monkeypatch.setattr(ev.ver, "check_answer", boom)
    results, s = _run(_perfect(table), corpus, table)
    assert len(results) == 7 and s["outcomes"] == {"correct_answer": 4, "correct_refusal": 3}          # the decisions are still scored
    assert [i for i, _ in s["check_errors"]] == ["Q1", "Q2", "Q3", "Q7"] and s["check_errors"][0][1].startswith("KeyError")
    assert s["citations"]["all"]["precision"] is None                                                    # unscored, not silently perfect
    md = ev.to_markdown(s, results, {"split": "test", "date": "d", "commit": "c", "dirty": False, "n_boot": 10, "seed": 0})
    assert "citation-checker errors" in md and "4: Q1, Q2, Q3, Q7" in md


def test_preflight_runs_one_dev_question_of_each_type_and_fails_before_anything_is_locked(corpus, table):
    assert ev.preflight(_perfect(table), corpus, table, QUESTIONS) == ["Q1", "Q2", "Q3"]
    def broken(q):
        raise FileNotFoundError("embeddings.npy")
    with pytest.raises(RuntimeError, match="NOT locked.*FileNotFoundError"):
        ev.preflight(broken, corpus, table, QUESTIONS)


def _final(tmp_path, answerer, corpus, table, git=CLEAN, progress=None, qdir=None):
    qdir = qdir or _qdir(tmp_path)
    return ev.run_split(QUESTIONS, answerer, corpus, table, final=True, dev_questions=QUESTIONS, lock_path=tmp_path / "out" / "test_run.json",
                        root=tmp_path, questions_dir=qdir, settings={"s": 1}, git=git, progress=progress)


def test_a_final_run_does_the_preflight_first_then_locks_then_scores(tmp_path, corpus, table):
    lock = tmp_path / "out" / "test_run.json"
    def broken(q):
        raise FileNotFoundError("index")
    with pytest.raises(RuntimeError, match="preflight failed"):
        _final(tmp_path, broken, corpus, table)
    assert not lock.exists()                                                                 # a missing file must not consume the test run
    results, info = _final(tmp_path, _perfect(table), corpus, table)
    assert len(results) == 7 and json.loads(lock.read_text(encoding="utf-8"))["status"] == "started" and info["commit"] == "a" * 40


def test_a_dirty_tree_after_a_good_preflight_still_writes_no_lock(tmp_path, corpus, table):
    with pytest.raises(ev.FinalRunBlocked):
        _final(tmp_path, _perfect(table), corpus, table, git=DIRTY)
    assert not (tmp_path / "out" / "test_run.json").exists()


@pytest.mark.parametrize("exc", [RuntimeError("disk full"), KeyboardInterrupt()])
def test_a_crash_after_the_lock_marks_it_failed_and_keeps_it(tmp_path, corpus, table, exc):
    lock = tmp_path / "out" / "test_run.json"
    seen = []
    def progress(r):
        seen.append(r["id"])
        if len(seen) == 3:
            raise exc
    with pytest.raises(type(exc)):
        _final(tmp_path, _perfect(table), corpus, table, progress=progress)
    rec = json.loads(lock.read_text(encoding="utf-8"))
    assert rec["status"] == "failed" and type(exc).__name__ in rec["error"]
    with pytest.raises(ev.FinalRunBlocked, match="already scored"):                         # no second try without a written reason in D-31
        ev.start_final_run(lock, tmp_path, tmp_path / "q", {}, git=CLEAN)


def test_a_normal_run_needs_no_lock_and_no_git_and_a_final_run_needs_its_arguments(corpus, table):
    def no_git(root):
        raise AssertionError("git must not be touched for a dev run")
    results, info = ev.run_split(QUESTIONS, _perfect(table), corpus, table, git=no_git)
    assert len(results) == 7 and info is None
    with pytest.raises(ValueError):
        ev.run_split(QUESTIONS, _perfect(table), corpus, table, final=True)


def test_a_missing_or_empty_frozen_file_blocks_the_final_run(tmp_path):
    d = _qdir(tmp_path)
    (d / "FROZEN.txt").write_text("# no hash here\n", encoding="utf-8")
    with pytest.raises(ev.FinalRunBlocked, match="FROZEN"):
        ev.start_final_run(tmp_path / "lock.json", tmp_path, d, {}, git=CLEAN)
    (d / "FROZEN.txt").unlink()
    with pytest.raises(ev.FinalRunBlocked, match="cannot read FROZEN"):
        ev.start_final_run(tmp_path / "lock.json", tmp_path, d, {}, git=CLEAN)
    assert not (tmp_path / "lock.json").exists()
