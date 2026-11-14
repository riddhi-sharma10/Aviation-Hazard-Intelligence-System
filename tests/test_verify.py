"""Tests for ahis.assistant.verify (D-31). The hand-made corpus is SYNTHETIC (ACNs start with 9) and only tests the code; the last
tests use the real clean table and index when they are on the machine and are skipped otherwise."""

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from ahis.assistant import forecast_evidence as fe
from ahis.assistant import verify as v
from ahis.assistant.types import Evidence

ROOT = Path(__file__).resolve().parents[1]

TIRED = "the crew was tired after a long duty day and fatigue was a factor on the night flight"
ENGINE = "the engine failed on takeoff and the crew shut it down and returned for landing"


def _row(acn, month, narrative, anomaly=(), cf=(), pp=(), hf=(), hazards=()):
    return {"acn": acn, "month": month, "narrative": narrative, "anomaly": list(anomaly), "contributing_factors": list(cf),
            "primary_problem": list(pp), "human_factors": list(hf), "hazard_categories": list(hazards)}


def _frame():
    rows = [
        _row(90001, "2019-03", TIRED, ["ATC Issue All Types"], ["Human Factors"], [], ["Fatigue", "Workload"], ["airspace_atc_conflict"]),
        _row("90002", "2019-04", ENGINE, ["Aircraft Equipment Problem Less Severe"], ["Aircraft"], [], ["Workload"], ["equipment_problem"]),
        _row("90003", "2019-05", "short report with no human factor codes", ["ATC Issue All Types"], [], [], [], ["airspace_atc_conflict"]),
    ]
    for i in range(6):                                                  # more fatigue and non-fatigue reports so the centroid exists
        rows.append(_row(f"9010{i}", f"2019-0{i + 1}", TIRED + f" report {i}", ["ATC Issue All Types"], ["Human Factors"], [], ["Fatigue"]))
        rows.append(_row(f"9020{i}", f"2019-0{i + 1}", ENGINE + f" report {i}", ["Aircraft Equipment Problem Less Severe"], ["Aircraft"], [], ["Workload"]))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def corpus():
    return v.Corpus.from_frame(_frame())


def _report(acn, axis="human_factor", label="Fatigue", predicted=None, stated=None):
    payload = {"axis": axis, "label": label, "snippet": "x", "human_codes": stated or {}, "predicted_labels": predicted if predicted is not None else {}}
    return Evidence(kind="report", claim="c", acns=[acn], payload=payload, score=0.5)


# ---- signal 1 -----------------------------------------------------------------------------------------------------------------

def test_a_label_in_the_human_codes_is_supported(corpus):
    (r,) = v.check(_report("90001"), corpus)
    assert r.status == v.SUPPORTED and r.in_human is True and r.kind == "report" and r.unit == "90001"


def test_a_label_missing_from_the_human_codes_is_not_supported(corpus):
    (r,) = v.check(_report("90002"), corpus)
    assert r.status == v.NOT_SUPPORTED and r.in_human is False and "Workload" in r.reason


def test_missing_codes_unknown_acn_and_no_claim_are_cannot_tell(corpus):
    assert v.check(_report("90003"), corpus)[0].status == v.CANNOT_TELL                       # no human-factor codes at all
    assert v.check(_report("99999"), corpus)[0].status == v.CANNOT_TELL                       # not in the corpus
    free = _report("90001", axis=None, label=None)
    assert v.check(free, corpus)[0].status == v.CANNOT_TELL and "free-text" in v.check(free, corpus)[0].reason


def test_raw_asrs_strings_are_mapped_to_taxonomy_labels(corpus):
    assert v.check(_report("90001", axis="anomaly", label="ATC Issue"), corpus)[0].status == v.SUPPORTED   # raw value "ATC Issue All Types"
    assert v.check(_report("90002", axis="anomaly", label="ATC Issue"), corpus)[0].status == v.NOT_SUPPORTED


def test_acns_are_strings_everywhere_even_when_the_source_has_integers(corpus):
    assert 90001 in corpus and "90001" in corpus and " 90001 " in corpus
    assert v.check(Evidence(kind="report", claim="c", acns=[90001], payload=_report("x").payload), corpus)[0].status == v.SUPPORTED


def test_the_predicted_labels_are_recorded_but_never_decide(corpus):
    # label absent from the human codes but "predicted": still not supported, and the report says it was predicted
    (a,) = v.check(_report("90002", predicted={"human_factor": ["Fatigue"]}), corpus)
    assert a.status == v.NOT_SUPPORTED and a.in_human is False and a.in_predicted is True
    # label in the human codes but not predicted: still supported
    (b,) = v.check(_report("90001", predicted={"human_factor": ["Workload"]}), corpus)
    assert b.status == v.SUPPORTED and b.in_human is True and b.in_predicted is False
    assert v.check(_report("90001"), corpus)[0].in_predicted is None          # no predicted labels in the evidence: unknown, not False


def test_the_codes_stated_in_the_evidence_are_compared_with_the_corpus(corpus):
    ok = v.check(_report("90001", stated={"human_factor": ["Fatigue", "Workload"]}), corpus)[0]
    bad = v.check(_report("90001", stated={"human_factor": ["Fatigue"]}), corpus)[0]
    assert ok.signals["payload_codes_agree"] is True and bad.signals["payload_codes_agree"] is False
    assert bad.status == v.SUPPORTED                                    # the integrity flag never changes the status


def test_report_evidence_needs_a_corpus():
    with pytest.raises(ValueError):
        v.check(_report("90001"))


# ---- graph paths --------------------------------------------------------------------------------------------------------------

def _graph(steps):
    return Evidence(kind="graph_path", claim="path", acns=[a for s in steps for a in s["acns"]],
                    payload={"steps": steps, "note": "not proof of causation"})


def _step(src, dst, acns):
    return {"source": src, "target": dst, "from": src.split(":", 1)[1], "to": dst.split(":", 1)[1], "cond_prob": 0.5, "n_acns": len(acns), "acns": acns}


def test_each_edge_is_checked_against_both_end_labels_and_reported_per_edge(corpus):
    ev = _graph([_step("human_factor:Fatigue", "human_factor:Workload", ["90001"]),             # both labels in the codes
                 _step("human_factor:Workload", "anomaly:ATC Issue", ["90001", "90002"])])      # 90002 has Workload but not ATC Issue
    vs = v.check(ev, corpus)
    assert [(x.edge, x.unit, x.status) for x in vs] == [(0, "90001", v.SUPPORTED), (1, "90001", v.SUPPORTED), (1, "90002", v.NOT_SUPPORTED)]
    assert all(x.kind == "graph_edge" for x in vs)
    assert [e["status"] for e in vs[2].signals["ends"]] == [v.SUPPORTED, v.NOT_SUPPORTED]


def test_only_the_cited_acns_are_checked_unless_the_whole_edge_is_asked_for(corpus):
    step = _step("human_factor:Fatigue", "human_factor:Workload", ["90001", "90002", "90003"])      # 3 stored on the edge
    ev = Evidence(kind="graph_path", claim="path", acns=["90001", "90002"], payload={"steps": [step], "note": "not proof of causation"})   # 2 cited
    assert [x.unit for x in v.check(ev, corpus)] == ["90001", "90002"]
    assert [x.unit for x in v.check(ev, corpus, scope="all")] == ["90001", "90002", "90003"]
    with pytest.raises(ValueError):
        v.check(ev, corpus, scope="some")


def test_an_unsupported_end_beats_an_undecidable_end(corpus):
    # 90003 has no human-factor codes (cannot tell) and no Fatigue is irrelevant: pair a cannot_tell end with a not_supported end
    ev = _graph([_step("human_factor:Fatigue", "anomaly:Conflict", ["90003"])])                  # 90003: no hf codes; anomaly is ATC Issue, not Conflict
    assert v.check(ev, corpus)[0].status == v.NOT_SUPPORTED
    ev2 = _graph([_step("human_factor:Fatigue", "anomaly:ATC Issue", ["90003"])])                # cannot tell on one end, supported on the other
    assert v.check(ev2, corpus)[0].status == v.CANNOT_TELL


def test_a_hazard_node_is_derived_from_the_human_anomaly_codes(corpus):
    ev = _graph([_step("human_factor:Fatigue", "hazard:airspace_atc_conflict", ["90001"]),
                 _step("human_factor:Workload", "hazard:airspace_atc_conflict", ["90002"])])
    assert [x.status for x in v.check(ev, corpus)] == [v.SUPPORTED, v.NOT_SUPPORTED]


# ---- forecast rows ------------------------------------------------------------------------------------------------------------

def _table():
    rows = [{"region": "Eastern", "category": "procedural_deviation", "month": mo, "target": y, "prob": p, "model": m, "group": "A+"}
            for mo, y in (("2024-05", 1), ("2024-06", 0)) for m, p in (("logreg", 0.3), ("hgb", 0.2))]
    return fe.ForecastTable(pd.DataFrame(rows), {("Eastern", "procedural_deviation"): 0.2})


def test_a_forecast_that_matches_the_file_is_supported_and_a_changed_number_is_not():
    t = _table()
    ev = t.lookup("Eastern", "procedural_deviation", "2024-05")
    assert v.check(ev, table=t)[0].status == v.SUPPORTED
    bad = Evidence(kind="forecast", claim=ev.claim, payload={**ev.payload, "probabilities_raw": {"logreg": 0.9, "hgb": 0.2}})
    r = v.check(bad, table=t)[0]
    assert r.status == v.NOT_SUPPORTED and "probability logreg" in r.reason
    wrong_outcome = Evidence(kind="forecast", claim=ev.claim, payload={**ev.payload, "actual": False})
    assert "actual outcome" in v.check(wrong_outcome, table=t)[0].reason
    no_base = Evidence(kind="forecast", claim=ev.claim, payload={**ev.payload, "base_rate_series": 0.9})
    assert "base_rate_series" in v.check(no_base, table=t)[0].reason


def test_a_forecast_row_that_does_not_exist_is_cannot_tell():
    t = _table()
    ghost = Evidence(kind="forecast", claim="c", payload={"region": "Eastern", "category": "procedural_deviation", "month": "2024-09",
                                                          "probabilities_raw": {"logreg": 0.3, "hgb": 0.2}})
    assert v.check(ghost, table=t)[0].status == v.CANNOT_TELL


# ---- signal 2 -----------------------------------------------------------------------------------------------------------------

def test_similarity_is_recorded_but_never_changes_a_status(corpus):
    train = [a for a in corpus.acns() if corpus.month(a) <= "2019-06"]
    sim = v.Similarity(corpus, train, min_df=1)
    for acn in ("90001", "90002", "90003"):
        assert v.check(_report(acn), corpus)[0].status == v.check(_report(acn), corpus, similarity=sim)[0].status


def test_a_report_that_reads_like_the_label_scores_higher_than_one_that_does_not(corpus):
    train = [a for a in corpus.acns() if corpus.month(a) <= "2019-06"]
    sim = v.Similarity(corpus, train, min_df=1)
    tired, engine = sim.score("90001", "human_factor", "Fatigue"), sim.score("90002", "human_factor", "Fatigue")
    assert tired["cosine"] > engine["cosine"] and tired["percentile"] >= engine["percentile"]
    assert sim.score("90001", "human_factor", "Time Pressure") is None            # fewer than 3 train reports carry the label
    (r,) = v.check(_report("90001"), corpus, similarity=sim)
    assert r.signals["similarity"]["n_label_reports"] >= 2


def test_the_cited_report_is_left_out_of_its_own_centroid(corpus):
    train = [a for a in corpus.acns() if corpus.month(a) <= "2019-06"]
    sim = v.Similarity(corpus, train, min_df=1)
    in_train = sim.score("90100", "human_factor", "Fatigue")                       # a train report that carries the label
    assert in_train["n_label_reports"] == len(sim._rows("human_factor", "Fatigue")) - 1


# ---- what the user is actually shown ----------------------------------------------------------------------------------------

def test_shown_acns_reads_single_and_listed_acns_from_the_answer_text():
    text = "- ACN 90001 (similarity 0.80): a\n- ACN 90002 (similarity 0.70): b\n- ... for example ACN 90003, 90004, 90005)."
    assert v.shown_acns(text) == {"90001", "90002", "90003", "90004", "90005"}
    assert v.shown_acns("240 supporting reports; 34420 reports carry it; the year 2024") == set()       # numbers that are not named as an ACN
    assert v.shown_acns("") == set() and v.shown_acns(None) == set()


def _answer(text, evs, refused=False):
    from ahis.assistant.types import Answer
    return Answer(text=text, citations=evs, refused=refused)


def test_check_answer_scores_only_the_reports_listed_in_the_text_by_default(corpus):
    ev1, ev2 = _report("90001"), _report("90002")
    ans = _answer("- ACN 90001 (similarity 0.50): x", [ev1, ev2])                       # 90002 was retrieved but not listed
    assert [x.unit for x in v.check_answer(ans, corpus)] == ["90001"]
    assert [x.unit for x in v.check_answer(ans, corpus, scope="cited")] == ["90001", "90002"]
    assert v.check_answer(_answer("I cannot answer that.", [], refused=True), corpus) == []


def test_graph_citations_shown_in_the_text_are_the_first_three_per_step(corpus):
    acns = ["90001", "90002", "90003", "90100", "90101"]                                # five stored and cited, three listed in the text
    step = _step("human_factor:Fatigue", "human_factor:Workload", acns)
    ev = Evidence(kind="graph_path", claim="p", acns=acns, payload={"steps": [step], "note": "not proof of causation"})
    ans = _answer("- ... (240 supporting reports; for example ACN 90001, 90002, 90003).", [ev])
    assert [x.unit for x in v.check_answer(ans, corpus)] == ["90001", "90002", "90003"]
    assert [x.unit for x in v.check_answer(ans, corpus, scope="cited")] == acns
    assert [x.unit for x in v.check_answer(ans, corpus, scope="all")] == acns
    with pytest.raises(ValueError):
        v.check_answer(ans, corpus, scope="some")


def test_a_forecast_row_is_always_scored_because_the_row_is_the_citation():
    t = _table()
    ev = t.lookup("Eastern", "procedural_deviation", "2024-05")
    out = v.check_answer(_answer("Forecast row for Eastern ...", [ev]), table=t)
    assert [x.kind for x in out] == ["forecast"] and out[0].status == v.SUPPORTED


def test_the_checker_agrees_with_the_answer_builder_on_what_is_shown(corpus):
    """Guards SHOWN_PER_STEP against drifting from compose.py: whatever compose.py prints as ACNs is what the checker scores."""
    import assistant_fixtures as fx
    from ahis.assistant import compose
    acns = ["90001", "90002", "90003", "90100", "90101", "90102"]
    step = _step("human_factor:Fatigue", "human_factor:Workload", acns)
    link = Evidence(kind="graph_path", claim="p", acns=acns[:5], payload={"steps": [step], "path_nodes": [], "hazard_nodes_gold": [],
                                                                            "note": "Association between labels; this is not proof of causation."})
    prov = fx.fake_providers(link_result=link)
    ans = compose.answer("How is fatigue associated with workload?", **prov)
    assert not ans.refused
    shown = v.shown_acns(ans.text)
    assert shown == set(acns[: v.SHOWN_PER_STEP])
    assert {x.unit for x in v.check_answer(ans, corpus)} == shown
    prov2 = fx.fake_providers()                                                        # report answer: every listed ACN is scored
    ans2 = compose.answer("Show me reports where fatigue was a factor.", **prov2)
    assert {x.unit for x in v.check_answer(ans2, corpus)} == v.shown_acns(ans2.text) & {a for e in ans2.citations for a in e.acns}


# ---- summaries ----------------------------------------------------------------------------------------------------------------

def test_summary_counts_precision_bounds_and_classifier_vs_human(corpus):
    vs = v.check_all([_report("90001", predicted={"human_factor": ["Fatigue"]}),                  # supported, both
                      _report("90002", predicted={"human_factor": ["Fatigue"]}),                  # not supported, predicted only
                      _report("90002", predicted={"human_factor": []}),                            # not supported, neither
                      _report("90003")], corpus)                                                   # cannot tell
    s = v.summarize(vs)
    r = s["by_kind"]["report"]
    assert (r["n"], r["supported"], r["not_supported"], r["cannot_tell"]) == (4, 1, 2, 1)
    assert r["precision"] == pytest.approx(1 / 3) and r["upper_bound"] == pytest.approx(1 / 3) and r["lower_bound"] == pytest.approx(1 / 4)
    assert s["classifier_vs_human"] == {"n": 3, "both": 1, "human_only": 0, "predicted_only": 1, "neither": 1}
    assert v.precision([]) is None and v.summarize([])["by_kind"]["report"]["precision"] is None


def test_an_invalid_status_or_kind_is_rejected():
    with pytest.raises(ValueError):
        v.Verdict("x", "report", "c", "maybe")
    ev = _report("90001")
    ev.kind = "bogus"                                                    # Evidence checks its kind when it is built, not afterwards
    with pytest.raises(ValueError):
        v.check(ev)


# ---- real files (skipped when they are not on this machine) ------------------------------------------------------------------

def _need(path):
    if not (ROOT / path).exists():
        pytest.skip(f"{path} is not on this machine")


@pytest.fixture(scope="module")
def real_corpus():
    _need("data/interim/asrs_clean.csv")
    return v.Corpus.from_clean(keep_narratives=False)


def test_the_real_corpus_agrees_with_the_retrieval_index_on_the_human_codes(real_corpus):
    _need("data/processed/assistant/meta.csv")
    import json
    c = real_corpus
    meta = pd.read_csv(ROOT / "data/processed/assistant/meta.csv", dtype={"acn": str}, usecols=["acn", "human_codes"])
    assert len(c) == len(meta) == 51319
    sample = meta.sample(2000, random_state=0)
    for r in sample.itertuples():
        theirs = {a: set(l) for a, l in json.loads(r.human_codes).items()}
        for axis, labels in theirs.items():
            assert c.codes(r.acn, axis) == labels, (r.acn, axis)                  # two independent paths give the same codes


def test_real_label_filtered_citations_are_checked_and_only_the_classifier_can_explain_a_miss(real_corpus):
    """The retrieval label filter admits a report if the label is in its human codes OR in the classifier's predicted labels (D-29).
    So every real citation must be in at least one of the two, a citation that is only predicted must come out not_supported
    (or cannot_tell), and the evidence must state the same human codes the corpus has."""
    _need("data/processed/assistant/embeddings.npy")
    from ahis.assistant import retrieval
    c = real_corpus
    seen = Counter()
    for q, label, region in (("Show me reports where fatigue was a factor.", "Fatigue", None),
                             ("What do pilots report about ATC issues in the Western-Pacific region?", "ATC Issue", "Western-Pacific")):
        for x in v.check_all(retrieval.search(q, k=10, label=label, region=region), c):
            seen[x.status] += 1
            assert x.in_human or x.in_predicted, x                                # why the filter let it in
            assert x.signals["payload_codes_agree"] is True
            if x.status == v.SUPPORTED:
                assert x.in_human is True
            if x.in_human is False:
                assert x.status == v.NOT_SUPPORTED and x.in_predicted is True     # only the classifier vouched for it
    assert sum(seen.values()) == 20 and seen[v.SUPPORTED] > 0
