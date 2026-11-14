"""Phase 5 retrieval tests. A tiny hand-made corpus (ACNs start with 9) and a fake word-hashing encoder:
these check the code, not any result, and need no model download."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ahis.assistant import index as idx
from ahis.assistant import retrieval as rt

DIM = 128


def fake_encode(texts):
    """Bag of hashed words, L2-normalised: two texts are similar only if they share words."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(out[i])
        if n:
            out[i] /= n
    return out


NARRATIVES = [
    "captain fatigued after long duty day missed altitude restriction",
    "runway incursion crossed hold short line without clearance",
    "engine fire warning light during climb returned to field",
    "controller issued conflicting clearance causing airspace conflict",
    "fatigue and time pressure led to wrong frequency selected",
    "bird strike on departure roll rejected takeoff",
]
CFG = {"splits": {"train_end": "2022-12", "val_end": "2023-12"}}


def make_clean():
    return pd.DataFrame({
        "acn": ["9000001", "9000002", "9000003", "9000004", "9000005", "9000006"],
        "month": ["2021-03", "2023-06", "2024-02", "2024-09", "2025-01", "2025-06"],
        "airport": ["ORD", "DEN", "", "CLT", "ORD", "SFO"],
        "airport_resolved": [True, True, False, True, True, True],
        "anomaly": [["Deviation - Altitude"], ["Ground Incursion"], ["Aircraft Equipment"], ["ATC Issue All Types"],
                    ["Deviation / Discrepancy - Procedural"], ["Inflight Event / Encounter"]],
        "contributing_factors": [["Human Factors"], ["Human Factors"], ["Aircraft"], ["Human Factors"], ["Human Factors"],
                                 ["Environment - Non Weather Related"]],
        "primary_problem": [["Human Factors"], ["Human Factors"], ["Aircraft"], ["Human Factors"], ["Human Factors"],
                            ["Environment - Non Weather Related"]],
        "human_factors": [["Fatigue"], ["Situational Awareness"], [], ["Communication Breakdown"], ["Fatigue"], []],
        "hazard_categories": [["altitude_track_deviation"], ["runway_ground_safety"], ["equipment_problem"],
                              ["airspace_atc_conflict"], ["procedural_deviation"], []],
        "narrative": NARRATIVES,
        "synopsis": ["SYNOPSIS MUST NEVER BE EMBEDDED"] * 6,
    })


PREDICTED = {"9000001": {"human_factor": ["Fatigue"]}, "9000005": {"human_factor": ["Fatigue", "Time Pressure"]}}


@pytest.fixture()
def index():
    meta = idx.build_meta(make_clean(), PREDICTED, CFG, snippet_chars=40)
    return rt.ReportIndex(fake_encode(NARRATIVES), meta)


# ---------------------------------------------------------------- metadata
def test_meta_rows_match_reports_and_acns_are_strings(index):
    assert len(index) == 6
    assert list(index.meta["acn"]) == ["9000001", "9000002", "9000003", "9000004", "9000005", "9000006"]
    assert all(isinstance(a, str) for a in index.meta["acn"])


def test_meta_region_and_split_follow_the_label_corpus_rules(index):
    m = index.meta.set_index("acn")
    assert m.loc["9000003", "region"] == "Other"          # unresolved airport -> Other
    assert m.loc["9000001", "region"] == "Great Lakes"    # ORD
    assert m.loc["9000001", "split"] == "train"
    assert m.loc["9000002", "split"] == "val"
    assert m.loc["9000004", "split"] == "test"


def test_meta_keeps_human_codes_and_predicted_labels_and_a_short_snippet(index):
    m = index.meta.set_index("acn")
    assert "Fatigue" in json.loads(m.loc["9000001", "human_codes"])["human_factor"]
    assert json.loads(m.loc["9000005", "predicted_labels"])["human_factor"] == ["Fatigue", "Time Pressure"]
    assert json.loads(m.loc["9000002", "predicted_labels"]) == {}
    assert len(m.loc["9000001", "snippet"]) <= 40


def test_synopsis_never_reaches_the_index(index):
    assert "SYNOPSIS" not in " ".join(index.meta["snippet"])
    assert "synopsis" not in index.meta.columns


def test_reports_without_narrative_or_month_are_left_out():
    clean = make_clean()
    clean.loc[0, "narrative"] = "   "
    clean.loc[1, "month"] = ""
    meta = idx.build_meta(clean, {}, CFG)
    assert list(meta["acn"]) == ["9000003", "9000004", "9000005", "9000006"]


def test_predicted_by_acn_uses_only_predicted_rows_and_string_acns():
    long = pd.DataFrame({"acn": [9000001, 9000001, 9000002], "axis": ["human_factor"] * 3,
                         "label": ["Fatigue", "Time Pressure", "Fatigue"], "predicted": [1, 0, 1]})
    out = idx.predicted_by_acn(long)
    assert out == {"9000001": {"human_factor": ["Fatigue"]}, "9000002": {"human_factor": ["Fatigue"]}}


# ---------------------------------------------------------------- search
def test_search_ranks_the_matching_report_first_and_scores_are_sorted(index):
    hits = rt.search_reports("fatigue long duty day altitude", k=3, index=index, encoder=fake_encode)
    assert hits[0].acn == "9000001"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(isinstance(h.acn, str) for h in hits)


def test_k_limits_results_and_a_big_k_returns_everything(index):
    assert len(rt.search_reports("fatigue", k=2, index=index, encoder=fake_encode)) == 2
    assert len(rt.search_reports("fatigue", k=50, index=index, encoder=fake_encode)) == 6


def test_region_and_month_filters(index):
    hits = rt.search_reports("fatigue", k=10, region="Great Lakes", index=index, encoder=fake_encode)
    assert {h.acn for h in hits} == {"9000001", "9000005"}
    hits = rt.search_reports("fatigue", k=10, months=("2024-01", "2025-01"), index=index, encoder=fake_encode)
    assert {h.acn for h in hits} == {"9000003", "9000004", "9000005"}
    hits = rt.search_reports("fatigue", k=10, months=(None, "2021-12"), index=index, encoder=fake_encode)
    assert {h.acn for h in hits} == {"9000001"}


def test_label_filter_sources_and_normalisation(index):
    kw = dict(k=10, index=index, encoder=fake_encode)
    assert {h.acn for h in rt.search_reports("x", label="fatigue", label_source="human", **kw)} == {"9000001", "9000005"}
    # Time Pressure is only in the classifier's predictions, never in the human codes
    assert {h.acn for h in rt.search_reports("x", label="Time Pressure", label_source="predicted", **kw)} == {"9000005"}
    assert rt.search_reports("x", label="Time Pressure", label_source="human", **kw) == []
    assert {h.acn for h in rt.search_reports("x", label="Time Pressure", label_source="either", **kw)} == {"9000005"}
    # D-33: the default comes from the config and is "human", so a classifier-only report is not returned for a label
    assert rt._settings()["label_source"] == "human"
    assert rt.search_reports("x", label="Time Pressure", **kw) == []
    assert {h.acn for h in rt.search_reports("x", label="fatigue", **kw)} == {"9000001", "9000005"}
    assert all(e.payload["human_codes"] for e in rt.search("x", label="fatigue", **kw))
    with pytest.raises(ValueError):
        rt.search_reports("x", label="Fatigue", label_source="bogus", **kw)


def test_filter_that_matches_nothing_gives_an_empty_list_not_an_error(index):
    kw = dict(k=10, index=index, encoder=fake_encode)
    assert rt.search_reports("fatigue", region="Alaskan", **kw) == []
    assert rt.search_reports("fatigue", label="No Such Label", **kw) == []
    assert rt.search_reports("fatigue", months=("2030-01", "2030-12"), **kw) == []
    assert rt.search_reports("fatigue", region="Great Lakes", label="Fatigue", months=("2030-01", None), **kw) == []


def test_payload_has_the_fields_the_citation_checker_reads(index):
    hit = rt.search_reports("fatigue", k=1, index=index, encoder=fake_encode)[0]
    p = hit.payload(axis="human_factor", label="Fatigue")
    for key in ("acn", "axis", "label", "snippet", "human_codes", "predicted_labels"):
        assert key in p
    assert isinstance(p["acn"], str) and p["axis"] == "human_factor" and p["label"] == "Fatigue"


# ---------------------------------------------------------------- refusal rule
def test_refusal_triggers_on_a_nonsense_query(index):
    hits = rt.search_reports("zzzz qqqq xxxx", k=5, index=index, encoder=fake_encode)
    ok, reason = rt.enough_evidence(hits, min_hits=1, min_score=0.2)
    assert not ok and "similarity" in reason


def test_refusal_says_no_when_nothing_matched_and_ok_when_evidence_is_strong(index):
    ok, reason = rt.enough_evidence([], min_hits=1, min_score=0.2)
    assert not ok and "no reports" in reason
    hits = rt.search_reports("fatigue long duty day altitude restriction", k=5, index=index, encoder=fake_encode)
    assert rt.enough_evidence(hits, min_hits=1, min_score=0.2) == (True, "")
    ok, reason = rt.enough_evidence(hits, min_hits=3, min_score=0.2)
    assert not ok and "at least 3" in reason


# ---------------------------------------------------------------- building, saving, resuming
def test_build_embeddings_resumes_and_refuses_a_different_model(tmp_path):
    calls = []

    def encode(chunk):
        calls.append(len(chunk))
        return fake_encode(chunk)

    full = idx.build_embeddings(NARRATIVES, encode, "m1", tmp_path, shard_size=4, log=lambda s: None)
    assert full.shape == (6, DIM) and calls == [4, 2]
    again = idx.build_embeddings(NARRATIVES, encode, "m1", tmp_path, shard_size=4, log=lambda s: None)
    assert calls == [4, 2]                               # nothing re-encoded
    assert np.allclose(full, again)
    (tmp_path / "shards" / "emb_0001.npy").unlink()      # an interrupted run: last shard missing
    idx.build_embeddings(NARRATIVES, encode, "m1", tmp_path, shard_size=4, log=lambda s: None)
    assert calls == [4, 2, 2]                            # only the missing shard was redone
    with pytest.raises(ValueError, match="shards from"):
        idx.build_embeddings(NARRATIVES, encode, "m2", tmp_path, shard_size=4, log=lambda s: None)


def test_save_and_load_round_trip_and_length_check(tmp_path, index):
    idx.save_index(tmp_path, index.emb, index.meta, "m1")
    loaded = rt.ReportIndex.load(tmp_path)
    assert len(loaded) == 6 and loaded.info["embedding_model"] == "m1" and loaded.info["dim"] == DIM
    assert all(isinstance(a, str) for a in loaded.meta["acn"])
    hits = rt.search_reports("bird strike rejected takeoff", k=1, index=loaded, encoder=fake_encode)
    assert hits[0].acn == "9000006"
    with pytest.raises(ValueError):
        idx.save_index(tmp_path, index.emb[:3], index.meta, "m1")


# ---------------------------------------------------------------- retrieval check
def test_precision_at_k_skips_absent_labels_and_beats_prevalence_on_a_matching_query(index):
    from ahis.assistant import retrieval_check as rc
    table = rc.precision_at_k(index, fake_encode, k=2, n_boot=50)
    assert set(table["axis"]) <= set(rc.GRAPH_AXES)
    assert "Fatigue" in set(table["label"])
    assert "Staffing" not in set(table["label"])           # no report in the corpus carries it
    assert table["precision_at_k"].between(0, 1).all()
    fat = table.set_index("label").loc["Fatigue"]
    assert fat["n_reports"] == 2 and abs(fat["prevalence"] - 2 / 6) < 1e-9
    assert fat["precision_at_k"] > fat["prevalence"]        # the query matches the narrative wording
    s = rc.summarise(table, n_boot=50)
    assert s["n_labels"] == len(table) and 0 <= s["lo"] <= s["macro_precision"] <= s["hi"] <= 1


# ---------------------------------------------------------------- Evidence adapter and hazard filter
from ahis.assistant.types import Evidence  # noqa: E402


def test_search_returns_report_evidence_with_string_acns_and_a_payload_the_checker_reads(index):
    ev = rt.search("fatigue long duty day altitude", k=3, index=index, encoder=fake_encode)
    assert len(ev) == 3 and all(isinstance(e, Evidence) and e.kind == "report" for e in ev)
    top = ev[0]
    assert top.acns == ["9000001"] and all(isinstance(a, str) for a in top.acns)
    assert top.score == rt.search_reports("fatigue long duty day altitude", k=1, index=index, encoder=fake_encode)[0].score
    for key in ("acn", "axis", "label", "snippet", "human_codes", "predicted_labels"):
        assert key in top.payload
    assert top.payload["axis"] is None and top.payload["label"] is None     # no label: only "similar to the question"
    assert "similar to the question" in top.claim


def test_evidence_for_a_label_names_the_axis_and_canonical_label(index):
    ev = rt.search("x", k=10, label="fatigue", index=index, encoder=fake_encode)
    assert {e.acns[0] for e in ev} == {"9000001", "9000005"}
    assert all(e.payload["axis"] == "human_factor" and e.payload["label"] == "Fatigue" for e in ev)
    assert all("carries the label Fatigue" in e.claim for e in ev)
    # Time Pressure is only a predicted label; with label_source="predicted" it is still cited on its axis
    tp = rt.search("x", k=10, label="Time Pressure", label_source="predicted", index=index, encoder=fake_encode)
    assert [e.acns for e in tp] == [["9000005"]] and tp[0].payload["axis"] == "human_factor"


def test_a_label_on_several_axes_is_cited_on_the_first_axis_in_order(index):
    ev = rt.search("x", k=1, label="Human Factors", index=index, encoder=fake_encode)
    assert ev[0].payload["axis"] == "contributing_factor"     # also on primary_problem, which comes later


def test_to_evidence_when_the_report_does_not_carry_the_label_leaves_axis_empty(index):
    hit = rt.search_reports("fatigue", k=1, index=index, encoder=fake_encode)[0]
    ev = rt.to_evidence(hit, label="Staffing")
    assert ev.payload["axis"] is None and ev.payload["label"] == "Staffing" and "retrieved for the label Staffing" in ev.claim


def test_hazard_filter_matches_category_and_tolerates_spelling(index):
    kw = dict(k=10, index=index, encoder=fake_encode)
    assert {h.acn for h in rt.search_reports("x", hazard="runway_ground_safety", **kw)} == {"9000002"}
    assert {h.acn for h in rt.search_reports("x", hazard="Runway Ground Safety", **kw)} == {"9000002"}
    assert {h.acn for h in rt.search_reports("x", hazard="runway-ground-safety", **kw)} == {"9000002"}
    assert rt.search_reports("x", hazard="wake_vortex", **kw) == []          # no report in that category
    assert rt.search_reports("x", hazard="runway_ground_safety", region="Southern", **kw) == []   # filters combine
    assert {h.acn for h in rt.search_reports("x", hazard="procedural_deviation", label="Fatigue", **kw)} == {"9000005"}


def test_enough_evidence_accepts_evidence_objects_as_compose_passes_them(index):
    ev = rt.search("fatigue long duty day altitude restriction", k=5, index=index, encoder=fake_encode)
    assert rt.enough_evidence(ev, min_hits=1, min_score=0.2) == (True, "")
    ok, reason = rt.enough_evidence(rt.search("zzzz qqqq xxxx", k=5, index=index, encoder=fake_encode), min_hits=1, min_score=0.2)
    assert not ok and "similarity" in reason
