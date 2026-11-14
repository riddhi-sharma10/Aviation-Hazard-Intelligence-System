"""Checks on the Phase 5 question set (configs/assistant_questions/dev.yaml and test.yaml, D-31).

The question files are data that other people tune against, so these tests pin their shape and the gold hints: every named
label exists, forecast questions use a real series and month, every refusal reason matches what the question asks, no ACN
from the locked eval set appears, and the TEST file has not changed since it was frozen (FROZEN.txt).
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from ahis.asrs import taxonomy
from ahis.graph.build import GRAPH_AXES

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "configs" / "assistant_questions"

TYPES = {"report", "link", "forecast", "other"}
EXPECTED = {"answer", "refuse"}
REASONS = {"no_evidence", "not_in_data", "unknown_label", "no_path", "dropped_region", "month_out_of_range",
           "future_month", "series_not_viable", "series_month_not_covered", "ranking_request", "out_of_scope"}

SIX_REGIONS = {"Eastern", "Great Lakes", "Northwest Mountain", "Southern", "Southwest", "Western-Pacific"}
FIRST_TEST_MONTH, LAST_TEST_MONTH = "2024-01", "2026-05"
# The 16 viable series of the main comparison (docs/results/phase3_forecast.md, D-19).
VIABLE_SERIES = {
    ("Eastern", "airspace_atc_conflict"), ("Eastern", "altitude_track_deviation"), ("Eastern", "procedural_deviation"),
    ("Great Lakes", "airspace_atc_conflict"), ("Great Lakes", "procedural_deviation"),
    ("Northwest Mountain", "airspace_atc_conflict"), ("Northwest Mountain", "altitude_track_deviation"),
    ("Northwest Mountain", "procedural_deviation"),
    ("Southern", "airspace_atc_conflict"), ("Southern", "procedural_deviation"),
    ("Southwest", "airspace_atc_conflict"), ("Southwest", "procedural_deviation"),
    ("Western-Pacific", "airspace_atc_conflict"), ("Western-Pacific", "altitude_track_deviation"),
    ("Western-Pacific", "procedural_deviation"), ("Western-Pacific", "runway_ground_safety"),
}
# Test months with no forecast row because the elevated flag is undefined (fewer than 12 months of history, or a trailing mean below 1).
UNCOVERED = {
    ("Great Lakes", "airspace_atc_conflict"): {"2024-01"},
    ("Northwest Mountain", "altitude_track_deviation"): {"2024-01", "2024-02"},
    ("Southwest", "airspace_atc_conflict"): {"2024-01", "2024-02", "2024-03", "2024-04"},
}
# Labels with no edge in the graph after the lift filter (D-28; checked on a graph built 2026-11-14).
ISOLATED = {("anomaly", "Deviation / Discrepancy - Procedural"), ("anomaly", "No Specific Anomaly Occurred"),
            ("anomaly", "Other"), ("contributing_factor", "Logbook Entry")}


def _load(name):
    return yaml.safe_load((QDIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sets():
    return {"dev": _load("dev"), "test": _load("test")}


@pytest.fixture(scope="module")
def all_questions(sets):
    return [q for s in sets.values() for q in s["questions"]]


@pytest.fixture(scope="module")
def tax():
    return taxonomy.load_taxonomy()


def _labels(tax):
    return {(a, lab) for a in tax["axes"] for lab in taxonomy.axis_labels(a, tax)}


def _month_ok(m):
    return bool(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", str(m)))


def test_sizes_and_split_names(sets):
    assert sets["dev"]["split"] == "dev" and sets["test"]["split"] == "test"
    assert len(sets["dev"]["questions"]) == 20 and len(sets["test"]["questions"]) == 30


def test_ids_and_texts_are_unique_and_match_the_split(sets, all_questions):
    for name, prefix in (("dev", "D"), ("test", "T")):
        for q in sets[name]["questions"]:
            assert re.fullmatch(prefix + r"\d{2}", q["id"]), q["id"]
    ids = [q["id"] for q in all_questions]
    texts = [re.sub(r"\W+", " ", q["question"].lower()).strip() for q in all_questions]
    assert len(ids) == len(set(ids)) and len(texts) == len(set(texts))   # no question is shared between dev and test


def test_every_field_is_valid(all_questions):
    for q in all_questions:
        assert q["type"] in TYPES and q["expected"] in EXPECTED, q["id"]
        assert isinstance(q["must_reframe"], bool) and isinstance(q["gold"], dict), q["id"]
        assert q["question"].strip().endswith(("?", ".")), q["id"]
        if q["expected"] == "answer":
            assert q["refuse_reason"] is None, q["id"]
        else:
            assert q["refuse_reason"] in REASONS, q["id"]
        if q["must_reframe"]:
            assert q["expected"] == "answer" and q["type"] == "link", q["id"]   # only a causal link question is reframed


def test_each_split_covers_every_type_and_both_expectations(sets):
    for name, s in sets.items():
        qs = s["questions"]
        assert {q["type"] for q in qs} == TYPES, name
        assert {q["expected"] for q in qs} == EXPECTED, name
        for t in ("report", "link", "forecast"):
            assert any(q["type"] == t and q["expected"] == "answer" for q in qs), (name, t)
            assert any(q["type"] == t and q["expected"] == "refuse" for q in qs), (name, t)
        assert any(q["must_reframe"] for q in qs), name
    # the same balance in both splits (about 60% answerable)
    for name, n_answer in (("dev", 12), ("test", 18)):
        assert sum(q["expected"] == "answer" for q in sets[name]["questions"]) == n_answer


def test_report_questions_name_real_labels_and_regions(all_questions, tax):
    known = _labels(tax)
    for q in all_questions:
        if q["type"] == "report" and q["expected"] == "answer":
            assert q["gold"]["labels"], q["id"]
            for lab in q["gold"]["labels"]:
                assert (lab["axis"], lab["label"]) in known, q["id"]
            if q["gold"].get("region"):
                assert q["gold"]["region"] in SIX_REGIONS, q["id"]
            if q["gold"].get("months"):
                lo, hi = q["gold"]["months"]
                assert _month_ok(lo) and _month_ok(hi) and lo <= hi, q["id"]


def test_link_questions_use_graph_labels_and_refusals_match_the_graph(all_questions, tax):
    known = _labels(tax)
    all_names = {taxonomy.normalize(lab) for _, lab in known} | {taxonomy.normalize(c) for c in taxonomy.hazard_category_names(tax)}
    for q in all_questions:
        if q["type"] != "link":
            continue
        g = q["gold"]
        if q["refuse_reason"] == "unknown_label":
            assert g["invalid_label"] is True
            for k in ("source_text", "target_text"):
                assert taxonomy.normalize(g[k]) not in all_names, (q["id"], g[k])    # really not a taxonomy label
            continue
        for end in ("source", "target"):
            node = (g[end]["axis"], g[end]["label"])
            assert node in known and node[0] in GRAPH_AXES, (q["id"], node)          # primary_problem is not in the graph
        src, tgt = (g["source"]["axis"], g["source"]["label"]), (g["target"]["axis"], g["target"]["label"])
        assert src != tgt, q["id"]
        if q["refuse_reason"] == "no_path":
            assert src in ISOLATED or tgt in ISOLATED, q["id"]
        else:
            assert q["expected"] == "answer"
            assert src not in ISOLATED and tgt not in ISOLATED, q["id"]


def test_forecast_questions_match_their_refusal_reason(all_questions):
    for q in all_questions:
        if q["type"] != "forecast":
            continue
        g, why = q["gold"], q["refuse_reason"]
        if why == "ranking_request":
            assert q["expected"] == "refuse" and g == {}, q["id"]
            continue
        region, cat, month = g["region"], g["category"], g["month"]
        assert _month_ok(month), q["id"]
        in_range = FIRST_TEST_MONTH <= month <= LAST_TEST_MONTH
        if q["expected"] == "answer":
            assert (region, cat) in VIABLE_SERIES and in_range, q["id"]
            assert month not in UNCOVERED.get((region, cat), set()), q["id"]      # a forecast row really exists
        elif why == "dropped_region":
            assert region not in SIX_REGIONS, q["id"]
        elif why == "month_out_of_range":
            assert (region, cat) in VIABLE_SERIES and month < FIRST_TEST_MONTH, q["id"]
        elif why == "future_month":
            assert (region, cat) in VIABLE_SERIES and month > LAST_TEST_MONTH, q["id"]
        elif why == "series_not_viable":
            assert region in SIX_REGIONS and (region, cat) not in VIABLE_SERIES and in_range, q["id"]
        elif why == "series_month_not_covered":
            assert (region, cat) in VIABLE_SERIES and month in UNCOVERED.get((region, cat), set()), q["id"]
        else:
            pytest.fail(f"{q['id']}: reason {why} is not valid for a forecast question")


def test_every_refusal_reason_is_used_at_least_once_across_the_sets(all_questions):
    used = {q["refuse_reason"] for q in all_questions if q["expected"] == "refuse"}
    assert used == REASONS


def test_no_question_names_an_eval_set_acn_or_any_report_number(all_questions):
    acns = set((ROOT / "configs" / "eval_sets" / "eval_acns.txt").read_text().split())
    for q in all_questions:
        assert not re.search(r"\d{6,}", q["question"]), q["id"]                 # no ACN-like number at all
        assert not any(a in q["question"] for a in acns), q["id"]


def test_the_test_file_has_not_changed_since_it_was_frozen(sets):
    frozen = dict(line.split(": ", 1) for line in (QDIR / "FROZEN.txt").read_text().splitlines() if ": " in line)
    canon = json.dumps(sets["test"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(canon.encode("utf-8")).hexdigest() == frozen["test_sha256"], (
        "test.yaml changed after it was frozen: write the reason in docs/decisions.md D-31, then update FROZEN.txt")
