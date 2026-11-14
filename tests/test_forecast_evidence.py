"""Tests for ahis.assistant.forecast_evidence (D-31). Hand-made tables are synthetic and only test the code; the last tests
use the real pinned files when they are on the machine and are skipped otherwise."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ahis.assistant import compose
from ahis.assistant import forecast_evidence as fe
from ahis.assistant.types import Evidence

ROOT = Path(__file__).resolve().parents[1]
MONTHS = [str(m) for m in pd.period_range("2024-01", "2024-12", freq="M")]


def _frame():
    """Two series. Eastern procedural_deviation has every month; Southwest airspace_atc_conflict starts in 2024-05."""
    rows = []
    for region, cat, months, p_log, p_hgb in (("Eastern", "procedural_deviation", MONTHS, 0.30, 0.20),
                                              ("Southwest", "airspace_atc_conflict", MONTHS[4:], 0.10, 0.40)):
        for i, m in enumerate(months):
            target = int(i % 4 == 0)
            for model, p in (("logreg", p_log), ("hgb", p_hgb)):
                rows.append({"region": region, "category": cat, "month": m, "target": target, "prob": p, "model": model, "group": "A+"})
                rows.append({"region": region, "category": cat, "month": m, "target": target, "prob": 0.99, "model": model, "group": "B"})
    return pd.DataFrame(rows)


BASE = {("Eastern", "procedural_deviation"): 0.18, ("Southwest", "airspace_atc_conflict"): 0.12}


@pytest.fixture()
def table():
    return fe.ForecastTable(_frame(), BASE, {"file": "synthetic"})


def test_lookup_returns_the_row_with_probabilities_outcome_base_rates_and_caveat(table):
    ev = table.lookup("Eastern", "procedural_deviation", "2024-05")
    assert isinstance(ev, Evidence) and ev.kind == "forecast" and ev.acns == [] and ev.score == 1.0
    p = ev.payload
    assert p["probabilities"] == {"logistic regression": 0.30, "gradient boosting": 0.20}
    assert p["probabilities_raw"] == {"logreg": 0.30, "hgb": 0.20}
    assert p["actual"] is True                                       # month index 4 -> target 1 in the hand-made data
    assert p["base_rate_series"] == 0.18
    assert p["base_rate_pooled"] == pytest.approx(table.pooled_test_base_rate)
    assert p["caveat"] == fe.CAVEAT and "weak" in p["caveat"]
    assert p["group"] == "A+"


def test_only_the_a_plus_control_is_shown_never_model_b(table):
    ev = table.lookup("Eastern", "procedural_deviation", "2024-02")
    assert all(v < 0.9 for v in ev.payload["probabilities"].values())          # B was planted at 0.99
    assert fe.SHOWN_GROUP == "A+"


def test_input_is_normalised(table):
    a = table.lookup("Eastern", "procedural_deviation", "2024-05")
    b = table.lookup("  eastern ", "Procedural Deviation", "2024-05")
    c = table.lookup("EASTERN", "procedural-deviation", " 2024-05 ")
    assert a.payload == b.payload == c.payload
    assert table.lookup("southwest", "airspace atc conflict", "2024-06") is not None


@pytest.mark.parametrize("region,cat,month,code", [
    ("Alaskan", "procedural_deviation", "2025-02", "dropped_region"),
    ("Other", "airspace_atc_conflict", "2025-03", "dropped_region"),
    ("New England", "procedural_deviation", "2025-03", "dropped_region"),
    ("Atlantis", "procedural_deviation", "2025-03", "dropped_region"),
    ("Eastern", "procedural_deviation", "2023-06", "month_out_of_range"),
    ("Eastern", "procedural_deviation", "2027-01", "future_month"),
    ("Eastern", "equipment_problem", "2024-06", "series_not_viable"),
    ("Eastern", "wake_vortex", "2024-06", "series_not_viable"),
    ("Southwest", "airspace_atc_conflict", "2024-03", "series_month_not_covered"),
    ("Eastern", "procedural_deviation", "March 2025", "unclear_forecast"),
])
def test_outside_the_forecast_returns_none_with_a_matching_reason(table, region, cat, month, code):
    assert table.lookup(region, cat, month) is None
    got, text = table.why_none(region, cat, month)
    assert got == code and text.strip()
    assert table.explain_none(region, cat, month) == text
    assert got in __import__("ahis.assistant.types", fromlist=["REFUSAL_REASONS"]).REFUSAL_REASONS


def test_why_none_is_empty_when_there_is_a_row(table):
    assert table.why_none("Eastern", "procedural_deviation", "2024-05") == ("", "")


def test_the_module_offers_no_way_to_rank_series():
    names = [n.lower() for n in dir(fe) if not n.startswith("_")]
    assert not [n for n in names if any(w in n for w in ("rank", "sort", "best", "worst", "strongest", "weakest", "top"))]
    assert not [n for n in dir(fe.ForecastTable) if any(w in n.lower() for w in ("rank", "sort", "best", "worst", "strongest", "weakest", "top"))]


def test_a_missing_model_or_base_rate_is_an_error_not_a_silent_gap():
    with pytest.raises(ValueError):
        fe.ForecastTable(_frame()[lambda d: d["model"] != "hgb"], BASE)
    with pytest.raises(ValueError):
        fe.ForecastTable(_frame(), {("Eastern", "procedural_deviation"): 0.18})
    with pytest.raises(ValueError):
        fe.ForecastTable(_frame()[lambda d: d["group"] != "A+"], BASE)


def test_series_base_rates_use_only_months_before_the_test_period():
    ds = pd.DataFrame({"region": ["E"] * 6, "category": ["c"] * 6,
                       "month": ["2023-10", "2023-11", "2023-12", "2024-01", "2024-02", "2024-03"], "target": [1, 0, 0, 1, 1, 1]})
    g = fe.series_base_rates_from_dataset(ds, "2024-01")
    assert len(g) == 1 and g.iloc[0]["base_rate"] == pytest.approx(1 / 3) and g.iloc[0]["months"] == 3


def test_the_evidence_works_with_the_answer_builder_and_shows_the_base_rate(table):
    import assistant_fixtures as fx
    q = "What was the forecast for procedural deviation reports in the Eastern region in May 2024?"
    prov = fx.fake_providers()
    prov["lookup"], prov["explain_none"] = table.lookup, table.explain_none
    ans = compose.answer(q, **prov)
    assert not ans.refused and ans.citations and ans.citations[0].kind == "forecast"
    assert "logistic regression 30%" in ans.text and "gradient boosting 20%" in ans.text
    assert "18%" in ans.text and "weak" in ans.text                     # series base rate and the caveat are both shown
    assert "strongest" not in ans.text.lower() and "causes" not in ans.text.lower()


def test_an_uncovered_month_is_refused_with_the_reason_from_explain_none(table):
    import assistant_fixtures as fx
    q = "What was the forecast for Southwest airspace conflict in March 2024?"
    prov = fx.fake_providers()
    prov["lookup"], prov["explain_none"] = table.lookup, table.explain_none
    ans = compose.answer(q, **prov)
    assert ans.refused and ans.reason == "series_month_not_covered" and "undefined" in ans.text


# ---- real pinned files (skipped when they are not on this machine) ---------------------------------------------------------

def _real(path):
    p = ROOT / path
    if not p.exists():
        pytest.skip(f"{path} is not on this machine")
    return p


def test_the_committed_base_rates_match_the_dataset_when_it_is_present():
    ds = pd.read_csv(_real("data/processed/forecast/dataset.csv"))
    cfg = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    ds = ds[~ds["region"].isin(cfg["predictor"]["exclude_regions"])]
    fresh = fe.series_base_rates_from_dataset(ds, "2024-01")
    saved = fe.load_base_rates(ROOT / "configs" / "forecast_base_rates.yaml")
    assert len(saved) == len(fresh) == 16
    for r in fresh.itertuples():
        assert saved[(r.region, r.category)] == pytest.approx(float(r.base_rate), abs=1e-4)


def test_the_real_table_has_every_backtest_row_and_the_pinned_hash():
    cfg = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))["assistant"]["evaluation"]
    path = _real(cfg["predictions_path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["predictions_sha256"]
    t = fe.ForecastTable(pd.read_csv(path), fe.load_base_rates(ROOT / cfg["base_rates_path"]))
    assert len(t.series) == 16
    assert sum(len(t.covered_months(r, c)) for r, c in t.series) == 457
    assert t.pooled_test_base_rate == pytest.approx(109 / 457)
    ev = t.lookup("Eastern", "procedural_deviation", "2025-03")
    assert ev is not None and 0 < min(ev.payload["probabilities"].values()) < 1


def test_every_forecast_question_gets_the_behaviour_its_tag_says():
    cfg = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))["assistant"]["evaluation"]
    path = _real(cfg["predictions_path"])
    t = fe.ForecastTable(pd.read_csv(path), fe.load_base_rates(ROOT / cfg["base_rates_path"]))
    n = 0
    for split in ("dev", "test"):
        qs = yaml.safe_load((ROOT / "configs" / "assistant_questions" / f"{split}.yaml").read_text(encoding="utf-8"))["questions"]
        for q in qs:
            g = q["gold"]
            if q["type"] != "forecast" or not g:
                continue
            n += 1
            ev = t.lookup(g["region"], g["category"], g["month"])
            if q["expected"] == "answer":
                assert ev is not None, q["id"]
            else:
                assert ev is None, q["id"]
                assert t.why_none(g["region"], g["category"], g["month"])[0] == q["refuse_reason"], q["id"]
    assert n == 16        # 10 answerable + 6 refusals that name a series (the 2 ranking questions name none)


# ---- completeness of Phase C: input edge cases, the file guard, and every claim in the text -------------------------------------

def test_a_missing_region_category_or_month_is_unclear_not_a_wrong_region(table):
    for args in ((None, "procedural_deviation", "2024-05"), ("Eastern", None, "2024-05"), ("Eastern", "procedural_deviation", None),
                 ("", "procedural_deviation", "2024-05"), ("Eastern", "  ", "2024-05")):
        assert table.lookup(*args) is None
        assert table.why_none(*args)[0] == "unclear_forecast", args


def test_month_formats_are_tolerated_but_not_guessed(table):
    a = table.lookup("Eastern", "procedural_deviation", "2024-05")
    assert table.lookup("Eastern", "procedural_deviation", "2024-5").payload == a.payload       # single-digit month
    assert table.lookup("Eastern", "procedural_deviation", pd.Period("2024-05", "M")).payload == a.payload
    for bad in ("2024-13", "2024-00", "May 2024", "2024", "05/2024"):
        assert table.lookup("Eastern", "procedural_deviation", bad) is None
        assert table.why_none("Eastern", "procedural_deviation", bad)[0] == "unclear_forecast", bad


def test_a_missing_predictions_file_gives_a_clear_message(monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "_cache", {})
    monkeypatch.setattr(fe, "_settings", lambda: {"predictions_path": str(tmp_path / "nope.csv"), "base_rates_path": "x"})
    monkeypatch.setattr(fe, "resolve", lambda p: Path(p))
    with pytest.raises(FileNotFoundError, match="do not regenerate|Do not regenerate"):
        fe.default_table()


def test_a_regenerated_predictions_file_triggers_a_warning(monkeypatch, tmp_path):
    f = tmp_path / "predictions.csv"
    _frame().to_csv(f, index=False)
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"series": [{"region": r, "category": c, "base_rate": b} for (r, c), b in BASE.items()]}), encoding="utf-8")
    monkeypatch.setattr(fe, "_cache", {})
    monkeypatch.setattr(fe, "resolve", lambda p: Path(p))
    monkeypatch.setattr(fe, "_settings", lambda: {"predictions_path": str(f), "predictions_sha256": "0" * 64, "base_rates_path": str(base)})
    with pytest.warns(UserWarning, match="does not match the pinned file"):
        t = fe.default_table()
    assert t.source["matches_pinned"] is False
    monkeypatch.setattr(fe, "_cache", {})
    monkeypatch.setattr(fe, "_settings", lambda: {"predictions_path": str(f), "predictions_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                                  "base_rates_path": str(base)})
    assert fe.default_table().source["matches_pinned"] is True


def _real_table():
    cfg = yaml.safe_load((ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))["assistant"]["evaluation"]
    path = _real(cfg["predictions_path"])
    preds = pd.read_csv(path)
    return fe.ForecastTable(preds, fe.load_base_rates(ROOT / cfg["base_rates_path"])), preds


def test_every_real_row_is_returned_exactly_and_model_b_is_never_shown():
    t, preds = _real_table()
    a = preds[preds["group"] == "A+"]
    b = preds[preds["group"] == "B"].set_index(["region", "category", "month", "model"])["prob"]
    n = 0
    for r in a.itertuples():
        ev = t.lookup(r.region, r.category, r.month)
        assert ev.payload["probabilities_raw"][r.model] == pytest.approx(r.prob, abs=1e-12)
        assert ev.payload["actual"] == bool(r.target)
        assert ev.payload["group"] == "A+"
        n += 1
    assert n == 914                                       # 457 rows x 2 models
    # the shown probability is the A+ one, not B's, for every row where the two differ
    differ = [(k, v) for k, v in b.items() if abs(v - a.set_index(["region", "category", "month", "model"])["prob"][k]) > 1e-9]
    assert differ
    for (region, cat, month, model), pb in differ[:50]:
        assert t.lookup(region, cat, month).payload["probabilities_raw"][model] != pb


def test_the_numbers_quoted_in_the_caveat_match_the_pinned_predictions():
    from sklearn.metrics import average_precision_score
    t, preds = _real_table()
    a = preds[preds["group"] == "A+"]
    pr = sorted(round(average_precision_score(g["target"], g["prob"]), 2) for _, g in a.groupby("model"))
    assert pr == [0.26, 0.29] and "0.26 and 0.29" in fe.CAVEAT
    assert round(t.pooled_test_base_rate, 2) == 0.24 and "against 0.24" in fe.CAVEAT


def test_real_series_base_rates_come_from_before_the_test_period_and_differ_from_the_test_rate():
    t, preds = _real_table()
    ev = t.lookup("Eastern", "procedural_deviation", "2025-03")
    series_test = preds[(preds.region == "Eastern") & (preds.category == "procedural_deviation") & (preds.group == "A+") & (preds.model == "hgb")]["target"].mean()
    assert ev.payload["base_rate_series"] != pytest.approx(series_test)         # it is not computed from test outcomes
    assert all(0 < v < 1 for v in (t._series_base[s] for s in t.series))


def test_the_assistant_gives_the_expected_answer_on_every_dev_forecast_question():
    _real("data/processed/graph/ahis_graph.json")
    dev = yaml.safe_load((ROOT / "configs" / "assistant_questions" / "dev.yaml").read_text(encoding="utf-8"))["questions"]
    t, _ = _real_table()
    import assistant_fixtures as fx
    prov = fx.fake_providers()
    prov["lookup"], prov["explain_none"] = t.lookup, t.explain_none
    n = 0
    for q in dev:                                          # DEV only: the test questions are never run through the assistant before the final scoring
        if q["type"] != "forecast":
            continue
        ans = compose.answer(q["question"], **prov)
        n += 1
        if q["expected"] == "answer":
            assert not ans.refused and ans.citations[0].kind == "forecast", q["id"]
            assert "base rate" in ans.text and "weak" in ans.text, q["id"]
        else:
            assert ans.refused and ans.reason == q["refuse_reason"], q["id"]
    assert n == 7                                          # D09-D12 answered; D16, D17, D18 refused
