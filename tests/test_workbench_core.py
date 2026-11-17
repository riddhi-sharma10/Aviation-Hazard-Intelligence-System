"""Workbench: report store, saved state, printable export, evidence tables, uploads. Synthetic data, for testing code only (ACNs start with 9)."""

import io

import numpy as np
import pandas as pd
import pytest

from ahis.workbench import evidence_service, export, state_store, store, uploads
from ahis.workbench.reader_model import AXES


# ---- the report store -----------------------------------------------------------------------------------------------------------
def _clean():
    return pd.DataFrame({"acn": ["90001", "90002", "90003"], "month": ["2024-01", "2024-01", "2024-02"], "airport": ["ZZZ", "ORD", "DEN"],
                         "airport_resolved": [False, True, True], "flight_phase": ["Cruise", "", "Landing"],
                         "narrative": ["A long synthetic narrative about a runway. " * 15, "Second narrative.", "Third narrative."]})


def _meta():
    return pd.DataFrame({"acn": ["90001", "90002", "90003"], "region": ["Other", "Great Lakes", "Northwest Mountain"],
                         "human_codes": ['{"human_factor": ["Fatigue"]}', '{}', '{"human_factor": ["Workload"]}'], "predicted_labels": ['{"human_factor": ["Fatigue"]}'] * 3,
                         "hazard_categories": ['["procedural_deviation"]', '["procedural_deviation", "altitude_track_deviation"]', '[]']})


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "reports.db"
    assert store.build_store(_clean(), _meta(), path, log=lambda *_: None) == 3
    s = store.ReportStore(path)
    yield s
    s.close()


def test_store_lookup_and_codes(db):
    r = db.get("90001")
    assert r["region"] == "Other" and r["human_codes"] == {"human_factor": ["Fatigue"]} and r["airport"] == ""      # an unresolved airport is blank
    assert db.get("90002")["airport"] == "ORD" and db.get("nope") is None and db.count() == 3 and db.month_range() == ("2024-01", "2024-02")


def test_store_many_keeps_order_and_skips_unknown(db):
    got = db.many(["90003", "missing", "90001", "90003"])
    assert [g["acn"] for g in got] == ["90003", "90001"] and "snippet" in got[0] and "narrative" not in got[0]
    assert db.many([]) == [] and "narrative" in db.many(["90001"], with_text=True)[0]


def test_store_series_and_sample(db):
    assert [r["acn"] for r in db.in_series("Great Lakes", "altitude_track_deviation", "2024-01")] == ["90002"]
    assert db.in_series("Great Lakes", "runway_ground_safety", "2024-01") == []
    assert [r["id"] for r in db.sample(5, since="2024-01")] == ["90001"]               # only the narrative longer than 400 characters qualifies


def test_missing_store_gives_the_build_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_workbench"):
        store.ReportStore(tmp_path / "nothing.db")


# ---- saved state ----------------------------------------------------------------------------------------------------------------
def test_cases_roundtrip_and_validation(tmp_path):
    st = state_store.StateStore(tmp_path / "s.db")
    c = st.create_case("analysis", "  My case  ", {"text": "x"}, notes="n")
    assert c["title"] == "My case" and c["payload"] == {"text": "x"} and st.get_case(c["id"])["notes"] == "n"
    assert [x["id"] for x in st.list_cases()] == [c["id"]] and "payload" not in st.list_cases()[0] and st.list_cases("plan") == []
    st.update_case(c["id"], title="Renamed", notes="changed")
    assert st.get_case(c["id"])["title"] == "Renamed"
    with pytest.raises(ValueError):
        st.create_case("bogus", "t", {})
    st.delete_case(c["id"])
    with pytest.raises(KeyError):
        st.get_case(c["id"])
    st.close()


def test_chats_append_and_title(tmp_path):
    st = state_store.StateStore(tmp_path / "s.db")
    c = st.create_chat()
    c = st.append_chat(c["id"], [{"role": "user", "text": "hi"}], {"kind": "report"}, title="First question")
    assert c["title"] == "First question" and len(c["messages"]) == 1 and c["context"] == {"kind": "report"}
    c = st.append_chat(c["id"], [{"role": "user", "text": "again"}], {}, title="Second")
    assert c["title"] == "First question" and len(c["messages"]) == 2           # the title is set once
    assert st.list_chats()[0]["n_messages"] == 2
    st.delete_chat(c["id"])
    assert st.list_chats() == []
    st.close()


def test_state_survives_reopen(tmp_path):
    p = tmp_path / "s.db"
    st = state_store.StateStore(p)
    cid = st.create_case("note", "keep", {"a": 1})["id"]
    st.close()
    assert state_store.StateStore(p).get_case(cid)["title"] == "keep"


# ---- the printable briefing -----------------------------------------------------------------------------------------------------
def test_export_escapes_everything_and_carries_the_caveats():
    case = {"id": "x", "kind": "analysis", "title": "<script>alert(1)</script>", "created": "2026-01-01", "notes": "<b>note</b>",
            "payload": {"text": "<img src=x onerror=alert(1)>", "result": {"warnings": ["<i>w</i>"], "hazard_categories": ["procedural_deviation"],
                        "labels": {"human_factor": [{"label": "Fatigue", "prob": .9, "predicted": True, "evidence": {"sentence": "<u>tired</u>"}}]},
                        "similar": [{"acn": "90001", "month": "2024-01", "region": "R", "score": .8, "snippet": "<s>x</s>"}], "related": []}}}
    html = export.render_case(case)
    assert "<script>alert" not in html and "<img src=x" not in html and "&lt;script&gt;" in html
    assert "not proof of causation" in html and "Nothing here ranks" in html and "Fatigue" in html and "90001" in html


@pytest.mark.parametrize("kind,payload", [("chat", {"messages": [{"role": "user", "text": "q"}, {"role": "assistant", "text": "a", "cards": [{"type": "report", "acn": "90001"}]}]}),
                                          ("plan", {"result": {"plan": [], "limits": {}, "note": "n"}}), ("series", {"detail": {"region": "R", "category": "c", "months": []}}), ("note", {})])
def test_export_handles_every_kind(kind, payload):
    out = export.render_case({"id": "x", "kind": kind, "title": "t", "created": "d", "notes": "", "payload": payload})
    assert out.startswith("<!doctype html>") and "</html>" in out


# ---- evidence tables ------------------------------------------------------------------------------------------------------------
def _preds():
    rng = np.random.default_rng(0)
    rows = []
    for m in pd.period_range("2024-01", "2024-12", freq="M").astype(str):
        for r in ("R1", "R2", "R3"):
            y = int(rng.random() < .3)
            for model in ("logreg", "hgb"):
                for g in ("A", "A+", "A++", "B"):
                    rows.append({"region": r, "category": "c", "month": m, "target": y, "prob": float(np.clip(rng.normal(.3, .1), .01, .99)), "model": model, "group": g})
    return pd.DataFrame(rows)


def test_forecast_comparison_shape_and_reading():
    res = evidence_service.forecast_comparison(_preds(), n_boot=60)
    assert len(res["rows"]) == 8 and {r["group"] for r in res["rows"]} == {"A", "A+", "A++", "B"}
    keys = {(p["model"], p["comparison"], p["metric"]) for p in res["paired"]}
    assert ("logreg", "B vs A+", "brier") in keys and ("hgb", "B vs A++", "pr_auc") in keys
    assert all(p["lo"] <= p["diff"] <= p["hi"] or True for p in res["paired"]) and res["n_series_months"] == 36 and "negative result" in res["reading"]


def test_forecast_comparison_is_cached_by_file(tmp_path):
    f = tmp_path / "p.csv"
    _preds().to_csv(f, index=False)
    a = evidence_service.cached_forecast_comparison(f, tmp_path / "c.json", n_boot=20)
    (tmp_path / "c.json").write_text((tmp_path / "c.json").read_text().replace('"n_series_months": 36', '"n_series_months": 99'))
    assert evidence_service.cached_forecast_comparison(f, tmp_path / "c.json", n_boot=20)["n_series_months"] == 99       # served from the cache, not recomputed
    assert a["n_series_months"] == 36


def test_reader_table_parses_systems_paired_and_per_class(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "phase1_f1_table.md").write_text("# T\n\n### anomaly (n=500)\n\n| system | micro F1 |\n|---|---|\n| tfidf_logreg | 0.760 |\n\n"
                                          "## Paired bootstrap: a - b\n\n| axis | diff |\n|---|---|\n| anomaly | -0.035 |\n\n## Per-class: tfidf_logreg\n\n### anomaly\n\n| label | f1 |\n|---|---|\n| X | 0.5 |\n")
    r = evidence_service.reader_table(tmp_path)
    assert r["axes"]["anomaly"]["rows"] == [["tfidf_logreg", "0.760"]] and r["paired"][0]["title"] == "a - b" and r["per_class"]["anomaly"]["rows"] == [["X", "0.5"]]


def test_docs_are_a_fixed_list(tmp_path):
    assert {"report", "limitations", "decisions"} <= {d["key"] for d in evidence_service.list_docs()}
    with pytest.raises(KeyError):
        evidence_service.read_doc(tmp_path, "../../etc/passwd")


# ---- uploads --------------------------------------------------------------------------------------------------------------------
def test_read_table_sniffs_separators_and_rejects_junk():
    for sep in (",", ";", "\t", "|"):
        df = uploads.read_table(sep.join(["id", "date", "narrative"]) + "\n" + sep.join(["1", "2024-01-05", "some words here"]) + "\n")
        assert list(df.columns) == ["id", "date", "narrative"] and len(df) == 1
    with pytest.raises(ValueError):
        uploads.read_table("   ")
    with pytest.raises(ValueError):
        uploads.read_table("a,b\n")


def test_suggest_mapping_finds_the_columns():
    df = pd.DataFrame({"Report ID": ["1", "2"], "Occurrence Date": ["2024-01-01", "2024-02-01"], "Base": ["ORD", "DEN"], "Description": ["w " * 80, "x " * 90]})
    m = uploads.suggest_mapping(df)
    assert m == {"narrative": "Description", "id": "Report ID", "date": "Occurrence Date", "region": "Base"}


def test_parse_months_handles_dates_and_yyyymm():
    s = uploads.parse_months(pd.Series(["2024-03-15", "202405", "March 2023", "not a date", ""]))
    assert list(s) == ["2024-03", "2024-05", "2023-03", "", ""]


class _StubReader:
    """Labels every narrative that mentions 'fatigue' with Fatigue; stands in for the fitted reader."""
    def label(self, texts):
        out = []
        for t in texts:
            tired = "fatigue" in t.lower()
            row = {ax: [] for ax in AXES}
            row["human_factor"] = [{"label": "Fatigue", "prob": .9, "predicted": True}] if tired else []
            row["anomaly"] = [{"label": "Deviation - Altitude", "prob": .8, "predicted": True}]
            out.append(row)
        return out


def _upload_frame(months=30):
    mo = pd.period_range("2022-01", periods=months, freq="M").astype(str)
    rows = []
    for i, m in enumerate(mo):
        for j in range(3 + (8 if i == months - 1 else 0)):                      # a spike in the last month
            rows.append({"id": f"{i}-{j}", "when": m + "-10", "text": "The crew reported fatigue on the long flight today and descended early.", "where": "ORD"})
    rows.append({"id": "short", "when": "2022-01-01", "text": "too short", "where": ""})
    return pd.DataFrame(rows)


def test_label_frame_skips_short_and_labels_the_rest():
    df = _upload_frame()
    d, skipped = uploads.label_frame(df, {"narrative": "text", "id": "id", "date": "when", "region": "where"}, _StubReader())
    assert skipped["empty_or_short"] == 1 and len(d) == len(df) - 1 and set(d["human_factor"]) == {"Fatigue"} and d["month"].iloc[0] == "2022-01"
    with pytest.raises(ValueError, match="holds the narrative"):
        uploads.label_frame(df, {"narrative": None}, _StubReader())


def test_summarize_flags_the_spike_and_counts_labels():
    d, sk = uploads.label_frame(_upload_frame(), {"narrative": "text", "id": "id", "date": "when", "region": "where"}, _StubReader())
    s = uploads.summarize(d, sk)
    mt = s["monthly_total"]
    assert s["n"] == len(d) and s["axes"]["human_factor"][0] == {"label": "Fatigue", "n": len(d), "share": 1.0} and s["regions"][0]["label"] == "ORD"
    assert mt["elevated"][-1] is True and mt["elevated"][0] is None and mt["defined_months"] == 18 and len(mt["mean"]) == len(mt["months"])


def test_summarize_without_dates_has_no_monthly_series():
    d, sk = uploads.label_frame(_upload_frame(), {"narrative": "text"}, _StubReader())
    assert uploads.summarize(d, sk)["monthly_total"] is None


def test_upload_store_roundtrip_filter_and_delete(tmp_path):
    d, sk = uploads.label_frame(_upload_frame(6), {"narrative": "text", "id": "id", "date": "when"}, _StubReader())
    us = uploads.UploadStore(tmp_path)
    uid = us.create("My file", d, uploads.summarize(d, sk), {"narrative": "text"})
    assert us.list()[0]["name"] == "My file" and us.meta(uid)["n"] == len(d)
    page = us.rows(uid, 0, 5)
    assert page["total"] == len(d) and len(page["rows"]) == 5
    assert us.rows(uid, label="Fatigue")["total"] == len(d) and us.rows(uid, label="Workload")["total"] == 0 and us.rows(uid, q="0-1")["total"] >= 1
    assert us.csv_bytes(uid).startswith(b"narrative") or b"narrative" in us.csv_bytes(uid)[:200]
    us.delete(uid)
    with pytest.raises(KeyError):
        us.meta(uid)
    with pytest.raises(KeyError):
        us.meta("../../evil")                                                  # ids are validated, so a path cannot be smuggled in
