"""Phase 1 reader tests. Tiny fake reports only - these check the code, not extraction quality."""

import numpy as np
import pandas as pd
import pytest

from ahis.eval import metrics
from ahis.reader import baselines, data, scoring

CFG = {"splits": {"train_end": "2022-12", "val_end": "2023-12"},
       "data": {"date_range": {"end": "2026-05"}},
       "extraction": {"dev_set_size": 3, "eval_set_size": 4, "random_seed": 42}}


def fake_reports():
    rows = []
    months = ["2021-05"] * 6 + ["2023-03"] * 6 + ["2024-02"] * 6 + ["2026-07"] * 2
    for i, m in enumerate(months):
        rows.append({"acn": str(1000 + i), "month": m, "narrative": f"SYNTHETIC narrative {i} fatigue",
                     "anomaly": ["Deviation - Altitude Excursion From Assigned Altitude"],
                     "contributing_factors": ["Human Factors"], "primary_problem": ["Human Factors"],
                     "human_factors": ["Fatigue"] if i % 2 else []})
    rows.append({**rows[0], "acn": "999", "narrative": "  "})          # empty narrative: unusable
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metrics

def test_bootstrap_prf_ci_point_matches_multilabel_prf():
    t = [{"a"}, {"a", "b"}, {"b"}, set()]
    p = [{"a"}, {"a"}, {"a", "b"}, {"b"}]
    ref = metrics.multilabel_prf(t, p, labels=["a", "b"])
    ci = metrics.bootstrap_prf_ci(t, p, ["a", "b"], n_boot=200)
    assert ci["micro_f1"] == pytest.approx(ref["micro"]["f1"])
    assert ci["macro_f1"] == pytest.approx(ref["macro_supported"]["f1"])
    assert ci["micro_ci"][0] <= ci["micro_f1"] <= ci["micro_ci"][1]


def test_bootstrap_prf_ci_perfect_predictions_have_zero_width():
    t = [{"a"}, {"b"}, {"a", "b"}]
    ci = metrics.bootstrap_prf_ci(t, t, ["a", "b", "never"], n_boot=100)
    assert ci["micro_ci"] == (1.0, 1.0) and ci["macro_ci"] == (1.0, 1.0)


def test_paired_bootstrap_prf_direction():
    t = [{"a"}] * 10
    d = metrics.paired_bootstrap_prf(t, t, [set()] * 10, ["a"], n_boot=100)
    assert d["micro"]["mean_diff"] == pytest.approx(1.0) and d["micro"]["p_two_sided"] == 0
    same = metrics.paired_bootstrap_prf(t, t, t, ["a"], n_boot=100)
    assert same["micro"]["mean_diff"] == 0 and same["micro"]["p_two_sided"] == 1.0


# ---------------------------------------------------------------- data / splits

def test_gold_labels_canonicalise_each_axis():
    g = data.gold_labels(fake_reports().iloc[1])
    assert g == {"anomaly": {"Deviation - Altitude"}, "contributing_factor": {"Human Factors"},
                 "primary_problem": {"Human Factors"}, "human_factor": {"Fatigue"}}


def test_split_frames_drop_unusable_and_partial_months():
    tr, va, te = data.split_frames(fake_reports(), CFG)
    assert "999" not in set(tr["acn"])                       # empty narrative
    assert (tr["month"] <= "2022-12").all() and va["month"].eq("2023-03").all()
    assert te["month"].eq("2024-02").all()                   # 2026-07 is past date_range.end


def test_sample_sets_come_from_the_right_split_and_are_deterministic():
    df = fake_reports()
    s1, s2 = data.sample_sets(df, CFG), data.sample_sets(df, CFG)
    assert s1 == s2
    months = df.set_index("acn")["month"]
    assert all(months[a] == "2023-03" for a in s1["dev"]) and len(s1["dev"]) == 3
    assert all(months[a] == "2024-02" for a in s1["eval"]) and len(s1["eval"]) == 4


def test_write_sets_refuses_to_overwrite(tmp_path):
    cfg = {**CFG, "extraction": {**CFG["extraction"], "sets_dir": str(tmp_path)}}
    data.write_sets({"eval": ["1", "2"]}, cfg)
    assert data.read_set("eval", cfg) == ["1", "2"]
    with pytest.raises(FileExistsError):
        data.write_sets({"eval": ["3"]}, cfg)


def test_frame_for_keeps_order_and_rejects_unknown_acns():
    df = fake_reports()
    assert list(data.frame_for(df, ["1003", "1001"])["acn"]) == ["1003", "1001"]
    with pytest.raises(KeyError):
        data.frame_for(df, ["nope"])


# ---------------------------------------------------------------- scoring

def test_prediction_file_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    scoring.write_predictions(p, "sys", ["1", "2"], [{"anomaly": {"Conflict"}}, {}])
    name, preds = scoring.read_predictions(p)
    assert name == "sys" and preds["1"]["anomaly"] == {"Conflict"} and preds["2"]["human_factor"] == set()


def test_records_to_predictions_applies_verification_threshold():
    rec = {"acn": "1", "factors": [
        {"axis": "human_factor", "label": "Fatigue", "evidence": "x", "verification": {"score": 0.9, "verdict": "supported"}},
        {"axis": "human_factor", "label": "Workload", "evidence": "y", "verification": {"score": 0.2, "verdict": "unsupported"}}]}
    assert scoring.records_to_predictions([rec])["1"]["human_factor"] == {"Fatigue", "Workload"}
    assert scoring.records_to_predictions([rec], min_score=0.5)["1"]["human_factor"] == {"Fatigue"}


def test_score_system_keeps_axes_separate_and_scores_coded_subset():
    # "Human Factors" is a label on two axes; predicting it on the wrong axis must not count.
    gold = {"1": {"anomaly": set(), "contributing_factor": {"Human Factors"}, "primary_problem": {"Aircraft"},
                  "human_factor": set()},
            "2": {"anomaly": set(), "contributing_factor": set(), "primary_problem": {"Aircraft"},
                  "human_factor": {"Fatigue"}}}
    pred = {"1": {"anomaly": set(), "contributing_factor": set(), "primary_problem": {"Human Factors"},
                  "human_factor": set()},
            "2": {"anomaly": set(), "contributing_factor": set(), "primary_problem": {"Aircraft"},
                  "human_factor": {"Fatigue"}}}
    r = scoring.score_system(gold, pred, ["1", "2"], n_boot=50)
    assert r["contributing_factor"]["micro"]["f1"] == 0.0
    assert r["primary_problem"]["micro"]["f1"] == pytest.approx(0.5)
    assert r["human_factor_coded"]["n"] == 1 and r["human_factor_coded"]["micro_f1"] == 1.0
    assert "### human_factor_coded" in scoring.markdown_table({"s": r})


# ---------------------------------------------------------------- baselines

def gold_rows(n=40):
    rng = np.random.default_rng(0)
    out, texts = [], []
    for i in range(n):
        weather = bool(i % 2)
        out.append({"anomaly": {"Inflight Event / Encounter"} if weather else {"Aircraft Equipment"},
                    "contributing_factor": {"Weather"} if weather else {"Aircraft"},
                    "primary_problem": {"Weather"} if weather else {"Aircraft"},
                    "human_factor": {"Fatigue"} if i % 3 == 0 else set()})
        noise = " ".join(rng.choice(["alpha", "bravo", "charlie", "delta"], size=5))
        texts.append(("SYNTHETIC severe thunderstorm turbulence " if weather else "SYNTHETIC hydraulic leak ") + noise)
    return texts, out


def test_prevalence_baseline_predicts_top_k():
    _, gold = gold_rows()
    pred = baselines.PrevalenceBaseline().fit(gold).predict(["x"])[0]
    assert len(pred["primary_problem"]) == 1 and len(pred["anomaly"]) == 1


def test_keyword_baseline_fires_and_falls_back():
    _, gold = gold_rows()
    m = baselines.KeywordBaseline().fit(gold)
    p = m.predict(["We hit severe turbulence and I was very tired after a long duty day."])[0]
    assert "Weather" in p["contributing_factor"] and "Fatigue" in p["human_factor"]
    assert p["primary_problem"] == {"Weather"}
    empty = m.predict(["SYNTHETIC nothing relevant"])[0]
    assert len(empty["anomaly"]) == 1 and len(empty["primary_problem"]) == 1 and empty["human_factor"] == set()


def test_tfidf_baseline_learns_a_separable_signal():
    texts, gold = gold_rows()
    labels = {ax: sorted({l for g in gold for l in g[ax]} | {"Unused"}) for ax in data.AXES}
    m = baselines.TfidfBaseline(max_features=500).fit(texts[:30], gold[:30], texts[30:], gold[30:], labels)
    preds = m.predict(texts[30:])
    acc = np.mean([p["primary_problem"] == g["primary_problem"] for p, g in zip(preds, gold[30:])])
    assert acc == 1.0
    assert all(len(p["anomaly"]) >= 1 for p in preds)
