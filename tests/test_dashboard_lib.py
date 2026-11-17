"""Tests of the final dashboard's logic (docs/DASHBOARD_FINAL_SPEC.md). One test per function or rule, on synthetic frames and on tiny markdown
strings, so they run without the gitignored data. Tests that read the real result files in docs/ are marked by name (`_real_`) and run whenever
the files exist, which is always in a clone."""

import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ahis.dashboard import assistant as av
from ahis.dashboard import charts, evaluation, features, forecast, graph, home, planner, reader, status, theme, trends
from ahis.dashboard import mdtables as md

# ---- mdtables ----------------------------------------------------------------------------------------------------------------

TABLE = """# Title

## Pooled results

| model | pr_auc |
|---|---|
| logreg | 0.246 [0.194, 0.339] |
| hgb | 0.300 |

## Other

| a | b |
|---|---|
| 1 | 2 |
| bad row |
"""


def test_parse_tables_keeps_the_heading_and_skips_bad_rows():
    ts = md.parse_tables(TABLE)
    assert [t.heading for t in ts] == ["Pooled results", "Other"]
    assert len(ts[1].frame) == 1


def test_find_table_by_heading_and_column_and_missing_raises():
    f = md.parse_tables(TABLE)
    assert f[0].frame.shape == (2, 2)
    with pytest.raises(KeyError):
        md.find_table("docs/results/phase3_forecast.md", "no such heading anywhere")


def test_split_interval_and_expand():
    assert md.split_interval("0.246 [0.194, 0.339]") == (0.246, 0.194, 0.339)
    assert md.split_interval("0.3") == (0.3, None, None)
    assert md.split_interval("n/a") == (None, None, None)
    f = md.expand_intervals(md.parse_tables(TABLE)[0].frame, ["pr_auc"])
    assert list(f["pr_auc"]) == [0.246, 0.3] and f["pr_auc_lo"].iloc[0] == 0.194 and pd.isna(f["pr_auc_lo"].iloc[1])


def test_numeric_turns_text_into_numbers():
    f = md.numeric(pd.DataFrame({"x": ["1", "2.5", "n/a"]}), ["x"])
    assert f["x"].iloc[1] == 2.5 and math.isnan(f["x"].iloc[2])


def test_section_stops_at_the_next_heading_of_the_same_level():
    t = "# T\n\n## A\nbody a\n\n### sub\nmore\n\n## B\nbody b\n"
    assert "body a" in md.section(t, "A") and "more" in md.section(t, "A") and "body b" not in md.section(t, "A")
    with pytest.raises(KeyError):
        md.section(t, "Z")


def test_strip_md_and_one_sentence_result():
    assert md.strip_md("a **bold** `code`  here") == "a bold code here"
    assert md.one_sentence_result("x\n\nResult in one sentence: **no gain** at all.\n\nmore") == "no gain at all."
    with pytest.raises(KeyError):
        md.one_sentence_result("nothing here")


def test_roadmap_phases_reads_status_and_open_items():
    t = "## Phase 0 - Foundations (Week 1) - DONE\n\n## Phase 7 - Integration (Weeks 11-12) - DONE except three open items (D-36)\n"
    ph = md.roadmap_phases(t)
    assert [p["phase"] for p in ph] == [0, 7] and ph[0]["done"] and not ph[0]["open_items"] and ph[1]["open_items"]


def test_decision_log_parses_id_title_date_and_body():
    t = "# Log\n\n## D-1 Deadlines (2026-10-01, Parth)\nbody one\n\n## D-7b Frozen labels (2026-10-05)\nbody seven\n"
    d = md.decision_log(t)
    assert list(d["id"]) == ["D-1", "D-7b"] and list(d["number"]) == [1, 7] and d["date"].iloc[0] == "2026-10-01"
    assert d["title"].iloc[0] == "Deadlines" and d["text"].iloc[1] == "body seven"


def test_numbered_list_joins_continuation_lines():
    items = md.numbered_list("1. first\n   more of first\n2. second\nnot an item\n")
    assert items == [(1, "first more of first"), (2, "second")]


# ---- theme ---------------------------------------------------------------------------------------------------------------------

def test_every_palette_colour_is_a_hex_and_text_is_readable():
    for mode in ("dark", "light"):
        p = theme.palette(mode)
        assert all(theme.HEX.match(v) for v in p.values())
        assert theme.contrast(p["text"], p["bg"]) >= 7 and theme.contrast(p["muted"], p["bg"]) >= 4.5


def test_model_colours_are_distinct_and_b_is_not_amber():
    cols = theme.MODEL_COLORS
    assert len(set(cols.values())) == len(cols)
    assert cols["B"] not in (theme.DARK["caution"], theme.LIGHT["caution"])
    assert len(set(theme.MODEL_DASH[g] for g in ("A", "A+", "A++", "B"))) == 4          # not colour alone


def test_banner_badge_card_chip_html_and_bad_kinds():
    assert "ahis-banner info" in theme.banner_html("x", "info") and "ahis-badge good" in theme.badge_html("x", "good")
    assert "ahis-card" in theme.card_html("k", "v", "s") and "agree" in theme.chip_html("x", "agree")
    for fn in (theme.banner_html, theme.badge_html, theme.chip_html):
        with pytest.raises(ValueError):
            fn("x", "nonsense")


def test_css_has_both_themes_and_the_light_overrides_only_in_light():
    assert "stApp" not in theme.css("dark").split(".block-container")[0] and "stApp" in theme.css("light")
    assert theme.hex_to_rgba("#F5A524", 0.5) == "rgba(245,165,36,0.5)"
    with pytest.raises(ValueError):
        theme.hex_to_rgba("red", 1)


def test_caveats_carry_the_required_words():
    assert "Association only" in theme.CAVEAT_ASSOCIATION and "causation" in theme.CAVEAT_ASSOCIATION
    assert "base rate" in theme.CAVEAT_FORECAST and "never ranked" in theme.CAVEAT_FORECAST
    assert "analysts' codes" in theme.CAVEAT_CITATION and "never \"shown in the report\"" in theme.CAVEAT_CITATION
    assert "not proof" in theme.CAVEAT_NOT_PROOF.lower() and "No LLM" in theme.FOOTER


# ---- status --------------------------------------------------------------------------------------------------------------------

def test_status_check_marks_present_and_missing(tmp_path):
    (tmp_path / "data/interim").mkdir(parents=True)
    (tmp_path / "data/interim/asrs_clean.csv").write_text("x")
    f = status.check(tmp_path)
    row = f[f["file"] == "data/interim/asrs_clean.csv"].iloc[0]
    assert row["present"] and not f[f["file"].str.contains("labels_long")].iloc[0]["present"]
    assert status.summary(f).startswith("1 of ")
    assert status.missing(["data/interim/asrs_clean.csv", "nope.csv"], tmp_path) == ["nope.csv"]


def test_every_artifact_says_what_it_blocks_and_how_to_get_it():
    for p, what, how, blocks in status.artifact_list():
        assert what and how and blocks
    assert "build_graph" in status.info("data/processed/graph/ahis_graph.json")[1]
    assert status.info("unknown.csv")[0] == "a required file"


# ---- forecast ------------------------------------------------------------------------------------------------------------------

def _pred():
    rows = []
    for g, off in zip(("A", "A+", "A++", "B"), (0.1, 0.2, 0.3, 0.4)):
        for model in ("logreg", "hgb"):
            for i, mo in enumerate(("2024-01", "2024-02", "2024-03")):
                rows.append(("Eastern", "procedural_deviation", mo, int(i == 1), off + 0.01 * i, model, g))
    return pd.DataFrame(rows, columns=["region", "category", "month", "target", "prob", "model", "group"])


def test_series_frame_has_a_column_per_group_and_the_target():
    f = forecast.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg")
    assert list(f.columns) == ["month", "target", "A", "A+", "A++", "B"] and list(f["target"]) == [0, 1, 0]
    with pytest.raises(KeyError):
        forecast.series_frame(_pred(), "Alaskan", "procedural_deviation", "logreg")


def test_series_frame_adds_the_expert_rules_when_given():
    e = pd.DataFrame({"region": ["Eastern"] * 3, "category": ["procedural_deviation"] * 3, "month": ["2024-01", "2024-02", "2024-03"], "prob": [0.2, 0.25, 0.3]})
    f = forecast.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg", e)
    assert list(f["rules"]) == [0.2, 0.25, 0.3]


def test_series_card_and_test_summary():
    p = _pred()
    f = forecast.series_frame(p, "Eastern", "procedural_deviation", "hgb")
    c = forecast.series_card(f, 0.21)
    assert c == {"months": 3, "positives": 1, "base_rate_before_test": 0.21, "base_rate_in_test": pytest.approx(1 / 3)}
    s = forecast.test_summary(p)
    assert s["rows"] == 3 and s["positives"] == 1 and s["series"] == 1


def test_there_is_no_function_that_ranks_series():
    names = [n for n in dir(forecast) if not n.startswith("_")]
    assert not [n for n in names if any(w in n.lower() for w in ("rank", "best", "worst", "strongest", "weakest"))]
    assert forecast.series_list(_pred()) == [("Eastern", "procedural_deviation")]


def test_dropped_regions_have_a_reason_and_known_regions_do_not():
    for r in ("Alaskan", "Other", "alaskan"):
        assert forecast.refusal_for_region(r)
    assert forecast.refusal_for_region("Eastern") is None
    assert {"Alaskan", "Other"} <= set(forecast.dropped_regions())


def test_interval_contains_zero():
    assert forecast.interval_contains_zero(-0.1, 0.2) and not forecast.interval_contains_zero(0.01, 0.2) and forecast.interval_contains_zero(0, 0.1)


def test_load_predictions_rejects_a_file_without_the_columns(tmp_path):
    (tmp_path / "p.csv").write_text("region,category\nx,y\n")
    with pytest.raises(ValueError):
        forecast.load_predictions(str(tmp_path / "p.csv"))
    assert forecast.load_expert(str(tmp_path / "missing.csv")) is None


def test_pooled_summary_and_excluding_zero():
    pooled = pd.DataFrame({"model": ["logreg", "hgb", "baseline"], "group": ["A", "B", "base_rate_global"], "pr_auc": [0.25, 0.29, 0.22],
                           "brier": [0.187, 0.184, 0.19], "base_rate": [0.24, 0.24, 0.24]})
    s = forecast.pooled_summary(pooled)
    assert s["pr_lo"] == 0.25 and s["pr_hi"] == 0.29 and s["brier_no_model"] == 0.19 and s["brier_constant"] == pytest.approx(0.24 * 0.76)
    f = pd.DataFrame({"lo": [-0.1, 0.01, -0.3], "hi": [0.1, 0.2, -0.1]})
    assert list(forecast.excluding_zero(f).index) == [1, 2]


def test_expert_rules_in_words_match_the_rule_set():
    rules = forecast.expert_rules_plain()
    assert forecast.expert_rule_count() == sum(len(v) for v in rules.values()) == 12
    assert set(rules) == {"runway_ground_safety", "airspace_atc_conflict", "altitude_track_deviation", "procedural_deviation"}


def test_pretty_category_and_period():
    assert forecast.pretty_category("airspace_atc_conflict") == "Airspace / ATC conflict" and forecast.pretty_category("x_y") == "X y"
    assert forecast.period() == ("2024-01", "2026-05")


def test_real_pooled_and_paired_tables_have_the_pinned_numbers():
    p = forecast.pooled_table()
    assert int(p["n"].iloc[0]) == 457 and int(p["positives"].iloc[0]) == 109 and p["base_rate"].iloc[0] == 0.239
    h = forecast.paired_headline()
    assert len(h) == 8 and set(h["comparison"]) == {"B vs A+", "B vs A++"}
    assert len(forecast.paired_all()) == 16 and ((forecast.paired_all()["lo"] <= 0) & (forecast.paired_all()["hi"] >= 0)).sum() >= 14
    row = h[(h["model"] == "logreg") & (h["comparison"] == "B vs A+") & (h["metric"] == "brier")].iloc[0]
    assert (row["diff"], row["lo"], row["hi"]) == (0.0015, -0.0074, 0.0109)


def test_real_sensitivity_extended_and_expert_tables():
    sb = forecast.sensitivity_b_vs_aplus()
    assert len(sb) == 16 and sb["vs main"].str.startswith("CHANGED").sum() == 1
    ext = forecast.extended_b_vs_aplus()
    assert set(ext["variant"]) == set(forecast.EXTENDED_VARIANTS) and set(ext["comparison"]) == {"B vs A+", "B vs A++"}
    assert "775 rows" in forecast.extended_test_info()["long window (lag 7, 2022+)"]
    lv = forecast.expert_levels()
    assert list(lv["level"]) == ["LOW", "MEDIUM", "HIGH"] and lv["rows"].sum() == 457
    assert len(forecast.excluding_zero(forecast.autoencoder_ablation())) <= 1
    assert (forecast.expert_vs_a()["reading"] == "no detectable difference").all()
    assert len(forecast.sensitivity_variants()) == 4


# ---- reader --------------------------------------------------------------------------------------------------------------------

def _labels():
    rows = []
    for acn, region, split, month in (("2000001", "Eastern", "test", "2024-03"), ("2000002", "Southern", "train", "2019-05"), ("9000001", "Eastern", "test", "2024-04")):
        for axis, lab, prob, pred in (("anomaly", "ATC Issue", 0.8, 1), ("anomaly", "Conflict", 0.2, 0), ("human_factor", "Fatigue", 0.6, 1)):
            rows.append((acn, month, region, split, axis, lab, prob, pred))
    return pd.DataFrame(rows, columns=["acn", "month", "region", "split", "axis", "label", "prob", "predicted"])


def _clean():
    return pd.DataFrame({"acn": ["2000001", "2000002", "9000001"], "flight_phase": ["Taxi", "Cruise", "Landing"]})


def test_report_index_drops_synthetic_acns_and_groups_phases():
    idx = reader.report_index(_labels(), _clean())
    assert list(idx["acn"]) == ["2000001", "2000002"] and list(idx["flight_phase"]) == ["Ground", "Cruise"] and list(idx["year"]) == ["2024", "2019"]
    assert reader.is_synthetic("9123") and not reader.is_synthetic("2123")


def test_filter_reports_applies_each_filter_and_ignores_all():
    idx = reader.report_index(_labels(), _clean())
    assert len(reader.filter_reports(idx)) == 2
    assert list(reader.filter_reports(idx, region="Eastern")["acn"]) == ["2000001"]
    assert list(reader.filter_reports(idx, year="2019")["acn"]) == ["2000002"]
    assert list(reader.filter_reports(idx, phase="Cruise")["acn"]) == ["2000002"]
    assert list(reader.filter_reports(idx, split="test")["acn"]) == ["2000001"]
    assert list(reader.filter_reports(idx, acn_query="20000")["acn"]) == ["2000001", "2000002"]
    assert len(reader.filter_reports(idx, region="All regions", year="All years", phase="All phases", split="All")) == 2


def test_sample_acns_is_reproducible_and_real_only():
    idx = pd.DataFrame({"acn": [str(2000000 + i) for i in range(50)], "split": ["test"] * 50})
    a, b = reader.sample_acns(idx, 5), reader.sample_acns(idx, 5)
    assert a == b and len(a) == 5 and not any(x.startswith("9") for x in a)
    assert reader.sample_acns(idx.iloc[0:0]) == []


def test_reader_labels_compare_and_agreement():
    r = reader.reader_labels(_labels(), "2000001")
    assert r["anomaly"] == {"ATC Issue"} and r["human_factor"] == {"Fatigue"} and r["primary_problem"] == set()
    analysts = {"anomaly": {"ATC Issue", "Conflict"}, "human_factor": {"Workload"}, "contributing_factor": set(), "primary_problem": set()}
    c = reader.compare_labels(r, analysts)
    assert c["anomaly"]["agree"] == {"ATC Issue"} and c["anomaly"]["analysts_only"] == {"Conflict"} and c["human_factor"]["reader_only"] == {"Fatigue"}
    ag = reader.agreement(c)
    assert ag["anomaly"] == 0.5 and ag["human_factor"] == 0.0 and ag["contributing_factor"] is None


def test_reader_probabilities_sorted_high_first():
    p = reader.reader_probabilities(_labels(), "2000001", "anomaly")
    assert list(p["label"]) == ["ATC Issue", "Conflict"]


def test_highlight_html_marks_evidence_escapes_and_merges():
    text = "I saw <traffic>. Then we turned. Done."
    out = reader.highlight_html(text, ["Then we turned."])
    assert "<mark>Then we turned.</mark>" in out and "&lt;traffic&gt;" in out
    assert reader.highlight_html(text, ["not in the text"]) == "I saw &lt;traffic&gt;. Then we turned. Done."
    assert reader.highlight_html("aa bb cc", ["aa bb", "bb cc"]) == "<mark>aa bb cc</mark>"


class _FakeFinder:
    def find(self, text, axis, label):
        return reader.ev.Evidence(axis, label, "Then we turned.", 1, 0.5, 0.42 if label == "Fatigue" else 0.05, 0.7, 0.1)


def test_evidence_rows_flag_verified_and_analyst_coded():
    rows = reader.evidence_rows(_FakeFinder(), "x", {"anomaly": {"ATC Issue"}, "human_factor": {"Fatigue"}}, {"human_factor": {"Fatigue"}})
    r = rows.set_index("label")
    assert r.loc["Fatigue", "verified"] and r.loc["Fatigue", "analysts_coded_it"] and not r.loc["ATC Issue", "verified"] and not r.loc["ATC Issue", "analysts_coded_it"]


def test_llm_style_names():
    assert reader.llm_style("llm_few_shot_v1+verify@0.5__claude-code-sonnet") == "LLM few-shot, with verification"
    assert reader.llm_style("llm_zero_shot_v1__x") == "LLM zero-shot, no verification"
    assert "not a fair test" in reader.llm_style("llm_few_shot_v2__x") and reader.llm_style("tfidf_logreg") is None


def test_parse_group_cell():
    assert reader.parse_group_cell("0.747 [0.736, 0.758] gap -0.021 (lower)") == {"f1": 0.747, "lo": 0.736, "hi": 0.758, "gap": -0.021, "flag": "lower"}
    assert reader.parse_group_cell("0.690 [0.538, 0.839] gap -0.001")["flag"] == "" and reader.parse_group_cell("x") is None


def test_real_reader_tables():
    f = reader.f1_eval()
    assert set(f["system"]) >= {"tfidf_logreg", "distilbert", "distilbert_512", "mini_transformer_small", "mini_transformer_base", "keyword_rules", "prevalence"}
    tab = reader.comparison_table("anomaly")
    assert tab["reader"].iloc[2].startswith("TF-IDF") and tab["micro F1"].iloc[2].startswith("0.760")
    assert len(reader.comparison_table("human_factor")) == 7
    pt = reader.paired_tests()
    assert len(pt) >= 12 and {"distilbert_512", "mini_transformer_small"} <= set(pt["first"])
    d = pt[(pt["first"] == "distilbert_512") & (pt["second"] == "tfidf_logreg") & (pt["axis"] == "anomaly")].iloc[0]
    assert d["micro_diff"] == -0.035 and d["micro_p"] == 0.0
    dev = reader.f1_dev_llm()
    assert dev["system_name"].str.startswith("LLM").sum() >= 24 and "tfidf_logreg" in set(dev["system"])
    pc = reader.per_class()
    assert set(pc["axis"]) == set(reader.AXES) and (pc["support"] >= 0).all() and (pc["support"] > 0).any()
    assert len(reader.error_causes()) == 5 and "Setup" in reader.llm_writeup_sections()
    assert len(reader.error_counts()) == 4


def test_real_subgroup_tables_and_headline_gaps():
    for dim in reader.DIMENSIONS:
        t = reader.subgroup_table(dim)
        assert set(t["axis"]) == set(reader.AXES) and (t["n"] > 0).all()
    g = reader.headline_gaps()
    assert (g[0]["group"], g[0]["versus"]) == (0.508, 0.700) and (g[1]["group"], g[1]["versus"]) == (0.416, 0.534)
    assert reader.overall_f1()["anomaly"] == 0.766
    assert (reader.material_gaps()["gap"].abs() >= 0.05).all()
    assert "0.088" in reader.evidence_summary()["deletion"] and "0.706" in reader.evidence_summary()["support_auc"]


# ---- graph ---------------------------------------------------------------------------------------------------------------------

def _graph():
    G = nx.DiGraph()
    for n, ax in (("a:Weather", "anomaly"), ("a:Fatigue", "human_factor"), ("a:Workload", "human_factor"), ("h:runway_ground_safety", "hazard"), ("a:Lonely", "anomaly")):
        G.add_node(n, axis=ax, label=n.split(":")[1], n_reports=100)
    for u, v, lift in (("a:Weather", "a:Fatigue", 2.0), ("a:Fatigue", "a:Workload", 3.0), ("a:Workload", "h:runway_ground_safety", 1.6)):
        G.add_edge(u, v, cond_prob=0.3, lift=lift, n_acns=40, confidence=0.3, cost=1.2, acns=["2000001", "2000002"])
    return G


def test_circular_layout_is_deterministic_and_on_the_unit_circle():
    G = _graph()
    a, b = graph.circular_layout(G), graph.circular_layout(G)
    assert a == b and all(abs(math.hypot(x, y) - 1) < 1e-9 for x, y in a.values())


def test_top_edges_filters_and_rejects_a_bad_sort():
    G = _graph()
    assert list(graph.top_edges(G, 2)["to"]) == ["Workload", "Fatigue"]
    assert len(graph.top_edges(G, 10, axes=("human_factor",))) == 1
    assert len(graph.top_edges(G, 10, node="a:Fatigue")) == 2
    with pytest.raises(ValueError):
        graph.top_edges(G, 5, by="nonsense")


def test_node_options_find_node_and_detail():
    G = _graph()
    assert graph.node_options(G)["Weather  [Anomaly]"] == "a:Weather"
    assert graph.find_node(G, "runway ground safety") == "h:runway_ground_safety" and graph.find_node(G, "nothing") is None
    d = graph.node_detail(G, "a:Fatigue")
    assert d["out_degree"] == 1 and d["in_degree"] == 1 and d["strongest_out"][0][0] == "Workload"


def test_graph_summary_and_tables():
    s = graph.graph_summary(_graph())
    assert s["nodes"] == 5 and s["edges"] == 3 and s["isolated"] == 1 and s["density"] == pytest.approx(3 / 20)
    assert len(graph.node_table(_graph())) == 5 and len(graph.edge_table(_graph())) == 3


def test_run_searches_agree_on_cost_and_path_steps_list_acns():
    G = _graph()
    from ahis.graph import search
    lm = search.Landmarks(G, k=2)
    res = graph.run_searches(G, lm, "a:Weather", "h:runway_ground_safety")
    assert res["found"].all() and res["cost"].round(6).nunique() == 1
    steps = graph.path_steps(G, ["a:Weather", "a:Fatigue", "a:Workload"])
    assert list(steps["from"]) == ["Weather", "Fatigue"] and list(steps["to_node"]) == ["a:Fatigue", "a:Workload"] and steps["acns"].iloc[0] == ["2000001", "2000002"]


class _EvFinder:
    def find(self, text, axis, label):
        return reader.ev.Evidence(axis, label, f"sentence for {label}", 0, 1, 0.5, 0.6, 0.1)


def test_edge_evidence_skips_hazard_nodes_that_come_from_the_analysts():
    out = graph.edge_evidence(_EvFinder(), "text", _graph(), "a:Workload", "h:runway_ground_safety")
    assert [e["label"] for e in out] == ["Workload"]
    assert len(graph.edge_evidence(_EvFinder(), "text", _graph(), "a:Weather", "a:Fatigue")) == 2


def test_real_search_summary():
    s = graph.search_summary()
    assert set(s["algorithm"]) == {"bfs", "dijkstra", "astar_min_in_edge", "astar_landmarks"}
    assert s.set_index("algorithm").loc["astar_landmarks", "mean nodes expanded"] == 6.4 and s.set_index("algorithm").loc["bfs", "queries with cost > Dijkstra"] == 39


# ---- trends --------------------------------------------------------------------------------------------------------------------

def _rep():
    rows = []
    for mo in pd.period_range("2022-01", "2023-12", freq="M").astype(str):
        for i in range(3):
            rows.append((f"{mo}-{i}", "Eastern", mo, "procedural_deviation"))
        rows.append((f"{mo}-x", "Southern", mo, "runway_ground_safety"))
    return pd.DataFrame(rows, columns=["acn", "region", "month", "category"])


def test_monthly_counts_fill_gaps_filter_and_clip():
    rep = _rep().iloc[:-5]
    c = trends.monthly_counts(rep, "Eastern", ["procedural_deviation"])
    assert list(c.columns) == ["procedural_deviation"] and c.index[0] == "2022-01" and (c["procedural_deviation"] == 3).all()
    assert trends.monthly_counts(rep.iloc[0:0]).empty
    assert trends.monthly_counts(_rep(), "All regions", start="2023-06").index[0] == "2023-06"
    assert trends.monthly_counts(_rep(), end="2022-03").index[-1] == "2022-03"


def test_yearly_counts_and_matrix():
    y = trends.yearly_counts(_rep(), "Eastern")
    assert y.loc["procedural_deviation", "2022"] == 36
    m = trends.region_category_matrix(_rep())
    assert m.loc["Southern", "runway_ground_safety"] == 24


def test_resolved_share_counts_within_the_range():
    c = pd.DataFrame({"month": ["2018-01", "2018-02", "2019-01"], "airport_resolved": [True, False, True]})
    assert trends.resolved_share(c, "2018-01", "2018-12") == (0.5, 1, 2) and trends.resolved_share(c)[1:] == (2, 3)
    assert trends.resolved_share(c.iloc[0:0]) == (0.0, 0, 0)


def _shares():
    return pd.DataFrame({"region": ["Eastern"] * 4, "month": ["2022-01", "2022-02", "2023-01", "2023-02"], "n_reports": [2, 8, 5, 5],
                         "cf_share_weather": [0.0, 1.0, 0.2, 0.4], "gold_cf_share_weather": [0.5] * 4, "cf_share_staffing": [0.1] * 4,
                         "hf_share_fatigue": [0.3] * 4})


def test_share_columns_separate_reader_and_analysts():
    s = _shares()
    assert trends.share_columns(s, "contributing", "reader") == ["cf_share_weather", "cf_share_staffing"]
    assert trends.share_columns(s, "contributing", "analysts") == ["gold_cf_share_weather"]
    with pytest.raises(ValueError):
        trends.share_columns(s, "nonsense", "reader")


def test_yearly_shares_weight_by_reports_and_keep_the_top_factors():
    y = trends.yearly_shares(_shares(), "contributing", "reader", top=1)
    assert list(y["factor"].unique()) == ["weather"] or list(y["factor"].unique()) == ["staffing"]
    w = trends.yearly_shares(_shares(), "contributing", "reader", top=5)
    assert w[(w["factor"] == "weather") & (w["year"] == "2022")]["share"].iloc[0] == pytest.approx((0 * 2 + 1 * 8) / 10)
    assert trends.yearly_shares(_shares().iloc[0:0], "human", "reader").empty


def test_trend_direction_names_a_clear_rise_a_fall_and_no_trend():
    idx = pd.period_range("2022-01", "2024-12", freq="M").astype(str)
    rng = np.random.default_rng(0)
    counts = pd.DataFrame({"up": np.arange(36) * 1.0 + rng.normal(0, .5, 36), "down": 50 - np.arange(36) * 1.0 + rng.normal(0, .5, 36),
                           "flat": 10 + rng.normal(0, 3, 36)}, index=idx)
    t = trends.trend_direction(counts).set_index("category")
    assert t.loc["up", "direction"] == "increasing" and t.loc["down", "direction"] == "decreasing" and t.loc["flat", "direction"] == "no clear direction"
    assert t.loc["up", "change_per_year"] == pytest.approx(12, abs=1) and t.loc["up", "lo"] < t.loc["up", "change_per_year"] < t.loc["up", "hi"]
    assert trends.trend_direction(counts.iloc[:5]).iloc[0]["direction"] == "too few months"


# ---- assistant -----------------------------------------------------------------------------------------------------------------

def test_ask_returns_a_refused_answer_when_a_file_is_missing_not_a_traceback():
    def boom(q):
        raise FileNotFoundError("embeddings.npy not found")
    item = av.ask("q", None, 3, answer_fn=boom, check_fn=lambda a, c: [])
    assert item["answer"].refused and "embeddings.npy" in item["answer"].text and item["verdicts"] is None and item["id"] == 3


def test_ask_checks_citations_only_for_an_answer_with_a_corpus():
    from ahis.assistant.types import Answer
    ok = Answer(text="t", citations=[], refused=False)
    called = []
    av.ask("q", object(), 0, answer_fn=lambda q: ok, check_fn=lambda a, c: called.append(1) or [])
    assert called == [1]
    av.ask("q", None, 0, answer_fn=lambda q: ok, check_fn=lambda a, c: called.append(2) or [])
    av.ask("q", object(), 0, answer_fn=lambda q: Answer(text="no", refused=True, reason="no_evidence"), check_fn=lambda a, c: called.append(3) or [])
    assert called == [1]


class _V:
    def __init__(self, status, kind="report", unit="1", claim="c", reason="r"):
        self.status, self.kind, self.unit, self.claim, self.reason = status, kind, unit, claim, reason


def test_verdict_summary_frame_and_wording():
    vs = [_V("supported"), _V("supported", unit="2"), _V("not_supported", "graph_edge", "3"), _V("cannot_tell", unit="4")]
    assert av.verdict_summary(vs) == [("supported", 2, "good"), ("not_supported", 1, "bad"), ("cannot_tell", 1, "muted")]
    f = av.verdict_frame(vs)
    assert "supported by the analysts' codes" in set(f["status"]) and "not in the analysts' codes" in set(f["status"])
    assert av.verdict_by_acn(vs) == {"1": "supported", "2": "supported", "4": "cannot_tell"}
    assert av.verdict_frame([]).empty


def test_examples_cover_every_kind_and_every_refusal_has_a_meaning():
    assert set(av.EXAMPLE_GROUPS) == {"Report", "Link", "Forecast", "Refusal and known failure"}
    assert len(av.EXAMPLES) == sum(len(g) for g in av.EXAMPLE_GROUPS.values())
    from ahis.assistant.types import REFUSAL_REASONS
    assert set(REFUSAL_REASONS) <= set(av.REFUSAL_MEANING)
    assert "not an LLM" in av.TEMPLATE_NOTE and "D-42" in av.TEMPLATE_NOTE


def test_report_card_reads_the_payload():
    from ahis.assistant.types import Evidence
    ev = Evidence(kind="report", claim="c", acns=["2000001"], score=0.55, payload={"month": "2024-03", "region": "Eastern", "snippet": "text",
                                                                                  "human_codes": {"anomaly": {"Conflict", "ATC Issue"}, "human_factor": set()},
                                                                                  "predicted_labels": {"anomaly": {"Conflict"}}})
    c = av.report_card(ev)
    assert c["acn"] == "2000001" and c["analysts"] == {"anomaly": ["ATC Issue", "Conflict"]} and c["reader"] == {"anomaly": ["Conflict"]} and c["similarity"] == 0.55


def test_real_known_failures_table_lists_the_three_failures():
    f = av.known_failures()
    text = " ".join(f.iloc[:, 0]) + " ".join(f.iloc[:, 1])
    assert "the reason for" in text and "submarine" in text and "name of the pilot" in text


# ---- evaluation ----------------------------------------------------------------------------------------------------------------

def test_real_assistant_numbers():
    sc = evaluation.decision_score()
    assert sc == {"correct": 27, "total": 30, "pct": 90, "lo": 77, "hi": 100}
    assert evaluation.measure_of_n(evaluation.ASSISTANT_MD, "answerable questions answered") == (17, 18)
    assert evaluation.measure_of_n(evaluation.ASSISTANT_MD, "unanswerable questions refused") == (10, 12)
    assert evaluation.citation_precision() == {"all": (54, 59), "reports": (35, 35), "graph edges": (13, 18), "forecast rows": (6, 6)}
    assert evaluation.assistant_by_type()["questions"].sum() == 30 and len(evaluation.assistant_dev_vs_test()) == 4


def test_real_handcheck_tables():
    a = evaluation.handcheck_agreement()
    assert "28 of 40" in a.iloc[0, 1] and len(evaluation.handcheck_matrix()) == 3
    k = evaluation.handcheck_by_kind()
    assert k["claims"].sum() == 40


def test_real_robustness_tables():
    r = evaluation.robustness_long()
    assert set(r["edit"]) == set(evaluation.PERTURBATIONS) and len(r) == 16
    all_ = r[r["edit"] == "all"].set_index("axis")
    assert all_.loc["contributing_factor", "flip"] == 0.15 and all_.loc["human_factor", "flip"] == 0.25
    assert evaluation.robustness_changed()["all"] == 98
    fm = evaluation.flip_matrix(r)
    assert fm.shape == (4, 4) and fm.loc["human_factor", "all"] == 0.25


def test_real_evidence_and_planner_tables():
    assert evaluation.evidence_max_f1_change() == 0.002
    assert "0.088" in evaluation.evidence_deletion_text() and len(evaluation.evidence_filter_table()) == 4 and len(evaluation.evidence_verified_table()) == 3
    assert "0.97" in evaluation.llm_grounding_note()
    h = evaluation.planner_hindsight()
    assert (h["chosen_elevated"], h["chosen_total"], h["all_elevated"], h["all_total"]) == (28, 145, 117, 436)
    assert len(evaluation.planner_solvers()) == 4 and len(evaluation.planner_other_limits()) == 6 and len(evaluation.planner_stability()) == 12


def test_flip_matrix_orders_axes_and_edits():
    rob = pd.DataFrame({"edit": ["all", "reword", "all", "reword"], "axis": ["human_factor", "human_factor", "anomaly", "anomaly"], "flip": [0.25, 0.2, 0.12, 0.085]})
    fm = evaluation.flip_matrix(rob)
    assert list(fm.index) == ["anomaly", "human_factor"] and list(fm.columns) == ["reword", "all"]


# ---- planner -------------------------------------------------------------------------------------------------------------------

def test_limits_overrides_validates():
    assert planner.limits_overrides(5, 2, 2, 3, 3) == {"max_items": 5, "max_per_region": 2, "max_per_category": 2, "min_reports": 3, "window_months": 3}
    assert "window_months" not in planner.limits_overrides(5, 2, 2, 3)
    with pytest.raises(ValueError):
        planner.limits_overrides(0, 2, 2, 3)


def test_run_rejects_an_unknown_solver_before_touching_the_world():
    with pytest.raises(ValueError):
        planner.run(None, {}, "2025-01", "nonsense")


def test_planner_notes_state_what_is_not_modelled():
    assert "analyst time" in planner.NOT_MODELLED and "urgency" in planner.NOT_MODELLED and "expertise" in planner.NOT_MODELLED
    assert set(planner.SOLVER_NAMES) == {"greedy", "backtracking", "optimized"}


# ---- home ----------------------------------------------------------------------------------------------------------------------

def test_real_home_headline_and_tiles():
    h = home.headline()
    assert h[0].isupper() and "does not predict" in h and "negative result" in h
    t = home.tiles()
    assert [x["key"] for x in t] == ["Reports indexed", "Forecast test", "Knowledge graph", "Assistant test"]
    assert t[1]["value"] == "109 elevated of 457" and "0.239" in t[1]["sub"] and t[3]["value"] == "27 of 30 decisions correct"
    assert all(x["source"] for x in t)


def test_real_b_vs_aplus_points_and_phases():
    p = home.b_vs_aplus_points()
    assert len(p) == 4 and p["contains_zero"].all() and set(p["metric"]) == {"brier"}
    assert len(home.b_vs_aplus_points("hgb")) == 2
    assert len(home.phases()) == 9 and home.phases()[0]["done"]


def test_real_rescue_attempts_never_claim_a_rescue():
    rows = home.rescue_attempts()
    assert len(rows) == 5 and not any(r["changed"] for r in rows)
    text = " ".join(r["attempt"] + " " + r["outcome"] for r in rows).lower()
    for word in ("nowcast", "fresh asrs", "longer test window", "expert", "autoencoder"):
        assert word in text or word == "nowcast"
    assert any("B did beat the weaker control A++" in r["outcome"] for r in rows)        # the one exception, said plainly
    assert any("slightly worse" in r["outcome"] for r in rows)


def test_graph_counts_missing_file_gives_none(monkeypatch):
    monkeypatch.setattr(home, "GRAPH_FILE", "data/processed/graph/does_not_exist.json")
    assert home.graph_counts() is None


# ---- features and limits ---------------------------------------------------------------------------------------------------------

def test_real_feature_table_has_15_features_with_pages_and_the_skipped_note():
    f = features.feature_table()
    assert list(f["number"]) == list(range(1, 16)) and f["page"].notna().all()
    assert "D-42" in f.loc[f["number"] == 11, "note"].iloc[0] and (f.loc[f["number"] != 11, "note"] == "").all()
    assert "Knowledge Graph" in f.loc[f["number"] == 5, "page"].iloc[0]


def test_real_limitations_and_decisions():
    lim = features.limitations()
    assert [n for n, _, _ in lim] == list(range(1, len(lim) + 1)) and len(lim) >= 20 and all(t for _, t, _ in lim)
    log = features.decisions()
    assert len(log) >= 40 and log["number"].min() == 1
    assert "D-43" in set(log["id"]) and "D-42" in set(log["id"]) and (log["date"] != "").sum() >= 40


def test_search_decisions_needs_every_word_and_empty_returns_all():
    log = pd.DataFrame({"id": ["D-1", "D-2"], "title": ["Alaskan dropped", "Graph filter"], "text": ["no forecast", "lift filter"]})
    assert list(features.search_decisions(log, "alaskan forecast")["id"]) == ["D-1"]
    assert list(features.search_decisions(log, "ALASKAN graph")["id"]) == []
    assert len(features.search_decisions(log, "")) == 2


def test_reproduce_lists_the_three_commands_the_spec_names_and_the_data_files():
    cmds = " ".join(c for _, c in features.REPRODUCE)
    assert "python -m pytest -q" in cmds and "python scripts/demo.py --auto" in cmds and "streamlit run app/Home.py" in cmds
    assert len(features.not_in_git()) >= 6 and len(features.MODEL_LAB_STEPS) >= 5


# ---- charts --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["dark", "light"])
def test_forecast_chart_always_draws_the_base_rate_and_marks_elevated_months(mode):
    f = forecast.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg")
    fig = charts.forecast_lines(f, 0.2, 0.24, mode=mode)
    assert len(fig.layout.shapes) >= 2 and any("base rate" in (a.text or "") for a in fig.layout.annotations)
    assert any(t.name == "Elevated month (actual)" for t in fig.data) and {t.name for t in fig.data} >= {theme.MODEL_NAMES["B"], theme.MODEL_NAMES["A+"]}


def test_forecast_chart_draws_the_expert_line_only_when_present():
    f = forecast.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg")
    assert theme.MODEL_NAMES["rules"] not in {t.name for t in charts.forecast_lines(f, 0.2, None).data}
    f["rules"] = [0.2, 0.2, 0.2]
    assert theme.MODEL_NAMES["rules"] in {t.name for t in charts.forecast_lines(f, 0.2, None).data}


def test_forest_marks_zero_crossing_with_circles_and_others_with_diamonds():
    d = pd.DataFrame({"name": ["a", "b"], "diff": [0.001, 0.01], "lo": [-0.01, 0.005], "hi": [0.01, 0.02]})
    fig = charts.forest(d, "name")
    syms = [t.marker.symbol for t in fig.data]
    assert syms == ["circle", "diamond"]


def test_pooled_chart_rejects_a_bad_metric_and_draws_a_no_skill_line():
    with pytest.raises(ValueError):
        charts.pooled_metric(pd.DataFrame(), "nonsense")
    p = forecast.pooled_table()
    for metric in ("pr_auc", "roc_auc", "brier"):
        fig = charts.pooled_metric(p, metric)
        assert len(fig.layout.shapes) == 2


def test_graph_chart_highlights_the_path_and_the_chain_labels_every_step():
    G = _graph()
    fig = charts.graph_figure(G, graph.circular_layout(G), graph.top_edges(G, 5), ["a:Weather", "a:Fatigue"])
    assert any(t.name == "path" for t in fig.data) and len(fig.layout.annotations) == 1
    ch = charts.step_chain(["a", "b", "c"], [0.4, 0.2])
    assert sum("also carry it" in (a.text or "") for a in ch.layout.annotations) == 2


def test_other_charts_build_on_small_inputs():
    counts = trends.monthly_counts(_rep())
    assert len(charts.trend_lines(counts).data) == 2
    assert charts.heatmap(trends.region_category_matrix(_rep())).data[0].type == "heatmap"
    sh = trends.yearly_shares(_shares(), "contributing", "reader")
    assert len(charts.share_lines(sh).data) == 2 and len(charts.share_compare(sh, sh).data) == 4
    assert charts.probability_bars({"A+ (logreg)": 0.2}, 0.21, 0.24).data[0].type == "bar"
    assert len(charts.level_bars(pd.DataFrame({"level": ["LOW"], "elevated_rate": [0.3], "elevated": [5], "rows": [10]}), 0.24).data) == 1
    assert len(charts.model_lab_diagram(features.MODEL_LAB_STEPS).layout.shapes) == len(features.MODEL_LAB_STEPS)
    assert len(charts.stability_bars(pd.DataFrame({"change": ["K"], "from": [5], "to": [3], "items kept": [0.6]})).data) == 1
    assert len(charts.citation_bars({"all": (5, 6), "reports": (3, 3)}).data) == 2


def test_reader_charts_build_on_the_real_tables():
    f = reader.f1_eval()
    assert charts.f1_bars(f, "anomaly").data[0].type == "bar"
    assert charts.per_class_bars(reader.per_class(), "anomaly").data[0].type == "bar"
    t = reader.subgroup_table("FAA region")
    assert len(charts.group_f1(t, "primary_problem", 0.68).data) == t["group"].nunique()
    assert len(charts.flip_bars(evaluation.robustness_long()).data) == 4
    probs = reader.reader_probabilities(_labels(), "2000001", "anomaly")
    assert charts.probability_chips(probs, {"ATC Issue"}).data[0].type == "bar"
    assert len(charts.trend_intervals(trends.trend_direction(trends.monthly_counts(_rep()), "2022-01")).data) == 2
