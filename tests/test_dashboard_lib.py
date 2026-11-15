"""Tests for the dashboard library (D-40). SYNTHETIC fixtures only for the data views; the result-file parsers read the committed write-ups."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from ahis.assistant import verify
from ahis.assistant.types import Answer, Evidence
from ahis.dashboard import (assistant_view, charts, eval_view, forecast_view as fv, graph_view as gv, mdtables, planner_view, reader_view, theme,
                            trends)
from ahis.planner.candidates import Item
from ahis.planner.model import Limits, Problem

# ---- mdtables ---------------------------------------------------------------------------------------------------------------------

SAMPLE = """# Title

## First table

| a | b [95% CI] |
|---|---|
| x | 0.246 [0.194, 0.339] |
| y | 0.5 |

text

### Second (n=5)

| name | v |
|:--|--:|
| p | 1 |
| q | 2 |
"""


def test_parse_tables_headings_and_cells():
    ts = mdtables.parse_tables(SAMPLE)
    assert [t.heading for t in ts] == ["First table", "Second (n=5)"]
    assert list(ts[0].frame.columns) == ["a", "b [95% CI]"]
    assert ts[1].frame["v"].tolist() == ["1", "2"]


def test_split_interval():
    assert mdtables.split_interval("0.246 [0.194, 0.339]") == (0.246, 0.194, 0.339)
    assert mdtables.split_interval("0.5") == (0.5, None, None)
    assert mdtables.split_interval("-0.0325 [-0.0911, 0.0181]") == (-0.0325, -0.0911, 0.0181)
    assert mdtables.split_interval("n/a") == (None, None, None)


def test_expand_intervals_and_numeric():
    t = mdtables.parse_tables(SAMPLE)[0].frame
    e = mdtables.expand_intervals(t, ["b [95% CI]"])
    assert e["b [95% CI]"].tolist() == [0.246, 0.5]
    assert e["b [95% CI]_lo"].iloc[0] == 0.194 and pd.isna(e["b [95% CI]_lo"].iloc[1])
    n = mdtables.numeric(mdtables.parse_tables(SAMPLE)[1].frame)
    assert n["v"].tolist() == [1, 2] and n["name"].tolist() == ["p", "q"]


def test_section_includes_subsections_and_stops_at_the_next_same_level_heading():
    text = SAMPLE + "\n## Third\n\nother body\n"
    body = mdtables.section(text, "First table")
    assert "x" in body and "Second" in body and "other body" not in body
    with pytest.raises(KeyError):
        mdtables.section(SAMPLE, "missing")


def test_find_table_errors_when_absent(tmp_path):
    f = tmp_path / "x.md"
    f.write_text(SAMPLE, encoding="utf-8")
    assert mdtables.find_table(f, "second").shape == (2, 2)
    with pytest.raises(KeyError):
        mdtables.find_table(f, "nothing")


def test_roadmap_phases_from_the_real_roadmap():
    ph = mdtables.roadmap_phases(mdtables.read_text("docs/ROADMAP.md"))
    assert [p["phase"] for p in ph] == list(range(len(ph))) and len(ph) >= 9
    assert all(p["done"] for p in ph[:7])


def test_one_sentence_result_is_the_negative_result():
    s = mdtables.one_sentence_result(mdtables.read_text("docs/results/phase3_forecast.md"))
    assert "Model B" in s and "does not" in s and "**" not in s


# ---- theme ------------------------------------------------------------------------------------------------------------------------

def test_every_colour_is_a_valid_hex():
    for pal in theme.PALETTES.values():
        assert all(theme.HEX.match(c) for c in pal.values())
    for d in (theme.MODEL_COLORS, theme.AXIS_COLORS):
        assert all(theme.HEX.match(c) for c in d.values())


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_text_and_caution_are_readable_on_the_background(mode):
    p = theme.palette(mode)
    assert theme.contrast(p["text"], p["bg"]) >= 7
    assert theme.contrast(p["caution"], p["bg"]) >= 4.5
    assert theme.contrast(p["primary"], p["bg"]) >= 4.5
    assert theme.contrast(p["muted"], p["bg"]) >= 4.5


def test_model_colours_and_styles_are_distinct_and_amber_is_not_a_model():
    assert len(set(theme.MODEL_COLORS.values())) == 4 and len(set(theme.MODEL_DASH.values())) == 4
    for pal in theme.PALETTES.values():
        assert pal["caution"] not in theme.MODEL_COLORS.values()


def test_helpers_validate_input():
    assert theme.hex_to_rgba("#FF0000", 0.5) == "rgba(255,0,0,0.5)"
    with pytest.raises(ValueError):
        theme.hex_to_rgba("red", 1)
    with pytest.raises(ValueError):
        theme.banner_html("x", "nope")
    with pytest.raises(ValueError):
        theme.badge_html("x", "nope")
    assert "Association, not causation" in theme.CAVEAT_ASSOCIATION and "base rate" in theme.CAVEAT_FORECAST
    assert "<style>" in theme.css("light")


# ---- forecast_view ----------------------------------------------------------------------------------------------------------------

def _pred():
    rows = []
    for (r, c) in (("Eastern", "procedural_deviation"), ("Southern", "airspace_atc_conflict"), ("Eastern", "airspace_atc_conflict")):
        for i, month in enumerate(["2024-01", "2024-02", "2024-03"]):
            for model in ("logreg", "hgb"):
                for g in fv.GROUPS:
                    rows.append(dict(region=r, category=c, month=month, target=int(i == 1), prob=0.1 + 0.05 * fv.GROUPS.index(g) + 0.01 * i,
                                     model=model, group=g))
    return pd.DataFrame(rows)


def test_series_list_is_alphabetical_not_ranked():
    s = fv.series_list(_pred())
    assert s == sorted(s) and len(s) == 3


def test_series_frame_columns_and_card():
    f = fv.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg")
    assert list(f.columns) == ["month", "target", "A", "A+", "A++", "B"] and len(f) == 3
    card = fv.series_card(f, 0.2)
    assert card == {"months": 3, "positives": 1, "base_rate_before_test": 0.2, "base_rate_in_test": pytest.approx(1 / 3)}
    with pytest.raises(KeyError):
        fv.series_frame(_pred(), "Alaskan", "procedural_deviation", "logreg")


def test_test_summary_counts_each_series_month_once():
    s = fv.test_summary(_pred())
    assert s["rows"] == 9 and s["positives"] == 3 and s["series"] == 3 and s["months"] == 3
    assert fv.pooled_base_rate(_pred()) == pytest.approx(1 / 3)


def test_dropped_region_reasons():
    assert "Alaskan" in fv.refusal_for_region("Alaskan")
    assert fv.refusal_for_region("other") is not None
    assert fv.refusal_for_region("Eastern") is None


def test_load_predictions_checks_columns(tmp_path):
    p = tmp_path / "p.csv"
    pd.DataFrame({"region": ["a"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        fv.load_predictions(p)


def test_saved_tables_parse():
    pooled = fv.pooled_table()
    assert {"pr_auc", "pr_auc_lo", "pr_auc_hi", "brier_hi"} <= set(pooled.columns)
    assert set(fv.GROUPS) <= set(pooled["group"])
    head = fv.paired_headline()
    assert set(head["comparison"]) == {"B vs A+", "B vs A++"} and len(head) == 8
    assert (head["lo"] <= head["diff"]).all() and (head["diff"] <= head["hi"]).all()
    assert len(fv.paired_context()) == 8
    sens = fv.sensitivity_b_vs_aplus()
    assert {"variant", "model", "metric", "diff", "lo", "hi"} <= set(sens.columns)
    assert not fv.interval_excludes_zero(-0.1, 0.1) and fv.interval_excludes_zero(0.1, 0.2)


# ---- graph_view -------------------------------------------------------------------------------------------------------------------

def _graph():
    G = nx.DiGraph()
    for n, ax in (("anomaly:A", "anomaly"), ("anomaly:B", "anomaly"), ("contributing_factor:C", "contributing_factor"),
                  ("human_factor:D", "human_factor"), ("hazard:e", "hazard")):
        G.add_node(n, axis=ax, label=n.split(":")[1], n_reports=100)
    for u, v, lift, p in (("anomaly:A", "anomaly:B", 2.0, 0.5), ("anomaly:B", "contributing_factor:C", 3.0, 0.4),
                          ("contributing_factor:C", "human_factor:D", 1.6, 0.3), ("anomaly:A", "human_factor:D", 1.5, 0.1)):
        G.add_edge(u, v, confidence=0.5, n_acns=30, cond_prob=p, lift=lift, cost=-np.log(p), acns=["1000001", "1000002"])
    return G


def test_circular_layout_is_deterministic_and_on_the_unit_circle():
    G = _graph()
    a, b = gv.circular_layout(G), gv.circular_layout(G)
    assert a == b and set(a) == set(G.nodes)
    assert all(abs(np.hypot(x, y) - 1) < 1e-9 for x, y in a.values())


def test_top_edges_sorting_and_filters():
    G = _graph()
    t = gv.top_edges(G, 2, "lift")
    assert t["lift"].tolist() == [3.0, 2.0]
    only = gv.top_edges(G, 10, "lift", axes=("anomaly",))
    assert len(only) == 1
    touch = gv.top_edges(G, 10, "lift", node="human_factor:D")
    assert len(touch) == 2
    with pytest.raises(ValueError):
        gv.top_edges(G, 5, "nonsense")


def test_run_searches_and_path_steps():
    from ahis.graph import search
    G = _graph()
    lm = search.Landmarks(G, k=2)
    res = gv.run_searches(G, lm, "anomaly:A", "human_factor:D")
    assert len(res) == 4 and res["found"].all()
    steps = gv.path_steps(G, ["anomaly:A", "anomaly:B", "contributing_factor:C"])
    assert steps["from"].tolist() == ["A", "B"] and steps["to"].tolist() == ["B", "C"] and steps["supporting reports"].tolist() == [30, 30]
    none = gv.run_searches(G, lm, "human_factor:D", "anomaly:A")
    assert not none["found"].any()


def test_graph_summary_and_options():
    G = _graph()
    s = gv.graph_summary(G)
    assert s["nodes"] == 5 and s["edges"] == 4 and s["isolated"] == 1 and s["density"] == pytest.approx(4 / 20)
    opts = gv.node_options(G)
    assert len(opts) == 5 and all("[" in k for k in opts)


# ---- trends -----------------------------------------------------------------------------------------------------------------------

def _rep():
    return pd.DataFrame({"acn": ["1", "2", "3", "4"], "region": ["Eastern", "Eastern", "Southern", "Eastern"],
                         "month": ["2020-01", "2020-03", "2020-03", "2021-01"],
                         "category": ["procedural_deviation", "procedural_deviation", "runway_ground_safety", "procedural_deviation"]})


def test_monthly_counts_fill_missing_months_with_zero():
    c = trends.monthly_counts(_rep(), "Eastern")
    assert c.loc["2020-02", "procedural_deviation"] == 0 and c.loc["2020-03", "procedural_deviation"] == 1 and len(c) == 13
    allr = trends.monthly_counts(_rep(), "All regions")
    assert allr.loc["2020-03", "runway_ground_safety"] == 1
    assert trends.monthly_counts(_rep(), "Nowhere").empty


def test_yearly_and_matrix():
    y = trends.yearly_counts(_rep())
    assert y.loc["procedural_deviation", "2020"] == 2 and y.loc["procedural_deviation", "2021"] == 1
    m = trends.region_category_matrix(_rep())
    assert m.loc["Southern", "runway_ground_safety"] == 1


def test_resolved_share_within_range():
    df = pd.DataFrame({"month": ["2017-12", "2018-01", "2018-02", "2018-03"], "airport_resolved": [True, True, False, False]})
    share, res, tot = trends.resolved_share(df, "2018-01", "2018-03")
    assert (res, tot) == (1, 3) and share == pytest.approx(1 / 3)


def test_yearly_shares_weights_by_reports_and_keeps_sources_apart():
    sh = pd.DataFrame({"region": ["Eastern", "Eastern"], "month": ["2020-01", "2020-02"], "n_reports": [1, 3],
                       "cf_share_weather": [1.0, 0.0], "cf_share_aircraft": [0.0, 1.0],
                       "gold_cf_share_weather": [0.0, 0.0], "hf_share_fatigue": [0.5, 0.5]})
    reader = trends.yearly_shares(sh, "contributing", "reader", "Eastern")
    w = reader[reader["factor"] == "weather"].iloc[0]
    assert w["share"] == pytest.approx(0.25) and w["reports"] == 4
    assert set(reader["factor"]) == {"weather", "aircraft"}
    assert set(trends.yearly_shares(sh, "contributing", "analysts")["factor"]) == {"weather"}
    with pytest.raises(ValueError):
        trends.share_columns(sh, "other", "reader")


# ---- reader_view ------------------------------------------------------------------------------------------------------------------

def _corpus_and_labels():
    codes = {"1000001": {"contributing_factor": {"Weather", "Aircraft"}, "human_factor": {"Fatigue"}, "anomaly": set(), "primary_problem": set()},
             "9000002": {"contributing_factor": {"Weather"}, "human_factor": set(), "anomaly": set(), "primary_problem": set()}}
    corpus = verify.Corpus(codes, {a: set() for a in codes}, {a: "2024-01" for a in codes}, {a: "narrative " + a for a in codes})
    rows = []
    for acn in codes:
        rows += [dict(acn=acn, month="2024-01", region="Eastern", split="test", axis="contributing_factor", label=l, prob=0.9, predicted=1)
                 for l in ("Weather", "Procedure")]
        rows.append(dict(acn=acn, month="2024-01", region="Eastern", split="test", axis="human_factor", label="Workload", prob=0.7, predicted=1))
    return corpus, pd.DataFrame(rows)


def test_compare_labels_splits_shared_and_one_sided():
    corpus, labels = _corpus_and_labels()
    c = reader_view.compare_labels(labels, corpus, "1000001")
    cf = c["contributing_factor"]
    assert cf["agree"] == {"Weather"} and cf["reader_only"] == {"Procedure"} and cf["analysts_only"] == {"Aircraft"}
    assert c["human_factor"]["agree"] == set() and c["human_factor"]["analysts_only"] == {"Fatigue"}
    ag = reader_view.agreement(c)
    assert ag["contributing_factor"] == pytest.approx(1 / 3) and ag["anomaly"] is None


def test_sample_acns_never_offers_synthetic_reports_and_is_reproducible():
    corpus, labels = _corpus_and_labels()
    s = reader_view.sample_acns(labels, corpus, "test", n=5, seed=1)
    assert s == ["1000001"] == reader_view.sample_acns(labels, corpus, "test", n=5, seed=1)
    assert reader_view.sample_acns(labels, corpus, "train") == []


def test_f1_long_reads_the_eval_table():
    f = reader_view.f1_long()
    assert {"anomaly", "contributing_factor", "human_factor"} <= set(f["axis"])
    assert (f["micro_lo"] <= f["micro_f1"]).all() and (f["micro_f1"] <= f["micro_hi"]).all()
    assert "tfidf_logreg" in set(f["system"])


# ---- eval_view --------------------------------------------------------------------------------------------------------------------

def test_assistant_tables_are_consistent():
    d = eval_view.decision_score()
    assert 0 < d["correct"] <= d["total"] and d["lo"] <= d["pct"] <= d["hi"]
    prec = eval_view.citation_precision()
    assert set(prec) == {"all", "reports", "graph edges", "forecast rows"}
    assert all(0 <= a <= b for a, b in prec.values())
    assert prec["reports"][0] == prec["reports"][1]               # report citations pass by construction (D-33)
    assert not eval_view.assistant_failures().empty


def test_robustness_and_autoencoder_tables():
    r = eval_view.robustness_tables()
    assert set(r["edit"]) == set(eval_view.PERTURBATIONS)
    assert ((r["flip_lo"] <= r["flip"]) & (r["flip"] <= r["flip_hi"])).all()
    ae = eval_view.autoencoder_paired()
    assert {"A_ae vs A", "A+_ae vs A+", "B_ae vs B"} <= set(ae["comparison"])
    assert not eval_view.autoencoder_pooled().empty and not eval_view.planner_solvers().empty and not eval_view.planner_other_limits().empty


# ---- assistant_view ---------------------------------------------------------------------------------------------------------------

def test_ask_checks_citations_and_skips_refusals():
    ev = Evidence("report", "c", ["1000001"], {"axis": "contributing_factor", "label": "Weather", "snippet": "s"})
    ok = Answer("ACN 1000001 text", [ev])
    seen = {}

    def fake_check(ans, corpus):
        seen["called"] = True
        return ["v"]

    item = assistant_view.ask("q", corpus=object(), item_id=3, answer_fn=lambda q: ok, check_fn=fake_check)
    assert item["id"] == 3 and item["answer"] is ok and item["verdicts"] == ["v"] and seen["called"]
    refused = Answer("no", [], refused=True, reason="ranking_request")
    seen.clear()
    item = assistant_view.ask("q", corpus=object(), item_id=1, answer_fn=lambda q: refused, check_fn=fake_check)
    assert item["verdicts"] is None and not seen
    assert assistant_view.ask("q", corpus=None, item_id=1, answer_fn=lambda q: ok, check_fn=fake_check)["verdicts"] is None


def test_ask_turns_a_missing_file_into_a_refusal_not_a_traceback():
    def boom(q):
        raise FileNotFoundError("graph missing")
    item = assistant_view.ask("q", corpus=None, item_id=0, answer_fn=boom, check_fn=lambda *a: [])
    assert item["answer"].refused and "graph missing" in item["answer"].text


def test_every_refusal_reason_has_an_explanation_and_examples_exist():
    from ahis.assistant.types import REFUSAL_REASONS
    assert set(REFUSAL_REASONS) <= set(assistant_view.REFUSAL_MEANING)
    assert len(assistant_view.EXAMPLES) >= 6


def test_verdict_summary_and_frame():
    corpus, _ = _corpus_and_labels()
    ev = Evidence("report", "c", ["1000001", "1000001"], {"axis": "contributing_factor", "label": "Weather"})
    vs = verify.check(ev, corpus)
    summ = assistant_view.verdict_summary(vs)
    assert summ == [("supported", 2, "good")]
    f = assistant_view.verdict_frame(vs)
    assert list(f.columns) == ["unit", "kind", "claim", "status", "why"]


# ---- planner_view -----------------------------------------------------------------------------------------------------------------

def _problem():
    def item(i, region, cat, score):
        return Item(item_id=f"{region}|{cat}|2024-01", region=region, category=cat, month="2024-01", n_reports=5, baseline_mean=2.0, baseline_sd=1.0,
                    excess_sd=1.0, elevated=True, baseline_ok=True, acns=["1000001"], score=score, components={"excess": score, "theme": 0.0, "graph": 0.0})
    items = [item(0, "Eastern", "a", 3.0), item(1, "Eastern", "b", 2.0), item(2, "Southern", "a", 1.5), item(3, "Southern", "b", 1.0)]
    return Problem(items, Limits(k=2, per_region=1, per_category=1, min_reports=3))


def test_plan_and_solver_comparison_agree_on_a_tiny_problem():
    from ahis.planner import solver
    p = _problem()
    r = solver.optimized(p)
    f = planner_view.plan_frame(p, r)
    assert len(f) == len(r.plan) and (f["score"].is_monotonic_decreasing)
    comp = planner_view.compare_solvers(p)
    assert comp["valid"].all() and comp["plan score"].nunique() == 1 and len(comp) == 3
    cand = planner_view.candidate_frame(p)
    assert len(cand) == 4 and cand["eligible"].all()


def test_limits_overrides_validate():
    assert planner_view.limits_overrides(5, 2, 2, 3, 3)["window_months"] == 3
    with pytest.raises(ValueError):
        planner_view.limits_overrides(0, 1, 1, 1)


# ---- charts -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["dark", "light"])
def test_forecast_chart_always_has_the_base_rate_and_the_model_colours(mode):
    f = fv.series_frame(_pred(), "Eastern", "procedural_deviation", "logreg")
    fig = charts.forecast_lines(f, 0.2, 0.24, mode=mode)
    names = {t.name for t in fig.data}
    assert {theme.MODEL_NAMES[g] for g in fv.GROUPS} <= names and "Elevated month (actual)" in names
    colours = {t.name: t.line.color for t in fig.data if t.line and t.line.color}
    assert colours[theme.MODEL_NAMES["B"]] == theme.MODEL_COLORS["B"]
    lines = [s for s in fig.layout.shapes if s.line.dash in ("dash", "dot")]
    assert len(lines) == 2                                     # series base rate and pooled test base rate


def test_other_charts_build():
    pooled = fv.pooled_table()
    for metric in ("pr_auc", "roc_auc", "brier"):
        assert len(charts.pooled_metric(pooled, metric).data) >= 8
    with pytest.raises(ValueError):
        charts.pooled_metric(pooled, "f1")
    head = fv.paired_headline().assign(label=lambda d: d["model"] + d["comparison"])
    assert len(charts.forest(head, "label", facet_col="metric").data) == len(head)
    G = _graph()
    assert len(charts.graph_figure(G, gv.circular_layout(G), gv.top_edges(G, 5), ["anomaly:A", "anomaly:B"]).data) >= 3
    assert charts.step_chain(["a", "b", "c"], [0.5, 0.4]).layout.annotations
    assert charts.probability_bars({"m": 0.2}, 0.25, 0.24).data[0].x[-1] == 0.24
    assert charts.trend_lines(trends.monthly_counts(_rep(), "Eastern")).data
    assert charts.heatmap(trends.region_category_matrix(_rep())).data
    assert charts.f1_bars(reader_view.f1_long(), "anomaly").data
    assert charts.flip_bars(eval_view.robustness_tables()).data
    assert charts.citation_bars(eval_view.citation_precision()).data
