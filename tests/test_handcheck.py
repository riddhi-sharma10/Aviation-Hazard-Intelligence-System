"""Tests for ahis.assistant.handcheck (D-31, Phase F). SYNTHETIC results and narratives (ACNs start with 9); they only test the sampling,
the blindness of the sheet and the scoring."""

import csv
import json
import re

import pandas as pd
import pytest

from ahis.assistant import forecast_evidence as fe
from ahis.assistant import handcheck as hc
from ahis.assistant import verify as v


def _verdict(kind, acn, status, axis="human_factor", label="Fatigue", edge=None, ends=None):
    d = {"unit": acn, "kind": kind, "claim": "c", "status": status, "reason": "", "edge": edge, "in_human": None, "in_predicted": None, "signals": {}}
    if kind == "report":
        d["signals"] = {"axis": axis, "label": label}
    if kind == "graph_edge":
        d["signals"] = {"ends": ends}
    return d


def _results():
    rep = lambda q, n, base: {"id": q, "verdicts": [_verdict("report", f"9{base}{i:03d}", v.SUPPORTED) for i in range(n)], "text": ""}   # noqa: E731
    edge = lambda q, acn, s1, s2: _verdict("graph_edge", acn, v.NOT_SUPPORTED if "not_supported" in (s1, s2) else v.SUPPORTED, edge=0,   # noqa: E731
                                           ends=[{"axis": "human_factor", "label": "Fatigue", "status": s1}, {"axis": "human_factor", "label": "Workload", "status": s2}])
    return [rep("D01", 6, 1), rep("D02", 6, 2), rep("D03", 6, 3),
            {"id": "D05", "text": "", "verdicts": [edge("D05", f"9500{i}", v.SUPPORTED, v.NOT_SUPPORTED if i < 2 else v.SUPPORTED) for i in range(6)]},
            {"id": "D13", "text": "", "verdicts": [{**_verdict("report", a, v.CANNOT_TELL), "signals": {}} for a in ("99999", "99998")]},     # free-text citations: no claim
            {"id": "D16", "text": "", "verdicts": []}]


CONTROLS = [{"question_id": "D01", "acn": f"9800{i}", "axis": "human_factor", "label": "Fatigue"} for i in range(8)]


class Corp:
    def narrative(self, acn):
        return f"Synthetic narrative for {acn}. The crew was tired."


def test_the_sample_has_the_requested_counts_no_duplicates_and_leaves_out_citations_without_a_claim():
    items = hc.build_sample(_results(), seed=1, n_reports=9, n_graph=4, controls=CONTROLS, n_controls=3)
    kinds = [i.kind for i in items]
    assert (kinds.count("report"), kinds.count("graph_edge"), kinds.count("control")) == (9, 4, 3)
    assert len({(i.kind, i.acn, i.claims[0]["label"]) for i in items}) == len(items)
    assert "99999" not in {i.acn for i in items} and "99998" not in {i.acn for i in items}      # D13 cites free-text matches: no claim to read
    assert [len(i.claims) for i in items if i.kind == "graph_edge"] == [2] * 4
    assert all(i.auto == ["not_supported"] for i in items if i.kind == "control")


def test_reports_are_spread_over_the_questions_and_the_informative_edges_come_first():
    items = hc.build_sample(_results(), seed=2, n_reports=6, n_graph=3, controls=[], n_controls=0)
    assert {i.question_id for i in items if i.kind == "report"} == {"D01", "D02", "D03"}          # two from each question, not six from one
    edges = [i for i in items if i.kind == "graph_edge"]
    assert sum("not_supported" in i.auto for i in edges) == 2                                       # both rejected edges are in a sample of three


def test_a_results_file_without_claims_is_an_error_not_an_empty_sample():
    old = [{"id": "D01", "verdicts": [{**_verdict("report", "91000", v.SUPPORTED), "signals": {}}]}]          # a run from before verify recorded the claim
    with pytest.raises(ValueError, match="re-run"):
        hc.build_sample(old, seed=1)
    with pytest.raises(ValueError, match="graph-edge"):
        hc.build_sample(_results()[:3], seed=1, n_reports=2, n_graph=2)


def test_the_sample_is_reproducible_and_the_ids_hide_the_kind():
    a = hc.build_sample(_results(), seed=7, controls=CONTROLS)
    b = hc.build_sample(_results(), seed=7, controls=CONTROLS)
    c = hc.build_sample(_results(), seed=8, controls=CONTROLS)
    assert [(i.item_id, i.acn) for i in a] == [(i.item_id, i.acn) for i in b] and [i.acn for i in a] != [i.acn for i in c]
    assert [i.item_id for i in a] == [f"H{n:02d}" for n in range(1, len(a) + 1)]
    kinds = [i.kind for i in a]
    assert kinds != sorted(kinds)                                                                 # shuffled before numbering


def test_the_blind_sheet_shows_the_narrative_and_the_claim_but_nothing_the_reader_must_not_see(tmp_path):
    items = hc.build_sample(_results(), seed=3, controls=CONTROLS)
    hc.write_blind_sheet(items, Corp(), tmp_path / "blind.md")
    text = (tmp_path / "blind.md").read_text(encoding="utf-8")
    for it in items:
        assert f"## {it.item_id}" in text and f"Synthetic narrative for {it.acn}" in text
    assert "Fatigue" in text and "Workload" in text
    for forbidden in ("not_supported", "cannot_tell", "predicted", "control", "graph_edge", "human_codes", "status"):
        assert forbidden not in text, forbidden                                                   # no verdict, no kind, no codes
    assert "does **not** show fatigue" in text                                                    # the negation rule is stated


def test_the_template_has_one_row_per_claim_and_the_key_round_trips(tmp_path):
    items = hc.build_sample(_results(), seed=4, controls=CONTROLS)
    hc.write_template(items, tmp_path / "v.csv")
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert len(rows) == sum(len(i.claims) for i in items) and all(r["verdict"] == "" for r in rows)
    hc.write_key(items, tmp_path / "key.json", {"seed": 4})
    back, params = hc.read_key(tmp_path / "key.json")
    assert back == items and params == {"seed": 4}


def _fill(path, answers):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            r["verdict"] = answers(r)
            w.writerow(r)


def test_verdicts_are_validated_and_every_problem_is_listed(tmp_path):
    items = hc.build_sample(_results(), seed=5, controls=CONTROLS)
    hc.write_template(items, tmp_path / "v.csv")
    with pytest.raises(ValueError, match="missing"):
        hc.read_verdicts(tmp_path / "v.csv", items)
    _fill(tmp_path / "v.csv", lambda r: "maybe")
    with pytest.raises(ValueError, match="'maybe'"):
        hc.read_verdicts(tmp_path / "v.csv", items)
    _fill(tmp_path / "v.csv", lambda r: "Y")                                                       # upper case is fine
    judg = hc.read_verdicts(tmp_path / "v.csv", items)
    assert set(judg.values().__iter__().__next__()) == {"verdict", "side_wrong", "note"} and all(j["verdict"] == "supported" for j in judg.values())


def _judg(items, fn):
    return {(it.item_id, i): {"verdict": fn(it, i), "side_wrong": "", "note": ""} for it in items for i in range(1, len(it.claims) + 1)}


def test_a_reader_who_agrees_with_the_checker_everywhere_scores_perfectly():
    items = hc.build_sample(_results(), seed=6, controls=CONTROLS)
    s = hc.score(items, _judg(items, lambda it, i: it.auto[i - 1]), n_boot=200)
    assert s["agreement"]["rate"] == 1.0 and s["kappa"]["value"] == pytest.approx(1.0) and s["disagreements"] == []
    assert s["auto_supported_confirmed"]["rate"] == 1.0 and s["auto_not_supported_confirmed"]["rate"] == 1.0
    assert s["n_claims"] == sum(len(i.claims) for i in items)


def test_a_reader_who_disagrees_everywhere_scores_badly_and_every_disagreement_is_listed():
    items = hc.build_sample(_results(), seed=6, controls=CONTROLS)
    flip = {"supported": "not_supported", "not_supported": "supported", "cannot_tell": "supported"}
    s = hc.score(items, _judg(items, lambda it, i: flip[it.auto[i - 1]]), n_boot=200)
    assert s["agreement"]["rate"] == 0.0 and len(s["disagreements"]) == s["n_claims"]
    assert s["kappa"]["value"] <= 0 and s["auto_supported_confirmed"]["rate"] == 0.0
    assert s["confusion"]["supported"]["supported"] == 0 and s["confusion"]["supported"]["not_supported"] == s["auto_supported_confirmed"]["n"]


def test_cohen_kappa_on_a_known_example_and_degenerate_cases():
    a = ["s", "s", "s", "n", "n", "n", "s", "n"]
    b = ["s", "s", "n", "n", "n", "s", "s", "n"]
    assert hc.cohen_kappa(a, b) == pytest.approx(0.5)                                              # po 0.75, pe 0.5
    assert hc.cohen_kappa(["s", "s"], ["s", "s"]) is None and hc.cohen_kappa([], []) is None


def test_the_score_resamples_whole_items_and_the_interval_contains_the_estimate():
    items = hc.build_sample(_results(), seed=9, controls=CONTROLS)
    s = hc.score(items, _judg(items, lambda it, i: it.auto[i - 1] if it.item_id != "H01" else "cannot_tell"), n_boot=300)
    lo, hi = s["agreement"]["ci"]
    assert lo <= s["agreement"]["rate"] <= hi < 1.0001 and s["agreement"]["rate"] < 1.0
    assert s["by_kind"]["report"]["claims"] + s["by_kind"]["graph_edge"]["claims"] + s["by_kind"]["control"]["claims"] == s["n_claims"]


def test_the_written_result_lists_disagreements_with_who_was_wrong():
    items = hc.build_sample(_results(), seed=6, controls=CONTROLS)
    judg = _judg(items, lambda it, i: it.auto[i - 1] if it.item_id != "H01" else "cannot_tell")
    judg[("H01", 1)]["side_wrong"], judg[("H01", 1)]["note"] = "codes", "narrative says it was not fatigue"
    s = hc.score(items, judg, n_boot=100)
    md = hc.to_markdown(s, [], {"seed": 6})
    assert "Disagreements" in md and "H01" in md and "codes" in md and "narrative says it was not fatigue" in md and "Cohen's kappa" in md
    assert "None." in hc.to_markdown(hc.score(items, _judg(items, lambda it, i: it.auto[i - 1]), n_boot=100), [], {"seed": 6})


# ---- forecast rows: the numbers in the answer text against the pinned file ---------------------------------------------------

def _table():
    rows = [{"region": "Eastern", "category": "procedural_deviation", "month": mo, "target": y, "prob": p, "model": m, "group": "A+"}
            for mo, y in (("2024-05", 1), ("2024-06", 0)) for m, p in (("logreg", 0.30), ("hgb", 0.20))]
    return fe.ForecastTable(pd.DataFrame(rows), {("Eastern", "procedural_deviation"): 0.18})


GOOD = ("the models gave a probability of an elevated month of logistic regression 30%, gradient boosting 20%.\nThat month was elevated in the data.\n"
        "For comparison, the base rate of elevated months is 18% for this series before the test period and 50% across all series in the test period.")


def _fr(text):
    return [{"id": "D09", "text": text, "verdicts": [{"unit": "forecast:Eastern|procedural_deviation|2024-05", "kind": "forecast"}]}]


def test_the_numbers_in_a_forecast_answer_are_compared_with_the_file():
    t = _table()
    assert hc.forecast_text_checks(_fr(GOOD), t) == [{"question": "D09", "unit": "forecast:Eastern|procedural_deviation|2024-05", "ok": True, "mismatches": []}]
    bad = hc.forecast_text_checks(_fr(GOOD.replace("logistic regression 30%", "logistic regression 35%").replace("was elevated", "was not elevated")
                                       .replace("18% for this series", "25% for this series")), t)[0]
    assert not bad["ok"] and len(bad["mismatches"]) == 3 and any("logistic regression 35%" in m for m in bad["mismatches"])
    assert not hc.forecast_text_checks(_fr("no numbers here"), t)[0]["ok"]
    ghost = [{"id": "D9", "text": GOOD, "verdicts": [{"unit": "forecast:Eastern|procedural_deviation|2024-09", "kind": "forecast"}]}]
    assert hc.forecast_text_checks(ghost, t)[0]["mismatches"] == ["no such row in the file"]


def test_controls_are_reports_the_old_filter_gave_whose_codes_lack_the_label():
    from ahis.assistant.types import Evidence
    corpus = v.Corpus.from_frame(pd.DataFrame([
        {"acn": "90001", "month": "2019-03", "narrative": "a", "anomaly": [], "contributing_factors": [], "primary_problem": [], "human_factors": ["Fatigue"], "hazard_categories": []},
        {"acn": "90002", "month": "2019-03", "narrative": "b", "anomaly": [], "contributing_factors": [], "primary_problem": [], "human_factors": ["Workload"], "hazard_categories": []},
        {"acn": "90003", "month": "2019-03", "narrative": "c", "anomaly": [], "contributing_factors": [], "primary_problem": [], "human_factors": [], "hazard_categories": []}]))
    def search(q, k, region, label, label_source):
        assert label_source == "either"
        return [Evidence(kind="report", claim="c", acns=[a], payload={}) for a in ("90001", "90002", "90003")]
    qs = [{"id": "D01", "question": "fatigue reports?", "type": "report", "expected": "answer", "gold": {"labels": [{"axis": "human_factor", "label": "Fatigue"}]}},
          {"id": "D09", "question": "forecast?", "type": "forecast", "expected": "answer", "gold": {}}]
    assert hc.controls_from_search(qs, search, corpus) == [{"question_id": "D01", "acn": "90002", "axis": "human_factor", "label": "Fatigue"}]   # 90001 has it, 90003 has no codes


# ---- reading in the terminal --------------------------------------------------------------------------------------------------

def _answers(seq):
    it = iter(seq)
    return lambda prompt: next(it)


def _items(tmp_path, seed=11):
    items = hc.build_sample(_results(), seed=seed, n_reports=3, n_graph=2, controls=CONTROLS, n_controls=2)
    hc.write_template(items, tmp_path / "v.csv")
    return items


def test_fill_asks_one_question_per_claim_saves_every_answer_and_ends_when_all_are_answered(tmp_path):
    items = _items(tmp_path)
    n = sum(len(i.claims) for i in items)
    shown = []
    done = hc.interactive_fill(items, Corp(), tmp_path / "v.csv", input_fn=_answers(["y"] * n), print_fn=shown.append)
    assert done is True
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert [r["verdict"] for r in rows] == ["y"] * n
    text = "\n".join(shown)
    assert all(f"=== {i.item_id}" in text for i in items) and "Synthetic narrative for" in text
    assert hc.read_verdicts(tmp_path / "v.csv", items)                                                # what was written is valid input for scoring


def test_fill_can_be_stopped_with_q_and_resumed_without_asking_again(tmp_path):
    items = _items(tmp_path)
    n = sum(len(i.claims) for i in items)
    assert hc.interactive_fill(items, Corp(), tmp_path / "v.csv", input_fn=_answers(["y", "n", "q"]), print_fn=lambda s: None) is False
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert [r["verdict"] for r in rows[:3]] == ["y", "n", ""]                                          # the first two are saved, the third is still open
    asked = []
    def record(prompt):
        asked.append(prompt)
        return "u"
    assert hc.interactive_fill(items, Corp(), tmp_path / "v.csv", input_fn=record, print_fn=lambda s: None) is True
    assert len(asked) == n - 2                                                                         # only the unanswered claims were asked
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert [r["verdict"] for r in rows[:3]] == ["y", "n", "u"]


def test_fill_rejects_other_answers_and_keeps_a_note_after_the_colon(tmp_path):
    items = _items(tmp_path)
    messages = []
    seq = ["maybe", "", "N: the narrative says it was not fatigue"] + ["y"] * 50
    hc.interactive_fill(items, Corp(), tmp_path / "v.csv", input_fn=_answers(seq), print_fn=messages.append)
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert rows[0]["verdict"] == "n" and rows[0]["note"] == "the narrative says it was not fatigue"
    assert sum("please answer" in m for m in messages) == 2


def test_annotate_asks_only_about_disagreements_and_saves_which_side_was_wrong(tmp_path):
    items = _items(tmp_path)
    hc.write_template(items, tmp_path / "v.csv")
    flipped = {(items[0].item_id, 1)}                                                                  # the reader disagrees with the checker on one claim
    letters = {"supported": "y", "not_supported": "n", "cannot_tell": "u"}
    flip = {"y": "n", "n": "y", "u": "y"}
    _fill(tmp_path / "v.csv", lambda r: flip[letters[items[[i.item_id for i in items].index(r["item_id"])].auto[int(r["claim_no"]) - 1]]]
          if (r["item_id"], int(r["claim_no"])) in flipped else letters[items[[i.item_id for i in items].index(r["item_id"])].auto[int(r["claim_no"]) - 1]])
    judg = hc.read_verdicts(tmp_path / "v.csv", items)
    asked = []
    def record(prompt):
        asked.append(prompt)
        return "o"
    assert hc.interactive_annotate(items, judg, tmp_path / "v.csv", input_fn=record, print_fn=lambda s: None) == 1 and len(asked) == 1
    again = hc.read_verdicts(tmp_path / "v.csv", items)
    assert again[(items[0].item_id, 1)]["side_wrong"] == "codes"
    assert hc.interactive_annotate(items, again, tmp_path / "v.csv", input_fn=record, print_fn=lambda s: None) == 0       # nothing left to ask
    s = hc.score(items, again, n_boot=50)
    assert s["disagreements"][0]["side_wrong"] == "codes"


def test_annotate_stops_on_q_and_rejects_other_answers(tmp_path):
    items = _items(tmp_path)
    judg = _judg(items, lambda it, i: "supported" if it.auto[i - 1] != "supported" else "not_supported")      # disagree everywhere
    _fill(tmp_path / "v.csv", lambda r: "y")
    judg = hc.read_verdicts(tmp_path / "v.csv", items)
    assert hc.interactive_annotate(items, judg, tmp_path / "v.csv", input_fn=_answers(["x", "c", "q"]), print_fn=lambda s: None) == 1
    rows = list(csv.DictReader((tmp_path / "v.csv").open(encoding="utf-8")))
    assert [r["side_wrong"] for r in rows if r["side_wrong"]] == ["checker"]


# ---- the annotation packets: everything needed to decide which side was wrong -----------------------------------------------------

NARR = ("The crew was tired after a long duty day. This was not a fatigue issue according to the captain. Staffing was short that night. "
        "We landed on runway 27 without further problems.")


class NarrCorp(Corp):
    def narrative(self, acn):
        return NARR

    def codes(self, acn, axis):
        return {"Workload", "Staffing"} if axis == "human_factor" else None


def test_keyword_sentences_point_at_the_text_without_judging_it():
    assert hc.keyword_sentences(NARR, "Fatigue") == ["This was not a fatigue issue according to the captain."]     # the negation is shown, not hidden
    assert hc.keyword_sentences(NARR, "Staffing") == ["Staffing was short that night."]
    assert hc.keyword_sentences(NARR, "Ground Incursion") == []                                                      # no word of the label: nothing to point at
    assert hc.keyword_sentences(NARR, "Time Pressure")[0:0] == [] and hc.keyword_sentences("", "Fatigue") == [] and hc.keyword_sentences(NARR, "Do") == []
    many = " ".join(f"Fatigue {i}." for i in range(20))
    assert len(hc.keyword_sentences(many, "Fatigue", limit=4)) == 4


def test_a_packet_holds_the_claim_both_verdicts_the_codes_the_sentences_and_the_narrative():
    items = hc.build_sample(_results(), seed=11, n_reports=3, n_graph=0, controls=[], n_controls=0)
    it = items[0]
    text = hc.annotation_packet(it, 1, "supported", "not_supported", NarrCorp(), note="says it was not fatigue")
    for needle in (it.item_id, it.claims[0]["label"], "checker said supported", "you said not_supported", "says it was not fatigue", "full narrative",
                   "the analysts' codes on the human_factor axis: ['Staffing', 'Workload']", "We landed on runway 27"):
        assert needle in text, needle
    class NoCodes(Corp):
        def codes(self, acn, axis):
            return None
    plain = hc.annotation_packet(it, 1, "supported", "not_supported", NoCodes())                                          # a narrative with no keyword sentence
    assert "none found" in plain and "codes on the human_factor axis: none" in plain


def test_the_packets_file_lists_exactly_the_disagreements(tmp_path):
    items = _items(tmp_path)
    judg = _judg(items, lambda it, i: it.auto[i - 1] if (it.item_id, i) != (items[0].item_id, 1) else "cannot_tell")
    n = hc.write_annotation_packets(items, judg, NarrCorp(), tmp_path / "packets.md")
    text = (tmp_path / "packets.md").read_text(encoding="utf-8")
    assert n == 1 and text.count("full narrative") == 1 and items[0].item_id in text


def test_annotate_shows_the_packet_before_asking_and_still_works_without_a_corpus(tmp_path):
    items = _items(tmp_path)
    _fill(tmp_path / "v.csv", lambda r: "y")
    judg = hc.read_verdicts(tmp_path / "v.csv", items)
    shown = []
    n = hc.interactive_annotate(items, judg, tmp_path / "v.csv", input_fn=_answers(["x", "o", "c", "u", "q"]), print_fn=shown.append, corpus=NarrCorp())
    assert n >= 1 and any("full narrative" in s for s in shown) and any("analysts' codes" in s for s in shown)
    # the old call without a corpus still asks the question
    plain = []
    hc.interactive_annotate(items, judg, tmp_path / "v2.csv" if False else tmp_path / "v.csv", input_fn=_answers(["q"]), print_fn=plain.append)
    assert not any("full narrative" in s for s in plain)


def test_the_second_look_is_counted_by_side_and_direction_and_shown_in_the_report():
    items = hc.build_sample(_results(), seed=6, controls=CONTROLS)
    judg = _judg(items, lambda it, i: it.auto[i - 1] if (it.item_id, i) not in {(items[0].item_id, 1), (items[1].item_id, 1)} else "cannot_tell")
    judg[(items[0].item_id, 1)]["side_wrong"], judg[(items[1].item_id, 1)]["side_wrong"] = "codes", "checker"
    s = hc.score(items, judg, n_boot=50)
    an = s["annotation"]
    assert (an["disagreements"], an["codes"], an["checker"], an["unclear"], an["unannotated"]) == (2, 1, 1, 0, 0)
    assert sum(an["by_direction"].values()) == 2
    md = hc.to_markdown(s, [], {"seed": 6})
    assert "Second look: which side was wrong" in md and "| the checker | 1 |" in md and "| the analysts' codes (wrong or missed a label) | 1 |" in md
    clean = hc.score(items, _judg(items, lambda it, i: it.auto[i - 1]), n_boot=50)
    assert "Second look" not in hc.to_markdown(clean, [], {"seed": 6}) and clean["annotation"]["disagreements"] == 0


def test_the_hand_written_section_survives_a_new_scoring():
    nl = chr(10)
    first = hc.keep_manual_section("# generated tables" + nl, None)
    assert first.endswith(hc.MANUAL_MARKER + nl)
    edited = first + nl + "My interpretation, written by hand." + nl
    again = hc.keep_manual_section("# generated tables, new numbers" + nl, edited)
    assert again.startswith("# generated tables, new numbers") and "My interpretation, written by hand." in again and again.count(hc.MANUAL_MARKER) == 1
