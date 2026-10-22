"""Extractor tests with a fake provider - no network, no API key, no real reports."""

import json

import pandas as pd
import pytest

from ahis.asrs import taxonomy
from ahis.reader import llm
from ahis.schema import validate_record

NARR = "SYNTHETIC. We were tired after a long duty day. Severe turbulence on descent. We overshot 11000 ft."


def test_system_prompts_cover_taxonomy_and_variants():
    tax = taxonomy.load_taxonomy()
    zs = llm.system_prompt("zero_shot", tax)
    assert all(lab in zs for ax in tax["axes"] for lab in tax["axes"][ax]["labels"])
    assert "Respond with ONLY valid JSON" in zs
    assert "Respond with ONLY valid JSON" not in llm.system_prompt("structured", tax)
    with pytest.raises(ValueError):
        llm.system_prompt("few_shot", tax)
    ex = [{"acn": "1", "narrative": "SYNTHETIC example", "gold": {ax: set() for ax in llm.AXES}}]
    assert "Worked examples" in llm.system_prompt("few_shot", tax, ex)
    with pytest.raises(ValueError):
        llm.system_prompt("nope", tax)


def test_prompts_never_include_synopsis_or_acn():
    tax = taxonomy.load_taxonomy()
    up = llm.user_prompt(NARR)
    assert NARR in up and "synopsis" not in up.lower() and "acn" not in up.lower()
    assert "synopsis" not in llm.system_prompt("zero_shot", tax).lower()


def test_fewshot_examples_come_from_given_frame_and_are_truncated():
    tax = taxonomy.load_taxonomy()
    train = pd.DataFrame([{"acn": str(i), "narrative": "word " * 500, "anomaly": [], "contributing_factors": ["Weather"],
                           "primary_problem": ["Weather"], "human_factors": []} for i in range(10)])
    ex = llm.fewshot_examples(train, tax, k=3, seed=1, max_words=50)
    assert len(ex) == 3 and all(e["acn"] in set(train["acn"]) for e in ex)
    assert len(ex[0]["narrative"].split()) <= 51 and ex[0]["gold"]["primary_problem"] == {"Weather"}


def test_extraction_schema_pairs_axis_with_its_labels():
    tax = taxonomy.load_taxonomy()
    s = llm.extraction_schema(tax)
    variants = s["properties"]["factors"]["items"]["anyOf"]
    assert [v["properties"]["axis"]["const"] for v in variants] == llm.AXES
    assert all(v["additionalProperties"] is False for v in variants) and s["additionalProperties"] is False
    g = llm._gemini_schema(s)
    assert "Fatigue" in g["properties"]["factors"]["items"]["properties"]["label"]["enum"]


def test_parse_json_handles_fences_and_rejects_garbage():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(llm.LLMError):
        llm.parse_json("no json here")


def test_clean_factors_rejects_wrong_axis_and_dedupes():
    tax = taxonomy.load_taxonomy()
    kept, rej = llm.clean_factors([
        {"axis": "human_factor", "label": "Fatigue", "evidence": "a"},
        {"axis": "human_factor", "label": "Fatigue", "evidence": "dup"},
        {"axis": "human_factor", "label": "Weather", "evidence": "wrong axis"},
        {"axis": "made_up", "label": "X"}, "not a dict"], tax)
    assert kept == [{"axis": "human_factor", "label": "Fatigue", "evidence": "a"}]
    assert len(rej) == 3


def test_evidence_grounding():
    assert llm.evidence_grounding("severe   TURBULENCE on descent", NARR) == 1.0
    assert llm.evidence_grounding("the captain was drunk", NARR) < 0.5
    assert llm.evidence_grounding("", NARR) == 0.0


def test_cost_usd_prices_cache_reads_and_writes():
    u = [{"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000,
          "cache_creation_input_tokens": 1_000_000}]
    assert llm.cost_usd(u, 1.0, 2.0) == pytest.approx(1.0 + 2.0 + 0.1 + 1.25)


def fake_provider(responses):
    calls = []

    def call(system, user, model, schema, effort="low"):
        calls.append({"system": system, "user": user, "schema": schema})
        return json.dumps(responses[len(calls) - 1]), {"input_tokens": 100, "output_tokens": 20,
                                                       "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    return call, calls


def test_extract_one_end_to_end_with_verification(monkeypatch):
    tax = taxonomy.load_taxonomy()
    extraction = {"airport_guess": None, "flight_phase_guess": "Descent", "factors": [
        {"axis": "human_factor", "label": "Fatigue", "evidence": "We were tired after a long duty day."},
        {"axis": "anomaly", "label": "Deviation - Altitude", "evidence": "We overshot 11000 ft."},
        {"axis": "anomaly", "label": "Invented Label", "evidence": "x"}]}
    verdicts = {"results": [{"i": 0, "score": 0.95, "verdict": "supported"}]}      # claim 1 skipped
    call, calls = fake_provider([extraction, verdicts])
    monkeypatch.setitem(llm.PROVIDERS, "fake", call)

    rec, meta = llm.extract_one("1", "2024-03", NARR, provider="fake", model="m", variant="structured",
                                system=llm.system_prompt("structured", tax), tax=tax, verify=True)
    assert validate_record(rec, tax) == []
    assert rec["prompt_id"] == f"structured_v{llm.PROMPT_VERSION}" and rec["anomalies"] == ["Deviation - Altitude"]
    assert rec["factors"][0]["verification"]["verdict"] == "supported"
    assert rec["factors"][1]["verification"]["score"] == 0.0          # verifier skipped it -> counted, not 0.5
    assert meta["verifier_missing"] == 1 and len(meta["rejected_labels"]) == 1
    assert meta["grounding"] == [1.0, 1.0] and len(meta["usage"]) == 2
    assert calls[0]["schema"] is not None and NARR in calls[0]["user"]


def test_extract_one_without_verification_is_one_call(monkeypatch):
    tax = taxonomy.load_taxonomy()
    call, calls = fake_provider([{"factors": [{"axis": "human_factor", "label": "Fatigue", "evidence": "tired"}]}])
    monkeypatch.setitem(llm.PROVIDERS, "fake", call)
    rec, meta = llm.extract_one("1", "2024-03", NARR, provider="fake", model="m", variant="zero_shot",
                                system="s", tax=tax, verify=False)
    assert len(calls) == 1 and calls[0]["schema"] is None
    assert rec["factors"][0]["verification"]["verifier"] == "none"


def test_auth_errors_are_not_retried(monkeypatch):
    calls = []

    def no_key(system, user, model, schema, effort="low"):
        calls.append(1)
        raise llm.LLMAuthError("no key")
    monkeypatch.setitem(llm.PROVIDERS, "fake", no_key)
    with pytest.raises(llm.LLMAuthError):
        llm.call_json("fake", "m", "s", "u", None, sleep=0)
    assert len(calls) == 1


def test_quota_errors_stop_immediately(monkeypatch):
    calls = []

    def limited(system, user, model, schema, effort="low"):
        calls.append(1)
        raise llm.LLMQuotaError("429")
    monkeypatch.setitem(llm.PROVIDERS, "fake", limited)
    with pytest.raises(llm.LLMQuotaError):
        llm.call_json("fake", "m", "s", "u", None, sleep=0)
    assert len(calls) == 1


def test_rate_limit_spaces_calls(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    llm.set_rate_limit(60)              # one call per second
    llm._throttle(); llm._throttle()
    llm.set_rate_limit(None)
    assert sleeps and 0.9 < sleeps[-1] <= 1.0


def test_extract_batch_maps_local_ids_back_and_tolerates_missing_reports():
    tax = taxonomy.load_taxonomy()
    items = [("111", "2023-01", "SYNTHETIC. I was very tired."), ("222", "2023-02", "SYNTHETIC. Hydraulic leak."),
             ("333", "2023-03", "SYNTHETIC. Nothing answered for this one.")]
    prompts = []

    def fake(system, user, model, schema):
        prompts.append(user)
        usage = {"input_tokens": 300, "output_tokens": 30, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0, "notional_usd": 0.03}
        if len(prompts) == 1:
            assert "111" not in user and 'id="R1"' in user          # ACNs never reach the model
            return {"reports": [
                {"id": "R1", "airport_guess": None, "flight_phase_guess": None,
                 "factors": [{"axis": "human_factor", "label": "Fatigue", "evidence": "I was very tired."}]},
                {"id": "R2", "airport_guess": "ORD", "flight_phase_guess": "Taxi",
                 "factors": [{"axis": "anomaly", "label": "Aircraft Equipment", "evidence": "Hydraulic leak."},
                             {"axis": "anomaly", "label": "Made Up", "evidence": "x"}]},
                {"id": "R9", "airport_guess": None, "flight_phase_guess": None, "factors": []}]}, usage, "claude-x"
        return {"results": [{"r": "R1", "i": 0, "score": 0.9, "verdict": "supported"}]}, usage, "claude-x"

    results, resolved = llm.extract_batch(items, model="sonnet", variant="structured", system="s", tax=tax,
                                          verify=True, caller=fake)
    recs = {r["acn"]: (r, m) for r, m in results}
    assert resolved == "claude-x" and set(recs) == {"111", "222"}      # R3 missing, R9 ignored
    r1, m1 = recs["111"]
    assert validate_record(r1, tax) == [] and r1["factors"][0]["verification"]["verdict"] == "supported"
    r2, m2 = recs["222"]
    assert r2["airport"] == "ORD" and len(m2["rejected_labels"]) == 1 and m2["verifier_missing"] == 1
    assert m1["grounding"] == [1.0]
    total = sum(u["notional_usd"] for _, m in results for u in m["usage"])
    assert total == pytest.approx(0.06)                                # 2 calls shared across 2 reports
    assert "R2" in prompts[1] or "R1" in prompts[1]
