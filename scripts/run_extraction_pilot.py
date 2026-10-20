"""Phase 0 / D-5: the 200-report extraction pilot.

This is NOT model training. Nothing gets fine-tuned or saved. Each report does one or two plain
inference calls to an already-trained LLM ("read this narrative, extract these labels"), and the
result is scored against labels ASRS's own human analysts already assigned (D-2) - this measures
whether prompting an off-the-shelf model is good enough, not whether a model is learnable.

Two providers are supported (pick with --provider or the PILOT_PROVIDER env var):

  gemini     DEFAULT. Google AI Studio free tier - no credit card, no billing account needed.
             Get a free key at https://aistudio.google.com/apikey and:
                 export GEMINI_API_KEY=...

  anthropic  Claude Haiku 5.5, the model actually decided in D-5. Real (tiny) cost - see
             scripts/estimate_cost.py for the current estimate (~Rs 10 for 200 reports).
                 export ANTHROPIC_API_KEY=...

Usage:
    python scripts/run_extraction_pilot.py --n 200
    python scripts/run_extraction_pilot.py --n 200 --provider anthropic

Resumable like scripts/load_bts.py: records already written to --out-records are skipped on a
re-run, so a rate-limit or network hiccup partway through just means running the same command
again. Writes:
    data/processed/pilot_records.jsonl   one extraction record per report (schema v1.0)
    data/processed/pilot_report.md       F1 against ASRS's own gold labels, per axis, with CIs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis import schema as schema_mod  # noqa: E402
from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.eval import metrics  # noqa: E402

AXES = ["anomaly", "contributing_factor", "primary_problem", "human_factor"]
# clean-table column name differs from the axis name for three of the four axes
GOLD_COLUMN = {"anomaly": "anomaly", "contributing_factor": "contributing_factors",
              "primary_problem": "primary_problem", "human_factor": "human_factors"}


# ---------------------------------------------------------------- prompts

def build_prompt(narrative: str, tax: dict) -> str:
    axis_lines = [f'- "{axis}": choose ONLY from {json.dumps(taxonomy.axis_labels(axis, tax))}'
                  for axis in AXES]
    return f"""You are analyzing a NASA ASRS aviation safety incident narrative. Identify which labels
apply on each axis below, using ONLY the exact label strings given - never invent a new one, and
leave an axis's list empty if nothing in the narrative supports a label on it.

{chr(10).join(axis_lines)}

For every label you assign, give "evidence": the exact sentence or clause from the narrative that
supports it.

Narrative:
\"\"\"{narrative}\"\"\"

Respond with ONLY valid JSON, no markdown fences, no commentary, in exactly this shape:
{{
  "airport_guess": "<ICAO/IATA code, or null>",
  "flight_phase_guess": "<string, or null>",
  "factors": [
    {{"axis": "anomaly|contributing_factor|primary_problem|human_factor", "label": "<exact label>", "evidence": "<sentence from narrative>"}}
  ]
}}"""


def build_verify_prompt(narrative: str, factors: list[dict]) -> str:
    claims = [{"i": i, "axis": f["axis"], "label": f["label"], "evidence": f["evidence"]}
              for i, f in enumerate(factors)]
    return f"""You are fact-checking label claims against an aviation incident narrative. For each
claim, judge whether the quoted "evidence" genuinely appears in (or fairly paraphrases) the
narrative and actually supports the label.

Narrative:
\"\"\"{narrative}\"\"\"

Claims:
{json.dumps(claims, indent=2)}

Respond with ONLY valid JSON: a list with one entry per claim index:
[{{"i": <int>, "score": <0 to 1>, "verdict": "supported"|"weak"|"unsupported"}}]"""


# ---------------------------------------------------------------- providers (stdlib only, no extra deps)

def _post_json(url: str, body: dict, headers: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} from {url.split('?')[0]}: {e.read()[:500]!r}") from e


def call_gemini(prompt: str, model: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY - free key at https://aistudio.google.com/apikey")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    data = _post_json(url, body, {"Content-Type": "application/json"})
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_anthropic(prompt: str, model: str) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("Set ANTHROPIC_API_KEY")
    url = "https://api.anthropic.com/v1/messages"
    body = {"model": model, "max_tokens": 2000, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}
    data = _post_json(url, body, headers)
    return data["content"][0]["text"]


PROVIDERS = {"gemini": (call_gemini, "gemini-2.5-flash"),
             "anthropic": (call_anthropic, "claude-haiku-5-5")}


def _extract_json(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError(f"No JSON found in model output: {text[:200]!r}")
    return json.loads(m.group(0))


def call_llm(provider: str, prompt: str, model: str | None, retries: int = 3):
    fn, default_model = PROVIDERS[provider]
    model = model or default_model
    last_err = None
    for attempt in range(retries):
        try:
            return _extract_json(fn(prompt, model)), model
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")


# ---------------------------------------------------------------- one report

def extract_one(acn: str, month: str, narrative: str, provider: str, model: str | None,
                tax: dict, do_verify: bool) -> dict:
    out, used_model = call_llm(provider, build_prompt(narrative, tax), model)
    factors = []
    for f in out.get("factors", []) or []:
        axis, label, ev = f.get("axis"), f.get("label"), str(f.get("evidence", ""))
        if axis in tax["axes"] and label in tax["axes"][axis]["labels"]:
            factors.append({"axis": axis, "label": label, "evidence": ev})
        # silently drop hallucinated axis/label combos rather than fail the whole record

    if do_verify and factors:
        v, _ = call_llm(provider, build_verify_prompt(narrative, factors), used_model)
        by_i = {int(item["i"]): item for item in v if "i" in item}
        for i, f in enumerate(factors):
            vi = by_i.get(i, {})
            f["verification"] = {"score": float(vi.get("score", 0.5)), "verdict": vi.get("verdict", "weak")}
    else:
        for f in factors:
            f["verification"] = {"score": 0.5, "verdict": "weak"}  # unverified placeholder, no 2nd call

    return {
        "schema_version": "1.0", "acn": str(acn), "month": month,
        "airport": out.get("airport_guess") or None,
        "flight_phase": out.get("flight_phase_guess") or None,
        "anomalies": sorted({f["label"] for f in factors if f["axis"] == "anomaly"}),
        "factors": factors, "model": used_model, "prompt_id": "pilot_v1",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------- scoring + report

def score(records: list[dict], gold_by_acn: dict[str, dict], tax: dict) -> dict:
    per_axis = {}
    for axis in AXES:
        y_true, y_pred = [], []
        for r in records:
            gold = gold_by_acn[r["acn"]]
            y_true.append(gold[axis])
            y_pred.append({f["label"] for f in r["factors"] if f["axis"] == axis})
        per_axis[axis] = metrics.multilabel_prf(y_true, y_pred, labels=taxonomy.axis_labels(axis, tax))

    item_scores = []
    for r in records:
        gold = gold_by_acn[r["acn"]]
        true_all = set().union(*gold.values())
        pred_all = {f["label"] for f in r["factors"]}
        item_scores.append(metrics.item_f1(true_all, pred_all))
    overall_ci = metrics.bootstrap_ci(item_scores) if item_scores else {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    return {"per_axis": per_axis, "overall_item_f1_ci": overall_ci, "n": len(records)}


def write_report(path: Path, result: dict, provider: str, model: str, n_requested: int,
                 n_scored: int, schema_problems: int) -> None:
    lines = ["# Extraction pilot report", "",
             f"Provider: **{provider}** / model: **{model}**  ",
             f"Reports requested: {n_requested}, scored: {n_scored}  ",
             f"Schema-valid records: {n_scored - schema_problems}/{n_scored}  ", "",
             f"## Overall (union of all 4 axes, per-report F1)",
             f"mean item F1 = {result['overall_item_f1_ci']['mean']:.3f} "
             f"(95% CI {result['overall_item_f1_ci']['lo']:.3f}-{result['overall_item_f1_ci']['hi']:.3f})", "",
             "## Per axis (micro)", "", "| axis | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for axis, m in result["per_axis"].items():
        mi = m["micro"]
        support = sum(v["support"] for v in m["per_class"].values())
        lines.append(f"| {axis} | {mi['precision']:.3f} | {mi['recall']:.3f} | {mi['f1']:.3f} | {support} |")
    lines += ["", "Compare this to D-5's assumptions before deciding on a full-corpus run. "
                   "Low F1 means improve the prompt first (try a few-shot / structured-output "
                   "variant), not necessarily switch models.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main

def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--provider", default=os.environ.get("PILOT_PROVIDER", "gemini"), choices=list(PROVIDERS))
    ap.add_argument("--model", default=None, help="override the provider's default model")
    ap.add_argument("--seed", type=int, default=cfg["extraction"]["random_seed"])
    ap.add_argument("--no-verify", action="store_true",
                     help="skip the verification pass (1 LLM call/report instead of 2 - faster, "
                          "cheaper, but verification.score/verdict are left as an unverified placeholder)")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between reports, to stay under free-tier rate limits")
    ap.add_argument("--out-records", default="data/processed/pilot_records.jsonl")
    ap.add_argument("--out-report", default="data/processed/pilot_report.md")
    a = ap.parse_args()

    clean_path = resolve(cfg["data"]["clean_path"])
    if not clean_path.exists():
        sys.exit(f"{clean_path} not found - run scripts/load_asrs.py first.")
    df = loader.read_clean(clean_path)
    df = df[df["narrative"].str.strip() != ""].reset_index(drop=True)
    sample = df.sample(n=min(a.n, len(df)), random_state=a.seed).reset_index(drop=True)

    tax = taxonomy.load_taxonomy()
    gold_by_acn = {}
    for _, row in sample.iterrows():
        gold_by_acn[str(row["acn"])] = {
            axis: taxonomy.canonicalize(axis, row[GOLD_COLUMN[axis]], tax) for axis in AXES
        }

    out_records = resolve(a.out_records)
    out_records.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_records.exists():
        with open(out_records, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[rec["acn"]] = rec
        print(f"Found existing {out_records} with {len(done)} report(s) already extracted - resuming.")

    todo = sample[~sample["acn"].astype(str).isin(done)]
    print(f"{len(done)} done, {len(todo)} to go this run (provider={a.provider}, "
          f"verify={'off' if a.no_verify else 'on'}).")

    model_used = a.model or PROVIDERS[a.provider][1]
    with open(out_records, "a", encoding="utf-8") as f:
        for i, (_, row) in enumerate(todo.iterrows()):
            acn, month, narrative = str(row["acn"]), row["month"], row["narrative"]
            try:
                rec = extract_one(acn, month, narrative, a.provider, a.model, tax, not a.no_verify)
            except Exception as e:  # noqa: BLE001
                print(f"  [{i+1}/{len(todo)}] ACN {acn}: FAILED - {e}")
                continue
            model_used = rec["model"]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  [{i+1}/{len(todo)}] ACN {acn}: {len(rec['factors'])} factor(s) extracted")
            if i + 1 < len(todo):
                time.sleep(a.sleep)

    with open(out_records, "r", encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f if line.strip()]
    scored_records = [r for r in all_records if r["acn"] in gold_by_acn]

    schema_problems = sum(1 for r in scored_records if schema_mod.validate_record(r, tax))
    if schema_problems:
        print(f"\n{schema_problems}/{len(scored_records)} record(s) have schema/label problems "
              "(see schema_mod.validate_record) - included in scoring anyway, just flagged.")

    if not scored_records:
        print("\nNo records to score yet (every call failed, or --n 0). Nothing written to the report.")
        return

    result = score(scored_records, gold_by_acn, tax)
    out_report = resolve(a.out_report)
    write_report(out_report, result, a.provider, model_used, a.n, len(scored_records), schema_problems)
    print(f"\nWrote {out_records} ({len(all_records)} total records) and {out_report}.")
    print(f"Overall item F1: {result['overall_item_f1_ci']['mean']:.3f} "
          f"(95% CI {result['overall_item_f1_ci']['lo']:.3f}-{result['overall_item_f1_ci']['hi']:.3f})")


if __name__ == "__main__":
    main()
