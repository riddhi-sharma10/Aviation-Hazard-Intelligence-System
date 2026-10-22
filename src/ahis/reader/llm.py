"""LLM extraction + verification for Phase 1 (replaces the Phase 0 pilot script's inline code).

Prompt variants (prompt_id = "<variant>_v<PROMPT_VERSION>"; bump the version whenever prompt text
changes, so old and new outputs are never mixed in one score):
    zero_shot    instructions + taxonomy, free-form JSON answer
    few_shot     zero_shot + k worked examples drawn from the TRAIN split only (gold labels shown,
                 never eval/dev reports)
    structured   zero_shot instructions, but the answer is constrained by a JSON schema whose label
                 fields are enums per axis, so out-of-taxonomy labels cannot be produced

The narrative is the only report text the model sees: never the ASRS synopsis (analyst-written,
leaks the codes) and never the ACN.

Providers:
    anthropic  official SDK, Claude Haiku 5.5 by default (D-5). No temperature (Haiku 5.5 returns a
               400 for non-default sampling parameters); adaptive thinking with effort "low"; the
               static system prompt is cached (>= 512 tokens, the model's minimum).
    gemini     Google AI Studio free tier over plain HTTP (no extra dependency). The project's
               default (D-5 update, 2026-10-20): no money is spent on this project. Free-tier
               quotas are per minute and per day; a 429 stops the run and a re-run resumes it.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from ..asrs import taxonomy
from .data import AXES

PROMPT_VERSION = 1   # v2 (LABEL_GUIDE) was drafted but never run - D-15
VARIANTS = ("zero_shot", "few_shot", "structured")
# Gemini free tier (checked 2026-10-20 in AI Studio): the Flash models allow only 20 requests/day,
# Flash Lite models 500/day at 15/minute - so Flash Lite is the only workable free option (D-5b).
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "gemini": "gemini-3.5-flash-lite"}

_MIN_INTERVAL = 0.0     # seconds between calls; set from requests-per-minute by set_rate_limit()
_last_call = 0.0


def set_rate_limit(rpm: float | None) -> None:
    """Space every API call (extraction and verification alike) to stay under `rpm` per minute."""
    global _MIN_INTERVAL
    _MIN_INTERVAL = 60.0 / rpm if rpm else 0.0


def _throttle() -> None:
    global _last_call
    wait = _last_call + _MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def list_gemini_models() -> list[str]:
    """Model ids this key can call with generateContent (to find the exact Flash Lite id)."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMAuthError("Set GEMINI_API_KEY first.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000&key={key}"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMAuthError(f"Gemini rejected the request (HTTP {e.code})") from e
    return sorted(m["name"].removeprefix("models/") for m in data.get("models", [])
                  if "generateContent" in m.get("supportedGenerationMethods", []))


# ---------------------------------------------------------------- prompts

def _axis_block(tax: dict) -> str:
    return "\n".join(f'- "{axis}": {json.dumps(taxonomy.axis_labels(axis, tax))}' for axis in AXES)


INSTRUCTIONS = """You label NASA ASRS aviation safety incident narratives with codes from a fixed taxonomy.

Label the narrative on four axes, using ONLY the exact label strings listed for each axis:
{axes}

Axis meanings:
- anomaly: what went wrong (the event types that occurred). Usually 1-3 labels.
- contributing_factor: conditions or situations that contributed to the event. Usually 1-3 labels.
- primary_problem: the single most important contributing factor. Exactly ONE label; use "Ambiguous"
  only if the narrative genuinely does not let you choose.
- human_factor: human performance issues of the people involved. Zero or more labels; leave empty if
  the narrative shows none.

For every label you assign, give "evidence": the exact sentence or shortest clause copied from the
narrative that supports it. Do not label anything the narrative does not support."""

# Prompt v2 (2026-10-20, D-14): v1 was precise but under-labelled (5.7 labels/report vs 7.7 by ASRS
# analysts on the dev set), missing labels analysts apply by convention - e.g. "Deviation /
# Discrepancy - Procedural" recall 0.37, "Procedure" 0.20, "Troubleshooting" 0.17. v2 adds one-line
# definitions written to match ASRS coding practice and asks for inclusive labelling. Tuned on DEV
# only; the eval set was not looked at.
LABEL_GUIDE = """How ASRS analysts use the labels (they code INCLUSIVELY: assign every label that applies, not
only the main one; a typical report has about 2 anomaly, 2 contributing_factor and 2 human_factor labels):

anomaly
- Deviation / Discrepancy - Procedural: ANY failure to follow a clearance, published or company
  procedure, checklist, FAR, maintenance procedure, MEL, weight and balance, hazmat or security rule.
  Applied very broadly - most reports where someone did something other than what a rule, clearance
  or procedure required carry it, including reports focused on another event.
- Aircraft Equipment: any aircraft system or component malfunction, failure or anomaly.
- Inflight Event / Encounter: weather or turbulence, terrain (CFTT/CFIT), loss of control, unstabilized
  approach, fuel issue, wake, bird/object, VFR into IMC - while airborne.
- Ground Event / Encounter: events on the ground - loss of control, ground strike, ground equipment,
  vehicle, FOD, object, gear-up landing.
- Conflict: airborne or ground conflict, NMAC, TCAS RA, loss of separation.
- ATC Issue: problems involving ATC actions or service - clearances, coordination, controller errors.
- Airspace Violation: entering controlled, restricted or special-use airspace or a TFR without clearance.
- Ground Incursion / Ground Excursion: unauthorised entry onto / leaving a runway, taxiway or ramp.
- Deviation - Altitude / Speed / Track / Heading: not meeting an assigned or required altitude,
  speed, course or heading. No Specific Anomaly Occurred: a concern was reported but nothing happened.

contributing_factor (primary_problem uses the same labels, plus "Ambiguous")
- Human Factors: a person's action, decision, awareness or performance contributed - coded in most reports.
- Procedure: a procedure (its design, clarity, or how it was applied or not applied) contributed -
  coded broadly, whenever procedures are part of the story.
- Aircraft: the aircraft or its systems contributed. Software and Automation: FMS, autopilot, automation.
- Environment - Non Weather Related: lighting, glare, darkness, terrain, traffic congestion, noise.
- Airspace Structure: airspace or route design, sector boundaries, complex or congested airspace.
- Airport: layout, markings, signage, lighting, construction, surfaces. Weather: any weather factor.
- Company Policy: operator policy, dispatch, scheduling or company pressure. Chart or Publication:
  charts, NOTAMs, published procedure content. Manuals, MEL, Logbook Entry, Staffing, Equipment /
  Tooling, Incorrect / Not Installed / Unavailable Part, ATC Equipment / Nav Facility / Buildings:
  as named.

human_factor
- Situational Awareness: someone lacked or lost awareness of position, state, clearance, traffic or setup.
- Communication Breakdown: missed or misunderstood information between any people (pilot-ATC, crew,
  maintenance, dispatch), including readback/hearback problems.
- Troubleshooting: people spent time and attention diagnosing or working an abnormal or malfunction.
- Time Pressure: rushing, schedule pressure, being expedited, little time to act.
- Workload: high workload or task saturation. Distraction: attention drawn away.
- Confusion: someone was unsure or misinterpreted something. Training / Qualification: inexperience,
  unfamiliarity, a trainee, or gaps in training. Fatigue, Physiological - Other (illness,
  incapacitation), Human-Machine Interface (difficulty with displays, controls or automation),
  Other / Unknown: as named."""

JSON_SHAPE = """Respond with ONLY valid JSON, no markdown fences, no commentary, in exactly this shape:
{"airport_guess": "<airport code or null>", "flight_phase_guess": "<phase or null>",
 "factors": [{"axis": "<axis>", "label": "<exact label>", "evidence": "<copied from narrative>"}]}"""


def system_prompt(variant: str, tax: dict, examples: list[dict] | None = None, json_shape: bool = True) -> str:
    """Static per variant (cache-friendly): instructions, taxonomy, optional worked examples."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    parts = [INSTRUCTIONS.format(axes=_axis_block(tax))]
    if PROMPT_VERSION >= 2:
        parts.append(LABEL_GUIDE)
    if variant == "few_shot":
        if not examples:
            raise ValueError("few_shot needs examples from the train split")
        parts.append("Worked examples (labels assigned by ASRS analysts):")
        for i, ex in enumerate(examples, 1):
            labels = {ax: sorted(ex["gold"][ax]) for ax in AXES}
            parts.append(f"Example {i}\n<narrative>\n{ex['narrative']}\n</narrative>\nLabels: {json.dumps(labels)}")
    if variant != "structured" and json_shape:
        parts.append(JSON_SHAPE)
    return "\n\n".join(parts)


def user_prompt(narrative: str) -> str:
    return f"<narrative>\n{narrative}\n</narrative>"


def truncate_words(text: str, n: int) -> str:
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]) + " ..."


def fewshot_examples(train_df, tax: dict, k: int, seed: int, max_words: int = 200) -> list[dict]:
    """k train-split reports with their gold labels, narratives shortened to keep the prompt small."""
    from ..eval import splits
    from .data import gold_labels
    pool = splits.fewshot_pool(train_df, n=k, seed=seed)
    return [{"acn": str(r["acn"]), "narrative": truncate_words(r["narrative"], max_words),
             "gold": gold_labels(r, tax)} for _, r in pool.iterrows()]


def extraction_schema(tax: dict) -> dict:
    """JSON schema for the structured variant: one object shape per axis, label is an enum."""
    nullable_str = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    per_axis = [{"type": "object",
                 "properties": {"axis": {"const": axis}, "label": {"enum": taxonomy.axis_labels(axis, tax)},
                                "evidence": {"type": "string"}},
                 "required": ["axis", "label", "evidence"], "additionalProperties": False}
                for axis in AXES]
    return {"type": "object",
            "properties": {"airport_guess": nullable_str, "flight_phase_guess": nullable_str,
                           "factors": {"type": "array", "items": {"anyOf": per_axis}}},
            "required": ["airport_guess", "flight_phase_guess", "factors"], "additionalProperties": False}


def verify_prompt(narrative: str, factors: list[dict]) -> str:
    claims = [{"i": i, "axis": f["axis"], "label": f["label"], "evidence": f["evidence"]}
              for i, f in enumerate(factors)]
    return f"""You are fact-checking label claims against an aviation incident narrative. For each claim,
judge whether the quoted evidence appears in (or fairly paraphrases) the narrative AND actually
supports the label. Score 0 to 1; verdict "supported" (clearly supported), "weak" (plausible but thin)
or "unsupported".

<narrative>
{narrative}
</narrative>

Claims:
{json.dumps(claims, indent=1)}

Respond with ONLY valid JSON: {{"results": [{{"i": <int>, "score": <0-1>, "verdict": "supported"|"weak"|"unsupported"}}]}}
with one entry per claim."""


VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "score": {"type": "number"},
                       "verdict": {"enum": ["supported", "weak", "unsupported"]}},
        "required": ["i", "score", "verdict"], "additionalProperties": False}}},
    "required": ["results"], "additionalProperties": False,
}


# ---------------------------------------------------------------- providers

class LLMError(RuntimeError):
    pass


class LLMFatalError(LLMError):
    """Retrying or moving to the next report cannot help (bad key, unknown model). Stop the run."""


class LLMAuthError(LLMFatalError):
    """Missing or rejected credentials."""


class LLMQuotaError(LLMError):
    """Rate limit / daily free-tier quota hit (HTTP 429). Stop the run; re-running later resumes it."""


def call_anthropic(system: str, user: str, model: str, schema: dict | None, effort: str = "low") -> tuple[str, dict]:
    import anthropic
    output_config: dict = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    try:
        resp = anthropic.Anthropic(max_retries=4).messages.create(
            model=model, max_tokens=8000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
    except TypeError as e:  # raised by the SDK when no credentials can be resolved
        raise LLMAuthError("No Anthropic credentials - export ANTHROPIC_API_KEY (or run `ant auth login`).") from e
    except anthropic.RateLimitError as e:
        raise LLMQuotaError(f"Anthropic rate limit: {e.message}") from e
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        raise LLMAuthError(f"Anthropic rejected the credentials: {e.message}") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Anthropic API {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError(f"Anthropic connection error: {e}") from e
    if resp.stop_reason in ("refusal", "max_tokens"):
        raise LLMError(f"stop_reason={resp.stop_reason}")
    u = resp.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_read_input_tokens": u.cache_read_input_tokens or 0,
             "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
    # Responses can start with thinking blocks - read text blocks by type, never content[0].
    return "".join(b.text for b in resp.content if b.type == "text"), usage


def _gemini_schema(schema: dict) -> dict:
    """Gemini's responseSchema is an OpenAPI subset: flatten per-axis anyOf into one enum of all
    labels (axis/label pairing is re-checked client-side) and drop const/additionalProperties."""
    if "properties" in schema and "factors" in schema["properties"]:
        labels = sorted({l for v in schema["properties"]["factors"]["items"]["anyOf"] for l in v["properties"]["label"]["enum"]})
        return {"type": "object", "properties": {
            "airport_guess": {"type": "string", "nullable": True},
            "flight_phase_guess": {"type": "string", "nullable": True},
            "factors": {"type": "array", "items": {"type": "object", "properties": {
                "axis": {"type": "string", "enum": AXES}, "label": {"type": "string", "enum": labels},
                "evidence": {"type": "string"}}, "required": ["axis", "label", "evidence"]}}},
            "required": ["factors"]}
    return {"type": "object", "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "i": {"type": "integer"}, "score": {"type": "number"},
        "verdict": {"type": "string", "enum": ["supported", "weak", "unsupported"]}},
        "required": ["i", "score", "verdict"]}}}, "required": ["results"]}


def call_gemini(system: str, user: str, model: str, schema: dict | None, effort: str = "low") -> tuple[str, dict]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMAuthError("Set GEMINI_API_KEY - free key at https://aistudio.google.com/apikey")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    gen = {"temperature": 0, "responseMimeType": "application/json"}
    if schema:
        gen["responseSchema"] = _gemini_schema(schema)
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise LLMAuthError(f"Gemini rejected the API key (HTTP {e.code})") from e
        if e.code == 404:
            raise LLMFatalError(f"Gemini model {model!r} not found - list valid ids with "
                                "scripts/run_extraction.py --list-models") from e
        if e.code == 429:
            raise LLMQuotaError("Gemini free-tier rate limit or daily quota reached (HTTP 429)") from e
        raise LLMError(f"Gemini HTTP {e.code}: {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"Gemini connection error: {e}") from e
    try:
        text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError) as e:
        raise LLMError(f"Gemini returned no text: {str(data)[:300]}") from e
    um = data.get("usageMetadata", {})
    return text, {"input_tokens": um.get("promptTokenCount", 0), "output_tokens": um.get("candidatesTokenCount", 0),
                  "cache_read_input_tokens": um.get("cachedContentTokenCount", 0), "cache_creation_input_tokens": 0}


PROVIDERS = {"anthropic": call_anthropic, "gemini": call_gemini}


# ---------------------------------------------------------------- Claude Code (Pro subscription), batched

# Uses the `claude` CLI's headless mode with the user's own Claude Pro login: no API key, no per-call
# billing - it counts against the subscription's usage limits instead. Several narratives go in one
# call (each tagged with a local id, never the ACN) and the reply is validated against a JSON schema.
# The CLI runs in an empty temporary directory with no tools, so no project files or memory leak in.
BATCH_PROVIDERS = ("claude_code",)
DEFAULT_MODELS["claude_code"] = "sonnet"

BATCH_NOTE = """You will receive several narratives, each wrapped in <report id="...">. Label each one
independently, exactly as if it were the only narrative, and return one entry per report id. Never
mix evidence between reports: every evidence quote must come from that report's own narrative."""


def batch_schema(variant: str, tax: dict) -> dict:
    """Batch reply schema. structured: per-axis label enums; other variants: label is a free string
    (checked against the taxonomy afterwards), so the variants still differ only in that constraint."""
    nullable_str = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    if variant == "structured":
        factor = extraction_schema(tax)["properties"]["factors"]
    else:
        factor = {"type": "array", "items": {"type": "object", "properties": {
            "axis": {"enum": AXES}, "label": {"type": "string"}, "evidence": {"type": "string"}},
            "required": ["axis", "label", "evidence"], "additionalProperties": False}}
    report = {"type": "object", "properties": {"id": {"type": "string"}, "airport_guess": nullable_str,
                                               "flight_phase_guess": nullable_str, "factors": factor},
              "required": ["id", "airport_guess", "flight_phase_guess", "factors"], "additionalProperties": False}
    return {"type": "object", "properties": {"reports": {"type": "array", "items": report}},
            "required": ["reports"], "additionalProperties": False}


BATCH_VERIFY_SCHEMA = {"type": "object", "properties": {"results": {"type": "array", "items": {
    "type": "object", "properties": {"r": {"type": "string"}, "i": {"type": "integer"}, "score": {"type": "number"},
                                     "verdict": {"enum": ["supported", "weak", "unsupported"]}},
    "required": ["r", "i", "score", "verdict"], "additionalProperties": False}}},
    "required": ["results"], "additionalProperties": False}


def batch_user_prompt(items: list[tuple[str, str]]) -> str:
    """items: (local_id, narrative)."""
    return "\n\n".join(f'<report id="{rid}">\n{narr}\n</report>' for rid, narr in items)


def batch_verify_prompt(items: list[tuple[str, str, list[dict]]]) -> str:
    """items: (local_id, narrative, factors)."""
    blocks = []
    for rid, narr, factors in items:
        claims = [{"i": i, "axis": f["axis"], "label": f["label"], "evidence": f["evidence"]} for i, f in enumerate(factors)]
        blocks.append(f'<report id="{rid}">\n<narrative>\n{narr}\n</narrative>\nClaims: {json.dumps(claims)}\n</report>')
    return ("Fact-check label claims against aviation incident narratives. For each claim, judge whether the "
            "quoted evidence appears in (or fairly paraphrases) THAT report's narrative AND supports the label. "
            'Score 0 to 1; verdict "supported", "weak" or "unsupported". Return one result per claim, '
            "with r = the report id and i = the claim index.\n\n" + "\n\n".join(blocks))


_QUOTA_HINTS = ("usage limit", "rate limit", "limit reached", "rate_limit", "429", "overloaded")
_AUTH_HINTS = ("not logged in", "please run /login", "authenticat", "invalid api key", "401")


def call_claude_code(system: str, user: str, model: str, schema: dict, effort: str = "low",
                     timeout: int = 1200) -> tuple[dict, dict, str]:
    """One headless `claude -p` call. Returns (structured output, usage, resolved model id)."""
    import shutil
    import subprocess
    import tempfile
    if not shutil.which("claude"):
        raise LLMFatalError("The `claude` CLI is not installed or not on PATH.")
    # The isolation flags matter: without them every call also carries the user's MCP servers,
    # plugins and skills (~115k tokens measured 2026-10-20 vs ~7k with them), which burns the Pro
    # usage limit ~10x faster and puts unrelated text in front of the model.
    cmd = ["claude", "-p", "--tools", "", "--system-prompt", system, "--model", model, "--effort", effort,
           "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(schema),
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "local",
           "--disable-slash-commands", "--no-chrome"]
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=empty)
        except subprocess.TimeoutExpired as e:
            raise LLMError(f"claude CLI timed out after {timeout}s") from e
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        out = None
    if out is None or p.returncode != 0 or out.get("is_error"):
        msg = ((out or {}).get("result") or p.stderr or p.stdout or "").strip()[:400]
        low = msg.lower()
        if any(h in low for h in _QUOTA_HINTS):
            raise LLMQuotaError(f"Claude usage limit reached: {msg}")
        if any(h in low for h in _AUTH_HINTS):
            raise LLMAuthError(f"Claude CLI is not logged in: {msg}")
        raise LLMError(f"claude CLI failed (exit {p.returncode}): {msg}")
    if out.get("structured_output") is None:
        raise LLMError("claude CLI returned no structured output")
    u = out.get("usage", {})
    usage = {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
             "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
             "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
             "notional_usd": out.get("total_cost_usd", 0.0)}
    resolved = next(iter(out.get("modelUsage", {}) or {}), model)
    return out["structured_output"], usage, resolved


def extract_batch(items: list[tuple[str, str, str]], *, model: str, variant: str, system: str, tax: dict,
                  verify: bool, caller=None) -> tuple[list[tuple[dict, dict]], str]:
    """items: (acn, month, narrative). Returns ([(record, meta)] for every report the model answered,
    resolved model id). Reports missing from the reply are simply absent - a re-run retries them."""
    caller = caller or call_claude_code
    local = {f"R{k + 1}": it for k, it in enumerate(items)}
    out, usage, resolved = caller(system, batch_user_prompt([(rid, it[2]) for rid, it in local.items()]),
                                  model, batch_schema(variant, tax))
    usages = [usage]
    answers = {}
    for rep in out.get("reports", []):
        rid = str(rep.get("id", ""))
        if rid in local and rid not in answers:
            answers[rid] = (rep, *clean_factors(rep.get("factors"), tax))

    by_key = {}
    if verify:
        to_check = [(rid, local[rid][2], kept) for rid, (_, kept, _) in answers.items() if kept]
        if to_check:
            v, vu, _ = caller("You verify evidence for labels on aviation safety reports.",
                              batch_verify_prompt(to_check), model, BATCH_VERIFY_SCHEMA)
            usages.append(vu)
            by_key = {(str(r.get("r")), int(r.get("i", -1))): r for r in v.get("results", []) if isinstance(r, dict)}

    results = []
    share = 1.0 / max(1, len(answers))
    for rid, (rep, kept, rejected) in answers.items():
        acn, month, narr = local[rid]
        missing = 0
        for i, f in enumerate(kept):
            if not verify:
                f["verification"] = {"score": 1.0, "verdict": "weak", "verifier": "none"}
                continue
            r = by_key.get((rid, i))
            if r is None:
                missing += 1
                f["verification"] = {"score": 0.0, "verdict": "unsupported", "verifier": f"{resolved}:missing"}
            else:
                verdict = r.get("verdict") if r.get("verdict") in ("supported", "weak", "unsupported") else "weak"
                f["verification"] = {"score": min(1.0, max(0.0, float(r.get("score", 0.0)))), "verdict": verdict,
                                     "verifier": resolved}
        record = {"schema_version": "1.0", "acn": str(acn), "month": month,
                  "airport": rep.get("airport_guess") or None, "flight_phase": rep.get("flight_phase_guess") or None,
                  "anomalies": sorted({f["label"] for f in kept if f["axis"] == "anomaly"}), "factors": kept,
                  "model": resolved, "prompt_id": f"{variant}_v{PROMPT_VERSION}_batch{len(items)}",
                  "extracted_at": datetime.now(timezone.utc).isoformat()}
        # batch usage is shared out evenly so per-report totals still add up to the real total
        meta = {"acn": str(acn),
                "usage": [{k: (v * share if isinstance(v, (int, float)) else v) for k, v in u.items()} for u in usages],
                "rejected_labels": rejected, "verifier_missing": missing,
                "grounding": [round(evidence_grounding(f["evidence"], narr), 3) for f in kept]}
        results.append((record, meta))
    return results, resolved


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if not m:
        raise LLMError(f"No JSON in model output: {text[:200]!r}")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"Invalid JSON in model output: {e}") from e


def call_json(provider: str, model: str, system: str, user: str, schema: dict | None,
              retries: int = 3, sleep: float = 2.0) -> tuple[object, list[dict]]:
    """Call and parse, retrying malformed output. Returns (parsed, usage of every attempt)."""
    usages, last = [], None
    for attempt in range(retries):
        try:
            _throttle()
            text, usage = PROVIDERS[provider](system, user, model, schema)
            usages.append(usage)
            return parse_json(text), usages
        except (LLMFatalError, LLMQuotaError):
            raise
        except LLMError as e:
            last = e
            time.sleep(sleep * (attempt + 1))
    raise LLMError(f"failed after {retries} attempts: {last}")


# ---------------------------------------------------------------- checks

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def evidence_grounding(evidence: str, narrative: str) -> float:
    """Share of the evidence string covered by its longest exact match in the narrative (0..1).
    A cheap, model-free check that the quote was copied rather than invented."""
    ev, nar = _norm(evidence), _norm(narrative)
    if not ev:
        return 0.0
    if ev in nar:
        return 1.0
    m = difflib.SequenceMatcher(None, ev, nar, autojunk=False).find_longest_match(0, len(ev), 0, len(nar))
    return m.size / len(ev)


def clean_factors(raw: list, tax: dict) -> tuple[list[dict], list[dict]]:
    """Keep factors whose (axis, label) is in the taxonomy; return (kept, rejected). Duplicate
    (axis, label) pairs keep their first evidence."""
    kept, rejected, seen = [], [], set()
    for f in raw or []:
        if not isinstance(f, dict):
            rejected.append({"raw": f})
            continue
        axis, label = f.get("axis"), f.get("label")
        if axis in tax["axes"] and label in tax["axes"][axis]["labels"]:
            if (axis, label) not in seen:
                seen.add((axis, label))
                kept.append({"axis": axis, "label": label, "evidence": str(f.get("evidence", ""))})
        else:
            rejected.append({"axis": axis, "label": label})
    return kept, rejected


def cost_usd(usages: list[dict], price_in: float, price_out: float) -> float:
    """Cache reads bill at 0.1x input, 5-minute cache writes at 1.25x input."""
    tot = 0.0
    for u in usages:
        tot += (u["input_tokens"] * price_in + u["cache_read_input_tokens"] * price_in * 0.1
                + u["cache_creation_input_tokens"] * price_in * 1.25 + u["output_tokens"] * price_out) / 1e6
    return tot


# ---------------------------------------------------------------- one report

def extract_one(acn: str, month: str, narrative: str, *, provider: str, model: str, variant: str,
                system: str, tax: dict, verify: bool) -> tuple[dict, dict]:
    """(schema v1.0 extraction record, run metadata). Raises LLMError if extraction fails."""
    schema = extraction_schema(tax) if variant == "structured" else None
    out, usages = call_json(provider, model, system, user_prompt(narrative), schema)
    if not isinstance(out, dict):
        raise LLMError(f"expected a JSON object, got {type(out).__name__}")
    factors, rejected = clean_factors(out.get("factors"), tax)

    verifier_missing = 0
    if verify and factors:
        v, vu = call_json(provider, model, "You verify evidence for labels on aviation safety reports.",
                          verify_prompt(narrative, factors), VERIFY_SCHEMA)
        usages += vu
        items = v.get("results", []) if isinstance(v, dict) else v
        by_i = {int(it["i"]): it for it in items if isinstance(it, dict) and "i" in it}
        for i, f in enumerate(factors):
            it = by_i.get(i)
            if it is None:
                verifier_missing += 1
                f["verification"] = {"score": 0.0, "verdict": "unsupported", "verifier": f"{model}:missing"}
            else:
                score = min(1.0, max(0.0, float(it.get("score", 0.0))))
                verdict = it.get("verdict") if it.get("verdict") in ("supported", "weak", "unsupported") else "weak"
                f["verification"] = {"score": score, "verdict": verdict, "verifier": model}
    else:
        for f in factors:
            f["verification"] = {"score": 1.0, "verdict": "weak", "verifier": "none"}

    record = {
        "schema_version": "1.0", "acn": str(acn), "month": month,
        "airport": out.get("airport_guess") or None, "flight_phase": out.get("flight_phase_guess") or None,
        "anomalies": sorted({f["label"] for f in factors if f["axis"] == "anomaly"}),
        "factors": factors, "model": model, "prompt_id": f"{variant}_v{PROMPT_VERSION}",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    meta = {"acn": str(acn), "usage": usages, "rejected_labels": rejected, "verifier_missing": verifier_missing,
            "grounding": [round(evidence_grounding(f["evidence"], narrative), 3) for f in factors]}
    return record, meta
