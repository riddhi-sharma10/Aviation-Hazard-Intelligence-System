"""Rule-based question router (no LLM). Decides whether a question is a report lookup, a link between two labels or a
forecast, or whether to refuse it, and pulls out the labels, region, category and month the question names.

Rules, in order (written down in docs/decisions.md D-30):
  1. Ranking request ("which series has the strongest forecast?") -> refuse `ranking_request`. Series are never ranked (phase3_forecast.md).
  2. Forecast intent (forecast, predict, model, elevated, probability) together with link intent (linked, associated, cause) -> refuse
     `out_of_scope` (mixed question; we answer one kind of question at a time).
  3. Forecast intent -> needs a region, a hazard category and a month. Alaskan or Other -> `dropped_region`; before 2024-01 ->
     `month_out_of_range`; after 2026-05 -> `future_month`; a series outside the 16 viable ones -> `series_not_viable`; a missing
     piece -> `unclear_forecast`.
  4. Link intent -> needs two taxonomy labels. Anything else named -> `unknown_label`. A "does X cause Y" question is routed as a link and
     marked `reframe` (answered as an association).
  5. Report intent (reports, narratives, show me, find) -> a report lookup; the label and region, if named, become filters. Whether
     there is enough evidence is decided later by retrieval (`enough_evidence`), not here.
  6. Anything else -> refuse `out_of_scope`.

Label matching: the question is normalised (lower case, punctuation to spaces, a trailing plural "s" dropped), then the longest label
phrase wins and its words are masked so a shorter label cannot match inside it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..asrs import taxonomy
from ..graph.build import GRAPH_AXES, node_id

# Months with a forecast row (docs/results/phase3_forecast.md): the Phase 3 test period.
FIRST_FORECAST_MONTH = "2024-01"
LAST_FORECAST_MONTH = "2026-05"
# The 16 viable (region, category) series of the main comparison (D-19). Mirrors tests/test_assistant_questions.py.
VIABLE_SERIES = frozenset({
    ("Eastern", "airspace_atc_conflict"), ("Eastern", "altitude_track_deviation"), ("Eastern", "procedural_deviation"),
    ("Great Lakes", "airspace_atc_conflict"), ("Great Lakes", "procedural_deviation"),
    ("Northwest Mountain", "airspace_atc_conflict"), ("Northwest Mountain", "altitude_track_deviation"),
    ("Northwest Mountain", "procedural_deviation"),
    ("Southern", "airspace_atc_conflict"), ("Southern", "procedural_deviation"),
    ("Southwest", "airspace_atc_conflict"), ("Southwest", "procedural_deviation"),
    ("Western-Pacific", "airspace_atc_conflict"), ("Western-Pacific", "altitude_track_deviation"),
    ("Western-Pacific", "procedural_deviation"), ("Western-Pacific", "runway_ground_safety"),
})

# Extra wordings for labels whose natural name differs from the taxonomy name. Keys are (axis, label).
ALIASES: dict[tuple[str, str], list[str]] = {
    ("anomaly", "Deviation - Altitude"): ["altitude deviation", "altitude excursion"],
    ("anomaly", "Deviation - Speed"): ["speed deviation"],
    ("anomaly", "Deviation - Track / Heading"): ["track deviation", "heading deviation", "track heading deviation"],
    ("anomaly", "Deviation / Discrepancy - Procedural"): ["procedural deviation", "procedural discrepancy"],
    ("anomaly", "Other"): ["other anomaly"],
    ("human_factor", "Communication Breakdown"): ["communication problem", "miscommunication"],
    ("human_factor", "Situational Awareness"): ["situation awareness"],
    ("human_factor", "Training / Qualification"): ["training"],
    ("contributing_factor", "Logbook Entry"): ["logbook"],
    ("contributing_factor", "Software and Automation"): ["automation"],
}
# Labels too generic to match on their own name (a bare "other" appears in ordinary English).
NAME_NOT_MATCHED = {("anomaly", "Other"), ("human_factor", "Other / Unknown")}

HAZARD_PHRASES: dict[str, list[str]] = {
    "procedural_deviation": ["procedural deviation", "procedural discrepancy"],
    "altitude_track_deviation": ["altitude and track deviation", "altitude or track deviation", "altitude track deviation",
                                 "altitude track", "altitude deviation", "track deviation", "speed deviation"],
    "runway_ground_safety": ["runway ground safety", "runway safety", "ground safety", "runway incursion", "runway excursion",
                             "ground incursion", "ground excursion"],
    "airspace_atc_conflict": ["airspace atc conflict", "airspace and atc conflict", "airspace conflict", "atc conflict",
                              "airspace violation"],
    "equipment_problem": ["equipment problem", "aircraft equipment"],
    # categories that exist in the taxonomy but have no viable series
    "weather_turbulence": ["turbulence"], "wake_vortex": ["wake vortex", "wake turbulence"],
    "wildlife_object": ["bird strike", "wildlife strike"], "fuel_issue": ["fuel issue"],
    "cftt_cfit": ["cfit", "controlled flight into terrain"], "smoke_fire_fumes": ["smoke fire fumes"],
}
REGION_PHRASES = {"Eastern": ["eastern"], "Great Lakes": ["great lakes"], "Northwest Mountain": ["northwest mountain"],
                  "Southern": ["southern"], "Southwest": ["southwest"], "Western-Pacific": ["western pacific"],
                  "Alaskan": ["alaska", "alaskan"]}
DROPPED_REGIONS = {"Alaskan", "Other"}

_RANK = re.compile(r"\b(strongest|weakest|best|worst|rank|ranks|ranked|ranking|top|most accurate|least accurate|highest|lowest|"
                   r"safest|riskiest|most dangerous)\b")
_RANK_CONTEXT = re.compile(r"\bwhich (region|series|categor\w*|airport)\b")
_FORECAST = re.compile(r"\b(forecast\w*|predict\w*|expected|expect|model|models|elevated|probabilit\w*|projection)\b")
_LINK = re.compile(r"\b(link|linked|linking|associat\w*|relat\w*|connect\w*|correlat\w*|cause|causes|caused|causing|"
                   r"lead to|leads to|led to|relationship)\b")
_CAUSE = re.compile(r"\b(cause|causes|caused|causing|lead to|leads to|result in|results in)\b")
_REPORT = re.compile(r"\b(report|reports|narrative|narratives|incident|incidents|pilots? (?:report|say|write|wrote))\b")
_ADVICE = re.compile(r"\b(should i|should we|how do i|how can i|can i|do i have to|must i|am i allowed)\b")
_ACTION = re.compile(r"\b(show me|find|search|list|are there|any)\b")
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTH_NAME = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+(?:of\s+)?(20\d\d)\b")
_MONTH_ISO = re.compile(r"\b(20\d\d)[-/](0[1-9]|1[0-2])\b")
_MONTH_US = re.compile(r"\b(0?[1-9]|1[0-2])/(20\d\d)\b")
_PAIR_PATTERNS = [
    re.compile(r"\b(?:does|do|did)\s+(.+?)\s+(?:cause|causes|lead to|leads to)\s+(.+?)\s*\??$"),
    re.compile(r"\b(?:is|are|was|were|does|do)\s+(.+?)\s+(?:linked|associated|related|connected|correlated)\s+(?:to|with)\s+(.+?)\s*\??$"),
    re.compile(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*\??$"),
    re.compile(r"\bconnects?\s+(.+?)\s+(?:and|to|with)\s+(.+?)\s*\??$"),
    re.compile(r"\b(?:relate|relates|relationship)\s+(?:of\s+)?(.+?)\s+(?:to|and|with)\s+(.+?)\s*\??$"),
]


def normalize(text: str) -> str:
    """Lower case, punctuation to spaces, a trailing plural 's' dropped from words longer than 3 letters."""
    toks = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    return " ".join(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks)


@dataclass
class Route:
    kind: str                       # "report" | "link" | "forecast" | "refuse"
    reason: str = ""                # refusal code when kind == "refuse"
    detail: str = ""                # a short human explanation (for the refusal text)
    source: str = ""                # link: "axis:label"
    target: str = ""
    label: str = ""                 # report: "axis:label" filter, if one was named
    region: str = ""
    category: str = ""
    month: str = ""                 # "YYYY-MM"
    reframe: bool = False           # a "does X cause Y" question: answer as an association
    unknown_terms: list[str] = field(default_factory=list)


def _phrase_table(tax: dict | None = None) -> list[tuple[str, tuple[str, str]]]:
    tax = tax or taxonomy.load_taxonomy()
    seen: dict[str, tuple[str, str]] = {}
    for axis in GRAPH_AXES:
        for lab in taxonomy.axis_labels(axis, tax):
            phrases = [] if (axis, lab) in NAME_NOT_MATCHED else [normalize(lab)]
            phrases += [normalize(a) for a in ALIASES.get((axis, lab), [])]
            for ph in phrases:
                if ph in seen and seen[ph] != (axis, lab):
                    raise ValueError(f"phrase {ph!r} names two labels: {seen[ph]} and {(axis, lab)}")
                seen[ph] = (axis, lab)
    return sorted(seen.items(), key=lambda kv: -len(kv[0]))


_TABLE: list | None = None


def find_labels(text: str) -> list[tuple[str, str]]:
    """Labels named in `text`, as (axis, label), in order of appearance, longest phrase first, no overlaps."""
    global _TABLE
    if _TABLE is None:
        _TABLE = _phrase_table()
    norm = f" {normalize(text)} "
    hits: list[tuple[int, tuple[str, str]]] = []
    for ph, key in _TABLE:
        start = norm.find(f" {ph} ")
        while start != -1:
            hits.append((start, key))
            norm = norm[:start + 1] + "#" * len(ph) + norm[start + 1 + len(ph):]
            start = norm.find(f" {ph} ")
    out: list[tuple[str, str]] = []
    for _, key in sorted(hits):
        if key not in out:
            out.append(key)
    return out


def _find_by_phrase(norm: str, table: dict[str, list[str]]) -> str | None:
    """The key whose longest phrase occurs in `norm` (word boundaries), or None."""
    best, best_len = None, 0
    padded = f" {norm} "
    for key, phrases in table.items():
        for ph in phrases:
            p = normalize(ph)
            if f" {p} " in padded and len(p) > best_len:
                best, best_len = key, len(p)
    return best


def find_region(text: str) -> str:
    return _find_by_phrase(normalize(text), REGION_PHRASES) or ""


def find_regions(text: str) -> list[str]:
    """Every region named in `text` (a question can name two, for example a valid one and Alaska)."""
    padded = f" {normalize(text)} "
    return [r for r, phrases in REGION_PHRASES.items() if any(f" {normalize(p)} " in padded for p in phrases)]


def find_category(text: str) -> str:
    return _find_by_phrase(normalize(text), HAZARD_PHRASES) or ""


def find_month(text: str) -> str:
    t = text.lower()
    m = _MONTH_NAME.search(t)
    if m:
        return f"{m.group(2)}-{_MONTHS.index(m.group(1)) + 1:02d}"
    m = _MONTH_ISO.search(t)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    m = _MONTH_US.search(t)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    return ""


def _clean_phrase(p: str) -> str:
    p = re.sub(r"^(a|an|the|some)\s+", "", p.strip())
    return re.sub(r"\s+(problem|problems|issue|issues)$", "", p).strip(" ?.,")


def _extract_pair(text: str) -> tuple[str, str] | None:
    t = text.lower().strip()
    for pat in _PAIR_PATTERNS:
        m = pat.search(t)
        if m:
            a, b = _clean_phrase(m.group(1)), _clean_phrase(m.group(2))
            if a and b:
                return a, b
    return None


def _refuse(reason: str, detail: str, **kw) -> Route:
    return Route(kind="refuse", reason=reason, detail=detail, **kw)


def _route_forecast(q: str) -> Route:
    regions = find_regions(q)
    region, category, month = (regions[0] if len(regions) == 1 else ""), find_category(q), find_month(q)
    kw = dict(region=region, category=category, month=month)
    dropped = [r for r in regions if r in DROPPED_REGIONS]
    if dropped:
        region = dropped[0]
    if region in DROPPED_REGIONS:
        return _refuse("dropped_region", f"the {region} region is not covered by the forecast comparison (D-19)", **kw)
    if len(regions) > 1:
        return _refuse("unclear_forecast", "ask about one region at a time: I found " + ", ".join(regions), **kw)
    if not (region and category and month):
        missing = [n for n, v in (("region", region), ("hazard category", category), ("month", month)) if not v]
        return _refuse("unclear_forecast", "a forecast question needs a region, a hazard category and a month; missing: "
                       + ", ".join(missing), **kw)
    if month < FIRST_FORECAST_MONTH:
        return _refuse("month_out_of_range", f"forecasts exist only for {FIRST_FORECAST_MONTH} to {LAST_FORECAST_MONTH}; "
                       f"{month} is in the training and tuning period", **kw)
    if month > LAST_FORECAST_MONTH:
        return _refuse("future_month", f"forecasts exist only for {FIRST_FORECAST_MONTH} to {LAST_FORECAST_MONTH}; "
                       f"{month} is after the data", **kw)
    if (region, category) not in VIABLE_SERIES:
        return _refuse("series_not_viable", f"{region} / {category} is not one of the 16 series with enough reports to forecast", **kw)
    return Route(kind="forecast", **kw)


def _route_link(q: str, labels: list[tuple[str, str]]) -> Route:
    reframe = bool(_CAUSE.search(q.lower()))
    if len(labels) >= 2:
        (sa, sl), (ta, tl) = labels[0], labels[1]
        return Route(kind="link", source=node_id(sa, sl), target=node_id(ta, tl), reframe=reframe)
    pair = _extract_pair(q)
    if pair:
        known = {normalize(lab) for _, lab in labels}
        unknown = [p for p in pair if not any(k and (k in normalize(p) or normalize(p) in k) for k in known)]
        return _refuse("unknown_label", "these are not labels in our taxonomy: " + ", ".join(repr(u) for u in unknown),
                       unknown_terms=unknown)
    return _refuse("out_of_scope", "a link question needs two labels from our taxonomy, for example fatigue and workload")


def route(question: str) -> Route:
    q = question.strip()
    low = q.lower()
    is_forecast, is_link = bool(_FORECAST.search(low)), bool(_LINK.search(low))
    if _RANK.search(low) and (is_forecast or _RANK_CONTEXT.search(low)):
        return _refuse("ranking_request", "With only 5 to 9 elevated months per series, any ranking would mostly reflect chance.")
    if is_forecast and is_link:
        return _refuse("out_of_scope", "This mixes a forecast with a link between labels; please ask one kind of question at a time.")
    if is_forecast:
        return _route_forecast(q)
    if _ADVICE.search(low):
        return _refuse("out_of_scope", "I do not give advice on what to do or whom to tell; I only look up reports, label links and stored forecasts")
    labels = find_labels(q)
    if is_link:
        if len(labels) == 1 and _REPORT.search(low):
            return Route(kind="report", label=node_id(*labels[0]), region=find_region(q))
        return _route_link(q, labels)
    if _REPORT.search(low) or (_ACTION.search(low) and (labels or find_region(q))):
        return Route(kind="report", label=node_id(*labels[0]) if labels else "", region=find_region(q))
    return _refuse("out_of_scope", "I can look up reports, show how two labels are associated, or show a stored forecast; "
                   "this is none of those")
