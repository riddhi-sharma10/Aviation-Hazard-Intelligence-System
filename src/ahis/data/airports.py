"""Airport-code helpers.

ASRS "Locale Reference" values look like "ORD.Airport" (code + type). ASRS uses "ZZZ" for
airports it does not identify (VERIFY on the first real export: this is our understanding, and
if ZZZ is very common it directly hurts forecasting sparsity, so scripts/sparsity_report.py
prints the share of reports with a resolved airport).

BTS uses 3-letter IATA/FAA codes. NOAA/ASOS stations are usually keyed by ICAO ("KORD") or a
station ID. Manya owns the final mapping table (docs/decisions.md, D-9); the guess below only
handles the common contiguous-US case and must be checked.
"""

from __future__ import annotations

import re

US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY", "PR", "VI", "GU", "AS", "MP",
}

UNRESOLVED_CODES = {"ZZZ", "UNK", "UNKN"}

# Well-known non-contiguous airports, where "K" + code is wrong. Extend as needed.
ICAO_OVERRIDES = {
    "ANC": "PANC",
    "FAI": "PAFA",
    "HNL": "PHNL",
    "OGG": "PHOG",
    "KOA": "PHKO",
    "LIH": "PHLI",
    "SJU": "TJSJ",
}


def parse_locale(value) -> tuple[str, str]:
    """'ORD.Airport' -> ('ORD', 'Airport'). A value with no '.' has an empty type."""
    s = str(value or "").strip()
    if not s:
        return "", ""
    parts = s.split(".", 1)
    code = parts[0].strip().upper()
    typ = parts[1].strip().title() if len(parts) > 1 else ""
    return code, typ


def is_airport_resolved(code: str, typ: str) -> bool:
    """True if the locale is a specific airport (not ZZZ, not an ARTCC/TRACON/navaid)."""
    if not code or code in UNRESOLVED_CODES:
        return False
    if re.fullmatch(r"[A-Z0-9]{3,4}", code) is None:
        return False
    return typ.lower() in ("", "airport")


def is_us_state(state: str) -> bool:
    return str(state or "").strip().upper() in US_STATE_CODES


def icao_guess(code: str) -> str | None:
    """Best-effort ICAO for a US FAA/IATA code. Returns None if we cannot guess."""
    code = (code or "").strip().upper()
    if code in ICAO_OVERRIDES:
        return ICAO_OVERRIDES[code]
    if len(code) == 4 and code.startswith("K"):
        return code
    if len(code) == 3 and code.isalpha():
        return "K" + code
    return None
