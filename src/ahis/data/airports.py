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

UNRESOLVED_CODES = {"ZZZ", "ZZZZ", "UNK", "UNKN"}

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
    """'ORD.Airport' -> ('ORD', 'Airport'). A value with no '.' has an empty type.

    Real exports are NOT consistently "CODE.Type" - confirmed 2026-10-14 across a multi-year
    pull (2017-2021): some rows carry a descriptive word prefix before the code, e.g.
    "Airport ANC.Airport" or "ATC Facility Y90.TRACON", not just "ANC.Airport"/"Y90.TRACON".
    Taking everything before the "." as the code (the original approach) misparsed every
    prefixed row - including real resolved airports - as unresolved, which silently wrecked the
    sparsity numbers (3.6% "resolved" instead of the real ~20%+). Fix: the code is the LAST
    whitespace-separated token before the ".", not the whole prefix.
    """
    s = str(value or "").strip()
    if not s:
        return "", ""
    parts = s.split(".", 1)
    left = parts[0].strip()
    tokens = left.split()
    code = tokens[-1].strip().upper() if tokens else ""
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


# FAA region pooling (D-4 override, 2026-10-19): the first full-pull sparsity report came back
# NO-GO with 1/600 viable (airport x category) series - even our busiest mapped airport (DEN,
# 281 reports over 8 years) cannot support one category's monthly series alone. Pooling into FAA's
# 9 geographic regions keeps a spatial dimension (so the forecast still says "where", not just
# "nationally") while giving each series ~10x the volume of a single airport. Only the regions
# that actually appear among our resolved airports are used; extend as new airports show up.
FAA_REGIONS = {
    "Eastern": {
        "NY", "NJ", "PA", "MD", "VA", "WV", "DE", "DC",
    },
    "New England": {
        "MA", "ME", "NH", "VT", "RI", "CT",
    },
    "Great Lakes": {
        "IL", "MI", "MN", "WI", "ND", "SD", "OH", "IN",
    },
    "Central": {
        "IA", "KS", "MO", "NE",
    },
    "Southern": {
        "GA", "FL", "NC", "SC", "TN", "KY", "AL", "MS",
    },
    "Southwest": {
        "TX", "NM", "OK", "AR", "LA",
    },
    "Northwest Mountain": {
        "WA", "OR", "ID", "MT", "WY", "UT", "CO",
    },
    "Western-Pacific": {
        "CA", "AZ", "NV", "HI",
    },
    "Alaskan": {
        "AK",
    },
}

# Airport code -> 2-letter state, for the ~50 busiest airports in our ASRS pull (by report
# count, 2018-2025). Add to this as new high-volume airports show up in later taxonomy runs.
AIRPORT_STATE = {
    "ORD": "IL", "MDW": "IL", "DEN": "CO", "ASE": "CO", "EWR": "NJ", "TEB": "NJ",
    "SFO": "CA", "SJC": "CA", "OAK": "CA", "LAX": "CA", "SNA": "CA", "VNY": "CA",
    "BUR": "CA", "ONT": "CA", "SAN": "CA", "IAH": "TX", "HOU": "TX", "DAL": "TX",
    "DFW": "TX", "ELP": "TX", "SAT": "TX", "AUS": "TX", "LGA": "NY", "JFK": "NY",
    "CLT": "NC", "DCA": "VA", "IAD": "VA", "ROA": "VA", "ATL": "GA", "PHL": "PA",
    "PIT": "PA", "BOS": "MA", "PHX": "AZ", "MIA": "FL", "MCO": "FL", "FLL": "FL",
    "TPA": "FL", "LAS": "NV", "RNO": "NV", "SEA": "WA", "BFI": "WA", "BWI": "MD",
    "DTW": "MI", "BNA": "TN", "MEM": "TN", "SLC": "UT", "HNL": "HI", "SDF": "KY",
    "ABQ": "NM", "MSP": "MN",
    # D-4 override (2026-10-19), 2nd pass: extended past the original top-50 to pull real volume
    # out of the catch-all "Other" bucket, which came back as the single biggest pooled group.
    # Clear international codes (Mexico City, Toronto, Tel Aviv, Nassau, Cancun, ...) and
    # non-airport ASRS placeholders (ZZZ-prefixed) are deliberately left unmapped - they stay in
    # "Other" rather than being guessed into a US region.
    "CVG": "OH", "PDX": "OR", "IND": "IN", "BOI": "ID", "LGB": "CA", "BJC": "CO",
    "CHO": "VA", "RDU": "NC", "APA": "CO", "STL": "MO", "TUS": "AZ", "HPN": "NY",
    "AVL": "NC", "ANC": "AK", "PDK": "GA", "MRY": "CA", "CLE": "OH", "SQL": "CA",
    "FXE": "FL", "BHM": "AL", "SMF": "CA", "RIC": "VA", "SAV": "GA", "MFR": "OR",
    "MCI": "MO", "PBI": "FL", "UNV": "PA", "SYR": "NY", "JAC": "WY", "MKE": "WI",
    "SDL": "AZ", "SMO": "CA", "PAE": "WA", "MYF": "CA", "CMH": "OH", "DVT": "AZ",
    "SBA": "CA", "VNC": "CA", "RSW": "FL", "JYO": "VA", "MSY": "LA", "IWA": "AZ",
    "SGU": "UT", "SRQ": "FL", "ORF": "VA", "PAO": "CA", "PWM": "ME", "SBP": "CA",
    "OGG": "HI", "DSM": "IA", "MSO": "MT",
}

_STATE_TO_REGION = {state: region for region, states in FAA_REGIONS.items() for state in states}


def faa_region(code: str) -> str:
    """FAA region for an airport code, or 'Other' if unknown (D-4 override, 2026-10-19)."""
    state = AIRPORT_STATE.get(str(code or "").strip().upper())
    return _STATE_TO_REGION.get(state, "Other")
