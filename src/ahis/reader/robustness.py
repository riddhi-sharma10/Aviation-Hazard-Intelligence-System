"""Phase 4: robustness audit of the trained reader. Rule-based, seeded, free (no model, no API).

Three kinds of edit that should NOT change which labels a report deserves:
  reword   - swap common words for plain synonyms ("aircraft" -> "airplane", "noticed" -> "observed")
  entities - swap details that do not matter for the cause: runway numbers, 5-letter waypoint/fix names
  typos    - transpose two inner letters in about 5% of longer words (a hurried keyboard)
`all` applies the three together. The audit measures how often the reader's labels change (flip rate) and what
happens to F1 against the ASRS codes. It is a SMALL, hand-written test, not an adversarial attack: a low flip rate
here does not prove the reader is robust to every rewording.
"""

from __future__ import annotations

import random
import re
import string

SYNONYMS = {
    "aircraft": "airplane", "approximately": "about", "noticed": "observed", "returned": "went back", "requested": "asked", "informed": "told",
    "advised": "told", "attempted": "tried", "initiated": "started", "continued": "kept going",
    "immediately": "right away", "subsequently": "afterwards", "assistance": "help", "indicated": "showed",
    "experienced": "had", "received": "got", "completed": "finished", "commenced": "began",
    "terminated": "ended", "utilized": "used", "decided": "chose", "believe": "think", "currently": "now",
    "additionally": "also", "prior to": "before", "in order to": "to", "due to": "because of",
    "a few": "several", "very": "quite", "large": "big",
}
# 5-letter all-caps tokens that are acronyms, not fix names: never swapped
ACRONYMS = {"EICAS", "NOTAM", "ACARS", "ATIS", "TCAS", "ECAM", "ASRS", "AWOS", "ASOS", "METAR", "FLAPS", "OXYGEN",
            "CHECK", "ALTN", "HAZMAT", "UNICOM", "GPWS", "EGPWS", "ADSB", "NOTAC", "TRACON", "GROUND", "TOWER"}


def _case(orig: str, new: str) -> str:
    return new.capitalize() if orig[:1].isupper() else new


_REWORD = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(SYNONYMS, key=len, reverse=True)) + r")\b",
                     re.IGNORECASE)


def reword(text: str, seed: int = 0) -> str:
    """One pass, so a replacement is never re-replaced."""
    return _REWORD.sub(lambda m: _case(m.group(0), SYNONYMS[m.group(0).lower()]), text)


def _fake_fix(rng: random.Random) -> str:
    v, c = "AEIOU", "BCDFGHJKLMNPRSTVWZ"
    return rng.choice(c) + rng.choice(v) + rng.choice(c) + rng.choice(c) + rng.choice(v + c)


def swap_entities(text: str, seed: int = 0) -> str:
    rng = random.Random(seed)
    seen: dict[str, str] = {}

    def runway(m: re.Match) -> str:
        key = m.group(2)
        if key not in seen:
            seen[key] = f"{rng.choice([n for n in range(1, 37) if str(n) != re.sub(r'[LRC]', '', key)]):d}" \
                        + (key[-1] if key[-1] in "LRC" else "")
        return f"{m.group(1)}{seen[key]}"

    out = re.sub(r"\b([Rr]unways? )(\d{1,2}[LRC]?)\b", runway, text)

    def fix(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ACRONYMS or len(set(tok)) == 1:      # also leaves the "ZZZZZ" anonymiser alone
            return tok
        if tok not in seen:
            seen[tok] = _fake_fix(rng)
        return seen[tok]

    return re.sub(r"\b[A-Z]{5}\b", fix, out)


def typos(text: str, seed: int = 0, rate: float = 0.05) -> str:
    rng = random.Random(seed)

    def word(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 5 or not w.isalpha() or rng.random() > rate:
            return w
        i = rng.randrange(1, len(w) - 2)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]

    return re.sub(r"[A-Za-z]+", word, text)


PERTURBATIONS = {
    "reword": reword,
    "entities": swap_entities,
    "typos": typos,
    "all": lambda t, seed=0: typos(swap_entities(reword(t, seed), seed), seed),
}


def flip_stats(before: list[dict[str, set[str]]], after: list[dict[str, set[str]]], axis: str) -> dict:
    """Per-report: did the predicted label set change at all, and how many single labels were added or dropped."""
    changed = [int(set(b[axis]) != set(a[axis])) for b, a in zip(before, after)]
    edits = [len(set(b[axis]) ^ set(a[axis])) for b, a in zip(before, after)]
    return {"changed": changed, "edits": edits}
