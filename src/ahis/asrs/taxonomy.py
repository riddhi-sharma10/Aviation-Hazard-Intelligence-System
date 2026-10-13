"""Taxonomy v1: loading, text normalisation, and mapping raw ASRS coded values to our labels."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml

from ..config import ROOT

TAXONOMY_PATH = ROOT / "configs" / "taxonomy_v1.yaml"


def normalize(text) -> str:
    """Lower-case, unify dashes, drop punctuation, and ignore spacing around '/' and '-'.

    This lets "Deviation - Altitude", "Deviation-Altitude" and "Anomaly.Deviation - Altitude : ..."
    all be matched with the same substring test.
    """
    t = str(text).lower().replace("–", "-").replace("—", "-")
    t = re.sub(r"[^a-z0-9/\- ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s*([/\-])\s*", r"\1", t)
    return t


@lru_cache(maxsize=4)
def load_taxonomy(path: str | None = None) -> dict:
    p = Path(path) if path else TAXONOMY_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def axis_labels(axis: str, tax: dict | None = None) -> list[str]:
    tax = tax or load_taxonomy()
    return list(tax["axes"][axis]["labels"])


def canonicalize(axis: str, raw_values: Iterable[str], tax: dict | None = None) -> set[str]:
    """Map raw ASRS values on one axis to canonical labels (longest label wins per value)."""
    tax = tax or load_taxonomy()
    labels = sorted(axis_labels(axis, tax), key=lambda s: -len(normalize(s)))
    norm_labels = [(lab, normalize(lab)) for lab in labels]
    out: set[str] = set()
    for raw in raw_values:
        n = normalize(raw)
        if not n:
            continue
        for lab, nl in norm_labels:
            if nl in n:
                out.add(lab)
                break
    return out


def map_hazard_categories(anomaly_values: Iterable[str], tax: dict | None = None) -> set[str]:
    """Map a report's raw Anomaly values to candidate hazard categories (multi-assignment)."""
    tax = tax or load_taxonomy()
    normed = [n for n in (normalize(v) for v in anomaly_values) if n]
    out: set[str] = set()
    for cat, spec in tax["hazard_categories"].items():
        pats = [normalize(p) for p in spec["match"]]
        if any(p in n for n in normed for p in pats):
            out.add(cat)
    return out


def hazard_category_names(tax: dict | None = None) -> list[str]:
    tax = tax or load_taxonomy()
    return list(tax["hazard_categories"].keys())
