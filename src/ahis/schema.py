"""Validation for extraction records (schemas/extraction_record.schema.json).

Two layers: JSON-Schema checks the shape, then check_labels() checks that every label is in
taxonomy v1 and that a "supported" factor actually carries an evidence sentence.
"""

from __future__ import annotations

import json

from jsonschema import Draft202012Validator

from .asrs import taxonomy
from .config import ROOT

SCHEMA_PATH = ROOT / "schemas" / "extraction_record.schema.json"


def load_schema() -> dict:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_shape(record: dict) -> list[str]:
    v = Draft202012Validator(load_schema())
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in v.iter_errors(record)]


def check_labels(record: dict, tax: dict | None = None) -> list[str]:
    tax = tax or taxonomy.load_taxonomy()
    problems = []
    for i, fac in enumerate(record.get("factors", [])):
        axis, label = fac.get("axis"), fac.get("label")
        if axis not in tax["axes"]:
            problems.append(f"factors[{i}]: unknown axis {axis!r}")
        elif label not in tax["axes"][axis]["labels"]:
            problems.append(f"factors[{i}]: label {label!r} is not in taxonomy axis {axis!r}")
        verdict = fac.get("verification", {}).get("verdict")
        if verdict == "supported" and not str(fac.get("evidence", "")).strip():
            problems.append(f"factors[{i}]: verdict is 'supported' but there is no evidence sentence")
    return problems


def validate_record(record: dict, tax: dict | None = None) -> list[str]:
    """All problems with a record (empty list = valid)."""
    return validate_shape(record) + check_labels(record, tax)
