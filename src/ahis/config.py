"""Loads configs/project.yaml. Paths inside the config are relative to the repo root."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "project.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | Path) -> Path:
    """Resolve a repo-relative path from the config."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
