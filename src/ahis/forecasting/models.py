"""Phase 3, step 3: the two model families, built the same way for every feature group.

Logistic regression is wrapped in a pipeline (median imputation, scaling) and HistGradientBoosting handles NaN
itself. Both are fitted on a training fold only, so the imputer and scaler never see the test fold.
"""

from __future__ import annotations

from itertools import product

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("logreg", "hgb")


def expand_grid(model_cfg: dict) -> list[dict]:
    """All parameter combinations of the config entry: the `fixed` values plus every point of `grid`."""
    fixed = dict(model_cfg.get("fixed", {}))
    grid = model_cfg.get("grid", {})
    keys = list(grid)
    return [{**fixed, **dict(zip(keys, vals))} for vals in product(*(grid[k] for k in keys))] or [fixed]


def make_model(name: str, params: dict | None = None, seed: int = 42):
    p = dict(params or {})
    if name == "logreg":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=p.get("C", 1.0), max_iter=5000, random_state=seed)),
        ])
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=p.get("max_depth", 3), learning_rate=p.get("learning_rate", 0.1),
            max_iter=p.get("max_iter", 100), min_samples_leaf=p.get("min_samples_leaf", 20),
            l2_regularization=p.get("l2_regularization", 1.0), random_state=seed)
    if name == "expert":          # Phase 4: hand-written rule baseline (not in MODEL_NAMES, so default runs are unchanged)
        from .expert import ExpertRules
        return ExpertRules()
    raise ValueError(f"unknown model {name!r}; use one of {MODEL_NAMES}")
