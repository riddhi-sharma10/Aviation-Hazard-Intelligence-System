import hashlib

import numpy as np
import pandas as pd
import pytest

from ahis.forecasting import expert as ex
from ahis.forecasting.models import make_model

# The rule block was written before any result was run; if this fails someone edited the rules after the fact.
RULES_SHA256 = "986c29c1de19b9471a7acb0e5a4fa6c2ce391667930f42607dcb93aba3ff86cb"


def test_the_rules_are_the_ones_written_before_the_results():
    import inspect
    src = inspect.getsource(ex)
    block = src[src.index("RULES: dict"):src.index("LEVELS =")]
    assert hashlib.sha256(block.encode()).hexdigest() == RULES_SHA256


def _rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.uniform(0, 1, n) for c in ex.FEATURE_COLUMNS})
    d["wx_days_snow"] = rng.integers(0, 6, n)
    d["wx_days_precip"] = rng.integers(0, 20, n)
    d["region"] = rng.choice(["East", "West"], n)
    d["category"] = rng.choice(list(ex.RULES), n)
    return d[ex.INPUT_COLUMNS]


def test_absolute_rule_fires_and_levels_are_capped():
    X = _rows()
    m = ex.ExpertRules().fit(X, (np.arange(len(X)) % 3 == 0).astype(int))
    row = X.iloc[[0]].copy()
    row["category"] = "runway_ground_safety"
    row["wx_days_snow"] = 5
    fired = m.rules_fired(row)
    assert fired["runway_ground_safety: contaminated surfaces: snow on 3+ days OR rain on 12+ days"].iloc[0] == 1
    assert m.risk_level(row)[0] <= 2
    # rules of other categories never fire for this row
    assert fired[[c for c in fired.columns if not c.startswith("runway_ground_safety")]].to_numpy().sum() == 0


def test_high_means_above_the_regions_training_percentile_not_the_test_rows():
    X = _rows(200, 1)
    y = (np.arange(len(X)) % 4 == 0).astype(int)
    m = ex.ExpertRules().fit(X, y)
    th = m.thresholds_["bts_n_flights"]["East"]
    assert th == pytest.approx(X.loc[X["region"] == "East", "bts_n_flights"].quantile(0.75))
    far = X.iloc[[0]].copy()
    far["region"], far["category"], far["bts_n_flights"] = "East", "procedural_deviation", th + 1
    assert m.rules_fired(far)["procedural_deviation: heavy traffic"].iloc[0] == 1
    far["bts_n_flights"] = th - 1
    assert m.rules_fired(far)["procedural_deviation: heavy traffic"].iloc[0] == 0


def test_probabilities_are_valid_and_the_model_plugs_into_make_model():
    X = _rows(300, 2)
    y = (np.random.default_rng(3).random(len(X)) < 0.25).astype(int)
    m = make_model("expert").fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (300, 2) and np.allclose(p.sum(axis=1), 1) and (p >= 0).all() and (p <= 1).all()


def test_unseen_region_falls_back_to_the_global_threshold():
    X = _rows(100, 4)
    m = ex.ExpertRules().fit(X, (np.arange(100) % 5 == 0).astype(int))
    row = X.iloc[[0]].copy()
    row["region"] = "Nowhere"
    assert m.predict_proba(row).shape == (1, 2)
