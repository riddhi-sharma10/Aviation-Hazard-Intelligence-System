"""Phase 2 labeller tests. Tiny fake reports only - these check the code, not labelling quality."""

import numpy as np
import pandas as pd
import pytest

from ahis.reader import labelling

LABELS = {"anomaly": ["A1", "A2"], "contributing_factor": ["Human Factors", "Weather"],
          "primary_problem": ["P1", "P2"], "human_factor": ["Fatigue", "Time Pressure"]}


def frame(months_per_split):
    rows = []
    for split, months in months_per_split.items():
        for m in months:
            rows.append({"acn": f"9{len(rows):05d}", "month": m, "split": split, "narrative": f"SYNTHETIC {m}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- folds

def test_month_block_folds_never_split_a_month_and_are_contiguous():
    months = pd.Series(["2019-01"] * 5 + ["2019-02"] * 5 + ["2019-03"] * 5 + ["2019-04"] * 5 + ["2019-05"] * 5 + ["2019-06"] * 5)
    f = labelling.month_block_folds(months, 3)
    assert set(f) == {0, 1, 2}
    for m in months.unique():
        assert len(set(f[(months == m).to_numpy()])) == 1           # one fold per month
    assert list(f) == sorted(f)                                      # blocks in time order


def test_month_block_folds_balance_by_report_count_and_survive_a_heavy_month():
    months = pd.Series(["2019-01"] * 50 + ["2019-02"] * 2 + ["2019-03"] * 2 + ["2019-04"] * 2)
    f = labelling.month_block_folds(months, 3)
    assert sorted(set(f)) == list(range(len(set(f))))                # ids consecutive, none empty
    assert len(set(f)) >= 2
    with pytest.raises(ValueError):
        labelling.month_block_folds(months, 9)


class FakeModel:
    """Remembers which months it was fitted on; probability is 1 for the first label of each axis."""
    def __init__(self, fit_months):
        self.fit_months = set(fit_months)

    def score(self, narratives):
        n = len(narratives)
        out = {}
        for ax, labs in LABELS.items():
            P = np.zeros((n, len(labs)))
            P[:, 0] = 1.0
            out[ax] = (list(labs), P, P > 0.5)
        return out


def test_cross_fit_never_scores_a_report_with_a_model_that_saw_its_month():
    f = frame({"train": [f"2020-{m:02d}" for m in range(1, 11)] * 2, "val": ["2023-01"], "test": ["2024-01", "2024-02"]})
    calls = []

    def fit_fn(part):
        calls.append(part)
        return FakeModel(part["month"])

    scores, fold = labelling.cross_fit_scores(f, fit_fn, LABELS, n_folds=5)
    # 5 fold fits + 1 full-train fit
    assert len(calls) == 6
    train = f[f["split"] == "train"]
    for k in range(5):
        held_months = set(f.loc[fold == k, "month"])
        assert held_months and not (held_months & set(calls[k]["month"]))          # fit and predict months disjoint
        assert len(calls[k]) == len(train) - (fold == k).sum()
    # the last fit is all of train and never includes val/test
    assert set(calls[5]["split"]) == {"train"} and len(calls[5]) == len(train)
    assert (fold[f["split"] != "train"] == -1).all()
    for ax in LABELS:
        assert scores[ax][0].shape == (len(f), 2)


def test_to_full_puts_absent_labels_at_zero():
    P, Y = labelling.to_full(["B"], np.array([[0.7], [0.2]]), np.array([[True], [False]]), ["A", "B", "C"])
    assert P.tolist() == [[0, 0.7, 0], [0, 0.2, 0]]
    assert Y.tolist() == [[False, True, False], [False, False, False]]


# ---------------------------------------------------------------- long table

def test_to_long_keeps_rows_at_or_above_min_prob_or_predicted():
    meta = pd.DataFrame({"acn": ["900001", "900002"], "month": ["2020-01", "2020-02"],
                         "region": ["Central", "Eastern"], "split": ["train", "val"]})
    scores = {ax: (np.zeros((2, 2)), np.zeros((2, 2), dtype=bool)) for ax in LABELS}
    scores["human_factor"][0][:] = [[0.9, 0.04], [0.04, 0.3]]
    scores["human_factor"][1][0, 1] = True            # predicted although prob 0.04 (fallback case): kept
    long = labelling.to_long(meta, scores, LABELS, min_prob=0.05)
    assert list(long.columns) == ["acn", "month", "region", "split", "axis", "label", "prob", "predicted"]
    hf = long[long["axis"] == "human_factor"]
    assert len(hf) == 3
    assert hf.loc[(hf["acn"] == "900001") & (hf["label"] == "Time Pressure"), "predicted"].item() == 1
    assert not ((hf["acn"] == "900002") & (hf["label"] == "Fatigue")).any()       # 0.04 and not predicted: dropped
    assert long[long["axis"] != "human_factor"].empty


# ---------------------------------------------------------------- shares

def test_slug():
    assert labelling.slug("Deviation - Altitude") == "deviation_altitude"
    assert labelling.slug("ATC Equipment / Nav Facility / Buildings") == "atc_equipment_nav_facility_buildings"


def test_slugs_are_unique_within_each_axis_of_the_real_taxonomy():
    from ahis.asrs import taxonomy
    for ax in labelling.SHARE_AXES:
        labs = taxonomy.axis_labels(ax)
        assert len({labelling.slug(l) for l in labs}) == len(labs)


def test_region_month_shares_is_the_mean_over_each_region_month():
    meta = pd.DataFrame({"region": ["Central", "Central", "Central", "Eastern"],
                         "month": ["2020-01", "2020-01", "2020-02", "2020-01"]})
    probs = {"contributing_factor": np.array([[0.2, 0.0], [0.6, 1.0], [0.5, 0.5], [0.9, 0.1]]),
             "human_factor": np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.5, 0.5]])}
    gold = {"contributing_factor": np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]),
            "human_factor": np.zeros((4, 2))}
    sh = labelling.region_month_shares(meta, labelling.share_columns(probs, LABELS),
                                       labelling.share_columns(gold, LABELS, prefix="gold_"))
    row = sh[(sh["region"] == "Central") & (sh["month"] == "2020-01")].iloc[0]
    assert row["n_reports"] == 2
    assert row["cf_share_human_factors"] == pytest.approx(0.4)          # mean(0.2, 0.6)
    assert row["cf_share_weather"] == pytest.approx(0.5)
    assert row["hf_share_fatigue"] == pytest.approx(0.5)
    assert row["gold_cf_share_human_factors"] == pytest.approx(1.0)
    assert len(sh) == 3 and "gold_hf_share_time_pressure" in sh.columns
    assert sh["n_reports"].sum() == 4


def test_gold_matrix_and_decode_roundtrip():
    M = labelling.gold_matrix([{"Fatigue"}, set(), {"Fatigue", "Time Pressure"}], LABELS["human_factor"])
    assert M.tolist() == [[1, 0], [0, 0], [1, 1]]
    assert labelling.decode(M > 0, LABELS["human_factor"]) == [{"Fatigue"}, set(), {"Fatigue", "Time Pressure"}]


def test_tfidf_score_matches_predict():
    """score()'s 0/1 matrix must equal predict(): the long file and the F1 check use the same decisions."""
    from ahis.reader import baselines
    texts = [f"SYNTHETIC {w} fatigue tired" if i % 2 else f"SYNTHETIC {w} weather storm" for i, w in enumerate(["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"] * 3)]
    gold = [{ax: ({LABELS[ax][0]} if i % 2 else {LABELS[ax][1]}) for ax in LABELS} for i in range(len(texts))]
    m = baselines.TfidfBaseline(seed=0).fit(texts, gold, texts, gold, LABELS)
    sc, pred = m.score(texts), m.predict(texts)
    for ax in LABELS:
        labs, P, Y = sc[ax]
        assert labelling.decode(Y, labs) == [p[ax] for p in pred]
        assert P.shape == (len(texts), len(labs)) and ((P >= 0) & (P <= 1)).all()
