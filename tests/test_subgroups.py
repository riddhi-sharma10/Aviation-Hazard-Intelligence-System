import numpy as np
import pandas as pd

from ahis.reader import subgroups as sg


def test_report_counts_and_micro_f1():
    gold = [{"a", "b"}, {"c"}, set()]
    pred = [{"a"}, {"c", "d"}, {"e"}]
    c = sg.report_counts(gold, pred)
    assert c.tolist() == [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
    assert sg.micro_f1(c) == 2 * 2 / (2 * 2 + 2 + 1)


def test_a_clearly_worse_group_is_flagged_and_a_small_one_is_not():
    rng = np.random.default_rng(0)
    good = np.column_stack([np.full(600, 4), np.full(600, 0), np.full(600, 1)])          # F1 = 8/9
    bad = np.column_stack([np.full(300, 1), np.full(300, 2), np.full(300, 3)])           # F1 = 2/7
    tiny = np.column_stack([np.full(20, 0), np.full(20, 5), np.full(20, 5)])            # F1 = 0, but only 20 reports
    counts = np.vstack([good, bad, tiny])
    groups = pd.Series(["good"] * 600 + ["bad"] * 300 + ["tiny"] * 20)
    t = sg.subgroup_table(counts, groups, n_boot=300).set_index("group")
    assert t.loc["bad", "flag"] == "lower" and t.loc["good", "flag"] == "higher"
    assert t.loc["tiny", "flag"] == ""                                                    # too small to flag
    assert t.loc["bad", "gap"] < 0 < t.loc["good", "gap"]


def test_equal_groups_are_not_flagged():
    rng = np.random.default_rng(1)
    counts = np.column_stack([rng.binomial(5, 0.7, 2000), rng.binomial(2, 0.3, 2000), rng.binomial(2, 0.3, 2000)])
    groups = pd.Series(rng.choice(["x", "y"], 2000))
    t = sg.subgroup_table(counts, groups, n_boot=300)
    assert (t["flag"] == "").all()


def test_phase_and_length_groups():
    assert sg.phase_group("Taxi") == "Ground" and sg.phase_group("Climb; Initial Climb") == "Takeoff and climb"
    assert sg.phase_group(None) == "Other or not stated" and sg.phase_group("Hovering (UAS)") == "Other or not stated"
    g = sg.length_group(pd.Series(range(1, 101)))
    assert g.nunique() == 4 and g.iloc[0] == "shortest 25%" and g.iloc[-1] == "longest 25%"
