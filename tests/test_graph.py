"""Phase 2 graph tests. Tiny hand-made / random graphs only - these check the code, not any result."""

import math
import random

import networkx as nx
import pandas as pd
import pytest

from ahis.graph import build, compare, search


def hand_graph():
    """A->B 1, B->D 1, A->C 5, C->D 1, A->D 3 (direct), D->E 2. Cheapest A->D is A,B,D = 2."""
    G = nx.DiGraph()
    for n in "ABCDEF":  # F is unreachable
        G.add_node(n, label=n, axis="anomaly")
    for u, v, c in [("A", "B", 1), ("B", "D", 1), ("A", "C", 5), ("C", "D", 1), ("A", "D", 3), ("D", "E", 2)]:
        G.add_edge(u, v, cost=float(c), confidence=.5, cond_prob=.5, n_acns=3, acns=["9001"])
    return G


def test_known_answers_on_hand_graph():
    G = hand_graph()
    lm = search.Landmarks(G, k=2)
    d = search.dijkstra(G, "A", "D")
    assert d.path == ["A", "B", "D"] and d.cost == 2.0 and d.hops == 2
    for r in (search.astar_min_in(G, "A", "E"), search.astar_landmarks(G, "A", "E", lm), search.dijkstra(G, "A", "E")):
        assert r.path == ["A", "B", "D", "E"] and r.cost == 4.0
    b = search.bfs(G, "A", "D")  # fewest hops = the direct edge, which is NOT the cheapest path
    assert b.path == ["A", "D"] and b.cost == 3.0 and b.hops == 1


def test_unreachable_and_trivial_queries():
    G = hand_graph()
    for r in (search.bfs(G, "A", "F"), search.dijkstra(G, "A", "F"), search.astar_min_in(G, "A", "F")):
        assert not r.found and r.path == [] and math.isinf(r.cost)
    assert search.dijkstra(G, "A", "A").cost == 0.0


def random_graph(seed, n=25, p=.15):
    rng = random.Random(seed)
    G = nx.DiGraph()
    G.add_nodes_from((str(i), {"label": str(i), "axis": "anomaly"}) for i in range(n))
    for u in G.nodes:
        for v in G.nodes:
            if u != v and rng.random() < p:
                G.add_edge(u, v, cost=rng.uniform(0.05, 5), confidence=.5, cond_prob=.5, n_acns=3, acns=[])
    return G


@pytest.mark.parametrize("seed", range(8))
def test_astar_equals_dijkstra_and_networkx_on_random_graphs(seed):
    G = random_graph(seed)
    lm = search.Landmarks(G, k=3)
    for s in list(G.nodes)[:8]:
        for t in G.nodes:
            ref = search.dijkstra(G, s, t)
            try:
                nx_cost = nx.dijkstra_path_length(G, s, t, weight="cost")
            except nx.NetworkXNoPath:
                nx_cost = math.inf
            assert ref.cost == pytest.approx(nx_cost)
            for r in (search.astar_min_in(G, s, t), search.astar_landmarks(G, s, t, lm)):
                assert r.found == ref.found
                assert r.cost == pytest.approx(ref.cost)
                assert search.path_cost(G, r.path) == pytest.approx(r.cost) if r.found else True
            b = search.bfs(G, s, t)
            assert b.found == ref.found and b.cost >= ref.cost - 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_heuristics_are_admissible_and_consistent(seed):
    G = random_graph(seed)
    lm = search.Landmarks(G, k=3)
    for t in list(G.nodes)[:6]:
        true = search.single_source_costs(G.reverse(copy=False), t)  # true d(n, t) for every n
        for h in (search.min_in_edge_heuristic(G, t), lm.heuristic(t)):
            assert h(t) == 0.0
            for n in G.nodes:
                assert h(n) <= true.get(n, math.inf) + 1e-9
            for u, v, e in G.edges(data=True):
                assert h(u) <= e["cost"] + h(v) + 1e-9


# ---------------------------------------------------------------- build

def fake_long():
    """Fatigue + Workload on 4 reports, Fatigue + Deviation - Altitude on 2; Workload alone on 1; one weak row."""
    rows = []
    def add(acn, axis, label, p, pred=1):
        rows.append((acn, axis, label, p, pred))
    for i in range(4):
        add(f"90{i}", "human_factor", "Fatigue", .8)
        add(f"90{i}", "human_factor", "Workload", .6)
    for i in range(4, 6):
        add(f"90{i}", "human_factor", "Fatigue", .9)
        add(f"90{i}", "anomaly", "Deviation - Altitude", .7)
    add("906", "human_factor", "Workload", .5)
    add("907", "human_factor", "Fatigue", .1, 0)       # below the line: not a supporting report
    add("907", "human_factor", "Workload", .9)
    add("908", "nonsense", "Not A Label", .9)           # not a node: ignored
    return pd.DataFrame(rows, columns=build.LABEL_COLUMNS)


def test_edge_definitions():
    G = build.build_graph(fake_long(), ["altitude_track_deviation"], min_support=2, min_cond_prob=0)
    assert G.number_of_nodes() == 15 + 17 + 12 + 1
    f, w = "human_factor:Fatigue", "human_factor:Workload"
    e = G[f][w]
    assert e["n_acns"] == 4                                    # report 907 has Fatigue predicted 0
    assert e["confidence"] == pytest.approx(.6)                # mean of min(.8,.6) over the 4 supporting reports
    soft_fatigue = 4 * .8 + 2 * .9 + .1
    assert e["cond_prob"] == pytest.approx((4 * .6 + .1) / soft_fatigue)   # 907 counts softly in P(Y|X)
    assert e["cost"] == pytest.approx(-math.log(e["cond_prob"]))
    assert sorted(e["acns"]) == ["900", "901", "902", "903"]
    assert G[w][f]["n_acns"] == 4 and w in G[f] and f in G[w]   # both directions exist, with their own P(Y|X)
    assert G[w][f]["cond_prob"] != pytest.approx(e["cond_prob"])
    assert "anomaly:Deviation - Altitude" in G[f] and G.has_edge("anomaly:Deviation - Altitude", f)


def test_min_support_and_min_cond_prob_drop_edges():
    G = build.build_graph(fake_long(), [], min_support=3, min_cond_prob=0)
    assert G.has_edge("human_factor:Fatigue", "human_factor:Workload")
    assert not G.has_edge("human_factor:Fatigue", "anomaly:Deviation - Altitude")   # only 2 supporting reports
    G = build.build_graph(fake_long(), [], min_support=2, min_cond_prob=0.5)
    assert not G.has_edge("human_factor:Fatigue", "human_factor:Workload")           # P(Workload|Fatigue) < .5


def test_acn_cap_keeps_strongest():
    G = build.build_graph(fake_long(), [], min_support=2, min_cond_prob=0, max_acns_per_edge=2)
    assert len(G["human_factor:Fatigue"]["human_factor:Workload"]["acns"]) == 2


def test_resolve_node_and_explain_path_wording():
    G = build.build_graph(fake_long(), ["altitude_track_deviation"], min_support=2, min_cond_prob=0)
    assert build.resolve_node(G, "fatigue") == "human_factor:Fatigue"
    assert build.resolve_node(G, "Deviation-Altitude") == "anomaly:Deviation - Altitude"
    assert build.resolve_node(G, "hazard:altitude_track_deviation") == "hazard:altitude_track_deviation"
    with pytest.raises(KeyError):
        build.resolve_node(G, "no such label")
    s, t = build.resolve_node(G, "Fatigue"), build.resolve_node(G, "Deviation - Altitude")
    ex = search.explain_path(G, search.dijkstra(G, s, t).path)
    assert ex["path"] == ["Fatigue", "Deviation - Altitude"] and ex["steps"][0]["acns"]
    assert "causation" in ex["note"] and "not proof" in ex["note"]


def test_save_load_roundtrip(tmp_path):
    G = build.build_graph(fake_long(), [], min_support=2, min_cond_prob=0)
    build.save_graph(G, tmp_path / "g.json")
    H = build.load_graph(tmp_path / "g.json")
    assert set(H.edges) == set(G.edges)
    assert H["human_factor:Fatigue"]["human_factor:Workload"]["acns"] == G["human_factor:Fatigue"]["human_factor:Workload"]["acns"]


def test_hazards_from_asrs(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"acn": ["1", "2", "3"], "hazard_categories": ['["a", "b"]', "[]", ""]}).to_csv(p, index=False)
    h = build.hazards_from_asrs(p)
    assert sorted(zip(h["acn"], h["label"])) == [("1", "a"), ("1", "b")]
    assert set(h["axis"]) == {"hazard"} and set(h["prob"]) == {1.0}


def test_compare_queries_and_summary():
    G = random_graph(1)
    qs = compare.sample_queries(G, 10, seed=3)
    assert len(qs) == len(set(qs)) == 10 and all(s != t for s, t in qs)
    rows = compare.run_comparison(G, qs, repeats=1)
    summ = compare.summarise(rows)
    for a in ("dijkstra", "astar_min_in_edge", "astar_landmarks"):
        assert summ[a]["cost_worse_than_dijkstra"] == 0
    assert "| dijkstra |" in compare.to_markdown(rows, summ, "note")


def test_min_lift_drops_edges_that_are_only_common_labels():
    """Y is in every report, so P(Y|X) = 1 but lift = 1: no better than chance. Z only goes with X: lift > 1."""
    rows = []
    for i in range(10):
        acn = str(1000 + i)
        rows.append((acn, "anomaly", "Y", 1.0, 1))
        if i < 5:
            rows.append((acn, "anomaly", "X", 1.0, 1))
            rows.append((acn, "anomaly", "Z", 1.0, 1))
        if i >= 5:
            rows.append((acn, "anomaly", "W", 1.0, 1))
    long = pd.DataFrame(rows, columns=build.LABEL_COLUMNS)
    long["label"] = long["label"].map(lambda v: {"X": "Aircraft Equipment", "Y": "Conflict", "Z": "ATC Issue",
                                                 "W": "Ground Excursion"}[v])
    plain = build.build_graph(long, [], min_support=2, min_cond_prob=0)
    lifted = build.build_graph(long, [], min_support=2, min_cond_prob=0, min_lift=1.2)
    x, y, z = ("anomaly:Aircraft Equipment", "anomaly:Conflict", "anomaly:ATC Issue")
    assert plain.has_edge(x, y) and plain.has_edge(x, z)
    assert not lifted.has_edge(x, y) and lifted.has_edge(x, z)
    assert lifted[x][z]["lift"] == pytest.approx(2.0) and plain[x][y]["lift"] == pytest.approx(1.0)
    assert lifted.number_of_edges() < plain.number_of_edges()
