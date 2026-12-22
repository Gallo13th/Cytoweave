import pytest
from cytoweave.signed_graph import feedback


def test_three_node_negative_feedback():
    r = feedback(["a", "b", "c"], [("a", "b", 1), ("b", "c", 1), ("c", "a", -1)])
    assert r["negative"] == ("a", "b", "c", "a")
    assert r["positive"] is None and r["unresolved"] is None


def test_self_inhibition():
    r = feedback(["x"], [("x", "x", -1)])
    assert r["negative"] == ("x", "x") and r["positive"] is None


def test_opposite_parallel_edges():
    r = feedback(["a", "b"], [("a", "b", 1), ("a", "b", -1), ("b", "a", 1)])
    assert r["positive"] == ("a", "b", "a")
    assert r["negative"] == ("a", "b", "a")


def test_two_negative_cycles_share_only_vertex():
    edges = [("h", "a", 1), ("a", "h", -1), ("h", "b", 1), ("b", "h", -1)]
    r = feedback(["h", "a", "b"], edges)
    assert r["negative"] is not None and r["positive"] is None


def test_unknown_edge():
    r = feedback(["a", "b"], [("a", "b", None), ("b", "a", 1)])
    assert r["unresolved"] == ("a", "b", "a")


def test_zero_nonmonotonic_edge():
    r = feedback(["a", "b"], [("a", "b", 0), ("b", "a", -1)])
    assert r["unresolved"] is not None


def test_budget_exhaustion():
    edges = [("a", "b", 1), ("b", "c", 1), ("c", "d", 1), ("d", "a", 1)]
    with pytest.raises(RuntimeError):
        feedback(["a", "b", "c", "d"], edges, max_steps=2)


def test_node_renaming():
    e1 = [("a", "b", 1), ("b", "c", 1), ("c", "a", -1)]
    e2 = [("x", "y", 1), ("y", "z", 1), ("z", "x", -1)]
    r1, r2 = feedback(["a", "b", "c"], e1), feedback(["x", "y", "z"], e2)
    mp = {"a": "x", "b": "y", "c": "z"}
    assert tuple(mp[x] for x in r1["negative"]) == r2["negative"]


def test_long_cycle_and_dense_positive():
    nodes = list(map(str, range(1200)))
    assert (
        len(
            feedback(nodes, [(a, b, 1) for a, b in zip(nodes, nodes[1:] + nodes[:1])])[
                "positive"
            ]
        )
        == 1201
    )
    dense = nodes[:200]
    assert (
        feedback(dense, ((a, b, 1) for a in dense for b in dense if a != b))["negative"]
        is None
    )
