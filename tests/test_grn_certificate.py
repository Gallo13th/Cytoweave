import pytest
from cytoweave.grn_certificate import generate
from cytoweave.signed_graph import feedback


def test_adversarial_and_unknown():
    for bad in ("0\n", "١", ""):
        with pytest.raises(ValueError):
            generate([bad], [(bad, "1", 1)])
    with pytest.raises(ValueError):
        generate(["0", "1"], [("0", "1", None)])
    with pytest.raises(ValueError):
        generate(["0", "1"], [("0", "1", True)])


def test_cycle_self_zero_and_lean():
    nodes = ["0", "1", "2"]
    edges = [("0", "1", 1), ("1", "2", 1), ("2", "0", -1), ("0", "0", 0)]
    out = generate(nodes, edges)
    fb = feedback(nodes, edges)
    p = "true" if fb["positive"] is not None else "false"
    q = "true" if fb["negative"] is not None else "false"
    assert out.startswith("import GRN.Certificate")
    assert '("2","0",(-1))' in out and '("0","0",(0))' in out
    assert f"GRN.hasPositiveLoopEdges g = {p} ∧ GRN.hasNegativeLoopEdges g = {q}" in out
    assert ":= by decide +kernel" in out
    assert "#print axioms Cytoweave.feedback" in out


import os


@pytest.mark.skipif("GRN_LEAN_PATH" not in os.environ, reason="requires GRN Lean 4.31")
@pytest.mark.parametrize(
    "edges",
    [
        [("0", "0", -1)],
        [("0", "1", 1), ("1", "2", 1), ("2", "0", -1)],
        [("0", "1", -1), ("1", "0", -1)],
    ],
)
def test_kernel(edges):
    from cytoweave.grn_certificate import check

    status, axioms = check(["0", "1", "2"], edges, os.environ["GRN_LEAN_PATH"])
    assert status == "proved", (status, axioms)
