from .signed_graph import feedback


def _id(x):
    return type(x) is str and x.isascii() and x.isdigit()


def generate(nodes, edges):
    nodes, edges = list(nodes), list(edges)
    if len(nodes) > 8 or len(edges) > 16:
        raise ValueError("limits: 8 nodes, 16 edges")
    if not all(_id(n) for n in nodes):
        raise ValueError("numeric string node IDs only")
    ns, es = set(nodes), []
    for e in edges:
        if not (isinstance(e, tuple) and len(e) == 3):
            raise ValueError("bad edge")
        a, b, s = e
        if not (_id(a) and _id(b) and a in ns and b in ns):
            raise ValueError("bad endpoint")
        if type(s) is not int or s not in (-1, 0, 1):
            raise ValueError("sign must be -1, 0, or 1")
        es.append((a, b, s))
    fb = feedback(nodes, es)
    if not isinstance(fb, dict) or not {"positive", "negative"} <= set(fb):
        raise ValueError("bad feedback")
    p = "true" if fb["positive"] is not None else "false"
    n = "true" if fb["negative"] is not None else "false"
    g = "[" + ",".join(f'("{a}","{b}",({s}))' for a, b, s in es) + "]"
    return (
        "import GRN.Certificate\n\n"
        f"def g : List GRN.SignedEdge := {g}\n\n"
        f"theorem Cytoweave.feedback : GRN.hasPositiveLoopEdges g = {p} ∧ "
        f"GRN.hasNegativeLoopEdges g = {n} := by decide +kernel\n\n"
        "#print axioms Cytoweave.feedback\n"
    )


def check(nodes, edges, root, timeout=60):
    """Check only the signed graph in the independently pinned GRN project."""
    from .crn_lean import _run_lean

    return _run_lean(generate(nodes, edges), "Cytoweave.feedback", root, timeout)
