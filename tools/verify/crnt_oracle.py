"""Small-network reference checks for the v19 analyzer, independent of Gym bindings."""

from fractions import Fraction
from tools.verify.check_crnt_probe import validate_network


def _rank(rows):
    a = [[Fraction(x) for x in row] for row in rows]
    if not a or not a[0]:
        return 0
    m, n, r = len(a), len(a[0]), 0
    for c in range(n):
        p = next((i for i in range(r, m) if a[i][c]), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        piv = a[r][c]
        for i in range(r + 1, m):
            if a[i][c]:
                q = a[i][c] / piv
                for j in range(c, n):
                    a[i][j] -= q * a[r][j]
        r += 1
        if r == m:
            break
    return r


def oracle(net):
    validate_network(net)
    ns = net["numSpecies"]
    if ns > 16 or len(net["reactions"]) > 64:
        raise ValueError("small networks only")
    rs = [(tuple(x["source"]), tuple(x["target"])) for x in net["reactions"]]
    vs = sorted({v for ab in rs for v in ab})
    n = len(vs)
    idx = {v: i for i, v in enumerate(vs)}
    adj = [[] for _ in range(n)]
    radj = [[] for _ in range(n)]
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for s, t in rs:
        i, j = idx[s], idx[t]
        adj[i].append(j)
        radj[j].append(i)
        a, b = find(i), find(j)
        if a != b:
            par[a] = b
    weak = len({find(i) for i in range(n)})

    seen = [False] * n
    order = []

    def dfs(v):
        seen[v] = True
        for w in adj[v]:
            if not seen[w]:
                dfs(w)
        order.append(v)

    for v in range(n):
        if not seen[v]:
            dfs(v)

    comp = [-1] * n

    def rdfs(v, c):
        comp[v] = c
        for w in radj[v]:
            if comp[w] < 0:
                rdfs(w, c)

    c = 0
    for v in reversed(order):
        if comp[v] < 0:
            rdfs(v, c)
            c += 1

    rank = _rank([[t[i] - s[i] for s, t in rs] for i in range(ns)])
    return {
        "numSpecies": ns,
        "numComplexes": n,
        "numReactions": len(rs),
        "numLinkageClasses": weak,
        "numStrongLinkageClasses": c,
        "stoichRank": rank,
        "conservationLawDim": ns - rank,
        "deficiency": n - weak - rank,
        "weaklyReversible": weak == c,
    }


def compare(net, record):
    if type(record) is not dict or any(type(k) is not str for k in record):
        raise ValueError("invalid record")
    if type(record.get("version")) is not int or record["version"] != 19:
        raise ValueError("expected version 19")
    exp = oracle(net)
    diffs = []
    for k, v in exp.items():
        if k not in record or type(record[k]) is not type(v) or record[k] != v:
            diffs.append(k)
    return sorted(set(diffs))


def networks():
    """All edge subsets over {0,A,B}, plus cases with repeated or nonlinear channels."""
    from itertools import product

    zero, a, b = [0, 0], [1, 0], [0, 1]

    def network(pairs):
        return {
            "numSpecies": 2,
            "reactions": [{"source": x, "target": y} for x, y in pairs],
        }

    edges = list(product((zero, a, b), repeat=2))
    for mask in range(1 << len(edges)):
        yield network(pair for j, pair in enumerate(edges) if mask & (1 << j))
    yield network([(a, b), (a, b)])
    yield network([(a, b), ([2, 0], [1, 1])])
    yield network([(a, b), (b, a), ([2, 0], [1, 1]), ([1, 1], [2, 0])])
    yield network([(zero, a), ([2, 0], [3, 0])])


def audit(run_batch):
    nets = list(networks())
    import copy

    outputs = run_batch(copy.deepcopy(nets))
    if type(outputs) is not list or len(outputs) != len(nets):
        raise ValueError("incomplete batch")
    failures = []
    for i, (net, record) in enumerate(zip(nets, outputs, strict=True)):
        errors = compare(net, record)
        if errors:
            failures.append({"index": i, "net": net, "fields": errors})
    return {
        "version": 19,
        "networks": len(nets),
        "fields": 9,
        "proof": False,
        "failures": failures,
    }


if __name__ == "__main__":
    import argparse
    import hashlib
    import json
    from pathlib import Path
    from crnt_gym.backend.analyze import AnalyzeRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    args.project = args.project.resolve()
    binary = args.project / ".lake/build/bin/analyze"
    if not binary.is_file():
        parser.error("missing analyze executable")
    with binary.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    report = audit(AnalyzeRunner(args.project, bin_path=binary, timeout=180).run_batch)
    print(json.dumps(report | {"analyzer_sha256": sha}, sort_keys=True))
    raise SystemExit(int(bool(report["failures"])))
