"""Directed simple-cycle witnesses. None denotes unknown sign, zero denotes nonmonotonicity."""


def feedback(nodes, edges, max_steps=100000):
    nodes = tuple(nodes)
    if len(set(nodes)) != len(nodes) or not all(isinstance(x, str) for x in nodes):
        raise ValueError("nodes")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("max_steps")
    ix = {x: i for i, x in enumerate(nodes)}
    n = len(nodes)
    adj = [[] for _ in range(n)]
    pairs = {}
    has_bad = has_negative = False
    for s, t, sg in edges:
        if s not in ix or t not in ix:
            raise ValueError("endpoint")
        if not (sg is None or (type(sg) is int and sg in (-1, 0, 1))):
            raise ValueError("sign")
        u, v = ix[s], ix[t]
        adj[u].append((v, sg))
        pairs.setdefault((u, v), set()).add(sg)
        has_negative |= sg == -1
        has_bad |= sg is None or sg == 0
    out = {"positive": None, "negative": None, "unresolved": None}

    def complete():
        return (
            out["positive"] is not None
            and (out["negative"] is not None or not has_negative)
            and (out["unresolved"] is not None or not has_bad)
        )

    def put(kind, cyc):
        if out[kind] is None:
            out[kind] = tuple(nodes[i] for i in cyc)

    def classify(ss):
        if any(x is None or x == 0 for x in ss):
            return "unresolved"
        p = 1
        for x in ss:
            p *= x
        return "positive" if p == 1 else "negative"

    for (u, v), ss in pairs.items():
        if u == v:
            for sg in ss:
                put(classify([sg]), (u, u))
    for (u, v), a in pairs.items():
        if u < v and (v, u) in pairs:
            for x in a:
                for y in pairs[(v, u)]:
                    put(classify([x, y]), (u, v, u))
    if complete():
        return out
    steps = 0
    for start in range(n):
        path = [start]
        visited = {start}
        stack = [(iter(adj[start]), False, False)]
        while stack:
            edges_from_node, bad, neg = stack[-1]
            item = next(edges_from_node, None)
            if item is None:
                stack.pop()
                visited.remove(path.pop())
                continue
            v, sg = item
            steps += 1
            if max_steps is not None and steps > max_steps:
                raise RuntimeError("max_steps exhausted")
            nb = bad or sg is None or sg == 0
            nn = neg ^ (sg == -1)
            if v == start:
                put(
                    "unresolved" if nb else ("negative" if nn else "positive"),
                    path + [start],
                )
                if complete():
                    return out
            elif (
                v > start
                and v not in visited
                and not (nb and out["unresolved"] is not None)
            ):
                visited.add(v)
                path.append(v)
                stack.append((iter(adj[v]), nb, nn))
    return out
