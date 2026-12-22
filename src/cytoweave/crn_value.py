"""Read only reviewed structural fields from CRNT analyzer protocol 19."""

F = (
    "version",
    "numSpecies",
    "numReactions",
    "numComplexes",
    "numLinkageClasses",
    "numStrongLinkageClasses",
    "stoichRank",
    "deficiency",
    "conservationLawDim",
    "weaklyReversible",
)
I = F[1:9]


def _n(p):
    n = len(p.states)
    if len(p.sources) != len(p.targets) or any(
        len(v) != n or any(type(x) is not int or x < 0 for x in v)
        for v in p.sources + p.targets
    ):
        raise ValueError("reaction dimensions")
    ids = {v: i for i, v in enumerate(sorted(set(p.sources + p.targets)))}
    return (
        n,
        len(ids),
        [(ids[x], ids[y]) for x, y in zip(p.sources, p.targets)],
        len(p.sources),
    )


def _c(n, e):
    """Undirected and strongly connected components by iterative Kosaraju."""
    a = [[] for _ in range(n)]
    r = [[] for _ in range(n)]
    u = [[] for _ in range(n)]
    for x, y in e:
        a[x].append(y)
        r[y].append(x)
        u[x].append(y)
        u[y].append(x)

    def reach(v, g, vis):
        st = [v]
        vis[v] = True
        while st:
            for w in g[st.pop()]:
                if not vis[w]:
                    vis[w] = True
                    st.append(w)

    vis = [False] * n
    weak = 0
    for i in range(n):
        if not vis[i]:
            weak += 1
            reach(i, u, vis)
    vis = [False] * n
    order = []
    for i in range(n):
        if not vis[i]:
            st = [(i, 0)]
            vis[i] = True
            while st:
                v, k = st[-1]
                if k < len(a[v]):
                    w = a[v][k]
                    st[-1] = (v, k + 1)
                    if not vis[w]:
                        vis[w] = True
                        st.append((w, 0))
                else:
                    order.append(v)
                    st.pop()
    vis = [False] * n
    strong = 0
    for i in reversed(order):
        if not vis[i]:
            strong += 1
            reach(i, r, vis)
    return weak, strong


def parse19(data, p):
    if not isinstance(data, dict) or any(k not in data for k in F):
        raise ValueError
    if (
        type(data["version"]) is not int
        or data["version"] != 19
        or type(data["weaklyReversible"]) is not bool
    ):
        raise ValueError
    for k in I:
        if type(data[k]) is not int or data[k] < 0:
            raise ValueError
    nsp, nc, e, nr = _n(p)
    weak, strong = _c(nc, e)
    d = data
    if (
        d["numSpecies"] != nsp
        or d["numReactions"] != nr
        or d["numComplexes"] != nc
        or d["numLinkageClasses"] != weak
        or d["numStrongLinkageClasses"] != strong
    ):
        raise ValueError
    s = d["stoichRank"]
    if s > nsp or s > nr or s > nc - weak:
        raise ValueError
    if d["deficiency"] != nc - weak - s or d["conservationLawDim"] != nsp - s:
        raise ValueError
    if d["weaklyReversible"] != (weak == strong):
        raise ValueError
    return {k: d[k] for k in F}
