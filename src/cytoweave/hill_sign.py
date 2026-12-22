from fractions import Fraction


def _q(v):
    if isinstance(v, bool) or not isinstance(v, (int, Fraction)):
        raise TypeError
    return Fraction(v)


def sign_on_box(terms, lo, hi):
    """Sum w*x^n/(K^n+x^n). Return 1/-1 certified on [lo,hi], 0 if endpoint derivative signs oppose, else None."""
    lo, hi = _q(lo), _q(hi)
    if lo <= 0 or hi <= 0 or lo >= hi:
        raise ValueError
    ts = []
    for t in terms:
        if not isinstance(t, (tuple, list)) or len(t) != 3:
            raise ValueError
        w, K, n = t
        w, K = _q(w), _q(K)
        if K <= 0:
            raise ValueError
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError
        if n <= 0:
            raise ValueError
        ts.append((w, K, n))
    if not ts:
        raise ValueError
    L = U = Fraction(0)
    for w, K, n in ts:
        kn = K**n
        nmin = n * kn * lo ** (n - 1)
        nmax = n * kn * hi ** (n - 1)
        dmin = (kn + lo**n) ** 2
        dmax = (kn + hi**n) ** 2
        rmin, rmax = nmin / dmax, nmax / dmin
        if w > 0:
            L += w * rmin
            U += w * rmax
        elif w < 0:
            L += w * rmax
            U += w * rmin
    if L > 0:
        return 1
    if U < 0:
        return -1

    def d(x):
        return sum(
            (w * n * (K**n) * (x ** (n - 1)) / ((K**n + x**n) ** 2) for w, K, n in ts),
            Fraction(0),
        )

    a, b = d(lo), d(hi)
    if (a > 0 > b) or (a < 0 < b):
        return 0
    return None


def additive_edges(target, inputs):
    """Typed graph of an additive Hill operator over an explicit product box."""

    def key(node):
        kind, label = node
        if (
            kind not in ("protein", "transcript", "reaction")
            or type(label) is not str
            or not label
        ):
            raise ValueError("typed node required")
        return f"{kind}:{label}"

    return tuple(
        (key(node), key(target), sign_on_box(terms, lo, hi))
        for node, (terms, lo, hi) in inputs.items()
    )
