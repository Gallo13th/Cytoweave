# cytoweave/paired_gap.py
import math, random


def _v(x):
    if isinstance(x, (str, bytes, dict, set)):
        raise ValueError
    try:
        x = list(x)
    except TypeError:
        raise ValueError
    if not x or any(
        isinstance(v, (list, tuple, dict, set, str, bytes))
        or isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        for v in x
    ):
        raise ValueError
    return x


def gap(a, b, higher=False):
    a = _v(a)
    b = _v(b)
    if len(a) != len(b):
        raise ValueError
    n = len(a)
    d = [(x - y) if higher else (y - x) for x, y in zip(a, b)]

    def cmp(x, y):
        if abs(x - y) <= 1e-10:
            return 0
        return 1 if ((x > y) if higher else (x < y)) else -1

    cs = [cmp(x, y) for x, y in zip(a, b)]
    wins = sum(c > 0 for c in cs)
    ties = sum(c == 0 for c in cs)
    losses = sum(c < 0 for c in cs)
    rng = random.Random(42)
    boot = []
    for _ in range(5000):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()

    def pct(q):
        k = (len(boot) - 1) * q
        f = math.floor(k)
        c = math.ceil(k)
        return boot[f] + (boot[c] - boot[f]) * (k - f)

    gain = math.fsum(d) / n
    return {
        "n": n,
        "ours": math.fsum(a) / n,
        "other": math.fsum(b) / n,
        "gain": gain,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "low": pct(0.025),
        "high": pct(0.975),
    }
