# cytoweave/mechanism_risk.py
import math


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("expected finite number")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("expected finite number")
    return x


def _vec(v):
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        raise ValueError("expected nonempty finite vector")
    out = [_num(x) for x in v]
    if not out:
        raise ValueError("expected nonempty finite vector")
    return out


def _rho(sigma):
    sigma = _num(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return sigma


def _count(n):
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    return n


def _metrics(norm, sigma, n):
    if not math.isfinite(norm):
        raise ValueError("nonfinite separation")
    scaled = math.sqrt(n) * (norm / sigma)
    kl = 0.5 * scaled * scaled
    if not math.isfinite(kl):
        raise ValueError("nonfinite KL")
    z = scaled / (2.0 * math.sqrt(2.0))
    # erf(z) is TV; erfc(z) is 1-TV without cancellation.
    return kl, math.erf(z), math.erfc(z)


def compare(left, right, targets, sigma, n=1):
    left, right = _vec(left), _vec(right)
    if len(left) != len(right):
        raise ValueError("left and right must have equal length")
    sigma, n = _rho(sigma), _count(n)
    if not isinstance(targets, dict):
        raise ValueError("targets must be a dict")
    diffs = []
    for a, b in zip(left, right):
        d = a - b
        if not math.isfinite(d):
            raise ValueError("nonfinite difference")
        diffs.append(d)
    norm = math.hypot(*diffs)
    kl, tv, one_minus_tv = _metrics(norm, sigma, n)
    rows = {}
    for name, pair in targets.items():
        if not isinstance(name, str) or isinstance(pair, (str, bytes)):
            raise ValueError("invalid target")
        try:
            if len(pair) != 2:
                raise ValueError("target prediction pair required")
        except TypeError:
            raise ValueError("target prediction pair required") from None
        a, b = _num(pair[0]), _num(pair[1])
        delta = abs(a - b)
        if not math.isfinite(delta):
            raise ValueError("nonfinite delta")
        bound = (delta / 2) ** 2 * one_minus_tv
        if not math.isfinite(bound):
            raise ValueError("nonfinite risk bound")
        rows[name] = {
            "delta": delta,
            "minimax_mse_lower_bound": bound,
            "status": "sampled_equal" if a == b else "ok",
        }
    equal = all(a == b for a, b in zip(left, right))
    return {
        "status": "sampled_equal" if equal else "ok",
        "n": n,
        "sigma": sigma,
        "dimension": len(left),
        "kl": kl,
        "tv": tv,
        "one_minus_tv": one_minus_tv,
        "targets": rows,
    }


def distinguishing_design(designs, sigma):
    if not isinstance(designs, dict):
        raise ValueError("designs must be a dict")
    sigma = _rho(sigma)
    scored = []
    for name, pair in designs.items():
        if not isinstance(name, str) or isinstance(pair, (str, bytes)):
            raise ValueError("invalid design")
        try:
            left, right = pair
        except (TypeError, ValueError):
            raise ValueError("design must map to (left, right)") from None
        left, right = _vec(left), _vec(right)
        if len(left) != len(right):
            raise ValueError("unequal vector lengths")
        norm = math.hypot(*(a - b for a, b in zip(left, right)))
        kl, _, _ = _metrics(norm, sigma, 1)
        scored.append((kl, name))
    if not scored or max(kl for kl, _ in scored) == 0.0:
        return None
    # Largest KL; lexicographically smallest name on exact ties.
    return min((name for kl, name in scored if kl == max(x[0] for x in scored)))
