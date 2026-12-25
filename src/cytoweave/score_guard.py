import math


def _finite(x, name, optional=False):
    if x is None:
        if optional:
            return None
        raise ValueError(f"{name} is required")
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def audit(value, low, high, baseline, anchor, quantum):
    value = _finite(value, "value")
    low = _finite(low, "low", True)
    high = _finite(high, "high", True)
    baseline = _finite(baseline, "baseline", True)
    anchor = _finite(anchor, "anchor", True)
    quantum = _finite(quantum, "quantum")
    if quantum <= 0:
        raise ValueError("quantum must be positive")
    if low is not None and high is not None and low > high:
        raise ValueError("low exceeds high")
    half = quantum / 2
    lo, hi = value - half, value + half
    outside = (low is not None and hi < low) or (high is not None and lo > high)
    status = "invalid" if outside else "compatible"
    if baseline is None or anchor is None or anchor == baseline:
        standardized = None
    else:
        standardized = (value - baseline) / (anchor - baseline)
    return {"status": status, "standardized": standardized}
