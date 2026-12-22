"""Finite closed-library comparison. No biological authority."""

import numpy as np
from .mechanism_risk import compare, distinguishing_design


def assess(candidates, training, validation, *, closed=False, atol=1e-4, rtol=1e-7):
    """Each entry is a precomputed (train, validation) prediction pair or None on tool failure."""
    if (
        type(closed) is not bool
        or min(atol, rtol) < 0
        or not np.isfinite([atol, rtol]).all()
    ):
        raise ValueError("invalid contract")

    def vector(x):
        a = np.asarray(x, float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("invalid observations")
        return a

    y, z = vector(training), vector(validation)
    log = {}
    for key, pair in candidates.items():
        if pair is None:
            log[key] = dict(status="tool_failure")
            continue
        a, b = map(vector, pair)
        if a.shape != y.shape or b.shape != z.shape:
            raise ValueError("unmatched observation axes")
        passed = bool(np.allclose(a, y, atol=atol, rtol=rtol))
        valid = bool(np.allclose(b, z, atol=atol, rtol=rtol)) if passed else None
        log[key] = dict(
            status=(
                "compatible"
                if valid
                else "validation_mismatch" if passed else "training_mismatch"
            ),
            training_sse=float(np.sum((a - y) ** 2)),
            validation_sse=float(np.sum((b - z) ** 2)) if passed else None,
        )
    viable = sorted(k for k, v in log.items() if v["status"] == "compatible")
    complete = (
        bool(log)
        and closed
        and all(v["status"] != "tool_failure" for v in log.values())
    )
    unique = viable[0] if len(viable) == 1 and complete else None
    return dict(
        candidates=log,
        compatible=viable,
        selected=unique,
        closed=closed,
        allowed_claim="unique_in_library" if unique is not None else "abstain",
        external_validation="not_tested",
    )


def pair_report(left, right, targets, designs, sigma):
    return dict(
        current=compare(left, right, targets, sigma),
        next_design=distinguishing_design(designs, sigma),
    )
