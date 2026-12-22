"""Finite loss panels and conditional split-half noise diagnostics."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PanelAudit:
    macro_losses: np.ndarray
    gains_vs_baseline: np.ndarray
    winning_identities: np.ndarray
    best_fixed_loss: float
    identity_oracle_loss: float
    record_oracle_loss: float


def audit_panel(loss, baseline, identities):
    """Average repeats within identity, then give identities equal weight.

    All columns must be complete on the same records. Oracle losses use the
    answers to select one existing column, never to construct a new prediction.
    """
    x = np.asarray(loss)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real loss matrix")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected nonnegative finite losses")
    if (
        isinstance(baseline, bool)
        or not isinstance(baseline, (int, np.integer))
        or not 0 <= baseline < x.shape[1]
    ):
        raise ValueError("invalid baseline index")
    if isinstance(identities, (str, bytes)):
        raise TypeError("expected a sequence of identifiers")
    ids = list(identities)
    if len(ids) != len(x) or any(not isinstance(k, str) or not k.strip() for k in ids):
        raise ValueError("one nonempty string per record required")
    groups = {}
    for i, k in enumerate(ids):
        groups.setdefault(k, []).append(i)
    with np.errstate(over="raise", invalid="raise"):
        by_id = np.stack([x[ix].mean(axis=0) for ix in groups.values()])
        macro = by_id.mean(axis=0)
        rec = np.mean([x[ix].min(axis=1).mean() for ix in groups.values()])
        return PanelAudit(
            macro,
            macro[baseline] - macro,
            (by_id < by_id[:, [baseline]]).sum(axis=0),
            float(macro.min()),
            float(by_id.min(axis=1).mean()),
            float(rec),
        )


def split_room(baseline_mse, duplicate_mse, *, ratio=1.0, rounding=0.0):
    """Plug-in fractional MSE headroom and rounding endpoints, not a CI.

    Only for matching unweighted MSE, conditionally unbiased uncorrelated
    halves and predictions orthogonal to evaluation noise. Ratio is duplicate
    noise variance divided by evaluation noise variance. Keep signed outputs.
    """
    args = np.asarray([baseline_mse, duplicate_mse, ratio, rounding])
    if (
        args.shape != (4,)
        or args.dtype.kind not in "iuf"
        or not np.isfinite(args).all()
    ):
        raise ValueError("expected finite scalar inputs")
    b, d, k, e = map(float, args)
    if min(d, k, e) < 0 or b <= e:
        raise ValueError("need nonnegative inputs and strictly positive baseline range")

    def room(base, dup):
        return 1.0 - (dup / (1.0 + k)) / base

    vals = room(b, d), room(b - e, d + e), room(b + e, max(0.0, d - e))
    if not np.isfinite(vals).all():
        raise ArithmeticError("rescale losses")
    return vals
