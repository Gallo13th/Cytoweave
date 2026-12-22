import numpy as np
import pytest
from cytoweave.panel_support import audit_panel, split_room


def test_repeated_identity_weighting():
    loss = np.array([[10.0, 0.0, 10.0], [10.0, 10.0, 0.0], [4.0, 8.0, 2.0]])
    r = audit_panel(loss, 0, ["a", "a", "b"])
    np.testing.assert_allclose(r.macro_losses, [7.0, 6.5, 3.5])
    np.testing.assert_allclose(r.gains_vs_baseline, [0.0, 0.5, 3.5])
    np.testing.assert_array_equal(r.winning_identities, [0, 1, 2])
    assert (
        r.best_fixed_loss,
        r.identity_oracle_loss,
        r.record_oracle_loss,
    ) == pytest.approx((3.5, 3.5, 1.0))


def test_column_reorder():
    loss = np.array([[10.0, 0.0, 10.0], [10.0, 10.0, 0.0], [4.0, 8.0, 2.0]])
    r1 = audit_panel(loss, 0, ["a", "a", "b"])
    r2 = audit_panel(loss[:, [2, 0, 1]], 1, ["a", "a", "b"])
    idx = [2, 0, 1]
    np.testing.assert_allclose(r2.macro_losses, r1.macro_losses[idx])
    np.testing.assert_allclose(r2.gains_vs_baseline, r1.gains_vs_baseline[idx])
    np.testing.assert_array_equal(r2.winning_identities, r1.winning_identities[idx])
    assert (
        r2.best_fixed_loss,
        r2.identity_oracle_loss,
        r2.record_oracle_loss,
    ) == pytest.approx(
        (r1.best_fixed_loss, r1.identity_oracle_loss, r1.record_oracle_loss)
    )


def test_zero_and_single_identity():
    r = audit_panel(np.zeros((2, 2)), 1, ["a", "b"])
    np.testing.assert_allclose(r.macro_losses, [0.0, 0.0])
    np.testing.assert_allclose(r.gains_vs_baseline, [0.0, 0.0])
    np.testing.assert_array_equal(r.winning_identities, [0, 0])


@pytest.mark.parametrize(
    "loss, baseline, ids",
    [
        (None, 0, ["a"]),
        ([], 0, []),
        ([[1.0, np.nan]], 0, ["a"]),
        ([[-1.0, 2.0]], 0, ["a"]),
        ([[1.0, 2.0]], True, ["a"]),
        ([[1.0, 2.0]], 2, ["a"]),
        ([[1.0, 2.0]], 0, [""]),
        ([[1.0, 2.0], [2.0, 1.0]], 0, ["a"]),
        ([[1.0, 2.0]], 0, [None]),
    ],
)
def test_invalid(loss, baseline, ids):
    with pytest.raises((ValueError, TypeError)):
        audit_panel(loss, baseline, ids)


def test_exhaustive_oracles():
    from itertools import product

    x = np.array([[1, 4], [3, 1], [5, 2], [1, 8]], float)
    ids = ["a", "a", "b", "c"]
    weights = np.array([1 / 6, 1 / 6, 1 / 3, 1 / 3])

    def exhaustive(index):
        return min(
            sum(w * x[i, choice[j]] for i, (j, w) in enumerate(zip(index, weights)))
            for choice in product(range(2), repeat=max(index) + 1)
        )

    a = audit_panel(x, 0, ids)
    assert a.record_oracle_loss == pytest.approx(exhaustive([0, 1, 2, 3]))
    assert a.identity_oracle_loss == pytest.approx(exhaustive([0, 0, 1, 2]))
    assert a.best_fixed_loss == pytest.approx(exhaustive([0, 0, 0, 0]))
    assert a.record_oracle_loss < a.identity_oracle_loss < a.best_fixed_loss


def test_split_assumptions_and_rounding():
    # Fixed signal 2, baseline zero, independent +/- 1 error on each half.
    gt = np.array([1.0, 1.0, 3.0, 3.0])
    td = np.array([1.0, 3.0, 1.0, 3.0])
    b = (gt**2).mean()
    d = ((gt - td) ** 2).mean()
    center, lo, hi = split_room(b, d, rounding=0.5)
    assert center == pytest.approx(1 - ((gt - 2) ** 2).mean() / b)
    assert lo == pytest.approx(1 - 2.5 / 9)
    assert hi == pytest.approx(1 - 1.5 / 11)
    # Twice as much noise standard deviation on duplicate half.
    assert split_room(b, 5, ratio=4)[0] == pytest.approx(center)
    assert split_room(1.0, 3.0)[0] < 0
    # Copying the evaluation half violates independence and overstates room.
    assert split_room(b, 0)[0] > center
    for bad in [(0, 1), (1, -1), (1, np.inf)]:
        with pytest.raises(ValueError):
            split_room(*bad)
    with pytest.raises(ValueError):
        split_room(1, 1, rounding=1)
