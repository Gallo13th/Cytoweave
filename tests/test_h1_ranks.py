"""Optional scorer parity in the pinned cell-eval environment."""

import numpy as np
import pytest

pytest.importorskip("pdex")
from pdex import mwu
from tools.analysis.h1_ranks import index, ranked


@pytest.mark.parametrize("m,n", [(3, 5), (78, 211), (1200, 38176)])
def test_reference_reuse(m, n):
    rng = np.random.default_rng(42)
    x, y = [rng.integers(0, 17, (k, 17)).astype("float32") for k in [m, n]]
    x[:, 0] = y[:, 0] = 0
    x[:, 1] = 0
    y[:, 1] = 1
    ref = y.T.copy()
    a, b = ranked(x.T.copy(), ref, index(ref))
    expected = mwu(x, y)
    np.testing.assert_array_equal(a, expected.statistic)
    np.testing.assert_allclose(b, expected.pvalue, rtol=1e-12, atol=1e-14)
