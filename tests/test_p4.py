import hashlib
import json

import numpy as np
import pytest

from tools.analysis.p4 import audit, models


from tools.analysis.p4_report import direction


def test_duality():
    t = np.array([1.0, 2.0, 4.0])
    scale = np.array([1.0, 0.6])
    x = 1 - scale[:, None] * np.exp(-0.2 * t)
    for matrix, label in [(x, "up"), (1 - x, "down")]:
        p, r = models(matrix, t, 8)
        assert r[0][1] == label
        expected = scale * np.exp(-1.6)
        np.testing.assert_allclose(
            p["full"], expected if label == "down" else 1 - expected, atol=0.025
        )
        np.testing.assert_allclose(
            models(matrix[::-1], t, 8)[0]["full"][::-1], p["full"]
        )
    a = [(0.01, "up"), (0.03, "down")]
    b = [(0.01, "down"), (0.03, "up")]
    assert direction([a, a], 100) == "up"
    assert direction([a, b], 100) is None
    assert direction([a, a], 99) is None
    assert direction([[(0.01, "up"), (0.011, "down")]] * 2, 120) is None


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(3),
        np.zeros((3, 2)),
        np.zeros((3, 4)),
        np.empty((0, 3)),
    ],
)
def test_models_bad_shape(bad):
    with pytest.raises(ValueError):
        models(bad, np.array([1.0, 2.0, 3.0]), 8.0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
def test_models_invalid_fraction_values(value):
    t = np.array([1.0, 2.0, 4.0])
    x = np.full((3, 3), 0.5)
    x[0, 0] = value
    with pytest.raises(ValueError):
        models(x, t, 8.0)


def test_audit_rejects_tamper(tmp_path):
    target = tmp_path / "data.bin"
    target.write_bytes(b"original")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({str(target.resolve()): digest}))

    audit(str(manifest))

    target.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        audit(str(manifest))
