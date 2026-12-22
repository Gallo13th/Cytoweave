# tests/test_mechanism_risk.py
import json, math, pytest
from cytoweave.mechanism_risk import compare, distinguishing_design


def test_analytical():
    o = compare([0, 0], [3, 4], {"x": (0, 2)}, 1, n=1)
    assert o["kl"] == pytest.approx(12.5)
    assert o["tv"] == math.erf(5 / (2 * math.sqrt(2)))
    assert o["one_minus_tv"] == math.erfc(5 / (2 * math.sqrt(2)))
    assert o["targets"]["x"]["minimax_mse_lower_bound"] == o["one_minus_tv"]
    json.dumps(o, allow_nan=False)


def test_n_scaling_and_erfc():
    a = compare([0], [1], {}, 1, n=1)
    b = compare([0], [1], {}, 1, n=4)
    assert b["kl"] == pytest.approx(4 * a["kl"])
    assert b["one_minus_tv"] == math.erfc(math.sqrt(4) / (2 * math.sqrt(2)))
    far = compare([0], [10], {"z": (0, 10)}, 1)
    assert far["targets"]["z"]["minimax_mse_lower_bound"] > 0
    assert far["one_minus_tv"] == math.erfc(10 / (2 * math.sqrt(2)))


def test_equal_status_not_structural():
    o = compare([2], [2], {"q": (3, 3)}, 1)
    assert o["status"] == "sampled_equal"
    assert "structural" not in o["status"]
    assert o["kl"] == o["tv"] == 0
    assert o["targets"]["q"]["status"] == "sampled_equal"


@pytest.mark.parametrize(
    "args",
    [
        ([0], [0, 1], {}, 1, 1),
        ([0], [0], {}, 0, 1),
        ([0], [0], {}, 1, 0),
        ([math.nan], [0], {}, 1, 1),
        ([math.inf], [0], {}, 1, 1),
        ([0], [0], {}, 1, True),
        ([0], [0], {"x": (1,)}, 1, 1),
        ([0], [0], [], 1, 1),
    ],
)
def test_bad_inputs(args):
    with pytest.raises(ValueError):
        compare(*args)


def test_design():
    d = {"b": ([0], [2]), "a": ([0], [2]), "c": ([0], [1])}
    assert distinguishing_design(d, 1) == "a"
    assert distinguishing_design({"x": ([0], [0])}, 1) is None
    with pytest.raises(ValueError):
        distinguishing_design([], 1)


def test_prediction_gap_cannot_supply_information():
    result = compare([1], [1], {"hidden": (0, 10)}, 1, 100)
    assert result["targets"]["hidden"]["minimax_mse_lower_bound"] == 25
