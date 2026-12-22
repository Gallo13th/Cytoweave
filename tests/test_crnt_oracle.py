import pytest
from tools.verify.crnt_oracle import compare, oracle


def test_exact_rank_beats_float():
    a = 10**16
    net = {
        "numSpecies": 2,
        "reactions": [
            {"source": [0, 0], "target": [a, 1]},
            {"source": [0, 0], "target": [a + 1, 1]},
        ],
    }
    out = oracle(net)
    assert out["stoichRank"] == 2
    assert out["numComplexes"] == 3
    assert out["weaklyReversible"] is False


def test_empty_network():
    net = {"numSpecies": 3, "reactions": []}
    assert oracle(net) == {
        "numSpecies": 3,
        "numComplexes": 0,
        "numReactions": 0,
        "numLinkageClasses": 0,
        "numStrongLinkageClasses": 0,
        "stoichRank": 0,
        "conservationLawDim": 3,
        "deficiency": 0,
        "weaklyReversible": True,
    }


def test_multiple_branches():
    net = {
        "numSpecies": 2,
        "reactions": [
            {"source": [1, 0], "target": [0, 1]},
            {"source": [0, 1], "target": [1, 0]},
            {"source": [0, 0], "target": [2, 0]},
        ],
    }
    o = oracle(net)
    assert (
        o["numComplexes"],
        o["numLinkageClasses"],
        o["numStrongLinkageClasses"],
        o["stoichRank"],
        o["deficiency"],
    ) == (4, 2, 3, 2, 0)
    assert o["weaklyReversible"] is False


def test_parallel_channels_and_self_loop():
    net = {
        "numSpecies": 2,
        "reactions": [
            {"source": [1, 0], "target": [0, 1]},
            {"source": [1, 0], "target": [0, 1]},
            {"source": [0, 1], "target": [1, 0]},
            {"source": [1, 0], "target": [1, 0]},
        ],
    }
    o = oracle(net)
    assert (
        o["numReactions"],
        o["numComplexes"],
        o["stoichRank"],
        o["numLinkageClasses"],
        o["numStrongLinkageClasses"],
    ) == (4, 2, 1, 1, 1)
    assert o["weaklyReversible"] is True


def test_compare_strict_types_and_unknown():
    net = {"numSpecies": 1, "reactions": []}
    base = oracle(net)
    rec = {"version": 19, **base}
    assert compare(net, rec) == []
    bad = dict(rec)
    bad["numSpecies"] = True
    bad["weaklyReversible"] = 1
    assert compare(net, bad) == ["numSpecies", "weaklyReversible"]
    extra = dict(rec)
    extra["mystery"] = 0
    assert compare(net, extra) == []
    with pytest.raises(ValueError):
        compare(net, {"version": True, **base})
    with pytest.raises(ValueError):
        compare(net, {"version": 18, **base})
    with pytest.raises(ValueError):
        compare(net, [])


def test_exhaustive():
    from tools.verify.crnt_oracle import audit, networks
    import json
    from tools.verify.check_crnt_probe import CASES

    assert len({json.dumps(n) for n in networks()}) == 516
    for _, net, expected in CASES:
        assert oracle(net).items() >= expected.items()

    def damaged(nets):
        result = [oracle(n) | {"version": 19} for n in nets]
        result[512]["numReactions"] = 1
        return result

    out = audit(damaged)
    assert not out["proof"]
    assert [(f["index"], f["fields"]) for f in out["failures"]] == [
        (512, ["numReactions"])
    ]
    with pytest.raises(ValueError):
        audit(lambda nets: [])
