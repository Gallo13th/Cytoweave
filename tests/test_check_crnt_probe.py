import pytest
from tools.verify.check_crnt_probe import probe, validate_network

N = {"numSpecies": 2, "reactions": [{"source": [1, 0], "target": [0, 1]}]}
BAD = [
    {**N, "reactions": [{"source": [1, 0, 1], "target": [0, 1]}]},
    {**N, "numSpecies": True},
    {**N, "reactions": [{"source": [-1, 0], "target": [0, 1]}]},
    {**N, "reactions": [{"source": [1], "target": [0, 1]}]},
    {**N, "x": 1},
    {**N, "reactions": [{"source": [1, 0], "target": [0, 1], "x": 1}]},
    {**N, "reactions": [{"source": [True, 0], "target": [0, 1]}]},
]


@pytest.mark.parametrize("net", BAD)
def test_reject_bad_input(net):
    with pytest.raises(ValueError):
        validate_network(net)


def test_accept_valid_input():
    validate_network(N)


def good(net):
    rs = net["reactions"]
    if len(rs) == 1:
        x = {
            "numComplexes": 2,
            "numLinkageClasses": 1,
            "stoichRank": 1,
            "deficiency": 0,
            "weaklyReversible": False,
        }
    elif rs[1]["source"] == [2, 0]:
        x = {
            "numComplexes": 4,
            "numLinkageClasses": 2,
            "stoichRank": 1,
            "deficiency": 1,
            "weaklyReversible": False,
        }
    else:
        x = {
            "numComplexes": 2,
            "numLinkageClasses": 1,
            "stoichRank": 1,
            "deficiency": 0,
            "weaklyReversible": True,
        }
    x.update(version=14, numSpecies=2, numReactions=len(rs))
    x["extra"] = {"ok": True}
    return x


def test_probe_ok_extra_and_scope():
    r = probe(good)
    assert r["proof"] is False and r["ok"] is True
    assert [c["status"] for c in r["cases"]] == ["ok"] * 3


def test_wrong_result_not_run_failure():
    def bad(net):
        x = good(net)
        x["stoichRank"] = True
        x["weaklyReversible"] = int(x["weaklyReversible"])
        return x

    assert [c["status"] for c in probe(bad)["cases"]] == ["wrong_result"] * 3
    assert {c["status"] for c in probe(lambda n: [])["cases"]} == {"wrong_result"}


def test_run_failure():
    def boom(net):
        raise RuntimeError("boom")

    d = probe(boom)
    assert [c["status"] for c in d["cases"]] == ["run_failed"] * 3
    assert all(c["error"].startswith("RuntimeError:") for c in d["cases"])


@pytest.mark.parametrize("v", [None, True, 14.0, "14", 19])
def test_incompatible(v):
    def incompatible(net):
        x = good(net)
        if v is None:
            del x["version"]
        else:
            x["version"] = v
        return x

    result = probe(incompatible)
    assert not result["ok"]
    assert {c["status"] for c in result["cases"]} == {"protocol_mismatch"}


def test_unknown_consumer():
    with pytest.raises(ValueError):
        probe(good, 19)


@pytest.mark.parametrize("defect", [False, True])
def test_v19_diagnostics_never_authorize_gym(defect):
    def newer(net):
        result = good(net) | {"version": 19}
        if defect:
            del result["numLinkageClasses"]
        return result

    report = probe(newer)
    assert not report["ok"]
    assert all(c["fields_match"] is not defect for c in report["cases"])
