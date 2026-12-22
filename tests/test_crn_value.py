import pytest
from types import SimpleNamespace as N
from cytoweave.crn_value import parse19

KS = (
    "numSpecies",
    "numReactions",
    "numComplexes",
    "numLinkageClasses",
    "numStrongLinkageClasses",
    "stoichRank",
    "deficiency",
    "conservationLawDim",
)


def bad(d, p):
    with pytest.raises(ValueError):
        parse19(d, p)


def base():
    p = N(
        states=("X", "Y"),
        sources=((1, 0), (0, 1), (1, 1)),
        targets=((0, 1), (1, 1), (1, 0)),
    )
    d = dict(
        version=19,
        numSpecies=2,
        numReactions=3,
        numComplexes=3,
        numLinkageClasses=1,
        numStrongLinkageClasses=1,
        stoichRank=2,
        deficiency=0,
        conservationLawDim=0,
        weaklyReversible=True,
    )
    return d, p


def test_ok():
    d, p = base()
    d["x"] = 1
    r = parse19(d, p)
    assert set(r) == set(d) - {"x"} and r["version"] == 19
    d["version"] = True
    bad(d, p)
    d["version"] = 18
    bad(d, p)


BAD = {
    "numSpecies": 3,
    "numReactions": 2,
    "numComplexes": 4,
    "numLinkageClasses": 2,
    "numStrongLinkageClasses": 2,
    "stoichRank": 3,
    "deficiency": 1,
    "conservationLawDim": 1,
}


@pytest.mark.parametrize("k,v", BAD.items())
def test_mismatch(k, v):
    d, p = base()
    d[k] = v
    bad(d, p)


@pytest.mark.parametrize("k", KS)
def test_bool_neg(k):
    d, p = base()
    d[k] = True
    bad(d, p)
    d, p = base()
    d[k] = -1
    bad(d, p)


def test_wr():
    p = N(states=("X",), sources=((1,),), targets=((0,),))
    d = dict(
        version=19,
        numSpecies=1,
        numReactions=1,
        numComplexes=2,
        numLinkageClasses=1,
        numStrongLinkageClasses=2,
        stoichRank=1,
        deficiency=0,
        conservationLawDim=0,
        weaklyReversible=True,
    )
    bad(d, p)
    d["weaklyReversible"] = False
    assert parse19(d, p)["weaklyReversible"] is False
    d, p = base()
    d["weaklyReversible"] = 1
    bad(d, p)
