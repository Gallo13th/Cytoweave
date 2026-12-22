import pytest
from tools.verify.crnt_witness import witness


def N(n, *rx):
    return {"numSpecies": n, "reactions": [{"source": a, "target": b} for a, b in rx]}


def test_oscillation_sign_rename_reorder():
    net = N(3, ([0, 1, 0], [1, 0, 0]), ([0, 0, 1], [1, 0, 0]))
    w = witness(net, "oscillation")
    assert w["species"] == 0 and w["sign"] == 1
    net_neg = N(3, ([1, 0, 0], [0, 1, 0]), ([1, 0, 0], [0, 0, 1]))
    w = witness(net_neg, "oscillation")
    assert w["species"] == 0 and w["sign"] == -1
    reordered = N(3, ([0, 0, 1], [1, 0, 0]), ([0, 1, 0], [1, 0, 0]))
    assert witness(reordered, "oscillation")["species"] == 0


def test_homeostasis_scale_symbol_rename_reorder_third_term():
    pos = ([1, 2], [3, 0])
    neg = ([1, 1], [0, 2])
    net = N(2, pos, neg)
    assert witness(net, "homeostasis") == {
        "kind": "homeostasis",
        "balance_row": 0,
        "species": 1,
        "k_num_reaction": 1,
        "k_den_reaction": 0,
        "coefficient": [1, 2],
    }
    w = witness(N(2, neg, pos), "homeostasis")
    assert w["species"] == 1
    assert w["k_num_reaction"] == 0 and w["k_den_reaction"] == 1
    assert w["coefficient"] == [1, 2]
    renamed = N(2, ([2, 1], [0, 3]), ([1, 1], [2, 0]))
    w = witness(renamed, "homeostasis")
    assert w["species"] == 0
    assert w["k_num_reaction"] == 1 and w["k_den_reaction"] == 0
    assert w["coefficient"] == [1, 2]
    minus = N(2, ([0, 1], [1, 0]), ([1, 1], [0, 2]))
    w = witness(minus, "homeostasis")
    assert w["species"] == 0
    assert w["k_num_reaction"] == 0 and w["k_den_reaction"] == 1
    assert w["coefficient"] == [1, 1]
    bad = N(2, pos, neg, ([0, 1], [1, 0]))
    assert witness(bad, "homeostasis") is None
    assert witness(bad, "oscillation") is None
