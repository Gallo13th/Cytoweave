from dataclasses import replace
import re
import pytest

from cytoweave.symbolic import export
from tools.verify.exchange_native import build_model


def test_mapped_variables_and_gain():
    m = build_model()
    r = export(m, {"y": ("B", "k")})
    sa = r.symbols[("state", "A")]
    sb = r.symbols[("state", "B")]
    sk = r.symbols[("parameter", "k")]
    so = r.symbols[("output", "y")]
    assert len({sa, sb, sk, so}) == 4
    assert r.unknown_initials == tuple(m.state_order)
    assert r.reverse[sk][0] == ("parameter", "k")
    assert sk in r.code
    assert sa in r.code and sb in r.code


def test_delay_rejected():
    m = build_model()
    m = replace(m, channels=(replace(m.channels[0], delay=1),))
    with pytest.raises(ValueError):
        export(m, {"y": ("B", None)})


def test_unknown_group_rejected():
    with pytest.raises(ValueError):
        export(build_model(), {"y": ("B", None)}, groups={"missing": "g"})


def test_unknown_output_rejected():
    with pytest.raises(ValueError):
        export(build_model(), {"y": ("missing", None)})


def test_malicious_label_not_interpolated():
    label = 'x"]\n@bad\n#'
    r = export(build_model(), {label: ("B", None)})
    assert label not in r.code and "@bad" not in r.code
    assert ("output", label) in r.symbols
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", r.symbols[("output", label)])


def test_grouped_k_and_duplicate_k2():
    m = build_model()
    m = replace(m, parameters=m.parameters + (replace(m.parameters[0], id="k2"),))
    r = export(m, {"y": ("B", "k"), "z": ("B", "k2")}, groups={"k": "eq", "k2": "eq"})
    s1 = r.symbols[("parameter", "k")]
    s2 = r.symbols[("parameter", "k2")]
    assert s1 == s2
    assert set(r.reverse[s1]) == {("parameter", "k"), ("parameter", "k2")}


def test_input_unknown_ic_and_parameter_tie():
    from tools.verify.p2_symbolic import forced

    model = forced()
    r = export(model, {"obs": ("A", None)}, {"k": "s", "loss": "s"})
    assert r.symbols["input", "dose"] + "(t)" in r.code
    assert r.unknown_initials == ("A", "B")
    assert r.symbols["parameter", "loss"] == r.symbols["parameter", "k"]
    assert export(model, {"obs": ("A", None)}).digest != r.digest
    bad = replace(
        model,
        parameters=(*model.parameters[:2], replace(model.parameters[2], unit="mol")),
    )
    with pytest.raises(ValueError):
        export(bad, {"obs": ("A", None)}, {"k": "s", "loss": "s"})


def test_count_and_unbound_gain():
    m = build_model()
    with pytest.raises(ValueError):
        export(m, {"y": ("B", "unknown")})
    with pytest.raises(ValueError):
        export(
            replace(
                m,
                variables=tuple(
                    replace(v, domain="nonnegative_integer") for v in m.variables
                ),
            ),
            {"y": ("B", None)},
        )
