# tests/test_crn_lean.py
from types import SimpleNamespace
import pytest
from cytoweave.crn_lean import generate, _run_lean


def projection(sources=((1, 0),), targets=((0, 1),), states=("A", "B")):
    return SimpleNamespace(sources=sources, targets=targets, states=states)


def test_generate_is_anonymous_and_negates_when_required():
    source, theorem_id = generate(
        projection(states=("A\n#eval 1", "B")), "weakly_reversible", False
    )
    assert theorem_id == "Cytoweave.wr"
    assert "def d : NetworkData := { numSpecies := 2," in source
    assert "¬ d.toNetwork.WeaklyReversible := by decide +kernel" in source
    assert "#print axioms Cytoweave.wr" in source
    assert "#eval" not in source


def test_generate_deficiency_zero():
    source, theorem_id = generate(projection(), "deficiency_zero", True)
    assert theorem_id == "Cytoweave.dz"
    assert "by crnt_deficiency_zero" in source


@pytest.mark.parametrize("name", ["unknown", "", "weakly-reversible"])
def test_generate_rejects_unknown_name(name):
    with pytest.raises(ValueError):
        generate(projection(), name, True)


def test_generate_rejects_bad_basic_arguments():
    with pytest.raises(TypeError):
        generate(projection(), None, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        generate(projection(), "weakly_reversible", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate(projection(), "deficiency_zero", False)


@pytest.mark.parametrize(
    ("p", "error"),
    [
        (projection(sources=[(1, 0)]), TypeError),
        (projection(sources=((1, 0),), targets=((0, 1), (0, 0))), ValueError),
        (projection(sources=((-1, 0),)), ValueError),
        (projection(sources=((True, 0),)), TypeError),
        (projection(sources=((1,),)), ValueError),
        (projection(states=["A", "B"]), TypeError),
        (projection(states=("A", 1)), TypeError),
    ],
)
def test_generate_rejects_malformed_projection(p, error):
    with pytest.raises(error):
        generate(p, "weakly_reversible", True)


@pytest.mark.parametrize(
    ("source", "theorem_id", "project", "timeout", "error"),
    [
        (b"", "T", ".", 1, TypeError),
        ("", "bad name", ".", 1, ValueError),
        ("", "T", None, 1, TypeError),
        ("", "T", ".", None, TypeError),
        ("", "T", ".", 0, ValueError),
    ],
)
def test__run_lean_rejects_bad_arguments_before_subprocess(
    source, theorem_id, project, timeout, error
):
    with pytest.raises(error):
        _run_lean(source, theorem_id, project, timeout)


@pytest.mark.parametrize(
    "bad", ["sorryAx", "Lean.ofReduceBool", "propext, sorryAx", "propext, propext"]
)
def test_axioms_fail_closed(bad):
    from cytoweave.crn_lean import _audit

    assert _audit(f"'T' depends on axioms: [{bad}]", "T") is None
