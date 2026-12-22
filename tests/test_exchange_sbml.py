import pytest
from importlib.util import find_spec

pytestmark = pytest.mark.skipif(
    find_spec("libsbml") is None, reason="requires python-libsbml"
)
from tools.verify.exchange_sbml import write_model, check_model


def _tamper(path, fn):
    import libsbml

    write_model(path)
    d = libsbml.readSBML(str(path))
    fn(d.getModel())
    libsbml.writeSBML(d, str(path))
    return path


def test_ok(tmp_path):
    p = tmp_path / "ok.xml"
    write_model(p)
    assert check_model(p) == (2.0, 0.0, 0.25)


@pytest.mark.parametrize(
    "fn",
    [
        lambda m: m.getParameter(0).setValue(0.5),
        lambda m: m.getSpecies(0).setInitialAmount(3.0),
        lambda m: m.getReaction(0).setReversible(True),
        lambda m: m.getReaction(0).getReactant(0).setStoichiometry(2.0),
        lambda m: m.getReaction(0).getKineticLaw().setFormula("k*B"),
        lambda m: m.getSpecies(1).setBoundaryCondition(True),
        lambda m: m.getReaction(0).getProduct(0).setConstant(False),
        lambda m: m.getReaction(0).getKineticLaw().createLocalParameter().setId("x"),
        lambda m: m.createEvent().setId("e"),
        lambda m: m.getUnitDefinition(0).getUnit(0).setExponent(-2),
    ],
)
def test_bad(tmp_path, fn):
    p = tmp_path / "bad.xml"
    _tamper(p, fn)
    with pytest.raises(ValueError):
        check_model(p)
