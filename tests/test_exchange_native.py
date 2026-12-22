from importlib.util import find_spec
import xml.etree.ElementTree as ET

import pytest

from tools.verify import exchange_native as native
from tools.verify import exchange_petab as petab
from tools.verify import exchange_sbml as sbml


pytestmark = pytest.mark.skipif(find_spec("petab") is None, reason="requires petab")


def fixed_exchange(tmp_path):
    sbml.write_model(tmp_path / "model.xml")
    petab.write_tables(tmp_path)
    return tmp_path


def test_fixed_sample(tmp_path):
    folder = fixed_exchange(tmp_path)
    rows = petab.check_tables(folder)

    report = native.audit(folder)

    assert report["ok"] is True
    assert report["model_digest"]
    assert report["observations"] == [0.0, 0.42, 0.46, 1.27]
    assert report["predictions_B"][1] == report["predictions_B"][2]
    assert report["times"] == [float(t) for t, _ in rows]
    assert len(report["predictions_B"]) == len(rows)
    for key in (
        "max_error_analytic",
        "max_error_reference",
        "max_mass_error",
        "max_nonnegative_error",
    ):
        assert report[key] <= 1e-9


def test_changed_k_is_rejected(tmp_path):
    folder = fixed_exchange(tmp_path)
    path = folder / "model.xml"

    tree = ET.parse(path)
    changed = False
    for node in tree.getroot().iter():
        if node.get("id") == "k" or node.get("name") == "k":
            node.set("value", "0.5")
            changed = True
    assert changed

    tree.write(path, encoding="utf-8", xml_declaration=True)

    with pytest.raises(ValueError):
        native.audit(folder)
