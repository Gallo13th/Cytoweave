# tests/test_exchange_petab.py
import pytest
from importlib.util import find_spec

pytestmark = pytest.mark.skipif(find_spec("petab") is None, reason="requires petab")

from tools.verify.exchange_sbml import write_model
from tools.verify.exchange_petab import check_tables, write_tables


def _prep(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_model(tmp_path / "model.xml")
    write_tables(tmp_path)
    return tmp_path


def _replace(p, name, old, new):
    f = p / name
    s = f.read_text(encoding="utf-8")
    assert old in s
    f.write_text(s.replace(old, new, 1), encoding="utf-8")


def test_valid_sorted_and_duplicates_preserved(tmp_path):
    p = _prep(tmp_path)
    assert check_tables(p) == [(0.0, 0.0), (1.0, 0.42), (1.0, 0.46), (4.0, 1.27)]


def test_rejects_noise_tamper(tmp_path):
    p = _prep(tmp_path)
    _replace(p, "observables.tsv", "\t0.1\t", "\t0.2\t")
    with pytest.raises(ValueError):
        check_tables(p)


def test_rejects_parameter_tamper(tmp_path):
    p = _prep(tmp_path)
    _replace(p, "parameters.tsv", "0.25", "0.3")
    with pytest.raises(ValueError):
        check_tables(p)


def test_rejects_duplicate_value_tamper(tmp_path):
    p = _prep(tmp_path)
    _replace(p, "measurements.tsv", "0.46", "0.42")
    with pytest.raises(ValueError):
        check_tables(p)


def test_rejects_missing_t2_and_t4_tamper(tmp_path):
    p = _prep(tmp_path / "missing")
    _replace(p, "measurements.tsv", "1.27\t4", "1.27\t2")
    with pytest.raises(ValueError):
        check_tables(p)


def test_rejects_condition_parameter_override(tmp_path):
    p = _prep(tmp_path)
    (p / "conditions.tsv").write_text("conditionId\tk\nc0\t0.3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        check_tables(p)


def test_rejects_alternate_file(tmp_path):
    p = _prep(tmp_path)
    _replace(p, "problem.yaml", "measurements.tsv", "other.tsv")
    with pytest.raises(ValueError, match="manifest"):
        check_tables(p)
