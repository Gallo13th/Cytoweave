import os
import pytest


def test_mapk_sha(tmp_path):
    pytest.importorskip("libsbml")
    from tools.verify.mapk_replay import replay

    bad = tmp_path / "wrong.xml"
    bad.write_text("<sbml/>")
    with pytest.raises(RuntimeError, match="sha256"):
        replay(bad)


@pytest.mark.skipif(
    "BIOMD10_XML" not in os.environ, reason="requires pinned BioModels 10"
)
def test_replay():
    from tools.verify.mapk_replay import replay

    report = replay(os.environ["BIOMD10_XML"])
    assert report["max_diff"] < 1e-4
    assert [p["initial"] for p in report["conservation"]] == [100.0, 300.0, 300.0]
