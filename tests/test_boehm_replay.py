"""Input integrity, pairing, and optional pinned real-data replay."""

import os
from pathlib import Path
import pytest
from tools.verify.boehm_replay import indexed, verify_files, replay


def test_source_change(tmp_path):
    (tmp_path / "conditions.tsv").write_text("different condition")
    with pytest.raises(ValueError, match="conditions.tsv"):
        verify_files(tmp_path)


def test_ambiguous_measurements():
    row = dict(
        observableId="B",
        time="0",
        measurement="1",
        simulationConditionId="model1_data1",
        noiseParameters="sd_B",
    )
    assert indexed([row], "measurement") == {("B", 0.0): 1.0}
    with pytest.raises(ValueError, match="ambiguous"):
        indexed([row, row], "measurement")
    with pytest.raises(ValueError, match="noise"):
        indexed([row | {"noiseParameters": "sd_A"}], "measurement")


@pytest.mark.skipif(
    not os.getenv("BOEHM_PETAB_V1"), reason="requires pinned data on remote host"
)
def test_pinned_replay():
    result = replay(Path(os.environ["BOEHM_PETAB_V1"]))
    assert len(result["rows"]) == 48
    assert result["scope"] == "in_sample_replay"
    for stats in result["scores"].values():
        assert stats["reference_max_abs"] < 1e-5
        assert stats["solver_max_abs"] < 1e-5
