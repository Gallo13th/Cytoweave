import hashlib

import numpy as np
import pytest

from tools.analysis.screen_studies import check_sparse_h5

h5py = pytest.importorskip("h5py")


@pytest.mark.parametrize("bad", [None, "pointer", "duplicate", "row", "negative"])
def test_sparse_check(tmp_path, bad):
    path = tmp_path/"test.h5"
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["data"] = [-1 if bad == "negative" else 1, 2, 3]
        m["indices"] = [0, 1, 3 if bad == "row" else 2]
        m["indptr"] = np.array([0, 4 if bad == "pointer" else 1, 3], dtype=np.uint32)
        m["shape"] = [3, 2]
        m["features/id"] = [b"a", b"a" if bad == "duplicate" else b"b", b"c"]
        m["barcodes"] = [b"X", b"Y"]
    if bad:
        with pytest.raises(ValueError):
            check_sparse_h5(path)
    else:
        assert check_sparse_h5(path) == (3, 2, hashlib.sha256(path.read_bytes()).hexdigest())


def test_duplicate_arm_and_incomplete_series(tmp_path):
    from itertools import product
    from tools.analysis.screen_studies import inventory

    pairs = list(product(range(5), ["Bcell", "Monocyte"], ["none", "IFNb"]))
    for series, n in [("GSE96583", 5), ("GSE226572", 24), ("GSE306664", 131)]:
        blocks = []
        for i in range(n):
            blocks.append(f"^SAMPLE = GSM{i}\n!Sample_title = sample{i}\n")
            if series == "GSE306664" and i < len(pairs):
                donor, cell, arm = pairs[i]
                for key, val in [("subject id", donor), ("cell type", cell),
                                 ("treatment", arm), ("treatment time", "21 hours")]:
                    blocks.append(f"!Sample_characteristics_ch1 = {key}: {val}\n")
                blocks.append(f"!Sample_supplementary_file_1 = ftp://example.org/GSM{i}_labeled.h5\n")
        (tmp_path/(series+".samples")).write_text("".join(blocks))
        (tmp_path/(series+".txt")).write_text("".join(
            f"!Series_sample_id = GSM{i}\n" for i in range(n)))
    rows = inventory(tmp_path)
    assert len(rows) == 160 and sum(r["selected"] for r in rows) == 20
    p = tmp_path/"GSE306664.samples"
    p.write_text(p.read_text().replace("treatment: IFNb", "treatment: none", 1))
    with pytest.raises(ValueError, match="duplicated"):
        inventory(tmp_path)
    (tmp_path/"GSE226572.txt").write_text("")
    with pytest.raises(ValueError, match="inventory"):
        inventory(tmp_path)
