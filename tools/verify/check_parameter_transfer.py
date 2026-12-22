"""Verify local data coverage, aggregations, and notebook replay artifacts."""

from pathlib import Path
from html.parser import HTMLParser
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local-data/parameter-transfer"


def read(name):
    return pd.read_table(OUT / (name + ".tsv"))


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            path = OUT / dict(attrs)["href"]
            if not path.is_file():
                raise FileNotFoundError(path)


def check():
    a = read("cell_cases")
    assert not a.duplicated(["context", "op", "train", "model"]).any()
    assert set(a.train) == {32, 128, 512} and len(a) == 1093 * 3 * 4
    key = ["context", "train"]
    expected = a.groupby(key + ["model"]).l2.mean().unstack()
    saved = read("cell_summary").set_index(key)
    np.testing.assert_allclose(saved.loc[expected.index, expected.columns], expected)
    np.testing.assert_allclose(saved.gain_vs_local, 1 - saved.shared / saved.local)
    base = pd.read_table(OUT.parent / "transfer/atlas_cases.tsv").query(
        "method=='pooled'"
    )
    ids = key + ["op"]
    check = a.query("model=='mean'").merge(
        base.rename(columns={"n": "train"}), on=ids, validate="1:1"
    )
    assert len(check) == 3 * 1093
    np.testing.assert_allclose(check.l2_x, check.l2_y)
    c = read("curve_cases")
    raw = pd.read_csv(OUT / "puromycin.csv").set_index("rownames")
    assert len(c) == 115 and c.mode_name.nunique() == 5
    for _, g in c.groupby("mode_name"):
        pd.testing.assert_frame_equal(
            g.set_index("rownames")[raw.columns].sort_index(), raw
        )
    sq = (c.rate - c.prediction) ** 2
    scores = sq.groupby([c.mode_name, c.state, c.conc]).mean().groupby(level=0).mean()
    np.testing.assert_allclose(
        np.sqrt(scores),
        read("curve_summary").set_index("mode_name").loc[scores.index, "rmse"],
    )
    t = read("thermal_cases")
    obs = pd.read_csv(ROOT / "docs/math/ascorbate.csv").melt(
        ["celsius", "initial_molar"], var_name="minutes", value_name="remaining"
    )
    obs.minutes = obs.minutes.astype(float)
    keys = ["celsius", "initial_molar", "minutes"]
    joined = obs.merge(t, on=keys, validate="1:1")
    assert len(t) == len(joined) == 60
    np.testing.assert_allclose(joined.remaining_x, joined.remaining_y)
    assert np.all(t.loc[t.minutes == 0, "arrhenius"] == 100)
    u = t[t.minutes > 0]
    for method in ["constant", "nearest", "arrhenius"]:
        q = (u[method] - u.remaining) ** 2
        scores = np.r_[q.groupby(u.celsius).mean(), q.mean()]
        np.testing.assert_allclose(np.sqrt(scores), read("thermal_summary")[method])
    trace = read("updates")
    assert (
        trace["rank"].tolist() == [1, 2, 2, 2, 2]
        and trace.slope_sd.is_monotonic_decreasing
    )
    Links().feed((OUT / "index.html").read_text())
    cells = json.loads((OUT / "study.ipynb").read_text())["cells"]
    assert len(cells) >= 10 and all(
        c["execution_count"]
        and not any(o["output_type"] == "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    )
    print(
        "Verified 1,093 cell cases per split, 23 enzyme rates, 10 thermal trajectories, and notebook links."
    )


if __name__ == "__main__":
    check()
