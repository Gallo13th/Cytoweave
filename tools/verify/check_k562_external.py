"""Cross-check external evaluation tables from the locked local inputs."""

import json, sys, re
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.analysis.k562_external import D, K, DOC, ROOT, METHODS, digest, verify
from tools.analysis.k562_kinetics import diagnostic


def read(k):
    return pd.read_table(D / (k + ".tsv"))


def main():
    verify()
    for f in ["k562-external.sha256", "k562-external-predictions.sha256"]:
        for row in (DOC / f).read_text().splitlines():
            sig, path = row.split("  ")
            assert digest(ROOT / path) == sig
    f = read("frozen")
    assert len(f) == 24174 and "f120" not in f
    np.testing.assert_allclose(f.offset, diagnostic(f).offset, atol=1e-10)
    v = read("cases")
    assert not v.duplicated(["gene", "task", "rep"]).any()
    y = read("reads").set_index("gene")
    s = read("samples")
    for g, prefix in [("label", ""), ("control", "control_")]:
        for k in ["new", "depth"]:
            assert y[prefix + k].sum() == s.loc[s.group == g, k].sum()
    a = v.query('task=="nasc120"')
    np.testing.assert_allclose(a.target, (y.new / y.depth).loc[a.gene])
    m = a.merge(f, on=["gene", "rep"], validate="1:1")
    assert len(m) == len(a)
    for k in METHODS:
        np.testing.assert_array_equal(m[k + "_x"], m[k + "_y"])
    early = (
        pd.read_table(K / "pulse.tsv")
        .query("compartment=='total'")
        .set_index(["gene", "rep"])
    )
    b = v.query("task=='source_matched'")
    np.testing.assert_allclose(b.target, early.f120.loc[list(zip(b.gene, b.rep))])
    w = read("wash").set_index(["gene", "rep"])
    for end in [8, 12]:
        c = v[v.task == "chase" + str(end)]
        q = w.loc[list(zip(c.gene, c.rep))]
        np.testing.assert_allclose(
            c.target, 1 - q["n" + str(end)] / q["d" + str(end)], atol=1e-12
        )
    n = read("nano").set_index(["gene", "rep"])
    c = v.query("task=='nano'")
    q = n.loc[list(zip(c.gene, c.rep))]
    spike = n.loc["ERCC-00048"]
    np.testing.assert_allclose(
        c.target,
        (1 - q["120"] / q["0"] * c.rep.map(spike["0"] / spike["120"]).values).clip(
            lower=0
        ),
    )
    targets = set(pd.read_table(K.parent / "k562-evidence/members.tsv").gene)
    for r in read("scores").itertuples():
        z = v[v.task == r.task]
        if r.panel == "pathway":
            z = z[z.gene.isin(targets)]
        elif r.panel != "all":
            z = z[z.depth >= int(r.panel[1:])]
        assert len(z) == r.rows and z.gene.nunique() == r.genes
        weights = 1 / z.groupby("gene").rep.transform("size")
        e = z[r.method] - z.target
        np.testing.assert_allclose(
            [r.rmse, r.mae, r.bias],
            [
                np.sqrt(np.average(e**2, weights=weights)),
                np.average(e.abs(), weights=weights),
                np.average(e, weights=weights),
            ],
            atol=1e-12,
        )
    html = (D / "index.html").read_text()
    assert "data:image/png" in html and all(
        (D / p).is_file() for p in re.findall('href="([^"]+)"', html)
    )
    assert all(
        c["execution_count"] and all(o["output_type"] != "error" for o in c["outputs"])
        for c in json.loads((D / "study.ipynb").read_text())["cells"]
        if c["cell_type"] == "code"
    )
    print("Frozen forecasts, inputs, all panels and notebook verified.")


if __name__ == "__main__":
    main()
