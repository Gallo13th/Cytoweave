"""Exploratory, source-only forecasts across the shared gene universe."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
if __package__:
    from . import ifn_transfer as t
    from .knowledge_audit import D, save
else:
    import ifn_transfer as t
    from knowledge_audit import D, save


def rebuild():
    common, original = t.panel()
    design = common, common.to_frame().assign(symbol=common)
    train = t.source(design, export=False)
    train.to_csv(D/"source.tsv.gz", sep="\t", index=False)
    x, idx = t.response(train, "common", 8, len(common))
    pred = t.context_fit(x)
    table = idx.to_frame(index=False).iloc[:2*len(common)][["cell","gene"]].copy()
    for name, values in pred.items():
        table[name] = values.ravel()
    table.to_csv(D/"forecast.tsv", sep="\t", index=False, float_format="%.12g")
    print("Prediction SHA256", t.digest(D/"forecast.tsv"), flush=True)
    test = t.external(design, export=False)
    test.to_csv(D/"target.tsv.gz", sep="\t", index=False)
    y, index = t.response(test, "common", 5, len(common))
    frame = index.to_frame(index=False).assign(actual=y.ravel())
    cases = frame.merge(pd.read_table(D/"forecast.tsv"), on=["cell","gene"], validate="many_to_one")
    old = pd.read_table(t.OUT/"cases.tsv").query("depth=='common'")
    subset = cases.merge(original[["id","symbol"]], left_on="gene", right_on="id")
    keys = ["donor","cell","gene"]
    cols = ["actual"]+t.MODELS
    np.testing.assert_allclose(subset.assign(gene=subset.symbol).sort_values(keys)[cols],
                               old.sort_values(keys)[cols], atol=1e-10, rtol=1e-10)
    cases.to_csv(D/"cases.tsv.gz", sep="\t", index=False)
    return cases


def summarize(cases, members, groups):
    """Binary term-by-gene incidence. One contribution per distinct gene."""
    ids = pd.Index(sorted(cases.gene.unique()))
    members = members[members.id.isin(ids)].drop_duplicates(["group","id"])
    names = pd.Index(groups)
    rows = names.get_indexer(members.group)
    if not names.is_unique or (rows<0).any():
        raise ValueError("invalid group axis")
    W = csr_matrix((np.ones(len(rows)), (rows, ids.get_indexer(members.id))),
                   shape=(len(names), len(ids)))
    n = W.getnnz(axis=1)
    out = []
    for cell, data in cases.groupby("cell"):
        data = data.set_index(["donor","gene"]).sort_index()
        if (not data.index.is_unique or len(data)!=5*len(ids) or data.index.levshape!=(5,len(ids))
                or not np.isfinite(data[["actual"]+t.MODELS]).all().all()):
            raise ValueError("unbalanced prediction panel")
        result = pd.DataFrame(dict(group=names, cell=cell, measured=n))
        losses = {}
        for name in t.MODELS:
            sq = (data.actual-data[name]).to_numpy().reshape(5,len(ids))**2
            losses[name] = W@sq.T / np.where(n>0, n, np.nan)[:,None]
            result[name] = np.sqrt(losses[name].mean(axis=1))
        gain = losses["pooled"]-losses["typed"]
        result["gain"] = gain.mean(axis=1)
        result["wins"] = np.where(n>0, (gain>0).sum(axis=1), np.nan)
        out.append(result)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    cases = rebuild()
    go = pd.read_table(D/"go_members.tsv.gz").rename(columns={"term":"group"})
    kegg = pd.read_table(D/"path_members.tsv").rename(columns={"path":"group"})
    groups = [*pd.read_table(D/"go_terms.tsv").term, *pd.read_table(D/"maps.tsv").path]
    scores = summarize(cases, pd.concat([go,kegg]), groups)
    save("expanded", scores)
    print(scores[scores.group.isin(pd.read_table(D/"scores.tsv").group)].round(4).to_string(index=False))
