"""Exploratory GErel co-target constraint on the frozen IFN study."""
import gzip
import hashlib
import io
import json

import numpy as np
import pandas as pd

from cytoweave.knowledge_graph import kgml
from cytoweave.structured_mean import fit_cv, shared_targets
from ifn_transfer import response
from knowledge_audit import D, ROOT, crosswalk

OUT = D.parent/"jak-transfer"
GRID = np.array([0., .01, .1, 1., 10., 100.])
DIGESTS = dict(source="ce72de5910a8f01aa92b9c8d18f5eca82fab5c1505409e9df831fe5a44d1db94",
               target="e7dcaa2e23038da30f10fec1fd5288fdec0dcf887c15a352353bed9b4b7b0fff")


def design():
    manifest = (D/"snapshot.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "6eab32f2c0f512acd2b88ba20c7108a20e460c55623920d44258caae7f3eb100":
        raise ValueError("changed design")
    def checked(path):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != json.loads(manifest)[str(path.relative_to(ROOT))]:
            raise ValueError("changed input")
        return raw
    checked(D.parent/"replicate-study/hgnc.tsv")
    aliases = crosswalk()[1]
    common = set(pd.read_table(io.BytesIO(checked(D.parent/"study-screen/common.tsv"))).id)
    g = kgml(checked(D/"kegg/get_hsa04630_kgml"))
    entries = {key:{v[4:] for v in item["name"].split() if v.startswith("hsa:")}
               for key,item in g["entries"].items()}
    ids = sorted({aliases[i] for genes in entries.values() for i in genes if aliases.get(i) in common})
    edges = {(r["entry1"],r["entry2"]) for r in g["relations"]
             if r["type"]=="GErel" and any(s["name"]=="expression" for s in r["subtypes"])}
    upstream, downstream = map(set,zip(*edges))
    if (len(ids),len(edges),len(upstream),len(downstream)) != (158,99,9,11):
        raise ValueError("different map topology")
    targets = {aliases[i] for node in downstream for i in entries[node] if aliases.get(i) in common}
    return ids, np.array([gene in targets for gene in ids])


def panel(name, ids):
    with gzip.open(D/(name+".tsv.gz")) as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest()!=DIGESTS[name]:
        raise ValueError("changed "+name)
    raw = pd.read_table(io.BytesIO(data))
    x, idx = response(raw[raw.gene.isin(ids)], "common", 8 if name=="source" else 5, len(ids))
    if list(idx.levels[2]) != ids:
        raise ValueError("feature order")
    return x, idx


def train(ids, mask):
    x, idx = panel("source",ids)
    forecasts = {"typed":x.mean(0), "pooled":np.broadcast_to(x.mean((0,1)),x.shape[1:]),
                 "zero":np.zeros_like(x[0])}
    cv = []
    rng = np.random.default_rng(20261216)
    groups = {"graph":mask,"all":np.ones_like(mask)}
    groups.update({f"random{i}":rng.permutation(mask) for i in range(200)})
    for name, keep in groups.items():
        sub = x[:,:,keep]
        b = shared_targets(np.ones((1,sub.shape[2])))
        fitted, weight, losses = fit_cv(sub,b,GRID)
        forecasts[name] = x.mean(0)
        forecasts[name][:,keep] = fitted
        cv.extend(dict(model=name, weight=w, selected=w==weight, subset_mse=loss)
                  for w,loss in zip(GRID,losses))
    frame = idx.to_frame(index=False).iloc[:2*len(ids)][["cell","gene"]].copy()
    frame["cotarget"] = np.tile(mask,2)
    pd.concat([frame,pd.DataFrame({k:v.ravel() for k,v in forecasts.items()})],axis=1).to_csv(
        OUT/"forecast.tsv",sep="\t",index=False,float_format="%.12g")
    pd.DataFrame(cv).to_csv(OUT/"cv.tsv",sep="\t",index=False)
    return hashlib.sha256((OUT/"forecast.tsv").read_bytes()).hexdigest()


def run():
    OUT.mkdir(exist_ok=True)
    ids, mask = design()
    lock = train(ids,mask)
    print("GErel targets",mask.sum(),"forecast",lock,flush=True)
    raw = (OUT/"forecast.tsv").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=lock:
        raise ValueError("forecast changed")
    f = pd.read_table(io.BytesIO(raw))
    y, index = panel("target",ids)
    cases = index.to_frame(index=False).assign(actual=y.ravel())
    cases.merge(f.iloc[:,:8],on=["cell","gene"],validate="many_to_one").to_csv(
        OUT/"cases.tsv",sep="\t",index=False)
    rows = []
    for group, keep in [("pathway",np.ones_like(mask)),("cotarget",mask)]:
        obs = y[:,:,keep]
        for name in f.columns[3:]:
            if group=="cotarget" and name.startswith("random"):
                continue
            p = f[name].to_numpy().reshape(2,-1)[:,keep]
            err = ((obs-p)**2).mean(-1)
            for j,label in enumerate(["B","CD14","both"]):
                mse = err[:,j] if j<2 else err.mean(1)
                rows.append(dict(group=group,model=name,cell=label,rmse=np.sqrt(mse.mean()),
                                 **dict(zip(index.levels[0],mse))))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"scores.tsv",sep="\t",index=False)
    return results


if __name__=="__main__":
    result = run()
    print(result.query("cell=='both'").iloc[:5])
