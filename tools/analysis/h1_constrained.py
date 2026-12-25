"""Evaluate one frozen candidate in the 2025 normalized expression space."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl
import anndata as ad
from cell_eval._types import PerturbationAnndataPair
from cell_eval.metrics._anndata import mae, discrimination_score
from cell_eval.metrics._de import de_overlap_metric
from cell_eval._types._de import initialize_de_comparison
from cytoweave.mae_gate import select, project
from .h1_frontier import forecast, ROOT, CAP, C, KEY, arc, D
from .h1_ranks import cached_de


def freeze():
    table = pd.read_table("screen.tsv")
    public = pd.read_table(ROOT/"docs/audit/vcc/25_validation.tsv")
    chosen = select(table.to_dict("records"),CAP,float(public.des.median()),float(public.pds.median()))
    if chosen is None:
        raise ValueError("no feasible forecast")
    Path("gate.json").write_text(json.dumps(dict(validation=chosen,cap=CAP),indent=2))


def score(split, matched=False):
    tag = split + ("-matched" if matched else "")
    choice = json.loads(Path("gate.json").read_text())["validation"]["name"]
    _, names, genes, b, pred = next(a for a in forecast(split) if a[0]==choice)
    bank = np.load("bank.npy")
    source = bank[:400 if matched else 1200]
    rng = np.random.default_rng(42)
    priority = np.where(source>0,source, -rng.random(source.shape))
    ranks = (-priority).argsort(axis=0).argsort(axis=0).astype(np.int16)
    ctrl = bank[1200:1600] if matched else bank[1200:]
    # Each prediction uses the same vector of training controls as reference.
    ctrl = ctrl * (b / np.maximum(ctrl.mean(0,dtype=float), 1.e-12)).astype("float32")
    if ctrl.max()>15:
        raise ValueError("control range")
    n = len(source)
    mem = np.memmap(tag+".f32",dtype="float32",mode="w+",shape=(n*len(names)+len(ctrl),len(genes)))
    mem[-len(ctrl):]=ctrl
    for i, row in enumerate(pred):
        mem[i*n:(i+1)*n] = project(source,ranks,row,b,rng.random(len(b)))
        if i%10==0:
            print("generated", i,flush=True)
    obs = np.concatenate([np.repeat(names,n),np.repeat(C,len(ctrl))])
    def obj(x,y):
        return ad.AnnData(x,obs=pd.DataFrame({KEY:y},index=np.arange(len(y)).astype(str)),
                          var=pd.DataFrame(index=genes))
    de = cached_de(obj(mem,obs),groupby=KEY,reference=C,threads=6,is_log1p=True,epsilon=0.)
    de.write_parquet(tag+"-pred.parquet")
    means = np.stack([mem[i*n:(i+1)*n].mean(0,dtype=float) for i in range(len(names))]+[ctrl.mean(0,dtype=float)])
    np.save(tag+"-means.npy",means)
    del mem
    Path(tag+".f32").unlink()
    evaluate(split, matched)


def evaluate(split, matched=False):
    tag = split + ("-matched" if matched else "")
    if split=="Validation":
        a=np.load(arc.OUT/"full_bulk.npz")
        names, real = a["levels"],a["mean"]
        truth = arc.OUT/"full_de.parquet"
    else:
        a=np.load(D/"comparators/official_observed.npz")
        names, real = a["groups"], a["means"]
        truth=Path("../../refresh/fast/test.parquet")
    pred = np.load(tag+"-means.npy")
    genes = a["genes"]
    target = np.load("both.npz")["targets"] if split=="Test" else names[:-1]
    np.testing.assert_array_equal(np.r_[target,[C]],names)
    np.testing.assert_array_equal(genes, np.load("reference.npz")["genes"])
    def obj(x):
        return ad.AnnData(x,obs=pd.DataFrame({KEY:names},index=names),var=pd.DataFrame(index=genes))
    pair = PerturbationAnndataPair(real=obj(real),pred=obj(pred),pert_col=KEY,control_pert=C)
    comp = initialize_de_comparison(pl.read_parquet(truth),pl.read_parquet(tag+"-pred.parquet"))
    result = pd.DataFrame(dict(des=de_overlap_metric(comp,None),mae=mae(pair),
                               pds=discrimination_score(pair,metric="l1")))
    if len(result)!=len(names)-1 or result.isna().any().any():
        raise ValueError("panel")
    result.to_csv(tag+"-metrics.tsv",sep="\t",index_label="target")
    print(result.mean())


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="evaluate":
        evaluate(sys.argv[2])
    else:
        score(sys.argv[1], "--matched" in sys.argv[2:])
