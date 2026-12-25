"""Validate mean forecasts against public anchors. Keep all Test labels out of selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import false_discovery_control
from scipy.spatial.distance import cdist
from .h1_test import D, C, arc, raw, KEY
from .h1_detect_check import validation_weights
from .h1_detect_fit import observed
from .h1_update import components
from .h1_bounds import sets
from cytoweave.mae_gate import select

CAP = .029345
ROOT = Path(__file__).resolve().parents[2]


def forecast(split):
    ref = np.load("reference.npz")
    genes = ref["genes"]
    ctrl = ref["names"] == C
    names = ref["names"][~ctrl]
    targets = np.array(sorted(pd.read_csv(raw / f"pert_counts_{split}.csv")[KEY]))
    if set(names) & set(targets):
        raise ValueError("overlapping targets")
    b = ref["mean"][ctrl][0]
    y = ref["mean"][~ctrl]-b
    ann = arc.memberships()
    _, _, train, axis, source = observed("Training")
    np.testing.assert_array_equal(axis, genes)
    np.testing.assert_array_equal(source, names)
    avg, diff = components(targets, dict(zip(names, train)), ann)
    h = validation_weights(genes, targets) if split == "Validation" else np.load("both.npz")["log_weight"]
    if split == "Test":
        np.testing.assert_array_equal(np.load("both.npz")["targets"], targets)
    # Remove pathway component from previous transfer before mapping to the log-cell scale.
    ext = (h-avg-diff) * np.minimum(b, .9)
    direct = np.equal.outer(targets, genes)
    ext[direct] = 0
    y[np.equal.outer(names,genes)] = 0
    med = np.median(y, axis=0)
    centered = y-y.mean(0)
    def sim(t):
        a = ann.get(t,set())
        return [len(a & ann.get(s,set()))/max(1,len(a | ann.get(s,set()))) for s in names]
    k = np.array([sim(t) for t in names])
    c = np.array([sim(t) for t in targets])
    path = c @ np.linalg.solve(k + .2*np.eye(len(k)), centered)
    # Gene similarities estimated only across the 150 Training interventions.
    loc = pd.Index(genes)
    z = centered[:,loc.get_indexer(np.r_[names,targets])].T
    z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
    zs, zt = z[:len(names)], z[len(names):]
    co = (zt @ zs.T)**4
    co = co @ np.linalg.solve((zs @ zs.T)**4+.25*np.eye(len(k)), centered)
    for a in [0, .5, 1, 1.5]:
        for r in [0, .5, 1, 2]:
            for t in [0, .5, 1]:
                for e in [0, .5, 1, 1.5]:
                    pred = np.maximum(0, b+a*med+r*path+t*co+e*ext)
                    pred[direct] = np.broadcast_to(.1*b, pred.shape)[direct]
                    yield f"{a}_{r}_{t}_{e}", targets, genes, b, pred


def validate():
    real = np.load(arc.OUT/"full_bulk.npz")
    truth = sets(pd.read_parquet(arc.OUT/"full_de.parquet"))
    bank = np.load("bank.npy",mmap_mode="r")
    sigma = bank.std(0,dtype=float)
    rows = []
    public = pd.read_table(ROOT/"docs/audit/vcc/25_validation.tsv")
    for name, targets, genes, b, pred in forecast("Validation"):
        if not rows:
            np.testing.assert_array_equal(real["genes"],genes)
            np.testing.assert_array_equal(real["levels"], np.r_[targets,[C]])
            act = real["mean"][:-1]
            effects = act-real["mean"][-1]
            mask = np.equal.outer(targets,genes)
            true = np.array([pd.Index(genes).isin(truth[t]) for t in targets])
        delta = pred-b
        dist = cdist(delta,effects,"cityblock")
        col = np.argmax(mask,axis=1)
        dist -= np.abs(delta[np.arange(len(col)),col,None]-effects[:,col].T)
        h = (dist.argsort(axis=1)==np.arange(len(col))[:,None]).argmax(axis=1)
        mae = float(np.abs(pred-act).mean())
        # Fast screen only. Full DE is recomputed on actual generated cells.
        z = abs(delta)*np.sqrt(960)/np.maximum(sigma,.01)
        passed = false_discovery_control(2*ndtr(-z),axis=1)<.05
        keep = np.minimum(passed.sum(1),true.sum(1))
        order = np.argsort(-np.where(passed,z,0),axis=1)
        hits = np.take_along_axis(true,order,axis=1) & (np.arange(len(genes))<keep[:,None])
        des = float(np.mean(hits.sum(1)/true.sum(1)))
        rows.append(dict(name=name,des=des,mae=mae,pds=float(1-h.mean()/len(col))))
    df = pd.DataFrame(rows)
    df.to_csv("screen.tsv",sep="\t",index=False)
    print(df.nsmallest(3,"mae"),df[df.mae<=CAP].nlargest(5,"pds"))
    print(select(rows,CAP,float(public.des.median()),float(public.pds.median())))


if __name__=="__main__":
    validate()
