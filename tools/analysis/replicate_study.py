"""Rebuild the two real examples and the frozen EGFR variance audit locally."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr

from cytoweave.replicate_risk import context_fit, context_moments, curve_fit, validation_noise

FILES = {
    "CO2.tsv": "b6188511e53fedfe97fc33db1b0f0ef3dc193e7743619c858d7bc3e96b427d5f",
    "hgnc.tsv": "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed",
    "NCBI2Reactome_All_Levels.txt": "272ca73c16eb285be1698e07c81912335a1d3804e125f789f5160dff150be243",
    "GSE96583_RAW.tar": "e5d41a3248a813f99d68fd5c9eb9773de7f46a83680a67f4a02d683b8955fe80",
    "GSE96583_batch2.genes.tsv.gz": "93aa4e9b530ef9d6411ca129b416324c5cc1cc5a01a1fa6ed4f4a845480ed3ca",
    "GSE96583_batch2.total.tsne.df.tsv.gz": "1d57e72e92ca8695250e88cc0f1c3fa8c0be1175d974f8b427c58f1274dc6c09",
}


def save(d, name, frame):
    frame.to_csv(d / (name + ".tsv"), sep="\t", index=False)
    return frame


def counts(d):
    genes = pd.read_table(d/"GSE96583_batch2.genes.tsv.gz", names=["id","label"], dtype=str)
    h = pd.read_table(d/"hgnc.tsv", dtype=str, usecols=["status","ensembl_gene_id","entrez_id","symbol"])
    h = h[h.status == "Approved"].dropna()
    h = h[~h.ensembl_gene_id.duplicated(False) & ~h.entrez_id.duplicated(False)]
    with (d/"NCBI2Reactome_All_Levels.txt").open() as f:
        ids = sorted({s.split("\t")[0] for s in f if "\tR-HSA-909733\t" in s and s.rstrip().endswith("Homo sapiens")})
    if genes.id.duplicated().any() or not ids:
        raise ValueError("ambiguous gene design")
    panel = pd.DataFrame({"entrez_id": ids}).merge(h,on="entrez_id",how="left").merge(
        genes.reset_index(), left_on="ensembl_gene_id", right_on="id", how="left")
    save(d, "mapping", panel)
    keep = panel.dropna(subset=["index"])
    meta = pd.read_table(d/"GSE96583_batch2.total.tsne.df.tsv.gz")
    cells = meta.loc[(meta.multiplets=="singlet") & meta.cell.notna()]
    size = cells.groupby(["ind","stim","cell"]).size().unstack(fill_value=0)
    types = size.columns[size.min(0)>=25].tolist()
    if len(size)!=16 or len(types)!=4:
        raise ValueError("unexpected sample coverage")
    save(d, "coverage", size.reset_index())
    rows = []
    with tarfile.open(d/"GSE96583_RAW.tar") as z:
        for gsm, suffix, condition in [("GSM2560248","2.1","ctrl"), ("GSM2560249","2.2","stim")]:
            batch = meta.loc[meta.stim==condition]
            with gzip.open(z.extractfile(gsm+"_barcodes.tsv.gz"), "rt") as stream:
                codes = stream.read().splitlines()
            labels = [s[:-1] if s.endswith("-11") else s for s in batch.index]
            if labels != codes or len(set(codes)) != len(codes):
                raise ValueError("barcode mismatch")
            with gzip.open(z.extractfile(gsm+"_"+suffix+".mtx.gz")) as stream:
                matrix = mmread(stream).tocsr()
            if (matrix.shape != (len(genes),len(batch)) or not np.isfinite(matrix.data).all()
                    or (matrix.data < 0).any() or (matrix.data % 1).any()):
                raise ValueError("unexpected count data")
            depth = np.asarray(matrix.sum(axis=0)).ravel()
            selected = matrix[keep["index"].astype(int).values,:].toarray().astype(int)
            raw = batch.copy()
            raw.insert(0, "barcode", codes)
            raw.insert(1, "depth", depth.astype(int))
            raw = pd.concat([raw.reset_index(drop=True),pd.DataFrame(selected.T,columns=keep.symbol)],axis=1)
            save(d,"cells_"+condition,raw)
            for (donor, ct), idx in batch.groupby(["ind","cell"]).indices.items():
                if ct not in types:
                    continue
                idx = idx[batch.iloc[idx].multiplets.values=="singlet"]
                total = int(depth[idx].sum())
                if total <= 0 or len(idx) != size.loc[(donor,condition),ct]:
                    raise ValueError("ambiguous aggregate")
                for g, count in zip(keep.symbol, selected[:,idx].sum(axis=1), strict=True):
                    rows.append((donor,ct,condition,g,len(idx),total,count))
    frame = pd.DataFrame(rows,columns=["donor","cell","condition","gene","n","depth","count"])
    save(d,"counts",frame)
    print("Mapped",len(keep),"of",len(ids),"Genes",len(genes),"Included cells",size[types].sum().sum())


def evaluate(d, name, frame, unit, models):
    groups = []
    for key, a in frame.groupby(unit):
        y = a.actual.to_numpy()
        for model in models:
            p = a[model].to_numpy()
            if not np.isfinite(p).all() or not np.isfinite(y).all():
                raise ValueError("invalid scoring data")
            rho = spearmanr(y,p).statistic if np.ptp(y) and np.ptp(p) else np.nan
            if name == "plants":
                hit = (np.sign(np.diff(y))==np.sign(np.diff(p))).mean()
            else:
                def labels(z):
                    return np.where(abs(z)<=.5,0,np.sign(z))
                hit = (labels(y)==labels(p)).mean()
            groups.append((key,model,np.mean((y-p)**2),np.mean(abs(y-p)),rho,hit))
    scores = pd.DataFrame(groups,columns=[unit,"model","mse","mae","rho","accuracy"])
    save(d,name+"_units",scores)
    avg = scores.groupby("model")[["mse","mae","rho","accuracy"]].mean()
    avg["rmse"] = np.sqrt(avg.pop("mse"))
    for metric in ("mse","rho","accuracy"):
        table = scores.pivot(index=unit,columns="model",values=metric)
        delta = table.sub(table[models[0]],axis=0) * (-1 if metric=="mse" else 1)
        avg["wins_"+metric] = (delta>1e-12).sum().where(delta.notna().all())
    save(d,name+"_scores",avg.reset_index())
    return avg


def pbmc(d):
    a = pd.read_table(d/"counts.tsv")
    a["response"] = np.log2(1+1e6*a["count"]/a.depth)
    table = a.pivot(index=["donor","cell","gene"],columns="condition",values="response").sort_index()
    y = table.stim-table.ctrl
    if not y.index.equals(pd.MultiIndex.from_product(y.index.levels)):
        raise ValueError("missing strata")
    x = y.to_numpy().reshape(*(len(level) for level in y.index.levels))
    frame = y.rename("actual").reset_index()
    preds = [context_fit(np.delete(x,i,axis=0)) for i in range(len(x))]
    for k in preds[0]:
        frame[k] = np.stack([p[k] for p in preds]).ravel()
    signal, noise = context_moments(x)
    save(d,"gene_moments",pd.DataFrame(dict(gene=y.index.levels[2], signal=signal, sampling=noise)))
    save(d,"pbmc",frame)
    return evaluate(d,"pbmc",frame,"donor",list(preds[0]))


def plants(d):
    a = pd.read_table(d/"CO2.tsv").sort_values(["Plant","conc"])
    rows = []
    all_y = a.pivot(index="Plant",columns="conc",values="uptake")
    for plant, b in a.groupby("Plant"):
        c, y = b.conc.to_numpy(), b.uptake.to_numpy()
        peers = a[(a.Type==b.Type.iloc[0]) & (a.Treatment==b.Treatment.iloc[0]) & (a.Plant!=plant)]
        m = peers.groupby("conc").uptake.mean().loc[c].to_numpy()
        if len(c)!=7 or len(peers)!=14:
            raise ValueError("incomplete curve")
        for i,t in enumerate(c):
            train = c!=t
            individual = curve_fit(c[train],y[train],t)
            shared = curve_fit(c[train],y[train],t,all_y.drop(index=plant).to_numpy())
            rows.append((plant,t,y[i],m[i],y[train].mean(),m[i]+(y[train]-m[train]).mean(),
                         np.interp(t,c[train],y[train]),*individual,*shared))
    models = ["peers","constant","offset","linear","saturation"]
    frame = pd.DataFrame(rows, columns=["plant","conc","actual",*models,"scale","norm","shared","shared_scale","shared_norm"])
    models.append("shared")
    save(d,"plants",frame)
    return evaluate(d,"plants",frame,"plant",models)


def diagnostics(d):
    from cytoweave.observation_audit import summarize
    import egfr_demo as demo
    e = d.parent/"egfr-demo"
    demo.verify(e)
    lock = json.loads((e/"forecast.json").read_text())
    report = json.loads((e/"results.json").read_text())
    if (demo.sha256(e/"forecast.json") != report["forecast_sha256"] or
            demo.sha256(e/"R2_panel.tsv") != report["extraction"]["R2"]["panel_hash"]):
        raise ValueError("EGFR input changed")
    sites = lock["graph"]["sites"]
    x = demo.panel(e,"R2",sites)
    from cytoweave.replicate_checks import lack_of_fit, paired_risk
    held = np.log2(x[:, :, 4:])
    stats = summarize(x[:,:,4:])
    checks = []
    noise = validation_noise(stats["covariance"])
    rows = []
    for model in ["persistence","graph","unpooled"]:
        residual = np.array(lock["predictions"][model])-stats["contrast"]
        loss = np.column_stack([(residual**2).mean(1),residual.var(1),np.diff(residual[:,-2:])[:,0]**2])
        pred = np.asarray(lock["predictions"][model])
        delta = held[:, -1]-held[:, -2]
        observed, estimated, signed = paired_risk(delta[:, 0], delta[:, 1], pred[:, -1]-pred[:, -2])
        np.testing.assert_allclose(observed, loss[:, 2], atol=1e-12)
        for i, site in enumerate(sites):
            # Relative forecasts permit one unknown log-intensity offset.
            check = lack_of_fit(held[i], np.r_[0., pred[i]], fit_offset=True)
            # Swapping the two 5-minute labels leaves the measured mean unchanged.
            alternate = held[i, -1]-held[i, -2, ::-1]
            other = np.prod(alternate-(pred[i, -1]-pred[i, -2]))
            np.testing.assert_allclose((signed[i]+other)/2, observed[i]-noise[i, 2], atol=1e-12)
            checks.append(dict(site=site, model=model, increment_loss=observed[i],
                               paired_noise=estimated[i], paired_signed=signed[i],
                               swapped_signed=other, symmetric_signed=(signed[i]+other)/2,
                               **check._asdict()))
        for (i,j),value in np.ndenumerate(loss):
            rows.append((sites[i],model,["raw","shape","increment"][j],value,noise[i,j],value-noise[i,j]))
    save(d, "egfr_checks", pd.DataFrame(checks))
    a = save(d,"egfr_noise",pd.DataFrame(rows,columns=["site","model","metric","observed","noise","corrected"]))
    print(a.groupby(["metric","model"])[["observed","noise","corrected"]].mean().round(4))
    b = pd.read_table(d/"pbmc.tsv")
    print("Donor variance",b.groupby(["cell","gene"]).actual.var().mean())
    print("Classes",np.unique(np.where(abs(b.actual)<=.5,0,np.sign(b.actual)),return_counts=True))
    metrics = []
    for name,df,unit,base,models in [
        ("PBMC",b,"donor","pooled",["typed","shrink"]),
        ("CO2",pd.read_table(d/"plants.tsv"),"plant","peers",["offset","linear","saturation","shared"])]:
        if name == "PBMC":
            groups = df.groupby("cell")
        else:
            groups = df.groupby(np.where(df.conc.isin([95,1000]),"endpoints","interior"))
        for group,subset in groups:
            for model in models:
                mse = subset[[base,model]].sub(subset.actual,axis=0).pow(2).groupby(subset[unit]).mean()
                rms = np.sqrt(mse.mean())
                metrics.append((group,model,rms[base],rms[model],1-rms[model]/rms[base],
                                (mse[model]<mse[base]-1e-12).sum(),len(mse)))
    save(d,"strata",pd.DataFrame(metrics,columns=["group","model","baseline","rmse","gain","wins","units"]))


def run(d):
    for name, digest in FILES.items():
        if hashlib.sha256((d/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    counts(d)
    print(pbmc(d).round(4).to_string())
    print(plants(d).round(4).to_string())
    diagnostics(d)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
