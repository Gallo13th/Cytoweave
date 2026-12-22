"""Audit public human K-562 evidence. Data never imply a specimen-level join."""

import argparse
import gzip
import zipfile
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from cytoweave.evidence import families, publication_status

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local-data/k562-evidence"
RAW = OUT / "raw"
PINS = ROOT / "docs/math/k562-sources.tsv"
A, B = "37849233", "38503286"


def verify(fetch=False, academic=False):
    pins = pd.read_table(PINS, dtype={"study": str})
    if pins.file.duplicated().any():
        raise ValueError("duplicate file key")
    RAW.mkdir(parents=True, exist_ok=True)
    for r in pins.itertuples():
        path = RAW / r.file
        tmp = path.with_suffix(path.suffix + ".partial")
        if not path.exists() and fetch:
            if r.url.startswith("local-data/"):
                shutil.copyfile(ROOT / r.url, tmp)
            else:
                if r.study == "KEGG" and not academic:
                    raise ValueError("KEGG REST requires academic use")
                import requests

                with (
                    requests.get(r.url, stream=True, timeout=120) as response,
                    tmp.open("wb") as f,
                ):
                    response.raise_for_status()
                    for chunk in response.iter_content(2**20):
                        f.write(chunk)
        source = tmp if not path.exists() and fetch else path
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != r.sha256 or source.stat().st_size != r.bytes:
            raise ValueError(
                f"quarantine changed source {source}, review before repinning"
            )
        if source == tmp:
            tmp.replace(path)
    groups = families(
        [dict(id=r.file, study=r.study, sha256=r.sha256) for r in pins.itertuples()]
    )
    pins["family"] = pins.file.map(groups)
    return pins


def literature(pins):
    out = []
    for r in pins.query("role=='literature'").itertuples():
        record = json.loads((RAW / r.file).read_text())["resultList"]["result"]
        if len(record) != 1 or record[0]["id"] != r.study:
            raise ValueError(r.file)
        a = record[0]
        notices = a.get("commentCorrectionList", {}).get("commentCorrection", [])
        out.append(
            dict(
                pmid=r.study,
                title=a["title"],
                doi=a.get("doi"),
                year=a["pubYear"],
                status=publication_status(a),
                links=" | ".join(
                    q["type"] + " " + str(q.get("id", "")) for q in notices
                ),
            )
        )
    return pd.DataFrame(out)


def unique_axis(d, key):
    dup = d[key].duplicated(keep=False) | d[key].isna()
    return d.loc[~dup].set_index(key), d.loc[dup].copy()


def geo():
    rows = []
    for n, pmid, ids in [
        (180565, A, [5464838, 5464839, 5464848, 5464849]),
        (224662, B, [7029290, 7029291, 7029294, 7029295]),
    ]:
        txt = (RAW / f"GSE{n}.soft").read_text()
        if f"!Series_pubmed_id = {pmid}\n" not in txt:
            raise ValueError(n)
        for i, num in enumerate(ids):
            gsm = "GSM" + str(num)
            sample = txt.split("^SAMPLE = " + gsm + "\n")[1].split("^SAMPLE")[0]

            def fields(k):
                return " | ".join(
                    re.findall("^!Sample_" + k + " = (.*)$", sample, re.M)
                )

            c = fields("characteristics_ch1")
            if (
                fields("taxid_ch1") != "9606"
                or "K562" not in fields("source_name_ch1")
                or ("empty vector" if pmid == A else "genotype: WT") not in c
            ):
                raise ValueError(gsm)
            title = fields("title")
            layer = "RNA" if i < 2 else "RPF"
            if not title.startswith(
                {"RNA": "RNA", "RPF": "RPF" if pmid == A else "CytoRP"}[layer]
            ) or not title.endswith(str(i % 2 + 1)):
                raise ValueError("sample assignment")
            rows.append(
                dict(
                    pmid=pmid,
                    series=f"GSE{n}",
                    gsm=gsm,
                    title=title,
                    layer=layer,
                    replicate=i % 2 + 1,
                    condition=c,
                    description=fields("description"),
                )
            )
    return pd.DataFrame(rows)


def molecular(samples):
    cols = {}
    qc = []
    excluded = []
    for r in samples.itertuples():
        tag = ("A" if r.pmid == A else "B") + "_" + r.layer + str(r.replicate)
        if r.pmid == A:
            (path,) = RAW.glob(r.gsm + "_*.gz")
            d = pd.read_table(path)
            key, field = "gene", "count"
        else:
            (path,) = RAW.glob(
                "GSE224662*" + ("RNAseq" if r.layer == "RNA" else "cytoRPF") + "*.gz"
            )
            d = pd.read_table(path)
            key, field = "GeneID", "WT_" + str(r.replicate)
        valid, bad = unique_axis(d, key)
        if len(bad):
            excluded.append(
                bad[[key, "GeneName", field]]
                .rename(columns={field: "value"})
                .assign(sample=tag)
            )
        if not np.isfinite(d[field]).all() or (d[field] < 0).any():
            raise ValueError(path)
        cols[tag] = valid[field]
        qc.append(
            dict(
                sample=tag,
                gsm=r.gsm,
                file=path.name,
                field=field,
                rows=len(d),
                excluded=len(bad),
                retained=len(valid),
                zero=int((valid[field] == 0).sum()),
                total=d[field].sum(),
                unit="counts" if r.pmid == A else "reported TPM",
                flag=(
                    "check_scale"
                    if r.pmid == B and abs(d[field].sum() / 1e6 - 1) > 0.02
                    else "no_scale_flag"
                ),
            )
        )
    return pd.DataFrame(cols), pd.DataFrame(qc), pd.concat(excluded, ignore_index=True)


def protein_metabolites():
    model = pd.read_csv(RAW / "models.csv", dtype=str)
    row = model[model.model_id == "SIDM00791"]
    if len(row) != 1:
        raise ValueError("ambiguous identity")
    meta = row.iloc[0]
    if (meta.RRID, meta.BROAD_ID, meta.species, meta.model_name) != (
        "CVCL_0004",
        "ACH-000551",
        "Homo sapiens",
        "K-562",
    ):
        raise ValueError("model mismatch")
    chunks = pd.read_csv(RAW / "proteomics.csv.gz", chunksize=160000)
    prot = pd.concat(x.loc[x.model_id == meta.model_id] for x in chunks)
    if (
        not (prot.model_name == meta.model_name).all()
        or not np.isfinite(prot.protein_intensity).all()
    ):
        raise ValueError("proteome")
    full = pd.read_csv(RAW / "metabolites.csv")
    m = full.loc[full.DepMap_ID == meta.BROAD_ID].set_index("CCLE_ID")
    if len(m) != 1 or m.index[0] != meta.CCLE_ID:
        raise ValueError("metabolome")
    values = (
        m.drop(columns="DepMap_ID")
        .iloc[0]
        .rename("value")
        .rename_axis("metabolite")
        .reset_index()
    )
    values["unit"] = "CCLE processed signal"
    return (
        prot,
        values,
        row[["model_id", "model_name", "RRID", "BROAD_ID", "CCLE_ID", "species"]],
    )


def nmr():
    doc = ET.parse(RAW / "PMC2661771.xml")

    def content(c):
        return " ".join("".join(c.itertext()).split())

    rows = []
    for tab in doc.iter("table-wrap"):
        table = tab.get("id")
        if table not in ["tbl1a", "tbl1b"]:
            continue
        header, *body = [[content(c) for c in tr] for tr in tab.iter("tr")]
        for line in body:
            for label, value in zip(header[1:], line[1:], strict=True):
                mean, sd = (
                    (None, None)
                    if value == "ND"
                    else map(float, value.replace("*", "").strip().split("±"))
                )
                n = (
                    3
                    if table == "tbl1a" and ("2 weeks" in label or "4 weeks" in label)
                    else 5
                )
                rows.append(
                    dict(
                        table_id=table,
                        compartment="extract" if table == "tbl1a" else "medium",
                        feature=line[0],
                        condition=label,
                        reported=value,
                        mean=mean,
                        sd=sd,
                        n=n,
                        caption=content(tab.find("caption")),
                        status="censored" if value == "ND" else "summary",
                    )
                )
    return pd.DataFrame(rows)


def annotations():
    h = pd.read_table(RAW / "hgnc.tsv", dtype=str)
    h = h[h.status == "Approved"][
        ["symbol", "ensembl_gene_id", "entrez_id", "uniprot_ids"]
    ].dropna(subset=["ensembl_gene_id"])
    h = h[~h.ensembl_gene_id.duplicated(False) & ~h.symbol.duplicated(False)].rename(
        columns={"ensembl_gene_id": "gene"}
    )
    kg = ET.parse(RAW / "hsa00010.xml")
    members = []
    for el in kg.iter("entry"):
        if el.get("type") != "gene":
            continue
        for key in el.get("name").split():
            members.append(
                dict(
                    entry=el.get("id"),
                    entrez_id=key.removeprefix("hsa:"),
                    reaction=el.get("reaction", ""),
                )
            )
    members = pd.DataFrame(members).merge(h, on="entrez_id", how="left")
    edges = []
    for r in kg.iter("reaction"):
        sides = [
            "+".join(q.get("name") for q in r.findall(k))
            for k in ("substrate", "product")
        ]
        edges.append(
            dict(
                entry=r.get("id"),
                reaction=r.get("name"),
                direction=r.get("type"),
                substrates=sides[0],
                products=sides[1],
            )
        )
    (eq,) = [
        l[12:].strip()
        for l in (RAW / "R00703.txt").read_text().splitlines()
        if l.startswith("EQUATION")
    ]
    if eq != "C00186 + C00003 <=> C00022 + C00004 + C00080":
        raise ValueError("reaction drift")
    edges = pd.DataFrame(edges)
    edges.loc[edges.reaction == "rn:R00703", "complete_equation"] = eq
    return h, members, edges


def align(expr, prot, h, members):
    ids = h.dropna(subset=["uniprot_ids"]).copy()
    ids["uniprot_id"] = ids.uniprot_ids.str.split("|", regex=False)
    ids = ids.explode("uniprot_id")
    ids = ids[~ids.uniprot_id.duplicated(False)]
    p = prot.merge(
        ids[["uniprot_id", "symbol", "gene"]], on=["uniprot_id", "symbol"], how="left"
    )
    p["usable"] = p.gene.notna() & ~p.gene.duplicated(False)
    j = h.set_index("gene")[["symbol"]].join(expr, how="outer")
    j = j.join(p[p.usable].set_index("gene")[["protein_intensity"]])
    j["glycolysis"] = j.index.isin(members.gene.dropna())
    for key in ["A_RNA", "A_RPF", "B_RNA", "B_RPF"]:
        j[key] = j[[key + "1", key + "2"]].mean(axis=1, skipna=False)
    return (
        j.dropna(subset=[*expr.columns, "protein_intensity"], how="all").reset_index(
            names="gene"
        ),
        p,
    )


def agreement(j):
    out = []

    def compare(panel, label, x, y):
        v = pd.DataFrame({"x": x, "y": y}).dropna()
        out.append(
            dict(
                panel=panel,
                comparison=label,
                n=len(v),
                rho=v.x.corr(v.y, method="spearman"),
            )
        )

    keys = ["A_RNA", "A_RPF", "B_RNA", "B_RPF"]
    for key in keys:
        compare("within", key, j[key + "1"], j[key + "2"])
    masks = {
        "available": j[keys].notna().all(axis=1),
        "positive": (j[keys] > 0).all(axis=1),
        "all_reps_positive": (j[[k + str(i) for k in keys for i in (1, 2)]] > 0).all(
            axis=1
        ),
    }
    masks["strict"] = masks["all_reps_positive"] & (j.A_RNA >= 50) & (j.A_RPF >= 20)
    masks["glycolysis"] = masks["positive"] & j.glycolysis
    for panel, m in masks.items():
        d = j[m]
        compare(panel, "RNA", d.A_RNA, d.B_RNA)
        compare(panel, "RPF", d.A_RPF, d.B_RPF)
        if panel != "available":
            compare(panel, "RPF/RNA", d.A_RPF / d.A_RNA, d.B_RPF / d.B_RNA)
    return pd.DataFrame(out)


def sensitivity(j):
    """Post hoc composition check. These draws are not independent studies."""
    from scipy.stats import rankdata

    d = j[(j[["A_RNA", "A_RPF", "B_RNA", "B_RPF"]] > 0).all(axis=1)].reset_index(
        drop=True
    )
    x = (d.A_RPF / d.A_RNA).to_numpy()
    y = (d.B_RPF / d.B_RNA).to_numpy()

    def corr(ids):
        a = rankdata(x[ids], axis=1)
        b = rankdata(y[ids], axis=1)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    bins = pd.qcut(d.A_RNA, 5, labels=False) * 5 + pd.qcut(d.B_RNA, 5, labels=False)
    rng = np.random.default_rng(42)
    out = []
    for label, mask in [
        ("positive", d.glycolysis),
        ("abundant", d.glycolysis & (d.A_RNA >= 50) & (d.A_RPF >= 20)),
    ]:
        ids = d.index[mask].to_numpy()
        leave = corr(np.stack([ids[ids != i] for i in ids]))
        samples = []
        for group, n in bins[mask].value_counts().items():
            pool = d.index[(bins == group) & ~d.glycolysis].to_numpy()
            samples.append(
                np.stack([rng.choice(pool, n, replace=False) for _ in range(2000)])
            )
        ref = corr(np.concatenate(samples, axis=1))
        out.append(
            dict(
                panel=label,
                n=len(ids),
                rho=corr(ids[None, :]).item(),
                loo_min=leave.min(),
                loo_max=leave.max(),
                matched_low=np.quantile(ref, 0.025),
                matched_median=np.median(ref),
                matched_high=np.quantile(ref, 0.975),
            )
        )
    return pd.DataFrame(out)


def release_check():
    with (
        zipfile.ZipFile(RAW / "Proteomics_20250211.zip") as z,
        z.open("proteomics_all_20250211.csv") as stream,
        gzip.open(RAW / "proteomics.csv.gz") as other,
    ):
        a, b = [hashlib.file_digest(f, "sha256").hexdigest() for f in (stream, other)]
    if a != b:
        raise ValueError("DIA versions differ, inspect before pooling")
    return pd.DataFrame(
        [
            dict(
                release="20250211",
                latest_payload=b,
                dated_payload=a,
                independent_tables=1,
            )
        ]
    )


def equations(edges, pins):
    out = []
    for f in pins.query("role=='reaction'").file:
        for chunk in (RAW / f).read_text().split("///"):
            if not chunk.strip():
                continue
            rid = re.search(r"^ENTRY\s+(R\d+)", chunk, re.M)[1]
            eq = re.search(r"^EQUATION +(.+)$", chunk, re.M)[1]
            out.append(dict(id=rid, equation=eq, source=f))
    reactions = pd.DataFrame(out).set_index("id", verify_integrity=True)
    refs = []
    for e in edges.itertuples():
        visible = set(re.findall(r"C\d{5}", e.substrates + " " + e.products))
        for rid in re.findall(r"R\d{5}", e.reaction):
            eq = reactions.loc[rid, "equation"]
            full = set(re.findall(r"C\d{5}", eq))
            refs.append(
                dict(
                    entry=e.entry,
                    reaction=rid,
                    equation=eq,
                    absent_in_drawing=" ".join(sorted(full - visible)),
                    drawing_only=" ".join(sorted(visible - full)),
                )
            )
    if {x["reaction"] for x in refs} != set(reactions.index):
        raise ValueError("incomplete reaction crosswalk")
    return pd.DataFrame(refs)


def protein_holdout(j):
    # Exploratory transfer of a measurement proxy, not a biochemical parameter.
    keys = ["A_RNA", "A_RPF", "B_RNA", "B_RPF"]
    v = j[(j[keys] > 0).all(axis=1) & j.protein_intensity.notna()].copy()
    train = ~v.glycolysis
    if not train.any() or train.all():
        raise ValueError("invalid target split")
    y = v.loc[train, "protein_intensity"].to_numpy()
    q = v.loc[~train, ["gene", "symbol", "protein_intensity"]].copy()
    q["mean"] = y.mean()
    for study in ("A", "B"):
        for layer in ("RNA", "RPF", "both"):
            cols = [
                study + "_" + s
                for s in (["RNA", "RPF"] if layer == "both" else [layer])
            ]
            X = np.column_stack((np.ones(len(v)), np.log(v[cols])))
            coef = np.linalg.lstsq(X[train], y, rcond=None)[0]
            q[study + "_" + layer] = X[~train] @ coef
    scores = []
    for k in q.columns[3:]:
        err = q[k] - q.protein_intensity
        scores.append(
            dict(
                model=k,
                n_train=len(y),
                n_test=len(q),
                rmse=np.sqrt((err**2).mean()),
                mae=err.abs().mean(),
                wins=int((err.abs() < (q["mean"] - q.protein_intensity).abs()).sum()),
            )
        )
    return q, pd.DataFrame(scores)


def screen(pins, papers):
    """Exclude nonquantitative records, block flagged or unlinked studies."""
    tags = papers.set_index("pmid", verify_integrity=True).status
    numeric = pins.role.isin(["RNA", "RPF", "DIA", "LCMS", "NMR"])
    linked = pins.study.map(tags).fillna("unknown")
    mask = numeric & linked.eq("no_flag_found")
    # A flagged upstream numeric file blocks all derivatives, including aliases.
    blocked = set(pins.loc[numeric & ~mask, "family"])
    if blocked:
        raise ValueError(f"unreviewed numerical source families: {sorted(blocked)}")
    return pins.assign(
        admission=np.select(
            [
                pins.family.isin(blocked) | linked.eq("hold"),
                linked.eq("review"),
                mask,
                pins.role.eq("literature"),
                pins.role.eq("DIA_archive"),
                pins.study.eq("KEGG"),
            ],
            [
                "hold",
                "review",
                "descriptive",
                "metadata_only",
                "duplicate_check_only",
                "structure_only",
            ],
            default="identity_or_metadata",
        )
    )


def main(fetch=False, academic=False):
    pins = verify(fetch, academic)
    papers = literature(pins)
    pins = screen(pins, papers)
    papers["use"] = papers.pmid.map(
        pins[pins.role == "literature"].set_index("study").admission
    )
    papers.loc[
        papers.pmid.isin(pins.loc[pins.admission == "descriptive", "study"]), "use"
    ] = "linked_data"
    samples = geo()
    expr, qc, bad = molecular(samples)
    protein, metabolites, model = protein_metabolites()
    h, members, reactions = annotations()
    joined, p = align(expr, protein, h, members)
    cases, holdout = protein_holdout(joined)
    ldh = members[members.reaction.str.contains("R00703")].merge(
        joined, on=["gene", "symbol"], how="left"
    )
    tables = dict(
        ldh=ldh,
        releases=release_check(),
        equations=equations(reactions, pins),
        cases=cases,
        holdout=holdout,
        sources=pins,
        papers=papers,
        samples=samples,
        identity=model,
        qc=qc,
        excluded=bad,
        genes=joined,
        proteins=p,
        metabolites=metabolites,
        nmr=nmr(),
        members=members,
        reactions=reactions,
        agreement=agreement(joined),
        sensitivity=sensitivity(joined),
    )
    tmp = OUT / "audit.tmp"
    db = sqlite3.connect(tmp)
    try:
        for name, x in tables.items():
            x.to_sql(name, db, index=False, if_exists="replace")
            x.to_csv(OUT / (name + ".tsv"), sep="\t", index=False)
        print({k: len(x) for k, x in tables.items()})
        print(tables["agreement"].round(3).to_string(index=False))
    finally:
        db.close()
    tmp.replace(OUT / "audit.sqlite")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--academic-use", action="store_true")
    args = parser.parse_args()
    main(args.fetch, args.academic_use)
