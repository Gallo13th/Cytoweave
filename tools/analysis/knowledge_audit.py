"""Build a local annotation index and audit the frozen IFN predictions."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cytoweave.knowledge_graph import ontology, annotation, kgml

ROOT = Path(__file__).resolve().parents[2]
D = ROOT/"local-data/knowledge"
K = D/"kegg"


def save(name, rows):
    pd.DataFrame(rows).to_csv(D/(name+".tsv"), sep="\t", index=False)


def crosswalk():
    path = ROOT/"local-data/replicate-study/hgnc.tsv"
    h = pd.read_table(path, dtype=str, usecols=["status","symbol","entrez_id","uniprot_ids","ensembl_gene_id"])
    h = h[h.status=="Approved"].dropna(subset=["ensembl_gene_id"])
    h = h[~h.ensembl_gene_id.duplicated(False)]
    def unique(key):
        frame = h.dropna(subset=[key]).copy()
        frame[key] = frame[key].str.split("|", regex=False)
        frame = frame.explode(key)
        frame = frame[~frame[key].duplicated(False)]
        return dict(zip(frame[key], frame.ensembl_gene_id))
    return unique("uniprot_ids"), unique("entrez_id")


def go_index(proteins):
    terms, aliases, ancestors = ontology((D/"go-basic.obo").read_text())
    direct = defaultdict(set)
    stats = Counter()
    with gzip.open(D/"goa_human.gaf.gz", "rt") as stream:
        for line in stream:
            if line.startswith("!"):
                continue
            item = annotation(line, aliases)
            if isinstance(item, str):
                stats[item] += 1
                continue
            term, db, key, relation, evidence = item
            if db != "UniProtKB" or key not in proteins:
                stats["unmapped_product"] += 1
                continue
            stats["mapped"] += 1
            direct[term].add(proteins[key])
    members = defaultdict(set)
    for term in terms:
        for ancestor in ancestors[term] | {term}:
            members[ancestor].update(direct[term])
    save("go_terms", [dict(term=t, name=v["name"], namespace=v["namespace"],
                           direct=len(direct[t]), propagated=len(members[t])) for t,v in terms.items()])
    save("go_edges", [dict(child=t, relation=k, parent=aliases[p])
                      for t,v in terms.items() for k,p in v["edges"]])
    with gzip.open(D/"go_members.tsv.gz", "wt") as out:
        out.write("term\tid\tdirect\n")
        for t in sorted(members):
            for g in sorted(members[t]):
                out.write(f"{t}\t{g}\t{int(g in direct[t])}\n")
    print("GO", len(terms), stats, flush=True)
    (D/"go_stats.json").write_text(json.dumps(stats, indent=2))
    return members


def pathways(entrez):
    ids = dict(csv.reader((K/"list_pathway_hsa").read_text().splitlines(), delimiter="\t"))
    raw = defaultdict(set)
    for gene, path in csv.reader((K/"link_pathway_hsa").read_text().splitlines(), delimiter="\t"):
        raw[path.removeprefix("path:")].add(gene.removeprefix("hsa:"))
    if set(raw) != set(ids):
        raise ValueError("incomplete KEGG membership")
    members = {p:{entrez[x] for x in genes if x in entrez} for p,genes in raw.items()}
    rows = []
    graphs = {}
    for p in ids:
        row = dict(path=p, members=len(raw[p]), mapped=len(members[p]), status="missing")
        file = K/("get_"+p+"_kgml")
        if file.exists():
            try:
                graph = kgml(file.read_bytes())
                if graph["pathway"]["name"] != "path:"+p:
                    raise ValueError("wrong pathway")
                graphs[p] = graph
                genes = {g[4:] for v in graph["entries"].values() for g in v["name"].split() if g.startswith("hsa:")}
                row.update(status="ok", entries=len(graph["entries"]), relations=len(graph["relations"]),
                           reactions=len(graph["reactions"]), graph_only=len(genes-raw[p]),
                           links_only=len(raw[p]-genes))
            except (ValueError, KeyError) as exc:
                row["status"] = str(exc)
        rows.append(row)
    save("maps", rows)
    save("path_members", [dict(path=p, id=g) for p in sorted(members) for g in sorted(members[p])])
    with gzip.open(D/"graphs.json.gz", "wt") as out:
        json.dump(graphs, out)
    print("Maps",len(graphs),len(ids),Counter(r["status"] for r in rows))
    return members, len(graphs)==len(ids)


def study(groups):
    screen = D.parent/"study-screen"
    genes = pd.read_table(screen/"pathway.tsv").query("common==1").set_index("id").symbol
    shared = set(pd.read_table(screen/"common.tsv").id)
    frame = pd.read_table(D.parent/"ifn-transfer/cases.tsv").query("depth=='common'")
    if len(frame)!=670 or set(frame.gene)!=set(genes):
        raise ValueError("unexpected study panel")
    rows, matches = [], []
    for key in ["GO:0034340","GO:0071357","hsa04630","hsa04060","hsa04010","hsa04151"]:
        ids = groups[key]
        names = sorted(genes.loc[genes.index.isin(ids)])
        matches.extend(dict(group=key,gene=g) for g in names)
        for cell in ["B","CD14"]:
            x = frame[(frame.cell==cell)&frame.gene.isin(names)]
            row = dict(group=key, cell=cell, mapped=len(ids), measured=len(ids & shared), scored=len(names))
            if names:
                loss = x[["pooled","typed","shrink","zero"]].sub(x.actual,axis=0)**2
                gains = (loss.pooled-loss.typed).groupby(x.donor).mean()
                row.update(np.sqrt(loss.mean()).to_dict(), gain=gains.mean(), wins=int(sum(gains>0)))
            rows.append(row)
    save("scores", rows)
    save("overlap", matches)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    proteins, entrez = crosswalk()
    go = go_index(proteins)
    maps, complete = pathways(entrez)
    study({**go, **maps})
    if not complete:
        sys.exit("incomplete map snapshot")
    paths = [D/"go-basic.obo", D/"goa_human.gaf.gz", D.parent/"replicate-study/hgnc.tsv",
             D.parent/"ifn-transfer/cases.tsv", D.parent/"study-screen/common.tsv",
             D.parent/"study-screen/pathway.tsv", K/"info_pathway", K/"list_pathway_hsa",
             K/"link_pathway_hsa", *sorted(K.glob("get_*_kgml"))]
    manifest = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (D/"snapshot.json").write_text(json.dumps(manifest, indent=2))
