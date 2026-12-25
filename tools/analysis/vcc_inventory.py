"""Index disclosures without treating a mention as proof of training."""
import hashlib
import json
from pathlib import Path
import re
import pandas as pd

from .vcc_reports import URLS, panels

WORDS = {
    "Replogle": r"\breplogle\b",
    "Nadig": r"\bnadig\b",
    "Orion": r"x[- _]?atlas|\borion\b",
    "Adamson": r"adamson",
    "HipSci": r"hip[- ]?sci",
    "VIPerturb": r"viperturb",
    "CD4_context": r"\bCD4",
    "H1_context": r"\bh1\b|vcc[- ]?2025|2025 vcc",
    "K562_context": r"\bk[- ]?562\b",
    "KOLF": r"KOLF2",
    "LINCS": r"\blincs\b",
    "ENCODE": r"\bencode\b",
    "ESM": r"\besm[-_ ]?[123]?\b",
    "DepMap": r"depmap",
    "STRING": r"\bstring\b",
    "GO_KEGG": r"\bGO\b|KEGG|gene ontology",
}
WINNERS = {
    ("25_final", 1): "scFoundation_variant;protein_embeddings;public_perturbation_subset",
    ("25_final", 2): "ESM2;control;UMI",
    ("25_final", 3): "reference_pseudobulk;Wilcoxon",
    ("25_generalist", 1): "public;VCC25_training;internal_screens",
    ("26_test", 1): "Illumina;Nourreddine;Feng;Zhu",
    ("26_test", 2): "Replogle;Adamson;Nadig;Orion;HipSci;VIPerturb;IGVF;VCC25;ENCODE;LINCS;PerturbAtlas;KnockTF;ARCHS4",
    ("26_test", 3): "X-Atlas_Pisces;internal;external_screens;reference_CRISPRi",
}


def main(root):
    pins = json.loads((Path(__file__).resolve().parents[2] /
                       "docs/audit/vcc/sources.json").read_text())
    for f, url in URLS.items():
        if hashlib.sha256((root/f).read_bytes()).hexdigest() != pins[url]:
            raise ValueError("changed leaderboard")
    old = (root/"old.html").read_text()
    new = json.loads((root/"final.json").read_text())
    payload, = [json.loads(t)[1] for t in re.findall(
        r'self.__next_f.push\((\[1,.*?\])\)</script>', old, re.S) if "finalEntries" in t]
    data = json.loads(payload.split(":", 1)[1])[3]
    entries = {"25_final": data["finalEntries"], "25_generalist": data["generalistEntries"],
               "26_test": new["entries"]}
    out = []
    for panel, rows in panels(old, new):
        if panel not in entries:
            continue
        for rank, (r, item) in enumerate(zip(rows, entries[panel], strict=True), 1):
            if r.get("rank", rank) != rank:
                raise ValueError("changed order")
            desc = item["description"] or ""
            if desc.startswith("Imported from Generalist Leaderboard"):
                desc = ""
            tags = [k for k, v in WORDS.items() if re.search(v, desc, re.I)]
            out.append(dict(panel=panel, rank=rank, team=r["team"], model=r["model"],
                            description=bool(desc.strip()), mentions=";".join(tags),
                            organizer=WINNERS.get((panel, rank), ""),
                            entry=item["id"]))
    df = pd.DataFrame(out)
    df.to_csv("sources-by-entry.tsv", sep="\t", index=False)
    print(df.groupby("panel").description.agg(["size", "sum"]))
    print(df[df.organizer!=""][["team", "model"]])
    print(df.mentions.str.split(";").explode().value_counts())


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]))
