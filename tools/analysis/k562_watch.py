"""Incremental public GEO discovery, with date-stamped results. No automatic admission."""

import argparse
from pathlib import Path
from datetime import datetime, timezone
import time
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TERMS = [
    "SLAM-seq",
    "SLAMseq",
    "4sU",
    "Timelapse-seq",
    "RNA labeling",
    "RNA stability",
    "RNA half-life",
    "NASC-seq",
    "metabolic labeling",
    "RNA turnover",
    "RNA decay",
    "RNA dynamics",
    "new RNA",
    "newly synthesized RNA",
    "s4U",
    "4-thiouridine",
    "RNA kinetics",
    "RNA metabolic labelling",
    "nucleotide conversion",
]
QUERY = (
    "(K562 OR K-562) AND ("
    + " OR ".join('"' + q + '"' for q in TERMS)
    + ") AND gse[ETYP]"
)


def scan(work):
    folder = work / "discovery"
    folder.mkdir(exist_ok=True, parents=True)
    known = set(
        pd.read_table(
            Path(__file__).resolve().parents[2] / "docs/audit/k562-external-search.tsv"
        ).accession
    )
    for f in folder.glob("*/hits.tsv"):
        known.update(pd.read_table(f).accession)
    dest = folder / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest.mkdir()
    (dest / "query.txt").write_text(QUERY)
    api = requests.Session()
    api.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
            )
        ),
    )

    def get(method, **params):
        time.sleep(0.45)
        r = api.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/" + method + ".fcgi",
            params=dict(db="gds", retmode="json", **params),
            timeout=60,
        )
        r.raise_for_status()
        return r.json()

    s = get("esearch", term=QUERY, retmax=9999)["esearchresult"]
    ids = s["idlist"]
    if not ids or len(ids) != int(s["count"]):
        raise ValueError("incomplete search")
    rows = []
    for start in range(0, len(ids), 40):
        page = ids[start : start + 40]
        info = get("esummary", id=",".join(page))["result"]
        for k in page:
            v = info[k]
            a = v["accession"]
            rows.append(
                dict(
                    accession=a,
                    title=v["title"],
                    samples=v["n_samples"],
                    unseen=a not in known,
                    url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + a,
                )
            )
    hits = pd.DataFrame(rows)
    hits.to_csv(dest / "hits.tsv", index=False, sep="\t")
    print(dest, len(hits), hits.unseen.sum())
    print(
        hits.loc[hits.unseen, ["accession", "title"]].to_string(
            index=False, max_colwidth=80
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    scan(parser.parse_args().work)
