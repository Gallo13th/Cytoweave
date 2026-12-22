"""Independent raw count audit, sensitivity and reversible evidence snapshot."""

from pathlib import Path
from collections import Counter
from statistics import median
from math import log2
import csv, gzip, json
import numpy as np
from tools.analysis.p5 import ROOT, select, check, sha, audit, save, design, classify
from cytoweave.turnover_network import initial, update, revoke


def counts(file):
    all_rows, canonical = Counter(), Counter()
    with gzip.open(file, "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            k = row["GeneID"].split(".")[0]
            c = float(row["Count"])
            all_rows[k] += c
            if row["Canonical"].lower() == "true":
                canonical[k] += c
    return all_rows, canonical


def main():
    audit("outcomes.json")
    p, urls = select()
    check(
        Path("prediction.json").read_bytes()
        == (ROOT / "docs/audit/p5-prediction.json").read_bytes()
    )
    check(p["chosen"]["hours"] == 6 and p["order"] == ["null", "half", "full"])
    check(len(set(json.loads(Path("outcomes.json").read_text()).values())) == 4)
    with open("groups.csv") as f:
        groups = {r["gene"]: r["group"] for r in csv.DictReader(f)}
    observed = json.loads(Path("result.json").read_text())
    experiments = {}
    for r in (1, 2):
        before = counts(Path(urls[0, r]).name)
        after = counts(Path(urls[6, r]).name)
        for j, kind in enumerate(["all", "canonical"]):
            for threshold in (10, 30, 100):
                x = {"fast": [], "slow": [], "middle": []}
                for gene in groups.keys() & before[j].keys() & after[j].keys():
                    if before[j][gene] >= threshold:
                        x[groups[gene]].append(
                            log2((after[j][gene] + 0.5) / (before[j][gene] + 0.5))
                        )
                if j == 0 and threshold == 30:
                    check(
                        {k: len(v) for k, v in x.items()} == observed["coverage"][r - 1]
                    )
                check(min(map(len, x.values())) >= 100)
                experiments.setdefault(f"{kind}_{threshold}", []).append(
                    median(x["fast"]) - median(x["slow"])
                )
    np.testing.assert_allclose(
        observed["values"], experiments["all_30"], rtol=0, atol=1e-12
    )
    decision = classify(p["chosen"], experiments["all_30"])
    check(
        decision["direction"] == observed["direction"]
        and decision["points"] == observed["points"]
    )
    np.testing.assert_allclose(decision["posterior"], observed["posterior"], atol=1e-12)
    prior = initial()
    hashes = {
        k: sha(path)
        for k, path in [
            ("prediction", "prediction.json"),
            ("outcomes", "outcomes.json"),
            ("result", "result.json"),
            ("protocol", ROOT / "docs/audit/p5-protocol.md"),
        ]
    }
    after = update(prior, decision, hashes)
    check(revoke(after, prior, "test")["edges"] == prior["edges"])
    snapshot = dict(
        prior=prior,
        current=after,
        results=observed,
        files=json.loads(Path("outcomes.json").read_text()),
        sensitivity=experiments,
    )
    print(json.dumps(experiments))
    if Path("network.json").exists():
        check(json.loads(Path("network.json").read_text()) == snapshot)
    else:
        save("network.json", snapshot)


if __name__ == "__main__":
    main()
