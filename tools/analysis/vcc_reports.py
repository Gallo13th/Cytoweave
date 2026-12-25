"""Extract public VCC scores, audit exact domains, and orient within-panel percentiles."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

import pandas as pd

from cytoweave.score_guard import audit

URLS = {
    "old.html": "https://virtualcellchallenge.org/2025",
    "final.json": "https://virtualcellchallenge.org/api/leaderboard?get_final=true",
}
RAW26 = ["pds_cosine", "expr_mse_unbiased_capped_norm", "de_wilcoxon_lfc_nmae",
         "de_wilcoxon_direction_fidelity_yield_raw", "de_wilcoxon_direction_reach_raw",
         "de_wilcoxon_sig_jaccard"]
KEYS = ["pds", "mse", "nmae", "fid", "reach", "jac"]
OLD = {"deScore": "des", "pertScore": "pds", "maeScore": "mae",
       "deSpearmanSig": "rho_count", "deSpearmanLfcSig": "rho_lfc",
       "prAuc": "auprc", "pearsonDelta": "pearson"}
DOMAINS = {
    "des": (0, 1), "pds": (0, 1), "mae": (0, None), "mse": (None, None),
    "nmae": (0, None), "fid": (0, 1), "reach": (0, 1), "jac": (0, 1),
    "rho_count": (-1, 1), "rho_lfc": (-1, 1), "auprc": (0, 1), "pearson": (-1, 1),
    "score_mse": (0, 1), "score_nmae": (-6, None),
}


def check_row(row, panel):
    errors = []
    missing = []
    for k in (*DOMAINS, "score_pds", "score_fid", "score_reach", "score_jac", "overall"):
        if k not in row:
            continue
        if row[k] is None:
            missing.append(k)
            continue
        bounds = DOMAINS.get(k, (None, None))
        if k == "pds" and panel.startswith("25"):
            bounds = (1 / (50 if panel == "25_validation" else 100), 1)
        result = audit(row[k], *bounds, None, None, 2e-12)
        if result["status"] == "invalid":
            errors.append(k + "_domain")
    if row["pds"] is not None:
        lattice = {"25_validation": 2500, "26_test": 2*3*300*299}.get(panel, 10000)
        v = row["pds"] * lattice
        if abs(round(v) - v) > lattice * 1e-12:
            errors.append("pds_lattice")
    if panel == "26_test" and not missing:
        if abs(sum(row["score_"+k] for k in KEYS)/6 - row["overall"]) > 1e-12:
            errors.append("overall_identity")
    row["status"] = "untrusted" if errors else ("incomplete" if missing else "compatible")
    row["flags"] = ",".join(errors + ["missing_" + k for k in missing])
    return row


def panels(old, new):
    payload, = [json.loads(t)[1] for t in re.findall(
        r'self.__next_f.push\((\[1,.*?\])\)</script>', old, re.S) if "finalEntries" in t]
    data = json.loads(payload.split(":", 1)[1])[3]
    if data["year"] != 2025:
        raise ValueError("archive year")
    for name, n in [("final", 100), ("validation", 100), ("generalist", 25)]:
        items = data[name+"Entries"]
        if len(items) != n or len({i["teamId"] for i in items}) != n:
            raise ValueError("archive scope changed")
        rows = []
        for i in items:
            r = dict(rank=i["rank"], team=i["teamName"], model=i["modelName"],
                     overall=i["scoreAvg"])
            r.update({v: i[k] for k, v in OLD.items()
                      if name == "generalist" or v in ("des", "pds", "mae")})
            rows.append(check_row(r, "25_"+name))
        yield "25_"+name, rows
    items = new["entries"]
    if len(items) != new["num_entries"] or len({i["team_id"] for i in items}) != len(items):
        raise ValueError("incomplete leaderboard")
    rows = []
    for i in items:
        if (not i["is_final"] or i["partition"] != "test" or i["status"] != "published"
                or i["panel_id"] != "vcc2026-test-1"
                or i["anchor_version"] != "vcc2026-testD-r1+vcc2026-testE-r1+vcc2026-testF-r1"):
            raise ValueError("wrong evaluation panel")
        r = dict(team=i["team_name"], model=i["model_name"], overall=i["score_avg"])
        r.update({k: i[f] for k, f in zip(KEYS, RAW26)})
        r.update({"score_"+k: i["score_"+k] for k in KEYS})
        rows.append(check_row(r, "26_test"))
    yield "26_test", rows


def normalize(panel, rows):
    df = pd.DataFrame(rows)
    if "rank" not in df:
        df["rank"] = df.overall.rank(ascending=False, method="min").astype("Int64")
    for k in list(df):
        if k not in DOMAINS and not k.startswith("score_") and k != "overall":
            continue
        v = df[k].where(df.status != "untrusted")
        if v.count() > 1:
            df["pct_"+k] = (v.rank(ascending=k not in ("mae", "mse", "nmae")) - 1)/(v.count()-1)
    if panel.startswith("25"):
        b = 0.51 if panel == "25_validation" else 0.505
        df["pds_skill"] = (df.pds - b)/(1-b)
    return df


def main():
    provenance = {}
    for file, url in URLS.items():
        path = Path(file)
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", file+".part"], check=True)
            Path(file+".part").rename(path)
        provenance[url] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path("sources.json").write_text(json.dumps(provenance, indent=2))
    for name, rows in panels(Path("old.html").read_text(), json.loads(Path("final.json").read_text())):
        df = normalize(name, rows)
        print(name, df.status.value_counts().to_dict(), df["flags"].value_counts().to_dict())
        df.to_csv(name+".tsv", sep="\t", index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
