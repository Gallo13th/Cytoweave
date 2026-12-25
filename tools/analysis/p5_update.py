"""Read frozen P5 inputs, predict 3h from 6h, then acquire both 3h tables."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from cytoweave.shared_gls import update


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root):
    pins = Path(__file__).resolve().parents[2] / "docs/audit/p5-pins.sha256"
    for line in pins.read_text().splitlines():
        h, f = line.split()
        if f in ("prediction.json", "groups.csv", "outcomes.json", "result.json"):
            if digest(root / f) != h:
                raise ValueError(f)
    frozen = json.loads((root / "prediction.json").read_text())
    new_pins = json.loads((pins.parent / "vcc/counts-sha256.json").read_text())
    known = json.loads((root / "outcomes.json").read_text())
    groups = pd.read_csv(root / "groups.csv", index_col=0)
    delta = frozen["delta"]
    x = -delta * np.array([6., 3.])
    # Shared baseline and independent time-specific drift, one observation per time.
    cov = 0.25**2 + np.diag((0.05 * np.array([6., 3.]))**2)
    prior = (0.5, 4.)
    manifest = {}

    def counts(t, r):
        url, = [u for u in frozen["urls"] if f"_{t}h_rep{r}." in u]
        name = Path(url).name
        f = (Path.cwd() if t == 3 else root) / name
        if t == 3 and not f.exists():
            tmp = f.with_suffix(".part")
            subprocess.run(["curl", "-fsSL", "--retry", "2", "https://" + url,
                            "-o", str(tmp)], check=True)
            subprocess.run(["gzip", "-t", str(tmp)], check=True)
            tmp.rename(f)
        h = digest(f)
        if h != new_pins[name] or (t != 3 and h != known[name]):
            raise ValueError(name)
        manifest[name] = h
        z = pd.read_table(f, usecols=["GeneID", "Count"])
        if not np.isfinite(z.Count).all() or (z.Count < 0).any():
            raise ValueError(name)
        return z.Count.groupby(z.GeneID.str.replace(r"\.\d+$", "", regex=True)).sum()

    def values(t):
        out = []
        for r in (1, 2):
            z = groups.join(counts(0, r).rename("base")).join(counts(t, r).rename("end"))
            z = z[(z.base >= 30) & z.end.notna()].copy()
            z["change"] = np.log2((z.end + .5) / (z.base + .5))
            v = z.groupby("group").change
            if min(v.size()[["fast", "slow"]]) < 1000:
                raise ValueError("coverage")
            out.append(float(v.median().fast - v.median().slow))
        return out

    v6 = values(6)
    np.testing.assert_allclose(v6, json.loads((root / "result.json").read_text())["values"])
    y6 = np.mean(v6)
    m, p = update(x[:1], [y6], cov[:1, :1], *prior)
    rho = cov[1, 0] / cov[0, 0]
    pred = x[1] * m + rho * (y6 - x[0] * m)
    record = dict(prior=prior, delta=delta, covariance=cov.tolist(), hours6=v6,
                  after6=[m, p], forecast3=pred, fixed_half=x[1] / 2)
    Path("before3.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    v3 = values(3)
    y3 = np.mean(v3)
    joint = update(x, [y6, y3], cov, *prior)
    recursive = update([x[1] - rho*x[0]], [y3 - rho*y6],
                       [[cov[1, 1] - rho*cov[0, 1]]], m, p)
    np.testing.assert_allclose(joint, recursive, atol=1e-12, rtol=0)
    record.update(hours3=v3, posterior=joint, hashes=manifest)
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
