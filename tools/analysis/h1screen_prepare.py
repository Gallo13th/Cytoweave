"""Stream GSE295214 10x H5 files into H1-screen per-arm sufficient statistics.

Paper filter: >=500 detected gene features and exactly one sgRNA with >=20 guide UMI.
Gene features are mapped to the VCC 18,080 symbol axis by exact symbol; duplicate
screen symbols mapping to one VCC symbol are summed.
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

ROOT = Path(os.environ.get("PAN_H1", Path.home() / "aivc_data/system_cell_aivc/local-data/external/pan2026-h1"))
DEFAULT_D = Path(os.environ.get("D", Path.home() / "aivc_data/system_cell_aivc/local-data"))
OUT = Path(os.environ.get("OUT", Path.home() / "aivc_data/cytoweave-dev/20261221-p0/h1screen"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    vcc = np.loadtxt(DEFAULT_D / "phase2/raw/gene_names.csv", dtype=str)
    assert len(vcc) == len(set(vcc)) == 18080
    allfiles = sorted((ROOT / "raw").glob("*.h5"))
    allfiles = allfiles[:args.limit] if args.limit else allfiles
    files = allfiles[args.shard::args.shards]
    assert files and 0 <= args.shard < args.shards
    # Map exact screen gene symbols onto the VCC axis; duplicates are summed.
    with h5py.File(allfiles[0], "r") as h:
        ft = h["matrix/features/feature_type"][:].astype(str)
        nm = h["matrix/features/name"][:].astype(str)
        ng = int((ft == "Gene Expression").sum())
        assert np.all(ft[:ng] == "Gene Expression") and np.all(ft[ng:] == "CRISPR Guide Capture")
        first_gene_names = nm[:ng].copy()
        assert ng == 38606 and len(ft) - ng == 6638
    vcc_idx = {g: i for i, g in enumerate(vcc)}
    gene_map = np.full(ng, -1, np.int32)
    for i, g in enumerate(first_gene_names):
        if g in vcc_idx:
            gene_map[i] = vcc_idx[g]
    mapped = np.flatnonzero(gene_map >= 0)
    print("mapped screen gene features", len(mapped), "unique VCC genes", len(np.unique(gene_map[mapped])), flush=True)

    # Target names for guide features from the first file (stable across files, asserted).
    with h5py.File(allfiles[0], "r") as h:
        ft = h["matrix/features/feature_type"][:].astype(str)
        nm = h["matrix/features/name"][:].astype(str)
        guide_names = nm[ft == "CRISPR Guide Capture"]
        first_guide_names = guide_names.copy()
        guide_target_names = np.array([x.split("_")[0] for x in guide_names])
    raw_targets = sorted(set(guide_target_names.tolist()) - {"non-targeting"})
    arms = raw_targets + ["non-targeting"]
    arm_id = {a: i for i, a in enumerate(arms)}
    gid = np.array([arm_id[x] for x in guide_target_names], np.int16)
    n_arms = len(arms)
    counts = np.zeros((n_arms, len(vcc)), np.int64)
    hits = np.zeros_like(counts)
    n = np.zeros(n_arms, np.int64)
    depths = []
    fids, cols, arm_of_cell, depth_of_cell = [], [], [], []
    file_rows = []

    for fi, p in enumerate(files):
        gfi = allfiles.index(p)
        with h5py.File(p, "r") as h:
            mm = h["matrix"]
            nfeat, ncell = map(int, mm["shape"][:])
            assert nfeat == ng + len(gid) and ncell > 0
            ptr = mm["indptr"][:].astype(np.int64)
            assert len(ptr) == ncell + 1 and ptr[0] == 0 and np.all(np.diff(ptr) >= 0)
            idx = mm["indices"][:]
            dat = mm["data"][:]
            ft = mm["features/feature_type"][:].astype(str)
            nm = mm["features/name"][:].astype(str)
            assert np.array_equal(nm[:ng], first_gene_names) and np.array_equal(nm[ft == "CRISPR Guide Capture"], first_guide_names)
            assert len(idx) == ptr[-1] == len(dat)
        cells = np.repeat(np.arange(ncell, dtype=np.int64), np.diff(ptr))
        is_gene = idx < ng
        gnnz = np.bincount(cells[is_gene], minlength=ncell)
        gsum = np.bincount(cells[is_gene], weights=dat[is_gene].astype(np.int64), minlength=ncell).astype(np.int64)
        qual = (~is_gene) & (dat >= 20)
        qcount = np.bincount(cells[qual], minlength=ncell)
        keep = (gnnz >= 500) & (qcount == 1) & (gsum > 0)
        nkeep = int(keep.sum())
        file_rows.append(dict(file=p.name, ncell=ncell, filtered=nkeep))
        if nkeep == 0:
            print(fi, p.name, ncell, nkeep, flush=True); continue
        target_code = np.full(ncell, -1, np.int16)
        target_code[cells[qual]] = gid[idx[qual] - ng]
        assert (target_code[keep] >= 0).all()
        ret = np.flatnonzero(keep)
        ret_id = np.full(ncell, -1, np.int32)
        ret_id[ret] = np.arange(nkeep, dtype=np.int32)
        em = is_gene & keep[cells]
        row = ret_id[cells[em]]
        col = gene_map[idx[em]]
        val = dat[em].astype(np.int32)
        good = col >= 0
        X = sparse.csr_matrix((val[good], (row[good], col[good])), shape=(nkeep, len(vcc)))
        tc = target_code[ret]
        uniq, code = np.unique(tc, return_inverse=True)
        G = sparse.csr_matrix((np.ones(nkeep, np.int32), (code, np.arange(nkeep))), shape=(len(uniq), nkeep))
        c = (G @ X).toarray().astype(np.int64)
        hb = X.copy(); hb.data = np.ones(len(hb.data), np.int32)
        hh = (G @ hb).toarray().astype(np.int64)
        dep = np.asarray(X.sum(axis=1)).ravel().astype(np.int64)
        for j, g in enumerate(uniq):
            gi = int(g)
            counts[gi] += c[j]
            hits[gi] += hh[j]
            n[gi] += int((code == j).sum())
        # Save all filtered cell coordinates and per-cell depth.
        fids.append(np.full(nkeep, gfi, np.int16))
        cols.append(ret.astype(np.int32))
        arm_of_cell.append(tc.astype(np.int16))
        depth_of_cell.append(dep.astype(np.int64))
        depths.extend([])
        if fi % 10 == 0 or fi == len(files)-1:
            print(fi, p.name, ncell, nkeep, "total", int(n.sum()), flush=True)
    suffix = f"_{args.shard}" if args.shards > 1 else ""
    np.savez_compressed(OUT / f"arm_stats{suffix}.npz", arms=np.array(arms), n=n, counts=counts, hits=hits)
    np.savez_compressed(OUT / f"cells_meta{suffix}.npz", file_idx=np.concatenate(fids), col=np.concatenate(cols),
                        arm=np.concatenate(arm_of_cell), depth=np.concatenate(depth_of_cell))
    with open(OUT / f"file_counts{suffix}.json", "w") as f:
        json.dump(dict(files=file_rows, total_filtered=int(n.sum()), n_arms=n_arms), f, indent=2)
    print("TOTAL", int(n.sum()), "arms", n_arms, "non-targeting", int(n[arm_id["non-targeting"]]), flush=True)


if __name__ == "__main__":
    main()
