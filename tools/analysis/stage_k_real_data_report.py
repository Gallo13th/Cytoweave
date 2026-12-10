#!/usr/bin/env python3
"""Reproduce the Stage K real-data (PXD062515) retrospective validation report.

The full Dataset EV2 workbook is local-only and never committed. This script
requires an explicit path plus the pinned SHA-256, verifies the bytes before
reading, and writes JSON/Markdown outside the repository by default.

Design split (frozen in docs/design/stage-k-relative-data-discovery.md):
* discovery/training panel: R2HaPpY worksheet 9, biological replicates rep1-rep4;
* replicate holdout: rep5-rep6 at all four treated times;
* time holdout: train 1/3/5 min, predict 15 min (persistence baseline);
* cross-batch validation: independent FeIMAC worksheet 8, pY records only,
  matched on the same site key and time point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EVIDENCE_SHA256 = "dc0ed9f2738726221424cc779fa1ec6762234b8fa5224307178d1ca8944db454"
EVIDENCE_BYTES = 115987868
R2_SHEET = "9 pept - EGF temporal R2HaPpY"
FE_SHEET = "8 pept - EGF temporal FeIMAC"
CONDITIONS = {"EGF1min": 1, "EGF3min": 3, "EGF5min": 5, "EGF15min": 15}
TREATED_TIMES = (1, 3, 5, 15)
REPS = tuple(f"rep{i}" for i in range(1, 7))
TRAIN_REPS = ("rep1", "rep2", "rep3", "rep4")
HOLDOUT_REPS = ("rep5", "rep6")
PANEL = {
    "EGFR_Y1110": "P00533_Y1110",
    "EGFR_Y1172": "P00533_Y1172",
    "SHC1_Y427": "P29353_Y427",
    "MAPK1_Y187": "P28482_Y187",
    "MAPK3_Y204": "P27361_Y204",
    "GAB1_Y659": "Q13480_Y659",
    "PTPN11_Y542": "Q06124_Y542",
    "CBL_Y674": "P22681_Y674",
    "PLCG1_Y783": "P19174_Y783",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_sheet(workbook: Path, sheet: str, *, ptyr_only: bool) -> pd.DataFrame:
    frame = pd.read_excel(
        workbook,
        sheet_name=sheet,
        usecols=["condition", "replicate", "intensity", "reference", "mod_position_in_protein", "ref"],
    )
    frame = frame[frame["intensity"] > 0]
    if ptyr_only:
        frame = frame[frame["ref"].astype(str).str.contains("_Y", regex=False)]
    return frame


def _pivot(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.pivot_table(index="ref", columns=["condition", "replicate"], values="intensity", aggfunc="max")


def _fold_change(pivot: pd.DataFrame) -> pd.DataFrame:
    out: dict[tuple[int, str], pd.Series] = {}
    for rep in REPS:
        baseline = pivot[("EGF0min", rep)]
        for condition, time_min in CONDITIONS.items():
            out[(time_min, rep)] = np.log2(pivot[(condition, rep)] / baseline)
    frame = pd.DataFrame(out)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["time_min", "replicate"])
    return frame


def _mean_time(frame: pd.DataFrame, time_min: int, reps: tuple[str, ...]) -> pd.Series:
    return frame[[(time_min, rep) for rep in reps]].mean(axis=1)


def _summary(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return {"n": int(len(x)), "pearson": None, "spearman": None, "rmse_log2": None, "sign_agreement": None}
    return {
        "n": int(len(x)),
        "pearson": round(float(np.corrcoef(x, y)[0, 1]), 4),
        "spearman": round(float(pd.Series(x).corr(pd.Series(y), method="spearman")), 4),
        "rmse_log2": round(float(np.sqrt(np.mean((x - y) ** 2))), 4),
        "sign_agreement": round(float(np.mean(np.sign(x) == np.sign(y))), 4),
    }


def _analyse(workbook: Path) -> dict[str, Any]:
    r2 = _fold_change(_pivot(_read_sheet(workbook, R2_SHEET, ptyr_only=False)))
    fe = _fold_change(_pivot(_read_sheet(workbook, FE_SHEET, ptyr_only=True)))

    replicate_holdout = _summary(
        _mean_time(r2, 1, TRAIN_REPS).to_numpy(),
        _mean_time(r2, 1, HOLDOUT_REPS).to_numpy(),
    )
    # Use all four treated times jointly for a single prediction summary.
    prediction = pd.concat(
        [_mean_time(r2, t, TRAIN_REPS).rename(t) for t in TREATED_TIMES], axis=1
    ).to_numpy()
    observed = pd.concat(
        [_mean_time(r2, t, HOLDOUT_REPS).rename(t) for t in TREATED_TIMES], axis=1
    ).to_numpy()
    replicate_holdout_all = _summary(prediction.ravel(), observed.ravel())

    # Time holdout: persistence of the 1/3/5 training mean predicts 15 min.
    early = pd.concat([_mean_time(r2, t, TRAIN_REPS).rename(t) for t in (1, 3, 5)], axis=1).mean(axis=1)
    late = _mean_time(r2, 15, TRAIN_REPS + HOLDOUT_REPS)
    time_holdout = _summary(early.to_numpy(), late.to_numpy())

    cross_batch = {}
    for time_min in TREATED_TIMES:
        left = _mean_time(r2, time_min, REPS)
        right = _mean_time(fe, time_min, REPS)
        shared = left.index.intersection(right.index)
        cross_batch[str(time_min)] = _summary(
            left.loc[shared].to_numpy(),
            right.loc[shared].to_numpy(),
        )

    trajectories = {}
    for label, frame in (("R2HaPpY", r2), ("FeIMAC_pY", fe)):
        rows = {}
        for name, key in PANEL.items():
            if key in frame.index:
                rows[name] = {
                    str(t): round(float(_mean_time(frame, t, REPS)[key]), 3)
                    for t in TREATED_TIMES
                    if not math.isnan(float(_mean_time(frame, t, REPS)[key]))
                }
        trajectories[label] = rows

    return {
        "evidence": {
            "accession": "PXD062515",
            "sheet_r2": R2_SHEET,
            "sheet_feimac": FE_SHEET,
            "sites_r2": int(r2.shape[0]),
            "sites_feimac_ptyr": int(fe.shape[0]),
            "samples": 30,
        },
        "replicate_holdout_all_times": replicate_holdout_all,
        "replicate_holdout_time1": replicate_holdout,
        "time_holdout_persistence": time_holdout,
        "cross_batch": cross_batch,
        "panel_trajectories_log2fc": trajectories,
        "claim_scope": "EXPLORATORY_RELATIVE_ONLY",
        "absolute_claims": False,
        "causal_claims": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path, help="local Dataset EV2 xlsx path")
    parser.add_argument("--sha256", default=EVIDENCE_SHA256)
    parser.add_argument("--expected-bytes", default=EVIDENCE_BYTES, type=int)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    if not args.evidence.is_file():
        parser.error("--evidence must be an existing local workbook")
    size = args.evidence.stat().st_size
    if size != args.expected_bytes:
        parser.error(f"byte count mismatch: {size} != {args.expected_bytes}")
    actual = sha256(args.evidence)
    if actual != args.sha256:
        parser.error("SHA-256 mismatch; refusing to read unpinned bytes")

    report = _analyse(args.evidence)
    report["evidence"]["sha256"] = actual
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
