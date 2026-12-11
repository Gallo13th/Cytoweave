#!/usr/bin/env python3
"""Real-data Stage M retrospective validation on the Zenodo PRISM benchmark.

Data: Zenodo record 24386492 ("Drug sensitivity of held-out cancer lineages
and mechanism classes", CC BY 4.0), derived from PRISM Repurposing 19Q4
and DepMap Public 24Q4. The bundle is local-only and not committed.

The script trains a ridge cell-state model on cell features (expression,
hotspot mutation, damaging mutation) plus drug features (fingerprint,
targets, descriptors), evaluates held-out lineages/mechanism classes, and
retrospectively tests the bundled literature biomarker relations.

Usage:
  python tools/analysis/stage_m_real_prism_report.py --data-dir /tmp/zenodom \
      --json /tmp/stage_m_real_report.json --figures /tmp/stage_m_figs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELL_FEATURE_COUNT = 1766
DRUG_FEATURE_COUNT = 1276


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(data_dir: Path):
    cell_x = np.load(data_dir / "cell_features.npy").astype(np.float32)
    drug_x = np.load(data_dir / "drug_features.npy").astype(np.float32)
    names = (data_dir / "feature_names.txt").read_text().splitlines()
    if cell_x.shape[1] + drug_x.shape[1] != len(names):
        raise SystemExit("feature count mismatch")
    cells = pd.read_csv(data_dir / "cells.csv")
    drugs = pd.read_csv(data_dir / "drugs.csv")
    train = pd.read_csv(data_dir / "train_pairs.csv")
    valid = pd.read_csv(data_dir / "validation_pairs.csv")
    biomarkers = pd.read_csv(data_dir / "biomarker_pairs.csv")
    return cell_x, drug_x, names, cells, drugs, train, valid, biomarkers


def ridge_fit_predict(cell_x, drug_x, train, valid, cell_columns=None, alpha=100.0):
    cell_idx = {c: i for i, c in enumerate(pd.read_csv) } if False else None


def fit_predict(cell_x, drug_x, cells, drugs, train, valid, *, cell_mask=None, alpha=100.0):
    from sklearn.linear_model import Ridge

    cell_index = {c: i for i, c in enumerate(cells["cell_id"])}
    drug_index = {d: i for i, d in enumerate(drugs["drug_id"])}
    if cell_mask is not None:
        cell_x = cell_x[:, cell_mask]
    train_x = np.hstack([
        cell_x[[cell_index[c] for c in train["cell_id"]]],
        drug_x[[drug_index[d] for d in train["drug_id"]]],
    ])
    valid_x = np.hstack([
        cell_x[[cell_index[c] for c in valid["cell_id"]]],
        drug_x[[drug_index[d] for d in valid["drug_id"]]],
    ])
    y_train = train["auc"].to_numpy(np.float32)
    model = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=100)
    model.fit(train_x, y_train)
    return model.predict(valid_x), valid["auc"].to_numpy(np.float32)


def metrics(pred, y):
    pred = np.asarray(pred, float); y = np.asarray(y, float)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    mae = float(np.mean(np.abs(pred - y)))
    pearson = float(np.corrcoef(pred, y)[0, 1])
    spearman = float(pd.Series(pred).corr(pd.Series(y), method="spearman"))
    return {"n": int(len(y)), "rmse": round(rmse, 4), "mae": round(mae, 4),
            "pearson": round(pearson, 4), "spearman": round(spearman, 4)}


def rule_mask(cell_x, names, rule: str) -> np.ndarray:
    # rules look like prefix:gene>=threshold or prefix:gene>=1
    if ":" not in rule:
        raise ValueError(rule)
    token, threshold = rule.split(":")[1].split(">=")
    prefix = rule.split(":")[0]
    feature = f"{prefix}:{token}"
    if feature not in names[:CELL_FEATURE_COUNT]:
        raise KeyError(feature)
    idx = names.index(feature)
    return cell_x[:, idx] >= float(threshold)


def select_drugs(drugs, moa_token: str, target_subset: str | None) -> set[str]:
    token = moa_token.lower()
    selected = []
    target_tokens = []
    if isinstance(target_subset, str) and target_subset.strip():
        target_tokens = [t.strip().lower() for t in target_subset.split("|")]
    for _, row in drugs.iterrows():
        moa = str(row["moa"]).lower()
        target = str(row["target"]).lower()
        if token not in moa:
            continue
        if target_tokens and not any(t in target for t in target_tokens):
            continue
        selected.append(row["drug_id"])
    return set(selected)


def claim_evaluation(cell_x, names, cells, drugs, valid, pred, bm_row) -> dict:
    rule = str(bm_row["rule"])
    rule_or = bm_row.get("rule_or")
    mask = rule_mask(cell_x, names, rule)
    if isinstance(rule_or, str) and rule_or.strip() and rule_or != "nan":
        mask = mask | rule_mask(cell_x, names, rule_or)
    drug_ids = select_drugs(drugs, str(bm_row["moa_token"]), bm_row.get("target_subset"))
    cell_pos = {cells.loc[i, "cell_id"] for i in range(len(cells)) if mask[i]}
    subset = valid[valid["drug_id"].isin(drug_ids)]
    subset_pos = subset[subset["cell_id"].isin(cell_pos)]
    subset_neg = subset[~subset["cell_id"].isin(cell_pos)]
    expected = str(bm_row["expected_auc_shift"]).strip().lower()
    if len(subset_pos) == 0 or len(subset_neg) == 0:
        return {"claim": str(bm_row["name"]), "status": "NOT_TESTABLE",
                "expected_direction": expected, "drug_ids": sorted(drug_ids),
                "n_positive_pairs": int(len(subset_pos)), "n_negative_pairs": int(len(subset_neg))}
    obs_shift = float(subset_pos["auc"].mean() - subset_neg["auc"].mean())
    pred_shift = float(pred[subset.index].mean() - pred[subset_neg.index].mean()) if False else None
    # align pred by validation row order
    pred_series = pd.Series(pred, index=valid.index)
    pred_shift = float(pred_series.loc[subset_pos.index].mean() - pred_series.loc[subset_neg.index].mean())
    # fast pair bootstrap
    rng = np.random.default_rng(20261211)
    pos_auc = subset_pos["auc"].to_numpy(float)
    neg_auc = subset_neg["auc"].to_numpy(float)
    pos_pred = pred_series.loc[subset_pos.index].to_numpy(float)
    neg_pred = pred_series.loc[subset_neg.index].to_numpy(float)
    obs_boot = []
    pred_boot = []
    for _ in range(500):
        o = pos_auc[rng.integers(0, len(pos_auc), len(pos_auc))]
        n = neg_auc[rng.integers(0, len(neg_auc), len(neg_auc))]
        op = pos_pred[rng.integers(0, len(pos_pred), len(pos_pred))]
        np_ = neg_pred[rng.integers(0, len(neg_pred), len(neg_pred))]
        obs_boot.append(o.mean() - n.mean())
        pred_boot.append(op.mean() - np_.mean())
    pos_cells = sorted(set(subset_pos["cell_id"]))
    neg_cells = sorted(set(subset_neg["cell_id"]))
    def ci(values):
        return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)] if values else None
    direction_ok = (obs_shift < 0 and expected == "lower") or (obs_shift > 0 and expected == "higher")
    model_ok = (pred_shift < 0 and expected == "lower") or (pred_shift > 0 and expected == "higher")
    obs_ci = ci(obs_boot); pred_ci = ci(pred_boot)
    significant = obs_ci is not None and ((obs_ci[0] > 0 and obs_ci[1] > 0) or (obs_ci[0] < 0 and obs_ci[1] < 0))
    return {
        "claim": str(bm_row["name"]),
        "status": "SUPPORTED" if direction_ok and significant else ("CONTRADICTED" if not direction_ok else "NOT_TESTABLE"),
        "expected_direction": expected,
        "observed_auc_shift": round(obs_shift, 4),
        "observed_ci95": obs_ci,
        "predicted_auc_shift": round(pred_shift, 4),
        "predicted_ci95": pred_ci,
        "direction_recovered_by_model": bool(model_ok),
        "n_positive_pairs": int(len(subset_pos)),
        "n_negative_pairs": int(len(subset_neg)),
        "n_positive_cells": int(len(pos_cells)),
        "drug_ids": sorted(drug_ids),
        "reference": str(bm_row["reference"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args(argv)

    d = args.data_dir
    cell_x, drug_x, names, cells, drugs, train, valid, biomarkers = load(d)
    cell_index = {c: i for i, c in enumerate(cells["cell_id"])}
    drug_index = {x: i for i, x in enumerate(drugs["drug_id"])}

    def fit_eval(cell_mask=None):
        pred, y = fit_predict(cell_x, drug_x, cells, drugs, train, valid, cell_mask=cell_mask)
        out = {}
        for tier, idx in valid.groupby("tier").groups.items():
            out[tier] = metrics(pred[valid.index.get_indexer(idx)], y[valid.index.get_indexer(idx)])
        out["all"] = metrics(pred, y)
        return pred, y, out

    pred, y, combined = fit_eval(None)
    expr_idx = np.array([i for i, n in enumerate(names[:CELL_FEATURE_COUNT]) if n.startswith("expr:")])
    mut_idx = np.array([i for i, n in enumerate(names[:CELL_FEATURE_COUNT]) if n.startswith(("hotspot:", "damaging:"))])
    _, _, expr_only = fit_eval(expr_idx)
    _, _, mut_only = fit_eval(mut_idx)

    # Simple baselines on validation pairs.
    train_mean = float(train["auc"].mean())
    drug_mean = train.groupby("drug_id")["auc"].mean()
    cell_mean = train.groupby("cell_id")["auc"].mean()
    lineage_mean = train.assign(lineage=train["cell_id"].map(cells.set_index("cell_id")["lineage"])).groupby("lineage")["auc"].mean()
    valid_lineage = valid["cell_id"].map(cells.set_index("cell_id")["lineage"])
    baselines = {
        "global_mean": metrics(np.full(len(y), train_mean), y),
        "drug_mean": metrics(valid["drug_id"].map(drug_mean).fillna(train_mean).to_numpy(), y),
        "cell_mean": metrics(valid["cell_id"].map(cell_mean).fillna(train_mean).to_numpy(), y),
        "lineage_mean": metrics(valid_lineage.map(lineage_mean).fillna(train_mean).to_numpy(), y),
    }

    claims = [claim_evaluation(cell_x, names, cells, drugs, valid, pred, row) for _, row in biomarkers.iterrows()]

    # Negative controls: shuffle validation AUC within tier and test claim directions.
    rng = np.random.default_rng(20261211)
    shuffled = valid.copy()
    for tier, idx in shuffled.groupby("tier").groups.items():
        vals = shuffled.loc[idx, "auc"].to_numpy()
        shuffled.loc[idx, "auc"] = rng.permutation(vals)
    # Use the same predict vector; evaluate observed shift only on shuffled labels.
    neg = []
    for _, row in biomarkers.iterrows():
        res = claim_evaluation(cell_x, names, cells, drugs, shuffled, pred, row)
        neg.append({"claim": res["claim"], "status": res["status"],
                    "observed_auc_shift": res.get("observed_auc_shift")})

    result = {
        "schema": "cytoweave.stage_m.real_report/v1",
        "data": {
            "source": "Zenodo 24386492",
            "license": "CC BY 4.0",
            "derived_from": ["PRISM Repurposing 19Q4", "DepMap Public 24Q4"],
            "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                      for p in d.iterdir() if p.is_file()},
            "cells": int(len(cells)), "drugs": int(len(drugs)),
            "train_pairs": int(len(train)), "validation_pairs": int(len(valid)),
            "validation_tiers": valid["tier"].value_counts().to_dict(),
        },
        "model": {"kind": "ridge(alpha=100) on cell+drug features", "combined": combined,
                  "expression_only": expr_only, "mutation_only": mut_only,
                  "baselines": baselines},
        "claims": claims,
        "negative_controls_shuffled_auc": neg,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y, pred, s=4, alpha=0.25, c="#2166ac")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("observed PRISM AUC (validation)"); ax.set_ylabel("predicted AUC")
        ax.set_title(f"Real held-out validation: n={len(y):,}, RMSE={combined['all']['rmse']}")
        fig.tight_layout(); fig.savefig(args.figures / "pred_vs_observed.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        labels = ["combined", "expression", "mutation", "global", "drug", "cell", "lineage"]
        vals = [combined["all"]["rmse"], expr_only["all"]["rmse"], mut_only["all"]["rmse"],
                baselines["global_mean"]["rmse"], baselines["drug_mean"]["rmse"],
                baselines["cell_mean"]["rmse"], baselines["lineage_mean"]["rmse"]]
        ax.bar(labels, vals, color=["#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f4a582", "#d6604d", "#b2182b"])
        ax.set_ylabel("RMSE"); ax.set_title("Held-out PRISM AUC: model vs baselines")
        plt.xticks(rotation=30, ha="right"); fig.tight_layout(); fig.savefig(args.figures / "baselines.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        names_c = [c["claim"][:28] for c in claims]
        obs = [c.get("observed_auc_shift", np.nan) for c in claims]
        prd = [c.get("predicted_auc_shift", np.nan) for c in claims]
        x = np.arange(len(names_c)); w = 0.38
        ax.bar(x - w/2, obs, w, label="observed", color="#2166ac")
        ax.bar(x + w/2, prd, w, label="model predicted", color="#b2182b")
        ax.set_xticks(x); ax.set_xticklabels(names_c, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("AUC shift (positive - negative)"); ax.legend(frameon=False)
        ax.set_title("Retrospective biomarker claims (negative = more sensitive)")
        fig.tight_layout(); fig.savefig(args.figures / "claims.png", dpi=140); plt.close(fig)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
