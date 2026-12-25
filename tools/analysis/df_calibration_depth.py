"""Validation-only depth-distribution calibration for the frozen D/F action.

Two variants: exact per-operation validation depth (oracle diagnostic) and
training-held pooled depth (deployable). Natural parameters and per-cell seeds
are unchanged relative to df_export.Validation.
"""
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl

from cell_eval._types import PerturbationAnndataPair
from cell_eval.metrics._anndata import mae, discrimination_score
from cell_eval.metrics._de import de_overlap_metric
from cell_eval._types._de import initialize_de_comparison

from tools.analysis.df_design import CONTROL, SPEC, sha
from tools.analysis.df_export import checkpoint, params, write_blocks
from tools.analysis.df_calibrate import matched
from tools.analysis.df_score import KEY, normalize, statistics
from tools.analysis.h1_ranks import cached_de


def quantile_draw(depths, rng, n=400):
    idx = np.floor((np.arange(n) + rng.random(n)) * len(depths) / n).astype(int)
    return np.sort(depths)[idx].astype(np.int64)


def make(split, variant, dest):
    out = Path(os.environ['DF'])
    data = np.load(out / f'{split.lower()}.npz'.replace('validation', 'validation'))
    fit = checkpoint(out)
    cfg = json.loads(SPEC.read_text())
    genes = fit['genes']
    arms = data['arms']; names = [*sorted(set(arms.tolist()) - {CONTROL}), CONTROL]
    raw = np.split(data['depths'], np.cumsum(data['n'])[:-1])
    byarm = {a: d for a, d in zip(arms, raw, strict=True)}
    depths_split = [byarm[a] for a in names]
    rng = np.random.default_rng(cfg['seed'] + 424242)
    if variant == 'oracle':
        all_depths = [quantile_draw(d, rng) for d in depths_split]
    elif variant == 'train':
        train = np.load(out / 'train.npz')
        pool = np.concatenate([d for d, arm in zip(np.split(train['depths'], np.cumsum(train['n'])[:-1]), train['arms']) if arm != CONTROL])
        all_depths = [quantile_draw(pool, rng) for _ in names]
    else:
        raise ValueError(variant)
    blocks = []
    for i, arm in enumerate(names):
        seed = cfg['seed'] + 1_000_000 + 100_000 + i * 400
        x, t = matched(params(fit, arm), all_depths[i], seed, cfg['max_attempts'])
        if t.min() <= 0 or not np.array_equal(x.sum(1), all_depths[i]):
            raise ArithmeticError('bad conditional draw')
        blocks.append(x)
    obs = pd.DataFrame(dict(target_gene=np.repeat(names, 400)), index=np.arange(len(names)*400).astype(str))
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    write_blocks(dest, genes, obs, blocks)
    print('wrote', dest, flush=True)


if __name__ == '__main__':
    variant = os.environ['VARIANT']
    make('Validation', variant, os.environ['DEST'])
