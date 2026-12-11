# Stage M-2 synthetic cell-line multi-omics fixture

This directory is a **self-authored, deterministic, CC0 1.0 synthetic
fixture** for the Stage M-2 multi-omics loading, alignment, feature-view
and split layer.  It contains **no DepMap, CCLE or PRISM data bytes**, no
real cell-line measurements and no third-party tables; gene symbols,
tissue labels and drug names are public nomenclature only.  The fixture is
produced without any network access from the deterministic generator in
`src/cytoweave/stage_m_data.py`.

Contents: `cell_lines.tsv`, `rna.tsv`, `mutations.tsv`, `cn.tsv`,
`drug_response.tsv`, `claims.json` (frozen pre-registered claims of
`docs/design/stage-m-cell-state-multiomics.md` §3) and `manifest.json`,
which records every member's role, schema, byte count, row count and
SHA-256.  Missing values use the token `NA` and are never zero-filled;
mutation absence means `not_called_mutated`.

Declared counts: 24 cell lines, 34 RNA genes, 32 mutation rows (26 hotspot), 480 CN rows, 144 response rows over 6 drugs, 7 claims (1 unadjudicated).

Regenerate or verify deterministically from the repository root:

```bash
PYTHONPATH=src python3 -c "from cytoweave.stage_m_data import write_synthetic_fixture; write_synthetic_fixture('tests/fixtures/stage_m_data', force=True)"
PYTHONPATH=src python3 -m pytest -q tests/test_stage_m_data.py
```

A deliberate regeneration must update the pinned digests in
`tests/test_stage_m_data.py` in the same change; the loader rejects silent
byte drift.
