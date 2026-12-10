# Stage K-1 synthetic data fixture

This directory is a **self-authored, deterministic, CC0 synthetic fixture** for
the Stage K-1 relative data ingestion and rebuild layer.  It contains **no real
data bytes, no third-party tables, no spectra and no intensity values derived
from a real dataset**, and it is produced without any network access.

The only real-world content is `panel.tsv`: the frozen relative panel of
`docs/design/stage-k-relative-data-discovery.md` §3, which carries public
UniProt accession/position metadata (EGFR, SHC1, MAPK1, MAPK3, GAB1, PTPN11,
CBL, PLCG1) and the design's declared use/caveat strings.  No measurement of
those proteins is included.

Rebuild or verify the fixture from the repository root:

```bash
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --check --synthetic
PYTHONPATH=src python3 tools/data/stage_k_rebuild.py --synthetic --force   # maintainer rebuild
```

A deliberate regeneration must update the pinned digests in
`tests/test_stage_k_data.py` in the same change.  The loader rejects any silent
byte change, undeclared member, non-flat member or tampered input table.

Fixture inputs: `panel.tsv`, `synthetic_peptides.tsv`, `synthetic_sample_key.tsv`.
Rebuilt deterministic products: `sample_map.tsv`, `normalized_panel.tsv`,
`site_observations.tsv`, `exclusions.tsv`, `qc_manifest.json`, `source_lock.json`.
`manifest.json` records every member's role, schema, byte count and SHA-256.
