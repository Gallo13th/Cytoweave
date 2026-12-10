# Stage K-3 incomplete EGFR network and relative benchmark fixture (self-authored, CC0)

This directory is **not data**.  It is a small, deterministic, self-authored
synthetic fixture used to exercise the Stage K-3 incomplete EGFR network model,
the relative pY observation model and the future K-4 relative-admission and
candidate-comparison layer (`src/cytoweave/stage_k_model.py`).  It contains no
measured spectra, no processed matrices, no third-party bytes, no real
accessions and no network-derived material.  Every number is generated from the
fixed declared truth in `network.json` by the deterministic generator in this
module.

| file | role | content |
|---|---|---|
| `manifest.json` | fixture manifest | SHA-256/byte pins, declared counts, generating truth, digest bindings |
| `network.json` | network declaration | pools, sites, gauges, parameters with units/bounds/truth, candidates/structures, controls, benchmarks, negative controls, separability ledger |
| `validation_edges.tsv` | frozen validation edges | one row per directed record of E01-E09 with sign, Reactome id, PMID, species, compartment, evidence context, direct/effective semantics, mapping fold and scoring role |
| `training_view.json` | masked training view | public skeleton/competitors, equal-weight candidates and the masked hidden-edge fields; the E05 truth is not present |
| `samples.tsv` | sample table | 30 anonymous synthetic lysate samples (5 x 6 design), baseline matching, batch, residual layer offset and declared split |
| `observations.tsv` | relative panel | 1248 log2 fold-change rows over 6 synthetic benchmarks with preserved missing/censoring statuses |
| `README.md` | documentation | this file |

Declared panel summary: 11 effective pools, 9 pY
sites, 8 candidates, 9 fitted structures
(K-M7 pre-registers two alternatives), 6 synthetic
benchmarks (recoverable hidden feedback, no feedback, reverse direction, wrong
sign, observation equivalent and gauge equivalent) and the N0/N1 negative
controls.  The observation model is the declared relative form
`y = beta*(h(z(t)) - h(z(0))) + u + eps` with `y` a log2 fold change against the
matched untreated baseline, one registered gauge reference per state family and
`z -> c*z, beta -> beta/c` as the declared exact gauge equivalence.  Censoring and
missingness are preserved verbatim; nothing is zero-filled or imputed.

Regenerate or verify from the repository root:

```python
from cytoweave.stage_k_model import check_fixture, write_fixture
report = check_fixture()          # byte-for-byte rebuild check, never writes
write_fixture()                   # explicit maintainer rebuild
```

A deliberate regeneration must update the manifest SHA-256 pins and the pinned
digests in `tests/test_stage_k_model.py` in the same change; the loader rejects
any silent byte change, undeclared file, nested directory or tampered table.
