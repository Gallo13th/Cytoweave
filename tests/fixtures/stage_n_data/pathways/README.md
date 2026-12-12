# Stage N-1 ERK pathway/feature synthetic fixture

Self-authored deterministic synthetic data, CC0 1.0.  It contains **no**
DepMap, CCLE or PRISM bytes; cell lines, mutations, expression values and
copy numbers are synthetic.  The module structure and parameter registry
tables are pinned snapshots of `cytoweave.stage_n_pathways` so a silent
structural drift fails the tests.

Semantics: missing values use the token `NA` and are never zero-filled;
mutation absence means `not_called_mutated`; hotspot calls are re-derived
from the frozen registry and a declared `hotspot` value that disagrees is
rejected; expression z-scores use the declared cohort population standard
deviation (`ddof=0`).

Declared counts: 10 cell lines, 10 mutation rows (8 hotspot), 70 expression rows (1 missing), 70 copy-number rows (1 missing), 6 nodes, 6 edges, 20 parameters, 11 example activity coefficients.

Regenerate deterministically from the repository root:

```bash
PYTHONPATH=src python3 -c "from cytoweave.stage_n_pathways import write_synthetic_fixture; write_synthetic_fixture(force=True)"
PYTHONPATH=src python3 -m pytest -q tests/test_stage_n_pathways.py
```

A deliberate regeneration must update the pinned digests in
`tests/test_stage_n_pathways.py` in the same change; the loader rejects
silent byte drift.
