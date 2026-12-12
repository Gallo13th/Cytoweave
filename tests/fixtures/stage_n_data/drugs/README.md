# Stage N-1 PRISM-schema synthetic fixture

Self-authored deterministic synthetic data, CC0 1.0.  It contains **no**
PRISM or DepMap bytes; broad ids, drug names and doses are synthetic.
The tables mirror the PRISM secondary-screen treatment-info and
dose-response column schemas so the strict real-data loaders and the
RAF/MEK classification policy are exercised offline.

Semantics: missing values use `NA` and are never zero-filled; a drug with
no MOA is `UNADJUDICATED` (targets never classify on their own); a drug
with an MOA unrelated to RAF/MEK is `NOT_MODULE`; a classified drug with
no dose-response rows is `UNADJUDICATED` with `no_dose_response_data`.

Declared counts: 33 treatment rows over 11 drugs, 60 dose-response rows over 10 drugs and 6 cell lines; 7 classified RAF/MEK drugs (6 adjudicated, 1 unadjudicated); 2 unannotated drugs, 2 not-module drugs.

Regenerate deterministically from the repository root:

```bash
PYTHONPATH=src python3 -c "from cytoweave.stage_n_drugs import write_synthetic_fixture; write_synthetic_fixture(force=True)"
PYTHONPATH=src python3 -m pytest -q tests/test_stage_n_drugs.py
```

A deliberate regeneration must update the pinned digests in
`tests/test_stage_n_drugs.py` in the same change; the loader rejects
silent byte drift.
