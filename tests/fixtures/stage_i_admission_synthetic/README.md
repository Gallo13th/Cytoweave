# Stage I-4 G4 admission synthetic checklist

This directory is **not real data**.  It is a small, self-authored, fully
synthetic checklist used to exercise the G4 real-data admission gate in
`src/cytoweave/stage_i_admission.py`.  The evidence bytes (analyte ranges,
preregistration block, structure/kinetics/assay/overlay records) are invented to
be internally consistent and deterministic; they do not describe any organism,
experiment or public dataset.  Everything here is released under CC0 1.0 and is
safe to redistribute.

Layout (one strict `manifest.json` plus relative `evidence/` files per variant):

| variant | intended gate result | purpose |
|---|---|---|
| `complete/` | `GO`, all eight checks `PASS` | positive branch: bytes/license, one reviewed context, physical time, executable interventions, nested replicates, covered calibration, pre-fit SHA-bound preregistration, separated evidence layers |
| `partial/` | `NO_GO` | missing/unverifiable items across many checks: pending license terms, no batch table, missing time role, `target_only` arm, overlapping split, no calibration, post-fit preregistration, missing kinetics layer |
| `tampered/` | `NO_GO` | one undeclared trailing byte in the pinned raw source, so the declared byte length and SHA-256 no longer match |
| `cross-context/` | `NO_GO` | one exact-map record belongs to another taxon and cell context, so stitching is refused |

Constraints the checklist deliberately keeps:

* every evidence path is relative to `manifest.json` (no local absolute path);
* every source file declares one fixed version, an effective license and an
  explicit `local_only` / `deterministic_fixture` distribution decision;
* the taxonomy/cell context is a single human (`taxon 9606`, `MCF-10A`) context;
  the cross-context variant is negative evidence and is never merged;
* the manifest is schema-valid in every variant -- *missing evidence* is
  represented by a declared-but-absent item (for example `null`), so the gate
  reports `NO_GO` with a blocker/remedy instead of raising a schema error.

The digests of the complete checklist are pinned by
`tools/verify/verify_stage_i_admission.py` and by
`tests/test_stage_i_admission.py`.  A deliberate regeneration must update those
pins in the same change; the tests exercise the canonical fixture digests, the
negative variants and the verifier exit codes (`0` GO, `3` NO_GO, `2`
schema/drift).
