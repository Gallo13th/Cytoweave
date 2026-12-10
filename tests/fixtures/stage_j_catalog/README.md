# Stage J-1 catalog fixture (metadata only)

This directory is **not data**.  It is a small, self-authored, deterministic
metadata projection used to exercise the Stage J-1 desk-review schema
(`src/cytoweave/stage_j_catalog.py`) and the controlled acquisition CLI
(`tools/data/stage_j_acquire.py`).

| file | role | content |
|---|---|---|
| `manifest.json` | fixture manifest | SHA-256 and byte length for every file |
| `catalog_review.json` | primary desk review | PXD003660 priority review plus PXD044049, GSE50107 and ST003260 metadata projections; eight ordered G4 blockers; `decision=NO_GO`; `g4_evaluated=false` |
| `synthetic_catalog.json` | synthetic review | self-authored synthetic catalog used only to check the schema and CLI stop condition |
| `README.md` | documentation | this file |

What is deliberately absent:

* no raw spectra, mzTab/peptide tables, RPPA tables, lipid tables, processed
  matrices or any other data payload;
* no downloaded archive bytes and no content hashes of third-party files -- the
  declared byte counts are the *nominal* sizes from archive listings;
* no `G4AdmissionReport`, G4 check array, G4 count, evidence digest or
  calibration anchor.  The eight blocker IDs are the canonical G4 vocabulary,
  but a J-1 desk review never runs the gate.

The review was compiled on 2026-12-10 from project APIs, file listings, SOFT
metadata, HEAD responses and publication methods.  The authoritative provenance
and the per-blocker evidence-completion plan live in
`docs/design/stage-j-real-data-recovery.md` §1 and §4.

Every file is deterministic UTF-8 JSON/Markdown.  A deliberate edit must
regenerate `manifest.json` SHA-256/byte pins in the same change; the loader
rejects any silent byte change, undeclared file, nested directory or
non-JSON/Markdown member.
