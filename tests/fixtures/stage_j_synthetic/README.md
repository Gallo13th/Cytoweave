# Stage J-3 synthetic panel fixture (self-authored, CC0)

This directory is **not data**.  It is a small, deterministic, self-authored
synthetic panel used to exercise the Stage J-3 mechanism model and the future
J-4 candidate-comparison layer (`src/cytoweave/stage_j_model.py`).  It contains
no measured spectra, no processed matrices, no third-party bytes, no real
accessions and no network-derived material.  Every number is generated from the
fixed declared truth in `parameters.json` by
`tools/data/make_stage_j_synthetic.py`.

| file | role | content |
|---|---|---|
| `manifest.json` | fixture manifest | SHA-256/byte pins for every member, declared counts, generating truth, pre-registration binding |
| `parameters.json` | parameter declaration | shared/input/mechanism parameters with units, bounds, truth sets for J-M0..J-M3 |
| `design.json` | design declaration | arms/events, separately declared second and minute grids, biological blocks/splits, total anchors, response curves and observation operators |
| `preregistration.json` | frozen pre-registration | synthetic-only rehearsal record; `target_fit_started_at = null`; no G4 evaluation and no real-data readiness |
| `calibration.json` | synthetic calibration | one exact self-authored standard curve per analyte x batch, LOD/LOQ, linear range and declared curve uncertainty |
| `observations.tsv` | long readings table | 1224 readouts, 270 lysate samples, one row per (sample, analyte) |
| `README.md` | documentation | this file |

Declared panel summary: 6 arms (matched vehicle, 0.4/2/20 nM EGF,
20 nM EGF + MEK inhibitor, 20 nM EGF + ERK inhibitor), 2 separately
declared grids (0-10-...-80 s and 0-1-2-4-8-12 min), 3
independent biological culture blocks (two training, one holdout), and
8 observation operators (four anchored active-fraction
readouts and four total-protein anchors).

The measurement model is the declared Stage I lognormal convention applied to
the Stage J anchor operators `h_j(x) = f_j(T_j*x)`:
`log Y ~ Normal(log h(X) + b_batch, sigma^2)`, with left censoring at a declared
detection limit and technical missingness excluded (never imputed).  The
declared batch log intercepts sum to zero.

Regenerate or verify from the repository root:

```bash
PYTHONPATH=src python3 tools/data/make_stage_j_synthetic.py --check
PYTHONPATH=src python3 tools/data/make_stage_j_synthetic.py --force   # explicit maintainer rebuild
```

A deliberate regeneration must update the manifest SHA-256 pins in the same
change; the loader rejects any silent byte change, undeclared file, nested
directory, wrong unit conversion or tampered observation table.
