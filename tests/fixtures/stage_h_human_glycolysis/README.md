# Stage H human glycolysis fixtures — HK → GPI → PFK cytosol slice

Fixed, offline-verifiable structure/evidence fixtures for the first Stage H
executable slice: the **deliberately discontinuous** human (taxon 9606) cytosol
entry segment

```
Glc --(HK1-anchored HK reaction)--> G6P --(GPI)--> F6P --(PFK)--> F16BP
```

with ATP/ADP/AMP/Pi declared as buffered currency pools and F16BP as an explicit
boundary sink. This is **not** complete glycolysis: PFK does not consume the PK
substrate and the aldolase/TPI/GAPDH/PGK steps are absent. No reaction is
inferred, added or closed to make the slice look continuous.

Design basis: `docs/design/stage-h-executable-pathways.md` §2, §7, §11 and
`docs/data-sources.md`. Task: Stage H-2.

## Files

| File | Content |
|---|---|
| `reactome_snapshot.json` | Normal human cytosol Reactome release-98 reaction records `R-HSA-70420.7` (HK), `R-HSA-70471.6` (GPI forward), `R-HSA-70467.8` (PFK) plus `R-HSA-70475.6` (GPI reverse) as an **evidence-only** direction cross-check; explicit `direction` per record; `catalystActivity`/`regulatedBy` retained as source evidence and structurally enriched from dedicated Content Service sub-records (versioned catalyst entity, GO molecular function/EC, active units, signed regulations with versioned regulator); pathway membership of `R-HSA-70171.10`; `KEEP_FIELDS`-only record projection; minimal `participant_entities` ChEBI projection. |
| `rhea_snapshot.json` | Human Rhea 2026_04 directional records `RHEA:17826` / `RHEA:11817` / `RHEA:16110` / `RHEA:11818`, their reversible masters (`RHEA:17825`, `RHEA:11816`, `RHEA:16109`) and bidirectional records (`RHEA:17828`, `RHEA:11819`, `RHEA:16112`); equations, participants with integer coefficients, participant mapping; UniProt 2026_04 human enzymes HK1 `P19367` (entry 264), GPI `P06744` (entry 256), PFKM `P08237` (entry 255) with evidence codes; exact ChEBI entity map for Glc/G6P/F6P/F16BP/ATP/ADP/AMP/Pi. |
| `regulation_evidence.json` | Curated **evidence-only** regulation edges: HK1 G6P product inhibition, HK1 phosphate relief of that inhibition, PFK1 ATP allosteric inhibition, PFK1 AMP allosteric activation — each with PMID/DOI, title/journal/year metadata, enzyme isoform scope, species, conditions (with unknown fields explicitly `not_extracted`), evidence class, short curation note and pending-review status. No rates, no Km/Ki/Vmax, no article text. |
| `snapshot.json` | Fixture manifest: every source URL, release, retrieval date, license, byte length and SHA-256, the excluded-regulation ledger, the claim boundary and readiness flags. |
| `source/` | Committed raw/minimal-projection source documents with digests (25 files: 15 Reactome including the 8 catalyst/regulation sub-records, 10 Rhea/UniProt). The Rhea CC BY 4.0 license text is retained verbatim (only the per-request Cloudflare challenge is stripped). Full upstream downloads are **not** redistributed. |

## Source releases, licenses and attribution

| Source | Release | License | Attribution |
|---|---|---|---|
| [Reactome Content Service](https://reactome.org/ContentService/) | 98 | [CC0 1.0](https://reactome.org/license) (data content) | Reactome data content is distributed under CC0 1.0; the selected-field projection is a minimal deterministic subset. |
| [Rhea](https://www.rhea-db.org/) | 2026_04 (2026-11-04) | [CC BY 4.0](https://www.rhea-db.org/help/license-disclaimer) | Rhea reaction structure is distributed under CC BY 4.0; the license document is retained in `source/rhea_license.html`. |
| [UniProtKB](https://www.uniprot.org/) | 2026_04 (2026-11-04) | [CC BY 4.0](https://www.uniprot.org/help/license) | UniProtKB enzyme annotations; only a minimal reviewed-entry evidence projection is committed (the full entry JSON is not redistributed, and its acquisition-time SHA-256 is recorded inside the projection). |
| [ChEBI](https://www.ebi.ac.uk/chebi/) | identifiers resolved at retrieval time | [CC BY 4.0](https://www.ebi.ac.uk/chebi/aboutChebiForward.do) | ChEBI identifiers/labels only. |
| PubMed / publisher DOI | citation metadata | citation metadata only; no article text is redistributed | PMIDs 9493266, 10387081, 39183237, 33141153; titles/journals/years/DOIs only. |

Third-party attribution notices are also recorded in the repository-level
`NOTICE` when the maintainer integrates this fixture set.

## Scientific boundaries

- **No kinetics.** The fixture set contains reaction structure, direction,
  entity identity, enzyme evidence and evidence-only regulation citations only.
  It contains no kinetic parameters, rates, fluxes, concentrations or
  observational measurements. `simulate_ready=false`, `fit_ready=false`,
  `identify_ready=false`, G4 `NO_GO`; a deterministic simulation requires an
  independent, versioned kinetic overlay (Stage H-3).
- **Isoform honesty.** The Reactome HK catalyst is an unresolved
  HK1/HK2/HK3/GCK/HKDC1 aggregate and the PFK catalyst an unresolved PFK
  tetramer. UniProt evidence is anchored to HK1 (`P19367`) and PFKM (`P08237`) as
  *evidence anchors only*; no single isoform is silently assigned to the
  aggregate. The regulation edges record isoform-specific direction (for AMP,
  PFK-L/PFK-P activation but PFK-M slight inhibition) and therefore cannot become
  one generic rate law without an explicit isoform scope.
- **Exact identity, declared exceptions.** Eight canonical pools have exact
  ChEBI identities. The Rhea HK product `CHEBI:61548` (anomer-unspecified
  D-glucose 6-phosphate) is **not** identical to the Reactome/GPI alpha-anomer
  `CHEBI:58225`; the correspondence is declared as `pool_equivalence_not_exact`
  for equation cross-checking only. The proton `CHEBI:15378` is explicitly
  excluded and treated as buffered — no pH dynamics are claimed.
- **No KEGG or observational payload.** No KEGG reaction graph, no KEGG-derived
  data and no observational (e.g. 10x/PXD/PLOS) payload is present.
- **Review status.** Regulation edges are `curated_evidence_only_pending_maintainer_review`;
  a maintainer must review them (and extract temperature/pH/buffer conditions)
  before any overlay uses them.

## Regeneration (maintainer only; uses network)

Run from the repository root, in this order:

```bash
python3 tools/data/make_stage_h_reactome_snapshot.py --force
python3 tools/data/make_stage_h_rhea_snapshot.py --force
```

The builders are deterministic (sorted JSON, fixed `retrieved_at=2026-12-09`),
validate every fetched byte/release/version against pinned expectations, print
all digests, and refuse to overwrite existing fixture bytes unless `--force` is
passed. The Rhea builder writes `snapshot.json` last and cross-checks the
Reactome fixture and `regulation_evidence.json`.

`regulation_evidence.json` is curated by hand (it is not fetched) and must be
present before the Rhea builder runs. Because the committed bytes are pinned in
`tools/verify/verify_stage_h_fixtures.py` (`PINNED_SHA256`), any intentional
rebuild must update those pins in the same commit and re-run:

```bash
PYTHONPATH=src python3 tools/verify/verify_stage_h_fixtures.py
```

The verifier is fully offline (stdlib only); CI must never call the builders.

## Adapter schema note

`reactome_snapshot.json` uses the existing `cytoweave.reactome.snapshot/v1`
envelope with additive Stage H fields (`direction` on every record, enriched
`catalystActivity`/`regulatedBy` nested evidence, plus
`evidence_enrichment`/`slice`/`pathway`/`participant_entities` blocks). The
enrichment is a projection of separate Content Service sub-records, not of the
reaction response alone; every enriched object records its own source URL and
response digest. `rhea_snapshot.json` uses the
existing `cytoweave.rhea.snapshot/v1` envelope with additive direction/master,
participant-mapping, entity-map role and cross-source-correspondence fields.
Existing Stage E fixtures are untouched; the Stage H-1 adapter work owns the
runtime interpretation of the additive fields.
