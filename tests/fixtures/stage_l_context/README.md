# Stage L-3 ontology projection fixture

Self-authored, deterministic, CC0-1.0 metadata fixture for the Stage L-3 cell
context and superclass registry
(design `docs/design/stage-l-pathway-catalog-and-cell-superclasses.md` §2.3, §5).

This fixture lets offline CI exercise the ontology projection loader and the
`CellContextSpec` validation rules without downloading or redistributing a Cell
Ontology (CL), Uberon or Cell Line Ontology (CLO) release.  No real ontology
release bytes are present and the fixture is not a curated biological resource.

## Synthetic identifiers

CL, CLO and Uberon term identifiers in `terms.json` use a reserved synthetic
`9xxxxxx` range, except `CL:0000000`, which is used only as the non-specific
schema placeholder named by the design.  They are fixture placeholders and must
never be read as real accessions or used as biological evidence.

`CYTOWEAVE:fungal_cell` and `CYTOWEAVE:yeast_cell` are internally named
Cytoweave scope identifiers: CL has no reviewed fungal/yeast cell term in this
projection, so the pilot superclass stays `ontology_mapping=unresolved` instead
of fabricating a CL accession.  Translating it to a real ontology release
requires a reviewed L-1 source update and a schema/fixture version bump.

## Contents

* `terms.json` - 10 frozen CL/CLO/Uberon/internal terms with stable IDs,
  labels, parent links and taxon scopes.
* `manifest.json` - fixture identity, per-ontology version/license/attribution,
  term counts, SHA-256 of every member and the synthetic/offline claims.
* `README.md` - this file.

Fixture bytes are pinned by `tests/test_stage_l_context.py`; regenerate with
`cytoweave.stage_l_context.write_fixture()` and review the digest change.
