# Stage L-1 synthetic source fixture

This directory is a **metadata-only** Stage L-1 source fixture plus a handful of
tiny **self-authored synthetic byte files**.  It contains **no real Reactome,
SGD or ontology bytes and no slices of real releases** (design §4: a committed
fixture must be self-authored or explicitly redistributable; an official large
file may not be sliced into a fixture).

The fixture exercises the strict `cytoweave.stage_l.source_lock/v1` schema:

- `source_lock.json` — a synthetic lock whose `fixture_file` fields bind the
  committed byte files and whose digests must match exactly;
- `manifest.json` — flat fixture manifest with the byte count and SHA-256 of
  every member (manifest.json cannot hash itself);
- `reactome_pathways_sample.tsv`, `reactome_relations_sample.tsv`,
  `sgd_phenotype_sample.tsv`, `synthetic_ontology_terms.obo` — fabricated,
  clearly labelled rows with synthetic `*-SYN-*` identifiers;
- this `README.md`.

Every source availability is `synthetic`, every URL uses the reserved
`fixture://` scheme, and one metadata-only entry demonstrates how an
explicitly **unverified** license/availability record must be carried (with
`local_only: true` and `redistribution: unknown`).

Regenerate/verify offline:

```bash
python3 tools/data/stage_l_sources.py --check --offline --fixture
python3 tools/data/stage_l_sources.py --write-fixture tests/fixtures/stage_l_sources --force
```

No network is used by either command.
