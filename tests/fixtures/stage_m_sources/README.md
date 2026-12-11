# Stage M-1 synthetic source fixture

This directory is the **offline source-lock fixture** for Stage M-1: public
release metadata plus tiny **self-authored synthetic byte files**.  It contains
**no DepMap, CCLE or PRISM data bytes and no slices of those releases** (design
§2: the full matrices are local-only; the repository commits only the lock, the
preregistered claim table, synthetic samples and the builder).

Contents:

- `source_lock.json` -- strict `cytoweave.stage_m.source_lock/v1` lock.  The six
  design §2 sources (DepMap Public 19Q4 v3 bundle, RNA expression, copy number,
  mutation, PRISM Repurposing 19Q4 v4 and the excluded CCLE RPPA matrix) carry
  their fixed release/byte/counts/license metadata.  SHA-256 values are `null`
  and explicitly listed as `unverified` until an opted-in download measures
  them; the RPPA license stays unverified and NOT inherited.
- `literature_claims.json` -- frozen
  `cytoweave.stage_m.literature_claim_table/v1` with the seven design §3 claims
  (BRAF V600E -> BRAF/MEK, EGFR mutation -> EGFR TKI, ERBB2 amplification ->
  HER2 inhibitor, KRAS mutation -> MEK-inhibitor resistance, ALK fusion ->
  crizotinib, tissue/lineage confounder).  Every claim declares
  `drug_absent_policy = UNADJUDICATED` and no substitution.  Two brief-supplied
  PMIDs (15118113, 23714689) are flagged as mismatches with verified
  replacements instead of being silently accepted.
- `synthetic_depmap_expression_sample.tsv`,
  `synthetic_depmap_mutation_sample.tsv`,
  `synthetic_prism_response_sample.tsv`, `synthetic_lineage_sample.tsv` --
  fabricated, clearly labelled rows with `SYN-*` identifiers bound by the lock
  as synthetic sample sources;
- `manifest.json` -- flat fixture manifest with the byte count and SHA-256 of
  every member (manifest.json cannot hash itself);
- this `README.md`.

Regenerate/verify offline:

```bash
python3 tools/data/stage_m_sources.py --check --offline --fixture
python3 tools/data/stage_m_sources.py --write-fixture tests/fixtures/stage_m_sources --force
```

No network is used by either command.
