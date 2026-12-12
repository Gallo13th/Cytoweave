# Stage O-2 synthetic module-graph fixture (CC0-1.0)

This directory is a **self-authored deterministic fixture**, not a data extract.

- It freezes the four Stage O module graphs (ERK/MAPK reusing the six-node /
  six-edge Stage N-1 structure, PI3K/AKT, CDK4/6-RB1 and DNA-damage/apoptosis),
  the parameter registry (fixed/fit/derived), the cell-line input mapping, the
  synthetic cell-line profiles and the drug MOA/target adjudication table.
- No DepMap, CCLE, PRISM or Reactome file bytes are included or redistributed.
  Reactome identifiers are the design document's entry locators; the fixture
  declares them as unresolved design pointers, not as a resolved catalog claim.
- All cell-line identifiers (`ACH-9xxxxx`) and drug identifiers (`SYN-...`,
  `BRD-K9xxxxxx`) are synthetic. No real PRISM row is cut or relabelled.
- Everything is decided offline: `network_used=false`, no response column is
  read, no scale is re-estimated and no parameter is fitted here.
- `UNADJUDICATED` drugs are kept in the table with explicit reason codes so the
  exclusion is auditable; they never produce a sensitivity value.
- The manifest pins each member's bytes and SHA-256 plus the declared counts.
  Regenerating the fixture requires re-pinning the digests in
  `tests/test_stage_o_graph.py` in the same change.
