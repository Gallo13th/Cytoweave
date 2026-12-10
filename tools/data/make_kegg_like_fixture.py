"""Build the project-authored, CC0 KEGG-*like* synthetic fixture bundle.

The fixture contains no real KEGG records, no real KEGG identifiers and no
network-derived material.  It exists only to exercise the local-only KEGG E4
adapter contract deterministically.  Run from the repository root:

    python3 tools/data/make_kegg_like_fixture.py --output /tmp/kegg_like_cc0

Without ``--output`` the canonical fixture directory is rebuilt only when it
does not exist yet (use ``--force`` for an explicit maintainer rebuild).  The
builder refuses to overwrite any other fixture directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = ROOT / "tests" / "fixtures" / "kegg_like_cc0"
sys.path.insert(0, str(ROOT / "src"))

from cytoweave.kegg_source import (  # noqa: E402  (path bootstrap above)
    PROJECTION_SCHEMA,
    SCHEMA,
    TABLE_SCHEMAS,
    adapt_kegg_snapshot,
    load_kegg_bundle,
)


RELEASE = "kegg-like-cc0-2026.12"
RETRIEVED_AT = "2026-12-09"
LICENSE_ID = "CC0-1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
ORGANISM = {
    "code": "syn",
    "name": "Cytoweave synthetic glycolysis-like test organism (project-authored)",
    "taxon_id": None,
}
PATHWAY_IDS = ("SYN-PW-01",)
ENTITY_MAP_DECLARATION = {"version": "kegg-like-cc0-entity-map-v1", "source": "kegg_like_cc0"}

#: Rows are declared in the documented column order and written in this order.
TABLES: dict[str, tuple[tuple[str, ...], ...]] = {
    "pathway.tsv": (
        ("SYN-PW-01", "Synthetic glycolysis-like entry slice (project-authored CC0)", "syn", ""),
    ),
    "compound.tsv": (
        ("SYN-C1", "D-glucose-like substrate (synthetic label)", "compound", "cytosol", "0", ""),
        ("SYN-C2", "glucose-6-phosphate-like product (synthetic label)", "compound", "cytosol", "0", ""),
        ("SYN-C3", "fructose-6-phosphate-like intermediate (synthetic label)", "compound", "cytosol", "0", ""),
        ("SYN-C4", "ATP-like currency metabolite (synthetic label)", "compound", "cytosol", "1", ""),
        ("SYN-C5", "ADP-like currency metabolite (synthetic label)", "compound", "cytosol", "1", ""),
        ("SYN-C6", "fructose-1,6-bisphosphate-like product (synthetic label)", "compound", "cytosol", "0", ""),
        ("SYN-C7", "declared bystander metabolite (never a reaction participant)", "compound", "cytosol", "0", ""),
    ),
    "reaction.tsv": (
        (
            "SYN-R1", "SYN-C1 + SYN-C4 -> SYN-C2 + SYN-C5", "left-to-right", "cytosol", "0",
            "SYN-PW-01", "present", "2.7.1.1", "", "", "", "evidence_only",
        ),
        (
            "SYN-R2", "SYN-C2 <=> SYN-C3", "left-to-right", "cytosol", "0",
            "SYN-PW-01", "present", "5.3.1.9", "", "", "", "evidence_only",
        ),
        (
            "SYN-R3", "SYN-C3 + SYN-C4 -> SYN-C6 + SYN-C5", "left-to-right", "cytosol", "0",
            "SYN-PW-01", "present", "2.7.1.11", "", "", "", "evidence_only",
        ),
    ),
    "participant.tsv": (
        ("SYN-R1", "reactant", "SYN-C1", "substrate", "1"),
        ("SYN-R1", "reactant", "SYN-C4", "currency", "1"),
        ("SYN-R1", "product", "SYN-C2", "product", "1"),
        ("SYN-R1", "product", "SYN-C5", "currency", "1"),
        ("SYN-R2", "reactant", "SYN-C2", "substrate", "1"),
        ("SYN-R2", "product", "SYN-C3", "product", "1"),
        ("SYN-R3", "reactant", "SYN-C3", "substrate", "1"),
        ("SYN-R3", "reactant", "SYN-C4", "currency", "1"),
        ("SYN-R3", "product", "SYN-C6", "product", "1"),
        ("SYN-R3", "product", "SYN-C5", "currency", "1"),
    ),
    "enzyme.tsv": (
        (
            "SYN-R1", "SYN-E1", "2.7.1.1", "SYNG1",
            "project-authored synthetic enzyme evidence for adapter contract tests (not a measurement)",
            "synthetic_unreviewed",
        ),
        (
            "SYN-R2", "SYN-E2", "5.3.1.9", "SYNG2",
            "project-authored synthetic enzyme evidence for adapter contract tests (not a measurement)",
            "synthetic_unreviewed",
        ),
        (
            "SYN-R3", "SYN-E3", "2.7.1.11", "SYNG3",
            "project-authored synthetic enzyme evidence for adapter contract tests (not a measurement)",
            "synthetic_unreviewed",
        ),
    ),
    "entity_map.tsv": (
        ("SYN-C1", "Glc", "exact", "project-authored synthetic exact map SYN-C1 -> Glc (no real KEGG record involved)"),
        ("SYN-C2", "G6P", "exact", "project-authored synthetic exact map SYN-C2 -> G6P (no real KEGG record involved)"),
        ("SYN-C3", "F6P", "exact", "project-authored synthetic exact map SYN-C3 -> F6P (no real KEGG record involved)"),
        ("SYN-C4", "ATP", "exact", "project-authored synthetic exact map SYN-C4 -> ATP (no real KEGG record involved)"),
        ("SYN-C5", "ADP", "exact", "project-authored synthetic exact map SYN-C5 -> ADP (no real KEGG record involved)"),
        ("SYN-C6", "F16BP", "exact", "project-authored synthetic exact map SYN-C6 -> F16BP (no real KEGG record involved)"),
    ),
    "regulation.tsv": (
        (
            "SYN-R1", "SYN-C2", "inhibition",
            "project-authored synthetic evidence-only arc (product-like inhibition); kept as evidence, "
            "never converted into a rate law",
        ),
        (
            "SYN-R3", "SYN-C4", "inhibition",
            "project-authored synthetic evidence-only arc (substrate-like inhibition); kept as evidence, "
            "never converted into a rate law",
        ),
    ),
}

NOTES = (
    "This bundle is project-authored synthetic data licensed CC0 1.0; it contains no real KEGG "
    "records, identifiers or derived content and must never be presented as real KEGG support.",
    "It is a KEGG-like schema fixture for the local-only adapter contract: exact entity mappings, "
    "explicit reaction direction, closed single compartment, honest enzyme/EC evidence and "
    "evidence-only regulation arcs.",
    "No kinetic overlay is included; the structural adapter returns kinetic_overlay_required=true "
    "and simulate_ready=false.",
)


def table_bytes(alias: str) -> bytes:
    """Render one deterministic LF-terminated TSV payload."""

    _schema, columns = TABLE_SCHEMAS[alias]
    lines = ["\t".join(columns)]
    rows = TABLES[alias]
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"{alias}: row has {len(row)} cells, expected {len(columns)}")
        lines.append("\t".join(row))
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_payload() -> dict[str, bytes]:
    payload = {alias: table_bytes(alias) for alias in TABLES}
    files = {}
    for alias, raw in sorted(payload.items()):
        table_schema, _columns = TABLE_SCHEMAS[alias]
        files[alias] = {
            "schema": table_schema,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    manifest = {
        "schema": SCHEMA,
        "release": RELEASE,
        "bundle_kind": "synthetic_cc0",
        "source": (
            "Project-authored synthetic KEGG-like fixture for adapter contract tests; no real KEGG "
            "records are present."
        ),
        "retrieved_at": RETRIEVED_AT,
        "contains_real_kegg_data": False,
        "license": {"id": LICENSE_ID, "acknowledged": True, "url": LICENSE_URL},
        "organism": dict(ORGANISM),
        "pathway_ids": list(PATHWAY_IDS),
        "projection": PROJECTION_SCHEMA,
        "entity_map": dict(ENTITY_MAP_DECLARATION),
        "files": files,
        "notes": list(NOTES),
    }
    payload["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    return payload


def write_bundle(target: Path, *, force: bool) -> str:
    payload = build_payload()
    if target.exists() and any(target.iterdir()) and not force:
        raise SystemExit(
            f"refusing to overwrite existing non-empty bundle {target}; pass --force for an explicit rebuild"
        )
    target.mkdir(parents=True, exist_ok=True)
    for name, raw in sorted(payload.items()):
        (target / name).write_bytes(raw)
    return hashlib.sha256(payload["manifest.json"]).hexdigest()


def self_check(target: Path, digest: str) -> dict[str, object]:
    snapshot = load_kegg_bundle(target, expected_release=RELEASE, expected_digest=digest)
    result = adapt_kegg_snapshot(
        snapshot,
        module_id="kegg_like_glycolysis_slice",
        module_version="1.0.0",
        variable_unit="mM",
    )
    if not result.report.module_ready or result.module is None or result.projection is None:
        raise SystemExit(f"generated bundle did not adapt: {[item.code for item in result.report.blocking_conflicts]}")
    if result.report.readiness["simulate_ready"] or not result.report.kinetic_overlay_required:
        raise SystemExit("generated bundle must be structure-only (simulate_ready false)")
    return {
        "path": str(target),
        "manifest_sha256": digest,
        "files": sorted(payload_name for payload_name in build_payload()),
        "compounds": len(snapshot.compounds),
        "reactions": len(snapshot.reactions),
        "regulation_arcs": len(snapshot.regulation_arcs),
        "module_ready": result.report.module_ready,
        "simulate_ready": result.report.readiness["simulate_ready"],
        "module_digest": result.report.module_digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true", help="build into a temporary copy and verify")
    arguments = parser.parse_args(argv)
    target = arguments.output
    digest = write_bundle(target, force=arguments.force)
    print(json.dumps(self_check(target, digest), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
