"""Verify every versioned real-data fixture and its cross-fixture provenance.

This offline gate verifies local subset bytes through the real adapters, checks
that full-source SHA-256 declarations are present and consistent, checks CITE-seq
barcode pairing, and loads every pinned Reactome release-98 snapshot. It does not
claim that remote full-source bytes are present locally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import cytoweave as cw


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
COUNT_FIXTURES = (
    "pbmc_1k_v3_subset",
    "pbmc_1k_protein_v3_gex_subset",
    "pbmc_1k_protein_v3_adt_subset",
)
INTENSITY_FIXTURES = (
    "pxd006847_proteome_subset",
    "plos_biology_metabolome_subset",
    "stage_e_demo_proteome_subset",
    "stage_e_demo_metabolome_subset",
    "plos_biology_metabolome_time_subset",
)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def manifest_for(path: Path) -> dict:
    manifest = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
    for section in ("source_files", "subset_files"):
        entries = manifest.get(section)
        assert isinstance(entries, dict) and entries, (path.name, section)
        for name, entry in entries.items():
            digest = entry.get("sha256")
            assert isinstance(digest, str) and SHA256.fullmatch(digest), (path.name, section, name, digest)
    for name, entry in manifest["subset_files"].items():
        actual = hashlib.sha256((path / name).read_bytes()).hexdigest()
        assert actual == entry["sha256"], (path.name, name, entry["sha256"], actual)
    return manifest


def main() -> None:
    manifests = {}
    for name in COUNT_FIXTURES:
        path = FIXTURES / name
        manifests[name] = manifest_for(path)
        snapshot = cw.load_10x_snapshot(path)
        matrix = cw.read_10x_matrix(path, snapshot)
        assert matrix.shape == (snapshot.dimensions["features"], snapshot.dimensions["barcodes"])

    for name in INTENSITY_FIXTURES:
        path = FIXTURES / name
        manifests[name] = manifest_for(path)
        snapshot = cw.load_intensity_table_snapshot(path)
        table = cw.read_intensity_table(path, snapshot)
        assert table.shape == (snapshot.dimensions["analytes"], snapshot.dimensions["samples"])

    # Fixtures derived from one source must record the same full-source bytes.
    source_groups = {}
    for name, manifest in manifests.items():
        for filename, entry in manifest["source_files"].items():
            key = (manifest["dataset_url"], filename)
            digest = entry["sha256"]
            if key in source_groups:
                assert source_groups[key] == digest, (key, source_groups[key], digest, name)
            source_groups[key] = digest

    gex_path = FIXTURES / "pbmc_1k_protein_v3_gex_subset"
    adt_path = FIXTURES / "pbmc_1k_protein_v3_adt_subset"
    gex = cw.read_10x_matrix(gex_path, cw.load_10x_snapshot(gex_path))
    adt = cw.read_10x_matrix(adt_path, cw.load_10x_snapshot(adt_path))
    assert gex.barcodes == adt.barcodes

    time_rule = manifests["plos_biology_metabolome_time_subset"]["subset_rule"]["time"]
    assert time_rule["kind"] == "physical" and time_rule["unit"] == "h"
    assert time_rule["values"] == [6.0, 24.0, 38.0]
    assert time_rule["sample_ids"] == manifests["plos_biology_metabolome_time_subset"]["samples"]
    assert "not an individual trajectory" in time_rule["design"]

    # Provenance: all three PLOS subsets are the Itoe et al. (2024) Anopheles
    # gambiae embryo study (malaria vector, NCBI taxon 7165), not Drosophila.
    for name in (
        "plos_biology_metabolome_subset",
        "stage_e_demo_metabolome_subset",
        "plos_biology_metabolome_time_subset",
    ):
        manifest = manifests[name]
        assert manifest["dataset_url"] == "https://doi.org/10.1371/journal.pbio.3002960", name
        assert "AgTL2" in manifest["dataset_name"], (name, manifest["dataset_name"])
        assert "Drosophila" not in manifest["dataset_name"], (name, manifest["dataset_name"])

    reactome_paths = sorted(FIXTURES.glob("reactome_*_release98.json"))
    assert len(reactome_paths) == 4
    for path in reactome_paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = cw.load_reactome_snapshot(path, expected_release=98, expected_digest=digest)
        assert snapshot.records

    # The Rhea slice is INDEPENDENT Drosophila melanogaster (taxon 7227)
    # structural evidence.  It is not evidence that the PLOS observations are
    # Drosophila; the two sources must never be bound across taxa.
    rhea_path = FIXTURES / "rhea_dme_metabolite_pathways" / "snapshot.json"
    rhea_digest = hashlib.sha256(rhea_path.read_bytes()).hexdigest()
    rhea = cw.load_rhea_snapshot(rhea_path, expected_release="2026_04", expected_digest=rhea_digest)
    rhea_projection = cw.adapt_rhea_snapshot(
        rhea,
        observed_analytes=("GABA", "β-Alanine", "Xanthine", "Valine", "UMP", "UDP- glucose", "UTP", "UDP"),
        context_taxon_id=7227,
    )
    assert len(rhea.records) == 3
    assert rhea_projection.mapped_analytes == ("UMP", "UDP- glucose", "UTP", "UDP")
    assert not any(rhea_projection.readiness[gate] for gate in ("simulation_ready", "fit_ready", "identify_ready"))

    print(f"Real count fixtures: {len(COUNT_FIXTURES)} PASS")
    print(f"Real intensity fixtures: {len(INTENSITY_FIXTURES)} PASS")
    print(f"Reactome release-98 fixtures: {len(reactome_paths)} PASS")
    print(f"Rhea 2026_04 reaction fixtures: {len(rhea.records)} PASS")
    print(f"Consistent full-source digest declarations: {len(source_groups)} PASS")
    print("CITE-seq same-cell barcode pairing and physical-time declaration: PASS")
    print("REAL DATA SNAPSHOTS: PASS")


if __name__ == "__main__":
    main()
