"""Explore Reactome reactions for the Stage E real-omics demonstration.

Fetches candidate pathway reactions from the Reactome Content Service, keeps the
records the E2 adapter can handle (Reaction, single compartment, no
``catalystActivity`` / ``regulatedBy``) and reports participant overlap with the
two fixed real data sources:

* MaxQuant ``proteinGroups`` UniProt accessions (PRIDE PXD006847);
* PLOS Biology LC-MS metabolite names.

Reference entities are read from ``participants/{stId}/referenceEntities`` because
the reaction record itself carries no accessions.  This script only explores; it
writes nothing into the repository.
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

import openpyxl


ROOT = Path(__file__).resolve().parents[1]
PROTEOME = ROOT / "working" / "stage_f1_sources" / "Vail_Prep_Vail_proteinGroups.txt"
METABOLOME = ROOT / "working" / "stage_f1_sources" / "plos_biology_s009.xlsx"
BASE = "https://reactome.org/ContentService/data"
PATHWAYS = ("R-HSA-392499", "R-HSA-1640170", "R-HSA-162582", "R-HSA-74160")


def fetch(path: str):
    url = f"{BASE}/{path}"
    request = urllib.request.Request(url, headers={"User-Agent": "cytoweave-stage-e-demo/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read().decode("utf-8")
    except Exception as exc:  # exploration only: missing endpoints are skipped
        print(f"  skip {path}: {exc}")
        return None
    return json.loads(payload) if payload.strip() else None


def protein_accessions() -> set[str]:
    accessions: set[str] = set()
    with PROTEOME.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("Potential contaminant") or row.get("Reverse") or row.get("Only identified by site"):
                continue
            for item in (row.get("Protein IDs") or "").split(";"):
                item = item.strip()
                if item:
                    accessions.add(item)
    return accessions


def metabolite_names() -> set[str]:
    workbook = openpyxl.load_workbook(METABOLOME, read_only=True, data_only=True)
    rows = list(workbook["S2 Data"].iter_rows(values_only=True))[2:]
    return {str(row[0]).strip().lower() for row in rows if row[0]}


def reaction_ids(pathway: str) -> list[str]:
    events = fetch(f"pathway/{pathway}/containedEvents") or []
    found: list[str] = []
    for item in events:
        if not isinstance(item, dict):
            continue
        if item.get("schemaClass") == "Reaction" and isinstance(item.get("stId"), str):
            found.append(item["stId"])
            continue
        for child in item.get("hasEvent", []) or []:
            if isinstance(child, dict) and child.get("schemaClass") == "Reaction":
                identifier = child.get("stId")
                if isinstance(identifier, str) and identifier not in found:
                    found.append(identifier)
    return found


def reference_entities(reaction_id: str) -> list[dict]:
    payload = fetch(f"participants/{reaction_id}/referenceEntities") or []
    return [item for item in payload if isinstance(item, dict)]


def main() -> None:
    accessions = protein_accessions()
    metabolites = metabolite_names()
    print(f"source proteins: {len(accessions)} | source metabolites: {len(metabolites)}")

    candidates = []
    seen: set[str] = set()
    for pathway in PATHWAYS:
        identifiers = reaction_ids(pathway)
        print(f"{pathway}: {len(identifiers)} reactions")
        for reaction_id in identifiers:
            if reaction_id in seen:
                continue
            seen.add(reaction_id)
            record = fetch(f"query/{reaction_id}")
            if not isinstance(record, dict) or record.get("schemaClass") != "Reaction":
                continue
            if record.get("catalystActivity") or record.get("regulatedBy"):
                continue
            compartments = record.get("compartment", [])
            if len(compartments) != 1:
                continue
            references = reference_entities(reaction_id)
            proteins = {
                item.get("identifier")
                for item in references
                if (item.get("databaseName") or "").lower() == "uniprot"
            }
            chemical_names = set()
            for item in references:
                if (item.get("databaseName") or "").lower() != "chebi":
                    continue
                for name in item.get("name", []) or []:
                    if isinstance(name, str):
                        chemical_names.add(name.strip().lower())
                display = item.get("displayName")
                if isinstance(display, str):
                    chemical_names.add(display.split(" [")[0].strip().lower())
            individual = {
                item.get("stId"): item.get("identifier")
                for side in ("input", "output")
                for item in (record.get(side) or [])
                if isinstance(item, dict) and item.get("schemaClass") == "EntityWithAccessionedSequence"
            }
            individual_hits = sorted(
                identifier for identifier in individual.values()
                if isinstance(identifier, str) and identifier in accessions
            )
            protein_hits = sorted(item for item in proteins & accessions if item)
            metabolite_hits = sorted(chemical_names & metabolites)
            if not protein_hits and not metabolite_hits:
                continue
            candidates.append({
                "stId": record.get("stId"),
                "version": record.get("stIdVersion"),
                "name": record.get("displayName"),
                "compartment": compartments[0].get("displayName"),
                "protein_hits": protein_hits,
                "individual_protein_hits": individual_hits,
                "metabolite_hits": metabolite_hits,
                "n_participants": len(record.get("input", []) or []) + len(record.get("output", []) or []),
            })

    candidates.sort(key=lambda item: (-len(item["individual_protein_hits"]), -len(item["metabolite_hits"])))
    print(f"candidates: {len(candidates)}")
    for item in candidates[:30]:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
