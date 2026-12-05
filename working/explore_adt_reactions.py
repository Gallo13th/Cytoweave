"""Find Reactome reactions whose individual participants match ADT panel targets.

For each UniProt accession of the 10x ``pbmc_1k_protein_v3`` antibody panel, the
Reactome Content Service mapping endpoint is queried for pathways; contained
reactions are then filtered by the E2 adapter constraints (Reaction, single
compartment, no ``catalystActivity`` / ``regulatedBy``) and by whether at least
one participant is an individual ``EntityWithAccessionedSequence`` whose
accession is in the requested set.

Exploration only: nothing is written into the repository.
"""

from __future__ import annotations

import json
import urllib.request


BASE = "https://reactome.org/ContentService/data"
ACCESSIONS = {
    "P07766": "CD3E",
    "P04234": "CD3D",
    "P09693": "CD3G",
    "P01730": "CD4",
    "P01732": "CD8A",
    "P08571": "CD14",
    "P21709": "FUT4",
    "P08637": "FCGR3A",
    "P13591": "NCAM1",
    "P15391": "CD19",
    "P01589": "IL2RA",
    "P08575": "PTPRC",
    "Q15116": "PDCD1",
    "Q495A1": "TIGIT",
    "P16871": "IL7R",
}


def fetch(path: str):
    request = urllib.request.Request(
        f"{BASE}/{path}", headers={"User-Agent": "cytoweave-stage-e-demo/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read().decode("utf-8")
    except Exception as exc:  # exploration only
        print(f"  skip {path}: {exc}")
        return None
    return json.loads(payload) if payload.strip() else None


def reaction_ids(pathway: str) -> list[str]:
    events = fetch(f"pathway/{pathway}/containedEvents") or []
    found: list[str] = []
    for item in events:
        if not isinstance(item, dict):
            continue
        if item.get("schemaClass") == "Reaction" and isinstance(item.get("stId"), str):
            found.append(item["stId"])
        for child in item.get("hasEvent", []) or []:
            if isinstance(child, dict) and child.get("schemaClass") == "Reaction":
                identifier = child.get("stId")
                if isinstance(identifier, str) and identifier not in found:
                    found.append(identifier)
    return found


def main() -> None:
    pathways: list[str] = []
    for accession in ACCESSIONS:
        mapped = fetch(f"mapping/UniProt/{accession}/pathways") or []
        for item in mapped:
            if isinstance(item, dict) and isinstance(item.get("stId"), str):
                if item["stId"] not in pathways:
                    pathways.append(item["stId"])
    print(f"pathways: {len(pathways)}")

    seen: set[str] = set()
    candidates = []
    for pathway in pathways[:60]:
        for reaction_id in reaction_ids(pathway):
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
            individuals = {}
            for side in ("input", "output"):
                for participant in record.get(side, []) or []:
                    if not isinstance(participant, dict):
                        continue
                    if participant.get("schemaClass") != "EntityWithAccessionedSequence":
                        continue
                    reference = participant.get("referenceEntity") or {}
                    accession = reference.get("primaryAccession") or reference.get("identifier")
                    individuals[participant.get("stId")] = accession
            hits = {
                stId: accession for stId, accession in individuals.items()
                if isinstance(accession, str) and accession in ACCESSIONS
            }
            if not hits:
                continue
            candidates.append({
                "stId": record.get("stId"),
                "version": record.get("stIdVersion"),
                "name": record.get("displayName"),
                "compartment": compartments[0].get("displayName"),
                "adt_hits": {ACCESSIONS[value]: value for value in hits.values()},
                "n_participants": len(record.get("input", []) or []) + len(record.get("output", []) or []),
                "individual_participants": len(individuals),
            })

    candidates.sort(key=lambda item: (-len(item["adt_hits"]), item["n_participants"]))
    print(f"candidates: {len(candidates)}")
    for item in candidates[:25]:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == "__main__":
    main()
