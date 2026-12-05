"""Build the fixed Rhea/UniProt Drosophila reaction-structure snapshot.

The fixture contains only CC BY 4.0 Rhea reaction structure and UniProt enzyme
annotations.  It deliberately contains no kinetic constants and no KEGG-derived
reaction graph.  Run from the repository root:

    python tools/data/make_rhea_snapshot.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))
TARGET = FIXTURE_ROOT / "rhea_dme_metabolite_pathways"
RAW = TARGET / "source"
RETRIEVED_AT = "2026-12-04"
RHEA_RELEASE = "2026_04"
UNIPROT_RELEASE = "2026_04"
REACTIONS = {
    "RHEA:24401": {"master_id": "RHEA:24400", "accession": "Q9VBI2"},
    "RHEA:25099": {"master_id": "RHEA:25098", "accession": "Q9VY27"},
    "RHEA:19890": {"master_id": "RHEA:19889", "accession": "Q9VSW2"},
}
RHEA_QUERY = """PREFIX rh: <http://rdf.rhea-db.org/>
SELECT ?reaction ?accession ?equation ?role ?participant ?coefficient ?compound ?chebi ?name
WHERE {
  VALUES ?reaction { <http://rdf.rhea-db.org/19890> <http://rdf.rhea-db.org/24401> <http://rdf.rhea-db.org/25099> }
  ?reaction rh:accession ?accession ; rh:equation ?equation .
  { ?reaction rh:substrates ?side . BIND("reactant" AS ?role) }
  UNION
  { ?reaction rh:products ?side . BIND("product" AS ?role) }
  ?side rh:contains ?participant .
  ?participant rh:compound ?compound .
  OPTIONAL { ?participant rh:coefficient ?coefficient }
  ?compound rh:chebi ?chebi ; rh:name ?name .
} ORDER BY ?reaction ?role ?chebi"""
RHEA_QUERY_URL = "https://sparql.rhea-db.org/sparql?" + urllib.parse.urlencode(
    {"query": RHEA_QUERY, "format": "application/sparql-results+json"},
)
ENTITY_MAP = (
    ("CHEBI:57865", "UMP", "Rhea participant UMP is the Level-1 source analyte UMP."),
    ("CHEBI:58223", "UDP", "Rhea participant UDP is the Level-1 source analyte UDP."),
    ("CHEBI:46398", "UTP", "Rhea participant UTP is the Level-1 source analyte UTP."),
    (
        "CHEBI:58885",
        "UDP- glucose",
        "Declared exact mapping from the Level-1 source label UDP-glucose to Rhea/ChEBI UDP-alpha-D-glucose; "
        "the alpha-D form is the biochemical UDP-glucose species used by Ugp (ChEBI:58885).",
    ),
)


def fetch(url: str, *, accept: str | None = "application/json") -> bytes:
    headers = {"User-Agent": "cytoweave-rhea-snapshot/1.0"}
    if accept is not None:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def normalize_rhea_license(payload: bytes) -> bytes:
    """Remove only the per-request Cloudflare challenge, not the license page."""

    text = payload.decode("utf-8")
    challenge = re.compile(
        r"<script>\(function\(\)\{function c\(\).*?window\.__CF\$cv\$params.*?</script>(?=</body>)",
        re.DOTALL,
    )
    normalized, count = challenge.subn("", text)
    if count > 1:
        raise ValueError(f"Expected at most one Cloudflare challenge, found {count}")
    if "Creative Commons Attribution 4.0 International (CC BY 4.0) License" not in normalized:
        raise ValueError("Rhea CC BY 4.0 license text is missing")
    return normalized.encode("utf-8")


def value(row: dict, key: str, default=None):
    return row.get(key, {}).get("value", default)


def enzyme_record(accession: str, master_id: str, directed_id: str, payload: dict) -> dict:
    catalytic = [
        item for item in payload.get("comments", [])
        if item.get("commentType") == "CATALYTIC ACTIVITY"
        and any(
            ref == {"database": "Rhea", "id": master_id}
            for ref in item.get("reaction", {}).get("reactionCrossReferences", [])
        )
    ]
    if len(catalytic) != 1:
        raise ValueError(f"{accession} must have exactly one catalytic annotation for {master_id}")
    reaction = catalytic[0]["reaction"]
    physiological = [
        item for item in catalytic[0].get("physiologicalReactions", [])
        if item.get("reactionCrossReference", {}).get("id") == directed_id
    ]
    genes = [item.get("geneName", {}).get("value") for item in payload.get("genes", [])]
    return {
        "accession": accession,
        "entry_version": payload["entryAudit"]["entryVersion"],
        "gene": next((item for item in genes if item), ""),
        "protein_name": payload["proteinDescription"]["recommendedName"]["fullName"]["value"],
        "review_status": payload["entryType"],
        "taxon_id": payload["organism"]["taxonId"],
        "organism": payload["organism"]["scientificName"],
        "catalyzed_reaction_id": master_id,
        "physiological_reaction_id": directed_id if physiological else None,
        "evidence_codes": tuple(item["evidenceCode"] for item in reaction.get("evidences", [])),
        "source_url": f"https://rest.uniprot.org/uniprotkb/{accession}.json",
    }


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    raw_payloads = {
        "rhea_participants.json": fetch(RHEA_QUERY_URL, accept="application/sparql-results+json"),
        "rhea_void.html": fetch("https://sparql.rhea-db.org/.well-known/void", accept=None),
        "rhea_license.html": normalize_rhea_license(
            fetch("https://www.rhea-db.org/help/license-disclaimer", accept=None),
        ),
    }
    for accession in sorted({item["accession"] for item in REACTIONS.values()}):
        raw_payloads[f"uniprot_{accession}.json"] = fetch(
            f"https://rest.uniprot.org/uniprotkb/{accession}.json",
        )
    for name, payload in raw_payloads.items():
        (RAW / name).write_bytes(payload)

    rhea_rows = json.loads(raw_payloads["rhea_participants.json"])["results"]["bindings"]
    records = []
    for directed_id, declaration in REACTIONS.items():
        rows = [row for row in rhea_rows if value(row, "accession") == directed_id]
        if not rows:
            raise ValueError(f"Rhea query returned no participants for {directed_id}")
        equations = {value(row, "equation") for row in rows}
        if len(equations) != 1:
            raise ValueError(f"Inconsistent equations for {directed_id}: {equations}")
        participants = {"reactants": [], "products": []}
        for row in rows:
            role = value(row, "role")
            side = "reactants" if role == "reactant" else "products"
            chebi = value(row, "chebi").rsplit("_", 1)[-1]
            participants[side].append({
                "chebi_id": f"CHEBI:{chebi}",
                "name": value(row, "name"),
                # Rhea RDF omits the coefficient when it is one.
                "coefficient": int(value(row, "coefficient", 1)),
            })
        for side in participants.values():
            side.sort(key=lambda item: item["chebi_id"])
        accession = declaration["accession"]
        uniprot = json.loads(raw_payloads[f"uniprot_{accession}.json"])
        records.append({
            "reaction_id": directed_id,
            "master_id": declaration["master_id"],
            "direction": "left-to-right",
            "equation": equations.pop(),
            "reactants": participants["reactants"],
            "products": participants["products"],
            "enzymes": [enzyme_record(accession, declaration["master_id"], directed_id, uniprot)],
            "source_url": f"https://www.rhea-db.org/rhea/{directed_id.split(':')[1]}",
        })
    records.sort(key=lambda item: item["reaction_id"])

    source_documents = {}
    for name, payload in sorted(raw_payloads.items()):
        if name.startswith("uniprot_"):
            url = f"https://rest.uniprot.org/uniprotkb/{name[8:-5]}.json"
        elif name == "rhea_participants.json":
            url = RHEA_QUERY_URL
        elif name == "rhea_void.html":
            url = "https://sparql.rhea-db.org/.well-known/void"
        else:
            url = "https://www.rhea-db.org/help/license-disclaimer"
        source_documents[name] = {"url": url, "sha256": hashlib.sha256(payload).hexdigest()}
        if name == "rhea_license.html":
            source_documents[name]["normalization"] = (
                "Remove at most one request-specific Cloudflare challenge script immediately before </body>; "
                "the CC BY 4.0 license text and all other bytes are retained."
            )

    snapshot = {
        "schema": "cytoweave.rhea.snapshot/v1",
        "release": RHEA_RELEASE,
        "uniprot_release": UNIPROT_RELEASE,
        "retrieved_at": RETRIEVED_AT,
        "license": "CC BY 4.0",
        "license_urls": {
            "Rhea": "https://www.rhea-db.org/help/license-disclaimer",
            "UniProt": "https://www.uniprot.org/help/license",
        },
        "release_urls": {
            "Rhea": "https://sparql.rhea-db.org/.well-known/void",
            "UniProt": "https://www.uniprot.org/release-notes/2026-11-03-release",
        },
        "scope": (
            "Selected Rhea left-to-right reactions touching measured Drosophila metabolites, with exact "
            "UniProt catalytic annotations. Structure and enzyme evidence only; no rates, fluxes or kinetics."
        ),
        "source_documents": source_documents,
        "entity_map": {
            "map_version": "rhea-dme-level1-metabolites-v1",
            "source_release": RHEA_RELEASE,
            "entries": [
                {"chebi_id": chebi, "canonical_id": canonical, "relation": "exact", "evidence": evidence}
                for chebi, canonical, evidence in ENTITY_MAP
            ],
        },
        "records": records,
    }
    payload = json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    target = TARGET / "snapshot.json"
    target.write_text(payload, encoding="utf-8")
    print(json.dumps({
        "path": str(target),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "reactions": [item["reaction_id"] for item in records],
        "source_documents": len(source_documents),
    }, indent=2))


if __name__ == "__main__":
    main()
