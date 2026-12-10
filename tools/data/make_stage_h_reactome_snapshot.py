"""Build the fixed human-glycolysis Reactome structure snapshot for Stage H.

Fetches only the normal, cytosolic Reactome release-98 records for the
HK -> GPI -> PFK entry slice of human glycolysis (plus the reverse GPI record
as an explicit evidence-only direction cross-check and the parent pathway
membership record), projects the fields the adapters consume, and writes a
byte-stable fixture:

    tests/fixtures/stage_h_human_glycolysis/
        reactome_snapshot.json
        source/reactome_*.json        (raw Content Service responses)
        source/reactome_participant_entities.json  (minimal ChEBI projection)

The fixture is structure-only.  It contains no kinetic parameters, no rates,
no concentrations and no observational measurements; a simulation requires an
independent versioned kinetic overlay (Stage H-3).

Run from the repository root (network is used only by an explicit maintainer
run; CI never calls this script):

    python tools/data/make_stage_h_reactome_snapshot.py [--force]

``--force`` is required to overwrite an existing fixture so a routine run
cannot silently mutate pinned bytes.

The fixture schema is the existing ``cytoweave.reactome.snapshot/v1`` envelope
plus additive fields required by Stage H: a per-record explicit ``direction``,
a ``slice`` declaration block and a ``pathway`` membership block.  The fields
retained per reaction record are exactly ``KEEP_FIELDS`` from
``make_reactome_snapshot.py`` (minus nothing) plus ``direction``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(
    os.environ.get(
        "CYTOWEAVE_STAGE_H_FIXTURE_ROOT",
        ROOT / "tests" / "fixtures" / "stage_h_human_glycolysis",
    )
)
SOURCE = FIXTURE / "source"
BASE = "https://reactome.org/ContentService/data"
RELEASE = "98"
RETRIEVED_AT = "2026-12-09"
USER_AGENT = "cytoweave-stage-h-fixture/1.0"

#: Fields retained from each Content Service reaction record.  Must stay equal
#: to ``make_reactome_snapshot.KEEP_FIELDS``; the verifier re-checks that the
#: projection is a faithful subset of the raw response.
KEEP_FIELDS = (
    "dbId", "displayName", "stId", "stIdVersion", "isInDisease", "isInferred",
    "name", "releaseDate", "speciesName", "compartment", "literatureReference",
    "species", "reviewStatus", "category", "input", "output", "schemaClass",
    "catalystActivity", "regulatedBy",
)
PARTICIPANT_FIELDS = (
    "dbId", "displayName", "stId", "stIdVersion", "name", "speciesName",
    "endCoordinate", "referenceType", "startCoordinate", "className", "schemaClass",
)
CATALYST_ENTITY_FIELDS = (
    "dbId", "displayName", "stId", "stIdVersion", "name", "speciesName",
    "referenceType", "className", "schemaClass",
)
CATALYST_ACTIVITY_FIELDS = (
    "dbId", "displayName", "accession", "databaseName", "ecNumber", "url",
    "className", "schemaClass",
)
ACTIVE_UNIT_FIELDS = (
    "dbId", "displayName", "stId", "stIdVersion", "name", "speciesName",
    "className", "schemaClass",
)
REGULATOR_FIELDS = (
    "dbId", "displayName", "stId", "stIdVersion", "name", "speciesName",
    "referenceType", "className", "schemaClass",
)

#: The selected human cytosol slice.  ``expected_version`` pins the exact
#: release-98 record version; any drift aborts the rebuild.
REACTION_PLAN = {
    "R-HSA-70420": {
        "display_name": "HK1,2,3,GCK,HKDC1 phosphorylate Glc to form G6P",
        "expected_version": "R-HSA-70420.7",
        "rhea_directed": "RHEA:17826",
        "rhea_master": "RHEA:17825",
        "role": "hexokinase",
        "slice_role": "executable",
        "inputs": {"R-ALL-113592": "ATP", "R-ALL-70113": "Glc"},
        "outputs": {"R-ALL-29370": "ADP", "R-ALL-30537": "G6P", "R-ALL-70106": "H+"},
    },
    "R-HSA-70471": {
        "display_name": "GPI dimer isomerizes G6P",
        "expected_version": "R-HSA-70471.6",
        "rhea_directed": "RHEA:11817",
        "rhea_master": "RHEA:11816",
        "role": "glucose-6-phosphate isomerase (forward)",
        "slice_role": "executable",
        "inputs": {"R-ALL-30537": "G6P"},
        "outputs": {"R-ALL-29512": "Fru(6)P"},
    },
    "R-HSA-70467": {
        "display_name": "PFK tetramer phosphorylates Fru(6)P",
        "expected_version": "R-HSA-70467.8",
        "rhea_directed": "RHEA:16110",
        "rhea_master": "RHEA:16109",
        "role": "phosphofructokinase",
        "slice_role": "executable",
        "inputs": {"R-ALL-29512": "Fru(6)P", "R-ALL-113592": "ATP"},
        "outputs": {"R-ALL-30014": "F1,6PP", "R-ALL-29370": "ADP", "R-ALL-70106": "H+"},
    },
    "R-HSA-70475": {
        "display_name": "GPI dimer isomerizes Fru(6)P to G6P",
        "expected_version": "R-HSA-70475.6",
        "rhea_directed": "RHEA:11818",
        "rhea_master": "RHEA:11816",
        "role": "glucose-6-phosphate isomerase (reverse)",
        "slice_role": "evidence_only",
        "reason": (
            "Reverse GPI event (F6P -> G6P); it is the exact reverse of the executable forward "
            "event R-HSA-70471 and is retained only to cross-check the Rhea directional record "
            "RHEA:11818 and the reversible master RHEA:11816. It is not part of the forward "
            "HK -> PFK flux slice and must never be treated as a second, simultaneous flux."
        ),
        "inputs": {"R-ALL-29512": "Fru(6)P"},
        "outputs": {"R-ALL-30537": "G6P"},
    },
}
PATHWAY = {
    "stId": "R-HSA-70171",
    "display_name": "Glycolysis",
    "expected_version": "R-HSA-70171.10",
    "species_name": "Homo sapiens",
    "taxon_id": 9606,
    "compartment": "cytosol",
}

#: Exact ChEBI identities of the participating Reactome SimpleEntity records.
#: These are the Content Service ``referenceEntity`` cross-references; the
#: projection retains only that ChEBI identifier (KEGG compound cross-references
#: present in the raw responses are deliberately not redistributed).
PARTICIPANT_ENTITIES = {
    "R-ALL-70113": ("Glc [cytosol]", "CHEBI:4167", "D-glucopyranose", "state"),
    "R-ALL-30537": ("G6P [cytosol]", "CHEBI:58225", "alpha-D-glucose 6-phosphate(2-)", "state"),
    "R-ALL-29512": ("Fru(6)P [cytosol]", "CHEBI:57634", "beta-D-fructofuranose 6-phosphate(2-)", "state"),
    "R-ALL-30014": ("F1,6PP [cytosol]", "CHEBI:32966", "beta-D-fructofuranose 1,6-bisphosphate(4-)", "state"),
    "R-ALL-113592": ("ATP [cytosol]", "CHEBI:30616", "ATP(4-)", "currency_buffer"),
    "R-ALL-29370": ("ADP [cytosol]", "CHEBI:456216", "ADP(3-)", "currency_buffer"),
    "R-ALL-70106": ("H+ [cytosol]", "CHEBI:15378", "hydron", "excluded_buffered"),
}

#: Functional order of the executable HK -> GPI -> PFK slice.
REACTION_ORDER = ("R-HSA-70420", "R-HSA-70471", "R-HSA-70467")

EXPECTED_PFK_REGULATION = {
    "R-HSA-71504": "PositiveRegulation",
    "R-HSA-71505": "PositiveRegulation",
    "R-HSA-71506": "PositiveRegulation",
    "R-HSA-71507": "NegativeRegulation",
    "R-HSA-71508": "NegativeRegulation",
}

#: Functional connectivity of the deliberately disconnected HK -> PFK slice.
SLICE_EDGES = (
    ("R-HSA-70420", "output", "R-ALL-30537"),
    ("R-HSA-70471", "input", "R-ALL-30537"),
    ("R-HSA-70471", "output", "R-ALL-29512"),
    ("R-HSA-70467", "input", "R-ALL-29512"),
    ("R-HSA-70467", "output", "R-ALL-30014"),
)


def fail(message: str) -> None:
    raise SystemExit(f"stage-h reactome builder: {message}")


def fetch(path: str) -> bytes:
    url = f"{BASE}/{path}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError) as error:  # pragma: no cover - network
        fail(f"fetch failed for {url}: {error}")


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def dump_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def parse_json(payload: bytes, label: str) -> dict:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        fail(f"{label} is not valid UTF-8 JSON: {error}")
    if not isinstance(value, dict):
        fail(f"{label} is not a JSON object")
    return value


def write_once(path: Path, payload: bytes, *, force: bool) -> None:
    """Write a fixture byte only for an explicit rebuild; never silently replace."""

    if path.exists() and not force:
        fail(
            f"refusing to overwrite existing fixture {path}; "
            "re-run with --force for an intentional maintainer rebuild"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def project_participant(participant: dict) -> dict:
    return {key: participant.get(key) for key in PARTICIPANT_FIELDS if key in participant}


def project_record(record: dict, *, direction: str) -> dict:
    projected = {key: record.get(key) for key in KEEP_FIELDS if key in record}
    for side in ("input", "output"):
        entries = record.get(side) or []
        projected[side] = [
            project_participant(item) for item in entries if isinstance(item, dict)
        ]
    projected["direction"] = direction
    return projected


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def validate_reaction(st_id: str, record: dict, plan: dict) -> None:
    require(record.get("stId") == st_id, f"{st_id}: response stId mismatch ({record.get('stId')!r})")
    require(record.get("schemaClass") == "Reaction", f"{st_id}: not a Reaction record")
    require(
        record.get("stIdVersion") == plan["expected_version"],
        f"{st_id}: version drift; expected {plan['expected_version']}, "
        f"received {record.get('stIdVersion')!r}",
    )
    require(
        record.get("displayName") == plan["display_name"],
        f"{st_id}: display-name drift; expected {plan['display_name']!r}, "
        f"received {record.get('displayName')!r}",
    )
    require(record.get("speciesName") == "Homo sapiens", f"{st_id}: not a human record")
    species = record.get("species") or []
    require(
        any(isinstance(item, dict) and str(item.get("taxId")) == "9606" for item in species),
        f"{st_id}: species taxon 9606 missing",
    )
    require(record.get("isInDisease") is False, f"{st_id}: disease record cannot enter the normal slice")
    require(record.get("isInferred") is False, f"{st_id}: inferred record cannot enter the executable slice")
    compartments = record.get("compartment") or []
    require(
        len(compartments) == 1
        and isinstance(compartments[0], dict)
        and compartments[0].get("displayName") == "cytosol"
        and compartments[0].get("accession") == "0005829",
        f"{st_id}: expected exactly one GO:0005829 cytosol compartment",
    )
    require(record.get("category") == "transition", f"{st_id}: unexpected category {record.get('category')!r}")
    catalyst = record.get("catalystActivity") or []
    require(
        bool(catalyst) and all(item.get("schemaClass") == "CatalystActivity" for item in catalyst),
        f"{st_id}: catalystActivity evidence missing",
    )
    for side, expected in (("input", plan["inputs"]), ("output", plan["outputs"])):
        entries = record.get(side) or []
        observed = {item.get("stId"): item.get("displayName") for item in entries if isinstance(item, dict)}
        require(
            set(observed) == set(expected),
            f"{st_id}: {side} participant IDs differ from the pinned plan: {sorted(observed)} != {sorted(expected)}",
        )
        for entity_id, expected_display in expected.items():
            require(
                observed[entity_id] == f"{expected_display} [cytosol]",
                f"{st_id}: {side} {entity_id} display-name drift: {observed[entity_id]!r}",
            )
        require(
            all(item.get("schemaClass") == "SimpleEntity" for item in entries),
            f"{st_id}: unexpected {side} participant schema class",
        )
    cross_references = {
        (item.get("databaseName"), item.get("identifier"))
        for item in record.get("crossReference") or []
        if isinstance(item, dict)
    }
    require(
        ("RHEA", plan["rhea_directed"].split(":")[1]) in cross_references,
        f"{st_id}: missing Rhea directional cross-reference {plan['rhea_directed']}",
    )
    regulated = record.get("regulatedBy")
    if st_id == "R-HSA-70467":
        require(isinstance(regulated, list) and regulated, f"{st_id}: regulatedBy evidence missing")
        observed = {item.get("stId"): item.get("schemaClass") for item in regulated if isinstance(item, dict)}
        require(
            observed == EXPECTED_PFK_REGULATION,
            f"{st_id}: regulatedBy drift: {observed!r} != {EXPECTED_PFK_REGULATION!r}",
        )
    else:
        require(not regulated, f"{st_id}: unexpected regulatedBy evidence for this record")


def validate_pathway(record: dict) -> list[dict]:
    require(record.get("stId") == PATHWAY["stId"], "pathway stId mismatch")
    require(record.get("schemaClass") == "Pathway", "pathway response is not a Pathway record")
    require(
        record.get("stIdVersion") == PATHWAY["expected_version"],
        f"pathway version drift: {record.get('stIdVersion')!r}",
    )
    require(record.get("displayName") == PATHWAY["display_name"], "pathway display-name drift")
    require(record.get("speciesName") == "Homo sapiens", "pathway is not human")
    compartments = record.get("compartment") or []
    require(
        len(compartments) == 1 and compartments[0].get("displayName") == "cytosol",
        "pathway is not a single cytosol pathway",
    )
    events = record.get("hasEvent") or []
    members = [
        {
            "stId": item.get("stId"),
            "stIdVersion": item.get("stIdVersion"),
            "schemaClass": item.get("schemaClass"),
            "displayName": item.get("displayName"),
        }
        for item in events
        if isinstance(item, dict) and item.get("stId")
    ]
    member_ids = {item["stId"] for item in members}
    for st_id in REACTION_PLAN:
        plan = REACTION_PLAN[st_id]
        if plan["slice_role"] == "executable":
            require(st_id in member_ids, f"{st_id} is not a direct member of {PATHWAY['stId']}")
        else:
            require(
                st_id not in member_ids,
                f"evidence-only {st_id} unexpectedly appears as a direct member of {PATHWAY['stId']}",
            )
    return sorted(members, key=lambda item: item["stId"])


def validate_participant_entity(entity_id: str, record: dict, expected: tuple) -> dict:
    display_name, chebi_id, chebi_name, role = expected
    require(record.get("stId") == entity_id, f"{entity_id}: response stId mismatch")
    require(record.get("schemaClass") == "SimpleEntity", f"{entity_id}: not a SimpleEntity")
    require(
        record.get("displayName") == display_name,
        f"{entity_id}: display-name drift {record.get('displayName')!r} != {display_name!r}",
    )
    compartments = record.get("compartment") or []
    require(
        len(compartments) == 1 and compartments[0].get("displayName") == "cytosol",
        f"{entity_id}: not a single cytosol entity",
    )
    reference = record.get("referenceEntity") or {}
    require(reference.get("databaseName") == "ChEBI", f"{entity_id}: reference entity is not ChEBI")
    observed_chebi = f"CHEBI:{reference.get('identifier')}"
    require(
        observed_chebi == chebi_id,
        f"{entity_id}: ChEBI identity drift {observed_chebi!r} != {chebi_id!r}",
    )
    require(
        reference.get("displayName") == f"{chebi_name} [ChEBI:{reference.get('identifier')}]",
        f"{entity_id}: ChEBI display-name drift {reference.get('displayName')!r}",
    )
    return {
        "stId": entity_id,
        "stIdVersion": record.get("stIdVersion"),
        "displayName": display_name,
        "schemaClass": "SimpleEntity",
        "compartment": "cytosol",
        "role": role,
        "reference_entity": {
            "database": "ChEBI",
            "chebi_id": chebi_id,
            "identifier": str(reference.get("identifier")),
            "displayName": reference.get("displayName"),
        },
    }


def project_fields(value: dict, fields: tuple[str, ...]) -> dict:
    return {key: value.get(key) for key in fields if key in value}


def enrich_catalyst_activity(entry: dict, detail: dict, source: dict, reaction_id: str) -> dict:
    """Merge a dedicated CatalystActivity sub-record into the shallow nested reference."""

    require(detail.get("schemaClass") == "CatalystActivity", f"{reaction_id}: catalyst detail is not a CatalystActivity")
    require(detail.get("dbId") == entry.get("dbId"), f"{reaction_id}: catalyst detail dbId drift")
    # The detail sub-record does not always echo ``catalyzedEvent``; the
    # shallow reaction-side reference (retained in the enriched entry) is the
    # authoritative back-pointer and is validated against the reaction record.
    entity = detail.get("physicalEntity")
    active_units = [item for item in detail.get("activeUnit") or [] if isinstance(item, dict)]
    if isinstance(entity, dict):
        resolved = entity
    elif isinstance(entity, int):
        matches = [item for item in active_units if item.get("dbId") == entity]
        require(len(matches) == 1, f"{reaction_id}: cannot resolve catalyst physicalEntity {entity}")
        resolved = matches[0]
    else:
        fail(f"{reaction_id}: unsupported catalyst physicalEntity {entity!r}")
    require(bool(resolved.get("stId")) and bool(resolved.get("stIdVersion")), f"{reaction_id}: catalyst entity is not versioned")
    activity = detail.get("activity")
    require(isinstance(activity, dict) and activity.get("databaseName") == "GO", f"{reaction_id}: catalyst activity is not a GO molecular function")
    enriched = dict(entry)
    enriched["physicalEntity"] = project_fields(resolved, CATALYST_ENTITY_FIELDS)
    enriched["activity"] = project_fields(activity, CATALYST_ACTIVITY_FIELDS)
    enriched["activeUnit"] = sorted(
        (project_fields(item, ACTIVE_UNIT_FIELDS) for item in active_units),
        key=lambda item: item.get("dbId") or 0,
    )
    enriched["source"] = {
        "url": source["url"],
        "response_sha256": source["sha256"],
    }
    return enriched


def enrich_regulation(entry: dict, detail: dict, source: dict, reaction_id: str) -> dict:
    """Merge a dedicated Regulation sub-record into the shallow nested reference."""

    require(
        detail.get("schemaClass") in {"PositiveRegulation", "NegativeRegulation"},
        f"{reaction_id}: regulation detail is not a signed Regulation record",
    )
    require(detail.get("stId") == entry.get("stId"), f"{reaction_id}: regulation detail stId drift")
    # The detail sub-record does not always echo ``regulatedEntity``; the
    # shallow reaction-side reference is retained in the enriched entry.
    regulator = detail.get("regulator")
    require(
        isinstance(regulator, dict) and bool(regulator.get("stId")) and bool(regulator.get("stIdVersion")),
        f"{reaction_id}: regulation detail carries no versioned regulator identity",
    )
    enriched = dict(entry)
    enriched["regulator"] = project_fields(regulator, REGULATOR_FIELDS)
    enriched["source"] = {
        "url": source["url"],
        "response_sha256": source["sha256"],
    }
    return enriched


def main(argv: list[str]) -> int:
    force = "--force" in argv
    raw_documents: dict[str, dict] = {}

    version_payload = fetch("database/version")
    release = version_payload.decode("utf-8").strip()
    require(release == RELEASE, f"Reactome release drift: expected {RELEASE}, received {release!r}")
    raw_documents["reactome_database_version.txt"] = {
        "url": f"{BASE}/database/version",
        "payload": version_payload,
        "kind": "release declaration",
    }

    reaction_records: dict[str, dict] = {}
    for st_id in sorted(REACTION_PLAN):
        payload = fetch(f"query/{st_id}")
        record = parse_json(payload, st_id)
        validate_reaction(st_id, record, REACTION_PLAN[st_id])
        reaction_records[st_id] = record
        raw_documents[f"reactome_{st_id}.json"] = {
            "url": f"{BASE}/query/{st_id}",
            "payload": payload,
            "kind": "selected normal human cytosol reaction record",
        }

    # Enrich catalystActivity/regulatedBy nested references from the dedicated
    # Content Service sub-records; the reaction query only carries shallow links.
    catalyst_ids = sorted(
        {
            item.get("dbId")
            for record in reaction_records.values()
            for item in record.get("catalystActivity") or []
            if isinstance(item, dict) and isinstance(item.get("dbId"), int)
        }
    )
    catalyst_details: dict[int, dict] = {}
    for db_id in catalyst_ids:
        payload = fetch(f"query/{db_id}")
        detail = parse_json(payload, f"CatalystActivity {db_id}")
        catalyst_details[db_id] = {"payload": payload, "record": detail}
        raw_documents[f"reactome_catalyst_activity_{db_id}.json"] = {
            "url": f"{BASE}/query/{db_id}",
            "payload": payload,
            "kind": "catalyst-activity evidence sub-record (physical entity + GO activity)",
        }
    regulation_ids = sorted(
        {
            item.get("stId")
            for record in reaction_records.values()
            for item in record.get("regulatedBy") or []
            if isinstance(item, dict) and item.get("stId")
        }
    )
    regulation_details: dict[str, dict] = {}
    for st_id in regulation_ids:
        payload = fetch(f"query/{st_id}")
        detail = parse_json(payload, st_id)
        regulation_details[st_id] = {"payload": payload, "record": detail}
        raw_documents[f"reactome_regulation_{st_id}.json"] = {
            "url": f"{BASE}/query/{st_id}",
            "payload": payload,
            "kind": "signed regulation evidence sub-record (polarity + regulator identity)",
        }

    evidence_enrichment = {
        "note": (
            "The reaction query returns catalystActivity/regulatedBy as shallow nested "
            "references. Each nested object is enriched from the dedicated Content Service "
            "sub-record (query/{dbId} for catalysts, query/{stId} for regulations); the "
            "source URL and response SHA-256 are recorded per enriched object and in "
            "source_documents."
        ),
        "records": {},
    }
    for st_id in sorted(reaction_records):
        record = reaction_records[st_id]
        reaction_db_id = record.get("dbId")
        catalyst_entries = []
        for item in record.get("catalystActivity") or []:
            if not isinstance(item, dict):
                continue
            detail = catalyst_details.get(item.get("dbId"))
            require(detail is not None, f"{st_id}: missing catalyst detail for {item.get('dbId')}")
            source = {"url": f"{BASE}/query/{item['dbId']}", "sha256": sha256(detail["payload"])}
            catalyst_entries.append(
                enrich_catalyst_activity(item, detail["record"], source, st_id)
            )
        catalyst_entries.sort(key=lambda item: item.get("dbId") or 0)
        regulation_entries = []
        for item in record.get("regulatedBy") or []:
            if not isinstance(item, dict):
                continue
            detail = regulation_details.get(item.get("stId"))
            require(detail is not None, f"{st_id}: missing regulation detail for {item.get('stId')}")
            source = {"url": f"{BASE}/query/{item['stId']}", "sha256": sha256(detail["payload"])}
            regulation_entries.append(
                enrich_regulation(item, detail["record"], source, st_id)
            )
        regulation_entries.sort(key=lambda item: item.get("stId") or "")
        if catalyst_entries:
            record["catalystActivity"] = catalyst_entries
        if regulation_entries:
            record["regulatedBy"] = regulation_entries
        require(isinstance(reaction_db_id, int), f"{st_id}: reaction dbId missing")
        evidence_enrichment["records"][st_id] = {
            "catalyst_activity": [
                {
                    "dbId": item["dbId"],
                    "url": item["source"]["url"],
                    "response_sha256": item["source"]["response_sha256"],
                }
                for item in catalyst_entries
            ],
            "regulation": [
                {
                    "stId": item["stId"],
                    "url": item["source"]["url"],
                    "response_sha256": item["source"]["response_sha256"],
                }
                for item in regulation_entries
            ],
        }

    pathway_payload = fetch(f"query/{PATHWAY['stId']}")
    pathway_record = parse_json(pathway_payload, PATHWAY["stId"])
    pathway_members = validate_pathway(pathway_record)
    raw_documents[f"reactome_{PATHWAY['stId']}.json"] = {
        "url": f"{BASE}/query/{PATHWAY['stId']}",
        "payload": pathway_payload,
        "kind": "parent pathway membership record",
    }

    participant_entities = []
    for entity_id in sorted(PARTICIPANT_ENTITIES):
        payload = fetch(f"query/{entity_id}")
        record = parse_json(payload, entity_id)
        projected = validate_participant_entity(entity_id, record, PARTICIPANT_ENTITIES[entity_id])
        projected["source_url"] = f"{BASE}/query/{entity_id}"
        projected["response_sha256"] = sha256(payload)
        participant_entities.append(projected)

    participant_projection = {
        "schema": "cytoweave.reactome.participant_entity_projection/v1",
        "source": "Reactome Content Service",
        "release": RELEASE,
        "retrieved_at": RETRIEVED_AT,
        "projection_note": (
            "Minimal projection: only the SimpleEntity referenceEntity ChEBI identifier, "
            "compartment, stable ID/version and role are retained. Raw response bytes are "
            "not committed; response_sha256 records the acquisition-time digest. Third-party "
            "compound cross-references present in the raw responses are not redistributed."
        ),
        "source_url_template": f"{BASE}/query/{{stId}}",
        "entries": participant_entities,
    }
    participant_projection_payload = dump_json(participant_projection)

    # ---------- cross-check the disconnected HK -> PFK slice ----------
    reaction_parts = {}
    for st_id, record in reaction_records.items():
        reaction_parts[st_id] = (
            {item["stId"] for item in record.get("input") or [] if isinstance(item, dict)},
            {item["stId"] for item in record.get("output") or [] if isinstance(item, dict)},
        )
    for st_id, side, entity_id in SLICE_EDGES:
        inputs, outputs = reaction_parts[st_id]
        require(
            entity_id in (inputs if side == "input" else outputs),
            f"slice connectivity broken: {st_id} has no {side} {entity_id}",
        )
    require(
        "R-ALL-30014" not in reaction_parts["R-HSA-70467"][0],
        "F1,6PP must enter the slice only as a produced product",
    )

    # ---------- assemble the snapshot ----------
    records = [
        project_record(record, direction="left-to-right")
        for record in (reaction_records[st_id] for st_id in sorted(reaction_records))
    ]
    source_documents = {}
    for name in sorted(raw_documents):
        declaration = raw_documents[name]
        source_documents[name] = {
            "url": declaration["url"],
            "sha256": sha256(declaration["payload"]),
            "bytes": len(declaration["payload"]),
            "kind": declaration["kind"],
        }
    source_documents["reactome_participant_entities.json"] = {
        "url": f"{BASE}/query/{{stId}} (minimal ChEBI projection)",
        "sha256": sha256(participant_projection_payload),
        "bytes": len(participant_projection_payload),
        "kind": "participant SimpleEntity ChEBI projection",
        "projection": participant_projection["projection_note"],
    }

    cross_source_correspondence = []
    for st_id in sorted(REACTION_PLAN):
        plan = REACTION_PLAN[st_id]
        cross_source_correspondence.append({
            "reactome_reaction": st_id,
            "reactome_stIdVersion": plan["expected_version"],
            "rhea_directed": plan["rhea_directed"],
            "rhea_master": plan["rhea_master"],
            "relation": "directed_equation_cross_reference",
            "note": (
                "Reactome crossReference to the directional Rhea record; the direction and "
                "equation-arrow agreement is verified against rhea_snapshot.json by "
                "tools/verify/verify_stage_h_fixtures.py."
            ),
        })

    snapshot = {
        "schema": "cytoweave.reactome.snapshot/v1",
        "source": {
            "name": "Reactome",
            "release": RELEASE,
            "retrieved_at": RETRIEVED_AT,
            "url": f"{BASE}/query/R-HSA-70420",
            "urls": [f"{BASE}/query/{st_id}" for st_id in sorted(REACTION_PLAN)],
            "version_url": f"{BASE}/database/version",
            "pathway_url": f"{BASE}/query/{PATHWAY['stId']}",
            "license": "CC0 1.0",
            "license_url": "https://reactome.org/license",
            "projection": (
                "Selected Content Service fields for the normal human cytosol HK -> GPI -> PFK "
                "slice (reactome_* KEEP_FIELDS) plus an explicit per-record direction and the "
                "slice/pathway provenance blocks. Structure only: catalystActivity and "
                "regulatedBy are retained as source evidence and must not be converted into "
                "rate laws."
            ),
        },
        "source_documents": source_documents,
        "pathway": {
            "stId": PATHWAY["stId"],
            "stIdVersion": PATHWAY["expected_version"],
            "displayName": PATHWAY["display_name"],
            "schemaClass": "Pathway",
            "speciesName": PATHWAY["species_name"],
            "taxon_id": PATHWAY["taxon_id"],
            "compartment": PATHWAY["compartment"],
            "membership_source": f"{BASE}/query/{PATHWAY['stId']} :: hasEvent (direct children)",
            "members": pathway_members,
            "executable_members": [
                st_id for st_id in REACTION_ORDER
                if st_id in {item["stId"] for item in pathway_members}
            ],
            "evidence_only_members": [],
        },
        "participant_entities": participant_entities,
        "evidence_enrichment": evidence_enrichment,
        "slice": {
            "slice_id": "stage_h_human_glycolysis_hk_to_pfk_cytosol_v1",
            "organism": "Homo sapiens",
            "taxon_id": PATHWAY["taxon_id"],
            "compartment": PATHWAY["compartment"],
            "compartment_go_id": "GO:0005829",
            "state_variables": ["Glc", "G6P", "F6P", "F16BP"],
            "currency_buffers": ["ATP", "ADP", "AMP", "Pi"],
            "executable_reactions": [
                {
                    "stId": st_id,
                    "stIdVersion": REACTION_PLAN[st_id]["expected_version"],
                    "role": REACTION_PLAN[st_id]["role"],
                }
                for st_id in REACTION_ORDER
            ],
            "evidence_only_reactions": [
                {
                    "stId": st_id,
                    "stIdVersion": REACTION_PLAN[st_id]["expected_version"],
                    "role": REACTION_PLAN[st_id]["role"],
                    "reason": REACTION_PLAN[st_id]["reason"],
                }
                for st_id in sorted(REACTION_PLAN)
                if REACTION_PLAN[st_id]["slice_role"] == "evidence_only"
            ],
            "direction_basis": (
                "Every retained record is projected left-to-right in the source input -> output "
                "direction. The direction of the executable reactions is cross-checked against "
                "the directional Rhea equation arrow ('=>') of the cross-referenced RHEA record "
                "declared in cross_source_correspondence."
            ),
            "cross_source_correspondence": cross_source_correspondence,
            "excluded_participants": [
                {
                    "stId": "R-ALL-70106",
                    "chebi_id": "CHEBI:15378",
                    "role": "product",
                    "reason": (
                        "Proton is produced by HK and PFK but is treated as a buffered species "
                        "outside the reduced state vector; it is explicitly excluded from the "
                        "mapped stoichiometric projection and no pH dynamics are claimed."
                    ),
                }
            ],
            "boundary_plan": {
                "state_variables": ["Glc", "G6P", "F6P", "F16BP"],
                "buffered": ["ATP", "ADP", "AMP", "Pi"],
                "source": "glucose supply boundary (explicit declaration, not an observed flux)",
                "sink": "F16BP boundary sink (explicit declaration, not an observed flux)",
                "excluded": [
                    "H+ (buffered, excluded from the mapped stoichiometry)",
                    "transport reactions",
                    "mitochondrial steps",
                    "glycogen branch",
                    "disease / inferred / black-box events",
                ],
                "conservation_scope": (
                    "Only the carbon skeleton of the four mapped pools can be checked. "
                    "Boundary source/sink fluxes and fixed ATP/ADP/AMP/Pi buffers break global "
                    "conservation, so no closed-system conservation claim is made."
                ),
            },
            "not_complete_glycolysis": (
                "Deliberately discontinuous HK -> PFK entry slice: PFK does not consume the PK "
                "substrate and the intermediate aldolase/TPI/GAPDH/PGK steps are absent. This "
                "fixture must never be described as complete glycolysis."
            ),
        },
        "records": records,
    }

    snapshot_payload = dump_json(snapshot)

    # ---------- write: raw bytes first, then the projection ----------
    for name in sorted(raw_documents):
        write_once(SOURCE / name, raw_documents[name]["payload"], force=force)
    write_once(SOURCE / "reactome_participant_entities.json", participant_projection_payload, force=force)
    write_once(FIXTURE / "reactome_snapshot.json", snapshot_payload, force=force)

    report = {
        "fixture": str(FIXTURE / "reactome_snapshot.json"),
        "sha256": sha256(snapshot_payload),
        "bytes": len(snapshot_payload),
        "release": RELEASE,
        "license": "CC0 1.0",
        "retrieved_at": RETRIEVED_AT,
        "records": [record["stIdVersion"] for record in records],
        "pathway": f"{PATHWAY['stId']} {PATHWAY['expected_version']}",
        "source_documents": [
            {
                "name": name,
                "sha256": source_documents[name]["sha256"],
                "bytes": source_documents[name]["bytes"],
            }
            for name in sorted(source_documents)
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
