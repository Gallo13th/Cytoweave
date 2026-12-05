"""Build a fixed Reactome snapshot fixture for the Stage E real-omics demonstration.

Fetches the selected reaction records from the Reactome Content Service, projects
the fields the E2 adapter consumes and writes a byte-stable snapshot fixture:

    tests/fixtures/reactome_<name>_release<RELEASE>.json

The snapshot records the release, retrieval date, source URL and projection, so
``load_reactome_snapshot`` can enforce both release and SHA-256.

Run from the repository root:

    python tools/data/make_reactome_snapshot.py <name> <stId> [<stId> ...]
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = Path(os.environ.get("CYTOWEAVE_FIXTURE_ROOT", ROOT / "tests" / "fixtures"))
BASE = "https://reactome.org/ContentService/data"
RELEASE = "98"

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


def fetch(path: str):
    request = urllib.request.Request(
        f"{BASE}/{path}", headers={"User-Agent": "cytoweave-stage-e-demo/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def project_participant(participant: dict) -> dict:
    return {key: participant.get(key) for key in PARTICIPANT_FIELDS if key in participant}


def project_record(record: dict) -> dict:
    projected = {key: record.get(key) for key in KEEP_FIELDS if key in record}
    for side in ("input", "output"):
        entries = record.get(side) or []
        projected[side] = [project_participant(item) for item in entries if isinstance(item, dict)]
    return projected


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    name, reaction_ids = argv[1], argv[2:]

    release = fetch("database/version")
    if str(release) != RELEASE:
        raise SystemExit(f"Reactome release drift: expected {RELEASE}, received {release!r}")
    records = []
    for reaction_id in reaction_ids:
        record = fetch(f"query/{reaction_id}")
        if not isinstance(record, dict) or record.get("schemaClass") != "Reaction":
            raise SystemExit(f"{reaction_id} is not a Reaction record")
        records.append(project_record(record))

    snapshot = {
        "schema": "cytoweave.reactome.snapshot/v1",
        "source": {
            "name": "Reactome",
            "release": RELEASE,
            "retrieved_at": "2026-12-04",
            "url": f"{BASE}/query/" + ",".join(reaction_ids),
            "version_url": f"{BASE}/database/version",
            "projection": (
                "Selected Content Service fields for reaction structure and evidence; "
                "reference accessions are declared separately in the demo entity maps."
            ),
        },
        "records": records,
    }
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    target = FIXTURE_ROOT / f"reactome_{name}_release{RELEASE}.json"
    payload = json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    target.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(json.dumps({
        "path": str(target),
        "sha256": digest,
        "reactions": [record["stIdVersion"] for record in records],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
