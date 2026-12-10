"""Build the fixed human-glycolysis Rhea/UniProt/ChEBI snapshot for Stage H.

Fetches the directional Rhea records that cross-reference the normal human
cytosol HK -> GPI -> PFK slice, their reversible masters and bidirectional
records, the exact ChEBI participants, and the human UniProt enzyme evidence
(HK1 P19367, GPI P06744, PFKM P08237).  Writes a byte-stable fixture:

    tests/fixtures/stage_h_human_glycolysis/
        rhea_snapshot.json
        snapshot.json                 (fixture manifest; written last)
        source/rhea_*.json|html
        source/uniprot_*.json|txt

The fixture is structure/evidence only.  It contains no kinetic parameters,
rates, fluxes or concentrations and must never be cited as measured kinetics.

Run from the repository root, after
``python tools/data/make_stage_h_reactome_snapshot.py`` (the manifest
cross-checks the Reactome fixture), and with the curated
``regulation_evidence.json`` already present:

    python tools/data/make_stage_h_rhea_snapshot.py [--force]

``--force`` is required to overwrite existing fixture bytes.

Rhea and UniProt are CC BY 4.0; the license documents are retained under
``source/``.  ChEBI identifiers are resolved through Reactome referenceEntity
cross-references (already in the Reactome fixture) and Rhea RDF compound
labels; only the identifiers and labels are retained here.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(
    os.environ.get(
        "CYTOWEAVE_STAGE_H_FIXTURE_ROOT",
        ROOT / "tests" / "fixtures" / "stage_h_human_glycolysis",
    )
)
SOURCE = FIXTURE / "source"
RETRIEVED_AT = "2026-12-09"
USER_AGENT = "cytoweave-stage-h-fixture/1.0"
RHEA_RELEASE = "2026_04"
UNIPROT_RELEASE = "2026_04"

RHEA_SPARQL = "https://sparql.rhea-db.org/sparql"
RHEA_VOID_URL = "https://sparql.rhea-db.org/.well-known/void"
RHEA_LICENSE_URL = "https://www.rhea-db.org/help/license-disclaimer"
UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_RELNOTES_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/relnotes.txt"
)

#: Functional order of the executable HK -> GPI -> PFK slice, then the reverse
#: GPI event used only as an evidence-only direction cross-check.
REACTION_ORDER = ("RHEA:17826", "RHEA:11817", "RHEA:16110", "RHEA:11818")
REACTIONS = {
    "RHEA:17826": {
        "master": "RHEA:17825",
        "bidirectional": "RHEA:17828",
        "generic_parent": "RHEA:22740",
        "generic_directional_parent": "RHEA:22741",
        "generic_bidirectional_parent": "RHEA:22743",
        "reactome": "R-HSA-70420",
        "reactome_version": "R-HSA-70420.7",
        "accession": "P19367",
        "slice_role": "executable",
        "role_in_slice": "hexokinase (HK1 evidence; Reactome catalyst is an HK1/2/3/GCK/HKDC1 aggregate)",
    },
    "RHEA:11817": {
        "master": "RHEA:11816",
        "bidirectional": "RHEA:11819",
        "generic_parent": None,
        "generic_directional_parent": None,
        "generic_bidirectional_parent": None,
        "reactome": "R-HSA-70471",
        "reactome_version": "R-HSA-70471.6",
        "accession": "P06744",
        "slice_role": "executable",
        "role_in_slice": "glucose-6-phosphate isomerase (forward)",
    },
    "RHEA:16110": {
        "master": "RHEA:16109",
        "bidirectional": "RHEA:16112",
        "generic_parent": None,
        "generic_directional_parent": None,
        "generic_bidirectional_parent": None,
        "reactome": "R-HSA-70467",
        "reactome_version": "R-HSA-70467.8",
        "accession": "P08237",
        "slice_role": "executable",
        "role_in_slice": "phosphofructokinase (PFKM evidence; Reactome catalyst is an aggregate PFK tetramer)",
    },
    "RHEA:11818": {
        "master": "RHEA:11816",
        "bidirectional": "RHEA:11819",
        "generic_parent": None,
        "generic_directional_parent": None,
        "generic_bidirectional_parent": None,
        "reactome": "R-HSA-70475",
        "reactome_version": "R-HSA-70475.6",
        "accession": "P06744",
        "slice_role": "evidence_only",
        "role_in_slice": "glucose-6-phosphate isomerase (reverse direction cross-check)",
    },
}

ENZYME_PLAN = {
    "P19367": {
        "master_reaction_id": "RHEA:17825",
        "physiological_reaction_ids": ("RHEA:17826",),
        "gene": "HK1",
        "protein_name": "Hexokinase-1",
        "review_status": "UniProtKB reviewed (Swiss-Prot)",
        "entry_version": 264,
        "taxon_id": 9606,
        "organism": "Homo sapiens",
        "evidence_codes": ("ECO:0000250",),
    },
    "P06744": {
        "master_reaction_id": "RHEA:11816",
        "physiological_reaction_ids": ("RHEA:11817", "RHEA:11818"),
        "gene": "GPI",
        "protein_name": "Glucose-6-phosphate isomerase",
        "review_status": "UniProtKB reviewed (Swiss-Prot)",
        "entry_version": 256,
        "taxon_id": 9606,
        "organism": "Homo sapiens",
        "evidence_codes": ("ECO:0000269",),
    },
    "P08237": {
        "master_reaction_id": "RHEA:16109",
        "physiological_reaction_ids": ("RHEA:16110",),
        "gene": "PFKM",
        "protein_name": "ATP-dependent 6-phosphofructokinase, muscle type",
        "review_status": "UniProtKB reviewed (Swiss-Prot)",
        "entry_version": 255,
        "taxon_id": 9606,
        "organism": "Homo sapiens",
        "evidence_codes": ("ECO:0000255",),
    },
}

#: Exact ChEBI identity of every canonical Stage H pool.  ``role`` states how
#: the pool is used by the HK -> PFK slice; non-participant regulators are still
#: listed because the regulation evidence manifest refers to them.
ENTITY_MAP = (
    ("Glc", "CHEBI:4167", "D-glucose", "state", "substrate"),
    ("G6P", "CHEBI:58225", "alpha-D-glucose 6-phosphate", "state", "intermediate"),
    ("F6P", "CHEBI:57634", "beta-D-fructose 6-phosphate", "state", "intermediate"),
    ("F16BP", "CHEBI:32966", "beta-D-fructose 1,6-bisphosphate", "state", "product / boundary sink"),
    ("ATP", "CHEBI:30616", "ATP", "currency_buffer", "phosphoryl donor"),
    ("ADP", "CHEBI:456216", "ADP", "currency_buffer", "phosphoryl acceptor"),
    ("AMP", "CHEBI:456215", "AMP", "regulator", "PFK allosteric regulator (evidence-only)"),
    ("Pi", "CHEBI:43474", "phosphate", "regulator", "HK product-inhibition relief (evidence-only)"),
)

#: Rhea participants that are not part of the canonical entity map.
PARTICIPANT_EXCEPTIONS = {
    "CHEBI:61548": {
        "canonical_id": "G6P",
        "relation": "pool_equivalence_not_exact",
        "evidence": (
            "The Rhea HK reaction RHEA:17826 produces anomer-unspecified D-glucose "
            "6-phosphate (CHEBI:61548), whereas the Reactome G6P entity and the GPI substrate "
            "are alpha-D-glucose 6-phosphate(2-) (CHEBI:58225). They are the same metabolite "
            "pool after rapid anomer equilibration but are NOT the same ChEBI entity; this "
            "correspondence is declared for equation cross-checking only and must not be used "
            "as an exact identity merge."
        ),
    },
    "CHEBI:15378": {
        "canonical_id": None,
        "relation": "excluded_buffered",
        "evidence": (
            "Proton produced by HK/PFK; treated as a buffered species outside the reduced "
            "state vector and explicitly excluded from the mapped stoichiometric projection. "
            "No pH dynamics are claimed."
        ),
    },
}

#: Exact participant multisets per directed Rhea record (all coefficients 1).
EXPECTED_PARTS = {
    "RHEA:17826": {
        "reactants": ("CHEBI:30616", "CHEBI:4167"),
        "products": ("CHEBI:15378", "CHEBI:456216", "CHEBI:61548"),
    },
    "RHEA:11817": {"reactants": ("CHEBI:58225",), "products": ("CHEBI:57634",)},
    "RHEA:11818": {"reactants": ("CHEBI:57634",), "products": ("CHEBI:58225",)},
    "RHEA:16110": {
        "reactants": ("CHEBI:30616", "CHEBI:57634"),
        "products": ("CHEBI:15378", "CHEBI:32966", "CHEBI:456216"),
    },
}

EXPECTED_EQUATIONS = {
    "RHEA:17826": (
        "D-glucose + ATP => D-glucose 6-phosphate + ADP + H(+)",
        "D-glucose + ATP = D-glucose 6-phosphate + ADP + H(+)",
        "D-glucose + ATP <=> D-glucose 6-phosphate + ADP + H(+)",
    ),
    "RHEA:11817": (
        "alpha-D-glucose 6-phosphate => beta-D-fructose 6-phosphate",
        "alpha-D-glucose 6-phosphate = beta-D-fructose 6-phosphate",
        "alpha-D-glucose 6-phosphate <=> beta-D-fructose 6-phosphate",
    ),
    "RHEA:11818": (
        "beta-D-fructose 6-phosphate => alpha-D-glucose 6-phosphate",
        "alpha-D-glucose 6-phosphate = beta-D-fructose 6-phosphate",
        "alpha-D-glucose 6-phosphate <=> beta-D-fructose 6-phosphate",
    ),
    "RHEA:16110": (
        "beta-D-fructose 6-phosphate + ATP => beta-D-fructose 1,6-bisphosphate + ADP + H(+)",
        "beta-D-fructose 6-phosphate + ATP = beta-D-fructose 1,6-bisphosphate + ADP + H(+)",
        "beta-D-fructose 6-phosphate + ATP <=> beta-D-fructose 1,6-bisphosphate + ADP + H(+)",
    ),
}

CHEBI_IRI = "http://purl.obolibrary.org/obo/CHEBI_"
RHEA_IRI = "http://rdf.rhea-db.org/"
PUBMED_IRI = "http://rdf.ncbi.nlm.nih.gov/pubmed/"
RHEA_ID = re.compile(r"RHEA:[1-9][0-9]*")
CHEBI_ID = re.compile(r"CHEBI:[1-9][0-9]*")
PMID = re.compile(r"/([1-9][0-9]*)$")
SHA256 = re.compile(r"[0-9a-f]{64}")


def fail(message: str) -> None:
    raise SystemExit(f"stage-h rhea builder: {message}")


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def dump_json(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def fetch(url: str, *, accept: str | None = None) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if accept is not None:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError) as error:  # pragma: no cover - network
        fail(f"fetch failed for {url}: {error}")


def sparql(query: str) -> tuple[bytes, str]:
    url = RHEA_SPARQL + "?" + urllib.parse.urlencode(
        {"query": query, "format": "application/sparql-results+json"}
    )
    return fetch(url, accept="application/sparql-results+json"), url


def value(row: dict, key: str, default=None):
    return row.get(key, {}).get("value", default)


def rows_of(payload: bytes, label: str) -> list[dict]:
    try:
        body = json.loads(payload.decode("utf-8"))
        rows = body["results"]["bindings"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError) as error:
        fail(f"{label} is not a valid SPARQL JSON result: {error}")
    if not isinstance(rows, list) or not rows:
        fail(f"{label} returned no rows")
    return rows


def normalize_rhea_license(payload: bytes) -> bytes:
    """Remove only the per-request Cloudflare challenge, not the license page."""

    text = payload.decode("utf-8")
    challenge = re.compile(
        r"<script>\(function\(\)\{function c\(\).*?window\.__CF\$cv\$params.*?</script>(?=</body>)",
        re.DOTALL,
    )
    normalized, count = challenge.subn("", text)
    if count > 1:
        fail(f"expected at most one Cloudflare challenge, found {count}")
    if "Creative Commons Attribution 4.0 International (CC BY 4.0) License" not in normalized:
        fail("Rhea CC BY 4.0 license text is missing from the fetched license page")
    return normalized.encode("utf-8")


def write_once(path: Path, payload: bytes, *, force: bool) -> None:
    if path.exists() and not force:
        fail(
            f"refusing to overwrite existing fixture {path}; "
            "re-run with --force for an intentional maintainer rebuild"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def check_release_documents(void_payload: bytes, relnotes_payload: bytes) -> None:
    void_text = void_payload.decode("utf-8", "replace")
    require(
        f"release {RHEA_RELEASE} (" in void_text,
        f"Rhea release drift: {RHEA_RELEASE} not declared by the SPARQL VOID document",
    )
    notes = relnotes_payload.decode("utf-8", "replace")
    require(
        f"Release {UNIPROT_RELEASE}" in notes,
        f"UniProt release drift: {UNIPROT_RELEASE} not declared by the current release notes",
    )


def directed_participant_query() -> str:
    values = " ".join(f"<{RHEA_IRI}{rhea_id.split(':')[1]}>" for rhea_id in REACTION_ORDER)
    return (
        "PREFIX rh: <http://rdf.rhea-db.org/>\n"
        "SELECT ?reaction ?accession ?equation ?role ?participant ?coefficient ?compound ?chebi ?name\n"
        "WHERE {\n"
        f"  VALUES ?reaction {{ {values} }}\n"
        "  ?reaction rh:accession ?accession ; rh:equation ?equation .\n"
        '  { ?reaction rh:substrates ?side . BIND("reactant" AS ?role) }\n'
        "  UNION\n"
        '  { ?reaction rh:products ?side . BIND("product" AS ?role) }\n'
        "  ?side rh:contains ?participant .\n"
        "  ?participant rh:compound ?compound .\n"
        "  OPTIONAL { ?participant rh:coefficient ?coefficient }\n"
        "  ?compound rh:chebi ?chebi ; rh:name ?name .\n"
        "} ORDER BY ?reaction ?role ?chebi"
    )


def hierarchy_query(ids: tuple[str, ...]) -> str:
    values = " ".join(f"<{RHEA_IRI}{rhea_id.split(':')[1]}>" for rhea_id in ids)
    return (
        "PREFIX rh: <http://rdf.rhea-db.org/>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?reaction ?accession ?equation ?status ?balanced ?transport ?substrates ?products\n"
        '       (GROUP_CONCAT(DISTINCT ?subclass; separator=" ") AS ?subclasses)\n'
        '       (GROUP_CONCAT(DISTINCT ?citation; separator=" ") AS ?citations)\n'
        '       (GROUP_CONCAT(DISTINCT ?bidirectional; separator=" ") AS ?bidirectionals)\n'
        "WHERE {\n"
        f"  VALUES ?reaction {{ {values} }}\n"
        "  ?reaction rh:accession ?accession ; rh:equation ?equation .\n"
        "  OPTIONAL { ?reaction rh:status ?status }\n"
        "  OPTIONAL { ?reaction rh:isChemicallyBalanced ?balanced }\n"
        "  OPTIONAL { ?reaction rh:isTransport ?transport }\n"
        "  OPTIONAL { ?reaction rh:substrates ?substrates }\n"
        "  OPTIONAL { ?reaction rh:products ?products }\n"
        "  OPTIONAL { ?reaction rdfs:subClassOf ?subclass }\n"
        "  OPTIONAL { ?reaction rh:citation ?citation }\n"
        "  OPTIONAL { ?reaction rh:bidirectionalReaction ?bidirectional }\n"
        "} GROUP BY ?reaction ?accession ?equation ?status ?balanced ?transport "
        "?substrates ?products ORDER BY ?reaction"
    )


def compound_query(chebi_ids: tuple[str, ...]) -> str:
    values = " ".join(f"<{CHEBI_IRI}{chebi_id.split(':')[1]}>" for chebi_id in chebi_ids)
    return (
        "PREFIX rh: <http://rdf.rhea-db.org/>\n"
        "SELECT ?chebi ?name\n"
        "WHERE {\n"
        f"  VALUES ?chebi {{ {values} }}\n"
        "  ?compound rh:chebi ?chebi ; rh:name ?name .\n"
        "} ORDER BY ?chebi ?name"
    )


def index_hierarchy(rows: list[dict]) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for row in rows:
        accession = value(row, "accession")
        require(bool(accession), "hierarchy row without accession")
        entry = indexed.setdefault(
            accession,
            {
                "equation": set(),
                "status": set(),
                "balanced": set(),
                "transport": set(),
                "substrates": set(),
                "products": set(),
                "subclass": set(),
                "citations": set(),
                "bidirectional": set(),
            },
        )
        entry["equation"].add(value(row, "equation"))
        for key in ("status", "balanced", "transport", "substrates", "products"):
            observed = value(row, key)
            if observed is not None:
                entry[key].add(observed)
        for token in (value(row, "subclasses") or "").split():
            entry["subclass"].add(token)
        for token in (value(row, "bidirectionals") or "").split():
            entry["bidirectional"].add(token)
        for token in (value(row, "citations") or "").split():
            match = PMID.search(token)
            if match:
                entry["citations"].add(int(match.group(1)))
    for accession, entry in indexed.items():
        require(len(entry["equation"]) == 1, f"{accession}: inconsistent Rhea equations")
        entry["equation"] = entry["equation"].pop()
    return indexed


def project_uniprot(accession: str, payload: bytes) -> dict:
    """Project the minimal reviewed-entry evidence and pin the raw response digest."""

    plan = ENZYME_PLAN[accession]
    try:
        record = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        fail(f"UniProt {accession} is not valid UTF-8 JSON: {error}")
    require(record.get("primaryAccession") == accession, f"UniProt accession drift for {accession}")
    require(
        record["entryAudit"]["entryVersion"] == plan["entry_version"],
        f"UniProt {accession}: entry-version drift "
        f"{record['entryAudit']['entryVersion']!r} != {plan['entry_version']!r}",
    )
    require(record.get("entryType") == plan["review_status"], f"UniProt {accession}: review-status drift")
    require(record["organism"]["taxonId"] == plan["taxon_id"], f"UniProt {accession}: taxon drift")
    require(record["organism"]["scientificName"] == plan["organism"], f"UniProt {accession}: organism drift")
    gene_names = sorted(
        {
            item.get("geneName", {}).get("value")
            for item in record.get("genes", [])
            if isinstance(item, dict) and item.get("geneName", {}).get("value")
        }
    )
    require(plan["gene"] in gene_names, f"UniProt {accession}: gene {plan['gene']!r} not annotated")
    protein_name = record["proteinDescription"]["recommendedName"]["fullName"]["value"]
    require(protein_name == plan["protein_name"], f"UniProt {accession}: protein-name drift")

    master_id = plan["master_reaction_id"]
    catalytic = [
        item
        for item in record.get("comments", [])
        if item.get("commentType") == "CATALYTIC ACTIVITY"
        and any(
            ref == {"database": "Rhea", "id": master_id}
            for ref in item.get("reaction", {}).get("reactionCrossReferences", [])
        )
    ]
    require(
        len(catalytic) == 1,
        f"UniProt {accession}: expected exactly one catalytic annotation for {master_id}",
    )
    comment = catalytic[0]
    reaction = comment["reaction"]
    physiological_ids = sorted(
        {
            item["reactionCrossReference"]["id"]
            for item in comment.get("physiologicalReactions", [])
            if isinstance(item.get("reactionCrossReference"), dict)
        }
    )
    for expected in plan["physiological_reaction_ids"]:
        require(
            expected in physiological_ids,
            f"UniProt {accession}: physiological reaction {expected} not annotated",
        )
    evidence_codes = sorted(
        {item["evidenceCode"] for item in reaction.get("evidences", []) if item.get("evidenceCode")}
    )
    cross_references = sorted(
        (
            {"database": ref["database"], "id": ref["id"]}
            for ref in reaction.get("reactionCrossReferences", [])
            if isinstance(ref, dict) and ref.get("database") and ref.get("id")
        ),
        key=lambda item: (item["database"], item["id"]),
    )
    return {
        "schema": "cytoweave.uniprot.enzyme_evidence_projection/v1",
        "source": "UniProtKB",
        "release": UNIPROT_RELEASE,
        "retrieved_at": RETRIEVED_AT,
        "accession": accession,
        "source_url": UNIPROT_ENTRY_URL.format(accession=accession),
        "response_sha256": sha256(payload),
        "response_bytes": len(payload),
        "projection_note": (
            "Minimal projection of a UniProtKB reviewed human entry: identity, organism, gene, "
            "recommended protein name and the single CATALYTIC ACTIVITY annotation whose Rhea "
            "master reaction matches this fixture, with its physiological Rhea reactions, "
            "evidence codes and cross-references. The full entry JSON is not redistributed; "
            "response_sha256 pins the acquisition-time raw response bytes."
        ),
        "entry": {
            "accession": record["primaryAccession"],
            "entry_version": record["entryAudit"]["entryVersion"],
            "entry_type": record["entryType"],
            "organism": {
                "taxon_id": record["organism"]["taxonId"],
                "scientific_name": record["organism"]["scientificName"],
            },
            "gene_names": gene_names,
            "protein_name": protein_name,
            "catalytic_activity": {
                "master_reaction_id": master_id,
                "equation": reaction.get("name"),
                "physiological_reaction_ids": physiological_ids,
                "evidence_codes": evidence_codes,
                "reaction_cross_references": cross_references,
            },
        },
    }


def enzyme_record(accession: str, master_id: str, directed_id: str, projection: dict) -> dict:
    entry = projection["entry"]
    catalytic = entry["catalytic_activity"]
    require(
        catalytic["master_reaction_id"] == master_id,
        f"{accession}: projected master reaction does not match {master_id}",
    )
    require(
        directed_id in catalytic["physiological_reaction_ids"],
        f"{accession}: no physiological reaction annotation for {directed_id}",
    )
    genes = entry["gene_names"]
    return {
        "accession": accession,
        "entry_version": entry["entry_version"],
        "gene": next((item for item in genes if item), ""),
        "protein_name": entry["protein_name"],
        "review_status": entry["entry_type"],
        "taxon_id": entry["organism"]["taxon_id"],
        "organism": entry["organism"]["scientific_name"],
        "catalyzed_reaction_id": master_id,
        "physiological_reaction_id": directed_id,
        "evidence_codes": sorted(catalytic["evidence_codes"]),
        "source_url": UNIPROT_ENTRY_URL.format(accession=accession),
        "response_sha256": projection["response_sha256"],
    }


def validate_enzyme(record: dict, plan: dict, label: str) -> None:
    for key in ("gene", "protein_name", "review_status", "taxon_id", "organism", "entry_version"):
        require(
            record[key] == plan[key],
            f"{label}: enzyme {key} drift {record[key]!r} != {plan[key]!r}",
        )
    require(
        tuple(record["evidence_codes"]) == tuple(sorted(plan["evidence_codes"])),
        f"{label}: evidence-code drift {record['evidence_codes']!r}",
    )


def reaction_participants(rows: list[dict], directed_id: str) -> tuple[list[dict], list[dict]]:
    selected = [row for row in rows if value(row, "accession") == directed_id]
    require(bool(selected), f"{directed_id}: no participant rows returned")
    equations = {value(row, "equation") for row in selected}
    require(len(equations) == 1, f"{directed_id}: inconsistent equations {equations!r}")
    sides: dict[str, list[dict]] = {"reactants": [], "products": []}
    for row in selected:
        role = value(row, "role")
        side = "reactants" if role == "reactant" else "products"
        chebi_id = f"CHEBI:{value(row, 'chebi').rsplit('_', 1)[-1]}"
        coefficient = int(value(row, "coefficient", 1))
        require(coefficient == 1, f"{directed_id}: unexpected coefficient {coefficient}")
        sides[side].append({"chebi_id": chebi_id, "name": value(row, "name"), "coefficient": coefficient})
    for entries in sides.values():
        entries.sort(key=lambda item: item["chebi_id"])
    return sides["reactants"], sides["products"]


def validate_parts(directed_id: str, reactants: list[dict], products: list[dict]) -> None:
    expected = EXPECTED_PARTS[directed_id]
    observed_reactants = tuple(item["chebi_id"] for item in reactants)
    observed_products = tuple(item["chebi_id"] for item in products)
    require(
        observed_reactants == expected["reactants"],
        f"{directed_id}: reactant ChEBI set drift {observed_reactants!r}",
    )
    require(
        observed_products == expected["products"],
        f"{directed_id}: product ChEBI set drift {observed_products!r}",
    )


def validate_equation(directed_id: str, equations: tuple[str, str, str]) -> None:
    expected = EXPECTED_EQUATIONS[directed_id]
    require(equations == expected, f"{directed_id}: equation drift {equations!r} != {expected!r}")


def participant_mapping(reactants: list[dict], products: list[dict]) -> dict:
    exact = {chebi_id: canonical for canonical, chebi_id, *_ in ENTITY_MAP}
    mapping: dict[str, dict] = {}
    for side, entries in (("reactant", reactants), ("product", products)):
        for entry in entries:
            chebi_id = entry["chebi_id"]
            if chebi_id in exact:
                mapping[chebi_id] = {
                    "canonical_id": exact[chebi_id],
                    "relation": "exact",
                    "role": side,
                }
            elif chebi_id in PARTICIPANT_EXCEPTIONS:
                exception = PARTICIPANT_EXCEPTIONS[chebi_id]
                mapping[chebi_id] = {
                    "canonical_id": exception["canonical_id"],
                    "relation": exception["relation"],
                    "role": side,
                    "evidence": exception["evidence"],
                }
            else:
                fail(f"unmapped Rhea participant {chebi_id}")
    return dict(sorted(mapping.items()))


def main(argv: list[str]) -> int:
    force = "--force" in argv
    reactome_path = FIXTURE / "reactome_snapshot.json"
    regulation_path = FIXTURE / "regulation_evidence.json"
    require(reactome_path.exists(), f"missing Reactome fixture {reactome_path}; run the Reactome builder first")
    require(regulation_path.exists(), f"missing curated {regulation_path}")

    raw_documents: dict[str, dict] = {}

    void_payload = fetch(RHEA_VOID_URL)
    relnotes_payload = fetch(UNIPROT_RELNOTES_URL)
    check_release_documents(void_payload, relnotes_payload)
    raw_documents["rhea_void.html"] = {
        "url": RHEA_VOID_URL,
        "payload": void_payload,
        "kind": "Rhea release declaration (VOID description)",
    }
    raw_documents["uniprot_release_notes.txt"] = {
        "url": UNIPROT_RELNOTES_URL,
        "payload": relnotes_payload,
        "kind": "UniProt release declaration",
    }
    license_payload = normalize_rhea_license(fetch(RHEA_LICENSE_URL))
    raw_documents["rhea_license.html"] = {
        "url": RHEA_LICENSE_URL,
        "payload": license_payload,
        "kind": "Rhea CC BY 4.0 license statement",
        "normalization": (
            "Remove at most one request-specific Cloudflare challenge script immediately before "
            "</body>; the CC BY 4.0 license text and all other bytes are retained."
        ),
    }

    participants_query = directed_participant_query()
    participants_payload, participants_url = sparql(participants_query)
    participant_rows = rows_of(participants_payload, "directed reaction participants")
    raw_documents["rhea_directed_reactions.json"] = {
        "url": participants_url,
        "payload": participants_payload,
        "kind": "Rhea directed-reaction participants (ChEBI + coefficients)",
    }

    directed_query = hierarchy_query(REACTION_ORDER)
    directed_payload, directed_url = sparql(directed_query)
    directed_hierarchy = index_hierarchy(rows_of(directed_payload, "directed reaction hierarchy"))
    raw_documents["rhea_directed_hierarchy.json"] = {
        "url": directed_url,
        "payload": directed_payload,
        "kind": "Rhea directed-reaction hierarchy, direction and citations",
    }

    relation_ids = tuple(
        sorted(
            {plan["master"] for plan in REACTIONS.values()}
            | {plan["bidirectional"] for plan in REACTIONS.values()}
        )
    )
    relation_query = hierarchy_query(relation_ids)
    relation_payload, relation_url = sparql(relation_query)
    relation_hierarchy = index_hierarchy(rows_of(relation_payload, "master reaction hierarchy"))
    raw_documents["rhea_master_hierarchy.json"] = {
        "url": relation_url,
        "payload": relation_payload,
        "kind": "Rhea reversible-master and bidirectional-record metadata",
    }

    compound_ids = tuple(
        sorted({chebi_id for _, chebi_id, *_ in ENTITY_MAP} | set(PARTICIPANT_EXCEPTIONS))
    )
    compound_payload, compound_url = sparql(compound_query(compound_ids))
    compound_names: dict[str, list[str]] = {}
    for row in rows_of(compound_payload, "compound references"):
        chebi_id = f"CHEBI:{value(row, 'chebi').rsplit('_', 1)[-1]}"
        compound_names.setdefault(chebi_id, []).append(value(row, "name"))
    for chebi_id in compound_ids:
        require(chebi_id in compound_names, f"Rhea has no compound label for {chebi_id}")
        compound_names[chebi_id] = sorted(set(compound_names[chebi_id]))
    raw_documents["rhea_compound_references.json"] = {
        "url": compound_url,
        "payload": compound_payload,
        "kind": "Rhea RDF compound labels for the canonical ChEBI identities",
    }
    for canonical, chebi_id, rhea_label, *_ in ENTITY_MAP:
        require(
            rhea_label in compound_names[chebi_id],
            f"{canonical} {chebi_id}: expected Rhea label {rhea_label!r}, "
            f"observed {compound_names[chebi_id]!r}",
        )

    uniprot_projections: dict[str, dict] = {}
    for accession in sorted(ENZYME_PLAN):
        payload = fetch(UNIPROT_ENTRY_URL.format(accession=accession))
        projection = project_uniprot(accession, payload)
        uniprot_projections[accession] = projection
        raw_documents[f"uniprot_{accession}.json"] = {
            "url": UNIPROT_ENTRY_URL.format(accession=accession),
            "payload": dump_json(projection),
            "kind": (
                "projected UniProtKB reviewed human enzyme evidence (CC BY 4.0; raw response "
                "SHA-256 recorded inside the projection)"
            ),
        }

    # ---------- build the directed reaction records ----------
    records = []
    for directed_id in REACTION_ORDER:
        plan = REACTIONS[directed_id]
        directed_meta = directed_hierarchy.get(directed_id)
        require(directed_meta is not None, f"{directed_id}: missing hierarchy metadata")
        expected_directed_classes = {RHEA_IRI + "DirectionalReaction"}
        if plan["generic_directional_parent"] is not None:
            expected_directed_classes.add(
                RHEA_IRI + plan["generic_directional_parent"].split(":")[1]
            )
        require(
            directed_meta["subclass"] == expected_directed_classes,
            f"{directed_id}: unexpected Rhea superclass set ({directed_meta['subclass']!r})",
        )
        require(directed_meta["balanced"] == {"true"}, f"{directed_id}: not chemically balanced")
        require(directed_meta["transport"] == {"false"}, f"{directed_id}: unexpected transport reaction")
        require(directed_meta["status"] == {RHEA_IRI + "Approved"}, f"{directed_id}: reaction not approved")

        substrates = directed_meta["substrates"]
        products = directed_meta["products"]
        require(len(substrates) == 1 and len(products) == 1, f"{directed_id}: ambiguous side nodes")
        substrate_node = next(iter(substrates))
        product_node = next(iter(products))
        master_number = plan["master"].split(":")[1]
        forward_nodes = (f"{RHEA_IRI}{master_number}_L", f"{RHEA_IRI}{master_number}_R")
        reverse_nodes = (forward_nodes[1], forward_nodes[0])
        orientation = (
            "forward"
            if (substrate_node, product_node) == forward_nodes
            else "reverse"
            if (substrate_node, product_node) == reverse_nodes
            else None
        )
        require(
            orientation is not None,
            f"{directed_id}: side nodes do not name the expected master {plan['master']}",
        )
        expected_orientation = "forward" if plan["slice_role"] == "executable" else "reverse"
        require(
            orientation == expected_orientation,
            f"{directed_id}: orientation {orientation!r} differs from the planned "
            f"{expected_orientation!r} direction relative to {plan['master']}",
        )
        require(
            directed_meta["equation"] == EXPECTED_EQUATIONS[directed_id][0],
            f"{directed_id}: directed equation drift {directed_meta['equation']!r}",
        )

        master_meta = relation_hierarchy.get(plan["master"])
        require(master_meta is not None, f"{plan['master']}: missing master metadata")
        require(
            master_meta["equation"] == EXPECTED_EQUATIONS[directed_id][1],
            f"{plan['master']}: master equation drift {master_meta['equation']!r}",
        )
        require("=" in master_meta["equation"], f"{plan['master']}: master equation is not reversible")
        require(
            master_meta["bidirectional"] == {RHEA_IRI + plan["bidirectional"].split(":")[1]},
            f"{plan['master']}: bidirectional record drift {master_meta['bidirectional']!r}",
        )
        expected_master_classes = {RHEA_IRI + "Reaction"}
        if plan["generic_parent"] is not None:
            expected_master_classes.add(RHEA_IRI + plan["generic_parent"].split(":")[1])
        require(
            master_meta["subclass"] == expected_master_classes,
            f"{plan['master']}: unexpected master superclass {master_meta['subclass']!r}",
        )
        bidirectional_meta = relation_hierarchy.get(plan["bidirectional"])
        require(bidirectional_meta is not None, f"{plan['bidirectional']}: missing bidirectional metadata")
        require(
            bidirectional_meta["equation"] == EXPECTED_EQUATIONS[directed_id][2],
            f"{plan['bidirectional']}: bidirectional equation drift {bidirectional_meta['equation']!r}",
        )
        expected_bidirectional_classes = {RHEA_IRI + "BidirectionalReaction"}
        if plan["generic_bidirectional_parent"] is not None:
            expected_bidirectional_classes.add(
                RHEA_IRI + plan["generic_bidirectional_parent"].split(":")[1]
            )
        require(
            bidirectional_meta["subclass"] == expected_bidirectional_classes,
            f"{plan['bidirectional']}: unexpected bidirectional superclass set",
        )

        reactants, reaction_products = reaction_participants(participant_rows, directed_id)
        validate_parts(directed_id, reactants, reaction_products)
        validate_equation(
            directed_id,
            (
                directed_meta["equation"],
                master_meta["equation"],
                bidirectional_meta["equation"],
            ),
        )

        enzyme = enzyme_record(
            plan["accession"], plan["master"], directed_id, uniprot_projections[plan["accession"]]
        )
        validate_enzyme(enzyme, ENZYME_PLAN[plan["accession"]], f"{directed_id}/{plan['accession']}")

        records.append(
            {
                "reaction_id": directed_id,
                "master_id": plan["master"],
                "bidirectional_id": plan["bidirectional"],
                "direction": "left-to-right",
                "direction_relative_to_master": orientation,
                "equation": directed_meta["equation"],
                "master_equation": master_meta["equation"],
                "bidirectional_equation": bidirectional_meta["equation"],
                "reactants": reactants,
                "products": reaction_products,
                "participant_mapping": participant_mapping(reactants, reaction_products),
                "enzymes": [enzyme],
                "citations": sorted(directed_meta["citations"]),
                "status": "approved",
                "is_chemically_balanced": True,
                "is_transport": False,
                "generic_parent_id": REACTIONS[directed_id]["generic_parent"],
                "evidence_scope": (
                    "Rhea directional structure plus UniProt human enzyme annotation; "
                    "no kinetic, flux or concentration claim is inherited."
                ),
                "slice_role": plan["slice_role"],
                "role_in_slice": plan["role_in_slice"],
                "species_context": {
                    "taxon_id": ENZYME_PLAN[plan["accession"]]["taxon_id"],
                    "organism": ENZYME_PLAN[plan["accession"]]["organism"],
                    "evidence": (
                        f"UniProt {plan['accession']} ({ENZYME_PLAN[plan['accession']]['gene']}) "
                        "catalysed/physiological reaction annotation"
                    ),
                },
                "source_url": f"https://www.rhea-db.org/rhea/{directed_id.split(':')[1]}",
                "cross_references": {
                    "reactome": [
                        {
                            "stId": plan["reactome"],
                            "stIdVersion": plan["reactome_version"],
                        }
                    ]
                },
            }
        )
    records.sort(key=lambda item: item["reaction_id"])

    entity_map_entries = [
        {
            "chebi_id": chebi_id,
            "canonical_id": canonical_id,
            "relation": "exact",
            "evidence": (
                (
                    f"Rhea RDF label {rhea_label!r} for {chebi_id}; the Reactome referenceEntity "
                    "ChEBI identity is checked in reactome_snapshot.json participant_entities. The "
                    "protonation state is part of the identity and is not silently merged with "
                    "other forms."
                )
                if role in {"state", "currency_buffer"}
                else (
                    f"Rhea RDF label {rhea_label!r} for {chebi_id}; this pool is not a participant "
                    "of the selected reactions. It is declared here only because the evidence-only "
                    "regulation manifest refers to it; no reaction stoichiometry uses it, and no "
                    "other protonation form may be substituted silently."
                )
            ),
            "role": role,
            "usage": usage,
            "rhea_names": compound_names[chebi_id],
        }
        for canonical_id, chebi_id, rhea_label, role, usage in ENTITY_MAP
    ]

    cross_source_correspondence = [
        {
            "rhea_chebi_id": chebi_id,
            "canonical_id": exception["canonical_id"],
            "relation": exception["relation"],
            "evidence": exception["evidence"],
        }
        for chebi_id, exception in sorted(PARTICIPANT_EXCEPTIONS.items())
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
        if "normalization" in declaration:
            source_documents[name]["normalization"] = declaration["normalization"]

    snapshot = {
        "schema": "cytoweave.rhea.snapshot/v1",
        "release": RHEA_RELEASE,
        "uniprot_release": UNIPROT_RELEASE,
        "retrieved_at": RETRIEVED_AT,
        "license": "CC BY 4.0",
        "license_urls": {
            "Rhea": RHEA_LICENSE_URL,
            "UniProt": "https://www.uniprot.org/help/license",
            "ChEBI": "https://www.ebi.ac.uk/chebi/aboutChebiForward.do",
        },
        "release_urls": {
            "Rhea": RHEA_VOID_URL,
            "UniProt": UNIPROT_RELNOTES_URL,
        },
        "taxon_id": 9606,
        "organism": "Homo sapiens",
        "scope": (
            "Selected human (taxon 9606) Rhea directional reactions for the HK -> GPI -> PFK "
            "cytosol slice, their reversible masters/bidirectional records, exact ChEBI pool "
            "identities, and UniProt human enzyme evidence. Structure and evidence only; no "
            "kinetic parameters, rates, fluxes or concentrations."
        ),
        "source_documents": source_documents,
        "entity_map": {
            "map_version": "stage-h-human-glycolysis-entity-map-v1",
            "source_release": RHEA_RELEASE,
            "entries": entity_map_entries,
        },
        "cross_source_correspondence": cross_source_correspondence,
        "slice": {
            "slice_id": "stage_h_human_glycolysis_hk_to_pfk_cytosol_v1",
            "executable_reaction_ids": [
                directed_id for directed_id in REACTION_ORDER if REACTIONS[directed_id]["slice_role"] == "executable"
            ],
            "evidence_only_reaction_ids": [
                directed_id for directed_id in REACTION_ORDER if REACTIONS[directed_id]["slice_role"] == "evidence_only"
            ],
            "mapping_policy": (
                "Only the eight canonical pools are exact entity identities. Rhea's "
                "anomer-unspecified HK product CHEBI:61548 is declared a pool-equivalence "
                "correspondence, never an exact identity; the buffered proton CHEBI:15378 is "
                "explicitly excluded from the mapped stoichiometry."
            ),
        },
        "records": records,
    }
    snapshot_payload = dump_json(snapshot)

    # ---------- build the fixture manifest (offline-verifiable digests) ----------
    reactome_payload = reactome_path.read_bytes()
    reactome = json.loads(reactome_payload.decode("utf-8"))
    require(
        reactome.get("schema") == "cytoweave.reactome.snapshot/v1",
        "Reactome fixture schema mismatch",
    )
    require(reactome.get("source", {}).get("release") == "98", "Reactome fixture release mismatch")
    reactome_docs = reactome.get("source_documents") or {}
    reactome_entities = {
        entry["reference_entity"]["chebi_id"]: entry["reference_entity"]
        for entry in reactome.get("participant_entities") or []
    }
    canonical_to_chebi = {canonical: chebi_id for canonical, chebi_id, *_ in ENTITY_MAP}
    for canonical in ("Glc", "G6P", "F6P", "F16BP", "ATP", "ADP"):
        chebi_id = canonical_to_chebi[canonical]
        require(
            chebi_id in reactome_entities,
            f"Reactome fixture does not declare the {canonical} participant identity {chebi_id}",
        )
    require(
        reactome_entities["CHEBI:15378"]["identifier"] == "15378",
        "Reactome fixture proton identity mismatch",
    )
    reactome_reactions = {record["stId"] for record in reactome.get("records") or []}
    for directed_id, plan in REACTIONS.items():
        require(
            plan["reactome"] in reactome_reactions,
            f"Reactome fixture is missing {plan['reactome']} for {directed_id}",
        )
    reactome_correspondence = {
        item["reactome_reaction"]: item["rhea_directed"]
        for item in reactome.get("slice", {}).get("cross_source_correspondence") or []
    }
    for directed_id, plan in REACTIONS.items():
        require(
            reactome_correspondence.get(plan["reactome"]) == directed_id,
            f"Reactome/Rhea cross-reference mismatch for {plan['reactome']}",
        )

    regulation_payload = regulation_path.read_bytes()
    regulation = json.loads(regulation_payload.decode("utf-8"))
    require(
        regulation.get("schema") == "cytoweave.stage_h.regulation_evidence/v1",
        "regulation_evidence.json schema mismatch",
    )

    all_documents: dict[str, dict] = {}
    for name, declaration in sorted(reactome_docs.items()):
        all_documents[f"source/{name}"] = {
            "url": declaration["url"],
            "sha256": declaration["sha256"],
            "bytes": declaration["bytes"],
            "source": "Reactome",
        }
    for name, declaration in sorted(source_documents.items()):
        all_documents[f"source/{name}"] = {
            "url": declaration["url"],
            "sha256": declaration["sha256"],
            "bytes": declaration["bytes"],
            "source": "Rhea" if name.startswith("rhea_") else "UniProt",
        }
    files = {
        "reactome_snapshot.json": {
            "sha256": sha256(reactome_payload),
            "bytes": len(reactome_payload),
            "schema": reactome["schema"],
        },
        "rhea_snapshot.json": {
            "sha256": sha256(snapshot_payload),
            "bytes": len(snapshot_payload),
            "schema": snapshot["schema"],
        },
        "regulation_evidence.json": {
            "sha256": sha256(regulation_payload),
            "bytes": len(regulation_payload),
            "schema": regulation["schema"],
        },
    }

    manifest = {
        "schema": "cytoweave.stage_h.fixtures.manifest/v1",
        "fixture": {
            "name": "stage_h_human_glycolysis",
            "slice_id": "stage_h_human_glycolysis_hk_to_pfk_cytosol_v1",
            "design_reference": "docs/design/stage-h-executable-pathways.md sections 2, 7 and 11",
            "organism": "Homo sapiens",
            "taxon_id": 9606,
            "compartment": "cytosol",
            "compartment_go_id": "GO:0005829",
            "retrieved_at": RETRIEVED_AT,
        },
        "files": files,
        "sources": {
            "reactome": {
                "name": "Reactome Content Service",
                "release": "98",
                "retrieved_at": RETRIEVED_AT,
                "urls": reactome.get("source", {}).get("urls", []),
                "version_url": reactome.get("source", {}).get("version_url"),
                "license": {
                    "name": "CC0 1.0",
                    "url": "https://reactome.org/license",
                    "note": "Reactome data content is distributed under CC0 1.0; the selected-field projection is a minimal deterministic subset.",
                },
                "documents": [
                    {"path": path, **declaration}
                    for path, declaration in sorted(all_documents.items())
                    if declaration["source"] == "Reactome"
                ],
            },
            "rhea": {
                "name": "Rhea",
                "release": RHEA_RELEASE,
                "retrieved_at": RETRIEVED_AT,
                "urls": [RHEA_VOID_URL, RHEA_LICENSE_URL, RHEA_SPARQL],
                "version_url": RHEA_VOID_URL,
                "license": {
                    "name": "CC BY 4.0",
                    "url": RHEA_LICENSE_URL,
                    "note": "Rhea reaction structure is distributed under CC BY 4.0; the license document is retained under source/.",
                },
                "documents": [
                    {"path": path, **declaration}
                    for path, declaration in sorted(all_documents.items())
                    if declaration["source"] == "Rhea"
                ],
            },
            "uniprot": {
                "name": "UniProtKB",
                "release": UNIPROT_RELEASE,
                "retrieved_at": RETRIEVED_AT,
                "urls": [
                    UNIPROT_ENTRY_URL.format(accession=accession)
                    for accession in sorted(ENZYME_PLAN)
                ],
                "version_url": UNIPROT_RELNOTES_URL,
                "license": {
                    "name": "CC BY 4.0",
                    "url": "https://www.uniprot.org/help/license",
                },
                "documents": [
                    {"path": path, **declaration}
                    for path, declaration in sorted(all_documents.items())
                    if declaration["source"] == "UniProt"
                ],
            },
            "chebi": {
                "name": "ChEBI",
                "release": "identifiers resolved through Reactome referenceEntity and Rhea RDF labels at retrieval time",
                "retrieved_at": RETRIEVED_AT,
                "urls": ["https://www.ebi.ac.uk/chebi/"],
                "license": {
                    "name": "CC BY 4.0",
                    "url": "https://www.ebi.ac.uk/chebi/aboutChebiForward.do",
                },
                "documents": [],
            },
            "literature": {
                "name": "PubMed and publisher DOI metadata",
                "release": "citation metadata verified at curation time",
                "retrieved_at": RETRIEVED_AT,
                "urls": ["https://pubmed.ncbi.nlm.nih.gov/"],
                "license": {
                    "name": "citation metadata only; no article text is redistributed",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/",
                },
                "documents": [],
            },
        },
        "entity_identity": {
            "entity_map_version": snapshot["entity_map"]["map_version"],
            "canonical_pools": [
                {"canonical_id": canonical, "chebi_id": chebi_id, "role": role}
                for canonical, chebi_id, _label, role, _usage in ENTITY_MAP
            ],
            "cross_source_correspondence": cross_source_correspondence,
        },
        "structure": {
            "reactome_reactions": [
                {"stId": record["stId"], "stIdVersion": record["stIdVersion"], "direction": record["direction"]}
                for record in reactome.get("records") or []
            ],
            "rhea_reactions": [
                {
                    "reaction_id": record["reaction_id"],
                    "master_id": record["master_id"],
                    "bidirectional_id": record["bidirectional_id"],
                    "direction": record["direction"],
                    "slice_role": record["slice_role"],
                }
                for record in records
            ],
            "pathway": {
                "stId": reactome["pathway"]["stId"],
                "stIdVersion": reactome["pathway"]["stIdVersion"],
                "displayName": reactome["pathway"]["displayName"],
            },
        },
        "claim_boundary": {
            "structure_only": True,
            "kinetics_present": False,
            "kinetic_values_present": False,
            "rates_present": False,
            "fluxes_present": False,
            "concentrations_present": False,
            "observational_payload_present": False,
            "kegg_payload_present": False,
            "statement": (
                "This fixture set contains reaction structure, direction, entity identity, "
                "enzyme evidence and evidence-only regulation citations only. It contains no "
                "kinetic parameters, rates, fluxes, concentrations or observational "
                "measurements. A deterministic simulation requires an independent, versioned "
                "kinetic overlay (Stage H-3); its absence makes simulate_ready=false."
            ),
        },
        "readiness": {
            "structure_ready": True,
            "simulate_ready": False,
            "fit_ready": False,
            "identify_ready": False,
            "g4_decision": "NO_GO",
            "kinetic_overlay_required": True,
        },
        "attribution": (
            "Reactome data (CC0 1.0) via the Reactome Content Service; Rhea reaction structure "
            "(CC BY 4.0) and UniProtKB enzyme annotations (CC BY 4.0) with the license documents "
            "retained under source/; ChEBI identifiers (CC BY 4.0); PubMed/DOI citation metadata "
            "for the regulation evidence. Full upstream downloads are not redistributed."
        ),
    }
    manifest_payload = dump_json(manifest)

    # ---------- write: raw bytes, projection, then the manifest ----------
    for name in sorted(raw_documents):
        write_once(SOURCE / name, raw_documents[name]["payload"], force=force)
    write_once(FIXTURE / "rhea_snapshot.json", snapshot_payload, force=force)
    on_disk = {f"source/{path.name}" for path in SOURCE.iterdir() if path.is_file()}
    require(
        on_disk == set(all_documents),
        f"source/ directory drift: unlisted={sorted(on_disk - set(all_documents))} "
        f"missing={sorted(set(all_documents) - on_disk)}",
    )
    write_once(FIXTURE / "snapshot.json", manifest_payload, force=force)

    report = {
        "files": {
            "rhea_snapshot.json": {
                "sha256": sha256(snapshot_payload),
                "bytes": len(snapshot_payload),
            },
            "snapshot.json": {
                "sha256": sha256(manifest_payload),
                "bytes": len(manifest_payload),
            },
            "reactome_snapshot.json": files["reactome_snapshot.json"],
            "regulation_evidence.json": files["regulation_evidence.json"],
        },
        "release": RHEA_RELEASE,
        "uniprot_release": UNIPROT_RELEASE,
        "license": "CC BY 4.0",
        "retrieved_at": RETRIEVED_AT,
        "reactions": [
            {
                "reaction_id": record["reaction_id"],
                "master_id": record["master_id"],
                "bidirectional_id": record["bidirectional_id"],
            }
            for record in records
        ],
        "entity_map": [
            {"canonical_id": entry["canonical_id"], "chebi_id": entry["chebi_id"]}
            for entry in entity_map_entries
        ],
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
