"""Fixed Rhea reaction structure with explicit UniProt organism evidence.

This adapter is intentionally narrower than :mod:`cytoweave.pathway_source`.
It imports curated reaction participants, direction and stoichiometry together
with enzyme annotations, but never constructs numerical rate laws.  A successful
projection is therefore structure-ready, not simulation-, fit- or identify-ready.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, NoReturn

from .errors import contract_error
from .specs import FrozenSpec, stable_digest


SCHEMA = "cytoweave.rhea.snapshot/v1"
CHEBI_ID = re.compile(r"CHEBI:[1-9][0-9]*")
RHEA_ID = re.compile(r"RHEA:[1-9][0-9]*")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _fail(code: str, path: str, expected: Any, actual: Any, remedy: str = "") -> NoReturn:
    raise contract_error(
        code, path, expected, actual, stage="compile", blocking_scope="compile", remedy=remedy,
    )


def _text(value: Any) -> str:
    return value if isinstance(value, str) and bool(value.strip()) else ""


def _identifier(value: Any, pattern: re.Pattern[str], path: str) -> str:
    text = _text(value)
    if not pattern.fullmatch(text):
        _fail("E-SCHEMA-001", path, pattern.pattern, value)
    return text


@dataclass(frozen=True)
class RheaParticipant(FrozenSpec):
    chebi_id: str
    name: str
    coefficient: int = 1


@dataclass(frozen=True)
class RheaEnzymeEvidence(FrozenSpec):
    accession: str
    entry_version: int
    gene: str
    protein_name: str
    review_status: str
    taxon_id: int
    organism: str
    catalyzed_reaction_id: str
    physiological_reaction_id: str | None
    evidence_codes: tuple[str, ...]
    source_url: str


@dataclass(frozen=True)
class RheaReaction(FrozenSpec):
    reaction_id: str
    master_id: str
    direction: str
    equation: str
    reactants: tuple[RheaParticipant, ...]
    products: tuple[RheaParticipant, ...]
    enzymes: tuple[RheaEnzymeEvidence, ...]
    source_url: str


@dataclass(frozen=True)
class RheaEntityMapEntry(FrozenSpec):
    chebi_id: str
    canonical_id: str
    relation: str
    evidence: str


@dataclass(frozen=True)
class RheaEntityMapSpec(FrozenSpec):
    map_version: str
    source_release: str
    entries: tuple[RheaEntityMapEntry, ...]
    source: str = "Rhea"

    @property
    def map_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class RheaSnapshot(FrozenSpec):
    release: str
    uniprot_release: str
    retrieved_at: str
    license: str
    records: tuple[RheaReaction, ...]
    entity_map: RheaEntityMapSpec
    source_documents: Mapping[str, Mapping[str, str]]
    snapshot_digest: str


@dataclass(frozen=True)
class RheaPathwayProjection(FrozenSpec):
    """Reaction structure linked to observed analytes, without kinetic overlays."""

    release: str
    snapshot_digest: str
    map_digest: str
    context_taxon_id: int
    reactions: tuple[RheaReaction, ...]
    observed_analytes: tuple[str, ...]
    mapped_analytes: tuple[str, ...]
    unmapped_analytes: tuple[str, ...]
    canonical_by_chebi: Mapping[str, str]
    readiness: Mapping[str, bool]

    @property
    def projection_digest(self) -> str:
        return stable_digest(self)


def _participant(value: Any, path: str) -> RheaParticipant:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "participant object", value)
    coefficient = value.get("coefficient", 1)
    if isinstance(coefficient, bool) or not isinstance(coefficient, int) or coefficient < 1:
        _fail("E-SCHEMA-001", path + "/coefficient", "positive integer", coefficient)
    name = _text(value.get("name"))
    if not name:
        _fail("E-SCHEMA-001", path + "/name", "non-empty participant name", value.get("name"))
    return RheaParticipant(
        _identifier(value.get("chebi_id"), CHEBI_ID, path + "/chebi_id"), name, coefficient,
    )


def _enzyme(value: Any, path: str) -> RheaEnzymeEvidence:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "UniProt enzyme evidence object", value)
    strings = {}
    for field in ("accession", "gene", "protein_name", "review_status", "organism", "source_url"):
        strings[field] = _text(value.get(field))
        if not strings[field]:
            _fail("E-SCHEMA-001", f"{path}/{field}", "non-empty string", value.get(field))
    taxon_id = value.get("taxon_id")
    entry_version = value.get("entry_version")
    if isinstance(taxon_id, bool) or not isinstance(taxon_id, int) or taxon_id < 1:
        _fail("E-SCHEMA-001", path + "/taxon_id", "positive NCBI taxon ID", taxon_id)
    if isinstance(entry_version, bool) or not isinstance(entry_version, int) or entry_version < 1:
        _fail("E-SCHEMA-001", path + "/entry_version", "positive UniProt entry version", entry_version)
    evidence_codes = value.get("evidence_codes")
    if not isinstance(evidence_codes, (list, tuple)) or not evidence_codes or any(
        not _text(item) for item in evidence_codes
    ):
        _fail("E-SCHEMA-001", path + "/evidence_codes", "non-empty evidence-code array", evidence_codes)
    physiological = value.get("physiological_reaction_id")
    return RheaEnzymeEvidence(
        **strings,
        entry_version=entry_version,
        taxon_id=taxon_id,
        catalyzed_reaction_id=_identifier(
            value.get("catalyzed_reaction_id"), RHEA_ID, path + "/catalyzed_reaction_id",
        ),
        physiological_reaction_id=(
            _identifier(physiological, RHEA_ID, path + "/physiological_reaction_id")
            if physiological is not None else None
        ),
        evidence_codes=tuple(evidence_codes),
    )


def _reaction(value: Any, path: str) -> RheaReaction:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "Rhea reaction object", value)
    direction = value.get("direction")
    if direction != "left-to-right":
        _fail("E-CAP-001", path + "/direction", "explicit left-to-right projection", direction)
    equation = _text(value.get("equation"))
    source_url = _text(value.get("source_url"))
    if not equation or not source_url.startswith("https://www.rhea-db.org/rhea/"):
        _fail("E-SCHEMA-001", path, "reaction equation and Rhea source URL", value)
    sides = {}
    for field in ("reactants", "products"):
        entries = value.get(field)
        if not isinstance(entries, list) or not entries:
            _fail("E-SCHEMA-001", f"{path}/{field}", "non-empty participant array", entries)
        sides[field] = tuple(_participant(item, f"{path}/{field}/{index}") for index, item in enumerate(entries))
    enzymes = value.get("enzymes", [])
    if not isinstance(enzymes, list):
        _fail("E-SCHEMA-001", path + "/enzymes", "enzyme evidence array", enzymes)
    return RheaReaction(
        reaction_id=_identifier(value.get("reaction_id"), RHEA_ID, path + "/reaction_id"),
        master_id=_identifier(value.get("master_id"), RHEA_ID, path + "/master_id"),
        direction=direction,
        equation=equation,
        reactants=sides["reactants"],
        products=sides["products"],
        enzymes=tuple(_enzyme(item, f"{path}/enzymes/{index}") for index, item in enumerate(enzymes)),
        source_url=source_url,
    )


def _entity_map(value: Any, release: str) -> RheaEntityMapSpec:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", "/entity_map", "entity map object", value)
    entries = value.get("entries")
    if not isinstance(entries, list) or not entries:
        _fail("E-SCHEMA-001", "/entity_map/entries", "non-empty map array", entries)
    parsed = []
    for index, item in enumerate(entries):
        path = f"/entity_map/entries/{index}"
        if not isinstance(item, Mapping):
            _fail("E-SCHEMA-001", path, "entity map entry", item)
        parsed.append(RheaEntityMapEntry(
            chebi_id=_identifier(item.get("chebi_id"), CHEBI_ID, path + "/chebi_id"),
            canonical_id=_text(item.get("canonical_id")),
            relation=_text(item.get("relation")),
            evidence=_text(item.get("evidence")),
        ))
    return RheaEntityMapSpec(
        map_version=_text(value.get("map_version")),
        source_release=_text(value.get("source_release")) or release,
        entries=tuple(parsed),
    )


def load_rhea_snapshot(
    path: str | Path,
    *,
    expected_release: str,
    expected_digest: str,
) -> RheaSnapshot:
    """Load a byte-pinned snapshot and verify every retained raw source file."""

    source_path = Path(path)
    raw = source_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_digest:
        _fail("E-SOURCE-001", "/snapshot_digest", expected_digest, digest)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail("E-SCHEMA-001", "/snapshot", "UTF-8 JSON", type(error).__name__)
    if not isinstance(payload, Mapping) or payload.get("schema") != SCHEMA:
        _fail("E-SCHEMA-001", "/schema", SCHEMA, payload.get("schema") if isinstance(payload, Mapping) else payload)
    release = _text(payload.get("release"))
    if release != expected_release:
        _fail("E-SOURCE-002", "/release", expected_release, release)
    if payload.get("license") != "CC BY 4.0":
        _fail("E-SOURCE-003", "/license", "CC BY 4.0", payload.get("license"))
    documents = payload.get("source_documents")
    if not isinstance(documents, Mapping) or not documents:
        _fail("E-SCHEMA-001", "/source_documents", "raw-source digest declarations", documents)
    for name, declaration in documents.items():
        if not isinstance(declaration, Mapping) or not _text(declaration.get("url")):
            _fail("E-SCHEMA-001", f"/source_documents/{name}", "source URL and SHA-256", declaration)
        expected = declaration.get("sha256")
        if not isinstance(expected, str) or not SHA256.fullmatch(expected):
            _fail("E-SCHEMA-001", f"/source_documents/{name}/sha256", "lowercase SHA-256", expected)
        document_path = source_path.parent / "source" / name
        actual = hashlib.sha256(document_path.read_bytes()).hexdigest()
        if actual != expected:
            _fail("E-SOURCE-001", f"/source_documents/{name}/sha256", expected, actual)
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        _fail("E-SCHEMA-001", "/records", "non-empty Rhea reaction array", records)
    parsed_records = tuple(_reaction(item, f"/records/{index}") for index, item in enumerate(records))
    identifiers = [item.reaction_id for item in parsed_records]
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SOURCE-CONFLICT", "/records", "unique directed Rhea IDs", identifiers)
    return RheaSnapshot(
        release=release,
        uniprot_release=_text(payload.get("uniprot_release")),
        retrieved_at=_text(payload.get("retrieved_at")),
        license="CC BY 4.0",
        records=tuple(sorted(parsed_records, key=lambda item: item.reaction_id)),
        entity_map=_entity_map(payload.get("entity_map"), release),
        source_documents=documents,
        snapshot_digest=digest,
    )


def adapt_rhea_snapshot(
    snapshot: RheaSnapshot,
    *,
    observed_analytes: Sequence[str],
    context_taxon_id: int = 7227,
) -> RheaPathwayProjection:
    """Project fixed Rhea structure onto a measured panel with strict gates."""

    if not isinstance(snapshot, RheaSnapshot):
        _fail("E-SCHEMA-001", "/snapshot", "RheaSnapshot", type(snapshot).__name__)
    observed = tuple(observed_analytes)
    if not observed or any(not _text(item) for item in observed) or len(set(observed)) != len(observed):
        _fail("E-SCHEMA-001", "/observed_analytes", "unique non-empty analyte names", observed)
    if isinstance(context_taxon_id, bool) or not isinstance(context_taxon_id, int) or context_taxon_id < 1:
        _fail("E-SCHEMA-001", "/context_taxon_id", "positive NCBI taxon ID", context_taxon_id)
    entity_map = snapshot.entity_map
    if entity_map.source != "Rhea" or entity_map.source_release != snapshot.release or not entity_map.map_version:
        _fail(
            "E-SOURCE-002", "/entity_map", {"source": "Rhea", "release": snapshot.release, "versioned": True},
            entity_map,
        )

    canonical_by_chebi: dict[str, str] = {}
    canonical_sources: dict[str, str] = {}
    for index, entry in enumerate(entity_map.entries):
        path = f"/entity_map/entries/{index}"
        if entry.relation != "exact":
            _fail("E-ENTITY-MAP-001", path + "/relation", "exact", entry.relation)
        if not entry.canonical_id or not entry.evidence:
            _fail("E-ENTITY-MAP-001", path, "canonical ID and mapping evidence", entry)
        if entry.canonical_id not in observed:
            _fail("E-CONTEXT-001", path + "/canonical_id", "analyte in the observed panel", entry.canonical_id)
        if entry.chebi_id in canonical_by_chebi or entry.canonical_id in canonical_sources:
            _fail(
                "E-ENTITY-MAP-001", path, "one-to-one ChEBI/analyte mapping",
                {"chebi_id": entry.chebi_id, "canonical_id": entry.canonical_id},
            )
        canonical_by_chebi[entry.chebi_id] = entry.canonical_id
        canonical_sources[entry.canonical_id] = entry.chebi_id

    reaction_ids = set()
    used_chebi = set()
    observed_set = set(observed)
    for reaction in snapshot.records:
        base = f"/records/{reaction.reaction_id}"
        if reaction.reaction_id in reaction_ids:
            _fail("E-SOURCE-CONFLICT", base, "unique directed reaction ID", reaction.reaction_id)
        reaction_ids.add(reaction.reaction_id)
        if not reaction.enzymes:
            _fail("E-SOURCE-003", base + "/enzymes", "at least one UniProt enzyme annotation", ())
        for enzyme in reaction.enzymes:
            if enzyme.taxon_id != context_taxon_id:
                _fail(
                    "E-CONTEXT-001", base + f"/enzymes/{enzyme.accession}/taxon_id",
                    context_taxon_id, enzyme.taxon_id,
                )
            if enzyme.catalyzed_reaction_id != reaction.master_id:
                _fail(
                    "E-REF-001", base + f"/enzymes/{enzyme.accession}/catalyzed_reaction_id",
                    reaction.master_id, enzyme.catalyzed_reaction_id,
                )
            if enzyme.physiological_reaction_id not in {None, reaction.reaction_id}:
                _fail(
                    "E-REF-001", base + f"/enzymes/{enzyme.accession}/physiological_reaction_id",
                    reaction.reaction_id, enzyme.physiological_reaction_id,
                )
        mapped_here = set()
        for participant in reaction.reactants + reaction.products:
            canonical = canonical_by_chebi.get(participant.chebi_id)
            if canonical is not None:
                used_chebi.add(participant.chebi_id)
                mapped_here.add(canonical)
            elif participant.name in observed_set:
                _fail(
                    "E-ENTITY-MAP-001", base + f"/participants/{participant.chebi_id}",
                    "exact map for a Rhea participant with the same name as an observed analyte", participant.name,
                )
        if not mapped_here:
            _fail("E-ENTITY-MAP-001", base, "at least one exactly mapped observed participant", ())
    unused = sorted(set(canonical_by_chebi) - used_chebi)
    if unused:
        _fail("E-ENTITY-MAP-001", "/entity_map/entries", "every map entry used by the snapshot", unused)

    mapped = tuple(item for item in observed if item in canonical_sources)
    unmapped = tuple(item for item in observed if item not in canonical_sources)
    return RheaPathwayProjection(
        release=snapshot.release,
        snapshot_digest=snapshot.snapshot_digest,
        map_digest=entity_map.map_digest,
        context_taxon_id=context_taxon_id,
        reactions=snapshot.records,
        observed_analytes=observed,
        mapped_analytes=mapped,
        unmapped_analytes=unmapped,
        canonical_by_chebi=canonical_by_chebi,
        readiness={
            "structure_ready": True,
            "observation_mapping_ready": True,
            "simulation_ready": False,
            "fit_ready": False,
            "identify_ready": False,
        },
    )


__all__ = [
    "RheaEnzymeEvidence", "RheaEntityMapEntry", "RheaEntityMapSpec", "RheaParticipant",
    "RheaPathwayProjection", "RheaReaction", "RheaSnapshot", "adapt_rhea_snapshot", "load_rhea_snapshot",
]
