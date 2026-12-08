"""Stage E2 controlled Reactome snapshot adaptation.

Only immutable, release-pinned Reactome Content Service snapshots are accepted.
The adapter imports reaction direction, participants, stoichiometry, compartments
and source evidence.  Kinetic laws are never inferred from a pathway record:
every reaction requires an independently evidenced :class:`KineticOverlay`.

Conflicts are data, not warnings hidden in a log.  A blocking conflict returns a
result whose ``module`` is ``None``; database records therefore cannot bypass
``PathwayModuleSpec`` and enter an assembly directly.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, NoReturn

from .errors import (
    SOURCE_ERROR_CATALOG,
    SOURCE_ERROR_CODES,
    TestStatus,
    ValidationReport,
    contract_error,
)
from .pathway import (
    EvidenceRecord,
    PathwayKind,
    PathwayModuleSpec,
    ProvenanceRecord,
    validate_pathway_module,
)
from .rates import RateDAG
from .specs import (
    EntitySpec,
    FrozenSpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    VariableSpec,
    canonical_json,
    stable_digest,
)
from .units import UnitParseError, compatible, parse_unit


#: The versioned extension catalog for controlled-source adapters, together
#: with its code tuple, is defined in :mod:`cytoweave.errors` (so the registry
#: has no reverse import) and re-exported here unchanged.  These codes are
#: registered in ``docs/design/data-boundaries.md`` §5.2.1, not in the base
#: catalog, because they only concern immutable pathway/kinetics evidence.
#: ``E-SOURCE-004`` canonically names an unsatisfied entity mapping or mapping
#: evidence; the historical multi-segment spelling remains readable through
#: :data:`cytoweave.errors.LEGACY_ERROR_ALIASES` but is no longer emitted.


def _fail(code: str, path: str, expected: Any, actual: Any, remedy: str = "") -> NoReturn:
    raise contract_error(
        code, path, expected, actual, stage="compile", blocking_scope="compile", remedy=remedy,
    )


def _text(value: Any) -> str:
    return value if isinstance(value, str) and bool(value.strip()) else ""


@dataclass(frozen=True)
class ReactomeSnapshot(FrozenSpec):
    """A selected Content Service projection tied to immutable source bytes."""

    release: str
    records: tuple[Mapping[str, Any], ...]
    retrieved_at: str
    source_url: str
    snapshot_digest: str
    projection: str = "cytoweave.reactome.snapshot/v1"


@dataclass(frozen=True)
class EntityMapEntry(FrozenSpec):
    """One exact mapping; multiple entries per source preserve one-to-many maps."""

    source_id: str
    source_version: str
    canonical_id: str
    relation: str = "exact"


@dataclass(frozen=True)
class EntityMapSpec(FrozenSpec):
    map_version: str
    source_release: str
    entries: tuple[EntityMapEntry, ...]
    source: str = "Reactome"

    def __post_init__(self) -> None:
        if any(not isinstance(item, EntityMapEntry) for item in self.entries):
            _fail("E-SCHEMA-001", "/entity_map/entries", "EntityMapEntry entries", self.entries)
        ordered = tuple(sorted(
            self.entries,
            key=lambda item: (item.source_id, item.source_version, item.canonical_id, item.relation),
        ))
        object.__setattr__(self, "entries", ordered)
        super().__post_init__()

    @property
    def map_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class KineticOverlay(FrozenSpec):
    """A kinetic hypothesis/evidence package independent of Reactome structure."""

    overlay_id: str
    reaction_id: str
    reaction_version: str
    rate_dag: RateDAG
    parameters: tuple[ParameterSpec, ...]
    evidence: EvidenceRecord
    assumption: str


@dataclass(frozen=True)
class SourceConflict(FrozenSpec):
    code: str
    path: str
    expected: Any
    actual: Any
    blocking: bool = True
    resolution: str = "unresolved"


@dataclass(frozen=True)
class SourceAdaptationReport(FrozenSpec):
    source: str
    release: str
    snapshot_digest: str
    entity_map_digest: str
    module_digest: str | None
    records_read: int
    records_adapted: int
    exact_duplicate_records: int
    conflicts: tuple[SourceConflict, ...]
    validation: ValidationReport
    readiness: Mapping[str, bool]
    kinetic_source: str = "explicit_external_overlay"

    @property
    def blocking_conflicts(self) -> tuple[SourceConflict, ...]:
        return tuple(item for item in self.conflicts if item.blocking)

    @property
    def module_ready(self) -> bool:
        return self.readiness.get("module_ready", False)


@dataclass(frozen=True)
class ReactomeAdaptationResult(FrozenSpec):
    module: PathwayModuleSpec | None
    entity_map: EntityMapSpec
    report: SourceAdaptationReport


def load_reactome_snapshot(
    path: str | Path,
    *,
    expected_release: str | int,
    expected_digest: str,
) -> ReactomeSnapshot:
    """Load selected Reactome records only after release and byte-digest checks."""

    source_path = Path(path)
    raw = source_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_digest:
        _fail(
            "E-SOURCE-001", "/snapshot_digest", expected_digest, digest,
            "Pin the exact snapshot bytes; do not silently follow a moving database release.",
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("E-SCHEMA-001", "/snapshot", "UTF-8 JSON", type(exc).__name__)
    if not isinstance(payload, Mapping) or payload.get("schema") != "cytoweave.reactome.snapshot/v1":
        _fail("E-SCHEMA-001", "/schema", "cytoweave.reactome.snapshot/v1", payload.get("schema") if isinstance(payload, Mapping) else type(payload).__name__)
    source = payload.get("source")
    records = payload.get("records")
    if not isinstance(source, Mapping) or source.get("name") != "Reactome":
        _fail("E-SOURCE-001", "/source/name", "Reactome", source)
    release = str(source.get("release", ""))
    if not release or release != str(expected_release):
        _fail("E-SOURCE-002", "/source/release", str(expected_release), release)
    if not isinstance(records, list) or not records or any(not isinstance(item, Mapping) for item in records):
        _fail("E-SCHEMA-001", "/records", "a non-empty array of Reactome record objects", records)
    retrieved_at = _text(source.get("retrieved_at"))
    source_url = _text(source.get("url"))
    if not retrieved_at or not source_url.startswith("https://reactome.org/ContentService/"):
        _fail("E-SOURCE-001", "/source", "retrieval date and Reactome Content Service URL", source)
    ordered = tuple(sorted(records, key=lambda item: (_text(item.get("stId")), canonical_json(item))))
    return ReactomeSnapshot(
        release=release,
        records=ordered,
        retrieved_at=retrieved_at,
        source_url=source_url,
        snapshot_digest=digest,
        projection=str(source.get("projection", "selected Content Service fields")),
    )


def _conflict(
    conflicts: list[SourceConflict], code: str, path: str, expected: Any, actual: Any,
    *, blocking: bool = True, resolution: str = "unresolved",
) -> None:
    conflicts.append(SourceConflict(code, path, expected, actual, blocking, resolution))


def _deduplicate_records(
    snapshot: ReactomeSnapshot, conflicts: list[SourceConflict],
) -> tuple[tuple[Mapping[str, Any], ...], int]:
    by_json: dict[str, Mapping[str, Any]] = {}
    duplicates = 0
    for record in snapshot.records:
        key = canonical_json(record)
        if key in by_json:
            duplicates += 1
        else:
            by_json[key] = record
    if duplicates:
        _conflict(
            conflicts, "E-SOURCE-003", "/records", "each source record enters once",
            {"exact_duplicates": duplicates}, blocking=False,
            resolution="byte-equivalent JSON records collapsed before adaptation",
        )
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for index, record in enumerate(by_json.values()):
        reaction_id = _text(record.get("stId"))
        if not reaction_id:
            _conflict(conflicts, "E-SCHEMA-001", f"/records/{index}/stId", "stable reaction ID", record.get("stId"))
            continue
        grouped[reaction_id].append(record)
    selected = []
    for reaction_id, records in sorted(grouped.items()):
        if len(records) != 1:
            _conflict(
                conflicts, "E-SOURCE-003", f"/records/{reaction_id}",
                "one content version per stable reaction ID",
                tuple(_text(item.get("stIdVersion")) for item in records),
            )
        selected.append(sorted(records, key=canonical_json)[0])
    return tuple(selected), duplicates


def _normalize_overlays(
    overlays: Iterable[KineticOverlay], conflicts: list[SourceConflict],
) -> dict[str, KineticOverlay]:
    unique: dict[str, KineticOverlay] = {}
    seen: dict[str, str] = {}
    for index, overlay in enumerate(overlays):
        if not isinstance(overlay, KineticOverlay):
            _fail("E-SCHEMA-001", f"/kinetic_overlays/{index}", "KineticOverlay", type(overlay).__name__)
        key = canonical_json(overlay)
        reaction_id = overlay.reaction_id
        if reaction_id in unique and seen[reaction_id] != key:
            _conflict(
                conflicts, "E-SOURCE-003", f"/kinetic_overlays/{reaction_id}",
                "one kinetic overlay per reaction version", reaction_id,
            )
            continue
        if reaction_id in unique:
            _conflict(
                conflicts, "E-SOURCE-003", f"/kinetic_overlays/{reaction_id}",
                "each overlay enters once", overlay.overlay_id, blocking=False,
                resolution="identical overlay collapsed",
            )
            continue
        unique[reaction_id] = overlay
        seen[reaction_id] = key
    return unique


def _participants(
    record: Mapping[str, Any], field: str, conflicts: list[SourceConflict],
) -> tuple[dict[str, int], dict[str, Mapping[str, Any]]]:
    values = record.get(field, [])
    if not isinstance(values, (list, tuple)):
        _conflict(conflicts, "E-SCHEMA-001", f"/records/{record.get('stId')}/{field}", "participant array", values)
        return {}, {}
    counts = Counter()
    selected: dict[str, Mapping[str, Any]] = {}
    for index, participant in enumerate(values):
        path = f"/records/{record.get('stId')}/{field}/{index}"
        if not isinstance(participant, Mapping):
            _conflict(conflicts, "E-SCHEMA-001", path, "physical entity object", participant)
            continue
        entity_id = _text(participant.get("stId"))
        version = _text(participant.get("stIdVersion"))
        if not entity_id or not version:
            _conflict(conflicts, "E-SCHEMA-001", path, "versioned physical entity", participant)
            continue
        counts[entity_id] += 1
        if entity_id in selected and canonical_json(selected[entity_id]) != canonical_json(participant):
            _conflict(
                conflicts, "E-SOURCE-003", path,
                "consistent repeated participant records for stoichiometric multiplicity",
                {"previous": selected[entity_id].get("stIdVersion"), "current": version},
            )
        else:
            selected[entity_id] = participant
    return dict(counts), selected


def _entity_kind(participant: Mapping[str, Any]) -> str | None:
    schema = participant.get("schemaClass")
    if schema == "Complex":
        return "complex"
    if schema == "SimpleEntity":
        return "small_molecule"
    if schema == "GenomeEncodedEntity":
        return "genome_encoded_entity"
    if schema == "EntityWithAccessionedSequence":
        if participant.get("className") == "Protein" or participant.get("referenceType") == "ReferenceGeneProduct":
            return "protein"
        return "accessioned_sequence"
    return None


def _validate_overlay(
    overlay: KineticOverlay,
    record: Mapping[str, Any],
    entity_ids: set[str],
    variable_unit: str,
    time_unit: str,
    conflicts: list[SourceConflict],
) -> None:
    reaction_id = _text(record.get("stId"))
    base = f"/kinetic_overlays/{reaction_id}"
    if overlay.reaction_version != _text(record.get("stIdVersion")):
        _conflict(conflicts, "E-SOURCE-002", base + "/reaction_version", record.get("stIdVersion"), overlay.reaction_version)
    dag = overlay.rate_dag
    if not isinstance(dag, RateDAG):
        _conflict(conflicts, "E-SCHEMA-001", base + "/rate_dag", "RateDAG", type(dag).__name__)
        return
    parameters = {item.id: item for item in overlay.parameters}
    if len(parameters) != len(overlay.parameters):
        _conflict(conflicts, "E-SOURCE-003", base + "/parameters", "unique parameter IDs", tuple(item.id for item in overlay.parameters))
    for node in dag.nodes:
        if node.op == "state":
            name = node.params.get("name")
            if name not in entity_ids:
                _conflict(conflicts, "E-REF-001", base + f"/nodes/{node.id}", "source participant state", name)
            if node.unit is not None:
                try:
                    if not compatible(node.unit, variable_unit):
                        _conflict(conflicts, "E-UNIT-002", base + f"/nodes/{node.id}/unit", variable_unit, node.unit)
                except UnitParseError:
                    _conflict(conflicts, "E-UNIT-001", base + f"/nodes/{node.id}/unit", variable_unit, node.unit)
        names = []
        if node.op == "parameter":
            names.append(node.params.get("name"))
        elif node.op == "mass_action":
            names.append(node.params.get("rate_constant"))
        elif node.op in {"hill_activate", "hill_repress"}:
            names.extend(node.params.get(key) for key in ("K", "n", "V") if isinstance(node.params.get(key), str))
        for name in names:
            if name not in parameters:
                _conflict(conflicts, "E-REF-001", base + f"/nodes/{node.id}", "overlay-declared parameter", name)
        if node.op in {"input", "context", "time"}:
            _conflict(
                conflicts, "E-CAP-001", base + f"/nodes/{node.id}",
                "only participant states and overlay parameters in the E2 adapter", node.op,
            )
    output_unit = dag.output_node.unit
    try:
        expected_unit = parse_unit(variable_unit) / parse_unit(time_unit)
        if output_unit is None or not compatible(output_unit, expected_unit):
            _conflict(conflicts, "E-UNIT-002", base + "/output_unit", expected_unit.canonical, output_unit)
    except UnitParseError:
        _conflict(conflicts, "E-UNIT-001", base + "/output_unit", "parseable concentration/time unit", output_unit)


def _empty_validation() -> ValidationReport:
    return ValidationReport(())


def adapt_reactome_snapshot(
    snapshot: ReactomeSnapshot,
    *,
    module_id: str,
    module_version: str,
    entity_map: EntityMapSpec,
    kinetic_overlays: Iterable[KineticOverlay] = (),
    variable_unit: str,
    time_unit: str = "s",
    owner: str = "source_reactions",
    kind: PathwayKind | str = PathwayKind.BIOCHEMICAL,
) -> ReactomeAdaptationResult:
    """Adapt versioned Reactome structure into one validated pathway module."""

    if not isinstance(snapshot, ReactomeSnapshot) or not isinstance(entity_map, EntityMapSpec):
        _fail("E-SCHEMA-001", "/adaptation", "ReactomeSnapshot and EntityMapSpec", (type(snapshot).__name__, type(entity_map).__name__))
    for name, value in (("module_id", module_id), ("module_version", module_version), ("owner", owner)):
        if not _text(value):
            _fail("E-SCHEMA-001", "/" + name, "non-empty identifier", value)
    try:
        parse_unit(variable_unit)
        parse_unit(time_unit)
    except UnitParseError as exc:
        _fail("E-UNIT-001", "/variable_unit", "parseable explicit units", (variable_unit, time_unit), str(exc))

    conflicts: list[SourceConflict] = []
    records, duplicate_count = _deduplicate_records(snapshot, conflicts)
    overlays = _normalize_overlays(kinetic_overlays, conflicts)
    if entity_map.source != "Reactome" or entity_map.source_release != snapshot.release:
        _conflict(
            conflicts, "E-SOURCE-002", "/entity_map",
            {"source": "Reactome", "release": snapshot.release},
            {"source": entity_map.source, "release": entity_map.source_release},
        )

    mappings: dict[tuple[str, str], list[EntityMapEntry]] = defaultdict(list)
    mapping_seen = set()
    for entry in entity_map.entries:
        key = (entry.source_id, entry.source_version, entry.canonical_id, entry.relation)
        if key in mapping_seen:
            continue
        mapping_seen.add(key)
        if entry.relation != "exact":
            _conflict(conflicts, "E-SOURCE-004", "/entity_map/entries", "exact relations for E2 canonical identity", entry)
        mappings[(entry.source_id, entry.source_version)].append(entry)

    for reaction_id in sorted(set(overlays) - {item.get("stId") for item in records}):
        _conflict(conflicts, "E-REF-001", f"/kinetic_overlays/{reaction_id}", "reaction present in pinned snapshot", reaction_id)

    entities_by_id: dict[str, Mapping[str, Any]] = {}
    compartments: dict[str, str] = {}
    reaction_parts: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    all_entity_ids: set[str] = set()
    for record in records:
        reaction_id = _text(record.get("stId"))
        path = f"/records/{reaction_id}"
        if record.get("schemaClass") != "Reaction":
            _conflict(conflicts, "E-CAP-001", path + "/schemaClass", "Reaction in the E2 slice", record.get("schemaClass"))
            continue
        if not _text(record.get("stIdVersion")):
            _conflict(conflicts, "E-SCHEMA-001", path + "/stIdVersion", "versioned reaction record", record.get("stIdVersion"))
        for feature in ("catalystActivity", "regulatedBy"):
            if record.get(feature):
                _conflict(
                    conflicts, "E-CAP-001", path + "/" + feature,
                    "explicit regulation-to-rate mapping in a separate declaration", record.get(feature),
                )
        compartment_records = record.get("compartment", [])
        if len(compartment_records) != 1 or not isinstance(compartment_records[0], Mapping):
            _conflict(conflicts, "E-CAP-001", path + "/compartment", "exactly one source compartment in E2", compartment_records)
            continue
        compartment = _text(compartment_records[0].get("displayName"))
        if not compartment:
            _conflict(conflicts, "E-SCHEMA-001", path + "/compartment", "named compartment", compartment_records[0])
            continue
        reactants, left = _participants(record, "input", conflicts)
        products, right = _participants(record, "output", conflicts)
        reaction_parts[reaction_id] = (reactants, products)
        for participant in tuple(left.values()) + tuple(right.values()):
            entity_id = participant["stId"]
            all_entity_ids.add(entity_id)
            if entity_id in entities_by_id and canonical_json(entities_by_id[entity_id]) != canonical_json(participant):
                _conflict(conflicts, "E-SOURCE-003", f"/entities/{entity_id}", "one physical-entity version", participant.get("stIdVersion"))
            entities_by_id[entity_id] = participant
            if entity_id in compartments and compartments[entity_id] != compartment:
                _conflict(conflicts, "E-CAP-001", f"/entities/{entity_id}/compartment", "one compartment per local entity in E2", (compartments[entity_id], compartment))
            compartments[entity_id] = compartment
            if _entity_kind(participant) is None:
                _conflict(conflicts, "E-CAP-001", f"/entities/{entity_id}/schemaClass", "supported physical entity class", participant.get("schemaClass"))
            entries = mappings.get((entity_id, participant["stIdVersion"]), [])
            if not entries:
                _conflict(
                    conflicts, "E-SOURCE-004", f"/entities/{entity_id}",
                    "exact map entry matching the source entity version", participant["stIdVersion"],
                )

    for reaction_id, record in ((item.get("stId"), item) for item in records):
        overlay = overlays.get(reaction_id)
        if overlay is None:
            _conflict(
                conflicts, "E-KINETICS-001", f"/records/{reaction_id}/rate_dag",
                "independently evidenced kinetic overlay", None,
            )
            continue
        _validate_overlay(overlay, record, all_entity_ids, variable_unit, time_unit, conflicts)

    blocking = any(item.blocking for item in conflicts)
    module = None
    validation = _empty_validation()
    if not blocking:
        entities = []
        variables = []
        for entity_id in sorted(all_entity_ids):
            participant = entities_by_id[entity_id]
            entries = mappings[(entity_id, participant["stIdVersion"])]
            entities.append(EntitySpec(
                id=entity_id,
                kind=_entity_kind(participant),
                name=participant.get("displayName"),
                compartment=compartments[entity_id],
                metadata={
                    "external_ids": {
                        "Reactome": participant["stIdVersion"],
                        "canonical": tuple(sorted(entry.canonical_id for entry in entries)),
                    },
                    "source_schema_class": participant.get("schemaClass"),
                    "species": participant.get("speciesName"),
                },
                provenance=({"source": "Reactome", "release": snapshot.release, "snapshot_digest": snapshot.snapshot_digest},),
            ))
            variables.append(VariableSpec(
                entity_id, entity_id, "state", owner, (), (), variable_unit, "nonnegative_real",
            ))

        parameters_by_id: dict[str, ParameterSpec] = {}
        channels = []
        for record in records:
            reaction_id = record["stId"]
            overlay = overlays[reaction_id]
            reactants, products = reaction_parts[reaction_id]
            for parameter in overlay.parameters:
                previous = parameters_by_id.get(parameter.id)
                if previous is not None and canonical_json(previous) != canonical_json(parameter):
                    _conflict(conflicts, "E-SOURCE-003", f"/parameters/{parameter.id}", "identical shared declaration", parameter)
                parameters_by_id[parameter.id] = parameter
            literature = tuple(
                {"pubmed": item.get("pubMedIdentifier"), "title": item.get("title")}
                for item in record.get("literatureReference", []) if isinstance(item, Mapping)
            )
            evidence = {
                "structure_source": "Reactome",
                "structure_version": record["stIdVersion"],
                "structure_evidence_level": "inferred_database_structure" if record.get("isInferred") else "curated_database_structure",
                "literature": literature,
                "review_status": record.get("reviewStatus", {}).get("definition") if isinstance(record.get("reviewStatus"), Mapping) else None,
                "kinetic_overlay": overlay.overlay_id,
                "kinetic_evidence": overlay.evidence,
                "kinetic_assumption": overlay.assumption,
            }
            channels.append(ReactionSpec(
                id=reaction_id,
                reactants=reactants,
                products=products,
                rate_dag=overlay.rate_dag,
                compartment=record["compartment"][0]["displayName"],
                evidence=evidence,
                provenance=(
                    {"role": "structure", "source": "Reactome", "version": record["stIdVersion"], "release": snapshot.release},
                    {"role": "kinetics", "source": "external_overlay", "overlay_id": overlay.overlay_id, "rate_digest": overlay.rate_dag.digest},
                ),
            ))
        if any(item.blocking for item in conflicts):
            blocking = True
        else:
            model = ModelSpec(
                blocks=(ModelBlock(
                    owner,
                    variables=tuple(sorted(all_entity_ids)),
                    contributions=tuple(sorted(reaction_parts)),
                ),),
                entities=tuple(entities),
                variables=tuple(variables),
                parameters=tuple(parameters_by_id[key] for key in sorted(parameters_by_id)),
                channels=tuple(sorted(channels, key=lambda item: item.id)),
                constraints=(),
                state_order=tuple(sorted(all_entity_ids)),
                channel_order=tuple(sorted(reaction_parts)),
                provenance=({"source": "Reactome", "release": snapshot.release, "snapshot_digest": snapshot.snapshot_digest},),
            )
            reaction_evidence = tuple(
                {
                    "reaction": record["stIdVersion"],
                    "inferred": bool(record.get("isInferred", False)),
                    "literature": tuple(
                        item.get("pubMedIdentifier") for item in record.get("literatureReference", [])
                        if isinstance(item, Mapping) and item.get("pubMedIdentifier") is not None
                    ),
                } for record in records
            )
            evidence = EvidenceRecord(
                evidence_id=f"reactome-{snapshot.release}-{snapshot.snapshot_digest[:12]}",
                source="Reactome Content Service",
                version=snapshot.release,
                evidence_level="curated_database_structure",
                statement="Reaction direction, participants, stoichiometry and compartments only; no kinetic, cell-type or flux claim is inherited.",
                metadata={"reactions": reaction_evidence, "kinetic_source": "independent overlays"},
            )
            module = PathwayModuleSpec(
                spec_version="1.0",
                module_id=module_id,
                module_version=module_version,
                kind=kind,
                model=model,
                entity_map_ref={
                    "version": entity_map.map_version,
                    "digest": entity_map.map_digest,
                    "source": "Reactome",
                    "release": snapshot.release,
                    "pathway_refs": tuple(record["stId"] for record in records),
                },
                evidence=(evidence,),
                validation={
                    "status": "source_adapted",
                    "structure_validated": True,
                    "database_kinetics_claimed": False,
                    "kinetic_overlay_ids": tuple(overlays[key].overlay_id for key in sorted(overlays)),
                },
                provenance=(ProvenanceRecord(
                    f"reactome-release-{snapshot.release}", "Reactome", snapshot.release,
                    {"snapshot_digest": snapshot.snapshot_digest, "retrieved_at": snapshot.retrieved_at, "source_url": snapshot.source_url},
                ),),
            )
            validation = validate_pathway_module(module)
            if not validation.ok:
                for diagnostic in validation.errors:
                    _conflict(conflicts, diagnostic.code, diagnostic.path, diagnostic.expected, diagnostic.actual)
                module = None

    report = SourceAdaptationReport(
        source="Reactome",
        release=snapshot.release,
        snapshot_digest=snapshot.snapshot_digest,
        entity_map_digest=entity_map.map_digest,
        module_digest=module.module_digest if module is not None else None,
        records_read=len(snapshot.records),
        records_adapted=len(records) if module is not None else 0,
        exact_duplicate_records=duplicate_count,
        conflicts=tuple(sorted(conflicts, key=lambda item: (item.path, item.code, canonical_json(item)))),
        validation=validation,
        readiness={
            "module_ready": module is not None and validation.ok,
            "assembly_ready": module is not None and validation.ok,
            "simulate_ready": False,
            "fit_ready": False,
        },
    )
    return ReactomeAdaptationResult(module=module, entity_map=entity_map, report=report)


__all__ = [
    "EntityMapEntry", "EntityMapSpec", "KineticOverlay", "ReactomeAdaptationResult",
    "ReactomeSnapshot", "SourceAdaptationReport", "SourceConflict", "adapt_reactome_snapshot",
    "load_reactome_snapshot",
]
