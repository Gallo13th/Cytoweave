"""Stage E2/H controlled Reactome snapshot adaptation.

Only immutable, release-pinned Reactome Content Service snapshots are accepted.
The adapter imports reaction direction, participants, stoichiometry, compartments
and source evidence.  Kinetic laws are never inferred from a pathway record:
every reaction requires an independently evidenced :class:`KineticOverlay`.

Stage-H (H-1) hardening keeps the same executable contract while making the
evidence boundary explicit:

* ``catalystActivity`` and ``regulatedBy`` entries become frozen, evidence-only
  :class:`CatalystActivityEvidence` / :class:`RegulationEvidence` records.  They
  never produce a rate, a parameter, or an automatic regulation-to-kinetics
  mapping (``E-REGULATION-001`` is reported non-blocking for every edge).
* disease-annotated, inferred, black-box, transport and other non-normal source
  events are listed in an explicit :class:`ExcludedRecord` ledger instead of
  silently disappearing.  Records that would be forced into the executable
  structure (for example through a kinetic overlay) raise a blocking conflict.
* explicit source direction is honoured (``right-to-left`` swaps the projected
  sides); legacy snapshots without a ``direction`` field keep the historical
  implicit left-to-right projection with a non-blocking ``E-DIRECTION-001``
  note.  Unsupported direction values block.
* multi-compartment participant projections are rejected
  (``E-COMPARTMENT-001``) and malformed stoichiometry blocks
  (``E-STOICH-001``); missing evidence provenance blocks (``E-EVIDENCE-001``).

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


#: Explicit source directions this adapter can project.  A right-to-left record
#: is adapted by swapping the declared input/output sides; anything else blocks.
SUPPORTED_SOURCE_DIRECTIONS = frozenset({"left-to-right", "right-to-left"})

#: Reactome ``category`` values treated as normal concrete chemistry.  Transport
#: events and every other non-normal category stay evidence-only.  A missing
#: category is accepted for legacy projections that did not retain the field.
NORMAL_REACTION_CATEGORIES = frozenset({
    "binding", "catalytic", "reaction", "dissociation", "transition",
})

#: Schema classes that are never executable reactions even when they describe a
#: curated event.  ``BlackBoxEvent`` has no explicit mechanism to project.
EXCLUDED_SCHEMA_CLASSES = frozenset({"BlackBoxEvent"})

_POLARITY_BY_SCHEMA_CLASS = {
    "PositiveRegulation": "positive",
    "NegativeRegulation": "negative",
    "Requirement": "positive",
}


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
class CatalystActivityEvidence(FrozenSpec):
    """One ``catalystActivity`` association retained as evidence only.

    Reactome may associate several protein/complex/active-unit catalysts with a
    single reaction.  They are kept many-to-many and never collapsed into one
    enzyme, a ``kcat``, or any other kinetic parameter.
    """

    reaction_id: str
    reaction_version: str
    catalyst_id: str
    catalyst_version: str
    catalyst_name: str = ""
    catalyst_schema_class: str = ""
    activity_id: str = ""
    activity_name: str = ""
    active_unit_ids: tuple[str, ...] = ()
    source_path: str = ""
    evidence_only: bool = True
    literature: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class RegulationEvidence(FrozenSpec):
    """One ``regulatedBy`` edge retained as evidence only.

    ``polarity`` is ``positive``/``negative`` when the source declares it and
    ``unknown`` otherwise.  An unknown polarity is still evidence-only: the
    adapter never guesses a sign, a mechanism, or a rate law.
    """

    reaction_id: str
    reaction_version: str
    regulator_id: str
    regulator_name: str = ""
    regulator_version: str = ""
    regulator_schema_class: str = ""
    polarity: str = "unknown"
    regulation_type: str = ""
    mechanism: str = ""
    source_path: str = ""
    evidence_only: bool = True
    literature: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ExcludedRecord(FrozenSpec):
    """One source record deliberately kept out of the executable structure."""

    record_id: str
    record_version: str
    schema_class: str
    category: str
    reason_code: str
    reason: str
    source_path: str = ""
    evidence_only: bool = True


@dataclass(frozen=True)
class BufferedParticipantEvidence(FrozenSpec):
    """One caller-declared buffered participant, kept as explicit evidence.

    A buffered participant (for example the proton ``H+``) is *not* deleted from
    the source record: it is stripped from the projected stoichiometry only after
    the adapter records every reaction side and source version in which it
    occurs, so the closure decision stays auditable.  It needs no entity-map
    entry, never becomes a dynamic variable, and is reported separately from the
    excluded-record ledger.
    """

    participant_id: str
    label: str
    reaction_ids: tuple[str, ...] = ()
    sides: tuple[str, ...] = ()
    source_versions: tuple[str, ...] = ()
    evidence_only: bool = True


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
    records_excluded: int = 0
    catalyst_evidence: tuple[CatalystActivityEvidence, ...] = ()
    regulation_evidence: tuple[RegulationEvidence, ...] = ()
    excluded_records: tuple[ExcludedRecord, ...] = ()
    buffered_participants: tuple[BufferedParticipantEvidence, ...] = ()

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


def _normalize_buffered_participants(value: Any) -> dict[str, str]:
    """Validate the additive stage-H ``buffered_participants`` declaration.

    The keys are source physical-entity IDs (``stId``); the values are human
    readable labels used only in the evidence ledger.  An omitted/empty mapping
    reproduces the exact pre-stage-H adaptation behaviour.
    """

    if not isinstance(value, Mapping):
        _fail(
            "E-SCHEMA-001", "/buffered_participants",
            "a mapping of source participant IDs to buffered-species labels",
            type(value).__name__,
        )
    normalized: dict[str, str] = {}
    for participant_id, label in value.items():
        if not _text(participant_id):
            _fail(
                "E-SCHEMA-001", f"/buffered_participants/{participant_id!r}",
                "a non-empty source participant ID", participant_id,
            )
        if not _text(label):
            _fail(
                "E-SCHEMA-001", f"/buffered_participants/{participant_id}",
                "a non-empty buffered-species label", label,
            )
        normalized[str(participant_id)] = str(label)
    return normalized


def _participant_ids(record: Mapping[str, Any]) -> set[str]:
    """Return the physical-entity IDs appearing on either side of one record."""

    identifiers: set[str] = set()
    for field_name in ("input", "output"):
        values = record.get(field_name, [])
        if not isinstance(values, (list, tuple)):
            continue
        for participant in values:
            if isinstance(participant, Mapping) and _text(participant.get("stId")):
                identifiers.add(_text(participant.get("stId")))
    return identifiers


def _strip_buffered_participants(
    reaction_id: str,
    reactants: dict[str, int],
    products: dict[str, int],
    left: dict[str, Mapping[str, Any]],
    right: dict[str, Mapping[str, Any]],
    buffered: Mapping[str, str],
    occurrences: dict[str, dict[str, set[str]]],
) -> None:
    """Remove declared buffered participants and record where they occurred.

    Both the projected stoichiometry and the participant projections are
    stripped so the buffered entity neither receives an entity-map requirement
    nor becomes a dynamic variable; the occurrence ledger is the evidence that
    nothing was silently deleted.
    """

    for participant_id in buffered:
        for side_name, selected in (("input", left), ("output", right)):
            participant = selected.pop(participant_id, None)
            if participant is None:
                continue
            stats = occurrences[participant_id]
            stats["reactions"].add(reaction_id)
            stats["sides"].add(side_name)
            version = _text(participant.get("stIdVersion"))
            if version:
                stats["versions"].add(version)
        reactants.pop(participant_id, None)
        products.pop(participant_id, None)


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


def _literature(value: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    items = []
    for entry in value:
        if isinstance(entry, Mapping):
            items.append({"pubmed": entry.get("pubMedIdentifier"), "title": entry.get("title")})
    return tuple(items)


def _compartment_name(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return _text(value.get("displayName")) or _text(value.get("name"))
    return ""


def _declared_compartment(
    participant: Mapping[str, Any], path: str, conflicts: list[SourceConflict],
) -> str:
    """Return a participant-level compartment, or ``""`` when it is undeclared."""

    value = participant.get("compartment")
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        if len(value) != 1:
            _conflict(
                conflicts, "E-COMPARTMENT-001", path,
                "exactly one participant compartment", tuple(_compartment_name(item) for item in value),
            )
            return ""
        value = value[0]
    name = _compartment_name(value)
    if not name:
        _conflict(
            conflicts, "E-COMPARTMENT-001", path, "named participant compartment",
            participant.get("compartment"),
        )
    return name


def _reaction_compartment(record: Mapping[str, Any], conflicts: list[SourceConflict]) -> str:
    reaction_id = _text(record.get("stId"))
    path = f"/records/{reaction_id}/compartment"
    values = record.get("compartment")
    if isinstance(values, (list, tuple)):
        if len(values) != 1 or not isinstance(values[0], Mapping):
            _conflict(
                conflicts, "E-COMPARTMENT-001", path,
                "exactly one named source compartment for an executable reaction", values,
            )
            return ""
        name = _compartment_name(values[0])
        if not name:
            _conflict(conflicts, "E-COMPARTMENT-001", path, "named source compartment", values[0])
            return ""
        return name
    _conflict(
        conflicts, "E-COMPARTMENT-001", path,
        "exactly one named source compartment for an executable reaction", values,
    )
    return ""


def _source_direction(
    record: Mapping[str, Any], conflicts: list[SourceConflict],
) -> tuple[str, str]:
    """Resolve the projected direction and its provenance basis.

    Returns ``("", "explicit_unsupported")`` after a blocking conflict when the
    declared value cannot be projected.  A snapshot without the field keeps the
    historical implicit left-to-right projection plus a non-blocking note.
    """

    reaction_id = _text(record.get("stId"))
    path = f"/records/{reaction_id}/direction"
    raw = record.get("direction")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        _conflict(
            conflicts, "E-DIRECTION-001", path,
            "explicit source direction from the pinned snapshot", raw, blocking=False,
            resolution="legacy snapshot: implicit left-to-right projection retained",
        )
        return "left-to-right", "legacy_implicit_left_to_right"
    text = _text(raw)
    if text not in SUPPORTED_SOURCE_DIRECTIONS:
        _conflict(
            conflicts, "E-DIRECTION-001", path,
            tuple(sorted(SUPPORTED_SOURCE_DIRECTIONS)), raw,
        )
        return "", "explicit_unsupported"
    return text, "explicit_source_field"


def _participant_multiplicity(
    participant: Mapping[str, Any], path: str, conflicts: list[SourceConflict],
) -> int | None:
    if "stoichiometry" not in participant:
        return 1
    raw = participant.get("stoichiometry")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        _conflict(
            conflicts, "E-STOICH-001", path + "/stoichiometry",
            "positive integer stoichiometric coefficient", raw,
        )
        return None
    return raw


def _participants(
    record: Mapping[str, Any], field: str, conflicts: list[SourceConflict],
) -> tuple[dict[str, int], dict[str, Mapping[str, Any]]]:
    """Parse one reaction side, honouring explicit integer stoichiometry."""

    values = record.get(field, [])
    base = f"/records/{record.get('stId')}/{field}"
    if not isinstance(values, (list, tuple)):
        _conflict(conflicts, "E-SCHEMA-001", base, "participant array", values)
        return {}, {}
    counts: Counter[str] = Counter()
    selected: dict[str, Mapping[str, Any]] = {}
    for index, participant in enumerate(values):
        path = f"{base}/{index}"
        if not isinstance(participant, Mapping):
            _conflict(conflicts, "E-SCHEMA-001", path, "physical entity object", participant)
            continue
        entity_id = _text(participant.get("stId"))
        version = _text(participant.get("stIdVersion"))
        if not entity_id or not version:
            _conflict(conflicts, "E-SCHEMA-001", path, "versioned physical entity", participant)
            continue
        multiplicity = _participant_multiplicity(participant, path, conflicts)
        if multiplicity is None:
            continue
        counts[entity_id] += multiplicity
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


def _catalyst_evidence(
    record: Mapping[str, Any], conflicts: list[SourceConflict],
) -> tuple[CatalystActivityEvidence, ...]:
    """Collect ``catalystActivity`` associations as evidence-only records."""

    reaction_id = _text(record.get("stId"))
    reaction_version = _text(record.get("stIdVersion"))
    values = record.get("catalystActivity")
    if values is None:
        return ()
    base = f"/records/{reaction_id}/catalystActivity"
    if not isinstance(values, (list, tuple)):
        _conflict(conflicts, "E-EVIDENCE-001", base, "catalystActivity array", values)
        return ()
    records = []
    for index, item in enumerate(values):
        path = f"{base}/{index}"
        if not isinstance(item, Mapping):
            _conflict(conflicts, "E-EVIDENCE-001", path, "CatalystActivity object", item)
            continue
        entity = item.get("physicalEntity")
        if not isinstance(entity, Mapping):
            _conflict(conflicts, "E-EVIDENCE-001", path + "/physicalEntity", "versioned physical entity", entity)
            continue
        catalyst_id = _text(entity.get("stId"))
        catalyst_version = _text(entity.get("stIdVersion"))
        if not catalyst_id or not catalyst_version:
            _conflict(
                conflicts, "E-EVIDENCE-001", path + "/physicalEntity",
                "versioned catalyst identity (stId and stIdVersion)", entity,
            )
            continue
        activity = item.get("activity")
        active_unit_ids = []
        active_units = item.get("activeUnit")
        if isinstance(active_units, (list, tuple)):
            for unit in active_units:
                if isinstance(unit, Mapping) and _text(unit.get("stId")):
                    active_unit_ids.append(_text(unit.get("stId")))
        records.append(CatalystActivityEvidence(
            reaction_id=reaction_id,
            reaction_version=reaction_version,
            catalyst_id=catalyst_id,
            catalyst_version=catalyst_version,
            catalyst_name=_text(entity.get("displayName")),
            catalyst_schema_class=_text(entity.get("schemaClass")),
            activity_id=_text(activity.get("stId")) if isinstance(activity, Mapping) else "",
            activity_name=_text(activity.get("displayName")) if isinstance(activity, Mapping) else "",
            active_unit_ids=tuple(sorted(active_unit_ids)),
            source_path=path,
            literature=_literature(item.get("literatureReference")),
        ))
    return tuple(sorted(
        records,
        key=lambda item: (item.catalyst_id, item.catalyst_version, item.activity_id, item.source_path),
    ))


def _regulation_polarity(item: Mapping[str, Any]) -> str:
    schema_class = _text(item.get("schemaClass"))
    polarity = _POLARITY_BY_SCHEMA_CLASS.get(schema_class, "")
    if not polarity:
        regulation_type = _text(item.get("regulationType")).lower()
        polarity = regulation_type if regulation_type in {"positive", "negative"} else ""
    return polarity or "unknown"


def _regulation_evidence(
    record: Mapping[str, Any], conflicts: list[SourceConflict],
) -> tuple[RegulationEvidence, ...]:
    """Collect ``regulatedBy`` edges as evidence-only records; never a rate law."""

    reaction_id = _text(record.get("stId"))
    reaction_version = _text(record.get("stIdVersion"))
    values = record.get("regulatedBy")
    if values is None:
        return ()
    base = f"/records/{reaction_id}/regulatedBy"
    if not isinstance(values, (list, tuple)):
        _conflict(conflicts, "E-EVIDENCE-001", base, "regulatedBy array", values)
        return ()
    records = []
    for index, item in enumerate(values):
        path = f"{base}/{index}"
        if not isinstance(item, Mapping):
            _conflict(conflicts, "E-EVIDENCE-001", path, "Regulation object", item)
            continue
        regulator = item.get("regulator")
        if isinstance(regulator, Mapping):
            regulator_id = _text(regulator.get("stId"))
            regulator_version = _text(regulator.get("stIdVersion"))
            regulator_name = _text(regulator.get("displayName"))
            regulator_schema = _text(regulator.get("schemaClass"))
        else:
            regulator_id = _text(regulator)
            regulator_version = ""
            regulator_name = ""
            regulator_schema = ""
        if not regulator_id:
            _conflict(
                conflicts, "E-EVIDENCE-001", path + "/regulator",
                "versioned regulator identity for a recorded regulation edge", regulator,
            )
            continue
        target = item.get("regulatedEntity")
        if isinstance(target, Mapping):
            target_id = _text(target.get("stId"))
        else:
            target_id = _text(target)
        if target_id and target_id != reaction_id:
            _conflict(
                conflicts, "E-REGULATION-001", path + "/regulatedEntity",
                reaction_id, target_id,
                resolution="regulation evidence must target the reaction it is nested under",
            )
            continue
        records.append(RegulationEvidence(
            reaction_id=reaction_id,
            reaction_version=reaction_version,
            regulator_id=regulator_id,
            regulator_name=regulator_name,
            regulator_version=regulator_version,
            regulator_schema_class=regulator_schema,
            polarity=_regulation_polarity(item),
            regulation_type=_text(item.get("regulationType")),
            mechanism=_text(item.get("mechanism")),
            source_path=path,
            literature=_literature(item.get("literatureReference")),
        ))
        # Every regulation edge stays evidence-only in H-1: recording it must
        # never be read as an automatically derived activation/repression rate.
        _conflict(
            conflicts, "E-REGULATION-001", path,
            "externally evidenced rate law; the adapter records regulation evidence only",
            {"reaction": reaction_id, "regulator": regulator_id, "polarity": _regulation_polarity(item)},
            blocking=False,
            resolution="evidence_only_external_kinetic_overlay_required",
        )
    return tuple(sorted(
        records,
        key=lambda item: (item.regulator_id, item.polarity, item.source_path),
    ))


def _source_exclusion(record: Mapping[str, Any]) -> ExcludedRecord | None:
    """Classify a record that must stay out of the executable structure."""

    record_id = _text(record.get("stId"))
    record_version = _text(record.get("stIdVersion"))
    schema_class = _text(record.get("schemaClass"))
    category = _text(record.get("category"))
    reason_code = ""
    reason = ""
    if record.get("isInDisease") is True:
        reason_code = "disease_annotation"
        reason = "disease-annotated events are boundary evidence, not executable normal chemistry"
    elif record.get("isInferred") is True:
        reason_code = "inferred_annotation"
        reason = "inferred events have no curated concrete mechanism"
    elif schema_class in EXCLUDED_SCHEMA_CLASSES:
        reason_code = "black_box_event"
        reason = "black-box events cannot be projected to explicit participants"
    elif schema_class != "Reaction":
        reason_code = "unsupported_schema_class"
        reason = "only concrete Reactome Reaction records are executable"
    elif category == "transport":
        reason_code = "transport_event"
        reason = "transport/compartment-crossing events are outside the executable projection"
    elif category and category not in NORMAL_REACTION_CATEGORIES:
        reason_code = "non_normal_category"
        reason = f"category {category!r} is not normal concrete chemistry"
    if not reason_code:
        return None
    return ExcludedRecord(
        record_id=record_id,
        record_version=record_version,
        schema_class=schema_class,
        category=category,
        reason_code=reason_code,
        reason=reason,
        source_path=f"/records/{record_id}",
    )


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
    buffered_participants: Mapping[str, str] = {},
) -> ReactomeAdaptationResult:
    """Adapt versioned Reactome structure into one validated pathway module.

    ``buffered_participants`` is an additive stage-H declaration mapping source
    physical-entity IDs to buffered-species labels (for example the proton).
    Declared participants need no entity-map entry and never become dynamic
    variables; every declared occurrence is recorded as explicit evidence in
    :attr:`SourceAdaptationReport.buffered_participants` and in the module
    evidence.  An empty mapping (the default) preserves the previous behaviour
    exactly.
    """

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
    buffered = _normalize_buffered_participants(buffered_participants)
    if buffered:
        present: set[str] = set()
        for record in records:
            present |= _participant_ids(record)
        for participant_id in sorted(set(buffered) - present):
            _conflict(
                conflicts, "E-REF-001", f"/buffered_participants/{participant_id}",
                "a participant present in the pinned snapshot records", participant_id,
            )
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

    excluded_records: list[ExcludedRecord] = []
    executable: list[Mapping[str, Any]] = []
    for record in records:
        exclusion = _source_exclusion(record)
        if exclusion is not None:
            excluded_records.append(exclusion)
            continue
        executable.append(record)
    excluded_ids = {item.record_id for item in excluded_records}
    for reaction_id in sorted(excluded_ids & set(overlays)):
        _conflict(
            conflicts, "E-CAP-001", f"/records/{reaction_id}",
            "an excluded source record never receives an executable rate law",
            next(item.reason_code for item in excluded_records if item.record_id == reaction_id),
        )
    if not executable:
        _conflict(
            conflicts, "E-CAP-001", "/records",
            "at least one executable concrete normal Reaction",
            tuple((item.record_id, item.reason_code) for item in excluded_records),
        )

    entities_by_id: dict[str, Mapping[str, Any]] = {}
    compartments: dict[str, str] = {}
    reaction_parts: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    reaction_compartments: dict[str, str] = {}
    reaction_directions: dict[str, tuple[str, str]] = {}
    catalyst_evidence: list[CatalystActivityEvidence] = []
    regulation_evidence: list[RegulationEvidence] = []
    buffered_occurrences: dict[str, dict[str, set[str]]] = {
        participant_id: {"reactions": set(), "sides": set(), "versions": set()}
        for participant_id in buffered
    }
    all_entity_ids: set[str] = set()
    for record in executable:
        reaction_id = _text(record.get("stId"))
        path = f"/records/{reaction_id}"
        if not _text(record.get("stIdVersion")):
            _conflict(conflicts, "E-SCHEMA-001", path + "/stIdVersion", "versioned reaction record", record.get("stIdVersion"))
        direction, direction_basis = _source_direction(record, conflicts)
        if not direction:
            continue
        compartment = _reaction_compartment(record, conflicts)
        if not compartment:
            continue
        reaction_compartments[reaction_id] = compartment
        reaction_directions[reaction_id] = (direction, direction_basis)
        catalyst_evidence.extend(_catalyst_evidence(record, conflicts))
        regulation_evidence.extend(_regulation_evidence(record, conflicts))
        reactants, left = _participants(record, "input", conflicts)
        products, right = _participants(record, "output", conflicts)
        if buffered:
            _strip_buffered_participants(
                reaction_id, reactants, products, left, right,
                buffered, buffered_occurrences,
            )
        if direction == "right-to-left":
            reactants, products = products, reactants
        reaction_parts[reaction_id] = (reactants, products)
        participant_compartments: set[str] = set()
        for participant in tuple(left.values()) + tuple(right.values()):
            entity_id = participant["stId"]
            all_entity_ids.add(entity_id)
            if entity_id in entities_by_id and canonical_json(entities_by_id[entity_id]) != canonical_json(participant):
                _conflict(conflicts, "E-SOURCE-003", f"/entities/{entity_id}", "one physical-entity version", participant.get("stIdVersion"))
            entities_by_id[entity_id] = participant
            declared = _declared_compartment(
                participant, f"/entities/{entity_id}/compartment", conflicts,
            )
            if declared:
                participant_compartments.add(declared)
                if declared != compartment:
                    _conflict(
                        conflicts, "E-COMPARTMENT-001", f"/entities/{entity_id}/compartment",
                        compartment, declared,
                    )
            entity_compartment = declared or compartment
            if entity_id in compartments and compartments[entity_id] != entity_compartment:
                _conflict(
                    conflicts, "E-COMPARTMENT-001", f"/entities/{entity_id}/compartment",
                    "one compartment per local entity in the executable projection",
                    (compartments[entity_id], entity_compartment),
                )
            compartments[entity_id] = entity_compartment
            if _entity_kind(participant) is None:
                _conflict(conflicts, "E-CAP-001", f"/entities/{entity_id}/schemaClass", "supported physical entity class", participant.get("schemaClass"))
            entries = mappings.get((entity_id, participant["stIdVersion"]), [])
            if not entries:
                _conflict(
                    conflicts, "E-SOURCE-004", f"/entities/{entity_id}",
                    "exact map entry matching the source entity version", participant["stIdVersion"],
                )
        if len(participant_compartments) > 1:
            _conflict(
                conflicts, "E-COMPARTMENT-001", path + "/input",
                "one participant compartment for an executable reaction",
                tuple(sorted(participant_compartments)),
            )

    if len(set(reaction_compartments.values())) > 1:
        _conflict(
            conflicts, "E-COMPARTMENT-001", "/records",
            "one compartment for the first executable projection",
            tuple(sorted(set(reaction_compartments.values()))),
        )
    if len(set(compartments.values())) > 1:
        _conflict(
            conflicts, "E-COMPARTMENT-001", "/entities",
            "one compartment for the first executable projection",
            tuple(sorted(set(compartments.values()))),
        )

    for record in executable:
        reaction_id = _text(record.get("stId"))
        overlay = overlays.get(reaction_id)
        if overlay is None:
            _conflict(
                conflicts, "E-KINETICS-001", f"/records/{reaction_id}/rate_dag",
                "independently evidenced kinetic overlay", None,
            )
            continue
        _validate_overlay(overlay, record, all_entity_ids, variable_unit, time_unit, conflicts)

    buffered_records = tuple(
        BufferedParticipantEvidence(
            participant_id=participant_id,
            label=buffered[participant_id],
            reaction_ids=tuple(sorted(stats["reactions"])),
            sides=tuple(sorted(stats["sides"])),
            source_versions=tuple(sorted(stats["versions"])),
        )
        for participant_id, stats in sorted(buffered_occurrences.items())
    )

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
        for record in executable:
            reaction_id = record["stId"]
            overlay = overlays[reaction_id]
            reactants, products = reaction_parts[reaction_id]
            direction, direction_basis = reaction_directions[reaction_id]
            for parameter in overlay.parameters:
                previous = parameters_by_id.get(parameter.id)
                if previous is not None and canonical_json(previous) != canonical_json(parameter):
                    _conflict(conflicts, "E-SOURCE-003", f"/parameters/{parameter.id}", "identical shared declaration", parameter)
                parameters_by_id[parameter.id] = parameter
            literature = tuple(
                {"pubmed": item.get("pubMedIdentifier"), "title": item.get("title")}
                for item in record.get("literatureReference", []) if isinstance(item, Mapping)
            )
            reaction_catalysts = sorted({
                item.catalyst_id for item in catalyst_evidence if item.reaction_id == reaction_id
            })
            reaction_regulators = sorted({
                item.regulator_id for item in regulation_evidence if item.reaction_id == reaction_id
            })
            evidence = {
                "structure_source": "Reactome",
                "structure_version": record["stIdVersion"],
                "structure_evidence_level": "curated_database_structure",
                "source_record_digest": stable_digest(record),
                "category": record.get("category"),
                "schema_class": record.get("schemaClass"),
                "is_in_disease": bool(record.get("isInDisease", False)),
                "is_inferred": bool(record.get("isInferred", False)),
                "literature": literature,
                "review_status": record.get("reviewStatus", {}).get("definition") if isinstance(record.get("reviewStatus"), Mapping) else None,
                "direction": direction,
                "direction_basis": direction_basis,
                "catalysts": tuple(reaction_catalysts),
                "regulated_by": tuple(reaction_regulators),
                "kinetic_overlay": overlay.overlay_id,
                "kinetic_evidence": overlay.evidence,
                "kinetic_assumption": overlay.assumption,
            }
            channels.append(ReactionSpec(
                id=reaction_id,
                reactants=reactants,
                products=products,
                rate_dag=overlay.rate_dag,
                compartment=reaction_compartments[reaction_id],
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
                    "direction": reaction_directions[record["stId"]][0],
                    "direction_basis": reaction_directions[record["stId"]][1],
                    "literature": tuple(
                        item.get("pubMedIdentifier") for item in record.get("literatureReference", [])
                        if isinstance(item, Mapping) and item.get("pubMedIdentifier") is not None
                    ),
                } for record in executable
            )
            evidence = EvidenceRecord(
                evidence_id=f"reactome-{snapshot.release}-{snapshot.snapshot_digest[:12]}",
                source="Reactome Content Service",
                version=snapshot.release,
                evidence_level="curated_database_structure",
                statement="Reaction direction, participants, stoichiometry and compartments only; regulation/catalyst records are evidence-only; no kinetic, cell-type or flux claim is inherited.",
                metadata={
                    "reactions": reaction_evidence,
                    "kinetic_source": "independent overlays",
                    "catalyst_activity": tuple(
                        {"reaction": item.reaction_id, "catalyst": item.catalyst_id, "activity": item.activity_id}
                        for item in sorted(catalyst_evidence, key=lambda entry: (entry.reaction_id, entry.catalyst_id, entry.activity_id))
                    ),
                    "regulation_evidence": tuple(
                        {"reaction": item.reaction_id, "regulator": item.regulator_id, "polarity": item.polarity}
                        for item in sorted(regulation_evidence, key=lambda entry: (entry.reaction_id, entry.regulator_id, entry.polarity))
                    ),
                    "excluded_records": tuple(
                        {"record": item.record_id, "reason": item.reason_code}
                        for item in sorted(excluded_records, key=lambda entry: (entry.record_id, entry.reason_code))
                    ),
                    **(
                        {
                            "buffered_participants": tuple(
                                {
                                    "participant": item.participant_id,
                                    "label": item.label,
                                    "reactions": item.reaction_ids,
                                    "sides": item.sides,
                                    "source_versions": item.source_versions,
                                }
                                for item in buffered_records
                            )
                        }
                        if buffered_records
                        else {}
                    ),
                },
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
                    "pathway_refs": tuple(record["stId"] for record in executable),
                },
                evidence=(evidence,),
                validation={
                    "status": "source_adapted",
                    "structure_validated": True,
                    "database_kinetics_claimed": False,
                    "kinetic_overlay_ids": tuple(overlays[key].overlay_id for key in sorted(overlays)),
                    "direction_basis": tuple(
                        {"reaction": record["stId"], "basis": reaction_directions[record["stId"]][1]}
                        for record in executable
                    ),
                    "evidence_only_records": {
                        "catalysts": len(catalyst_evidence),
                        "regulations": len(regulation_evidence),
                        "excluded": len(excluded_records),
                        **(
                            {"buffered_participants": len(buffered_records)}
                            if buffered_records
                            else {}
                        ),
                    },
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
        records_adapted=len(executable) if module is not None else 0,
        exact_duplicate_records=duplicate_count,
        conflicts=tuple(sorted(conflicts, key=lambda item: (item.path, item.code, canonical_json(item)))),
        validation=validation,
        readiness={
            "module_ready": module is not None and validation.ok,
            "assembly_ready": module is not None and validation.ok,
            "simulate_ready": False,
            "fit_ready": False,
        },
        records_excluded=len(excluded_records),
        catalyst_evidence=tuple(sorted(
            catalyst_evidence,
            key=lambda item: (item.reaction_id, item.catalyst_id, item.catalyst_version, item.activity_id),
        )),
        regulation_evidence=tuple(sorted(
            regulation_evidence,
            key=lambda item: (item.reaction_id, item.regulator_id, item.polarity, item.source_path),
        )),
        excluded_records=tuple(sorted(
            excluded_records, key=lambda item: (item.record_id, item.reason_code),
        )),
        buffered_participants=buffered_records,
    )
    return ReactomeAdaptationResult(module=module, entity_map=entity_map, report=report)


__all__ = [
    "BufferedParticipantEvidence",
    "CatalystActivityEvidence", "EntityMapEntry", "EntityMapSpec", "ExcludedRecord",
    "KineticOverlay", "ReactomeAdaptationResult", "ReactomeSnapshot",
    "RegulationEvidence", "SourceAdaptationReport", "SourceConflict",
    "NORMAL_REACTION_CATEGORIES", "SUPPORTED_SOURCE_DIRECTIONS",
    "adapt_reactome_snapshot", "load_reactome_snapshot",
]
