"""Stage J-2 real-data adapter: canonical tables, normalization and binding.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §2.1 (files and
adapter interfaces), §2.2 (observation / execution semantics) and §4 (G4,
preregistration and the J-2 acceptance row).  Supporting data-semantics rules
come from ``docs/design/data-boundaries.md`` §2-6, and the byte-pinned
``source.lock.json`` contract is owned by
:mod:`cytoweave.stage_j_catalog` (J-1).

This module is a **declaration and normalization layer**.  It reads one
user-authorized local data directory plus its strict lock file, validates the
canonical Stage J tables and produces frozen, content-addressed records.  It
never downloads, imputes, normalizes, filters, batch-corrects or fits anything,
and it never opens ``fit_ready`` / ``identify_ready``.

Interface (design §2.1):

``StageJAdapter.inspect(root, lock) -> StageJInventory``
    Read-only evidence inventory: verifies locked bytes/digests, table headers,
    primary keys and coverage/missing statistics.  A missing canonical table is
    recorded, not invented.
``StageJAdapter.normalize(inventory, mapping) -> NormalizedBundle``
    Strict normalization of ``context.json`` / ``events.tsv`` / ``samples.tsv``
    / ``analytes.tsv`` / ``readings.tsv`` / ``calibration.json``: stable primary
    keys, units, finite numbers, missing/censored/saturated reasons, original-row
    provenance, the stimulus/sampling/processing clock, biological unit, split
    block, plex/channel and analyte-batch calibration bindings.  It rejects
    path traversal, dangling references, duplicates and ragged rows instead of
    coercing them.
``StageJAdapter.build_admission(bundle, reviewed_request) -> AdmissionManifestPath``
    Materializes a strict Stage I ``g4_admission_manifest/v1`` file set (official
    loader validated) plus a separate Stage J prerequisite sidecar with its own
    content digest / file SHA.  A caller cannot weaken the fixed G4 policy.
``StageJAdapter.bind(bundle, request, fresh_g4, review, admission=...)``
    Re-verifies the locked bytes and content digests and returns a
    :class:`BoundProblem` only for a *fresh* ``GO`` G4 report whose digests match
    the re-evaluated manifest.  Failure raises; no half-bound object is
    returned.

Everything is deterministic: JSON/TSV outputs are sorted and canonical, and no
report or declaration carries a local absolute path or a raw payload row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import json
import math
import numbers
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .errors import FrozenMap, contract_fail
from .specs import (
    FrozenSpec,
    InterventionSpec,
    ObservationSpec,
    canonical_json,
    stable_digest,
)
from .stage_i_admission import (
    ADMISSION_MANIFEST_SCHEMA,
    ADMISSION_MANIFEST_VERSION,
    CALIBRATION_KINDS,
    CHECK_IDS,
    DECISION_GO,
    AdmissionManifest,
    G4AdmissionReport,
    evaluate_admission,
    load_admission_manifest,
)
from .stage_j_catalog import (
    LocalImportLock,
    load_local_import_lock,
    sha256_bytes,
    validate_local_import,
)
from .units import UnitParseError, compatible, parse_unit


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Read-only inventory schema tag.
INVENTORY_SCHEMA = "cytoweave.stage_j.inventory/v1"

#: Canonical normalized-bundle schema tag.
BUNDLE_SCHEMA = "cytoweave.stage_j.canonical_bundle/v1"

#: Canonical bundle contract version.
BUNDLE_VERSION = "1.0.0"

#: Context document schema tag.
CONTEXT_SCHEMA = "cytoweave.stage_j.context/v1"

#: Calibration document schema tag.
CALIBRATION_SCHEMA = "cytoweave.stage_j.calibration/v1"

#: Stage J prerequisite sidecar schema tag.
PREREQUISITE_SIDECAR_SCHEMA = "cytoweave.stage_j.prerequisites/v1"

#: Materialized Stage I admission directory schema tag.
ADMISSION_DIRECTORY_SCHEMA = "cytoweave.stage_j.admission_directory/v1"

#: Bound-problem schema tag.
BOUND_PROBLEM_SCHEMA = "cytoweave.stage_j.bound_problem/v1"

#: Canonical table file names (design §2.1).
TABLE_FILES: Mapping[str, str] = {
    "context": "context.json",
    "events": "events.tsv",
    "samples": "samples.tsv",
    "analytes": "analytes.tsv",
    "readings": "readings.tsv",
    "calibration": "calibration.json",
}

#: Canonical table order.
TABLE_ORDER: tuple[str, ...] = tuple(TABLE_FILES)

#: Canonical TAB-separated columns, in fixed order.
CANONICAL_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "events": (
        "arm_id",
        "event_id",
        "event_time",
        "event_unit",
        "role",
        "sequence",
        "dose_value",
        "dose_unit",
        "vehicle",
        "target_id",
        "directive_operator",
        "directive_target_ref",
        "efficacy",
        "efficacy_status",
        "evidence_ref",
        "control_arm_id",
    ),
    "samples": (
        "sample_id",
        "context_id",
        "arm_id",
        "biological_unit_id",
        "split_block_id",
        "stimulus_time",
        "sampling_time",
        "processing_time",
        "time_unit",
        "culture_batch_id",
        "batch_id",
        "plex_id",
        "channel_id",
        "lysate_id",
        "technical_replicate_id",
    ),
    "analytes": (
        "analyte_id",
        "entity_type",
        "target_id",
        "species_taxon_id",
        "uniprot_id",
        "isoform",
        "residue_sites",
        "peptide_sequence",
        "chebi_id",
        "compartment",
        "state_mapping",
        "observed_unit",
        "concentration_unit",
        "calibration_scope",
    ),
    "readings": (
        "sample_id",
        "analyte_id",
        "technical_id",
        "value",
        "unit",
        "status",
        "reason",
        "calibration_id",
        "batch_id",
        "reference_group",
        "source_row",
    ),
}

#: Stable primary keys (design §2.1).
PRIMARY_KEYS: Mapping[str, tuple[str, ...]] = {
    "events": ("arm_id", "event_id"),
    "samples": ("sample_id",),
    "analytes": ("analyte_id",),
    "readings": ("sample_id", "analyte_id", "technical_id"),
}

#: Allowed event roles.
EVENT_ROLES = frozenset({"vehicle", "stimulation", "inhibition"})

#: Allowed intervention efficiency evidence states (shared with Stage I).
EFFICIENCY_STATUSES = frozenset({"measured", "declared", "unknown"})

#: Analyte entity types.
ENTITY_TYPES = frozenset({"protein", "phosphoprotein", "metabolite"})

#: Reading quantification states.
READING_STATUSES = frozenset({"observed", "missing", "left_censored", "saturated"})

#: Reason vocabulary per reading state.  An observed value never carries a
#: missing/censoring/saturation excuse, and a masked value always names why.
READING_REASONS: Mapping[str, frozenset[str]] = {
    "observed": frozenset(),
    "missing": frozenset({"not_measured", "qc_failed", "sample_lost", "interference"}),
    "left_censored": frozenset({"below_lod", "below_loq"}),
    "saturated": frozenset({"above_uloq", "detector_saturation"}),
}

#: Allowed calibration curve kinds (identical to the Stage I vocabulary so the
#: materialized manifest cannot smuggle an additional curve class).
J_CALIBRATION_KINDS = frozenset(CALIBRATION_KINDS)

#: Approved-transfer records are the only alternative to a per-pair external
#: anchor in the Stage J gate; they are kept separate from curve kinds.
TRANSFER_APPROVAL_ROLES = frozenset({"metadata", "conversion_output"})

#: Allowed censoring models (fixed; live in the fixed G4 policy).
CENSORING_MODELS = frozenset({"left_censored_lognormal"})

#: Fixed Stage J G4 policy.  A caller cannot weaken or reorder it; the
#: materialized manifest always carries exactly this policy.
FIXED_POLICY: Mapping[str, Any] = FrozenMap(
    {
        "policy_id": "g4-stage-j-real-data-admission",
        "version": "1.0.0",
        "required_checks": list(CHECK_IDS),
        "min_biological_units": 3,
        "allowed_fixture_licenses": ["CC0-1.0", "CC-BY-4.0"],
        "allowed_censoring_models": ["left_censored_lognormal"],
        "required_thresholds": ["alpha", "holdout_coverage_tolerance", "min_effect_nats"],
        "required_time_roles": ["collection", "intervention", "processing"],
        "require_external_calibration_anchor": True,
        "require_preregister": True,
    }
)

#: Required preregistered threshold names (fixed by :data:`FIXED_POLICY`).
REQUIRED_THRESHOLDS: tuple[str, ...] = ("alpha", "holdout_coverage_tolerance", "min_effect_nats")

#: Required per-sample time roles (shared with Stage I TIME).
REQUIRED_TIME_ROLES: tuple[str, ...] = ("collection", "intervention", "processing")

#: Gates that stay closed until the Stage J gate returns a fresh GO.
DISABLED_GATES: tuple[str, ...] = (
    "real_data_binding_ready",
    "fit_ready",
    "identify_ready",
    "mechanism_claim_ready",
)

#: Distribution decisions accepted for materialized evidence files.
FILE_DISTRIBUTIONS = frozenset({"local_only", "deterministic_fixture"})

#: License redistribution declarations.
LICENSE_REDISTRIBUTION = frozenset({"allowed", "not_allowed"})

#: License validity states.
LICENSE_TERMS_STATUSES = frozenset({"effective", "pending", "unknown"})

_SHA256 = re.compile(r"[0-9a-f]{64}")
_CELLOSAURUS = re.compile(r"CVCL_[0-9]{4}")
_UNIPROT = re.compile(r"[A-Z0-9]{6,10}")
_CHEBI = re.compile(r"CHEBI:[0-9]+")
_SOURCE_ROW = re.compile(r"[A-Za-z0-9_./@#:+-]{1,200}")

_LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")

_fail = partial(contract_fail, stage="schema", object_ref=("stage_j_adapter",))


# ---------------------------------------------------------------------------
# Small strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _fail(code, path, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a string", type(value).__name__)
    if nonempty and not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    if value != value.strip():
        _wrong("E-SCHEMA-001", path, "a string without leading/trailing whitespace", value)
    return value


def _text_or_none(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _sha256(value: Any, path: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    text = _text(value, path)
    if not _SHA256.fullmatch(text):
        _wrong("E-SCHEMA-001", path, "a lowercase hex SHA-256 digest", text)
    return text


def _integer(value: Any, path: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", type(value).__name__)
    if minimum is not None and value < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _wrong("E-SCHEMA-001", path, "a real number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", value)
    return number


def _positive_number(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0.0:
        _wrong("E-OBS-001", path, "a strictly positive value", number)
    return number


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _enum(value: Any, path: str, allowed: frozenset[str]) -> str:
    text = _text(value, path)
    if text not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {sorted(allowed)}", text)
    return text


def _mapping(value: Any, path: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "a JSON object", type(value).__name__)
    missing = sorted(keys - set(value))
    unknown = sorted(set(value) - keys)
    if missing or unknown:
        _wrong(
            "E-SCHEMA-001",
            path,
            f"exactly the keys {sorted(keys)}",
            {"missing": missing, "unknown": unknown},
            remedy="Unknown or missing declaration keys are rejected, never ignored.",
        )
    return value


def _unit(value: Any, path: str, dimension: str | None = None) -> str:
    text = _text(value, path)
    try:
        parsed = parse_unit(text)
    except UnitParseError:
        _wrong("E-UNIT-001", path, "a parseable unit", text)
    if dimension is not None and not compatible(parsed, dimension):
        _wrong(
            "E-UNIT-001",
            path,
            f"a unit compatible with {dimension!r}",
            text,
            remedy="A dimensionally incompatible unit is rejected before any binding.",
        )
    return text


def _iso_instant(value: Any, path: str) -> str:
    text = _text(value, path)
    try:
        datetime.fromisoformat(text)
    except (TypeError, ValueError):
        _wrong("E-SCHEMA-001", path, "an ISO-8601 instant", text)
    return text


def _provenance(value: Any, path: str) -> str:
    """A source-row locator: relative, never an absolute local path or traversal."""

    text = _text(value, path)
    if any(marker in text for marker in _LOCAL_PATH_MARKERS):
        _wrong(
            "E-REF-001",
            path,
            "a relative original-row locator",
            text,
            remedy="Evidence provenance never embeds a local absolute path.",
        )
    pure = PurePosixPath(text)
    if pure.is_absolute() or "\\" in text:
        _wrong("E-REF-001", path, "a relative original-row locator", text)
    if any(part in ("", ".", "..") for part in pure.parts):
        _wrong("E-REF-001", path, "a normalized relative original-row locator", text)
    if not _SOURCE_ROW.fullmatch(text):
        _wrong("E-SCHEMA-001", path, "a bounded original-row locator", text)
    return text


def _parse_instant(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _try_float(value: str, path: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        _wrong("E-SCHEMA-001", path, "a real number", value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", value)
    return number


def _parse_integer(value: str, path: str, *, minimum: int | None = None) -> int:
    number = _try_float(value, path)
    if not number.is_integer():
        _wrong("E-SCHEMA-001", path, "an integer", value)
    integer = int(number)
    if minimum is not None and integer < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", integer)
    return integer


def _optional_float(value: str, path: str) -> float | None:
    if value == "":
        return None
    return _try_float(value, path)


def _optional_text(value: str, path: str) -> str | None:
    return value if value != "" else None


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _write_json(path: Path, payload: Any) -> bytes:
    raw = _json_bytes(payload)
    path.write_bytes(raw)
    return raw


def _read_json_document(path: Path, pointer: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        _wrong(
            "E-REF-001",
            pointer,
            "a readable UTF-8 JSON file",
            type(error).__name__,
            remedy="Every canonical document must be present and readable inside the local root.",
        )
    try:
        return json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        _wrong("E-SCHEMA-001", pointer, "valid UTF-8 JSON text", "unparseable document")


def _read_tsv(path: Path, table: str) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        _wrong(
            "E-REF-001",
            f"/{table}",
            "a readable UTF-8 TSV file",
            type(error).__name__,
        )
    if text.startswith("\ufeff"):
        _wrong("E-SCHEMA-001", f"/{table}", "UTF-8 without a byte-order mark", "BOM")
    lines = text.splitlines()
    while lines and lines[-1] == "":
        lines.pop()
    if not lines:
        _wrong("E-SCHEMA-001", f"/{table}", "a non-empty TSV with a header row", "empty table")
    header = tuple(lines[0].split("\t"))
    if any(column == "" for column in header):
        _wrong("E-SCHEMA-001", f"/{table}", "non-empty column names", list(header))
    if len(set(header)) != len(header):
        _wrong(
            "E-SCHEMA-001",
            f"/{table}",
            "unique column names",
            sorted({name for name in header if header.count(name) > 1}),
        )
    rows: list[tuple[str, ...]] = []
    for index, line in enumerate(lines[1:], start=2):
        fields = tuple(line.split("\t"))
        if len(fields) != len(header):
            _wrong(
                "E-SCHEMA-001",
                f"/{table}/row/{index}",
                f"exactly {len(header)} tab-separated fields",
                len(fields),
                remedy="Ragged rows are rejected; the adapter never pads or truncates a row.",
            )
        rows.append(fields)
    return header, tuple(rows)


def _resolve_columns(
    table: str,
    header: tuple[str, ...],
    mapping: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, int]:
    canonical = CANONICAL_COLUMNS[table]
    if mapping is None:
        remap: Mapping[str, str] = {name: name for name in canonical}
    else:
        if not isinstance(mapping, Mapping):
            _wrong("E-SCHEMA-001", "/mapping", "a table-name to column-map object", type(mapping).__name__)
        table_map = mapping.get(table)
        if table_map is None:
            remap = {name: name for name in canonical}
        else:
            if not isinstance(table_map, Mapping) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in table_map.items()
            ):
                _wrong("E-SCHEMA-001", f"/mapping/{table}", "a canonical to source column map", "")
            remap = dict(table_map)
            missing = sorted(set(canonical) - set(remap))
            unknown = sorted(set(remap) - set(canonical))
            if missing or unknown:
                _wrong(
                    "E-SCHEMA-001",
                    f"/mapping/{table}",
                    f"exactly the canonical columns {list(canonical)}",
                    {"missing": missing, "unknown": unknown},
                )
    positions: dict[str, int] = {}
    used: set[int] = set()
    for name in canonical:
        source = remap[name]
        if source not in header:
            _wrong(
                "E-REF-001",
                f"/{table}/{name}",
                f"a source column named {source!r}",
                list(header),
                remedy="A mapped source column must exist; nothing is filled implicitly.",
            )
        index = header.index(source)
        if index in used:
            _wrong("E-SCHEMA-001", f"/mapping/{table}", "a bijective column map", source)
        used.add(index)
        positions[name] = index
    return positions


def _row_values(
    table: str,
    positions: Mapping[str, int],
    row: tuple[str, ...],
) -> Mapping[str, str]:
    return {name: row[index] for name, index in positions.items()}


# ---------------------------------------------------------------------------
# Frozen inventory objects


@dataclass(frozen=True)
class InventoryFile(FrozenSpec):
    """One byte-verified locked member of the local Stage J data root."""

    file_id: str
    table: str
    role: str
    bytes: int
    sha256: str
    media_type: str

    def __post_init__(self) -> None:
        _text(self.file_id, "/file_id")
        _text(self.table, "/table", nonempty=False)
        _text(self.role, "/role")
        _integer(self.bytes, "/bytes", minimum=0)
        _sha256(self.sha256, "/sha256")
        _text(self.media_type, "/media_type")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "table": self.table,
            "role": self.role,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "media_type": self.media_type,
        }


@dataclass(frozen=True)
class InventoryTable(FrozenSpec):
    """Header / primary-key / row-count summary of one canonical table."""

    table: str
    columns: tuple[str, ...]
    row_count: int
    primary_key: tuple[str, ...]
    sha256: str

    def __post_init__(self) -> None:
        _text(self.table, "/table")
        object.__setattr__(self, "columns", tuple(self.columns))
        _integer(self.row_count, "/row_count", minimum=0)
        object.__setattr__(self, "primary_key", tuple(self.primary_key))
        _sha256(self.sha256, "/sha256")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "columns": list(self.columns),
            "row_count": self.row_count,
            "primary_key": list(self.primary_key),
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class StageJInventory(FrozenSpec):
    """Read-only, byte-pinned inventory of one user-authorized data root.

    ``root`` / ``lock_path`` are retained for the subsequent ``normalize`` read
    but are deliberately excluded from :meth:`to_dict`, so an inventory report
    never carries a local absolute path.
    """

    schema: str
    lock: LocalImportLock
    lock_digest: str
    root: str
    lock_path: str
    files: tuple[InventoryFile, ...]
    tables: tuple[InventoryTable, ...]
    missing_tables: tuple[str, ...]
    coverage: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.schema != INVENTORY_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", INVENTORY_SCHEMA, self.schema)
        if not isinstance(self.lock, LocalImportLock):
            _wrong("E-SCHEMA-001", "/lock", "a LocalImportLock", type(self.lock).__name__)
        _sha256(self.lock_digest, "/lock_digest")
        _text(self.root, "/root")
        _text(self.lock_path, "/lock_path")
        files = tuple(self.files)
        tables = tuple(self.tables)
        if not all(isinstance(item, InventoryFile) for item in files):
            _wrong("E-SCHEMA-001", "/files", "InventoryFile entries", files)
        if not all(isinstance(item, InventoryTable) for item in tables):
            _wrong("E-SCHEMA-001", "/tables", "InventoryTable entries", tables)
        object.__setattr__(self, "files", files)
        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "missing_tables", tuple(self.missing_tables))
        super().__post_init__()

    @property
    def complete(self) -> bool:
        return not self.missing_tables

    def table(self, name: str) -> InventoryTable | None:
        for item in self.tables:
            if item.table == name:
                return item
        return None

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "lock_id": self.lock.lock_id,
            "lock_digest": self.lock_digest,
            "complete": self.complete,
            "files": [item.to_dict() for item in self.files],
            "tables": [item.to_dict() for item in self.tables],
            "missing_tables": list(self.missing_tables),
            "coverage": _plain(self.coverage),
            "network_used": False,
            "disabled_gates": list(DISABLED_GATES),
        }


def _plain(value: Any) -> Any:
    return json.loads(canonical_json(value))


# ---------------------------------------------------------------------------
# Normalized canonical records


@dataclass(frozen=True)
class EventRecord(FrozenSpec):
    arm_id: str
    event_id: str
    event_time: float
    event_unit: str
    role: str
    sequence: int
    dose_value: float | None
    dose_unit: str | None
    vehicle: str | None
    target_id: str | None
    directive_operator: str | None
    directive_target_ref: str | None
    efficacy: float | None
    efficacy_status: str
    evidence_ref: str
    control_arm_id: str | None

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def primary_key(self) -> tuple[str, str]:
        return (self.arm_id, self.event_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "event_id": self.event_id,
            "event_time": self.event_time,
            "event_unit": self.event_unit,
            "role": self.role,
            "sequence": self.sequence,
            "dose_value": self.dose_value,
            "dose_unit": self.dose_unit,
            "vehicle": self.vehicle,
            "target_id": self.target_id,
            "directive_operator": self.directive_operator,
            "directive_target_ref": self.directive_target_ref,
            "efficacy": self.efficacy,
            "efficacy_status": self.efficacy_status,
            "evidence_ref": self.evidence_ref,
            "control_arm_id": self.control_arm_id,
        }


@dataclass(frozen=True)
class SampleRecord(FrozenSpec):
    sample_id: str
    context_id: str
    arm_id: str
    biological_unit_id: str
    split_block_id: str
    stimulus_time: float
    sampling_time: float
    processing_time: float
    time_unit: str
    culture_batch_id: str
    batch_id: str
    plex_id: str
    channel_id: str
    lysate_id: str
    technical_replicate_id: str

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "context_id": self.context_id,
            "arm_id": self.arm_id,
            "biological_unit_id": self.biological_unit_id,
            "split_block_id": self.split_block_id,
            "stimulus_time": self.stimulus_time,
            "sampling_time": self.sampling_time,
            "processing_time": self.processing_time,
            "time_unit": self.time_unit,
            "culture_batch_id": self.culture_batch_id,
            "batch_id": self.batch_id,
            "plex_id": self.plex_id,
            "channel_id": self.channel_id,
            "lysate_id": self.lysate_id,
            "technical_replicate_id": self.technical_replicate_id,
        }


@dataclass(frozen=True)
class AnalyteRecord(FrozenSpec):
    analyte_id: str
    entity_type: str
    target_id: str
    species_taxon_id: int
    uniprot_id: str | None
    isoform: str | None
    residue_sites: str | None
    peptide_sequence: str | None
    chebi_id: str | None
    compartment: str
    state_mapping: str
    observed_unit: str
    concentration_unit: str
    calibration_scope: str

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyte_id": self.analyte_id,
            "entity_type": self.entity_type,
            "target_id": self.target_id,
            "species_taxon_id": self.species_taxon_id,
            "uniprot_id": self.uniprot_id,
            "isoform": self.isoform,
            "residue_sites": self.residue_sites,
            "peptide_sequence": self.peptide_sequence,
            "chebi_id": self.chebi_id,
            "compartment": self.compartment,
            "state_mapping": self.state_mapping,
            "observed_unit": self.observed_unit,
            "concentration_unit": self.concentration_unit,
            "calibration_scope": self.calibration_scope,
        }


@dataclass(frozen=True)
class ReadingRecord(FrozenSpec):
    sample_id: str
    analyte_id: str
    technical_id: str
    value: float | None
    unit: str
    status: str
    reason: str | None
    calibration_id: str | None
    batch_id: str
    reference_group: str
    source_row: str

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def primary_key(self) -> tuple[str, str, str]:
        return (self.sample_id, self.analyte_id, self.technical_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "analyte_id": self.analyte_id,
            "technical_id": self.technical_id,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "reason": self.reason,
            "calibration_id": self.calibration_id,
            "batch_id": self.batch_id,
            "reference_group": self.reference_group,
            "source_row": self.source_row,
        }


@dataclass(frozen=True)
class CalibrationCurve(FrozenSpec):
    calibration_id: str
    analyte_id: str
    batch_id: str
    kind: str
    matrix: str
    standard_lot: str
    concentration_unit: str
    concentration_range: tuple[float, float]
    response_unit: str
    response_range: tuple[float, float]
    lod: float
    loq: float
    uncertainty: float
    censoring_model: str
    fit_status: str
    qc_replicates: int
    source_location: str

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "analyte_id": self.analyte_id,
            "batch_id": self.batch_id,
            "kind": self.kind,
            "matrix": self.matrix,
            "standard_lot": self.standard_lot,
            "concentration_unit": self.concentration_unit,
            "concentration_range": [self.concentration_range[0], self.concentration_range[1]],
            "response_unit": self.response_unit,
            "response_range": [self.response_range[0], self.response_range[1]],
            "lod": self.lod,
            "loq": self.loq,
            "uncertainty": self.uncertainty,
            "censoring_model": self.censoring_model,
            "fit_status": self.fit_status,
            "qc_replicates": self.qc_replicates,
            "source_location": self.source_location,
        }


@dataclass(frozen=True)
class CalibrationTransfer(FrozenSpec):
    transfer_id: str
    analyte_id: str
    batch_id: str
    anchor_batch_id: str
    anchor_calibration_id: str
    approval_file_id: str
    approval_ref: str
    scope: str

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transfer_id": self.transfer_id,
            "analyte_id": self.analyte_id,
            "batch_id": self.batch_id,
            "anchor_batch_id": self.anchor_batch_id,
            "anchor_calibration_id": self.anchor_calibration_id,
            "approval_file_id": self.approval_file_id,
            "approval_ref": self.approval_ref,
            "scope": self.scope,
        }


@dataclass(frozen=True)
class CalibrationDocument(FrozenSpec):
    schema: str
    curves: tuple[CalibrationCurve, ...]
    transfers: tuple[CalibrationTransfer, ...]

    def __post_init__(self) -> None:
        if self.schema != CALIBRATION_SCHEMA:
            _wrong("E-SCHEMA-001", "/calibration/schema", CALIBRATION_SCHEMA, self.schema)
        object.__setattr__(self, "curves", tuple(self.curves))
        object.__setattr__(self, "transfers", tuple(self.transfers))
        ids = tuple(item.calibration_id for item in self.curves)
        if len(set(ids)) != len(ids):
            _wrong("E-SCHEMA-001", "/calibration/curves", "unique calibration IDs", sorted(ids))
        transfer_ids = tuple(item.transfer_id for item in self.transfers)
        if len(set(transfer_ids)) != len(transfer_ids):
            _wrong("E-SCHEMA-001", "/calibration/transfers", "unique transfer IDs", sorted(transfer_ids))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def curve(self, calibration_id: str) -> CalibrationCurve | None:
        for item in self.curves:
            if item.calibration_id == calibration_id:
                return item
        return None

    def curves_for(self, analyte_id: str, batch_id: str) -> tuple[CalibrationCurve, ...]:
        return tuple(
            item
            for item in self.curves
            if item.analyte_id == analyte_id and item.batch_id == batch_id
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "curves": [item.to_dict() for item in self.curves],
            "transfers": [item.to_dict() for item in self.transfers],
        }


# ---------------------------------------------------------------------------
# Reviewed request / preregistration declarations


@dataclass(frozen=True)
class StageJReview(FrozenSpec):
    reviewer: str
    reviewed_at: str
    status: str = "reviewed"

    def __post_init__(self) -> None:
        _text(self.reviewer, "/reviewer")
        _iso_instant(self.reviewed_at, "/reviewed_at")
        _enum(self.status, "/status", frozenset({"reviewed", "pending"}))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "status": self.status,
        }


@dataclass(frozen=True, kw_only=True)
class StageJPreregistration(FrozenSpec):
    """Frozen preregistration extension bound by an independent sidecar SHA.

    The Stage I v1 preregistration remains the authoritative manifest field; these
    Stage J extension fields (panel, window, split plan, seeds, shared-reference
    disclosures) are bound by the sidecar content digest, not silently merged
    into the v1 manifest.
    """

    registered_at: str
    parameters: tuple[str, ...]
    candidates: tuple[str, ...]
    thresholds: Mapping[str, Any]
    hard_constraints: tuple[str, ...]
    train_blocks: tuple[str, ...]
    holdout_blocks: tuple[str, ...]
    panel_analytes: tuple[str, ...]
    window_start: float
    window_end: float
    window_unit: str
    review: StageJReview
    seeds: Mapping[str, int] = FrozenMap()
    shared_reference_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _iso_instant(self.registered_at, "/preregistration/registered_at")
        parameters = tuple(self.parameters)
        if not parameters or not all(isinstance(item, str) and item.strip() for item in parameters):
            _wrong("E-SCHEMA-001", "/preregistration/parameters", "non-empty parameter IDs", parameters)
        if len(set(parameters)) != len(parameters):
            _wrong("E-SCHEMA-001", "/preregistration/parameters", "unique parameter IDs", parameters)
        candidates = tuple(self.candidates)
        if not candidates or not all(isinstance(item, str) and item.strip() for item in candidates):
            _wrong("E-SCHEMA-001", "/preregistration/candidates", "non-empty candidate IDs", candidates)
        thresholds = _mapping(
            self.thresholds,
            "/preregistration/thresholds",
            frozenset({"alpha", "holdout_coverage_tolerance", "min_effect_nats"}),
        )
        clean_thresholds: dict[str, Any] = {}
        for name, value in thresholds.items():
            if isinstance(value, Mapping) or (
                isinstance(value, Sequence) and not isinstance(value, (str, bytes))
            ):
                _wrong("E-SCHEMA-001", f"/preregistration/thresholds/{name}", "a scalar", value)
            if isinstance(value, (bool, int, float)):
                number = float(value)
                if not math.isfinite(number):
                    _wrong("E-NUM-001", f"/preregistration/thresholds/{name}", "a finite scalar", value)
            clean_thresholds[str(name)] = value
        constraints = tuple(self.hard_constraints)
        if not constraints or not all(isinstance(item, str) and item.strip() for item in constraints):
            _wrong("E-SCHEMA-001", "/preregistration/hard_constraints", "non-empty constraint IDs", constraints)
        train_blocks = tuple(self.train_blocks)
        holdout_blocks = tuple(self.holdout_blocks)
        for name, blocks in (("train_blocks", train_blocks), ("holdout_blocks", holdout_blocks)):
            if not blocks or not all(isinstance(item, str) and item.strip() for item in blocks):
                _wrong("E-SCHEMA-001", f"/preregistration/{name}", "non-empty split-block IDs", blocks)
            if len(set(blocks)) != len(blocks):
                _wrong("E-SCHEMA-001", f"/preregistration/{name}", "unique split-block IDs", blocks)
        overlap = sorted(set(train_blocks) & set(holdout_blocks))
        if overlap:
            _wrong(
                "E-SCHEMA-001",
                "/preregistration/holdout_blocks",
                "disjoint train/holdout split blocks",
                overlap,
                remedy="A split block belongs to exactly one side; overlapping blocks leak.",
            )
        panel = tuple(self.panel_analytes)
        if not panel or not all(isinstance(item, str) and item.strip() for item in panel):
            _wrong("E-SCHEMA-001", "/preregistration/panel_analytes", "non-empty analyte IDs", panel)
        if len(set(panel)) != len(panel):
            _wrong("E-SCHEMA-001", "/preregistration/panel_analytes", "unique analyte IDs", panel)
        start = _number(self.window_start, "/preregistration/window_start")
        end = _number(self.window_end, "/preregistration/window_end")
        if not start < end:
            _wrong("E-SCHEMA-001", "/preregistration/window", "window_start < window_end", [start, end])
        unit = _unit(self.window_unit, "/preregistration/window_unit", "s")
        if not isinstance(self.review, StageJReview):
            _wrong("E-SCHEMA-001", "/preregistration/review", "a StageJReview", type(self.review).__name__)
        seeds = _mapping(
            self.seeds,
            "/preregistration/seeds",
            frozenset({"fit", "zero_model", "bootstrap", "eig"}),
        )
        clean_seeds: dict[str, int] = {}
        for name, value in seeds.items():
            clean_seeds[str(name)] = _integer(value, f"/preregistration/seeds/{name}", minimum=0)
        shared = tuple(self.shared_reference_groups)
        if not all(isinstance(item, str) and item.strip() for item in shared):
            _wrong("E-SCHEMA-001", "/preregistration/shared_reference_groups", "group IDs", shared)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "thresholds", FrozenMap(clean_thresholds))
        object.__setattr__(self, "hard_constraints", constraints)
        object.__setattr__(self, "train_blocks", train_blocks)
        object.__setattr__(self, "holdout_blocks", holdout_blocks)
        object.__setattr__(self, "panel_analytes", panel)
        object.__setattr__(self, "window_start", start)
        object.__setattr__(self, "window_end", end)
        object.__setattr__(self, "window_unit", unit)
        object.__setattr__(self, "seeds", FrozenMap(clean_seeds))
        object.__setattr__(self, "shared_reference_groups", shared)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "registered_at": self.registered_at,
            "parameters": list(self.parameters),
            "candidates": list(self.candidates),
            "thresholds": _plain(self.thresholds),
            "hard_constraints": list(self.hard_constraints),
            "train_blocks": list(self.train_blocks),
            "holdout_blocks": list(self.holdout_blocks),
            "panel_analytes": list(self.panel_analytes),
            "window": {
                "start": self.window_start,
                "end": self.window_end,
                "unit": self.window_unit,
            },
            "seeds": _plain(self.seeds),
            "shared_reference_groups": list(self.shared_reference_groups),
            "review": self.review.to_dict(),
        }


@dataclass(frozen=True, kw_only=True)
class StageJEvidenceRecord(FrozenSpec):
    record_id: str
    source_class: str

    def __post_init__(self) -> None:
        _text(self.record_id, "/record_id")
        _text(self.source_class, "/source_class")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {"record_id": self.record_id, "source_class": self.source_class}


@dataclass(frozen=True, kw_only=True)
class StageJEvidenceDeclaration(FrozenSpec):
    structure: tuple[StageJEvidenceRecord, ...] = ()
    kinetics: tuple[StageJEvidenceRecord, ...] = ()
    assay: tuple[StageJEvidenceRecord, ...] = ()
    overlay: Mapping[str, str] = FrozenMap()

    def __post_init__(self) -> None:
        for name in ("structure", "kinetics", "assay"):
            records = tuple(getattr(self, name))
            if not all(isinstance(item, StageJEvidenceRecord) for item in records):
                _wrong("E-SCHEMA-001", f"/evidence/{name}", "StageJEvidenceRecord entries", records)
            object.__setattr__(self, name, records)
        overlay = _mapping(self.overlay, "/evidence/overlay", frozenset(self.overlay))
        clean: dict[str, str] = {}
        for key, value in overlay.items():
            _text(key, f"/evidence/overlay/{key}")
            clean[str(key)] = _enum(
                value,
                f"/evidence/overlay/{key}",
                frozenset({"known", "fitted", "fixed_assumption", "external_measurement"}),
            )
        object.__setattr__(self, "overlay", FrozenMap(clean))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "structure": [item.to_dict() for item in self.structure],
            "kinetics": [item.to_dict() for item in self.kinetics],
            "assay": [item.to_dict() for item in self.assay],
            "overlay": _plain(self.overlay),
        }


@dataclass(frozen=True, kw_only=True)
class StageJLicense(FrozenSpec):
    id: str
    url: str
    redistribution: str
    terms_status: str

    def __post_init__(self) -> None:
        _text(self.id, "/license/id")
        _text(self.url, "/license/url")
        if not self.url.startswith("https://"):
            _wrong("E-SCHEMA-001", "/license/url", "an https license URI", self.url)
        _enum(self.redistribution, "/license/redistribution", LICENSE_REDISTRIBUTION)
        _enum(self.terms_status, "/license/terms_status", LICENSE_TERMS_STATUSES)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "url": self.url,
            "redistribution": self.redistribution,
            "terms_status": self.terms_status,
        }


@dataclass(frozen=True, kw_only=True)
class ReviewedRequest(FrozenSpec):
    """One reviewed Stage J real-data request used to materialize a G4 manifest."""

    request_id: str
    question: str
    claims: tuple[str, ...]
    parameters: tuple[str, ...]
    dataset_id: str
    accession: str
    version: str
    reviewer: str
    license: StageJLicense
    distribution: str
    preregistration: StageJPreregistration
    evidence: StageJEvidenceDeclaration

    def __post_init__(self) -> None:
        _text(self.request_id, "/request_id")
        _text(self.question, "/question")
        claims = tuple(self.claims)
        if not claims or not all(isinstance(item, str) and item.strip() for item in claims):
            _wrong("E-SCHEMA-001", "/claims", "non-empty claim IDs", claims)
        parameters = tuple(self.parameters)
        if not parameters or len(set(parameters)) != len(parameters):
            _wrong("E-SCHEMA-001", "/parameters", "unique non-empty parameter IDs", parameters)
        if not all(isinstance(item, str) and item.strip() for item in parameters):
            _wrong("E-SCHEMA-001", "/parameters", "unique non-empty parameter IDs", parameters)
        _text(self.dataset_id, "/dataset_id")
        _text(self.accession, "/accession")
        _text(self.version, "/version")
        _text(self.reviewer, "/reviewer")
        if not isinstance(self.license, StageJLicense):
            _wrong("E-SCHEMA-001", "/license", "a StageJLicense", type(self.license).__name__)
        _enum(self.distribution, "/distribution", FILE_DISTRIBUTIONS)
        if not isinstance(self.preregistration, StageJPreregistration):
            _wrong(
                "E-SCHEMA-001",
                "/preregistration",
                "a StageJPreregistration",
                type(self.preregistration).__name__,
            )
        if not isinstance(self.evidence, StageJEvidenceDeclaration):
            _wrong(
                "E-SCHEMA-001",
                "/evidence",
                "a StageJEvidenceDeclaration",
                type(self.evidence).__name__,
            )
        if tuple(self.preregistration.parameters) != parameters:
            _wrong(
                "E-SCHEMA-001",
                "/preregistration/parameters",
                "the request parameters",
                list(self.preregistration.parameters),
                remedy="The preregistered parameter set must equal the request parameters.",
            )
        object.__setattr__(self, "claims", claims)
        object.__setattr__(self, "parameters", parameters)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "claims": list(self.claims),
            "parameters": list(self.parameters),
            "dataset_id": self.dataset_id,
            "accession": self.accession,
            "version": self.version,
            "reviewer": self.reviewer,
            "license": self.license.to_dict(),
            "distribution": self.distribution,
            "preregistration": self.preregistration.to_dict(),
            "evidence": self.evidence.to_dict(),
        }

    def to_stage_i_request(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "claims": list(self.claims),
            "parameters": list(self.parameters),
        }


# ---------------------------------------------------------------------------
# Normalized bundle


@dataclass(frozen=True)
class NormalizedBundle(FrozenSpec):
    """Strict, content-addressed normalization of the six canonical tables.

    ``root`` / ``lock_path`` / ``table_files`` are read-only verification
    handles.  They are excluded from :meth:`to_dict` and from
    :attr:`bundle_digest`, so the same bytes normalize to the same digest after
    relocation and no report leaks a local absolute path.
    """

    schema: str
    version: str
    lock: LocalImportLock
    root: str
    lock_path: str
    context: Mapping[str, Any]
    events: tuple[EventRecord, ...]
    samples: tuple[SampleRecord, ...]
    analytes: tuple[AnalyteRecord, ...]
    readings: tuple[ReadingRecord, ...]
    calibration: CalibrationDocument
    table_files: Mapping[str, Any]
    coverage: Mapping[str, Any]
    bundle_digest: str

    def __post_init__(self) -> None:
        if self.schema != BUNDLE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", BUNDLE_SCHEMA, self.schema)
        if self.version != BUNDLE_VERSION:
            _wrong("E-SCHEMA-001", "/version", BUNDLE_VERSION, self.version)
        if not isinstance(self.lock, LocalImportLock):
            _wrong("E-SCHEMA-001", "/lock", "a LocalImportLock", type(self.lock).__name__)
        _text(self.root, "/root")
        _text(self.lock_path, "/lock_path")
        object.__setattr__(self, "context", self.context if isinstance(self.context, FrozenMap) else FrozenMap(self.context))
        for name, expected in (
            ("events", EventRecord),
            ("samples", SampleRecord),
            ("analytes", AnalyteRecord),
            ("readings", ReadingRecord),
        ):
            values = tuple(getattr(self, name))
            if not all(isinstance(item, expected) for item in values):
                _wrong("E-SCHEMA-001", f"/{name}", f"{expected.__name__} entries", values)
            object.__setattr__(self, name, values)
        if not isinstance(self.calibration, CalibrationDocument):
            _wrong(
                "E-SCHEMA-001",
                "/calibration",
                "a CalibrationDocument",
                type(self.calibration).__name__,
            )
        object.__setattr__(self, "table_files", FrozenMap(self.table_files))
        object.__setattr__(self, "coverage", FrozenMap(self.coverage))
        _sha256(self.bundle_digest, "/bundle_digest")
        super().__post_init__()

    @property
    def digest(self) -> str:
        return self.bundle_digest

    @property
    def context_id(self) -> str:
        return str(self.context["context_id"])

    @property
    def time_unit(self) -> str:
        return str(self.context["time_unit"])

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(sorted({item.arm_id for item in self.events}))

    @property
    def batches(self) -> tuple[str, ...]:
        return tuple(sorted({item.batch_id for item in self.samples}))

    @property
    def time_grid(self) -> tuple[float, ...]:
        return tuple(sorted({item.sampling_time for item in self.samples}))

    def sample(self, sample_id: str) -> SampleRecord | None:
        for item in self.samples:
            if item.sample_id == sample_id:
                return item
        return None

    def analyte(self, analyte_id: str) -> AnalyteRecord | None:
        for item in self.analytes:
            if item.analyte_id == analyte_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "lock_id": self.lock.lock_id,
            "lock_digest": self.lock.digest,
            "context": _plain(self.context),
            "events": [item.to_dict() for item in self.events],
            "samples": [item.to_dict() for item in self.samples],
            "analytes": [item.to_dict() for item in self.analytes],
            "readings": [item.to_dict() for item in self.readings],
            "calibration": self.calibration.to_dict(),
            "tables": {
                str(name): _plain(entry["sha256"])
                for name, entry in sorted(self.table_files.items())
            },
            "coverage": _plain(self.coverage),
            "bundle_digest": self.bundle_digest,
            "network_used": False,
            "disabled_gates": list(DISABLED_GATES),
        }


# ---------------------------------------------------------------------------
# Adapter


class StageJAdapter:
    """Read-only Stage J local data adapter (design §2.1)."""

    # -- inventory ---------------------------------------------------------

    @classmethod
    def inspect(cls, root: str | Path, lock: str | Path) -> StageJInventory:
        """Read-only byte/header/primary-key inventory of one local root."""

        root_path = Path(root)
        lock_path = Path(lock)
        if not root_path.is_dir():
            _wrong(
                "E-REF-001",
                "/root",
                "an existing user-authorized local data directory",
                str(root_path),
                remedy="import-local validates an already obtained local dataset; it never fetches.",
            )
        lock_document = load_local_import_lock(lock_path)
        # Reuses the J-1 controlled-import check: exact bytes, SHA-256, path
        # escape, symlink escape, missing/tampered members and undeclared files.
        validate_local_import(root_path, lock_path)

        files: list[InventoryFile] = []
        tables: list[InventoryTable] = []
        missing: list[str] = []
        by_table: dict[str, tuple[Any, Path]] = {}
        for entry in lock_document.files:
            name = PurePosixPath(entry.path).name
            table = next(
                (table for table, file_name in TABLE_FILES.items() if file_name == name), ""
            )
            media_type = (
                "text/tab-separated-values" if name.endswith(".tsv") else "application/json"
            )
            files.append(
                InventoryFile(
                    file_id=entry.file_id,
                    table=table,
                    role=entry.role,
                    bytes=entry.bytes,
                    sha256=entry.sha256,
                    media_type=media_type,
                )
            )
            if table:
                if table in by_table:
                    _wrong(
                        "E-REF-001",
                        f"/files/{entry.file_id}",
                        f"exactly one {TABLE_FILES[table]} table",
                        [by_table[table][0].file_id, entry.file_id],
                        remedy="Two locked files cannot claim the same canonical table.",
                    )
                by_table[table] = (entry, root_path / entry.path)

        for table in TABLE_ORDER:
            if table not in by_table:
                missing.append(table)
                continue
            entry, path = by_table[table]
            if table == "context" or table == "calibration":
                document = _read_json_document(path, f"/{table}")
                if not isinstance(document, Mapping):
                    _wrong("E-SCHEMA-001", f"/{table}", "a JSON object document", type(document).__name__)
                if table == "context":
                    columns = tuple(document)
                else:
                    columns = ("schema", "curves", "transfers")
                row_count = 1
            else:
                header, rows = _read_tsv(path, table)
                columns = header
                row_count = len(rows)
                primary = PRIMARY_KEYS[table]
                positions = {name: header.index(name) for name in primary if name in header}
                if len(positions) != len(primary):
                    _wrong(
                        "E-SCHEMA-001",
                        f"/{table}",
                        f"the stable primary key columns {list(primary)}",
                        list(header),
                        remedy="A canonical table must carry its declared primary key.",
                    )
                seen: set[tuple[str, ...]] = set()
                for index, row in enumerate(rows, start=2):
                    key = tuple(row[positions[name]] for name in primary)
                    if key in seen:
                        _wrong(
                            "E-SCHEMA-001",
                            f"/{table}/row/{index}",
                            f"unique primary key {list(primary)}",
                            list(key),
                            remedy="Duplicate primary keys are rejected, never silently merged.",
                        )
                    seen.add(key)
            tables.append(
                InventoryTable(
                    table=table,
                    columns=columns,
                    row_count=row_count,
                    primary_key=PRIMARY_KEYS.get(table, ()),
                    sha256=entry.sha256,
                )
            )

        coverage = cls._inventory_coverage(by_table)
        return StageJInventory(
            schema=INVENTORY_SCHEMA,
            lock=lock_document,
            lock_digest=lock_document.digest,
            root=str(root_path.resolve()),
            lock_path=str(lock_path.resolve()),
            files=tuple(sorted(files, key=lambda item: item.file_id)),
            tables=tuple(tables),
            missing_tables=tuple(missing),
            coverage=coverage,
        )

    @staticmethod
    def _inventory_coverage(by_table: Mapping[str, tuple[Any, Path]]) -> Mapping[str, Any]:
        coverage: dict[str, Any] = {
            "tables_present": sorted(by_table),
            "table_count": len(by_table),
        }
        samples = by_table.get("samples")
        readings = by_table.get("readings")
        if samples is not None:
            header, rows = _read_tsv(samples[1], "samples")
            if "arm_id" in header and "sampling_time" in header:
                arm_index = header.index("arm_id")
                time_index = header.index("sampling_time")
                arms: dict[str, int] = {}
                times: set[str] = set()
                for row in rows:
                    arms[row[arm_index]] = arms.get(row[arm_index], 0) + 1
                    times.add(row[time_index])
                coverage["samples"] = len(rows)
                coverage["samples_per_arm"] = dict(sorted(arms.items()))
                coverage["distinct_sampling_times"] = sorted(times)
        if readings is not None:
            header, rows = _read_tsv(readings[1], "readings")
            if "status" in header:
                status_index = header.index("status")
                counts: dict[str, int] = {}
                for row in rows:
                    counts[row[status_index]] = counts.get(row[status_index], 0) + 1
                coverage["readings"] = len(rows)
                coverage["reading_status_counts"] = dict(sorted(counts.items()))
        return FrozenMap(coverage)

    # -- normalization -----------------------------------------------------

    @classmethod
    def normalize(
        cls,
        inventory: StageJInventory,
        mapping: Mapping[str, Mapping[str, str]] | None = None,
    ) -> NormalizedBundle:
        """Strictly normalize one inventory; never imputes, filters or drops rows."""

        if not isinstance(inventory, StageJInventory):
            _wrong("E-SCHEMA-001", "/inventory", "a StageJInventory", type(inventory).__name__)
        if inventory.missing_tables:
            _wrong(
                "E-REF-001",
                "/tables",
                "all six canonical Stage J tables",
                {"missing": list(inventory.missing_tables)},
                remedy="Normalization requires the complete canonical table set; missing evidence is reported by inspect.",
            )
        root = Path(inventory.root)
        lock_path = Path(inventory.lock_path)
        lock_document = inventory.lock
        # Re-verify locked bytes against the inventory: a stale inventory or a
        # post-inspection byte change is rejected instead of being normalized.
        validate_local_import(root, lock_path)

        table_paths: dict[str, tuple[str, Path, Any]] = {}
        for entry in lock_document.files:
            name = PurePosixPath(entry.path).name
            for table, file_name in TABLE_FILES.items():
                if name == file_name:
                    table_paths[table] = (entry.path, root / entry.path, entry)
        table_files: dict[str, Any] = {}
        raw: dict[str, Any] = {}
        for table in TABLE_ORDER:
            if table not in table_paths:
                _wrong("E-REF-001", f"/{table}", "a locked canonical table", "missing")
            relative, path, entry = table_paths[table]
            raw_bytes = path.read_bytes()
            digest = sha256_bytes(raw_bytes)
            if len(raw_bytes) != entry.bytes or digest != entry.sha256:
                _wrong(
                    "E-REF-001",
                    f"/{table}",
                    f"the locked {entry.bytes} B / {entry.sha256}",
                    {"bytes": len(raw_bytes), "sha256": digest},
                    remedy="A stale inventory or tampered byte stream is rejected before normalization.",
                )
            table_files[table] = {
                "path": relative,
                "sha256": digest,
                "bytes": len(raw_bytes),
            }
            if table in ("context", "calibration"):
                raw[table] = _read_json_document(path, f"/{table}")
            else:
                raw[table] = _read_tsv(path, table)

        context = cls._normalize_context(raw["context"])
        events = cls._normalize_events(raw["events"], context, mapping)
        samples = cls._normalize_samples(raw["samples"], context, events, mapping)
        analytes = cls._normalize_analytes(raw["analytes"], context, mapping)
        calibration = cls._normalize_calibration(
            raw["calibration"], context, analytes, lock_document
        )
        readings = cls._normalize_readings(
            raw["readings"], context, samples, analytes, calibration, mapping
        )
        coverage = cls._bundle_coverage(context, events, samples, analytes, readings)
        payload = {
            "schema": BUNDLE_SCHEMA,
            "version": BUNDLE_VERSION,
            "lock_id": lock_document.lock_id,
            "lock_digest": lock_document.digest,
            "context": context,
            "events": [item.to_dict() for item in events],
            "samples": [item.to_dict() for item in samples],
            "analytes": [item.to_dict() for item in analytes],
            "readings": [item.to_dict() for item in readings],
            "calibration": calibration.to_dict(),
            "tables": {name: table_files[name]["sha256"] for name in TABLE_ORDER},
            "coverage": coverage,
        }
        return NormalizedBundle(
            schema=BUNDLE_SCHEMA,
            version=BUNDLE_VERSION,
            lock=lock_document,
            root=str(root.resolve()),
            lock_path=str(lock_path.resolve()),
            context=context,
            events=events,
            samples=samples,
            analytes=analytes,
            readings=readings,
            calibration=calibration,
            table_files=table_files,
            coverage=coverage,
            bundle_digest=stable_digest(payload),
        )

    # -- table validators --------------------------------------------------

    @staticmethod
    def _normalize_context(value: Any) -> Mapping[str, Any]:
        keys = frozenset(
            {
                "schema",
                "context_id",
                "taxon_id",
                "cellosaurus_id",
                "cell_line",
                "cell_source",
                "culture_conditions",
                "starvation_conditions",
                "time_origin",
                "time_unit",
                "batch_ids",
                "inclusion_rules",
                "evidence_summary",
                "reviewer",
            }
        )
        document = _mapping(value, "/context", keys)
        if document["schema"] != CONTEXT_SCHEMA:
            _wrong("E-SCHEMA-001", "/context/schema", CONTEXT_SCHEMA, document["schema"])
        _text(document["context_id"], "/context/context_id")
        taxon = _integer(document["taxon_id"], "/context/taxon_id", minimum=1)
        cellosaurus = _text(document["cellosaurus_id"], "/context/cellosaurus_id")
        if not _CELLOSAURUS.fullmatch(cellosaurus):
            _wrong("E-SCHEMA-001", "/context/cellosaurus_id", "a Cellosaurus CVCL ID", cellosaurus)
        for name in (
            "cell_line",
            "cell_source",
            "culture_conditions",
            "starvation_conditions",
            "time_origin",
            "evidence_summary",
            "reviewer",
        ):
            _text(document[name], f"/context/{name}")
        time_unit = _unit(document["time_unit"], "/context/time_unit", "s")
        batch_ids = tuple(document["batch_ids"])
        if not batch_ids or not all(isinstance(item, str) and item.strip() for item in batch_ids):
            _wrong("E-SCHEMA-001", "/context/batch_ids", "non-empty batch IDs", batch_ids)
        if len(set(batch_ids)) != len(batch_ids):
            _wrong("E-SCHEMA-001", "/context/batch_ids", "unique batch IDs", batch_ids)
        rules = tuple(document["inclusion_rules"])
        if not rules or not all(isinstance(item, str) and item.strip() for item in rules):
            _wrong("E-SCHEMA-001", "/context/inclusion_rules", "non-empty rule IDs", rules)
        clean = {
            "schema": CONTEXT_SCHEMA,
            "context_id": str(document["context_id"]),
            "taxon_id": taxon,
            "cellosaurus_id": cellosaurus,
            "cell_line": str(document["cell_line"]),
            "cell_source": str(document["cell_source"]),
            "culture_conditions": str(document["culture_conditions"]),
            "starvation_conditions": str(document["starvation_conditions"]),
            "time_origin": str(document["time_origin"]),
            "time_unit": time_unit,
            "batch_ids": list(batch_ids),
            "inclusion_rules": list(rules),
            "evidence_summary": str(document["evidence_summary"]),
            "reviewer": str(document["reviewer"]),
            "time_unit_contract": "physical",
        }
        return FrozenMap(clean)

    @staticmethod
    def _normalize_events(
        value: Any,
        context: Mapping[str, Any],
        mapping: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[EventRecord, ...]:
        header, rows = value
        positions = _resolve_columns("events", header, mapping)
        records: list[EventRecord] = []
        seen: set[tuple[str, str]] = set()
        for index, row in enumerate(rows, start=2):
            raw = _row_values("events", positions, row)
            path = f"/events/row/{index}"
            arm_id = _text(raw["arm_id"], f"{path}/arm_id")
            event_id = _text(raw["event_id"], f"{path}/event_id")
            key = (arm_id, event_id)
            if key in seen:
                _wrong("E-SCHEMA-001", path, "a unique (arm_id, event_id) key", list(key))
            seen.add(key)
            event_time = _number(_try_float(raw["event_time"], f"{path}/event_time"), f"{path}/event_time")
            if event_time < 0.0:
                _wrong("E-SCHEMA-001", f"{path}/event_time", "a non-negative physical time", event_time)
            event_unit = _unit(raw["event_unit"], f"{path}/event_unit", "s")
            if not compatible(parse_unit(event_unit), context["time_unit"]):
                _wrong(
                    "E-UNIT-001",
                    f"{path}/event_unit",
                    f"the context time unit {context['time_unit']!r}",
                    event_unit,
                )
            role = _enum(raw["role"], f"{path}/role", EVENT_ROLES)
            sequence = _parse_integer(raw["sequence"], f"{path}/sequence", minimum=0)
            dose_value = _optional_float(raw["dose_value"], f"{path}/dose_value")
            dose_unit = _optional_text(raw["dose_unit"], f"{path}/dose_unit")
            vehicle = _optional_text(raw["vehicle"], f"{path}/vehicle")
            target_id = _optional_text(raw["target_id"], f"{path}/target_id")
            operator = _optional_text(raw["directive_operator"], f"{path}/directive_operator")
            target_ref = _optional_text(raw["directive_target_ref"], f"{path}/directive_target_ref")
            efficacy = _optional_float(raw["efficacy"], f"{path}/efficacy")
            efficacy_status = _enum(raw["efficacy_status"], f"{path}/efficacy_status", EFFICIENCY_STATUSES)
            evidence_ref = _text(raw["evidence_ref"], f"{path}/evidence_ref")
            control_arm_id = _optional_text(raw["control_arm_id"], f"{path}/control_arm_id")
            if role == "vehicle":
                if target_id is not None or dose_value is not None or control_arm_id is not None:
                    _wrong(
                        "E-SCHEMA-001",
                        path,
                        "a vehicle event without target/dose/control",
                        {"target_id": target_id, "dose_value": dose_value, "control": control_arm_id},
                    )
            else:
                if target_id is None:
                    _wrong("E-SCHEMA-001", f"{path}/target_id", "a mapped target", None)
                if not operator or not target_ref:
                    _wrong(
                        "E-SCHEMA-001",
                        path,
                        "a directive operator and target reference",
                        {"operator": operator, "target_ref": target_ref},
                        remedy="An arm without an executable directive cannot be admitted.",
                    )
                if dose_value is None:
                    _wrong("E-SCHEMA-001", f"{path}/dose_value", "a recorded dose", None)
                if dose_value < 0.0:
                    _wrong("E-SCHEMA-001", f"{path}/dose_value", "a non-negative dose", dose_value)
                if dose_unit is None:
                    _wrong("E-SCHEMA-001", f"{path}/dose_unit", "a dose unit", None)
                _unit(dose_unit, f"{path}/dose_unit")
                if not vehicle:
                    _wrong("E-SCHEMA-001", f"{path}/vehicle", "the vehicle/control medium", None)
                if control_arm_id is None:
                    _wrong("E-SCHEMA-001", f"{path}/control_arm_id", "a matched control arm", None)
            if efficacy_status != "unknown" and efficacy is None:
                _wrong("E-SCHEMA-001", f"{path}/efficacy", "an efficiency value", None)
            if efficacy_status == "unknown" and efficacy is not None:
                _wrong("E-SCHEMA-001", f"{path}/efficacy", "no value when efficiency is unknown", efficacy)
            records.append(
                EventRecord(
                    arm_id=arm_id,
                    event_id=event_id,
                    event_time=event_time,
                    event_unit=event_unit,
                    role=role,
                    sequence=sequence,
                    dose_value=dose_value,
                    dose_unit=dose_unit,
                    vehicle=vehicle,
                    target_id=target_id,
                    directive_operator=operator,
                    directive_target_ref=target_ref,
                    efficacy=efficacy,
                    efficacy_status=efficacy_status,
                    evidence_ref=evidence_ref,
                    control_arm_id=control_arm_id,
                )
            )
        if not records:
            _wrong("E-SCHEMA-001", "/events", "at least one event", 0)
        arms = {item.arm_id for item in records}
        vehicles = {item.arm_id for item in records if item.role == "vehicle"}
        treatments = {item.arm_id for item in records if item.role != "vehicle"}
        if not vehicles:
            _wrong("E-SCHEMA-001", "/events", "at least one vehicle arm", sorted(arms))
        if not treatments:
            _wrong("E-SCHEMA-001", "/events", "at least one treatment arm", sorted(arms))
        for item in records:
            if item.control_arm_id is not None and item.control_arm_id not in vehicles:
                _wrong(
                    "E-SCHEMA-001",
                    f"/events/{item.arm_id}/{item.event_id}/control_arm_id",
                    f"a declared vehicle arm {sorted(vehicles)}",
                    item.control_arm_id,
                    remedy="The matched control must be a declared vehicle arm.",
                )
            if item.control_arm_id == item.arm_id:
                _wrong("E-SCHEMA-001", "/events", "a distinct control arm", item.arm_id)
        per_arm_sequence: dict[str, set[int]] = {}
        for item in records:
            sequences = per_arm_sequence.setdefault(item.arm_id, set())
            if item.sequence in sequences:
                _wrong(
                    "E-SCHEMA-001",
                    "/events",
                    "unique event sequence numbers within an arm",
                    [item.arm_id, item.sequence],
                )
            sequences.add(item.sequence)
        return tuple(sorted(records, key=lambda item: (item.arm_id, item.sequence, item.event_id)))

    @staticmethod
    def _normalize_samples(
        value: Any,
        context: Mapping[str, Any],
        events: tuple[EventRecord, ...],
        mapping: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[SampleRecord, ...]:
        header, rows = value
        positions = _resolve_columns("samples", header, mapping)
        arms = {item.arm_id for item in events}
        records: list[SampleRecord] = []
        seen: set[str] = set()
        for index, row in enumerate(rows, start=2):
            raw = _row_values("samples", positions, row)
            path = f"/samples/row/{index}"
            sample_id = _text(raw["sample_id"], f"{path}/sample_id")
            if sample_id in seen:
                _wrong("E-SCHEMA-001", path, "a unique sample_id", sample_id)
            seen.add(sample_id)
            context_id = _text(raw["context_id"], f"{path}/context_id")
            if context_id != context["context_id"]:
                _wrong(
                    "E-CONTEXT-001",
                    f"{path}/context_id",
                    f"the reviewed context {context['context_id']!r}",
                    context_id,
                    remedy="Cross-context stitching is refused, not merged.",
                )
            arm_id = _text(raw["arm_id"], f"{path}/arm_id")
            if arm_id not in arms:
                _wrong("E-REF-001", f"{path}/arm_id", f"a declared arm {sorted(arms)}", arm_id)
            biological_unit = _text(raw["biological_unit_id"], f"{path}/biological_unit_id")
            split_block = _text(raw["split_block_id"], f"{path}/split_block_id")
            stimulus = _number(_try_float(raw["stimulus_time"], f"{path}/stimulus_time"), f"{path}/stimulus_time")
            sampling = _number(_try_float(raw["sampling_time"], f"{path}/sampling_time"), f"{path}/sampling_time")
            processing = _number(_try_float(raw["processing_time"], f"{path}/processing_time"), f"{path}/processing_time")
            for name, number in (
                ("stimulus_time", stimulus),
                ("sampling_time", sampling),
                ("processing_time", processing),
            ):
                if number < 0.0:
                    _wrong("E-TIME-001", f"{path}/{name}", "a non-negative physical time", number)
            if stimulus > sampling:
                _wrong(
                    "E-TIME-001",
                    f"{path}/sampling_time",
                    "sampling at or after the stimulus",
                    {"stimulus_time": stimulus, "sampling_time": sampling},
                    remedy="The sample clock keeps stimulus/sampling/processing roles separate.",
                )
            if processing < sampling:
                _wrong(
                    "E-TIME-001",
                    f"{path}/processing_time",
                    "processing at or after sampling",
                    {"sampling_time": sampling, "processing_time": processing},
                )
            time_unit = _unit(raw["time_unit"], f"{path}/time_unit", "s")
            if not compatible(parse_unit(time_unit), context["time_unit"]):
                _wrong(
                    "E-UNIT-001",
                    f"{path}/time_unit",
                    f"the context time unit {context['time_unit']!r}",
                    time_unit,
                )
            culture_batch = _text(raw["culture_batch_id"], f"{path}/culture_batch_id")
            batch_id = _text(raw["batch_id"], f"{path}/batch_id")
            if batch_id not in context["batch_ids"]:
                _wrong(
                    "E-REF-001",
                    f"{path}/batch_id",
                    f"a declared acquisition batch {list(context['batch_ids'])}",
                    batch_id,
                )
            plex = _text(raw["plex_id"], f"{path}/plex_id")
            channel = _text(raw["channel_id"], f"{path}/channel_id")
            lysate = _text(raw["lysate_id"], f"{path}/lysate_id")
            technical = _text(raw["technical_replicate_id"], f"{path}/technical_replicate_id")
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    context_id=context_id,
                    arm_id=arm_id,
                    biological_unit_id=biological_unit,
                    split_block_id=split_block,
                    stimulus_time=stimulus,
                    sampling_time=sampling,
                    processing_time=processing,
                    time_unit=time_unit,
                    culture_batch_id=culture_batch,
                    batch_id=batch_id,
                    plex_id=plex,
                    channel_id=channel,
                    lysate_id=lysate,
                    technical_replicate_id=technical,
                )
            )
        if not records:
            _wrong("E-SCHEMA-001", "/samples", "at least one sample", 0)
        technical_ids = [item.technical_replicate_id for item in records]
        if len(set(technical_ids)) != len(technical_ids):
            _wrong(
                "E-SCHEMA-001",
                "/samples",
                "globally unique technical replicate IDs",
                sorted({item for item in technical_ids if technical_ids.count(item) > 1}),
            )
        return tuple(sorted(records, key=lambda item: item.sample_id))

    @staticmethod
    def _normalize_analytes(
        value: Any,
        context: Mapping[str, Any],
        mapping: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[AnalyteRecord, ...]:
        header, rows = value
        positions = _resolve_columns("analytes", header, mapping)
        records: list[AnalyteRecord] = []
        seen: set[str] = set()
        for index, row in enumerate(rows, start=2):
            raw = _row_values("analytes", positions, row)
            path = f"/analytes/row/{index}"
            analyte_id = _text(raw["analyte_id"], f"{path}/analyte_id")
            if analyte_id in seen:
                _wrong("E-SCHEMA-001", path, "a unique analyte_id", analyte_id)
            seen.add(analyte_id)
            entity_type = _enum(raw["entity_type"], f"{path}/entity_type", ENTITY_TYPES)
            target_id = _text(raw["target_id"], f"{path}/target_id")
            taxon = _parse_integer(
                raw["species_taxon_id"], f"{path}/species_taxon_id", minimum=1
            )
            if taxon != int(context["taxon_id"]):
                _wrong(
                    "E-CONTEXT-001",
                    f"{path}/species_taxon_id",
                    f"the reviewed taxon {context['taxon_id']}",
                    taxon,
                    remedy="A single bundle declares one taxon; cross-taxon stitching is refused.",
                )
            uniprot = _optional_text(raw["uniprot_id"], f"{path}/uniprot_id")
            isoform = _optional_text(raw["isoform"], f"{path}/isoform")
            residues = _optional_text(raw["residue_sites"], f"{path}/residue_sites")
            peptide = _optional_text(raw["peptide_sequence"], f"{path}/peptide_sequence")
            chebi = _optional_text(raw["chebi_id"], f"{path}/chebi_id")
            compartment = _text(raw["compartment"], f"{path}/compartment")
            state_mapping = _text(raw["state_mapping"], f"{path}/state_mapping")
            observed_unit = _unit(raw["observed_unit"], f"{path}/observed_unit")
            concentration_unit = _unit(raw["concentration_unit"], f"{path}/concentration_unit")
            calibration_scope = _text(raw["calibration_scope"], f"{path}/calibration_scope")
            if entity_type in ("protein", "phosphoprotein"):
                if uniprot is None or not _UNIPROT.fullmatch(uniprot):
                    _wrong("E-SCHEMA-001", f"{path}/uniprot_id", "a UniProt accession", uniprot)
                if entity_type == "phosphoprotein" and residues is None:
                    _wrong(
                        "E-SCHEMA-001",
                        f"{path}/residue_sites",
                        "an explicit residue/combination mapping",
                        None,
                        remedy="A phospho reading must name its exact site mapping.",
                    )
            else:
                if chebi is None or not _CHEBI.fullmatch(chebi):
                    _wrong("E-SCHEMA-001", f"{path}/chebi_id", "a ChEBI identifier", chebi)
            records.append(
                AnalyteRecord(
                    analyte_id=analyte_id,
                    entity_type=entity_type,
                    target_id=target_id,
                    species_taxon_id=taxon,
                    uniprot_id=uniprot,
                    isoform=isoform,
                    residue_sites=residues,
                    peptide_sequence=peptide,
                    chebi_id=chebi,
                    compartment=compartment,
                    state_mapping=state_mapping,
                    observed_unit=observed_unit,
                    concentration_unit=concentration_unit,
                    calibration_scope=calibration_scope,
                )
            )
        if not records:
            _wrong("E-SCHEMA-001", "/analytes", "at least one analyte", 0)
        targets = [item.target_id for item in records]
        if len(set(targets)) != len(targets):
            _wrong(
                "E-SCHEMA-001",
                "/analytes",
                "a unique target mapping per analyte",
                sorted({item for item in targets if targets.count(item) > 1}),
            )
        return tuple(sorted(records, key=lambda item: item.analyte_id))

    @staticmethod
    def _normalize_calibration(
        value: Any,
        context: Mapping[str, Any],
        analytes: tuple[AnalyteRecord, ...],
        lock: LocalImportLock,
    ) -> CalibrationDocument:
        document = _mapping(value, "/calibration", frozenset({"schema", "curves", "transfers"}))
        if document["schema"] != CALIBRATION_SCHEMA:
            _wrong("E-SCHEMA-001", "/calibration/schema", CALIBRATION_SCHEMA, document["schema"])
        if not isinstance(document["curves"], Sequence) or isinstance(document["curves"], (str, bytes)):
            _wrong("E-SCHEMA-001", "/calibration/curves", "a list of curve objects", "")
        if not isinstance(document["transfers"], Sequence) or isinstance(
            document["transfers"], (str, bytes)
        ):
            _wrong("E-SCHEMA-001", "/calibration/transfers", "a list of transfer objects", "")
        analyte_index = {item.analyte_id: item for item in analytes}
        batch_ids = set(context["batch_ids"])
        curves: list[CalibrationCurve] = []
        curve_keys = frozenset(
            {
                "calibration_id",
                "analyte_id",
                "batch_id",
                "kind",
                "matrix",
                "standard_lot",
                "concentration_unit",
                "concentration_range",
                "response_unit",
                "response_range",
                "lod",
                "loq",
                "uncertainty",
                "censoring_model",
                "fit_status",
                "qc_replicates",
                "source_location",
            }
        )
        for index, item in enumerate(document["curves"]):
            path = f"/calibration/curves/{index}"
            record = _mapping(item, path, curve_keys)
            calibration_id = _text(record["calibration_id"], f"{path}/calibration_id")
            analyte_id = _text(record["analyte_id"], f"{path}/analyte_id")
            batch_id = _text(record["batch_id"], f"{path}/batch_id")
            analyte = analyte_index.get(analyte_id)
            if analyte is None:
                _wrong(
                    "E-REF-001",
                    f"{path}/analyte_id",
                    f"a declared analyte {sorted(analyte_index)}",
                    analyte_id,
                )
            if batch_id not in batch_ids:
                _wrong("E-REF-001", f"{path}/batch_id", f"a declared batch {sorted(batch_ids)}", batch_id)
            kind = _enum(record["kind"], f"{path}/kind", J_CALIBRATION_KINDS)
            matrix = _text(record["matrix"], f"{path}/matrix")
            standard_lot = _text(record["standard_lot"], f"{path}/standard_lot")
            concentration_unit = _unit(record["concentration_unit"], f"{path}/concentration_unit")
            if concentration_unit != analyte.concentration_unit:
                _wrong(
                    "E-UNIT-001",
                    f"{path}/concentration_unit",
                    f"the analyte concentration unit {analyte.concentration_unit!r}",
                    concentration_unit,
                )
            response_unit = _unit(record["response_unit"], f"{path}/response_unit")
            if response_unit != analyte.observed_unit:
                _wrong(
                    "E-UNIT-001",
                    f"{path}/response_unit",
                    f"the analyte observed unit {analyte.observed_unit!r}",
                    response_unit,
                )
            concentration_range = StageJAdapter._range(record["concentration_range"], f"{path}/concentration_range")
            response_range = StageJAdapter._range(record["response_range"], f"{path}/response_range")
            lod = _positive_number(record["lod"], f"{path}/lod")
            loq = _positive_number(record["loq"], f"{path}/loq")
            if loq < lod:
                _wrong("E-SCHEMA-001", f"{path}/loq", "LOQ >= LOD", {"lod": lod, "loq": loq})
            uncertainty = _number(record["uncertainty"], f"{path}/uncertainty")
            if uncertainty < 0.0:
                _wrong("E-SCHEMA-001", f"{path}/uncertainty", "a non-negative uncertainty", uncertainty)
            censoring = _enum(record["censoring_model"], f"{path}/censoring_model", CENSORING_MODELS)
            fit_status = _enum(
                record["fit_status"], f"{path}/fit_status", frozenset({"resolved", "unresolved"})
            )
            qc = _parse_integer(record["qc_replicates"], f"{path}/qc_replicates", minimum=1)
            source_location = _provenance(record["source_location"], f"{path}/source_location")
            curves.append(
                CalibrationCurve(
                    calibration_id=calibration_id,
                    analyte_id=analyte_id,
                    batch_id=batch_id,
                    kind=kind,
                    matrix=matrix,
                    standard_lot=standard_lot,
                    concentration_unit=concentration_unit,
                    concentration_range=concentration_range,
                    response_unit=response_unit,
                    response_range=response_range,
                    lod=lod,
                    loq=loq,
                    uncertainty=uncertainty,
                    censoring_model=censoring,
                    fit_status=fit_status,
                    qc_replicates=qc,
                    source_location=source_location,
                )
            )
        transfer_keys = frozenset(
            {
                "transfer_id",
                "analyte_id",
                "batch_id",
                "anchor_batch_id",
                "anchor_calibration_id",
                "approval_file_id",
                "approval_ref",
                "scope",
            }
        )
        lock_files = {entry.file_id: entry for entry in lock.files}
        transfers: list[CalibrationTransfer] = []
        for index, item in enumerate(document["transfers"]):
            path = f"/calibration/transfers/{index}"
            record = _mapping(item, path, transfer_keys)
            transfer_id = _text(record["transfer_id"], f"{path}/transfer_id")
            analyte_id = _text(record["analyte_id"], f"{path}/analyte_id")
            batch_id = _text(record["batch_id"], f"{path}/batch_id")
            anchor_batch = _text(record["anchor_batch_id"], f"{path}/anchor_batch_id")
            anchor_calibration = _text(record["anchor_calibration_id"], f"{path}/anchor_calibration_id")
            approval_file = _text(record["approval_file_id"], f"{path}/approval_file_id")
            approval_ref = _text(record["approval_ref"], f"{path}/approval_ref")
            scope = _text(record["scope"], f"{path}/scope")
            if analyte_id not in analyte_index:
                _wrong("E-REF-001", f"{path}/analyte_id", "a declared analyte", analyte_id)
            for name, value_batch in (("batch_id", batch_id), ("anchor_batch_id", anchor_batch)):
                if value_batch not in batch_ids:
                    _wrong("E-REF-001", f"{path}/{name}", f"a declared batch {sorted(batch_ids)}", value_batch)
            if batch_id == anchor_batch:
                _wrong(
                    "E-SCHEMA-001",
                    f"{path}/anchor_batch_id",
                    "a distinct anchor batch",
                    anchor_batch,
                    remedy="A transfer must move a calibration from another batch.",
                )
            matching = [
                curve
                for curve in curves
                if curve.calibration_id == anchor_calibration
            ]
            if not matching:
                _wrong(
                    "E-REF-001",
                    f"{path}/anchor_calibration_id",
                    "a declared calibration curve",
                    anchor_calibration,
                )
            anchor_curve = matching[0]
            if anchor_curve.kind != "external_curve":
                _wrong(
                    "E-SCHEMA-001",
                    f"{path}/anchor_calibration_id",
                    "an external_curve anchor",
                    anchor_curve.kind,
                )
            if anchor_curve.analyte_id != analyte_id or anchor_curve.batch_id != anchor_batch:
                _wrong(
                    "E-SCHEMA-001",
                    path,
                    "a transfer anchored to the same analyte and batch",
                    anchor_calibration,
                )
            approval = lock_files.get(approval_file)
            if approval is None or approval.role not in TRANSFER_APPROVAL_ROLES:
                _wrong(
                    "E-REF-001",
                    f"{path}/approval_file_id",
                    "a byte-locked metadata/conversion file",
                    sorted(
                        file_id
                        for file_id, entry in lock_files.items()
                        if entry.role in TRANSFER_APPROVAL_ROLES
                    ),
                    remedy="Transfer approval evidence must be a locked local member.",
                )
            if approval.file_id != approval_file:  # pragma: no cover - defensive
                _wrong("E-REF-001", f"{path}/approval_file_id", "a locked file", approval_file)
            transfers.append(
                CalibrationTransfer(
                    transfer_id=transfer_id,
                    analyte_id=analyte_id,
                    batch_id=batch_id,
                    anchor_batch_id=anchor_batch,
                    anchor_calibration_id=anchor_calibration,
                    approval_file_id=approval_file,
                    approval_ref=approval_ref,
                    scope=scope,
                )
            )
        return CalibrationDocument(schema=CALIBRATION_SCHEMA, curves=tuple(curves), transfers=tuple(transfers))

    @staticmethod
    def _range(value: Any, path: str) -> tuple[float, float]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
            _wrong("E-SCHEMA-001", path, "a two-element numeric range", value)
        low = _number(value[0], f"{path}/0")
        high = _number(value[1], f"{path}/1")
        if not low < high:
            _wrong("E-SCHEMA-001", path, "a strictly increasing range", [low, high])
        return (low, high)

    @staticmethod
    def _normalize_readings(
        value: Any,
        context: Mapping[str, Any],
        samples: tuple[SampleRecord, ...],
        analytes: tuple[AnalyteRecord, ...],
        calibration: CalibrationDocument,
        mapping: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[ReadingRecord, ...]:
        header, rows = value
        positions = _resolve_columns("readings", header, mapping)
        sample_index = {item.sample_id: item for item in samples}
        analyte_index = {item.analyte_id: item for item in analytes}
        curve_index = {item.calibration_id: item for item in calibration.curves}
        records: list[ReadingRecord] = []
        seen: set[tuple[str, str, str]] = set()
        per_sample: dict[str, int] = {}
        per_analyte: dict[str, int] = {}
        for index, row in enumerate(rows, start=2):
            raw = _row_values("readings", positions, row)
            path = f"/readings/row/{index}"
            sample_id = _text(raw["sample_id"], f"{path}/sample_id")
            analyte_id = _text(raw["analyte_id"], f"{path}/analyte_id")
            technical_id = _text(raw["technical_id"], f"{path}/technical_id")
            key = (sample_id, analyte_id, technical_id)
            if key in seen:
                _wrong("E-SCHEMA-001", path, "a unique (sample_id, analyte_id, technical_id) key", list(key))
            seen.add(key)
            sample = sample_index.get(sample_id)
            if sample is None:
                _wrong("E-REF-001", f"{path}/sample_id", "a declared sample", sample_id)
            analyte = analyte_index.get(analyte_id)
            if analyte is None:
                _wrong("E-REF-001", f"{path}/analyte_id", "a declared analyte", analyte_id)
            unit = _unit(raw["unit"], f"{path}/unit")
            if unit != analyte.observed_unit:
                _wrong(
                    "E-UNIT-001",
                    f"{path}/unit",
                    f"the analyte observed unit {analyte.observed_unit!r}",
                    unit,
                )
            status = _enum(raw["status"], f"{path}/status", READING_STATUSES)
            reason_text = raw["reason"]
            if status == "observed":
                if reason_text != "":
                    _wrong(
                        "E-SCHEMA-001",
                        f"{path}/reason",
                        "no reason for an observed value",
                        reason_text,
                    )
                reason: str | None = None
            else:
                reason = _enum(reason_text, f"{path}/reason", READING_REASONS[status])
            value_text = raw["value"]
            if status == "missing":
                if value_text != "":
                    _wrong(
                        "E-OBS-001",
                        f"{path}/value",
                        "no numeric value for a missing reading",
                        value_text,
                        remedy="Missing readings are masked, never imputed with zero or NaN.",
                    )
                reading_value: float | None = None
            else:
                reading_value = _try_float(value_text, f"{path}/value")
                if reading_value <= 0.0:
                    _wrong(
                        "E-OBS-001",
                        f"{path}/value",
                        "a strictly positive recorded intensity",
                        reading_value,
                    )
            calibration_id = _optional_text(raw["calibration_id"], f"{path}/calibration_id")
            if calibration_id is not None:
                curve = curve_index.get(calibration_id)
                if curve is None:
                    _wrong(
                        "E-REF-001",
                        f"{path}/calibration_id",
                        "a declared calibration curve",
                        calibration_id,
                    )
                if curve.analyte_id != analyte_id or curve.batch_id != sample.batch_id:
                    _wrong(
                        "E-SCHEMA-001",
                        f"{path}/calibration_id",
                        "a curve bound to this analyte and acquisition batch",
                        calibration_id,
                    )
            batch_id = _text(raw["batch_id"], f"{path}/batch_id")
            if batch_id != sample.batch_id:
                _wrong(
                    "E-SCHEMA-001",
                    f"{path}/batch_id",
                    f"the sample acquisition batch {sample.batch_id!r}",
                    batch_id,
                    remedy="A reading batch must agree with its sample's acquisition batch.",
                )
            reference_group = _text(raw["reference_group"], f"{path}/reference_group")
            source_row = _provenance(raw["source_row"], f"{path}/source_row")
            per_sample[sample_id] = per_sample.get(sample_id, 0) + 1
            per_analyte[analyte_id] = per_analyte.get(analyte_id, 0) + 1
            records.append(
                ReadingRecord(
                    sample_id=sample_id,
                    analyte_id=analyte_id,
                    technical_id=technical_id,
                    value=reading_value,
                    unit=unit,
                    status=status,
                    reason=reason,
                    calibration_id=calibration_id,
                    batch_id=batch_id,
                    reference_group=reference_group,
                    source_row=source_row,
                )
            )
        if not records:
            _wrong("E-SCHEMA-001", "/readings", "at least one reading", 0)
        absent_samples = sorted(item.sample_id for item in samples if item.sample_id not in per_sample)
        if absent_samples:
            _wrong(
                "E-REF-001",
                "/readings",
                "at least one reading per declared sample",
                absent_samples,
                remedy="A sample is never silently dropped for having no usable reading.",
            )
        absent_analytes = sorted(
            item.analyte_id for item in analytes if item.analyte_id not in per_analyte
        )
        if absent_analytes:
            _wrong(
                "E-REF-001",
                "/readings",
                "at least one reading per declared analyte",
                absent_analytes,
                remedy="An analyte is never silently dropped from the panel.",
            )
        return tuple(
            sorted(records, key=lambda item: (item.sample_id, item.analyte_id, item.technical_id))
        )

    @staticmethod
    def _bundle_coverage(
        context: Mapping[str, Any],
        events: tuple[EventRecord, ...],
        samples: tuple[SampleRecord, ...],
        analytes: tuple[AnalyteRecord, ...],
        readings: tuple[ReadingRecord, ...],
    ) -> Mapping[str, Any]:
        status_counts: dict[str, int] = {status: 0 for status in sorted(READING_STATUSES)}
        samples_per_arm: dict[str, int] = {}
        readings_per_analyte: dict[str, int] = {}
        analyte_batches: set[str] = set()
        for sample in samples:
            samples_per_arm[sample.arm_id] = samples_per_arm.get(sample.arm_id, 0) + 1
        for reading in readings:
            status_counts[reading.status] = status_counts.get(reading.status, 0) + 1
            readings_per_analyte[reading.analyte_id] = (
                readings_per_analyte.get(reading.analyte_id, 0) + 1
            )
            analyte_batches.add(f"{reading.analyte_id}@{reading.batch_id}")
        split_blocks: dict[str, set[str]] = {}
        for sample in samples:
            split_blocks.setdefault(sample.split_block_id, set()).add(sample.biological_unit_id)
        return FrozenMap(
            {
                "context_id": str(context["context_id"]),
                "taxon_id": int(context["taxon_id"]),
                "time_unit": str(context["time_unit"]),
                "time_grid": sorted({sample.sampling_time for sample in samples}),
                "arms": sorted({event.arm_id for event in events}),
                "batches": sorted({sample.batch_id for sample in samples}),
                "plexes": sorted({sample.plex_id for sample in samples}),
                "samples": len(samples),
                "events": len(events),
                "analytes": len(analytes),
                "readings": len(readings),
                "reading_status_counts": dict(sorted(status_counts.items())),
                "samples_per_arm": dict(sorted(samples_per_arm.items())),
                "readings_per_analyte": dict(sorted(readings_per_analyte.items())),
                "analyte_batches": sorted(analyte_batches),
                "split_blocks": {
                    block: sorted(units) for block, units in sorted(split_blocks.items())
                },
            }
        )


    # -- admission materialization ----------------------------------------

    @classmethod
    def build_admission(
        cls,
        bundle: NormalizedBundle,
        reviewed_request: ReviewedRequest,
        *,
        output_dir: str | Path | None = None,
    ) -> AdmissionManifestPath:
        """Materialize a strict Stage I v1 manifest plus the Stage J sidecar.

        The Stage I policy is fixed (:data:`FIXED_POLICY`) and cannot be
        weakened by the caller.  The official
        :func:`cytoweave.stage_i_admission.load_admission_manifest` loader is
        invoked on the produced manifest, so a schema-invalid materialization
        fails here instead of being handed downstream.
        """

        if not isinstance(bundle, NormalizedBundle):
            _wrong("E-SCHEMA-001", "/bundle", "a NormalizedBundle", type(bundle).__name__)
        if not isinstance(reviewed_request, ReviewedRequest):
            _wrong(
                "E-SCHEMA-001",
                "/reviewed_request",
                "a ReviewedRequest",
                type(reviewed_request).__name__,
            )
        _revalidate_bundle(bundle)
        target_root = (
            Path(output_dir)
            if output_dir is not None
            else Path(bundle.root).parent / f"{bundle.lock.lock_id}__stage_j_admission"
        )
        return _materialize_admission(bundle, reviewed_request, target_root)

    # -- binding -----------------------------------------------------------

    @classmethod
    def bind(
        cls,
        bundle: NormalizedBundle,
        request: ReviewedRequest,
        fresh_g4: G4AdmissionReport,
        review: StageJBindingReview,
        *,
        admission: AdmissionManifestPath | str | Path | None = None,
    ) -> BoundProblem:
        """Re-verify every byte/digest and return a bound problem, or raise.

        A ``BoundProblem`` is returned only when ``fresh_g4`` is a *fresh* ``GO``
        report whose digests match the re-evaluated materialized manifest and a
        binding review that binds the same bundle/request/manifest/sidecar
        digests.  Failure raises a :class:`cytoweave.errors.ContractError`; no
        half-bound object is returned.
        """

        if not isinstance(bundle, NormalizedBundle):
            _wrong("E-SCHEMA-001", "/bundle", "a NormalizedBundle", type(bundle).__name__)
        if not isinstance(request, ReviewedRequest):
            _wrong("E-SCHEMA-001", "/request", "a ReviewedRequest", type(request).__name__)
        if not isinstance(fresh_g4, G4AdmissionReport):
            _wrong("E-SCHEMA-001", "/fresh_g4", "a G4AdmissionReport", type(fresh_g4).__name__)
        if not isinstance(review, StageJBindingReview):
            _wrong(
                "E-SCHEMA-001",
                "/review",
                "a StageJBindingReview",
                type(review).__name__,
            )
        _revalidate_bundle(bundle)
        if not review.approved:
            _fail(
                "E-CLAIM-001",
                "/review/approved",
                "an approved binding review",
                review.approved,
                stage="claim",
                remedy="A binding requires explicit maintainer approval bound to the exact digests.",
            )
        if not fresh_g4.go:
            _fail(
                "E-CLAIM-001",
                "/fresh_g4/decision",
                "a fresh GO G4 admission report",
                fresh_g4.decision,
                stage="claim",
                remedy="A NO_GO or non-passing admission can never be bound.",
            )
        if not fresh_g4.validation.ok:  # pragma: no cover - GO implies this
            _wrong("E-REF-001", "/fresh_g4", "a GO report without errors", fresh_g4.validation.errors)
        if review.bundle_digest != bundle.digest:
            _wrong(
                "E-REF-001",
                "/review/bundle_digest",
                f"the normalized bundle digest {bundle.digest}",
                review.bundle_digest,
                remedy="The review must bind the exact normalized bundle it approved.",
            )
        if review.manifest_digest != fresh_g4.manifest_digest:
            _wrong(
                "E-REF-001",
                "/review/manifest_digest",
                f"the G4 manifest digest {fresh_g4.manifest_digest}",
                review.manifest_digest,
            )
        if review.request_digest != fresh_g4.request_digest:
            _wrong(
                "E-REF-001",
                "/review/request_digest",
                f"the G4 request digest {fresh_g4.request_digest}",
                review.request_digest,
            )
        expected_request_digest = stable_digest(dict(request.to_stage_i_request()))
        if expected_request_digest != fresh_g4.request_digest:
            _wrong(
                "E-REF-001",
                "/request",
                "the reviewed request the G4 report admitted",
                expected_request_digest,
                remedy="A request different from the admitted one cannot reuse the report.",
            )
        sidecar_digest = review.sidecar_digest
        _sha256(sidecar_digest, "/review/sidecar_digest")
        admission_path: Path | None = None
        sidecar_path: Path | None = None
        if isinstance(admission, AdmissionManifestPath):
            admission_path = Path(admission.manifest_path)
            sidecar_path = Path(admission.sidecar_path)
            if admission.bundle_digest != bundle.digest:
                _wrong(
                    "E-REF-001",
                    "/admission/bundle_digest",
                    f"the normalized bundle digest {bundle.digest}",
                    admission.bundle_digest,
                )
            if admission.reviewed_request_digest != request.digest:
                _wrong("E-REF-001", "/admission/reviewed_request_digest", request.digest, admission.reviewed_request_digest)
        elif admission is not None:
            candidate = Path(admission)
            admission_path = candidate / "manifest.json" if candidate.is_dir() else candidate
            sibling = admission_path.parent / "stage_j_prerequisites.json"
            sidecar_path = sibling if sibling.is_file() else None
        if admission_path is not None:
            manifest = load_admission_manifest(admission_path)
            current = evaluate_admission(manifest)
            if not current.go:
                _fail(
                    "E-CLAIM-001",
                    "/admission/decision",
                    "a materialized manifest that is still GO",
                    current.decision,
                    stage="claim",
                    remedy="The manifest no longer admits the request; do not reuse an old report.",
                )
            if current.digest != fresh_g4.digest:
                _wrong(
                    "E-REF-001",
                    "/fresh_g4/digest",
                    f"the current admission report digest {current.digest}",
                    fresh_g4.digest,
                    remedy="A stale G4 report cannot bind a changed manifest/evidence set.",
                )
            if current.manifest_digest != review.manifest_digest:
                _wrong(
                    "E-REF-001",
                    "/review/manifest_digest",
                    current.manifest_digest,
                    review.manifest_digest,
                )
            if sidecar_path is not None:
                prerequisites = load_prerequisites(sidecar_path)
                if prerequisites.digest != sidecar_digest:
                    _wrong(
                        "E-REF-001",
                        "/review/sidecar_digest",
                        prerequisites.digest,
                        sidecar_digest,
                        remedy="The review must bind the exact Stage J prerequisite sidecar.",
                    )
                if prerequisites.manifest_digest != current.manifest_digest:
                    _wrong("E-REF-001", "/admission/sidecar", current.manifest_digest, prerequisites.manifest_digest)
                if prerequisites.bundle_digest != bundle.digest:
                    _wrong("E-REF-001", "/admission/sidecar", bundle.digest, prerequisites.bundle_digest)
                if prerequisites.reviewed_request_digest != request.digest:
                    _wrong("E-REF-001", "/admission/sidecar", request.digest, prerequisites.reviewed_request_digest)
        observation_specs, intervention_specs = _binding_specs(bundle, request)
        return BoundProblem(
            schema=BOUND_PROBLEM_SCHEMA,
            bundle_digest=bundle.digest,
            manifest_digest=fresh_g4.manifest_digest,
            request_digest=fresh_g4.request_digest,
            sidecar_digest=sidecar_digest,
            g4_digest=fresh_g4.digest,
            review_digest=review.digest,
            dataset_ref={
                "dataset_id": request.dataset_id,
                "accession": request.accession,
                "version": request.version,
                "bundle_digest": bundle.digest,
                "manifest_digest": fresh_g4.manifest_digest,
            },
            observation_specs=observation_specs,
            intervention_specs=intervention_specs,
            numeric_entry_allowed=True,
            fit_ready=False,
            identify_ready=False,
        )

# ---------------------------------------------------------------------------
# Stage J prerequisite sidecar (independent content digest)


@dataclass(frozen=True)
class StageJPrerequisites(FrozenSpec):
    """The separate-SHA Stage J extension sidecar bound to a Stage I manifest.

    The v1 Stage I manifest schema does not carry Stage J extension fields; the
    preregistration extension, panel/window, split plan and calibration-pair
    inventory live here and are bound by :attr:`sidecar_digest` as well as by
    their own file SHA-256.  The Stage J gate re-derives the digest and refuses
    a tampered or mismatched sidecar.
    """

    schema: str
    sidecar_version: str
    lock_id: str
    lock_digest: str
    bundle_digest: str
    manifest_digest: str
    admission_request_digest: str
    reviewed_request_digest: str
    preregistration: StageJPreregistration
    preregistration_digest: str
    calibration_pairs: tuple[str, ...]
    transfers: tuple[Mapping[str, Any], ...]
    coverage: Mapping[str, Any]
    sidecar_digest: str

    def __post_init__(self) -> None:
        if self.schema != PREREQUISITE_SIDECAR_SCHEMA:
            _wrong("E-SCHEMA-001", "/sidecar/schema", PREREQUISITE_SIDECAR_SCHEMA, self.schema)
        if self.sidecar_version != BUNDLE_VERSION:
            _wrong("E-SCHEMA-001", "/sidecar/sidecar_version", BUNDLE_VERSION, self.sidecar_version)
        _text(self.lock_id, "/sidecar/lock_id")
        _sha256(self.lock_digest, "/sidecar/lock_digest")
        _sha256(self.bundle_digest, "/sidecar/bundle_digest")
        _sha256(self.manifest_digest, "/sidecar/manifest_digest")
        _sha256(self.admission_request_digest, "/sidecar/admission_request_digest")
        _sha256(self.reviewed_request_digest, "/sidecar/reviewed_request_digest")
        if not isinstance(self.preregistration, StageJPreregistration):
            _wrong(
                "E-SCHEMA-001",
                "/sidecar/preregistration",
                "a StageJPreregistration",
                type(self.preregistration).__name__,
            )
        _sha256(self.preregistration_digest, "/sidecar/preregistration_digest")
        if self.preregistration.digest != self.preregistration_digest:
            _wrong(
                "E-REF-001",
                "/sidecar/preregistration_digest",
                "the digest of the bound preregistration extension",
                self.preregistration_digest,
            )
        component_ids = tuple(str(item) for item in self.calibration_pairs)
        if len(set(component_ids)) != len(component_ids):
            _wrong("E-SCHEMA-001", "/sidecar/calibration_pairs", "unique pair IDs", component_ids)
        object.__setattr__(self, "calibration_pairs", tuple(sorted(component_ids)))
        object.__setattr__(self, "transfers", tuple(FrozenMap(item) for item in self.transfers))
        object.__setattr__(self, "coverage", self.coverage if isinstance(self.coverage, FrozenMap) else FrozenMap(self.coverage))
        _sha256(self.sidecar_digest, "/sidecar/sidecar_digest")
        expected = stable_digest(self._content_dict())
        if self.sidecar_digest != expected:
            _wrong(
                "E-REF-001",
                "/sidecar/sidecar_digest",
                f"the recomputed content digest {expected}",
                self.sidecar_digest,
                remedy="A tampered prerequisite sidecar is rejected, never partially trusted.",
            )
        super().__post_init__()

    def _content_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "sidecar_version": self.sidecar_version,
            "lock_id": self.lock_id,
            "lock_digest": self.lock_digest,
            "bundle_digest": self.bundle_digest,
            "manifest_digest": self.manifest_digest,
            "admission_request_digest": self.admission_request_digest,
            "reviewed_request_digest": self.reviewed_request_digest,
            "preregistration": self.preregistration.to_dict(),
            "preregistration_digest": self.preregistration_digest,
            "calibration_pairs": list(self.calibration_pairs),
            "transfers": [_plain(item) for item in self.transfers],
            "coverage": _plain(self.coverage),
        }

    @property
    def digest(self) -> str:
        return self.sidecar_digest

    def to_dict(self) -> dict[str, Any]:
        return {**self._content_dict(), "sidecar_digest": self.sidecar_digest}


def _preregistration_from_dict(value: Any, path: str) -> StageJPreregistration:
    keys = frozenset(
        {
            "registered_at",
            "parameters",
            "candidates",
            "thresholds",
            "hard_constraints",
            "train_blocks",
            "holdout_blocks",
            "panel_analytes",
            "window",
            "seeds",
            "shared_reference_groups",
            "review",
        }
    )
    item = _mapping(value, path, keys)
    window = _mapping(item["window"], f"{path}/window", frozenset({"start", "end", "unit"}))
    review = _mapping(item["review"], f"{path}/review", frozenset({"reviewer", "reviewed_at", "status"}))
    return StageJPreregistration(
        registered_at=item["registered_at"],
        parameters=tuple(item["parameters"]),
        candidates=tuple(item["candidates"]),
        thresholds=item["thresholds"],
        hard_constraints=tuple(item["hard_constraints"]),
        train_blocks=tuple(item["train_blocks"]),
        holdout_blocks=tuple(item["holdout_blocks"]),
        panel_analytes=tuple(item["panel_analytes"]),
        window_start=window["start"],
        window_end=window["end"],
        window_unit=window["unit"],
        review=StageJReview(
            reviewer=review["reviewer"],
            reviewed_at=review["reviewed_at"],
            status=review["status"],
        ),
        seeds=item["seeds"],
        shared_reference_groups=tuple(item["shared_reference_groups"]),
    )


def load_prerequisites(path: str | Path) -> StageJPrerequisites:
    """Load and strictly validate one Stage J prerequisite sidecar."""

    target = Path(path)
    payload = _read_json_document(target, "/sidecar")
    keys = frozenset(
        {
            "schema",
            "sidecar_version",
            "lock_id",
            "lock_digest",
            "bundle_digest",
            "manifest_digest",
            "admission_request_digest",
            "reviewed_request_digest",
            "preregistration",
            "preregistration_digest",
            "calibration_pairs",
            "transfers",
            "coverage",
            "sidecar_digest",
        }
    )
    item = _mapping(payload, "/sidecar", keys)
    transfers = item["transfers"]
    if not isinstance(transfers, Sequence) or isinstance(transfers, (str, bytes)):
        _wrong("E-SCHEMA-001", "/sidecar/transfers", "a list of transfer objects", transfers)
    if not isinstance(item["calibration_pairs"], Sequence) or isinstance(
        item["calibration_pairs"], (str, bytes)
    ):
        _wrong("E-SCHEMA-001", "/sidecar/calibration_pairs", "a list of pair IDs", "")
    return StageJPrerequisites(
        schema=item["schema"],
        sidecar_version=item["sidecar_version"],
        lock_id=item["lock_id"],
        lock_digest=item["lock_digest"],
        bundle_digest=item["bundle_digest"],
        manifest_digest=item["manifest_digest"],
        admission_request_digest=item["admission_request_digest"],
        reviewed_request_digest=item["reviewed_request_digest"],
        preregistration=_preregistration_from_dict(item["preregistration"], "/sidecar/preregistration"),
        preregistration_digest=item["preregistration_digest"],
        calibration_pairs=tuple(item["calibration_pairs"]),
        transfers=tuple(item["transfers"]),
        coverage=item["coverage"],
        sidecar_digest=item["sidecar_digest"],
    )


# ---------------------------------------------------------------------------
# Materialized admission directory


@dataclass(frozen=True)
class MaterializedFile(FrozenSpec):
    """One deterministic file written by :meth:`StageJAdapter.build_admission`."""

    file_id: str
    path: str
    bytes: int
    sha256: str
    media_type: str
    role: str

    def __post_init__(self) -> None:
        _text(self.file_id, "/file_id")
        _text(self.path, "/path")
        _integer(self.bytes, "/bytes", minimum=0)
        _sha256(self.sha256, "/sha256")
        _text(self.media_type, "/media_type")
        _text(self.role, "/role")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "media_type": self.media_type,
            "role": self.role,
        }


@dataclass(frozen=True)
class AdmissionManifestPath(FrozenSpec):
    """Result of :meth:`StageJAdapter.build_admission`.

    Carries the official-loader-validated :class:`AdmissionManifest`, the
    separate sidecar, and both file SHA-256 values.  Local paths are retained so
    the caller can bind/evaluate but are excluded from :meth:`to_dict`.
    """

    schema: str
    manifest_path: str
    sidecar_path: str
    root: str
    manifest: AdmissionManifest
    prerequisites: StageJPrerequisites
    manifest_sha256: str
    sidecar_sha256: str
    manifest_digest: str
    sidecar_digest: str
    bundle_digest: str
    admission_request_digest: str
    reviewed_request_digest: str
    files: tuple[MaterializedFile, ...]

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_DIRECTORY_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ADMISSION_DIRECTORY_SCHEMA, self.schema)
        _text(self.manifest_path, "/manifest_path")
        _text(self.sidecar_path, "/sidecar_path")
        _text(self.root, "/root")
        if not isinstance(self.manifest, AdmissionManifest):
            _wrong("E-SCHEMA-001", "/manifest", "an AdmissionManifest", type(self.manifest).__name__)
        if not isinstance(self.prerequisites, StageJPrerequisites):
            _wrong(
                "E-SCHEMA-001",
                "/prerequisites",
                "a StageJPrerequisites",
                type(self.prerequisites).__name__,
            )
        _sha256(self.manifest_sha256, "/manifest_sha256")
        _sha256(self.sidecar_sha256, "/sidecar_sha256")
        _sha256(self.manifest_digest, "/manifest_digest")
        _sha256(self.sidecar_digest, "/sidecar_digest")
        _sha256(self.bundle_digest, "/bundle_digest")
        _sha256(self.admission_request_digest, "/admission_request_digest")
        _sha256(self.reviewed_request_digest, "/reviewed_request_digest")
        files = tuple(self.files)
        if not all(isinstance(item, MaterializedFile) for item in files):
            _wrong("E-SCHEMA-001", "/files", "MaterializedFile entries", files)
        object.__setattr__(self, "files", files)
        if self.manifest.digest != self.manifest_digest:
            _wrong(
                "E-REF-001",
                "/manifest_digest",
                "the official loader manifest digest",
                self.manifest_digest,
            )
        if self.prerequisites.digest != self.sidecar_digest:
            _wrong(
                "E-REF-001",
                "/sidecar_digest",
                "the sidecar content digest",
                self.sidecar_digest,
            )
        if self.prerequisites.manifest_digest != self.manifest_digest:
            _wrong(
                "E-REF-001",
                "/sidecar_digest",
                "a sidecar bound to this manifest",
                self.prerequisites.manifest_digest,
            )
        if self.manifest_digest == self.sidecar_digest:
            _wrong(
                "E-SCHEMA-001",
                "/sidecar_digest",
                "a separate sidecar SHA distinct from the manifest SHA",
                self.sidecar_digest,
                remedy="The Stage J extension must be bound by its own digest, not the v1 manifest digest.",
            )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def evaluate_g4(self) -> G4AdmissionReport:
        return evaluate_admission(load_admission_manifest(self.manifest_path))

    def load_sidecar(self) -> StageJPrerequisites:
        return load_prerequisites(self.sidecar_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "manifest": "manifest.json",
            "sidecar": "stage_j_prerequisites.json",
            "manifest_sha256": self.manifest_sha256,
            "sidecar_sha256": self.sidecar_sha256,
            "manifest_digest": self.manifest_digest,
            "sidecar_digest": self.sidecar_digest,
            "bundle_digest": self.bundle_digest,
            "admission_request_digest": self.admission_request_digest,
            "reviewed_request_digest": self.reviewed_request_digest,
            "files": [item.to_dict() for item in self.files],
            "network_used": False,
            "disabled_gates": list(DISABLED_GATES),
        }


# ---------------------------------------------------------------------------
# Bundle payload / revalidation helpers


def _bundle_payload(
    lock: LocalImportLock,
    context: Mapping[str, Any],
    events: tuple[EventRecord, ...],
    samples: tuple[SampleRecord, ...],
    analytes: tuple[AnalyteRecord, ...],
    readings: tuple[ReadingRecord, ...],
    calibration: CalibrationDocument,
    table_files: Mapping[str, Any],
    coverage: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": BUNDLE_SCHEMA,
        "version": BUNDLE_VERSION,
        "lock_id": lock.lock_id,
        "lock_digest": lock.digest,
        "context": _plain(context),
        "events": [item.to_dict() for item in events],
        "samples": [item.to_dict() for item in samples],
        "analytes": [item.to_dict() for item in analytes],
        "readings": [item.to_dict() for item in readings],
        "calibration": calibration.to_dict(),
        "tables": {name: table_files[name]["sha256"] for name in TABLE_ORDER},
        "coverage": _plain(coverage),
    }


def _revalidate_bundle(bundle: NormalizedBundle) -> None:
    """Re-read every locked byte and re-derive all bundle content digests."""

    root = Path(bundle.root)
    if not root.is_dir():
        _wrong("E-REF-001", "/root", "the original local data root", str(root))
    for table in TABLE_ORDER:
        entry = bundle.table_files.get(table)
        if entry is None:
            _wrong("E-REF-001", f"/{table}", "a recorded table digest", None)
        path = root / entry["path"]
        try:
            raw = path.read_bytes()
        except OSError as error:
            _wrong("E-REF-001", f"/{table}", "a readable locked member", type(error).__name__)
        digest = sha256_bytes(raw)
        if len(raw) != int(entry["bytes"]) or digest != str(entry["sha256"]):
            _wrong(
                "E-REF-001",
                f"/{table}",
                f"the pinned {entry['bytes']} B / {entry['sha256']}",
                {"bytes": len(raw), "sha256": digest},
                remedy="A byte change after normalization invalidates the binding.",
            )
    expected = stable_digest(
        _bundle_payload(
            bundle.lock,
            bundle.context,
            bundle.events,
            bundle.samples,
            bundle.analytes,
            bundle.readings,
            bundle.calibration,
            bundle.table_files,
            bundle.coverage,
        )
    )
    if bundle.digest != expected:
        _wrong(
            "E-REF-001",
            "/bundle_digest",
            f"the recomputed content digest {expected}",
            bundle.digest,
            remedy="A mutated normalized bundle is rejected instead of being bound.",
        )


# ---------------------------------------------------------------------------
# build_admission


def _stage_i_interventions(
    bundle: NormalizedBundle, request: ReviewedRequest
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_arm: dict[str, list[EventRecord]] = {}
    for event in bundle.events:
        by_arm.setdefault(event.arm_id, []).append(event)
    interventions: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for arm_id in sorted(by_arm):
        events = sorted(by_arm[arm_id], key=lambda item: (item.sequence, item.event_id))
        non_vehicle = [item for item in events if item.role != "vehicle"]
        if len(non_vehicle) > 1:
            _wrong(
                "E-SCHEMA-001",
                f"/events/{arm_id}",
                "exactly one executable event per Stage I v1 arm",
                [item.event_id for item in non_vehicle],
                remedy="Stage I v1 carries one directive per arm; split multi-event arms before materializing.",
            )
        vehicle_event = next((item for item in events if item.role == "vehicle"), None)
        if non_vehicle:
            event = non_vehicle[0]
            intervention_class = "input_event" if event.role == "stimulation" else "chemical"
            interventions.append(
                {
                    "intervention_id": arm_id,
                    "class": intervention_class,
                    "target": {
                        "target_id": str(event.target_id),
                        "mapped_ref": str(event.directive_target_ref),
                        "exact": True,
                    },
                    "directive": {
                        "directive_id": f"DIR-{arm_id}",
                        "operator": str(event.directive_operator),
                        "target_ref": str(event.directive_target_ref),
                    },
                    "dose": {"value": event.dose_value, "unit": event.dose_unit},
                    "exposure_start": event.event_time,
                    "efficiency": {
                        "status": event.efficacy_status,
                        "value": event.efficacy,
                    },
                    "control_id": event.control_arm_id,
                    "mapping": "executable",
                }
            )
        else:
            if vehicle_event is None:  # pragma: no cover - event validator guarantees
                _wrong("E-SCHEMA-001", f"/events/{arm_id}", "a vehicle event", None)
            interventions.append(
                {
                    "intervention_id": arm_id,
                    "class": "vehicle",
                    "target": None,
                    "directive": {
                        "directive_id": f"DIR-{arm_id}",
                        "operator": "identity",
                        "target_ref": f"parameter.{arm_id}",
                    },
                    "dose": None,
                    "exposure_start": vehicle_event.event_time,
                    "efficiency": {
                        "status": vehicle_event.efficacy_status,
                        "value": vehicle_event.efficacy,
                    },
                    "control_id": None,
                    "mapping": "executable",
                }
            )
    for sample in bundle.samples:
        samples.append(
            {
                "sample_id": sample.sample_id,
                "biological_unit_id": sample.biological_unit_id,
                "batch_id": sample.batch_id,
                "intervention_id": sample.arm_id,
                "technical_replicates": [
                    f"{sample.sample_id}:{sample.technical_replicate_id}"
                ],
                "time_roles": {
                    "collection": sample.sampling_time,
                    "intervention": sample.stimulus_time,
                    "processing": sample.processing_time,
                },
            }
        )
    return interventions, samples


def _stage_i_batches(bundle: NormalizedBundle) -> list[dict[str, Any]]:
    profiles: dict[str, dict[str, set[Any]]] = {}
    for sample in bundle.samples:
        profile = profiles.setdefault(sample.batch_id, {"interventions": set(), "times": set()})
        profile["interventions"].add(sample.arm_id)
        profile["times"].add(sample.sampling_time)
    return [
        {
            "batch_id": batch_id,
            "interventions": sorted(profile["interventions"]),
            "times": sorted(profile["times"]),
        }
        for batch_id, profile in sorted(profiles.items())
    ]


def _stage_i_replicates(
    bundle: NormalizedBundle, preregistration: StageJPreregistration
) -> dict[str, list[str]]:
    train = set(preregistration.train_blocks)
    holdout = set(preregistration.holdout_blocks)
    train_units: set[str] = set()
    holdout_units: set[str] = set()
    for sample in bundle.samples:
        if sample.split_block_id in train:
            train_units.add(sample.biological_unit_id)
        if sample.split_block_id in holdout:
            holdout_units.add(sample.biological_unit_id)
    return {"train_units": sorted(train_units), "holdout_units": sorted(holdout_units)}


def _stage_i_calibration(bundle: NormalizedBundle) -> dict[str, Any]:
    observed: dict[tuple[str, str], list[float]] = {}
    for reading in bundle.readings:
        if reading.status == "missing" or reading.value is None:
            continue
        observed.setdefault((reading.analyte_id, reading.batch_id), []).append(reading.value)
    curves = []
    for curve in bundle.calibration.curves:
        curves.append(
            {
                "calibration_id": curve.calibration_id,
                "analyte_id": curve.analyte_id,
                "batch_id": curve.batch_id,
                "kind": curve.kind,
                "concentration_unit": curve.concentration_unit,
                "concentration_range": [
                    curve.concentration_range[0],
                    curve.concentration_range[1],
                ],
                "response_unit": curve.response_unit,
                "response_range": [curve.response_range[0], curve.response_range[1]],
                "lod": curve.lod,
                "loq": curve.loq,
                "uncertainty": curve.uncertainty,
                "censoring_model": curve.censoring_model,
                "fit_status": curve.fit_status,
            }
        )
    observed_records = [
        {"analyte_id": analyte_id, "batch_id": batch_id, "min": min(values), "max": max(values)}
        for (analyte_id, batch_id), values in sorted(observed.items())
    ]
    return {
        "schema": "cytoweave.stage_i.calibration/v1",
        "curves": curves,
        "observed": observed_records,
    }


def _stage_i_analytes(bundle: NormalizedBundle) -> list[dict[str, Any]]:
    modality = {
        "protein": "protein_intensity",
        "phosphoprotein": "protein_intensity",
        "metabolite": "metabolite_intensity",
    }
    batches_by_analyte: dict[str, set[str]] = {}
    for reading in bundle.readings:
        batches_by_analyte.setdefault(reading.analyte_id, set()).add(reading.batch_id)
    return [
        {
            "analyte_id": analyte.analyte_id,
            "modality": modality[analyte.entity_type],
            "observed_unit": analyte.observed_unit,
            "concentration_unit": analyte.concentration_unit,
            "batch_ids": sorted(batches_by_analyte.get(analyte.analyte_id, ())),
        }
        for analyte in bundle.analytes
    ]


def _stage_i_exact_map(bundle: NormalizedBundle) -> list[dict[str, Any]]:
    cell_context = str(bundle.context["cell_line"])
    taxon = int(bundle.context["taxon_id"])
    return [
        {
            "entity_id": analyte.target_id,
            "target_id": analyte.target_id,
            "taxon_id": taxon,
            "cell_context": cell_context,
        }
        for analyte in bundle.analytes
    ]


def _raw_source_projection(bundle: NormalizedBundle) -> bytes:
    lines = ["sample_id\tanalyte_id\tstatus\tvalue\tunit\treason\tsource_row"]
    for reading in bundle.readings:
        value = "" if reading.value is None else repr(float(reading.value))
        reason = "" if reading.reason is None else reading.reason
        lines.append(
            "\t".join(
                (
                    reading.sample_id,
                    reading.analyte_id,
                    reading.status,
                    value,
                    reading.unit,
                    reason,
                    reading.source_row,
                )
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _materialize_evidence(
    root: Path,
    request: ReviewedRequest,
) -> tuple[list[dict[str, Any]], list[MaterializedFile], dict[str, Any]]:
    evidence_root = root / "evidence"
    evidence_root.mkdir(parents=True, exist_ok=True)
    files: list[MaterializedFile] = []
    bindings: dict[str, Any] = {"structure": None, "kinetics": None, "assay": None, "overlay": None}
    layer_files = {"structure": "structure.json", "kinetics": "kinetics.json", "assay": "assay.json"}
    layers = {
        "structure": request.evidence.structure,
        "kinetics": request.evidence.kinetics,
        "assay": request.evidence.assay,
    }
    for layer, file_name in layer_files.items():
        records = layers[layer]
        if not records:
            continue
        payload = {
            "schema": "cytoweave.stage_i.evidence/v1",
            "layer": layer,
            "records": [
                {"record_id": item.record_id, "source_class": item.source_class}
                for item in records
            ],
        }
        path = evidence_root / file_name
        raw = _write_json(path, payload)
        files.append(
            MaterializedFile(
                file_id=layer,
                path=f"evidence/{file_name}",
                bytes=len(raw),
                sha256=sha256_bytes(raw),
                media_type="application/json",
                role="evidence",
            )
        )
        bindings[layer] = {
            "file_id": layer,
            "records": len(records),
            "source_classes": sorted({item.source_class for item in records}),
            "review_status": "reviewed",
        }
    if request.evidence.overlay:
        payload = {
            "schema": "cytoweave.stage_i.overlay/v1",
            "parameters": [
                {"parameter_id": parameter_id, "provenance": provenance}
                for parameter_id, provenance in sorted(request.evidence.overlay.items())
            ],
        }
        path = evidence_root / "overlay.json"
        raw = _write_json(path, payload)
        files.append(
            MaterializedFile(
                file_id="overlay",
                path="evidence/overlay.json",
                bytes=len(raw),
                sha256=sha256_bytes(raw),
                media_type="application/json",
                role="evidence",
            )
        )
        bindings["overlay"] = {
            "file_id": "overlay",
            "parameter_count": len(request.evidence.overlay),
        }
    return files, bindings


def _materialize_admission(
    bundle: NormalizedBundle,
    request: ReviewedRequest,
    root: Path,
) -> tuple[AdmissionManifestPath]:
    root.mkdir(parents=True, exist_ok=True)
    evidence_root = root / "evidence"
    evidence_root.mkdir(parents=True, exist_ok=True)
    materialized: list[MaterializedFile] = []

    raw_source = _raw_source_projection(bundle)
    source_path = evidence_root / "raw_source.tsv"
    source_path.write_bytes(raw_source)
    materialized.append(
        MaterializedFile(
            file_id="raw_source",
            path="evidence/raw_source.tsv",
            bytes=len(raw_source),
            sha256=sha256_bytes(raw_source),
            media_type="text/tab-separated-values",
            role="raw",
        )
    )

    calibration_payload = _stage_i_calibration(bundle)
    calibration_raw = _write_json(evidence_root / "calibration.json", calibration_payload)
    materialized.append(
        MaterializedFile(
            file_id="calibration",
            path="evidence/calibration.json",
            bytes=len(calibration_raw),
            sha256=sha256_bytes(calibration_raw),
            media_type="application/json",
            role="calibration",
        )
    )

    preregistration = request.preregistration
    registered = {
        "parameters": list(request.parameters),
        "candidates": list(preregistration.candidates),
        "thresholds": _plain(preregistration.thresholds),
        "hard_constraints": list(preregistration.hard_constraints),
        "train_blocks": list(preregistration.train_blocks),
        "holdout_blocks": list(preregistration.holdout_blocks),
    }
    prereg_payload = {
        "schema": "cytoweave.stage_i.preregistration/v1",
        "registered": registered,
        "registered_at": preregistration.registered_at,
        "target_fit_started_at": None,
        "review": preregistration.review.to_dict(),
    }
    prereg_raw = _write_json(evidence_root / "preregistration.json", prereg_payload)
    materialized.append(
        MaterializedFile(
            file_id="preregistration",
            path="evidence/preregistration.json",
            bytes=len(prereg_raw),
            sha256=sha256_bytes(prereg_raw),
            media_type="application/json",
            role="preregistration",
        )
    )

    evidence_files, evidence_bindings = _materialize_evidence(root, request)
    materialized.extend(evidence_files)

    license = request.license.to_dict()
    source_files = []
    for item in materialized:
        source_files.append(
            {
                "file_id": item.file_id,
                "path": item.path,
                "bytes": item.bytes,
                "sha256": item.sha256,
                "media_type": item.media_type,
                "version": request.version,
                "license": license,
                "distribution": request.distribution,
            }
        )

    interventions, samples = _stage_i_interventions(bundle, request)
    manifest_payload = {
        "schema": ADMISSION_MANIFEST_SCHEMA,
        "manifest_id": f"stage-j-g4-{request.request_id}",
        "manifest_version": ADMISSION_MANIFEST_VERSION,
        "reviewer": request.reviewer,
        "request": request.to_stage_i_request(),
        "policy": _plain(FIXED_POLICY),
        "source": {
            "dataset_id": request.dataset_id,
            "accession": request.accession,
            "version": request.version,
            "taxon_id": int(bundle.context["taxon_id"]),
            "cell_context": str(bundle.context["cell_line"]),
            "files": source_files,
        },
        "context": {
            "taxon_id": int(bundle.context["taxon_id"]),
            "cell_context": str(bundle.context["cell_line"]),
            "cell_context_reviewed": True,
            "exact_map": _stage_i_exact_map(bundle),
            "batches": _stage_i_batches(bundle),
        },
        "time": {
            "kind": "physical",
            "unit": bundle.time_unit,
            "origin": str(bundle.context["time_origin"]),
            "roles": list(REQUIRED_TIME_ROLES),
            "grid": list(bundle.time_grid),
        },
        "interventions": interventions,
        "samples": samples,
        "replicates": _stage_i_replicates(bundle, preregistration),
        "analytes": _stage_i_analytes(bundle),
        "calibration": {"file_id": "calibration"},
        "preregistration": {
            "file_id": "preregistration",
            "registered_at": preregistration.registered_at,
            "target_fit_started_at": None,
            "bound_sha256": stable_digest(registered),
            "review": preregistration.review.to_dict(),
        },
        "evidence": evidence_bindings,
    }
    manifest_path = root / "manifest.json"
    _write_json(manifest_path, manifest_payload)
    # The official Stage I loader is the authority for the v1 manifest schema.
    manifest = load_admission_manifest(manifest_path)

    sidecar_payload = {
        "schema": PREREQUISITE_SIDECAR_SCHEMA,
        "sidecar_version": BUNDLE_VERSION,
        "lock_id": bundle.lock.lock_id,
        "lock_digest": bundle.lock.digest,
        "bundle_digest": bundle.digest,
        "manifest_digest": manifest.digest,
        "admission_request_digest": stable_digest(dict(manifest_payload["request"])),
        "reviewed_request_digest": request.digest,
        "preregistration": preregistration.to_dict(),
        "preregistration_digest": preregistration.digest,
        "calibration_pairs": sorted(
            f"{curve.analyte_id}@{curve.batch_id}" for curve in bundle.calibration.curves
        ),
        "transfers": [item.to_dict() for item in bundle.calibration.transfers],
        "coverage": _plain(bundle.coverage),
    }
    sidecar_payload["sidecar_digest"] = stable_digest(sidecar_payload)
    sidecar_path = root / "stage_j_prerequisites.json"
    _write_json(sidecar_path, sidecar_payload)
    prerequisites = load_prerequisites(sidecar_path)
    if prerequisites.manifest_digest != manifest.digest:  # pragma: no cover - defensive
        _wrong("E-REF-001", "/sidecar/manifest_digest", "the materialized manifest", manifest.digest)

    manifest_bytes = manifest_path.read_bytes()
    sidecar_bytes = sidecar_path.read_bytes()
    return (
        AdmissionManifestPath(
            schema=ADMISSION_DIRECTORY_SCHEMA,
            manifest_path=str(manifest_path.resolve()),
            sidecar_path=str(sidecar_path.resolve()),
            root=str(root.resolve()),
            manifest=manifest,
            prerequisites=prerequisites,
            manifest_sha256=sha256_bytes(manifest_bytes),
            sidecar_sha256=sha256_bytes(sidecar_bytes),
            manifest_digest=manifest.digest,
            sidecar_digest=prerequisites.digest,
            bundle_digest=bundle.digest,
            admission_request_digest=stable_digest(dict(manifest_payload["request"])),
            reviewed_request_digest=request.digest,
            files=tuple(sorted(materialized, key=lambda item: item.file_id)),
        )
    )


# ---------------------------------------------------------------------------
# Binding review and bound problem


@dataclass(frozen=True, kw_only=True)
class StageJBindingReview(FrozenSpec):
    """Explicit approval bound to one exact bundle/manifest/request/sidecar set."""

    reviewer: str
    reviewed_at: str
    manifest_digest: str
    request_digest: str
    sidecar_digest: str
    bundle_digest: str
    approved: bool

    def __post_init__(self) -> None:
        _text(self.reviewer, "/reviewer")
        _iso_instant(self.reviewed_at, "/reviewed_at")
        for name in ("manifest_digest", "request_digest", "sidecar_digest", "bundle_digest"):
            _sha256(getattr(self, name), f"/{name}")
        _boolean(self.approved, "/approved")
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "manifest_digest": self.manifest_digest,
            "request_digest": self.request_digest,
            "sidecar_digest": self.sidecar_digest,
            "bundle_digest": self.bundle_digest,
            "approved": self.approved,
            "review_digest": self.digest,
        }


@dataclass(frozen=True)
class BoundProblem(FrozenSpec):
    """A fully re-verified Stage J binding.

    The object is only constructible with ``numeric_entry_allowed=True`` and
    ``fit_ready`` / ``identify_ready`` explicitly closed: opening a fit or an
    identification still requires the separate G0 / G3 request process.
    """

    schema: str
    bundle_digest: str
    manifest_digest: str
    request_digest: str
    sidecar_digest: str
    g4_digest: str
    review_digest: str
    dataset_ref: Mapping[str, Any]
    observation_specs: tuple[ObservationSpec, ...]
    intervention_specs: tuple[InterventionSpec, ...]
    numeric_entry_allowed: bool
    fit_ready: bool
    identify_ready: bool

    def __post_init__(self) -> None:
        if self.schema != BOUND_PROBLEM_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", BOUND_PROBLEM_SCHEMA, self.schema)
        for name in (
            "bundle_digest",
            "manifest_digest",
            "request_digest",
            "sidecar_digest",
            "g4_digest",
            "review_digest",
        ):
            _sha256(getattr(self, name), f"/{name}")
        observations = tuple(self.observation_specs)
        interventions = tuple(self.intervention_specs)
        if not observations or not all(isinstance(item, ObservationSpec) for item in observations):
            _wrong("E-SCHEMA-001", "/observation_specs", "ObservationSpec entries", observations)
        if not interventions or not all(
            isinstance(item, InterventionSpec) for item in interventions
        ):
            _wrong("E-SCHEMA-001", "/intervention_specs", "InterventionSpec entries", interventions)
        if not self.numeric_entry_allowed:
            _wrong("E-SCHEMA-001", "/numeric_entry_allowed", "True for a bound problem", False)
        if self.fit_ready or self.identify_ready:
            _wrong(
                "E-CLAIM-001",
                "/fit_ready",
                "closed fit_ready/identify_ready until the separate G0/G3 request",
                {"fit_ready": self.fit_ready, "identify_ready": self.identify_ready},
                remedy="Binding data does not open a fit or an identification.",
            )
        object.__setattr__(self, "dataset_ref", self.dataset_ref if isinstance(self.dataset_ref, FrozenMap) else FrozenMap(self.dataset_ref))
        object.__setattr__(self, "observation_specs", observations)
        object.__setattr__(self, "intervention_specs", interventions)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "bundle_digest": self.bundle_digest,
            "manifest_digest": self.manifest_digest,
            "request_digest": self.request_digest,
            "sidecar_digest": self.sidecar_digest,
            "g4_digest": self.g4_digest,
            "review_digest": self.review_digest,
            "dataset_ref": _plain(self.dataset_ref),
            "observation_ids": [item.observation_id for item in self.observation_specs],
            "observation_spec_digests": [stable_digest(item) for item in self.observation_specs],
            "intervention_ids": [item.intervention_id for item in self.intervention_specs],
            "intervention_spec_digests": [stable_digest(item) for item in self.intervention_specs],
            "numeric_entry_allowed": self.numeric_entry_allowed,
            "fit_ready": self.fit_ready,
            "identify_ready": self.identify_ready,
            "disabled_gates": list(DISABLED_GATES),
        }


def _binding_specs(
    bundle: NormalizedBundle, request: ReviewedRequest
) -> tuple[tuple[ObservationSpec, ...], tuple[InterventionSpec, ...]]:
    """Build the declared observation / intervention specs for a bound problem.

    These are *declarations*: they describe the observation operator and the
    executable arm mapping without compiling a problem, choosing a numerical
    backend or evaluating a likelihood.
    """

    controls = sorted(
        {event.control_arm_id for event in bundle.events if event.control_arm_id is not None}
    )
    observations: list[ObservationSpec] = []
    for analyte in bundle.analytes:
        observed_variables = (
            {
                "name": analyte.analyte_id,
                "values_ref": f"stage_j:{analyte.analyte_id}:readings",
                "data_type": "real",
                "support": "strictly_positive_real",
                "unit": analyte.observed_unit,
                "semantics": "intensity",
                "axes": ["sample"],
            },
        )
        observations.append(
            ObservationSpec(
                spec_version="1.0.0",
                observation_id=f"stage-j:{analyte.analyte_id}",
                modality=(
                    "protein_intensity"
                    if analyte.entity_type in ("protein", "phosphoprotein")
                    else "metabolite_relative_intensity"
                ),
                dataset_ref={
                    "uri": f"stage-j-bundle:{bundle.digest}",
                    "sha256": bundle.digest,
                    "media_type": "application/vnd.cytoweave.stage-j.canonical-bundle+json",
                },
                entity_map={
                    "map_version": f"stage-j-context:{bundle.context['context_id']}",
                    "entities": (
                        {
                            "entity_id": analyte.target_id,
                            "entity_type": analyte.entity_type,
                            "compartment": analyte.compartment,
                            "external_ids": {
                                "uniprot": analyte.uniprot_id,
                                "chebi": analyte.chebi_id,
                            },
                        },
                    ),
                },
                observed_variables=observed_variables,
                state={"dynamic_layers": ("ODE",), "variables": ()},
                coordinates={
                    "sample_key": "sample_id",
                    "entity_axis": "analyte_id",
                    "time": {
                        "kind": "physical",
                        "values_ref": "stage_j:samples:sampling_time",
                        "unit": bundle.time_unit,
                        "origin": bundle.context["time_origin"],
                    },
                },
                design={
                    "context_key": "context_id",
                    "batch_key": "batch_id",
                    "sample_manifest_ref": "stage_j:samples.tsv",
                    "intervention_refs": list(bundle.arms),
                    "control_refs": controls,
                    "selection_model_ref": "stage_j:declared_review",
                },
                observation_operator={
                    "kernel_ref": "stage_j:declared_kernel",
                    "operator_type": "affine",
                    "expression_ref": "stage_j:h_j",
                    "parameters": {
                        "calibration_scope": analyte.calibration_scope,
                        "state_mapping": analyte.state_mapping,
                    },
                },
                likelihood={
                    "family": "lognormal",
                    "support": "strictly_positive_real",
                    "dispersion_semantics": "mixed_technical_biological",
                    "parameter_refs": {"censoring": "left_censored_lognormal"},
                    "independence_assumptions": ("independent_biological_units",),
                },
                intended_claims=tuple(request.claims),
                identifiability={
                    "assumptions": (
                        "one_reviewed_context",
                        "declared_split_blocks",
                        "external_or_transfer_calibration_anchor_required",
                    ),
                    "identifiable_parameter_refs": tuple(request.parameters),
                    "nonidentifiable_claims": ("absolute_rate_without_anchor",),
                },
                validation={
                    "compile_policy_ref": "stage_j:validation/v1",
                    "runtime_tests": (),
                    "random_seed_policy": {"algorithm": "pcg64", "version": "1"},
                },
            )
        )
    interventions: list[InterventionSpec] = []
    for arm_id in bundle.arms:
        events = [event for event in bundle.events if event.arm_id == arm_id]
        event = sorted(events, key=lambda item: (item.sequence, item.event_id))[0]
        if event.role == "vehicle":
            kind = "other"
        elif event.role == "stimulation":
            kind = "drug"
        else:
            kind = "drug"
        interventions.append(
            InterventionSpec(
                spec_version="1.0.0",
                intervention_id=arm_id,
                kind=kind,
                targets=(
                    {
                        "entity_id": event.target_id,
                        "entity_type": "protein",
                        "entity_map_version": f"stage-j-context:{bundle.context['context_id']}",
                    },
                )
                if event.target_id is not None
                else (),
                mechanism={
                    "semantic_level": "channel_mapped",
                    "target_map_ref": event.directive_target_ref,
                    "affected_channels": (event.directive_target_ref,),
                    "affected_parameters": (event.directive_target_ref,),
                    "regulatory_edges": (),
                    "operator": event.directive_operator,
                    "value_or_function_ref": f"stage-j:{arm_id}:directive",
                    "directness": "direct" if event.target_id is not None else "unknown",
                    "evidence_ref": event.evidence_ref,
                },
                exposure={
                    "dose": event.dose_value,
                    "dose_unit": event.dose_unit,
                    "start_time": event.event_time,
                    "end_time": None,
                    "duration": None,
                    "time_unit": bundle.time_unit,
                    "pre_post_reference": f"stage-j:{arm_id}:control",
                },
                efficacy={
                    "efficiency": event.efficacy,
                    "efficiency_unit": "1",
                    "assay_ref": None,
                    "uncertainty_ref": None,
                },
                context={
                    "context_id": bundle.context_id,
                    "control_intervention_id": event.control_arm_id or arm_id,
                    "batch_manifest_ref": "stage_j:samples.tsv",
                },
                combination={
                    "component_ids": (),
                    "simultaneity": "not_applicable",
                    "order": (),
                    "interaction_semantics": "not_applicable",
                },
                intended_claims=tuple(request.claims),
                nonidentifiable_claims=("intervention_offtarget_unknown",),
            )
        )
    return tuple(observations), tuple(interventions)


__all__ = [
    "ADMISSION_DIRECTORY_SCHEMA",
    "AnalyteRecord",
    "AdmissionManifestPath",
    "BOUND_PROBLEM_SCHEMA",
    "BUNDLE_SCHEMA",
    "BUNDLE_VERSION",
    "BoundProblem",
    "CALIBRATION_SCHEMA",
    "CANONICAL_COLUMNS",
    "CONTEXT_SCHEMA",
    "CalibrationCurve",
    "CalibrationDocument",
    "CalibrationTransfer",
    "DISABLED_GATES",
    "ENTITY_TYPES",
    "EVENT_ROLES",
    "EventRecord",
    "FIXED_POLICY",
    "FILE_DISTRIBUTIONS",
    "INVENTORY_SCHEMA",
    "InventoryFile",
    "InventoryTable",
    "J_CALIBRATION_KINDS",
    "MaterializedFile",
    "NormalizedBundle",
    "PREREQUISITE_SIDECAR_SCHEMA",
    "PRIMARY_KEYS",
    "READING_REASONS",
    "READING_STATUSES",
    "REQUIRED_THRESHOLDS",
    "REQUIRED_TIME_ROLES",
    "ReadingRecord",
    "ReviewedRequest",
    "SampleRecord",
    "StageJAdapter",
    "StageJBindingReview",
    "StageJEvidenceDeclaration",
    "StageJEvidenceRecord",
    "StageJInventory",
    "StageJLicense",
    "StageJPreregistration",
    "StageJPrerequisites",
    "StageJReview",
    "TABLE_FILES",
    "TABLE_ORDER",
    "bind",
    "load_prerequisites",
    "build_admission",
]

# Module-level conveniences mirroring the design's adapter surface.
bind = StageJAdapter.bind
build_admission = StageJAdapter.build_admission
inspect = StageJAdapter.inspect
normalize = StageJAdapter.normalize
