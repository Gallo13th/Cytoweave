"""Stage H-3b: the executable human HK -> GPI -> PFK cytosol incidence slice.

This module turns the reviewed, byte-pinned Stage H-2 fixtures
(:mod:`tests.fixtures.stage_h_human_glycolysis`) plus the independent Stage H-3a
kinetic overlay into **one declared scalar ODE demonstration**:

.. code-block:: text

    Glc --(HK)--> G6P --(GPI)--> F6P --(PFK)--> F16BP
    ^                                              |
    | glucose supply boundary            F16BP sink boundary
    +-------------------- F16BP -------------------+

The four dynamic states are exactly ``Glc``, ``G6P``, ``F6P`` and ``F16BP`` in
mM.  ATP, ADP, AMP and Pi are *fixed buffered parameters* owned by the declared
synthetic overlay, never dynamic states.  A glucose source (``j_glucose_in``,
mM/s) and a first-order F16BP sink (``k_sink``, 1/s) are explicitly declared
boundaries owned by this module: neither is an observed flux.

What is executed, and what is not
---------------------------------
The executed claims are structural and numerical only:

* the pinned Reactome release-98 structure adapts through the real H-1 adapter,
  with the proton declared as an explicit buffered participant (evidence, not
  silent deletion) and Rhea directional records used as direction cross-evidence;
* the declared synthetic overlay is bound only after an exact identity match
  (source, release, stable reaction id, direction digest, entity-map digest);
* the internal reaction stoichiometry has the exact left-null certificate
  ``L = (1, 1, 1, 1)`` with ``L^T N = 0`` over the *internal* reaction matrix,
  and the trajectory satisfies the declared hexose boundary balance
  ``dH/dt = j_glucose_in - k_sink * F16BP`` within a preregistered tolerance;
* the readiness flags keep ``fit_ready``/``identify_ready`` closed and G4 at
  ``NO_GO``.  No measured kinetics, real flux, real parameter value, complete
  glycolysis claim, cross-species binding or absolute concentration prediction is
  made or implied.

The kinetic overlay is the only source of rate *shapes* and values; every value
in it is a declared-synthetic demonstration value, never a measurement.

Unit note (explicit, not silent)
--------------------------------
The H-3a overlay declares state values in mM and rate-DAG output units in mM/s,
and those units are preserved verbatim in the overlay and in every report.  The
scalar ODE core of this repository requires a *per-time* propensity output unit
for reaction channels (``E-UNIT-001`` otherwise), which is the dimensionless-rate
convention used by the repository's existing ODE demos.  The executable channel
copies therefore relabel the declared output-node unit to ``1/s``.  Node
identities, operations, numeric parameters and evaluation are unchanged; only
the unit *label* is projected.  The projection is recorded in the model
provenance and in the demo report (``unit_projection``).  The physical numerical
semantics remain the overlay's mM state values and mM/s rate values with a
declared reference concentration of 1 mM.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import numbers
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .backends import (
    SimulationResult,
    compile as compile_backend,
    drift as drift_backend,
    simulate,
)
from .constraints import evaluate_constraints, positivity
from .errors import ContractError, ValidationReport, contract_error
from .lifecycle import bind_problem
from .pathway import EvidenceRecord
from .pathway_source import (
    EntityMapEntry,
    EntityMapSpec,
    KineticOverlay,
    ReactomeAdaptationResult,
    ReactomeSnapshot,
    adapt_reactome_snapshot,
    load_reactome_snapshot,
)
from .rates import RateDAG
from .reaction import propensities, state_change_matrix
from .rhea_source import load_rhea_snapshot
from .specs import (
    ApproximationRecord,
    EntitySpec,
    Hardness,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
    stable_digest,
)
from .stage_h_overlay import (
    BUFFER_PARAMETER_IDS as _OVERLAY_BUFFER_PARAMETER_IDS,
    STAGE_H_STATE_IDS as _OVERLAY_STATE_IDS,
    StageHKineticOverlay,
    load_overlay,
)

# ---------------------------------------------------------------------------
# Fixed Stage H-3b declarations


#: Fixture manifest schema and identity.
STAGE_H_MANIFEST_SCHEMA = "cytoweave.stage_h.fixtures.manifest/v1"
STAGE_H_FIXTURE_NAME = "stage_h_human_glycolysis"
STAGE_H_SLICE_ID = "stage_h_human_glycolysis_hk_to_pfk_cytosol_v1"

#: Pinned source releases.
STAGE_H_RELEASE = "98"
STAGE_H_RHEA_RELEASE = "2026_04"

#: Structural context of the slice.
STAGE_H_ORGANISM = "Homo sapiens"
STAGE_H_TAXON_ID = 9606
STAGE_H_COMPARTMENT = "cytosol"

#: Adapter module identity and the one block that owns the four states.
STAGE_H_MODULE_ID = "stage_h_human_glycolysis_hk_to_pfk"
STAGE_H_MODULE_VERSION = "1.0.0"
STAGE_H_OWNER = "stage_h_glycolysis_slice"

#: The three *internal* reactions, in flux order HK -> GPI -> PFK.
STAGE_H_INTERNAL_CHANNEL_IDS: tuple[str, ...] = (
    "R-HSA-70420",
    "R-HSA-70471",
    "R-HSA-70467",
)

#: Explicit boundary channels owned by H-3b (never by the overlay).
STAGE_H_BOUNDARY_SOURCE_ID = "boundary-glucose-supply"
STAGE_H_BOUNDARY_SINK_ID = "boundary-f16bp-sink"

#: Dynamic states and fixed buffered parameters of the executable model.
STAGE_H_STATE_IDS: tuple[str, ...] = _OVERLAY_STATE_IDS
STAGE_H_BUFFER_PARAMETER_IDS: tuple[str, ...] = _OVERLAY_BUFFER_PARAMETER_IDS
_BUFFER_PARAMETER_IDS = _OVERLAY_BUFFER_PARAMETER_IDS

#: Declared initial state (mM) and physical time span (s).
STAGE_H_DEFAULT_INITIAL: Mapping[str, float] = MappingProxyType({
    "Glc": 5.0,
    "G6P": 0.1,
    "F6P": 0.05,
    "F16BP": 0.0,
})
STAGE_H_DEFAULT_TIME_SPAN: tuple[float, float] = (0.0, 120.0)
STAGE_H_DEFAULT_OUTPUT_SLICES = 601

#: Declared boundary values (arbitrary declared demonstration values, not data).
STAGE_H_DEFAULT_J_GLUCOSE_IN = 0.005
STAGE_H_DEFAULT_K_SINK = 0.05

#: Exact hexose-carrier left-null vector over the declared state order.
STAGE_H_CONSERVATION_VECTOR: tuple[int, ...] = (1, 1, 1, 1)

#: Preregistered tolerances for the numerical execution checks (mM/s).
STAGE_H_CONSERVATION_RESIDUAL_TOLERANCE = 1e-8
STAGE_H_RHS_RESIDUAL_TOLERANCE = 1e-9

#: The scalar ODE propensity unit projection (see the module docstring).
STAGE_H_EXECUTABLE_PROPENSITY_UNIT = "1/s"
STAGE_H_REFERENCE_CONCENTRATION = "1 mM"

#: g4 integration decision of the executable demonstration.
STAGE_H_G4_DECISION = "NO_GO"

#: Declared rate values are synthetic; no fit/identify claim is opened.
STAGE_H_DECLARED_CLAIMS: tuple[str, ...] = (
    "structure adapts through the pinned Reactome release-98 adapter",
    "Rhea directional records support the executable reaction directions",
    "the declared synthetic overlay binds by exact reaction identity",
    "the declared four-state ODE executes deterministically",
    "the internal reaction matrix has the exact left-null hexose certificate",
    "the numerical trajectory satisfies the declared hexose boundary balance",
)
STAGE_H_DISABLED_CLAIMS: tuple[str, ...] = (
    "measured kinetics",
    "fitted or identified parameters",
    "real flux or absolute concentration prediction",
    "energy or phosphate homeostasis",
    "complete glycolysis",
    "cross-species or cross-context binding",
    "G4 integration",
)

#: Internal state stoichiometry of the reduced slice (canonical state ids only).
STAGE_H_INTERNAL_STOICHIOMETRY: Mapping[str, tuple[Mapping[str, int], Mapping[str, int]]] = MappingProxyType({
    "R-HSA-70420": (MappingProxyType({"Glc": 1}), MappingProxyType({"G6P": 1})),
    "R-HSA-70471": (MappingProxyType({"G6P": 1}), MappingProxyType({"F6P": 1})),
    "R-HSA-70467": (MappingProxyType({"F6P": 1}), MappingProxyType({"F16BP": 1})),
})

_MANIFEST_FILES = ("reactome_snapshot.json", "rhea_snapshot.json", "regulation_evidence.json")
_SLICE_ROLES = frozenset({"state", "currency_buffer", "regulator"})


# ---------------------------------------------------------------------------
# Diagnostics and small validation helpers


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "compile",
    remedy: str = "",
) -> None:
    raise contract_error(
        code, path, expected, actual, stage=stage, blocking_scope=stage, remedy=remedy,
    )


def _text(value: Any) -> str:
    return value if isinstance(value, str) and bool(value.strip()) else ""


def _require_text(value: Any, path: str, what: str) -> str:
    text = _text(value)
    if not text:
        _fail("E-SCHEMA-001", path, f"a non-empty {what}", value)
    return text


def _require_mapping(value: Any, path: str, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, f"a {what} object", type(value).__name__)
    return value


def _require_sequence(value: Any, path: str, what: str, *, non_empty: bool = False) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)) or (non_empty and not value):
        _fail("E-SCHEMA-001", path, f"a{' non-empty' if non_empty else ''} {what} array", value)
    return value


def _finite_positive(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        _fail("E-NUM-001", path, "a finite positive real", value)
    number = float(value)
    if number <= 0:
        _fail("E-NUM-001", path, "a finite positive real", value)
    return number


def _finite_nonnegative(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        _fail("E-NUM-001", path, "a finite non-negative real", value)
    number = float(value)
    if number < 0:
        _fail("E-STATE-001", path, "a finite non-negative real", value)
    return number


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as exc:
        _fail("E-REF-001", "/fixture", "a readable fixture file", str(path), remedy=str(exc))


def _json_object_hook(what: str):
    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail("E-SCHEMA-001", f"/{what}", "unique JSON object keys", key)
            result[key] = value
        return result

    return hook


def _read_json(path: Path, what: str) -> Mapping[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        _fail("E-REF-001", f"/{what}", "a readable JSON fixture", str(path), remedy=str(exc))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail("E-SCHEMA-001", f"/{what}", "UTF-8 encoded JSON text", type(exc).__name__, remedy=str(exc))
    try:
        payload = json.loads(text, object_pairs_hook=_json_object_hook(what))
    except json.JSONDecodeError as exc:
        _fail("E-SCHEMA-001", f"/{what}", "well-formed JSON", str(exc), remedy=str(exc))
    return _require_mapping(payload, f"/{what}", "JSON")


# ---------------------------------------------------------------------------
# Immutable structure report


@dataclass(frozen=True)
class StageHStructure:
    """The reviewed, adapter-validated Stage H-2 structure plus its evidence.

    ``reactome_result`` is the real H-1 adapter output for the three executable
    reactions with the proton declared as a buffered participant; the
    ``overlay`` is the validated H-3a overlay.  No rate is used until
    :func:`build_stage_h_model` binds them by exact identity.
    """

    fixture_dir: str
    manifest_digest: str
    fixture_name: str
    slice_id: str
    organism: str
    taxon_id: int
    compartment: str
    reactome_snapshot_digest: str
    reactome_release: str
    entity_map: EntityMapSpec
    reactome_result: ReactomeAdaptationResult
    overlay: StageHKineticOverlay
    rhea_snapshot_digest: str
    rhea_release: str
    rhea_cross_evidence: tuple[Mapping[str, Any], ...]
    rhea_evidence_only: tuple[Mapping[str, Any], ...]
    regulation_evidence_digest: str
    regulation_edges: tuple[Mapping[str, Any], ...]
    evidence_only_records: tuple[Mapping[str, Any], ...]
    buffered_participants: Mapping[str, str]
    excluded_participants: tuple[Mapping[str, Any], ...]
    canonical_to_entity: Mapping[str, tuple[str, str]]
    chebi_by_canonical: Mapping[str, str]
    executable_reaction_bindings: tuple[Mapping[str, Any], ...]
    manifest_readiness: Mapping[str, Any]
    source_digests: Mapping[str, str] = MappingProxyType({})
    unmapped_canonical_pools: tuple[str, ...] = ()
    pinned_reactome_record_count: int = 0

    def __post_init__(self) -> None:
        for name in ("fixture_dir", "manifest_digest", "fixture_name", "slice_id", "organism",
                     "compartment", "reactome_snapshot_digest", "reactome_release",
                     "rhea_snapshot_digest", "rhea_release", "regulation_evidence_digest"):
            if not _text(getattr(self, name)):
                _fail("E-SCHEMA-001", f"/{name}", "a non-empty string", getattr(self, name))
        if not isinstance(self.overlay, StageHKineticOverlay):
            _fail("E-SCHEMA-001", "/overlay", "StageHKineticOverlay", type(self.overlay).__name__)
        if not isinstance(self.entity_map, EntityMapSpec):
            _fail("E-SCHEMA-001", "/entity_map", "EntityMapSpec", type(self.entity_map).__name__)
        if not isinstance(self.reactome_result, ReactomeAdaptationResult):
            _fail("E-SCHEMA-001", "/reactome_result", "ReactomeAdaptationResult",
                  type(self.reactome_result).__name__)
        object.__setattr__(self, "rhea_cross_evidence", tuple(self.rhea_cross_evidence))
        object.__setattr__(self, "rhea_evidence_only", tuple(self.rhea_evidence_only))
        object.__setattr__(self, "regulation_edges", tuple(self.regulation_edges))
        object.__setattr__(self, "evidence_only_records", tuple(self.evidence_only_records))
        object.__setattr__(self, "excluded_participants", tuple(self.excluded_participants))
        object.__setattr__(self, "executable_reaction_bindings", tuple(self.executable_reaction_bindings))
        object.__setattr__(self, "buffered_participants", MappingProxyType(dict(self.buffered_participants)))
        object.__setattr__(
            self, "canonical_to_entity",
            MappingProxyType({key: tuple(value) for key, value in self.canonical_to_entity.items()}),
        )
        object.__setattr__(self, "chebi_by_canonical", MappingProxyType(dict(self.chebi_by_canonical)))
        object.__setattr__(self, "manifest_readiness", MappingProxyType(dict(self.manifest_readiness)))
        object.__setattr__(self, "source_digests", MappingProxyType(dict(self.source_digests)))
        object.__setattr__(self, "unmapped_canonical_pools", tuple(self.unmapped_canonical_pools))
        if isinstance(self.pinned_reactome_record_count, bool) or not isinstance(
            self.pinned_reactome_record_count, int,
        ) or self.pinned_reactome_record_count < 0:
            _fail("E-SCHEMA-001", "/pinned_reactome_record_count",
                  "a non-negative integer", self.pinned_reactome_record_count)

    # -- stable projections --------------------------------------------------

    @property
    def state_ids(self) -> tuple[str, ...]:
        return STAGE_H_STATE_IDS

    @property
    def module(self):
        return self.reactome_result.module

    @property
    def module_digest(self) -> str:
        module = self.module
        if module is None:
            _fail("E-EVIDENCE-001", "/module", "an adapted structural module", None)
        return module.module_digest

    @property
    def module_ready(self) -> bool:
        return self.module is not None and self.reactome_result.report.module_ready

    @property
    def structure_ready(self) -> bool:
        return bool(self.manifest_readiness.get("structure_ready", False)) and self.module_ready

    @property
    def entity_map_digest(self) -> str:
        return self.entity_map.map_digest

    @property
    def overlay_digest(self) -> str:
        return self.overlay.digest

    @property
    def report(self):
        return self.reactome_result.report

    @property
    def structure_digest(self) -> str:
        return stable_digest({
            "fixture_name": self.fixture_name,
            "slice_id": self.slice_id,
            "manifest_digest": self.manifest_digest,
            "reactome_snapshot_digest": self.reactome_snapshot_digest,
            "entity_map_digest": self.entity_map_digest,
            "module_digest": self.module_digest if self.module is not None else None,
            "overlay_digest": self.overlay_digest,
            "rhea_snapshot_digest": self.rhea_snapshot_digest,
            "regulation_evidence_digest": self.regulation_evidence_digest,
            "buffered_participants": dict(self.buffered_participants),
            "executable_reaction_bindings": [dict(item) for item in self.executable_reaction_bindings],
            "unmapped_canonical_pools": list(self.unmapped_canonical_pools),
            "pinned_reactome_record_count": self.pinned_reactome_record_count,
        })

    @property
    def readiness(self) -> Mapping[str, Any]:
        return MappingProxyType({
            "structure_ready": self.structure_ready,
            "module_ready": self.module_ready,
            "overlay_validated": True,
            "entity_map_exact": all(entry.relation == "exact" for entry in self.entity_map.entries),
            "kinetic_overlay_required": True,
            "simulate_ready": self.module_ready,
            "fit_ready": False,
            "identify_ready": False,
            "g4_decision": STAGE_H_G4_DECISION,
        })


# ---------------------------------------------------------------------------
# Structure loading


def default_stage_h_fixture_dir() -> Path:
    """Return the committed Stage H-2 fixture directory of this checkout."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / STAGE_H_FIXTURE_NAME


def _validate_manifest(manifest: Mapping[str, Any], manifest_digest: str, fixture_dir: Path) -> dict[str, Any]:
    if manifest.get("schema") != STAGE_H_MANIFEST_SCHEMA:
        _fail("E-SCHEMA-001", "/manifest/schema", STAGE_H_MANIFEST_SCHEMA, manifest.get("schema"))
    fixture = _require_mapping(manifest.get("fixture"), "/manifest/fixture", "fixture identity")
    for name in ("name", "organism", "compartment", "slice_id"):
        _require_text(fixture.get(name), f"/manifest/fixture/{name}", name)
    if _require_text(fixture.get("name"), "/manifest/fixture/name", "fixture name") != STAGE_H_FIXTURE_NAME:
        _fail("E-EVIDENCE-001", "/manifest/fixture/name", STAGE_H_FIXTURE_NAME, fixture.get("name"))
    if fixture.get("taxon_id") != STAGE_H_TAXON_ID:
        _fail("E-EVIDENCE-001", "/manifest/fixture/taxon_id", STAGE_H_TAXON_ID, fixture.get("taxon_id"))
    if _require_text(fixture.get("organism"), "/manifest/fixture/organism", "organism") != STAGE_H_ORGANISM:
        _fail("E-EVIDENCE-001", "/manifest/fixture/organism", STAGE_H_ORGANISM, fixture.get("organism"))
    if _require_text(fixture.get("compartment"), "/manifest/fixture/compartment", "compartment") != STAGE_H_COMPARTMENT:
        _fail("E-EVIDENCE-001", "/manifest/fixture/compartment", STAGE_H_COMPARTMENT, fixture.get("compartment"))
    if _require_text(fixture.get("slice_id"), "/manifest/fixture/slice_id", "slice id") != STAGE_H_SLICE_ID:
        _fail("E-EVIDENCE-001", "/manifest/fixture/slice_id", STAGE_H_SLICE_ID, fixture.get("slice_id"))
    readiness = _require_mapping(manifest.get("readiness"), "/manifest/readiness", "readiness")
    if readiness.get("structure_ready") is not True:
        _fail("E-EVIDENCE-001", "/manifest/readiness/structure_ready", True, readiness.get("structure_ready"))
    if readiness.get("simulate_ready") is not False:
        _fail("E-EVIDENCE-001", "/manifest/readiness/simulate_ready", False, readiness.get("simulate_ready"))
    if readiness.get("fit_ready") is not False or readiness.get("identify_ready") is not False:
        _fail(
            "E-EVIDENCE-001", "/manifest/readiness",
            {"fit_ready": False, "identify_ready": False},
            {"fit_ready": readiness.get("fit_ready"), "identify_ready": readiness.get("identify_ready")},
        )
    if readiness.get("kinetic_overlay_required") is not True:
        _fail(
            "E-EVIDENCE-001", "/manifest/readiness/kinetic_overlay_required", True,
            readiness.get("kinetic_overlay_required"),
        )
    if readiness.get("g4_decision") != STAGE_H_G4_DECISION:
        _fail("E-EVIDENCE-001", "/manifest/readiness/g4_decision", STAGE_H_G4_DECISION,
              readiness.get("g4_decision"))
    claim = _require_mapping(manifest.get("claim_boundary"), "/manifest/claim_boundary", "claim boundary")
    if claim.get("structure_only") is not True:
        _fail("E-EVIDENCE-001", "/manifest/claim_boundary/structure_only", True, claim.get("structure_only"))
    for absent in ("kinetics_present", "kinetic_values_present", "rates_present", "fluxes_present",
                   "concentrations_present"):
        if claim.get(absent) is not False:
            _fail("E-EVIDENCE-001", f"/manifest/claim_boundary/{absent}", False, claim.get(absent))
    entity_identity = _require_mapping(
        manifest.get("entity_identity"), "/manifest/entity_identity", "entity identity",
    )
    pools = _require_sequence(
        entity_identity.get("canonical_pools"), "/manifest/entity_identity/canonical_pools",
        "canonical pool", non_empty=True,
    )
    seen_chebi: set[str] = set()
    seen_canonical: set[str] = set()
    for index, pool in enumerate(pools):
        entry = _require_mapping(pool, f"/manifest/entity_identity/canonical_pools/{index}", "canonical pool")
        canonical = _require_text(entry.get("canonical_id"), f"/manifest/entity_identity/canonical_pools/{index}/canonical_id", "canonical id")
        chebi = _require_text(entry.get("chebi_id"), f"/manifest/entity_identity/canonical_pools/{index}/chebi_id", "ChEBI id")
        role = _require_text(entry.get("role"), f"/manifest/entity_identity/canonical_pools/{index}/role", "role")
        if role not in _SLICE_ROLES:
            _fail("E-EVIDENCE-001", f"/manifest/entity_identity/canonical_pools/{index}/role",
                  sorted(_SLICE_ROLES), role)
        if chebi in seen_chebi or canonical in seen_canonical:
            _fail("E-EVIDENCE-001", "/manifest/entity_identity/canonical_pools",
                  "one-to-one canonical pool identities", (chebi, canonical))
        seen_chebi.add(chebi)
        seen_canonical.add(canonical)
    files = _require_mapping(manifest.get("files"), "/manifest/files", "file declaration")
    for name in _MANIFEST_FILES:
        declaration = _require_mapping(files.get(name), f"/manifest/files/{name}", "file digest")
        digest = _require_text(declaration.get("sha256"), f"/manifest/files/{name}/sha256", "SHA-256")
        path = fixture_dir / name
        actual = _sha256_file(path)
        if actual != digest:
            _fail(
                "E-EVIDENCE-001", f"/manifest/files/{name}/sha256", digest, actual,
                remedy="A fixture file no longer matches the reviewed manifest; re-review and re-pin explicitly.",
            )
        size = declaration.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or path.stat().st_size != size:
            _fail("E-EVIDENCE-001", f"/manifest/files/{name}/bytes", size, path.stat().st_size)
    return {
        "manifest_digest": manifest_digest,
        "fixture": fixture,
        "readiness": readiness,
        "pools": tuple(pools),
        "files": files,
        "entity_identity": entity_identity,
        "source_digests": {
            "snapshot.json": manifest_digest,
            **{name: str(files[name]["sha256"]) for name in _MANIFEST_FILES},
        },
    }


def _build_entity_map(
    manifest_info: Mapping[str, Any],
    reactome_payload: Mapping[str, Any],
) -> tuple[EntityMapSpec, dict[str, tuple[str, str]], dict[str, str], dict[str, str]]:
    """Return the exact entity map plus canonical->entity and buffered evidence.

    Only *participants of the pinned snapshot* receive map entries; canonical
    pools without a structural participant (AMP, Pi: regulation-only) are
    recorded separately and are never invented as Reactome entities.
    """

    pools = manifest_info["pools"]
    pool_by_chebi: dict[str, Mapping[str, Any]] = {}
    for pool in pools:
        pool_by_chebi[str(pool["chebi_id"])] = pool
    participants = _require_sequence(
        reactome_payload.get("participant_entities"),
        "/reactome/participant_entities", "participant entity", non_empty=True,
    )
    slice_block = _require_mapping(reactome_payload.get("slice"), "/reactome/slice", "slice plan")
    excluded = _require_sequence(
        slice_block.get("excluded_participants", []),
        "/reactome/slice/excluded_participants", "excluded participant", non_empty=False,
    )
    excluded_by_id = {
        _require_text(item.get("stId"), "/reactome/slice/excluded_participants/stId", "participant id"): item
        for item in excluded
        if isinstance(item, Mapping)
    }
    entity_identity = _require_mapping(
        manifest_info.get("entity_identity"),
        "/manifest/entity_identity", "entity identity",
    )
    map_version = _require_text(
        entity_identity.get("entity_map_version"), "/manifest/entity_identity/entity_map_version",
        "entity map version",
    )
    entries: list[EntityMapEntry] = []
    canonical_to_entity: dict[str, tuple[str, str]] = {}
    chebi_by_canonical: dict[str, str] = {}
    buffered: dict[str, str] = {}
    for index, participant in enumerate(participants):
        record = _require_mapping(participant, f"/reactome/participant_entities/{index}", "participant")
        participant_id = _require_text(record.get("stId"), f"/reactome/participant_entities/{index}/stId", "participant id")
        version = _require_text(
            record.get("stIdVersion"), f"/reactome/participant_entities/{index}/stIdVersion",
            "participant version",
        )
        reference = _require_mapping(
            record.get("reference_entity"), f"/reactome/participant_entities/{index}/reference_entity",
            "reference entity",
        )
        chebi = _require_text(reference.get("chebi_id"), f"/reactome/participant_entities/{index}/chebi_id", "ChEBI id")
        role = _require_text(record.get("role"), f"/reactome/participant_entities/{index}/role", "role")
        if participant_id in excluded_by_id:
            if role != "excluded_buffered":
                _fail(
                    "E-EVIDENCE-001", f"/reactome/participant_entities/{index}/role",
                    "excluded_buffered", role,
                    remedy="An excluded participant must be declared as buffered evidence, never silently dropped.",
                )
            display = _text(record.get("displayName")) or chebi
            label = display.split(" [", 1)[0].strip() or chebi
            buffered[participant_id] = label
            continue
        pool = pool_by_chebi.get(chebi)
        if pool is None:
            _fail(
                "E-EVIDENCE-001", f"/reactome/participant_entities/{index}/chebi",
                "an exact canonical pool declared by the fixture manifest", chebi,
                remedy="Identity must be exact; a missing pool is not silently mapped by display name.",
            )
        canonical = str(pool["canonical_id"])
        pool_role = str(pool["role"])
        if pool_role in {"state", "regulator"}:
            expected_role = "state"
        else:
            expected_role = "currency_buffer"
        if role != expected_role:
            _fail(
                "E-EVIDENCE-001", f"/reactome/participant_entities/{index}/role",
                expected_role, role,
            )
        if canonical in canonical_to_entity:
            _fail("E-EVIDENCE-001", "/manifest/entity_identity", "one source entity per canonical pool", canonical)
        entries.append(EntityMapEntry(
            source_id=participant_id, source_version=version, canonical_id=canonical, relation="exact",
        ))
        canonical_to_entity[canonical] = (participant_id, version)
        chebi_by_canonical[canonical] = chebi
    expected_canonical = {
        str(pool["canonical_id"]) for pool in pools
        if str(pool["role"]) in {"state", "currency_buffer"}
    }
    missing = expected_canonical - set(canonical_to_entity)
    extra = set(canonical_to_entity) - expected_canonical
    if missing or extra:
        _fail(
            "E-EVIDENCE-001", "/manifest/entity_identity",
            {"exact_structural_participants": sorted(expected_canonical)},
            {"missing": sorted(missing), "unexpected": sorted(extra)},
        )
    if not buffered:
        _fail(
            "E-EVIDENCE-001", "/reactome/slice/excluded_participants",
            "at least one explicitly buffered participant (the proton)", {},
        )
    entity_map = EntityMapSpec(
        map_version=map_version,
        source_release=STAGE_H_RELEASE,
        entries=tuple(entries),
    )
    return entity_map, canonical_to_entity, chebi_by_canonical, buffered


def _validate_reactome_slice(
    payload: Mapping[str, Any],
    snapshot: ReactomeSnapshot,
) -> dict[str, Any]:
    """Validate the pinned slice plan and return the executable bindings."""

    slice_block = _require_mapping(payload.get("slice"), "/reactome/slice", "slice plan")
    if _require_text(slice_block.get("slice_id"), "/reactome/slice/slice_id", "slice id") != STAGE_H_SLICE_ID:
        _fail("E-EVIDENCE-001", "/reactome/slice/slice_id", STAGE_H_SLICE_ID, slice_block.get("slice_id"))
    if slice_block.get("taxon_id") != STAGE_H_TAXON_ID:
        _fail("E-EVIDENCE-001", "/reactome/slice/taxon_id", STAGE_H_TAXON_ID, slice_block.get("taxon_id"))
    if _require_text(slice_block.get("compartment"), "/reactome/slice/compartment", "compartment") != STAGE_H_COMPARTMENT:
        _fail("E-EVIDENCE-001", "/reactome/slice/compartment", STAGE_H_COMPARTMENT,
              slice_block.get("compartment"))
    state_variables = tuple(
        _require_text(item, f"/reactome/slice/state_variables/{index}", "state id")
        for index, item in enumerate(
            _require_sequence(slice_block.get("state_variables"), "/reactome/slice/state_variables",
                              "state variable", non_empty=True)
        )
    )
    if state_variables != STAGE_H_STATE_IDS:
        _fail("E-EVIDENCE-001", "/reactome/slice/state_variables", STAGE_H_STATE_IDS, state_variables)
    currency = tuple(
        _require_text(item, f"/reactome/slice/currency_buffers/{index}", "buffer id")
        for index, item in enumerate(
            _require_sequence(slice_block.get("currency_buffers", []), "/reactome/slice/currency_buffers",
                              "currency buffer")
        )
    )
    if currency != ("ATP", "ADP", "AMP", "Pi"):
        _fail("E-EVIDENCE-001", "/reactome/slice/currency_buffers", ("ATP", "ADP", "AMP", "Pi"), currency)
    records_by_id = {
        _require_text(record.get("stId"), "/reactome/records/stId", "reaction id"): record
        for record in snapshot.records
    }
    correspondences = _require_sequence(
        slice_block.get("cross_source_correspondence"),
        "/reactome/slice/cross_source_correspondence", "cross-source correspondence", non_empty=True,
    )
    correspondence_by_reaction: dict[str, Mapping[str, Any]] = {}
    for index, item in enumerate(correspondences):
        record = _require_mapping(
            item, f"/reactome/slice/cross_source_correspondence/{index}", "correspondence",
        )
        reaction_id = _require_text(
            record.get("reactome_reaction"),
            f"/reactome/slice/cross_source_correspondence/{index}/reactome_reaction", "reactome reaction",
        )
        correspondence_by_reaction[reaction_id] = record
    executable = _require_sequence(
        slice_block.get("executable_reactions"), "/reactome/slice/executable_reactions",
        "executable reaction", non_empty=True,
    )
    executable_bindings: list[dict[str, Any]] = []
    for index, item in enumerate(executable):
        record = _require_mapping(item, f"/reactome/slice/executable_reactions/{index}", "executable reaction")
        reaction_id = _require_text(record.get("stId"), f"/reactome/slice/executable_reactions/{index}/stId", "reaction id")
        version = _require_text(
            record.get("stIdVersion"), f"/reactome/slice/executable_reactions/{index}/stIdVersion",
            "reaction version",
        )
        source_record = records_by_id.get(reaction_id)
        if source_record is None:
            _fail("E-EVIDENCE-001", f"/reactome/slice/executable_reactions/{reaction_id}",
                  "a pinned snapshot record", None)
        if _text(source_record.get("stIdVersion")) != version:
            _fail(
                "E-EVIDENCE-001", f"/reactome/slice/executable_reactions/{reaction_id}/stIdVersion",
                version, source_record.get("stIdVersion"),
            )
        correspondence = correspondence_by_reaction.get(reaction_id)
        if correspondence is None:
            _fail("E-EVIDENCE-001", f"/reactome/slice/cross_source_correspondence/{reaction_id}",
                  "a directed Rhea cross-reference", None)
        executable_bindings.append({
            "reaction_id": reaction_id,
            "stIdVersion": version,
            "direction": _require_text(source_record.get("direction"),
                                       f"/reactome/records/{reaction_id}/direction", "direction"),
            "rhea_id": _require_text(
                correspondence.get("rhea_directed"),
                f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_directed",
                "Rhea directed id",
            ),
        })
    if tuple(item["reaction_id"] for item in executable_bindings) != STAGE_H_INTERNAL_CHANNEL_IDS:
        _fail(
            "E-EVIDENCE-001", "/reactome/slice/executable_reactions",
            STAGE_H_INTERNAL_CHANNEL_IDS, tuple(item["reaction_id"] for item in executable_bindings),
        )
    evidence_only = _require_sequence(
        slice_block.get("evidence_only_reactions", []), "/reactome/slice/evidence_only_reactions",
        "evidence-only reaction",
    )
    evidence_only_records: list[dict[str, Any]] = []
    for index, item in enumerate(evidence_only):
        record = _require_mapping(
            item, f"/reactome/slice/evidence_only_reactions/{index}", "evidence-only reaction",
        )
        reaction_id = _require_text(
            record.get("stId"), f"/reactome/slice/evidence_only_reactions/{index}/stId", "reaction id",
        )
        if reaction_id in STAGE_H_INTERNAL_CHANNEL_IDS:
            _fail(
                "E-EVIDENCE-001", f"/reactome/slice/evidence_only_reactions/{index}",
                "a record outside the executable flux slice", reaction_id,
            )
        source_record = records_by_id.get(reaction_id)
        if source_record is None or _text(source_record.get("stIdVersion")) != _text(record.get("stIdVersion")):
            _fail(
                "E-EVIDENCE-001", f"/reactome/slice/evidence_only_reactions/{index}/stIdVersion",
                record.get("stIdVersion"), None if source_record is None else source_record.get("stIdVersion"),
            )
        correspondence = correspondence_by_reaction.get(reaction_id)
        if correspondence is None:
            _fail("E-EVIDENCE-001", f"/reactome/slice/cross_source_correspondence/{reaction_id}",
                  "a directed Rhea cross-reference", None)
        evidence_only_records.append({
            "reaction_id": reaction_id,
            "stIdVersion": _require_text(
                record.get("stIdVersion"),
                f"/reactome/slice/evidence_only_reactions/{index}/stIdVersion", "reaction version",
            ),
            "role": _text(record.get("role")),
            "reason": _require_text(
                record.get("reason"), f"/reactome/slice/evidence_only_reactions/{index}/reason", "reason",
            ),
            "rhea_id": _require_text(
                correspondence.get("rhea_directed"),
                f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_directed",
                "Rhea directed id",
            ),
        })
    if tuple(item["reaction_id"] for item in evidence_only_records) != ("R-HSA-70475",):
        _fail(
            "E-EVIDENCE-001", "/reactome/slice/evidence_only_reactions",
            ("R-HSA-70475",), tuple(item["reaction_id"] for item in evidence_only_records),
        )
    return {
        "executable_bindings": tuple(executable_bindings),
        "evidence_only": tuple(evidence_only_records),
    }


def _convert_overlays(
    overlay: StageHKineticOverlay,
    canonical_to_entity: Mapping[str, tuple[str, str]],
) -> tuple[KineticOverlay, ...]:
    """Convert validated H-3a kinetics into the H-1 adapter overlay contract.

    The structural adapter names dynamic variables by their *source entity ID*,
    so state leaves are renamed exactly through the approved entity map; every
    parameter is kept with its declared unit and remains non-trainable.
    """

    converted: list[KineticOverlay] = []
    buffer_ids = set(_BUFFER_PARAMETER_IDS)
    for index, reaction in enumerate(overlay.reactions):
        renamed = _rename_state_nodes(reaction.rate_dag, canonical_to_entity, reaction.reaction_id)
        declared_ids = set(reaction.referenced_parameter_ids) | buffer_ids
        parameters = tuple(
            ParameterSpec(parameter.id, parameter.unit, "positive", trainable=False)
            for parameter in overlay.parameters
            if parameter.id in declared_ids
        )
        evidence = EvidenceRecord(
            evidence_id=f"stage-h-overlay-{overlay.overlay_id}",
            source="Cytoweave Stage H declared synthetic kinetic overlay",
            version=overlay.version,
            evidence_level="synthetic_kinetic_assumption",
            statement=(
                "Declared synthetic demonstration kinetics bound by exact reaction identity; "
                "not measured, not fitted and not derived from a database kinetic payload."
            ),
            metadata={
                "overlay_id": overlay.overlay_id,
                "overlay_digest": overlay.digest,
                "overlay_schema": "cytoweave.stage_h.kinetic_overlay/v1",
                "reaction_assumption": reaction.assumption,
                "declared_synthetic": True,
            },
        )
        converted.append(KineticOverlay(
            overlay_id=overlay.overlay_id,
            reaction_id=reaction.reaction_id,
            reaction_version=reaction.source_version,
            rate_dag=renamed,
            parameters=parameters,
            evidence=evidence,
            assumption=reaction.assumption,
        ))
    return tuple(converted)


def _rename_state_nodes(
    dag: RateDAG,
    canonical_to_entity: Mapping[str, tuple[str, str]],
    reaction_id: str,
) -> RateDAG:
    payload = dag.to_dict()
    for node in payload["nodes"]:
        if node.get("op") != "state":
            continue
        name = node.get("params", {}).get("name")
        if not isinstance(name, str) or name not in canonical_to_entity:
            _fail(
                "E-EVIDENCE-001", f"/overlay/reactions/{reaction_id}/rate_dag",
                "a declared state leaf mapped through the exact entity map", name,
            )
        node["params"]["name"] = canonical_to_entity[name][0]
    return RateDAG.from_dict(payload)


def _rhea_evidence(
    reactome_payload: Mapping[str, Any],
    slice_info: Mapping[str, Any],
    rhea_payload: Mapping[str, Any],
    rhea_records: Sequence[Any],
    entity_map: EntityMapSpec,
    buffered_ids: Mapping[str, str],
    manifest_entity_identity: Mapping[str, Any],
) -> tuple[tuple[Mapping[str, Any], ...], tuple[Mapping[str, Any], ...]]:
    """Cross-check every executable Reactome reaction against its Rhea record."""

    slice_block = _require_mapping(reactome_payload.get("slice"), "/reactome/slice", "slice plan")
    correspondences = _require_sequence(
        slice_block.get("cross_source_correspondence"),
        "/reactome/slice/cross_source_correspondence", "cross-source correspondence", non_empty=True,
    )
    by_reactome: dict[str, Mapping[str, Any]] = {}
    for item in correspondences:
        record = _require_mapping(item, "/reactome/slice/cross_source_correspondence", "correspondence")
        reaction_id = _require_text(record.get("reactome_reaction"),
                                    "/reactome/slice/cross_source_correspondence/reactome_reaction",
                                    "Reactome reaction id")
        by_reactome[reaction_id] = record
    rhea_by_id = {record.reaction_id: record for record in rhea_records}
    rhea_payload_records = {
        _require_text(item.get("reaction_id"), "/rhea/records/reaction_id", "Rhea reaction id"): item
        for item in _require_sequence(rhea_payload.get("records"), "/rhea/records", "Rhea record", non_empty=True)
        if isinstance(item, Mapping)
    }
    rhea_exact: dict[str, str] = {}
    rhea_entity_map = _require_mapping(rhea_payload.get("entity_map"), "/rhea/entity_map", "Rhea entity map")
    for entry in _require_sequence(rhea_entity_map.get("entries"), "/rhea/entity_map/entries", "Rhea map entry"):
        record = _require_mapping(entry, "/rhea/entity_map/entries", "Rhea map entry")
        if _text(record.get("relation")) == "exact":
            rhea_exact[_require_text(record.get("chebi_id"), "/rhea/entity_map/entries/chebi_id", "ChEBI id")] = _require_text(
                record.get("canonical_id"), "/rhea/entity_map/entries/canonical_id", "canonical id",
            )
    cross_correspondence = _require_sequence(
        _require_mapping(manifest_entity_identity, "/manifest/entity_identity", "entity identity")
        .get("cross_source_correspondence", []),
        "/manifest/entity_identity/cross_source_correspondence", "cross-source correspondence",
    )
    non_exact: dict[str, str] = {}
    buffered_chebi: set[str] = set()
    participants = _require_sequence(
        reactome_payload.get("participant_entities"), "/reactome/participant_entities", "participant entity",
    )
    participant_chebi = {
        _require_text(item.get("stId"), "/reactome/participant_entities/stId", "participant id"):
            _require_text(
                _require_mapping(item.get("reference_entity"), "/reactome/participant_entities/reference_entity",
                                 "reference entity").get("chebi_id"),
                "/reactome/participant_entities/chebi_id", "ChEBI id",
            )
        for item in participants if isinstance(item, Mapping)
    }
    for participant_id in buffered_ids:
        if participant_id in participant_chebi:
            buffered_chebi.add(participant_chebi[participant_id])
    for item in cross_correspondence:
        record = _require_mapping(item, "/manifest/entity_identity/cross_source_correspondence", "correspondence")
        relation = _text(record.get("relation"))
        canonical = _text(record.get("canonical_id"))
        rhea_chebi = _text(record.get("rhea_chebi_id"))
        if relation == "excluded_buffered":
            continue
        if relation == "pool_equivalence_not_exact" and canonical and rhea_chebi:
            non_exact[rhea_chebi] = canonical
    entity_by_id = {entry.source_id: entry for entry in entity_map.entries}
    source_to_canonical = {entry.source_id: entry.canonical_id for entry in entity_map.entries}

    executable_bindings = {item["reaction_id"]: item for item in slice_info["executable_bindings"]}
    payload_records = {
        _require_text(record.get("stId"), "/reactome/records/stId", "reaction id"): record
        for record in _require_sequence(reactome_payload.get("records"), "/reactome/records", "Reactome record")
        if isinstance(record, Mapping)
    }
    cross_evidence: list[dict[str, Any]] = []
    for reaction_id, binding in executable_bindings.items():
        correspondence = by_reactome.get(reaction_id)
        if correspondence is None:
            _fail("E-EVIDENCE-001", f"/reactome/slice/cross_source_correspondence/{reaction_id}",
                  "a directed Rhea cross-reference", None)
        rhea_id = _require_text(correspondence.get("rhea_directed"),
                                f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_directed",
                                "Rhea directed id")
        rhea_master = _require_text(correspondence.get("rhea_master"),
                                    f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_master",
                                    "Rhea master id")
        rhea_record = rhea_by_id.get(rhea_id)
        if rhea_record is None:
            _fail("E-EVIDENCE-001", f"/rhea/records/{rhea_id}", "a pinned Rhea record", None)
        raw_record = rhea_payload_records.get(rhea_id)
        if raw_record is None:
            _fail("E-EVIDENCE-001", f"/rhea/records/{rhea_id}", "a raw Rhea record projection", None)
        if rhea_record.master_id != rhea_master:
            _fail("E-EVIDENCE-001", f"/rhea/records/{rhea_id}/master_id", rhea_master, rhea_record.master_id)
        reactome_record = payload_records[reaction_id]
        reactome_direction = _require_text(reactome_record.get("direction"),
                                           f"/reactome/records/{reaction_id}/direction", "direction")
        rhea_direction = rhea_record.direction
        direction_relative = _text(raw_record.get("direction_relative_to_master"))
        direction_agrees = reactome_direction == rhea_direction == "left-to-right"
        if not direction_agrees:
            _fail(
                "E-DIRECTION-001", f"/rhea/records/{rhea_id}/direction",
                {"reactome": "left-to-right", "rhea": "left-to-right"},
                {"reactome": reactome_direction, "rhea": rhea_direction},
                remedy="A direction conflict between the pinned sources is a blocking evidence conflict.",
            )
        reactome_stoichiometry = _reactome_state_stoichiometry(
            reactome_record, entity_by_id, buffered_ids,
        )
        rhea_reactants, rhea_products, used_non_exact = _rhea_state_stoichiometry(
            rhea_record, rhea_exact, non_exact, buffered_chebi,
        )
        equation_agrees = (
            dict(reactome_stoichiometry[0]) == dict(rhea_reactants)
            and dict(reactome_stoichiometry[1]) == dict(rhea_products)
        )
        if not equation_agrees:
            _fail(
                "E-STOICH-001", f"/rhea/records/{rhea_id}/equation",
                {"reactants": dict(reactome_stoichiometry[0]), "products": dict(reactome_stoichiometry[1])},
                {"reactants": dict(rhea_reactants), "products": dict(rhea_products)},
                remedy="Cross-source equation agreement is required for executable coverage.",
            )
        if not bool(raw_record.get("is_chemically_balanced", True)):
            _fail("E-STOICH-001", f"/rhea/records/{rhea_id}/is_chemically_balanced",
                  True, raw_record.get("is_chemically_balanced"))
        if bool(raw_record.get("is_transport", False)):
            _fail("E-COMPARTMENT-001", f"/rhea/records/{rhea_id}/is_transport", False,
                  raw_record.get("is_transport"))
        cross_evidence.append({
            "reactome_reaction": reaction_id,
            "reactome_stIdVersion": binding["stIdVersion"],
            "reactome_direction": reactome_direction,
            "rhea_directed": rhea_id,
            "rhea_master": rhea_record.master_id,
            "rhea_direction": rhea_direction,
            "rhea_direction_relative_to_master": direction_relative,
            "rhea_status": _text(raw_record.get("status")),
            "rhea_equation": rhea_record.equation,
            "direction_agrees": direction_agrees,
            "equation_agrees": equation_agrees,
            "uses_pool_equivalence_not_exact": tuple(sorted(used_non_exact)),
            "reactome_entity_versions": {
                name: entity_by_id[key].source_version
                for name, key in sorted(_state_entity_keys(entity_by_id))
            },
        })
    evidence_only: list[dict[str, Any]] = []
    for record in slice_info["evidence_only"]:
        reaction_id = record["reaction_id"]
        correspondence = by_reactome.get(reaction_id)
        if correspondence is None:
            _fail("E-EVIDENCE-001", f"/reactome/slice/cross_source_correspondence/{reaction_id}",
                  "a directed Rhea cross-reference", None)
        rhea_id = _require_text(correspondence.get("rhea_directed"),
                                f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_directed",
                                "Rhea directed id")
        raw_record = rhea_payload_records.get(rhea_id)
        if raw_record is None:
            _fail("E-EVIDENCE-001", f"/rhea/records/{rhea_id}", "a raw Rhea record projection", None)
        relative = _text(raw_record.get("direction_relative_to_master"))
        if relative != "reverse":
            _fail(
                "E-EVIDENCE-001", f"/rhea/records/{rhea_id}/direction_relative_to_master",
                "reverse for the evidence-only reverse-GPI record", relative,
            )
        evidence_only.append({
            "reactome_reaction": reaction_id,
            "reactome_stIdVersion": record["stIdVersion"],
            "role": record["role"],
            "reason": record["reason"],
            "rhea_directed": rhea_id,
            "rhea_master": _require_text(correspondence.get("rhea_master"),
                                         f"/reactome/slice/cross_source_correspondence/{reaction_id}/rhea_master",
                                         "Rhea master id"),
            "rhea_direction_relative_to_master": relative,
            "evidence_only": True,
        })
    return tuple(cross_evidence), tuple(evidence_only)


def _state_entity_keys(entity_by_id: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    keys = []
    for entry in entity_by_id.values():
        canonical = entry.canonical_id
        if canonical in STAGE_H_STATE_IDS:
            keys.append((canonical, entry.source_id))
    return tuple(sorted(keys))


def _reactome_state_stoichiometry(
    record: Mapping[str, Any],
    entity_by_id: Mapping[str, Any],
    buffered_ids: Mapping[str, str],
) -> tuple[Mapping[str, int], Mapping[str, int]]:
    def side(field_name: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for participant in _require_sequence(record.get(field_name, []),
                                             f"/reactome/records/{record.get('stId')}/{field_name}",
                                             "participant"):
            item = _require_mapping(participant, f"/reactome/records/{record.get('stId')}/{field_name}",
                                    "participant")
            participant_id = _require_text(item.get("stId"),
                                           f"/reactome/records/{record.get('stId')}/{field_name}/stId",
                                           "participant id")
            if participant_id in buffered_ids:
                continue
            entry = entity_by_id.get(participant_id)
            if entry is None:
                _fail("E-EVIDENCE-001", f"/reactome/records/{record.get('stId')}/{field_name}/{participant_id}",
                      "an exact entity-map entry", participant_id)
            counts[entry.canonical_id] = counts.get(entry.canonical_id, 0) + 1
        return counts

    return side("input"), side("output")


def _rhea_state_stoichiometry(
    record: Any,
    rhea_exact: Mapping[str, str],
    non_exact: Mapping[str, str],
    buffered_chebi: set[str],
) -> tuple[Mapping[str, int], Mapping[str, int], tuple[str, ...]]:
    used_non_exact: set[str] = set()

    def side(participants: Sequence[Any]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for participant in participants:
            chebi = participant.chebi_id
            if chebi in buffered_chebi:
                continue
            canonical = rhea_exact.get(chebi)
            if canonical is None:
                canonical = non_exact.get(chebi)
                if canonical is None:
                    _fail(
                        "E-EVIDENCE-001", f"/rhea/records/{record.reaction_id}/participants/{chebi}",
                        "an exact Rhea entity map entry or an explicit non-exact pool equivalence",
                        chebi,
                    )
                used_non_exact.add(chebi)
            counts[canonical] = counts.get(canonical, 0) + participant.coefficient
        return counts

    return side(record.reactants), side(record.products), tuple(sorted(used_non_exact))


def _load_regulation_evidence(
    payload: Mapping[str, Any],
    overlay: StageHKineticOverlay,
    executable_bindings: Mapping[str, Mapping[str, Any]],
    rhea_cross: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    if payload.get("schema") != "cytoweave.stage_h.regulation_evidence/v1":
        _fail("E-EVIDENCE-001", "/regulation_evidence/schema",
              "cytoweave.stage_h.regulation_evidence/v1", payload.get("schema"))
    kinetics = _require_mapping(payload.get("kinetics"), "/regulation_evidence/kinetics", "kinetics statement")
    if kinetics.get("present") is not False or kinetics.get("rate_law_available") is not False:
        _fail(
            "E-EVIDENCE-001", "/regulation_evidence/kinetics",
            {"present": False, "rate_law_available": False},
            {"present": kinetics.get("present"), "rate_law_available": kinetics.get("rate_law_available")},
        )
    licensing = _require_mapping(payload.get("licensing"), "/regulation_evidence/licensing", "licensing")
    if licensing.get("article_text_redistributed") is not False:
        _fail("E-EVIDENCE-001", "/regulation_evidence/licensing/article_text_redistributed", False,
              licensing.get("article_text_redistributed"))
    by_rhea = {item["rhea_directed"]: item for item in rhea_cross}
    edges = _require_sequence(payload.get("edges"), "/regulation_evidence/edges", "regulation edge", non_empty=True)
    summaries: list[dict[str, Any]] = []
    pmids: set[int] = set()
    for index, edge in enumerate(edges):
        record = _require_mapping(edge, f"/regulation_evidence/edges/{index}", "regulation edge")
        edge_id = _require_text(record.get("edge_id"), f"/regulation_evidence/edges/{index}/edge_id", "edge id")
        target = _require_mapping(record.get("target"), f"/regulation_evidence/edges/{index}/target", "target")
        reaction_id = _require_text(target.get("reaction_id"),
                                    f"/regulation_evidence/edges/{index}/target/reaction_id", "reaction id")
        binding = executable_bindings.get(reaction_id)
        if binding is None:
            _fail("E-EVIDENCE-001", f"/regulation_evidence/edges/{index}/target/reaction_id",
                  "an executable reaction of the slice", reaction_id)
        if _text(target.get("stIdVersion")) != binding["stIdVersion"]:
            _fail("E-EVIDENCE-001", f"/regulation_evidence/edges/{index}/target/stIdVersion",
                  binding["stIdVersion"], target.get("stIdVersion"))
        rhea_id = _text(target.get("rhea_directed"))
        if rhea_id and rhea_id not in by_rhea:
            _fail("E-EVIDENCE-001", f"/regulation_evidence/edges/{index}/target/rhea_directed",
                  "a cross-checked Rhea directed id", rhea_id)
        if record.get("executable_rate_law") is not False:
            _fail("E-EVIDENCE-001", f"/regulation_evidence/edges/{index}/executable_rate_law", False,
                  record.get("executable_rate_law"))
        if _text(record.get("kinetic_parameters")) != "absent":
            _fail("E-EVIDENCE-001", f"/regulation_evidence/edges/{index}/kinetic_parameters", "absent",
                  record.get("kinetic_parameters"))
        review = _require_mapping(record.get("review"), f"/regulation_evidence/edges/{index}/review", "review")
        status = _require_text(review.get("status"), f"/regulation_evidence/edges/{index}/review/status",
                               "review status")
        evidence = _require_sequence(record.get("evidence"), f"/regulation_evidence/edges/{index}/evidence",
                                     "evidence citation", non_empty=True)
        edge_pmids = []
        for citation_index, citation in enumerate(evidence):
            item = _require_mapping(citation,
                                    f"/regulation_evidence/edges/{index}/evidence/{citation_index}",
                                    "citation")
            pmid = item.get("pmid")
            if isinstance(pmid, bool) or not isinstance(pmid, int):
                _fail("E-EVIDENCE-001",
                      f"/regulation_evidence/edges/{index}/evidence/{citation_index}/pmid",
                      "an integer PMID", pmid)
            if _text(item.get("locator")) == "":
                _fail("E-EVIDENCE-001",
                      f"/regulation_evidence/edges/{index}/evidence/{citation_index}/locator",
                      "a curated locator", item.get("locator"))
            edge_pmids.append(pmid)
            pmids.add(pmid)
        regulator = _require_mapping(record.get("regulator"), f"/regulation_evidence/edges/{index}/regulator",
                                     "regulator")
        summaries.append({
            "edge_id": edge_id,
            "reaction_id": reaction_id,
            "reaction_version": binding["stIdVersion"],
            "rhea_directed": rhea_id,
            "regulator_canonical_id": _text(regulator.get("canonical_id")),
            "regulator_chebi_id": _text(regulator.get("chebi_id")),
            "effect": _text(record.get("effect")),
            "mechanism_class": _text(record.get("mechanism_class")),
            "evidence_pmids": tuple(edge_pmids),
            "review_status": status,
            "executable_rate_law": False,
            "kinetic_parameters": "absent",
        })
    if len(summaries) != 4:
        _fail("E-EVIDENCE-001", "/regulation_evidence/edges", "the four reviewed regulation edges",
              len(summaries))
    provenance = overlay.provenance
    declared_pmids = provenance.get("literature_pmids", ()) if isinstance(provenance, Mapping) else ()
    if not isinstance(declared_pmids, (list, tuple)) or set(declared_pmids) != pmids:
        _fail(
            "E-EVIDENCE-001", "/overlay/provenance/literature_pmids",
            tuple(sorted(pmids)), declared_pmids,
            remedy="The overlay must cite exactly the reviewed regulation evidence PMIDs as metadata.",
        )
    return tuple(summaries)


def load_stage_h_structure(fixture_dir: str | Path | None = None) -> StageHStructure:
    """Load, validate and adapt the pinned Stage H-2 structure and H-3a overlay.

    Every digest is checked against the reviewed fixture manifest before any
    adapter is called.  The proton is declared as an explicit buffered
    participant (it is never mapped and never becomes a state), the reverse-GPI
    Reactome/Rhea record is retained as evidence-only, and the adapter must
    produce a validated structural module or the load fails.
    """

    root = Path(fixture_dir) if fixture_dir is not None else default_stage_h_fixture_dir()
    if not root.is_dir():
        _fail("E-REF-001", "/fixture_dir", "a readable Stage H fixture directory", str(root),
              remedy="Pass the committed tests/fixtures/stage_h_human_glycolysis directory.")
    manifest_path = root / "snapshot.json"
    try:
        manifest_raw = manifest_path.read_bytes()
    except OSError as exc:
        _fail("E-REF-001", "/manifest", "a readable fixture manifest", str(manifest_path), remedy=str(exc))
    manifest_digest = _sha256_bytes(manifest_raw)
    manifest = _read_json(manifest_path, "manifest")
    manifest_info = _validate_manifest(manifest, manifest_digest, root)

    reactome_payload = _read_json(root / "reactome_snapshot.json", "reactome_snapshot")
    reactome_digest = manifest_info["files"]["reactome_snapshot.json"]["sha256"]
    reactome = _load_reactome(reactome_payload, root / "reactome_snapshot.json", reactome_digest)
    slice_info = _validate_reactome_slice(reactome_payload, reactome)

    entity_map, canonical_to_entity, chebi_by_canonical, buffered = _build_entity_map(
        manifest_info, reactome_payload,
    )
    entity_by_id = {entry.source_id: entry for entry in entity_map.entries}

    rhea_payload = _read_json(root / "rhea_snapshot.json", "rhea_snapshot")
    rhea_files = manifest_info["files"]["rhea_snapshot.json"]
    rhea_release = _require_text(rhea_payload.get("release"), "/rhea/release", "Rhea release")
    if rhea_release != STAGE_H_RHEA_RELEASE:
        _fail("E-EVIDENCE-001", "/rhea/release", STAGE_H_RHEA_RELEASE, rhea_release)
    rhea = load_rhea_snapshot(
        root / "rhea_snapshot.json",
        expected_release=rhea_release,
        expected_digest=rhea_files["sha256"],
    )
    rhea_cross, rhea_evidence_only = _rhea_evidence(
        reactome_payload, slice_info, rhea_payload, rhea.records, entity_map, buffered,
        manifest_info["entity_identity"],
    )

    regulation_payload = _read_json(root / "regulation_evidence.json", "regulation_evidence")
    regulation_digest = manifest_info["files"]["regulation_evidence.json"]["sha256"]
    overlay = load_overlay(root / "kinetic_overlay.json")
    _validate_overlay_binding_material(
        overlay, slice_info, entity_map, rhea_cross, manifest_info["source_digests"], manifest_digest,
    )
    regulation_edges = _load_regulation_evidence(
        regulation_payload, overlay,
        {item["reaction_id"]: item for item in slice_info["executable_bindings"]},
        rhea_cross,
    )

    converted = _convert_overlays(overlay, canonical_to_entity)
    executable_ids = tuple(item["reaction_id"] for item in slice_info["executable_bindings"])
    filtered_records = tuple(
        record for record in reactome.records if _text(record.get("stId")) in executable_ids
    )
    if len(filtered_records) != len(executable_ids):
        _fail("E-EVIDENCE-001", "/reactome/records",
              {"executable_records": list(executable_ids)},
              [record.get("stId") for record in filtered_records])
    filtered = ReactomeSnapshot(
        release=reactome.release,
        records=filtered_records,
        retrieved_at=reactome.retrieved_at,
        source_url=reactome.source_url,
        snapshot_digest=reactome.snapshot_digest,
        projection=reactome.projection,
    )
    reactome_result = adapt_reactome_snapshot(
        filtered,
        module_id=STAGE_H_MODULE_ID,
        module_version=STAGE_H_MODULE_VERSION,
        entity_map=entity_map,
        kinetic_overlays=converted,
        variable_unit="mM",
        time_unit="s",
        owner=STAGE_H_OWNER,
        buffered_participants=buffered,
    )
    if reactome_result.module is None:
        blocking = tuple(
            (item.code, item.path) for item in reactome_result.report.blocking_conflicts
        )
        _fail(
            "E-EVIDENCE-001", "/reactome/module",
            "an adapted, validated structural module",
            blocking,
            remedy="The executable slice requires exact entity identity and complete overlay coverage.",
        )
    _validate_structural_module(reactome_result, entity_map, buffered, slice_info)

    structure = StageHStructure(
        fixture_dir=str(root),
        manifest_digest=manifest_digest,
        fixture_name=STAGE_H_FIXTURE_NAME,
        slice_id=STAGE_H_SLICE_ID,
        organism=STAGE_H_ORGANISM,
        taxon_id=STAGE_H_TAXON_ID,
        compartment=STAGE_H_COMPARTMENT,
        reactome_snapshot_digest=reactome.snapshot_digest,
        reactome_release=reactome.release,
        entity_map=entity_map,
        reactome_result=reactome_result,
        overlay=overlay,
        rhea_snapshot_digest=rhea.snapshot_digest,
        rhea_release=rhea.release,
        rhea_cross_evidence=rhea_cross,
        rhea_evidence_only=rhea_evidence_only,
        regulation_evidence_digest=regulation_digest,
        regulation_edges=regulation_edges,
        evidence_only_records=slice_info["evidence_only"],
        buffered_participants=buffered,
        excluded_participants=tuple(
            _require_mapping(item, "/reactome/slice/excluded_participants", "excluded participant")
            for item in _require_sequence(
                _require_mapping(reactome_payload.get("slice"), "/reactome/slice", "slice plan")
                .get("excluded_participants", []),
                "/reactome/slice/excluded_participants", "excluded participant",
            )
        ),
        canonical_to_entity=canonical_to_entity,
        chebi_by_canonical=chebi_by_canonical,
        executable_reaction_bindings=tuple(dict(item) for item in slice_info["executable_bindings"]),
        manifest_readiness=manifest_info["readiness"],
        source_digests=MappingProxyType(dict(manifest_info["source_digests"])),
        unmapped_canonical_pools=tuple(sorted(
            str(pool["canonical_id"]) for pool in manifest_info["pools"]
            if str(pool["canonical_id"]) not in canonical_to_entity
        )),
        pinned_reactome_record_count=len(reactome.records),
    )
    return structure


def _rhea_id_for(rhea_cross: Sequence[Mapping[str, Any]], reaction_id: str) -> str:
    for item in rhea_cross:
        if item.get("reactome_reaction") == reaction_id:
            return str(item["rhea_directed"])
    _fail("E-REF-001", f"/rhea/cross_evidence/{reaction_id}", "a cross-checked Rhea id", None)


def _load_reactome(payload: Mapping[str, Any], path: Path, expected_digest: str) -> ReactomeSnapshot:
    release = _require_text(
        _require_mapping(payload.get("source"), "/reactome/source", "source").get("release"),
        "/reactome/source/release", "Reactome release",
    )
    if release != STAGE_H_RELEASE:
        _fail("E-EVIDENCE-001", "/reactome/source/release", STAGE_H_RELEASE, release)
    return load_reactome_snapshot(path, expected_release=release, expected_digest=expected_digest)


def _validate_structural_module(
    result: ReactomeAdaptationResult,
    entity_map: EntityMapSpec,
    buffered: Mapping[str, str],
    slice_info: Mapping[str, Any],
) -> None:
    module = result.module
    if module is None:
        _fail("E-EVIDENCE-001", "/module", "an adapted structural module", None)
    model = module.model
    expected_states = {entry.source_id for entry in entity_map.entries}
    if model.state_order != tuple(sorted(expected_states)):
        _fail(
            "E-EVIDENCE-001", "/module/model/state_order",
            tuple(sorted(expected_states)), model.state_order,
            remedy="Every exact-mapped participant is one dynamic state; no silent deletion is allowed.",
        )
    if set(buffered) & set(model.state_order):
        _fail("E-EVIDENCE-001", "/module/model/state_order",
              "buffered participants outside the dynamic state order",
              tuple(sorted(set(buffered) & set(model.state_order))))
    report = result.report
    if tuple(item.participant_id for item in report.buffered_participants) != tuple(sorted(buffered)):
        _fail(
            "E-EVIDENCE-001", "/module/report/buffered_participants",
            tuple(sorted(buffered)), tuple(item.participant_id for item in report.buffered_participants),
        )
    if module.validation.get("database_kinetics_claimed") is not False:
        _fail("E-EVIDENCE-001", "/module/validation/database_kinetics_claimed", False,
              module.validation.get("database_kinetics_claimed"))
    expected_channels = {item["reaction_id"] for item in slice_info["executable_bindings"]}
    if set(model.channel_order) != expected_channels:
        _fail("E-EVIDENCE-001", "/module/model/channel_order",
              tuple(sorted(expected_channels)), model.channel_order)


def _validate_overlay_binding_material(
    overlay: StageHKineticOverlay,
    slice_info: Mapping[str, Any],
    entity_map: EntityMapSpec,
    rhea_cross: Sequence[Mapping[str, Any]],
    source_digests: Mapping[str, Any],
    manifest_digest: str,
) -> None:
    """Require exact overlay coverage for the declared structure identity."""

    if entity_map.source != "Reactome" or entity_map.source_release != STAGE_H_RELEASE:
        _fail(
            "E-OVERLAY-001", "/entity_map",
            {"source": "Reactome", "source_release": STAGE_H_RELEASE},
            {"source": entity_map.source, "source_release": entity_map.source_release},
        )
    if overlay.source_release != STAGE_H_RELEASE:
        _fail("E-OVERLAY-001", "/overlay/source_release", STAGE_H_RELEASE, overlay.source_release)
    if tuple(overlay.state_ids) != STAGE_H_STATE_IDS:
        _fail("E-OVERLAY-001", "/overlay/state_ids", STAGE_H_STATE_IDS, overlay.state_ids)
    if tuple(overlay.buffer_parameter_ids) != tuple(sorted(_BUFFER_PARAMETER_IDS)):
        _fail(
            "E-OVERLAY-001", "/overlay/parameters/buffer",
            tuple(sorted(_BUFFER_PARAMETER_IDS)), overlay.buffer_parameter_ids,
        )
    parameter_ids = [parameter.id for parameter in overlay.parameters]
    if len(set(parameter_ids)) != len(parameter_ids):
        _fail("E-OVERLAY-001", "/overlay/parameters", "unique parameter ids", sorted(parameter_ids))
    reaction_ids = [reaction.reaction_id for reaction in overlay.reactions]
    if len(set(reaction_ids)) != len(reaction_ids):
        _fail(
            "E-OVERLAY-001", "/overlay/reactions", "exactly one kinetics record per reaction id",
            sorted(reaction_ids),
            remedy="Duplicate overlay coverage is an explicit ambiguity error, never silently collapsed.",
        )
    expected = {item["reaction_id"]: item for item in slice_info["executable_bindings"]}
    actual = {reaction.reaction_id: reaction for reaction in overlay.reactions}
    if set(actual) != set(expected):
        _fail(
            "E-OVERLAY-001", "/overlay/reactions",
            {"exactly_covered": sorted(expected)},
            {"covered": sorted(actual), "missing": sorted(set(expected) - set(actual)),
             "unexpected": sorted(set(actual) - set(expected))},
        )
    rhea_by_reaction = {item["reactome_reaction"]: item["rhea_directed"] for item in rhea_cross}
    for reaction_id, binding in expected.items():
        reaction = actual[reaction_id]
        if reaction.source != "Reactome" or reaction.source_version != binding["stIdVersion"]:
            _fail(
                "E-OVERLAY-001", f"/overlay/reactions/{reaction_id}",
                {"source": "Reactome", "source_version": binding["stIdVersion"]},
                {"source": reaction.source, "source_version": reaction.source_version},
            )
        if reaction.direction != binding["direction"]:
            _fail("E-DIRECTION-001", f"/overlay/reactions/{reaction_id}/direction",
                  binding["direction"], reaction.direction)
        if reaction.rhea_id != rhea_by_reaction.get(reaction_id):
            _fail("E-OVERLAY-001", f"/overlay/reactions/{reaction_id}/rhea_id",
                  rhea_by_reaction.get(reaction_id), reaction.rhea_id)
    provenance = overlay.provenance
    declared_digests = provenance.get("source_digests") if isinstance(provenance, Mapping) else None
    if not isinstance(declared_digests, Mapping):
        _fail("E-EVIDENCE-001", "/overlay/provenance/source_digests",
              "a file-digest declaration", declared_digests)
    if not isinstance(source_digests, Mapping):
        _fail("E-EVIDENCE-001", "/overlay/provenance/source_digests",
              "the reviewed fixture digest declaration", type(source_digests).__name__)
    expected_digests = {
        "snapshot.json": manifest_digest,
        **{name: str(source_digests[name]) for name in _MANIFEST_FILES},
    }
    for name, digest in expected_digests.items():
        if declared_digests.get(name) != digest:
            _fail(
                "E-EVIDENCE-001", f"/overlay/provenance/source_digests/{name}", digest,
                declared_digests.get(name),
                remedy="The overlay must be built against exactly the reviewed fixture bytes.",
            )
    if not bool(provenance.get("declared_synthetic", False)):
        _fail("E-OVERLAY-001", "/overlay/provenance/declared_synthetic", True,
              provenance.get("declared_synthetic"))


# ---------------------------------------------------------------------------
# Model construction


def _project_propensity_unit(dag: RateDAG) -> tuple[RateDAG, str]:
    """Project a rate-DAG output unit to the scalar-ODE propensity unit.

    Only the declared output-node unit label changes; node set, operations,
    numeric parameters and evaluation are unchanged.  Returns the projected DAG
    and the original declared output unit for the audit report.
    """

    payload = dag.to_dict()
    output_id = payload["output"]
    original_unit = ""
    for node in payload["nodes"]:
        if node.get("id") == output_id:
            original_unit = _require_text(node.get("unit"), "/model/channels/rate_dag/output/unit",
                                          "declared rate unit")
            node["unit"] = STAGE_H_EXECUTABLE_PROPENSITY_UNIT
    if not original_unit:
        _fail("E-SCHEMA-001", "/model/channels/rate_dag/output", "a declared output node", output_id)
    return RateDAG.from_dict(payload), original_unit


def _validated_overlay(
    structure: StageHStructure,
    overlay: StageHKineticOverlay | None,
) -> StageHKineticOverlay:
    if overlay is None:
        _fail(
            "E-OVERLAY-001", "/overlay",
            "an explicitly declared kinetic overlay; no default rate is ever supplied",
            None,
            remedy="Load the reviewed H-3a overlay; missing kinetics keep the slice non-executable.",
        )
    if not isinstance(overlay, StageHKineticOverlay):
        _fail("E-OVERLAY-001", "/overlay", "a StageHKineticOverlay", type(overlay).__name__)
    if overlay.digest != structure.overlay_digest:
        _fail(
            "E-OVERLAY-001", "/overlay/digest", structure.overlay_digest, overlay.digest,
            remedy="An overlay change changes its digest; a mismatched overlay is never silently reused.",
        )
    if not structure.structure_ready:
        _fail(
            "E-EVIDENCE-001", "/structure",
            "an adapted, validated structural module",
            {"module_ready": structure.module_ready, "structure_ready": structure.structure_ready},
        )
    _validate_overlay_binding_material(
        overlay,
        {"executable_bindings": structure.executable_reaction_bindings},
        structure.entity_map,
        structure.rhea_cross_evidence,
        structure.source_digests,
        structure.manifest_digest,
    )
    return overlay


def _structure_state_stoichiometry(
    structure: StageHStructure,
    reaction_id: str,
) -> tuple[Mapping[str, int], Mapping[str, int]]:
    """Read the adapted structural stoichiometry over the four *state* pools.

    The structural module still carries ATP/ADP as dynamic variables; the reduced
    executable model fixes them as buffered parameters, so only the four canonical
    state pools are compared here.  Anything else is a blocking structure error.
    """

    module = structure.module
    if module is None:
        _fail("E-EVIDENCE-001", "/module", "an adapted structural module", None)
    channel = None
    for candidate in module.model.channels:
        if isinstance(candidate, ReactionSpec) and candidate.id == reaction_id:
            channel = candidate
            break
    if channel is None:
        _fail("E-REF-001", f"/module/channels/{reaction_id}", "a declared structural reaction", None)
    source_to_canonical = {
        entry.source_id: entry.canonical_id for entry in structure.entity_map.entries
    }

    def convert(stoichiometry: Mapping[str, int]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for source_id, coefficient in stoichiometry.items():
            canonical = source_to_canonical.get(source_id)
            if canonical is None:
                _fail(
                    "E-EVIDENCE-001", f"/module/channels/{reaction_id}",
                    "an exact-mapped structural participant", source_id,
                )
            if canonical not in STAGE_H_STATE_IDS:
                continue
            counts[canonical] = counts.get(canonical, 0) + int(coefficient)
        return counts

    return convert(channel.reactants), convert(channel.products)


def _state_entity_metadata(structure: StageHStructure, canonical_id: str) -> Mapping[str, Any]:
    source_id, source_version = structure.canonical_to_entity[canonical_id]
    return {
        "canonical_id": canonical_id,
        "chebi_id": structure.chebi_by_canonical[canonical_id],
        "reactome": {"stId": source_id, "stIdVersion": source_version},
    }


def _boundary_rate_dags() -> tuple[RateDAG, RateDAG]:
    from .rates import RateNode

    source_dag = RateDAG(
        (RateNode("j_glucose_in", "parameter", {"name": "j_glucose_in"}, (), STAGE_H_EXECUTABLE_PROPENSITY_UNIT),),
        "j_glucose_in",
    )
    sink_dag = RateDAG((
        RateNode("k_sink", "parameter", {"name": "k_sink"}, (), "1/s"),
        RateNode("f16bp", "state", {"name": "F16BP"}, (), "mM"),
        RateNode("sink_rate", "mul", {}, ("k_sink", "f16bp"), STAGE_H_EXECUTABLE_PROPENSITY_UNIT),
    ), "sink_rate")
    return source_dag, sink_dag


def build_stage_h_model(
    structure: StageHStructure,
    overlay: StageHKineticOverlay | None = None,
) -> ModelSpec:
    """Build the declared four-state executable model from structure + overlay.

    Missing, mismatched or incomplete overlays are rejected (``E-OVERLAY-001``);
    a structure that did not adapt is rejected (``E-EVIDENCE-001``).  No reaction,
    buffer level, boundary or rate value is invented here: internal stoichiometry
    is read back from the adapted structural module, kinetic parameters come from
    the validated overlay, and the two boundary channels are the explicit H-3b
    declarations.
    """

    if not isinstance(structure, StageHStructure):
        _fail("E-SCHEMA-001", "/structure", "a StageHStructure", type(structure).__name__)
    declared_overlay = _validated_overlay(structure, overlay)
    _validate_overlay_internal_consistency(declared_overlay, structure)

    entities = tuple(
        EntitySpec(
            id=state_id,
            kind="small_molecule",
            name=state_id,
            compartment=structure.compartment,
            metadata=_state_entity_metadata(structure, state_id),
            provenance=({"source": "Reactome", "release": structure.reactome_release},),
        )
        for state_id in STAGE_H_STATE_IDS
    )
    variables = tuple(
        VariableSpec(
            id=state_id,
            entity_id=state_id,
            role="state",
            owner=STAGE_H_OWNER,
            axes=(),
            shape=(),
            unit="mM",
            domain="nonnegative_real",
        )
        for state_id in STAGE_H_STATE_IDS
    )
    parameters = tuple(
        ParameterSpec(
            id=parameter.id,
            unit=parameter.unit,
            domain="positive",
            trainable=False,
            bounds=(0.0, None),
        )
        for parameter in sorted(declared_overlay.parameters, key=lambda item: item.id)
    ) + (
        ParameterSpec("j_glucose_in", "mM/s", "positive", trainable=False, bounds=(0.0, None)),
        ParameterSpec("k_sink", "1/s", "positive", trainable=False, bounds=(0.0, None)),
    )

    channels: list[ReactionSpec] = []
    unit_projection: dict[str, dict[str, Any]] = {}
    for index, reaction_id in enumerate(STAGE_H_INTERNAL_CHANNEL_IDS):
        reaction = declared_overlay.reaction(reaction_id)
        structural = _structure_state_stoichiometry(structure, reaction_id)
        declared = STAGE_H_INTERNAL_STOICHIOMETRY[reaction_id]
        if dict(structural[0]) != dict(declared[0]) or dict(structural[1]) != dict(declared[1]):
            _fail(
                "E-STOICH-001", f"/structure/channels/{reaction_id}",
                {"reactants": dict(declared[0]), "products": dict(declared[1])},
                {"reactants": dict(structural[0]), "products": dict(structural[1])},
                remedy="The reduced state stoichiometry must be read from the adapted structure, not guessed.",
            )
        rate_dag, original_unit = _project_propensity_unit(reaction.rate_dag)
        unit_projection[reaction_id] = {
            "overlay_output_unit": original_unit,
            "executable_propensity_unit": STAGE_H_EXECUTABLE_PROPENSITY_UNIT,
            "numeric_scale": 1.0,
            "reference_concentration": STAGE_H_REFERENCE_CONCENTRATION,
        }
        channels.append(ReactionSpec(
            id=reaction_id,
            reactants=dict(declared[0]),
            products=dict(declared[1]),
            rate_dag=rate_dag,
            compartment=structure.compartment,
            evidence={
                "structure_source": "Reactome",
                "structure_version": reaction.source_version,
                "structure_release": structure.reactome_release,
                "structure_direction": reaction.direction,
                "rhea_directed": reaction.rhea_id,
                "kinetic_overlay_id": declared_overlay.overlay_id,
                "kinetic_overlay_digest": declared_overlay.digest,
                "kinetic_evidence_class": "declared_synthetic",
                "kinetic_assumption": reaction.assumption,
                "external_buffers": tuple(sorted(declared_overlay.buffer_parameter_ids)),
                "stoichiometry_basis": "adapted structural module (four state pools)",
            },
            provenance=(
                {"role": "structure", "source": "Reactome", "version": reaction.source_version,
                 "release": structure.reactome_release},
                {"role": "kinetics", "source": "declared_synthetic_overlay",
                 "overlay_id": declared_overlay.overlay_id,
                 "overlay_digest": declared_overlay.digest},
            ),
        ))
    source_dag, sink_dag = _boundary_rate_dags()
    channels.append(ReactionSpec(
        id=STAGE_H_BOUNDARY_SOURCE_ID,
        reactants={},
        products={"Glc": 1},
        rate_dag=source_dag,
        compartment=structure.compartment,
        evidence={
            "role": "boundary_source",
            "state": "Glc",
            "parameter": "j_glucose_in",
            "unit": "mM/s",
            "declared_value_is_observed_data": False,
            "excluded_from_conserved_claim": True,
        },
        provenance=({"role": "boundary", "owner": STAGE_H_OWNER, "kind": "explicit_source"},),
    ))
    channels.append(ReactionSpec(
        id=STAGE_H_BOUNDARY_SINK_ID,
        reactants={"F16BP": 1},
        products={},
        rate_dag=sink_dag,
        compartment=structure.compartment,
        evidence={
            "role": "boundary_sink",
            "state": "F16BP",
            "parameter": "k_sink",
            "unit": "1/s",
            "rate_law": "k_sink * F16BP",
            "declared_value_is_observed_data": False,
            "excluded_from_conserved_claim": True,
        },
        provenance=({"role": "boundary", "owner": STAGE_H_OWNER, "kind": "explicit_sink"},),
    ))
    constraint = positivity(
        "stage_h_nonnegative_states",
        hardness=Hardness.HARD,
        variables=STAGE_H_STATE_IDS,
        tolerance=0.0,
        provenance=(
            "declared non-negative concentration states of the Stage H-3b HK -> PFK slice; "
            "checked on the executed trajectory, never assumed"
        ),
    )
    model = ModelSpec(
        blocks=(ModelBlock(
            id=STAGE_H_OWNER,
            variables=STAGE_H_STATE_IDS,
            contributions=tuple(channel.id for channel in channels),
            provenance=({"stage": "H-3b", "slice_id": structure.slice_id},),
        ),),
        entities=entities,
        variables=variables,
        parameters=parameters,
        channels=tuple(channels),
        constraints=(constraint,),
        provenance=(
            {"role": "structure", "fixture": structure.fixture_name,
             "manifest_digest": structure.manifest_digest,
             "reactome_snapshot_digest": structure.reactome_snapshot_digest,
             "structure_digest": structure.structure_digest},
            {"role": "kinetics", "overlay_id": declared_overlay.overlay_id,
             "overlay_digest": declared_overlay.digest,
             "evidence_class": "declared_synthetic"},
            {"role": "unit_projection", "projection": unit_projection,
             "reason": "the scalar ODE core requires a per-time propensity output unit; "
                       "only the declared unit label is projected, numeric values are unchanged",
             "reference_concentration": STAGE_H_REFERENCE_CONCENTRATION},
            {"role": "boundary", "source": STAGE_H_BOUNDARY_SOURCE_ID,
             "sink": STAGE_H_BOUNDARY_SINK_ID,
             "excluded_from_conserved_claim": True},
        ),
        state_order=STAGE_H_STATE_IDS,
        channel_order=tuple(channel.id for channel in channels),
    )
    return model


#: Constant alias used in the audit projection (kept separate for readability).
STAGE_H_EXECUTABLE_PROPENSITY_UNIT = STAGE_H_EXECUTABLE_PROPENSITY_UNIT


def _validate_overlay_internal_consistency(
    overlay: StageHKineticOverlay,
    structure: StageHStructure,
) -> None:
    if overlay.variable_unit != "mM" or overlay.time_unit != "s":
        _fail(
            "E-OVERLAY-001", "/overlay/units",
            {"variable_unit": "mM", "time_unit": "s"},
            {"variable_unit": overlay.variable_unit, "time_unit": overlay.time_unit},
        )
    declared = {parameter.id for parameter in overlay.parameters}
    expected_parameters = set(_BUFFER_PARAMETER_IDS) | {
        parameter_id
        for reaction in overlay.reactions
        for parameter_id in reaction.referenced_parameter_ids
    }
    missing = expected_parameters - declared
    if missing:
        _fail("E-OVERLAY-001", "/overlay/parameters", "every referenced parameter", sorted(missing))
    for state_id in STAGE_H_STATE_IDS:
        if state_id not in structure.canonical_to_entity:
            _fail(
                "E-EVIDENCE-001", "/structure/entity_map",
                f"an exact entity-map entry for state {state_id!r}", sorted(structure.canonical_to_entity),
            )


# ---------------------------------------------------------------------------
# Problem construction


def _resolve_initial(initial: Mapping[str, Any] | None) -> dict[str, float]:
    values = dict(STAGE_H_DEFAULT_INITIAL if initial is None else initial)
    if not isinstance(values, Mapping):
        _fail("E-SCHEMA-001", "/initial", "a mapping of state ids to values", type(values).__name__,
              stage="problem")
    expected = set(STAGE_H_STATE_IDS)
    unknown = set(values) - expected
    missing = expected - set(values)
    if unknown or missing:
        _fail(
            "E-SCHEMA-001", "/initial", {"state_ids": list(STAGE_H_STATE_IDS)},
            {"unknown": sorted(unknown), "missing": sorted(missing)}, stage="problem",
        )
    return {state_id: _finite_nonnegative(values[state_id], f"/initial/{state_id}")
            for state_id in STAGE_H_STATE_IDS}


def _resolve_buffer_levels(
    overlay: StageHKineticOverlay,
    buffer_levels: Mapping[str, Any] | None,
) -> dict[str, float]:
    declared = {parameter.id: parameter.value for parameter in overlay.parameters if parameter.role == "buffer"}
    if set(declared) != set(_BUFFER_PARAMETER_IDS):
        _fail("E-OVERLAY-001", "/overlay/parameters", "exactly the four declared buffer parameters",
              sorted(declared), stage="problem")
    if buffer_levels is None:
        return dict(declared)
    if not isinstance(buffer_levels, Mapping):
        _fail("E-SCHEMA-001", "/buffer_levels", "a mapping of buffer parameter ids to values",
              type(buffer_levels).__name__, stage="problem")
    unknown = set(buffer_levels) - set(_BUFFER_PARAMETER_IDS)
    if unknown:
        _fail("E-REF-001", "/buffer_levels", "declared buffer parameter ids", sorted(unknown),
              stage="problem")
    levels = dict(declared)
    for parameter_id, value in buffer_levels.items():
        levels[parameter_id] = _finite_positive(value, f"/buffer_levels/{parameter_id}")
    return levels


def _resolve_time(
    time_span: Sequence[float] | None,
    output_grid: Sequence[float] | None,
) -> tuple[tuple[float, float], tuple[float, ...]]:
    span = tuple(STAGE_H_DEFAULT_TIME_SPAN) if time_span is None else tuple(time_span)
    if len(span) != 2 or any(
        isinstance(item, bool) or not isinstance(item, numbers.Real) or not math.isfinite(float(item))
        for item in span
    ) or float(span[0]) >= float(span[1]):
        _fail("E-TIME-001", "/time_span", "a finite (t0, t1) with t0 < t1", span, stage="problem")
    span = (float(span[0]), float(span[1]))
    if output_grid is None:
        count = STAGE_H_DEFAULT_OUTPUT_SLICES
        grid = tuple(span[0] + (span[1] - span[0]) * index / (count - 1) for index in range(count))
    else:
        grid = tuple(output_grid)
    if len(grid) < 3:
        _fail("E-TIME-001", "/output_grid",
              "at least three output times for the numerical balance check", len(grid), stage="problem")
    previous = None
    for index, item in enumerate(grid):
        if isinstance(item, bool) or not isinstance(item, numbers.Real) or not math.isfinite(float(item)):
            _fail("E-NUM-001", f"/output_grid/{index}", "a finite output time", item, stage="problem")
        value = float(item)
        if previous is not None and not previous < value:
            _fail("E-TIME-001", f"/output_grid/{index}", "a strictly increasing output grid", value,
                  stage="problem")
        if not span[0] <= value <= span[1]:
            _fail("E-TIME-001", f"/output_grid/{index}", f"a time within {span}", value, stage="problem")
        previous = value
    return span, tuple(float(item) for item in grid)


def _buffer_closure_approximation(structure: StageHStructure) -> ApproximationRecord:
    return ApproximationRecord(
        id="stage-h-buffer-closure",
        source_model="Reactome release 98 structure plus the declared synthetic overlay",
        source_level="structure",
        target_level="executable_ode",
        assumptions=(
            "ATP, ADP, AMP and Pi are fixed buffered parameters (mM) of the declared overlay",
            "no dynamic adenylate, phosphate or proton homeostasis is modelled",
            "buffer values are declared-synthetic demonstration levels, not measurements",
            "the closure is only valid on the declared short demonstration window",
        ),
        dropped_terms=(
            "dynamic ATP/ADP/AMP/Pi mass balances",
            "adenylate kinase and energy charge regulation",
            "phosphate and proton (pH) homeostasis",
        ),
        validity_domain="declared short-time-scale demonstration window; no homeostasis or steady-state claim",
        tolerance="not_applicable (fixed-parameter closure, no numerical error bound claimed)",
        units={parameter_id: "mM" for parameter_id in _BUFFER_PARAMETER_IDS},
        rate_parameter_map={"role": "fixed_external_buffer_parameters"},
    )


def _boundary_closure_approximation(structure: StageHStructure) -> ApproximationRecord:
    return ApproximationRecord(
        id="stage-h-boundary-closure",
        source_model="declared Stage H-3b boundary declaration for the HK -> PFK slice",
        source_level="structure",
        target_level="executable_ode",
        assumptions=(
            "glucose is supplied at the declared constant rate j_glucose_in (mM/s)",
            "F16BP leaves through the declared first-order sink k_sink * F16BP (1/s)",
            "both boundary values are arbitrary declared demonstration parameters, not observed fluxes",
            "the source/sink are excluded from every conserved claim",
        ),
        dropped_terms=(
            "glucose transport and extracellular pool dynamics",
            "downstream aldolase/TPI/GAPDH/PGK/PK consumption",
            "observed boundary fluxes or concentrations",
        ),
        validity_domain="declared short-time-scale demonstration window only",
        tolerance="not_applicable (declared boundary closure, no numerical error bound claimed)",
        units={"j_glucose_in": "mM/s", "k_sink": "1/s", "F16BP": "mM"},
        rate_parameter_map={"role": "explicit_boundary_parameters"},
    )


def stage_h_problem(
    structure: StageHStructure | None = None,
    overlay: StageHKineticOverlay | None = None,
    *,
    model: ModelSpec | None = None,
    initial: Mapping[str, Any] | None = None,
    time_span: Sequence[float] | None = None,
    output_grid: Sequence[float] | None = None,
    buffer_levels: Mapping[str, Any] | None = None,
    j_glucose_in: Any = None,
    k_sink: Any = None,
) -> ProblemSpec:
    """Bind the declared four-state slice into one validated ``ProblemSpec``.

    ``structure`` may be omitted only when ``model`` is supplied by a caller that
    already validated the structure; the declared overlay still supplies every
    kinetic and buffer value (there is no hidden default rate).
    """

    if model is None:
        if structure is None:
            _fail("E-SCHEMA-001", "/structure", "a StageHStructure or an explicit model", None,
                  stage="problem")
        model = build_stage_h_model(structure, overlay)
    elif not isinstance(model, ModelSpec):
        _fail("E-SCHEMA-001", "/model", "a ModelSpec", type(model).__name__, stage="problem")
    if structure is None:
        _fail(
            "E-SCHEMA-001", "/structure",
            "the validated StageHStructure that owns the declared overlay", None, stage="problem",
        )
    if not isinstance(structure, StageHStructure):
        _fail("E-SCHEMA-001", "/structure", "a StageHStructure", type(structure).__name__,
              stage="problem")
    declared_overlay = _validated_overlay(structure, overlay if overlay is not None else structure.overlay)
    expected_states = tuple(variable.id for variable in model.variables
                            if variable.role.lower() in {"state", "dynamic"})
    if tuple(model.state_order) != STAGE_H_STATE_IDS or set(expected_states) != set(STAGE_H_STATE_IDS):
        _fail(
            "E-SCHEMA-001", "/model/state_order", STAGE_H_STATE_IDS, model.state_order, stage="problem",
        )
    theta: dict[str, Any] = {}
    for parameter in declared_overlay.parameters:
        theta[parameter.id] = parameter.value
    theta.update(_resolve_buffer_levels(declared_overlay, buffer_levels))
    theta["j_glucose_in"] = _finite_positive(
        STAGE_H_DEFAULT_J_GLUCOSE_IN if j_glucose_in is None else j_glucose_in,
        "/j_glucose_in",
    )
    theta["k_sink"] = _finite_positive(
        STAGE_H_DEFAULT_K_SINK if k_sink is None else k_sink, "/k_sink",
    )
    declared_parameters = {parameter.id for parameter in model.parameters}
    if set(theta) != declared_parameters:
        _fail(
            "E-REF-001", "/parameter_bindings",
            {"declared_parameters": sorted(declared_parameters)},
            {"missing": sorted(declared_parameters - set(theta)),
             "unexpected": sorted(set(theta) - declared_parameters)},
            stage="problem",
        )
    span, grid = _resolve_time(time_span, output_grid)
    initial_values = _resolve_initial(initial)
    approximations = (
        _buffer_closure_approximation(structure),
        _boundary_closure_approximation(structure),
    )
    boundary = {
        "source": {
            "channel": STAGE_H_BOUNDARY_SOURCE_ID,
            "state": "Glc",
            "parameter": "j_glucose_in",
            "value": theta["j_glucose_in"],
            "unit": "mM/s",
        },
        "sink": {
            "channel": STAGE_H_BOUNDARY_SINK_ID,
            "state": "F16BP",
            "parameter": "k_sink",
            "value": theta["k_sink"],
            "unit": "1/s",
            "rate_law": "k_sink * F16BP",
        },
        "conserved_claim": (
            "only the internal reaction matrix over Glc/G6P/F6P/F16BP; "
            "boundary source/sink and fixed buffers are excluded"
        ),
        "declared_values_are_observed_data": False,
    }
    context = {
        "stage": "H-3b",
        "slice_id": structure.slice_id,
        "fixture": structure.fixture_name,
        "structure_digest": structure.structure_digest,
        "overlay_id": declared_overlay.overlay_id,
        "overlay_digest": declared_overlay.digest,
        "data_role": "declared_synthetic_demonstration",
        "is_experimental_data": False,
        "calibrated": False,
        "real_kinetics_claimed": False,
        "fit_ready": False,
        "identify_ready": False,
        "g4_decision": STAGE_H_G4_DECISION,
        "buffer_closure": _BUFFER_PARAMETER_IDS,
        "boundary": (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        "reference_concentration": STAGE_H_REFERENCE_CONCENTRATION,
    }
    return bind_problem(
        model,
        theta,
        StateInitial(initial_values),
        span,
        boundary,
        {},
        context,
        (),
        approximations,
        grid,
    )


# ---------------------------------------------------------------------------
# Execution, conservation certificate and report


@dataclass(frozen=True)
class StageHBufferClosure:
    """One declared fixed buffered parameter, never a dynamic state."""

    parameter_id: str
    level: float
    unit: str
    role: str
    reaction_roles: tuple[str, ...]
    approximation_id: str
    fixed: bool = True
    dynamic_state: bool = False


@dataclass(frozen=True)
class StageHBoundaryDeclaration:
    """One explicit boundary channel and its owner parameter."""

    channel_id: str
    kind: str
    state: str
    parameter_id: str
    value: float
    unit: str
    rate_law: str
    excluded_from_conserved_claim: bool = True
    observed_data: bool = False


@dataclass(frozen=True)
class StageHConservationCertificate:
    """The exact internal left-null certificate plus the numerical balance check."""

    constraint_id: str
    vector: tuple[int, ...]
    state_order: tuple[str, ...]
    internal_channel_order: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]
    product: tuple[int, ...]
    exact: bool
    boundary_channel_order: tuple[str, ...]
    buffer_parameter_ids: tuple[str, ...]
    numerical_residual_max: float
    numerical_residual_tolerance: float
    numerical_residual_passed: bool
    numerical_residual_times: int
    rhs_residual_max: float
    rhs_residual_tolerance: float
    rhs_residual_passed: bool
    rhs_residual_times: int
    boundary_excluded: bool = True
    claim: str = (
        "structural: L^T N = 0 over the internal reaction matrix only; "
        "numerical: dH/dt = j_glucose_in - k_sink * F16BP on the executed trajectory; "
        "boundary source/sink and fixed buffers are excluded from every conserved claim"
    )


@dataclass(frozen=True)
class StageHDemoReport:
    """Frozen machine-readable report of one deterministic Stage H-3b run."""

    report_version: str
    fixture_name: str
    slice_id: str
    manifest_digest: str
    structure_digest: str
    reactome_snapshot_digest: str
    reactome_release: str
    entity_map_digest: str
    rhea_snapshot_digest: str
    rhea_release: str
    regulation_evidence_digest: str
    overlay_id: str
    overlay_version: str
    overlay_digest: str
    model_digest: str
    problem_digest: str
    compiled_digest: str
    simulation_digest: str
    backend: str
    solver: Mapping[str, Any]
    state_order: tuple[str, ...]
    state_units: tuple[str, ...]
    channel_order: tuple[str, ...]
    internal_channel_order: tuple[str, ...]
    boundary_channel_order: tuple[str, ...]
    parameter_bindings: Mapping[str, Any]
    buffer_closures: tuple[StageHBufferClosure, ...]
    boundary_declarations: tuple[StageHBoundaryDeclaration, ...]
    approximation_ids: tuple[str, ...]
    final_state: Mapping[str, float]
    final_fluxes: Mapping[str, float]
    min_state: float
    nonnegative: bool
    trajectory_points: int
    conservation: StageHConservationCertificate
    unit_projection: Mapping[str, Mapping[str, Any]]
    structure_evidence: Mapping[str, Any]
    readiness: Mapping[str, Any]
    claims: tuple[str, ...]
    disabled_claims: tuple[str, ...]
    g4_decision: str
    simulation_ready_scope: str

    def __post_init__(self) -> None:
        for name in ("report_version", "fixture_name", "slice_id", "model_digest", "problem_digest",
                     "compiled_digest", "simulation_digest", "backend", "g4_decision"):
            if not _text(getattr(self, name)):
                _fail("E-SCHEMA-001", f"/report/{name}", "a non-empty string", getattr(self, name))
        if not self.nonnegative:
            _fail("E-STATE-001", "/report/min_state", "a non-negative executed trajectory", self.min_state)
        if self.g4_decision != STAGE_H_G4_DECISION:
            _fail("E-CLAIM-001", "/report/g4_decision", STAGE_H_G4_DECISION, self.g4_decision)


@dataclass(frozen=True)
class StageHDemonstration:
    """The executed Stage H-3b demonstration: structure, model, run and report."""

    structure: StageHStructure
    overlay: StageHKineticOverlay
    model: ModelSpec
    problem: ProblemSpec
    compiled: Any
    result: SimulationResult
    conservation: StageHConservationCertificate
    report: StageHDemoReport

    @property
    def readiness(self) -> Mapping[str, Any]:
        return self.report.readiness

    @property
    def state_order(self) -> tuple[str, ...]:
        return self.report.state_order

    @property
    def channel_order(self) -> tuple[str, ...]:
        return self.report.channel_order


def _buffer_reaction_roles(structure: StageHStructure) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {parameter_id: [] for parameter_id in _BUFFER_PARAMETER_IDS}
    module = structure.module
    if module is None:
        return roles
    source_to_canonical = {entry.source_id: entry.canonical_id for entry in structure.entity_map.entries}
    canonical_to_buffer = {}
    for entry in structure.entity_map.entries:
        for parameter_id in _BUFFER_PARAMETER_IDS:
            if parameter_id.removeprefix("buffer_") == entry.canonical_id:
                canonical_to_buffer[entry.canonical_id] = parameter_id
    for channel in module.model.channels:
        if not isinstance(channel, ReactionSpec):
            continue
        for side_name, stoichiometry in (("reactant", channel.reactants), ("product", channel.products)):
            for source_id in stoichiometry:
                canonical = source_to_canonical.get(source_id)
                parameter_id = canonical_to_buffer.get(canonical) if canonical else None
                if parameter_id is not None:
                    roles[parameter_id].append(f"{channel.id}:{side_name}")
    return roles


def _buffer_closures(
    structure: StageHStructure,
    problem: ProblemSpec,
) -> tuple[StageHBufferClosure, ...]:
    overlay = structure.overlay
    roles = _buffer_reaction_roles(structure)
    closures = []
    for parameter_id in _BUFFER_PARAMETER_IDS:
        declared = overlay.parameter(parameter_id)
        if parameter_id not in problem.parameter_bindings:
            _fail("E-REF-001", f"/parameter_bindings/{parameter_id}", "a declared buffer binding", None)
        closures.append(StageHBufferClosure(
            parameter_id=parameter_id,
            level=float(problem.parameter_bindings[parameter_id]),
            unit=declared.unit,
            role=declared.role,
            reaction_roles=tuple(roles.get(parameter_id, ())),
            approximation_id="stage-h-buffer-closure",
        ))
    return tuple(closures)


def _boundary_declarations(problem: ProblemSpec) -> tuple[StageHBoundaryDeclaration, ...]:
    return (
        StageHBoundaryDeclaration(
            channel_id=STAGE_H_BOUNDARY_SOURCE_ID,
            kind="source",
            state="Glc",
            parameter_id="j_glucose_in",
            value=float(problem.parameter_bindings["j_glucose_in"]),
            unit="mM/s",
            rate_law="j_glucose_in",
        ),
        StageHBoundaryDeclaration(
            channel_id=STAGE_H_BOUNDARY_SINK_ID,
            kind="sink",
            state="F16BP",
            parameter_id="k_sink",
            value=float(problem.parameter_bindings["k_sink"]),
            unit="1/s",
            rate_law="k_sink * F16BP",
        ),
    )


def stage_h_conservation_certificate(
    structure: StageHStructure,
    problem: ProblemSpec,
    compiled: Any,
    result: SimulationResult,
    *,
    residual_tolerance: float = STAGE_H_CONSERVATION_RESIDUAL_TOLERANCE,
    rhs_tolerance: float = STAGE_H_RHS_RESIDUAL_TOLERANCE,
) -> StageHConservationCertificate:
    """Build the exact internal certificate and the numerical balance evidence."""

    if not isinstance(structure, StageHStructure):
        _fail("E-SCHEMA-001", "/structure", "a StageHStructure", type(structure).__name__)
    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/problem", "a ProblemSpec", type(problem).__name__)
    if not isinstance(result, SimulationResult):
        _fail("E-SCHEMA-001", "/result", "a single ODE SimulationResult", type(result).__name__)
    tolerance = _finite_positive(residual_tolerance, "/residual_tolerance")
    rhs_tolerance_value = _finite_positive(rhs_tolerance, "/rhs_tolerance")
    model = problem.model
    if tuple(model.state_order) != STAGE_H_STATE_IDS:
        _fail("E-SCHEMA-001", "/model/state_order", STAGE_H_STATE_IDS, model.state_order)
    boundary_ids = (STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID)
    if set(boundary_ids) - set(model.channel_order):
        _fail("E-REF-001", "/model/channel_order", "the declared boundary channels", model.channel_order)
    matrix = state_change_matrix(model)
    internal_columns = [model.channel_order.index(channel_id) for channel_id in STAGE_H_INTERNAL_CHANNEL_IDS]
    internal = matrix[:, internal_columns]
    vector = np.asarray(STAGE_H_CONSERVATION_VECTOR, dtype=np.int64)
    product = vector @ internal
    exact = bool(np.all(product == 0))
    if not exact:
        _fail(
            "E-CONSERV-001", "/model/channels",
            "L^T N = 0 for the declared hexose-carrier invariant",
            tuple(int(item) for item in product),
            remedy="A non-conserving internal stoichiometry cannot be rescued by a tolerance or a boundary term.",
        )
    times = np.asarray(result.time, dtype=float)
    states = np.asarray(result.states, dtype=float)
    if states.shape != (len(times), len(model.state_order)):
        _fail("E-STATE-001", "/result/states", (len(times), len(model.state_order)), states.shape)
    f16bp_index = model.state_order.index("F16BP")
    j_glucose_in = float(problem.parameter_bindings["j_glucose_in"])
    k_sink = float(problem.parameter_bindings["k_sink"])
    hexose = states.sum(axis=1)
    residuals: list[float] = []
    for index in range(1, len(times) - 1):
        derivative = (hexose[index + 1] - hexose[index - 1]) / (times[index + 1] - times[index - 1])
        balance = j_glucose_in - k_sink * float(states[index, f16bp_index])
        residuals.append(abs(float(derivative - balance)))
    max_residual = max(residuals) if residuals else 0.0
    numerical_passed = max_residual <= tolerance
    theta = dict(problem.parameter_bindings)
    rhs_residuals: list[float] = []
    for index in range(len(times)):
        state = {state_id: float(states[index, position])
                 for position, state_id in enumerate(model.state_order)}
        derivative_total = float(np.sum(drift_backend(
            compiled, states[index], float(times[index]), theta=theta,
        )))
        balance = j_glucose_in - k_sink * state["F16BP"]
        rhs_residuals.append(abs(derivative_total - balance))
    rhs_max = max(rhs_residuals) if rhs_residuals else 0.0
    rhs_passed = rhs_max <= rhs_tolerance_value
    return StageHConservationCertificate(
        constraint_id="stage_h_hexose_internal_left_null",
        vector=STAGE_H_CONSERVATION_VECTOR,
        state_order=STAGE_H_STATE_IDS,
        internal_channel_order=STAGE_H_INTERNAL_CHANNEL_IDS,
        matrix=tuple(tuple(int(value) for value in row) for row in internal),
        product=tuple(int(value) for value in product),
        exact=exact,
        boundary_channel_order=boundary_ids,
        buffer_parameter_ids=_BUFFER_PARAMETER_IDS,
        numerical_residual_max=max_residual,
        numerical_residual_tolerance=tolerance,
        numerical_residual_passed=numerical_passed,
        numerical_residual_times=len(residuals),
        rhs_residual_max=rhs_max,
        rhs_residual_tolerance=rhs_tolerance_value,
        rhs_residual_passed=rhs_passed,
        rhs_residual_times=len(rhs_residuals),
        boundary_excluded=True,
    )


def _simulation_digest(
    problem: ProblemSpec,
    compiled: Any,
    result: SimulationResult,
) -> str:
    return stable_digest({
        "kind": "stage_h_demo_simulation",
        "problem_digest": problem.problem_digest,
        "compiled_digest": compiled.digest,
        "backend": result.backend,
        "solver": dict(result.solver),
        "times": [float(item) for item in result.time],
        "states": [[float(value) for value in row] for row in result.states],
    })


def _final_fluxes(
    model: ModelSpec,
    problem: ProblemSpec,
    result: SimulationResult,
) -> dict[str, float]:
    final_index = len(result.time) - 1
    state = {state_id: float(result.states[final_index, position])
             for position, state_id in enumerate(model.state_order)}
    values = propensities(
        model, state, problem.parameter_bindings, float(result.time[final_index]), continuous=True,
    )
    return {channel_id: float(value) for channel_id, value in zip(model.channel_order, values)}


def run_stage_h_demo(
    *,
    fixture_dir: str | Path | None = None,
    overlay_path: str | Path | None = None,
    initial: Mapping[str, Any] | None = None,
    time_span: Sequence[float] | None = None,
    output_grid: Sequence[float] | None = None,
    buffer_levels: Mapping[str, Any] | None = None,
    j_glucose_in: Any = None,
    k_sink: Any = None,
) -> StageHDemonstration:
    """Execute the declared Stage H-3b slice once and return a frozen report.

    The run is deterministic (fixed initial state, fixed declared overlay values,
    fixed boundary values, fixed time grid and the default ODE solver options).
    A numerical failure or a failed execution check raises a registered
    :class:`~cytoweave.errors.ContractError`; no partial success report is
    returned.
    """

    structure = load_stage_h_structure(fixture_dir)
    overlay = structure.overlay
    if overlay_path is not None:
        candidate = load_overlay(overlay_path)
        if candidate.digest != structure.overlay_digest:
            _fail(
                "E-OVERLAY-001", "/overlay/digest", structure.overlay_digest, candidate.digest,
                remedy="A modified overlay changes its digest; the declared reviewed overlay is the only one bound.",
            )
        overlay = candidate
    model = build_stage_h_model(structure, overlay)
    problem = stage_h_problem(
        structure,
        overlay,
        model=model,
        initial=initial,
        time_span=time_span,
        output_grid=output_grid,
        buffer_levels=buffer_levels,
        j_glucose_in=j_glucose_in,
        k_sink=k_sink,
    )
    compiled = compile_backend(problem, "ODE")
    result = simulate(compiled)
    if not isinstance(result, SimulationResult):
        diagnostics = tuple(result.diagnostics)
        if diagnostics:
            raise ContractError(ValidationReport(diagnostics))
        _fail(
            "E-NUM-001", "/result", "a successful single ODE SimulationResult",
            type(result).__name__, stage="run", remedy=str(getattr(result, "reason", "")),
        )
    certificate = stage_h_conservation_certificate(structure, problem, compiled, result)
    if not certificate.exact:
        _fail("E-CONSERV-001", "/conservation", "an exact internal left-null certificate",
              certificate.product)
    if not certificate.numerical_residual_passed:
        _fail(
            "E-CONSERV-001", "/conservation/numerical_residual",
            certificate.numerical_residual_tolerance, certificate.numerical_residual_max,
            stage="run",
            remedy="The executed trajectory does not satisfy the declared hexose boundary balance.",
        )
    if not certificate.rhs_residual_passed:
        _fail(
            "E-CONSERV-001", "/conservation/rhs_residual",
            certificate.rhs_residual_tolerance, certificate.rhs_residual_max,
            stage="run",
            remedy="The compiled ODE right-hand side does not match the declared boundary balance.",
        )
    constraint_report = evaluate_constraints(compiled, result)
    if not constraint_report.valid:
        statuses = {
            residual.constraint_id: str(residual.status) for residual in constraint_report.residuals
        }
        _fail(
            "E-STATE-001", "/trajectory", "every declared HARD trajectory constraint passing",
            statuses, stage="run",
        )
    final_state = {
        state_id: float(result.states[-1, position])
        for position, state_id in enumerate(model.state_order)
    }
    minimum = float(np.min(np.asarray(result.states, dtype=float)))
    if minimum < 0.0:
        _fail("E-STATE-001", "/trajectory", "a non-negative executed trajectory", minimum,
              stage="run")
    final_fluxes = _final_fluxes(model, problem, result)
    unit_projection = {}
    for entry in model.provenance:
        if isinstance(entry, Mapping) and entry.get("role") == "unit_projection":
            unit_projection = dict(entry["projection"])
    readiness = MappingProxyType({
        "structure_ready": structure.structure_ready,
        "module_ready": structure.module_ready,
        "kinetic_overlay_declared_synthetic": True,
        "buffer_closure_declared": True,
        "boundary_closure_declared": True,
        "conservation_structural_exact": certificate.exact,
        "conservation_numerical_passed": certificate.numerical_residual_passed,
        "trajectory_nonnegative": minimum >= 0.0,
        "simulate_ready": True,
        "fit_ready": False,
        "identify_ready": False,
        "real_kinetics_claimed": False,
        "experimental_data_used": False,
        "g4_decision": STAGE_H_G4_DECISION,
        "kinetic_overlay_required": True,
    })
    simulation_digest = _simulation_digest(problem, compiled, result)
    report = StageHDemoReport(
        report_version="cytoweave.stage_h.demo_report/v1",
        fixture_name=structure.fixture_name,
        slice_id=structure.slice_id,
        manifest_digest=structure.manifest_digest,
        structure_digest=structure.structure_digest,
        reactome_snapshot_digest=structure.reactome_snapshot_digest,
        reactome_release=structure.reactome_release,
        entity_map_digest=structure.entity_map_digest,
        rhea_snapshot_digest=structure.rhea_snapshot_digest,
        rhea_release=structure.rhea_release,
        regulation_evidence_digest=structure.regulation_evidence_digest,
        overlay_id=overlay.overlay_id,
        overlay_version=overlay.version,
        overlay_digest=overlay.digest,
        model_digest=model.model_digest,
        problem_digest=problem.problem_digest,
        compiled_digest=compiled.digest,
        simulation_digest=simulation_digest,
        backend=result.backend,
        solver=MappingProxyType(dict(result.solver)),
        state_order=tuple(model.state_order),
        state_units=tuple(variable.unit for variable in model.variables),
        channel_order=tuple(model.channel_order),
        internal_channel_order=STAGE_H_INTERNAL_CHANNEL_IDS,
        boundary_channel_order=(STAGE_H_BOUNDARY_SOURCE_ID, STAGE_H_BOUNDARY_SINK_ID),
        parameter_bindings=MappingProxyType(dict(problem.parameter_bindings)),
        buffer_closures=_buffer_closures(structure, problem),
        boundary_declarations=_boundary_declarations(problem),
        approximation_ids=tuple(record.id for record in problem.approximations),
        final_state=MappingProxyType(final_state),
        final_fluxes=MappingProxyType(final_fluxes),
        min_state=minimum,
        nonnegative=minimum >= 0.0,
        trajectory_points=len(result.time),
        conservation=certificate,
        unit_projection=MappingProxyType(unit_projection),
        structure_evidence=MappingProxyType({
            "pinned_reactome_record_count": structure.pinned_reactome_record_count,
            "reactome_records_read": structure.report.records_read,
            "reactome_records_adapted": structure.report.records_adapted,
            "reactome_records_evidence_only": len(structure.evidence_only_records),
            "rhea_cross_evidence": structure.rhea_cross_evidence,
            "rhea_evidence_only": structure.rhea_evidence_only,
            "regulation_edge_ids": tuple(item["edge_id"] for item in structure.regulation_edges),
            "evidence_only_records": structure.evidence_only_records,
            "buffered_participants": dict(structure.buffered_participants),
            "adapter_buffered_evidence": tuple(
                {
                    "participant": item.participant_id,
                    "label": item.label,
                    "reactions": item.reaction_ids,
                    "sides": item.sides,
                }
                for item in structure.report.buffered_participants
            ),
            "entity_map_entries": tuple(
                {
                    "canonical_id": entry.canonical_id,
                    "source_id": entry.source_id,
                    "source_version": entry.source_version,
                    "relation": entry.relation,
                }
                for entry in structure.entity_map.entries
            ),
            "excluded_participants": structure.excluded_participants,
            "unmapped_canonical_pools": structure.unmapped_canonical_pools,
        }),
        readiness=readiness,
        claims=STAGE_H_DECLARED_CLAIMS,
        disabled_claims=STAGE_H_DISABLED_CLAIMS,
        g4_decision=STAGE_H_G4_DECISION,
        simulation_ready_scope=(
            "one deterministic run of the declared synthetic overlay with explicit buffer and "
            "boundary closures; no measured kinetics, real flux, fit or identification claim"
        ),
    )
    return StageHDemonstration(
        structure=structure,
        overlay=overlay,
        model=model,
        problem=problem,
        compiled=compiled,
        result=result,
        conservation=certificate,
        report=report,
    )


__all__ = [
    "STAGE_H_BOUNDARY_SINK_ID",
    "STAGE_H_BOUNDARY_SOURCE_ID",
    "STAGE_H_BUFFER_PARAMETER_IDS",
    "STAGE_H_CONSERVATION_RESIDUAL_TOLERANCE",
    "STAGE_H_CONSERVATION_VECTOR",
    "STAGE_H_DECLARED_CLAIMS",
    "STAGE_H_DEFAULT_INITIAL",
    "STAGE_H_DEFAULT_J_GLUCOSE_IN",
    "STAGE_H_DEFAULT_K_SINK",
    "STAGE_H_DEFAULT_OUTPUT_SLICES",
    "STAGE_H_DEFAULT_TIME_SPAN",
    "STAGE_H_DISABLED_CLAIMS",
    "STAGE_H_EXECUTABLE_PROPENSITY_UNIT",
    "STAGE_H_FIXTURE_NAME",
    "STAGE_H_G4_DECISION",
    "STAGE_H_INTERNAL_CHANNEL_IDS",
    "STAGE_H_INTERNAL_STOICHIOMETRY",
    "STAGE_H_MODULE_ID",
    "STAGE_H_MODULE_VERSION",
    "STAGE_H_REFERENCE_CONCENTRATION",
    "STAGE_H_RELEASE",
    "STAGE_H_RHEA_RELEASE",
    "STAGE_H_SLICE_ID",
    "STAGE_H_STATE_IDS",
    "StageHBufferClosure",
    "StageHBoundaryDeclaration",
    "StageHConservationCertificate",
    "StageHDemoReport",
    "StageHDemonstration",
    "StageHStructure",
    "build_stage_h_model",
    "default_stage_h_fixture_dir",
    "load_stage_h_structure",
    "run_stage_h_demo",
    "stage_h_conservation_certificate",
    "stage_h_problem",
]
