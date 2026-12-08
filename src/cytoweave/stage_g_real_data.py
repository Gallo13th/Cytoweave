"""Stage-G real-data observation analysis for the verified Rhea slice.

The pinned, byte-verified PLOS Biology LC-MS peak-area table (independent
cross-sectional ``dsGFP`` **control** samples at 6 h, 24 h and 38 h) comes from
Itoe et al. (2024), *Maternal lipid mobilization is essential for embryonic
development in the malaria vector* **Anopheles gambiae** (NCBI taxon ``7165``).
The fixed four-state Rhea pyrimidine slice implemented by
:mod:`cytoweave.stage_g_rhea` is independent *Drosophila melanogaster*
(taxon ``7227``) structural evidence:

* ``UMP``,
* ``UDP``,
* ``UTP``,
* ``UDP-glucose``.

Provenance boundary
-------------------
This module used to describe the observation source as *Drosophila* and to bind
the *Anopheles gambiae* peak areas to the *Drosophila* structure.  That was a
cross-taxon provenance bug.  The corrected contract is:

* :func:`build_stage_g_real_data_observation` is the **species-neutral**
  observation analysis: it verifies the pinned bytes, the exact analyte/ChEBI
  mapping, the physical time axis and the verbatim peak areas, records the data
  organism (``Anopheles gambiae``, taxon ``7165``) and the independent structure
  organism (``Drosophila melanogaster``, taxon ``7227``), and reports
  ``integration_decision = "NO_GO"`` with the ``cross_taxon_binding`` blocker.
  It never binds an observation to the structural model.
* :func:`build_stage_g_real_data_integration` is the binding entrypoint.  It
  hard-rejects a taxon crossing with ``E-CONTEXT-001`` **before any binding**
  (before ``bind_observation``, ``bind_problem``, ``attach_observation_data``
  or any dataset load).  The pinned source therefore truthfully returns
  ``NO_GO`` instead of silently (and wrongly) succeeding.

Only the four analyte rows connected by the pinned Rhea reactions enter the
observation panel.  The remaining four measured analytes (``GABA``,
``β-Alanine``, ``Xanthine`` and ``Valine``) are retained in the verified source
table but are listed explicitly as **unmapped**, with a reason and a source row;
they are never dropped silently.

What the observation analysis does
----------------------------------
1. Reuses the pinned Rhea snapshot digest, projection digest and entity map
   digest from :mod:`cytoweave.stage_g_rhea` instead of duplicating source
   constants.
2. Verifies the pinned data manifest bytes, the full-source digest declaration
   and the ingested ``intensities.tsv`` bytes through the Stage-F1 intensity
   adapter.
3. Enforces an exact, versioned analyte-to-state map (name label + ChEBI +
   qualified state ID) with no position fallback and no name merging.
4. Reads the three declared physical-time samples, keeps the source sample IDs
   and the source time labels verbatim, and writes one deterministic NPZ whose
   units stay dimensionless (``"1"``) because relative peak areas are not
   calibrated concentrations.
5. Emits a deterministic, human-readable NO_GO gate report that records the
   data organism (``Anopheles gambiae``, taxon ``7165``) and the independent
   structure organism (``Drosophila melanogaster``, taxon ``7227``) separately.

What the integration does not do
--------------------------------
No simulation, no fitting, no parameter estimation, no profile likelihood, no
identifiability claim, no mechanism or causal claim.  The declared
``response_scale`` and ``sigma`` are hypotheses, not estimates.  Because the
source manifest declares no spike-in, internal standard or calibration curve,
the report keeps ``simulation_ready = fit_ready = identify_ready = False``.  The
integration never binds observations across taxa and never calls
:func:`cytoweave.fit`, :func:`cytoweave.simulate` or any solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
import numbers
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .errors import (
    ContractError,
    Diagnostic,
    FrozenMap,
    Severity,
    TestStatus,
    ValidationReport,
    contract_fail,
)
from .intensity_data import IntensityDataset, load_intensity_data
from .intensity_examples import (
    INTENSITY_ALLOWED_CLAIMS,
    METABOLOME_NONIDENTIFIABLE,
    validate_intensity_declarations,
)
from .intensity_source import (
    AnalyteEntityMapEntry,
    AnalyteEntityMapSpec,
    IntensityTable,
    IntensityTableSnapshot,
    RealIntensityPanel,
    adapt_intensity_table,
    load_intensity_table_snapshot,
    read_intensity_table,
    write_intensity_npz,
)
from .lifecycle import bind_problem
from .observation import (
    DataBinding,
    ObservationKernel,
    attach_observation_data,
    bind_observation,
    lognormal_intensity_kernel,
)
from .rhea_source import RheaPathwayProjection
from .specs import (
    FrozenSpec,
    ModelSpec,
    ObservationSpec,
    ProblemSpec,
    StateInitial,
    stable_digest,
)
from .stage_g_rhea import (
    G1_COMPARTMENT,
    G1_DEFAULT_INITIAL,
    G1_MODULE_ID,
    G1_RELEASE,
    G1_SNAPSHOT_DIGEST,
    G1_STATE_IDS,
    G1RheaSlice,
    declared_rate_bindings,
    g1_assembly,
    load_g1_rhea_projection,
)


# ---------------------------------------------------------------------------
# Schema and pinned identity

STAGE_G_REAL_DATA_SCHEMA = "cytoweave.stage-g-real-data-integration/v1"
"""Deterministic schema of the (same-taxon) binding report."""

STAGE_G_REAL_DATA_OBSERVATION_SCHEMA = "cytoweave.stage-g-real-data-observation/v1"
"""Deterministic schema of the species-neutral observation report."""

G1_REAL_DATA_SOURCE_ID = "plos-biology-3002960-metabolome-time-subset"
"""Snapshot ID of the pinned Anopheles gambiae metabolome fixture."""

G1_REAL_DATA_PROVIDER = "PLOS Biology"
G1_REAL_DATA_LICENSE = "CC BY 4.0"
G1_REAL_DATA_DATASET_URL = "https://doi.org/10.1371/journal.pbio.3002960"
G1_REAL_DATA_DATASET_NAME = (
    "Intensities of metabolites determined by LC-MS in embryos from control "
    "and AgTL2-depleted mothers"
)

G1_REAL_DATA_MANIFEST_SHA256 = "ca6d5743abd0200b25c3a1c30a3c6d3d04a9bb908259a33812645d2a67d5313a"
"""SHA-256 of the pinned fixture ``snapshot.json`` manifest bytes."""

G1_REAL_DATA_SOURCE_FILES: Mapping[str, str] = FrozenMap(
    {"plos_biology_s009.xlsx": "3b893fac38046c84d16e3c21fb5d86537abfaec7bc6e5d7c0dbad5f624c4e2f5"}
)
"""Full-source files and their digest declarations (never present in-repo)."""

G1_REAL_DATA_SUBSET_FILES: Mapping[str, str] = FrozenMap(
    {"intensities.tsv": "84c3781f7b5789e6fcde9f6c58aca20ffdc45c273218192716624ab73dce0725"}
)
"""Ingested fixture files and their pinned SHA-256 digests."""

G1_REAL_DATA_CONTEXT_ID = "anopheles-gambiae-embryo-plos-biology-3002960"
"""Declared biological context of the **data**; the same source context as Stage E."""

G1_REAL_DATA_ORGANISM = "Anopheles gambiae"
"""Data organism.  The source study is on the malaria vector *Anopheles gambiae*."""

G1_REAL_DATA_ORGANISM_COMMON_NAME = "African malaria mosquito"

G1_REAL_DATA_TAXON_ID = 7165
"""NCBI taxon ID of the data organism, *Anopheles gambiae*."""

G1_REAL_DATA_CONDITION = "dsGFP control"
"""The three pinned 6/24/38 h samples are dsGFP **control** columns."""

G1_REAL_DATA_CITATION = (
    "Itoe et al. (2024) Maternal lipid mobilization is essential for embryonic "
    "development in the malaria vector Anopheles gambiae. PLoS Biology 22(12): "
    "e3002960. doi:10.1371/journal.pbio.3002960"
)
"""Source citation recorded so the data provenance is never inferred from an old label."""

#: Deprecated compatibility alias for the old, *incorrect* Drosophila context label.
#: It is retained only so that external code importing the old name fails loudly on
#: the species claim instead of silently breaking; it is never used in a gate.
G1_REAL_DATA_LEGACY_DROSOPHILA_CONTEXT_ID = "drosophila-embryo-plos-biology-3002960"

G1_REAL_DATA_STRUCTURE_ORGANISM = "Drosophila melanogaster"
"""Organism of the independent Rhea/UniProt structural evidence (taxon 7227)."""

G1_REAL_DATA_STRUCTURE_TAXON_ID = 7227
"""NCBI taxon ID of the pinned Rhea/UniProt structure; independent evidence."""

G1_REAL_DATA_TIMES: tuple[float, ...] = (6.0, 24.0, 38.0)
"""Pinned physical time labels in the source study (`h`)."""

G1_REAL_DATA_TIME_UNIT = "h"
G1_REAL_DATA_TIME_ORIGIN = "source study time labels; no alternative zero origin is inferred"
G1_REAL_DATA_TIME_DESIGN = "independent cross-sectional samples, not an individual trajectory"

G1_REAL_DATA_SAMPLES: tuple[str, ...] = (
    "dsGFP_6h_Rep 1",
    "dsGFP_24h_Rep 1",
    "dsGFP_38h_Rep 1",
)
"""Pinned source sample IDs in increasing declared time order."""

G1_REAL_DATA_MAPPED_ANALYTES: tuple[str, ...] = tuple(
    rhea_analyte for rhea_analyte, _ in G1_STATE_IDS
)
"""Rhea analyte labels that enter the four-state observation panel."""

G1_REAL_DATA_STATE_IDS: tuple[str, ...] = tuple(state_id for _, state_id in G1_STATE_IDS)
"""Local G1 state IDs in assembly order."""

G1_REAL_DATA_QUALIFIED_STATE_IDS: tuple[str, ...] = tuple(
    f"{G1_MODULE_ID}:{state_id}" for state_id in G1_REAL_DATA_STATE_IDS
)
"""Qualified assembled variable IDs used as kernel/observation state refs."""

G1_REAL_DATA_UNMAPPED_ANALYTES: tuple[str, ...] = (
    "GABA",
    "β-Alanine",
    "Xanthine",
    "Valine",
)
"""Measured analytes deliberately left outside the four-state slice."""

G1_REAL_DATA_UNMAPPED_REASON = (
    "no reaction in the pinned Rhea pyrimidine slice uses this measured analyte; "
    "the source peak area is retained in the verified table but excluded from the "
    "four-state observation panel; non-connection is not evidence of biological absence"
)

G1_REAL_DATA_PANEL_ID = "g1-real-metabolome-relative-intensity-panel"
G1_REAL_DATA_ENTITY_LABEL = "g1_pyrimidine_states"
G1_REAL_DATA_ENTITY_MAP_VERSION = "g1-rhea-metabolome-map-v1"
G1_REAL_DATA_OBSERVATION_ID = "g1_real_metabolome_relative_intensity"
G1_REAL_DATA_MODALITY = "metabolomics"
G1_REAL_DATA_SEMANTICS = "metabolite_relative_intensity"

G1_REAL_DATA_RESPONSE_SCALE = 1.0e6
"""Declared dimensionless instrument response hypothesis; never estimated."""

G1_REAL_DATA_SIGMA = 0.3
"""Declared log-scale measurement-noise hypothesis; never estimated."""

G1_REAL_DATA_INTENDED_CLAIMS: tuple[str, ...] = ("distribution_fit",)
"""The only observation-layer claim a relative-intensity panel may declare."""

G1_REAL_DATA_NONIDENTIFIABLE: tuple[str, ...] = (
    "unique_dynamics",
    "absolute_rate",
    "absolute_flux",
    "reaction_flux",
    "flux_from_static_concentration",
    "individual_trajectory",
    "absolute_concentration",
    "absolute_molecule_number",
    "instrument_response",
    "capture_efficiency",
    "protein_activity",
    "unique_mechanism",
)
"""Claims that the uncalibrated relative-intensity panel keeps non-identifiable."""

G1_REAL_DATA_DISABLED_CLAIMS: tuple[str, ...] = (
    "absolute_molecule_number",
    "absolute_concentration",
    "absolute_rate",
    "absolute_flux",
    "reaction_flux",
    "individual_trajectory",
    "unique_dynamics",
    "unique_mechanism",
    "mechanism_or_causality",
    "instrument_response_identification",
    "protein_activity",
    "capture_efficiency",
    "cross_context_stitching",
    "soft_constraint_gradient_fit",
    "real_data_parameter_fit",
    "global_identifiability",
)
"""Claims the observation integration keeps disabled in the report."""

G1_REAL_DATA_THRESHOLDS: Mapping[str, Any] = FrozenMap(
    {
        "required_reactions": 3,
        "required_mapped_states": 4,
        "required_unmapped_analytes": 4,
        "required_time_slices": 3,
        "required_source_samples": 3,
        "required_source_rows": 8,
        "time_unit": G1_REAL_DATA_TIME_UNIT,
        "minimum_intensity": 0.0,
        "maximum_missing_values": 0,
        "minimum_positive_values": 12,
    }
)
"""Preregistered thresholds used by the integration gates."""

G1_REAL_DATA_G4_BLOCKERS: tuple[str, ...] = (
    "external_calibration",
    "replicate_measurements",
    "preregistered_design",
    "identifiability_evidence",
)
"""Stage-G4 conditions this uncalibrated, single-replicate design does not meet."""

G1_REAL_DATA_SCOPE = (
    "verified species-neutral observation analysis of the pinned PLOS Biology "
    "6/24/38 h dsGFP control LC-MS peak-area table from Anopheles gambiae embryos, "
    "cross-checked against the independent fixed Drosophila melanogaster Rhea "
    "pyrimidine four-state structure; relative-intensity observation only; the "
    "cross-taxon binding is refused (E-CONTEXT-001) and no simulation, fit, "
    "parameter estimation, profile likelihood, identifiability, mechanism or "
    "causal claim is made"
)

G1_REAL_DATA_OBSERVATION_SCOPE = (
    "species-neutral observation analysis: verified pinned bytes, exact "
    "analyte/ChEBI identity map, physical 6/24/38 h dsGFP control cross-sections "
    "and verbatim relative peak areas; the data organism (Anopheles gambiae, "
    "taxon 7165) and the independent structure organism (Drosophila melanogaster, "
    "taxon 7227) are recorded separately and are never bound"
)

G1_REAL_DATA_CROSS_TAXON_BLOCKER = "cross_taxon_binding"
"""Stage-G blocker recorded when a binding would cross the data/structure taxa."""


# ---------------------------------------------------------------------------
# Small local helpers


_fail = partial(contract_fail, stage="compile")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as exc:
        _fail("E-REF-001", "/source", "a readable pinned file", str(path), remedy=str(exc))


def _flat_digest_map(value: Mapping[str, Any]) -> dict[str, str]:
    """Normalize ``{file: {"sha256": digest}}`` or ``{file: digest}`` declarations."""

    result: dict[str, str] = {}
    for name, entry in value.items():
        digest = entry.get("sha256") if isinstance(entry, Mapping) else entry
        if not isinstance(name, str) or not isinstance(digest, str) or not digest:
            _fail("E-REF-001", "/source_files", "file names with SHA-256 digests", {name: digest})
        result[name] = digest.lower()
    return result


def _sha256_text(value: Any, path: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        _fail("E-SCHEMA-001", path, "a lowercase 64-hex SHA-256 digest", value)
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _positive(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite positive real number", value)
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        _fail("E-NUM-001", path, "a finite positive real number", value)
    return number


def _finite_times(values: Any, path: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        _fail("E-TIME-001", path, "a non-empty ordered numeric time sequence", values)
    result: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            _fail("E-TIME-001", path, "finite numeric physical times", item)
        number = float(item)
        if not math.isfinite(number):
            _fail("E-NUM-001", path, "finite physical times", item)
        result.append(number)
    if any(later <= earlier for earlier, later in zip(result, result[1:])):
        _fail("E-TIME-001", path, "strictly increasing physical times", tuple(result))
    return tuple(result)


def _text_tuple(values: Any, path: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        _fail("E-SCHEMA-001", path, "a non-empty ordered label sequence", values)
    result = tuple(values)
    if any(not isinstance(item, str) or not item.strip() for item in result):
        _fail("E-SCHEMA-001", path, "non-empty string labels", result)
    if len(set(result)) != len(result):
        _fail("E-SCHEMA-001", path, "unique labels", result)
    return result


def _jsonable(value: Any) -> Any:
    """Convert frozen declaration containers into JSON-safe built-in values."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, TestStatus):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in report")
        return value
    return value


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Declarations and gates


@dataclass(frozen=True)
class StageGRealObservationMapping(FrozenSpec):
    """One exact Rhea-analyte to G1-state to source-row mapping."""

    state_id: str
    qualified_state_id: str
    rhea_analyte: str
    chebi_id: str
    source_analyte_id: str
    source_analyte_name: str
    source_row: int
    evidence: str

    def __post_init__(self) -> None:
        for name in (
            "state_id", "qualified_state_id", "rhea_analyte", "chebi_id",
            "source_analyte_id", "source_analyte_name", "evidence",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), f"/{name}"))
        row = self.source_row
        if isinstance(row, bool) or not isinstance(row, int) or row < 0:
            _fail("E-MAP-001", "/source_row", "a non-negative integer source row", row)
        if self.qualified_state_id.rsplit(":", 1)[-1] != self.state_id:
            _fail(
                "E-REF-001", "/qualified_state_id", f"the qualified form of {self.state_id!r}",
                self.qualified_state_id,
            )
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "qualified_state_id": self.qualified_state_id,
            "rhea_analyte": self.rhea_analyte,
            "chebi_id": self.chebi_id,
            "source_analyte_id": self.source_analyte_id,
            "source_analyte_name": self.source_analyte_name,
            "source_row": self.source_row,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class StageGRealUnmappedAnalyte(FrozenSpec):
    """One measured analyte retained but deliberately not connected to a state."""

    analyte: str
    reason: str
    source_row: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "analyte", _text(self.analyte, "/analyte"))
        object.__setattr__(self, "reason", _text(self.reason, "/reason"))
        row = self.source_row
        if isinstance(row, bool) or not isinstance(row, int) or row < 0:
            _fail("E-MAP-001", "/source_row", "a non-negative integer source row", row)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {"analyte": self.analyte, "reason": self.reason, "source_row": self.source_row}


@dataclass(frozen=True)
class StageGRealDataGate(FrozenSpec):
    """One named integration gate with its expected and observed value."""

    gate_id: str
    code: str
    status: TestStatus | str
    expected: Any
    actual: Any
    detail: str = ""
    blocking: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "gate_id", _text(self.gate_id, "/gate_id"))
        object.__setattr__(self, "code", _text(self.code, "/code"))
        object.__setattr__(self, "status", TestStatus(self.status))
        if not isinstance(self.detail, str):
            _fail("E-SCHEMA-001", "/detail", "a string", self.detail)
        if not isinstance(self.blocking, bool):
            _fail("E-SCHEMA-001", "/blocking", "a boolean", self.blocking)
        super().__post_init__()

    @property
    def passed(self) -> bool:
        return self.status is TestStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "code": self.code,
            "status": self.status.value,
            "expected": _jsonable(self.expected),
            "actual": _jsonable(self.actual),
            "detail": self.detail,
            "blocking": self.blocking,
        }


def _gate(
    gate_id: str,
    code: str,
    *,
    expected: Any,
    actual: Any,
    passed: bool,
    detail: str = "",
    blocking: bool = True,
    status: TestStatus | None = None,
) -> StageGRealDataGate:
    resolved = status if status is not None else (TestStatus.PASS if passed else TestStatus.FAIL)
    return StageGRealDataGate(
        gate_id=gate_id, code=code, status=resolved, expected=expected,
        actual=actual, detail=detail, blocking=blocking,
    )


def _enforce(gates: Sequence[StageGRealDataGate]) -> None:
    failures = [
        gate for gate in gates if gate.blocking and gate.status is not TestStatus.PASS
    ]
    if not failures:
        return
    diagnostics = tuple(
        Diagnostic(
            code=gate.code,
            severity=Severity.ERROR,
            stage="compile",
            path=f"/gates/{gate.gate_id}",
            object_ref=gate.gate_id,
            expected=gate.expected,
            actual=gate.actual,
            blocking_scope="compile",
            claim_ids=(),
            remedy=gate.detail,
        )
        for gate in failures
    )
    raise ContractError(ValidationReport(diagnostics))


# ---------------------------------------------------------------------------
# Report


@dataclass(frozen=True)
class StageGRealDataIntegrationReport(FrozenSpec):
    """Documented output of the Stage-G real-data observation integration.

    The report is a capability boundary, not a fit result.  For an uncalibrated
    source it structurally rejects ``fit_ready``/``identify_ready``: a report
    that claims either flag while ``calibration_state == "uncalibrated"`` raises
    ``E-CLAIM-001`` at construction time.
    """

    rhea_release: str
    rhea_snapshot_sha256: str
    rhea_projection_digest: str
    rhea_entity_map_digest: str
    rhea_reaction_ids: tuple[str, ...]
    rhea_context_taxon_id: int
    structure_organism: str
    structure_taxon_id: int

    data_context_id: str
    data_organism: str
    data_taxon_id: int
    data_snapshot_id: str
    data_provider: str
    data_dataset_name: str
    data_dataset_url: str
    data_license: str
    data_manifest_sha256: str
    data_source_files: Mapping[str, str]
    data_subset_files: Mapping[str, str]
    data_snapshot_digest: str
    dataset_sha256: str
    dataset_uri: str
    entity_map_version: str
    entity_map_digest: str

    sample_ids: tuple[str, ...]
    times: tuple[float, ...]
    time_unit: str
    time_origin: str
    time_design: str

    mapping: tuple[StageGRealObservationMapping, ...]
    unmapped: tuple[StageGRealUnmappedAnalyte, ...]
    gates: tuple[StageGRealDataGate, ...]
    thresholds: Mapping[str, Any]

    readiness: Mapping[str, bool]
    calibration_state: str
    calibration_reason: str
    calibration_refs: Mapping[str, Any]
    g4_decision: str
    g4_blockers: tuple[str, ...]

    intended_claims: tuple[str, ...]
    nonidentifiable_claims: tuple[str, ...]
    disabled_claims: tuple[str, ...]

    problem_digest: str
    model_digest: str
    observation_spec_digest: str
    scope: str = G1_REAL_DATA_SCOPE

    def __post_init__(self) -> None:
        for name in (
            "rhea_release", "data_context_id", "data_organism", "structure_organism",
            "data_snapshot_id", "data_provider", "data_dataset_name",
            "data_dataset_url", "data_license", "data_snapshot_digest",
            "entity_map_version", "time_unit", "time_origin", "time_design",
            "calibration_state", "calibration_reason", "g4_decision", "scope",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), f"/{name}"))
        for name in (
            "rhea_snapshot_sha256", "rhea_projection_digest", "rhea_entity_map_digest",
            "data_manifest_sha256", "dataset_sha256", "entity_map_digest",
            "problem_digest", "model_digest", "observation_spec_digest",
        ):
            object.__setattr__(self, name, _sha256_text(getattr(self, name), f"/{name}"))
        object.__setattr__(self, "times", _finite_times(self.times, "/times"))
        object.__setattr__(self, "sample_ids", _text_tuple(self.sample_ids, "/sample_ids"))
        if len(self.times) != len(self.sample_ids):
            _fail(
                "E-TIME-001", "/times", "one physical time per sample",
                {"times": len(self.times), "samples": len(self.sample_ids)},
            )
        if self.time_unit != G1_REAL_DATA_TIME_UNIT:
            _fail("E-TIME-001", "/time_unit", G1_REAL_DATA_TIME_UNIT, self.time_unit)
        for name in ("rhea_context_taxon_id", "data_taxon_id"):
            taxon = getattr(self, name)
            if isinstance(taxon, bool) or not isinstance(taxon, int) or taxon <= 0:
                _fail("E-SCHEMA-001", f"/{name}", "a positive NCBI taxon ID", taxon)
        if self.rhea_context_taxon_id != self.structure_taxon_id:
            _fail(
                "E-SCHEMA-001", "/structure_taxon_id",
                "the pinned Rhea structure taxon", self.rhea_context_taxon_id,
            )
        if self.data_taxon_id != self.rhea_context_taxon_id:
            _fail(
                "E-CONTEXT-001", "/data_taxon_id",
                "the same NCBI taxon as the bound structure",
                {"data_taxon_id": self.data_taxon_id, "structure_taxon_id": self.rhea_context_taxon_id},
            )
        object.__setattr__(self, "mapping", tuple(self.mapping))
        object.__setattr__(self, "unmapped", tuple(self.unmapped))
        object.__setattr__(self, "gates", tuple(self.gates))
        for item in self.mapping:
            if not isinstance(item, StageGRealObservationMapping):
                _fail("E-SCHEMA-001", "/mapping", "StageGRealObservationMapping entries", type(item).__name__)
        for item in self.unmapped:
            if not isinstance(item, StageGRealUnmappedAnalyte):
                _fail("E-SCHEMA-001", "/unmapped", "StageGRealUnmappedAnalyte entries", type(item).__name__)
        for item in self.gates:
            if not isinstance(item, StageGRealDataGate):
                _fail("E-SCHEMA-001", "/gates", "StageGRealDataGate entries", type(item).__name__)
        object.__setattr__(
            self, "rhea_reaction_ids", _text_tuple(self.rhea_reaction_ids, "/rhea_reaction_ids"),
        )
        readiness = dict(self.readiness)
        required = {"observation_binding_ready", "simulation_ready", "fit_ready", "identify_ready"}
        missing = sorted(required - set(readiness))
        if missing:
            _fail("E-SCHEMA-001", "/readiness", f"the keys {sorted(required)}", sorted(readiness))
        if any(not isinstance(readiness[key], bool) for key in required):
            _fail("E-SCHEMA-001", "/readiness", "boolean readiness flags", readiness)
        object.__setattr__(self, "readiness", FrozenMap(readiness))
        object.__setattr__(self, "thresholds", FrozenMap(self.thresholds))
        object.__setattr__(self, "calibration_refs", FrozenMap(self.calibration_refs))
        object.__setattr__(self, "data_source_files", FrozenMap(self.data_source_files))
        object.__setattr__(self, "data_subset_files", FrozenMap(self.data_subset_files))
        object.__setattr__(self, "intended_claims", tuple(self.intended_claims))
        object.__setattr__(self, "nonidentifiable_claims", tuple(self.nonidentifiable_claims))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))
        object.__setattr__(self, "g4_blockers", tuple(self.g4_blockers))

        if self.calibration_state not in {"uncalibrated", "declared_unverified", "calibrated"}:
            _fail(
                "E-SCHEMA-001", "/calibration_state",
                "uncalibrated, declared_unverified or calibrated", self.calibration_state,
            )
        if self.g4_decision not in {"GO", "NO_GO"}:
            _fail("E-CLAIM-001", "/g4_decision", "GO or NO_GO", self.g4_decision)
        if self.g4_decision == "GO" and self.g4_blockers:
            _fail(
                "E-CLAIM-001", "/g4_decision",
                "no blockers for a GO decision", self.g4_blockers,
            )
        if self.g4_decision == "NO_GO" and not self.g4_blockers:
            _fail(
                "E-CLAIM-001", "/g4_blockers",
                "at least one explicit blocker for a NO_GO decision", self.g4_blockers,
            )
        if self.calibration_state != "calibrated" and self.g4_decision == "GO":
            _fail(
                "E-CLAIM-001", "/g4_decision",
                "NO_GO for an uncalibrated or unverified source", self.calibration_state,
            )
        if self.calibration_state == "uncalibrated":
            if readiness["fit_ready"] or readiness["identify_ready"]:
                _fail(
                    "E-CLAIM-001", "/readiness/fit_ready",
                    "fit_ready=False and identify_ready=False for uncalibrated data",
                    {"fit_ready": readiness["fit_ready"], "identify_ready": readiness["identify_ready"]},
                    remedy="Uncalibrated relative intensities identify only a scale product, never an absolute scale.",
                )
        if readiness["identify_ready"] and not readiness["fit_ready"]:
            _fail(
                "E-SCHEMA-001", "/readiness/identify_ready",
                "fit_ready=True before identify_ready=True", readiness,
            )
        super().__post_init__()

    # -- capability boundary -------------------------------------------------

    @property
    def ok(self) -> bool:
        """Whether every blocking observation-integration gate passed."""

        return all(gate.passed for gate in self.gates if gate.blocking)

    @property
    def blocking_gates(self) -> tuple[StageGRealDataGate, ...]:
        return tuple(gate for gate in self.gates if gate.blocking)

    @property
    def observation_binding_ready(self) -> bool:
        return bool(self.readiness["observation_binding_ready"])

    @property
    def simulation_ready(self) -> bool:
        return bool(self.readiness["simulation_ready"])

    @property
    def fit_ready(self) -> bool:
        return bool(self.readiness["fit_ready"])

    @property
    def identify_ready(self) -> bool:
        return bool(self.readiness["identify_ready"])

    @property
    def mapped_state_ids(self) -> tuple[str, ...]:
        return tuple(item.state_id for item in self.mapping)

    @property
    def report_digest(self) -> str:
        payload = self._base_payload()
        # A temporary extraction path is not part of the scientific identity.
        payload["data"].pop("dataset_uri", None)
        return stable_digest(payload)

    # -- serialization -------------------------------------------------------

    def _base_payload(self) -> dict[str, Any]:
        return {
            "schema": STAGE_G_REAL_DATA_SCHEMA,
            "scope": self.scope,
            "rhea": {
                "release": self.rhea_release,
                "snapshot_sha256": self.rhea_snapshot_sha256,
                "projection_digest": self.rhea_projection_digest,
                "entity_map_digest": self.rhea_entity_map_digest,
                "reaction_ids": list(self.rhea_reaction_ids),
                "mapped_analytes": [item.rhea_analyte for item in self.mapping],
                "unmapped_analytes": [item.analyte for item in self.unmapped],
                "context_taxon_id": self.rhea_context_taxon_id,
                "organism": self.structure_organism,
                "structure_taxon_id": self.structure_taxon_id,
                "role": "independent structural evidence; not the observation source",
            },
            "data": {
                "context_id": self.data_context_id,
                "organism": self.data_organism,
                "taxon_id": self.data_taxon_id,
                "snapshot_id": self.data_snapshot_id,
                "provider": self.data_provider,
                "dataset_name": self.data_dataset_name,
                "dataset_url": self.data_dataset_url,
                "license": self.data_license,
                "manifest_sha256": self.data_manifest_sha256,
                "snapshot_digest": self.data_snapshot_digest,
                "source_files": _jsonable(self.data_source_files),
                "subset_files": _jsonable(self.data_subset_files),
                "dataset_sha256": self.dataset_sha256,
                "dataset_uri": self.dataset_uri,
                "entity_map_version": self.entity_map_version,
                "entity_map_digest": self.entity_map_digest,
                "sample_ids": list(self.sample_ids),
                "times": list(self.times),
                "time_unit": self.time_unit,
                "time_origin": self.time_origin,
                "time_design": self.time_design,
                "n_mapped_states": len(self.mapping),
                "n_samples": len(self.sample_ids),
                "n_values": len(self.mapping) * len(self.sample_ids),
            },
            "thresholds": _jsonable(self.thresholds),
            "mapping": [item.to_dict() for item in self.mapping],
            "unmapped": [item.to_dict() for item in self.unmapped],
            "gates": [item.to_dict() for item in self.gates],
            "readiness": _jsonable(self.readiness),
            "calibration": {
                "state": self.calibration_state,
                "reason": self.calibration_reason,
                "refs": _jsonable(self.calibration_refs),
                "fit_ready": self.fit_ready,
                "identify_ready": self.identify_ready,
            },
            "g4_decision": self.g4_decision,
            "g4_blockers": list(self.g4_blockers),
            "intended_claims": list(self.intended_claims),
            "nonidentifiable_claims": list(self.nonidentifiable_claims),
            "disabled_claims": list(self.disabled_claims),
            "problem_digest": self.problem_digest,
            "model_digest": self.model_digest,
            "observation_spec_digest": self.observation_spec_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._base_payload()
        payload["report_digest"] = self.report_digest
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        lines: list[str] = [
            "# Stage-G real-data observation integration",
            "",
            f"- **Schema**: `{STAGE_G_REAL_DATA_SCHEMA}`",
            f"- **Scope**: {self.scope}",
            f"- **Report digest**: `{self.report_digest}`",
            f"- **G4 decision**: `{self.g4_decision}`",
            f"- **fit_ready**: `{self.fit_ready}` | **identify_ready**: `{self.identify_ready}` "
            f"| **simulation_ready**: `{self.simulation_ready}`",
            "",
            "## Sources",
            "",
            "| Role | Identity | Digest |",
            "|---|---|---|",
            f"| Rhea structure | release `{self.rhea_release}`, reactions `{', '.join(self.rhea_reaction_ids)}` "
            f"| `{self.rhea_snapshot_sha256}` |",
            f"| Rhea projection | map `{self.entity_map_version}` | `{self.rhea_projection_digest}` |",
            f"| Rhea entity map | {len(self.mapping) + len(self.unmapped)} declared source analytes "
            f"| `{self.rhea_entity_map_digest}` |",
            f"| Observations | `{self.data_snapshot_id}` ({self.data_provider}, {self.data_license}) "
            f"| `{self.data_manifest_sha256}` |",
            f"| Ingested data | `{self.data_subset_files}` | `{self.dataset_sha256}` |",
            "",
            "## Exact state mapping",
            "",
            "| G1 state | Qualified state | Rhea analyte | ChEBI | Source analyte | Source row |",
            "|---|---|---|---|---|---|",
        ]
        for item in self.mapping:
            lines.append(
                f"| {item.state_id} | `{item.qualified_state_id}` | {item.rhea_analyte} "
                f"| `{item.chebi_id}` | {item.source_analyte_name} | {item.source_row} |"
            )
        lines.extend([
            "",
            "## Explicitly unmapped analytes",
            "",
            "| Analyte | Source row | Reason |",
            "|---|---|---|",
        ])
        for item in self.unmapped:
            lines.append(f"| {item.analyte} | {item.source_row} | {item.reason} |")
        lines.extend([
            "",
            "## Sample / time axis",
            "",
            f"- Times (`{self.time_unit}`): {', '.join(str(item) for item in self.times)}",
            f"- Source sample IDs: {', '.join(self.sample_ids)}",
            f"- Origin: {self.time_origin}",
            f"- Design: {self.time_design}",
            "",
            "## Gates",
            "",
            "| Gate | Status | Expected | Actual |",
            "|---|---|---|---|",
        ])
        for gate in self.gates:
            lines.append(
                f"| `{gate.gate_id}` | {gate.status.value} | {_short(gate.expected, 90)} "
                f"| {_short(gate.actual, 90)} |"
            )
        lines.extend([
            "",
            "## Calibration and readiness",
            "",
            f"- Calibration state: `{self.calibration_state}`",
            f"- Calibration reason: {self.calibration_reason}",
            f"- Readiness: {_short(self.readiness)}",
            f"- G4 blockers: {', '.join(self.g4_blockers)}",
            "",
            "## Disabled claims",
            "",
            ", ".join(f"`{item}`" for item in self.disabled_claims),
            "",
        ])
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class StageGRealDataIntegration:
    """Verified local observation integration plus its documented report.

    The object owns read-only arrays, so equality is identity-based
    (``eq=False``); use :attr:`report` for deterministic replay checks.
    """

    slice: G1RheaSlice
    projection: RheaPathwayProjection
    snapshot: IntensityTableSnapshot
    table: IntensityTable
    entity_map: AnalyteEntityMapSpec
    panel: RealIntensityPanel
    kernel: ObservationKernel
    problem: ProblemSpec
    model: ModelSpec
    binding: DataBinding
    dataset: IntensityDataset
    dataset_ref: Mapping[str, Any]
    path: Path
    mapping: tuple[StageGRealObservationMapping, ...]
    unmapped: tuple[StageGRealUnmappedAnalyte, ...]
    report: StageGRealDataIntegrationReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_ref", FrozenMap(self.dataset_ref))
        object.__setattr__(self, "mapping", tuple(self.mapping))
        object.__setattr__(self, "unmapped", tuple(self.unmapped))
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.report, StageGRealDataIntegrationReport):
            _fail("E-SCHEMA-001", "/report", "StageGRealDataIntegrationReport", type(self.report).__name__)

    @property
    def readiness(self) -> Mapping[str, Any]:
        return self.report.readiness

    @property
    def fit_ready(self) -> bool:
        return self.report.fit_ready

    @property
    def identify_ready(self) -> bool:
        return self.report.identify_ready

    @property
    def mapped_state_ids(self) -> tuple[str, ...]:
        return self.report.mapped_state_ids

    @property
    def digest(self) -> str:
        return self.report.report_digest

    def to_dict(self) -> dict[str, Any]:
        return self.report.to_dict()


# ---------------------------------------------------------------------------
# Species-neutral observation analysis


@dataclass(frozen=True)
class StageGRealDataObservationReport(FrozenSpec):
    """Documented, species-neutral observation report and truthful NO_GO decision.

    The report records the *data* organism (*Anopheles gambiae*, taxon ``7165``)
    and the *structure* organism (*Drosophila melanogaster*, taxon ``7227``)
    independently.  It never claims that the observations belong to the
    structural species: ``integration_decision`` is ``NO_GO`` because binding
    the two crosses taxa, and that refusal is the documented contract.
    """

    data_snapshot_id: str
    data_provider: str
    data_dataset_name: str
    data_dataset_url: str
    data_license: str
    data_citation: str
    data_manifest_sha256: str
    data_source_files: Mapping[str, str]
    data_subset_files: Mapping[str, str]
    data_snapshot_digest: str
    data_context_id: str
    data_organism: str
    data_organism_common_name: str
    data_taxon_id: int
    data_condition: str

    rhea_release: str
    rhea_snapshot_sha256: str
    rhea_projection_digest: str
    rhea_entity_map_digest: str
    rhea_reaction_ids: tuple[str, ...]
    structure_organism: str
    structure_taxon_id: int

    entity_map_version: str
    entity_map_digest: str

    sample_ids: tuple[str, ...]
    times: tuple[float, ...]
    time_unit: str
    time_origin: str
    time_design: str

    mapping: tuple[StageGRealObservationMapping, ...]
    unmapped: tuple[StageGRealUnmappedAnalyte, ...]
    gates: tuple[StageGRealDataGate, ...]
    thresholds: Mapping[str, Any]

    integration_decision: str
    integration_blockers: tuple[str, ...]
    cross_taxon: Mapping[str, Any]
    readiness: Mapping[str, bool]

    dataset_sha256: str
    dataset_uri: str
    scope: str = G1_REAL_DATA_OBSERVATION_SCOPE

    def __post_init__(self) -> None:
        for name in (
            "data_snapshot_id", "data_provider", "data_dataset_name", "data_dataset_url",
            "data_license", "data_citation", "data_snapshot_digest", "data_context_id",
            "data_organism", "data_organism_common_name", "data_condition",
            "rhea_release", "structure_organism", "entity_map_version", "time_unit",
            "time_origin", "time_design", "integration_decision", "scope",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), f"/{name}"))
        for name in (
            "data_manifest_sha256", "rhea_snapshot_sha256", "rhea_projection_digest",
            "rhea_entity_map_digest", "entity_map_digest", "dataset_sha256",
        ):
            object.__setattr__(self, name, _sha256_text(getattr(self, name), f"/{name}"))
        for name in ("data_taxon_id", "structure_taxon_id"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                _fail("E-SCHEMA-001", f"/{name}", "a positive NCBI taxon ID", value)
        object.__setattr__(self, "times", _finite_times(self.times, "/times"))
        object.__setattr__(self, "sample_ids", _text_tuple(self.sample_ids, "/sample_ids"))
        if len(self.times) != len(self.sample_ids):
            _fail("E-TIME-001", "/times", "one physical time per sample", len(self.times))
        if self.time_unit != G1_REAL_DATA_TIME_UNIT:
            _fail("E-TIME-001", "/time_unit", G1_REAL_DATA_TIME_UNIT, self.time_unit)
        object.__setattr__(self, "rhea_reaction_ids", _text_tuple(self.rhea_reaction_ids, "/rhea_reaction_ids"))
        object.__setattr__(self, "mapping", tuple(self.mapping))
        object.__setattr__(self, "unmapped", tuple(self.unmapped))
        object.__setattr__(self, "gates", tuple(self.gates))
        for item in self.mapping:
            if not isinstance(item, StageGRealObservationMapping):
                _fail("E-SCHEMA-001", "/mapping", "StageGRealObservationMapping entries", type(item).__name__)
        for item in self.unmapped:
            if not isinstance(item, StageGRealUnmappedAnalyte):
                _fail("E-SCHEMA-001", "/unmapped", "StageGRealUnmappedAnalyte entries", type(item).__name__)
        for item in self.gates:
            if not isinstance(item, StageGRealDataGate):
                _fail("E-SCHEMA-001", "/gates", "StageGRealDataGate entries", type(item).__name__)
        readiness = dict(self.readiness)
        required = {
            "observation_analysis_ready", "observation_binding_ready",
            "simulation_ready", "fit_ready", "identify_ready",
        }
        missing = sorted(required - set(readiness))
        if missing:
            _fail("E-SCHEMA-001", "/readiness", f"the keys {sorted(required)}", sorted(readiness))
        if any(not isinstance(readiness[key], bool) for key in required):
            _fail("E-SCHEMA-001", "/readiness", "boolean readiness flags", readiness)
        if readiness["observation_binding_ready"]:
            _fail(
                "E-CONTEXT-001", "/readiness/observation_binding_ready",
                "False: a cross-taxon observation is never bound",
                {"data_taxon_id": self.data_taxon_id, "structure_taxon_id": self.structure_taxon_id},
            )
        if any(readiness[key] for key in ("simulation_ready", "fit_ready", "identify_ready")):
            _fail("E-CLAIM-001", "/readiness", "closed simulation/fit/identify gates", readiness)
        if self.data_organism != G1_REAL_DATA_ORGANISM or self.data_taxon_id != G1_REAL_DATA_TAXON_ID:
            _fail(
                "E-CONTEXT-001", "/data_taxon_id",
                {"organism": G1_REAL_DATA_ORGANISM, "taxon_id": G1_REAL_DATA_TAXON_ID},
                {"organism": self.data_organism, "taxon_id": self.data_taxon_id},
                remedy="The pinned PLOS Biology data are Anopheles gambiae, not Drosophila.",
            )
        cross_taxon = dict(self.cross_taxon)
        if (
            cross_taxon.get("data_taxon_id") != self.data_taxon_id
            or cross_taxon.get("structure_taxon_id") != self.structure_taxon_id
            or cross_taxon.get("same_taxon") != (self.data_taxon_id == self.structure_taxon_id)
            or cross_taxon.get("binding_refused") != (self.data_taxon_id != self.structure_taxon_id)
        ):
            _fail("E-CONTEXT-001", "/cross_taxon", "a consistent data/structure taxon record", cross_taxon)
        if self.integration_decision not in {"GO", "NO_GO"}:
            _fail("E-CLAIM-001", "/integration_decision", "GO or NO_GO", self.integration_decision)
        if self.integration_decision == "GO":
            _fail(
                "E-CLAIM-001", "/integration_decision",
                "NO_GO for the cross-taxon pinned source",
                {"data_taxon_id": self.data_taxon_id, "structure_taxon_id": self.structure_taxon_id},
            )
        object.__setattr__(self, "readiness", FrozenMap(readiness))
        object.__setattr__(self, "thresholds", FrozenMap(self.thresholds))
        object.__setattr__(self, "data_source_files", FrozenMap(self.data_source_files))
        object.__setattr__(self, "data_subset_files", FrozenMap(self.data_subset_files))
        object.__setattr__(self, "cross_taxon", FrozenMap(self.cross_taxon))
        object.__setattr__(self, "integration_blockers", tuple(self.integration_blockers))
        if G1_REAL_DATA_CROSS_TAXON_BLOCKER not in self.integration_blockers:
            _fail(
                "E-CONTEXT-001", "/integration_blockers",
                G1_REAL_DATA_CROSS_TAXON_BLOCKER, self.integration_blockers,
            )
        super().__post_init__()

    @property
    def ok(self) -> bool:
        """Whether every blocking *observation-analysis* gate passed."""

        return all(gate.passed for gate in self.gates if gate.blocking)

    @property
    def blocking_gates(self) -> tuple[StageGRealDataGate, ...]:
        return tuple(gate for gate in self.gates if gate.blocking)

    @property
    def observation_analysis_ready(self) -> bool:
        return bool(self.readiness["observation_analysis_ready"])

    @property
    def observation_binding_ready(self) -> bool:
        return bool(self.readiness["observation_binding_ready"])

    @property
    def simulation_ready(self) -> bool:
        return bool(self.readiness["simulation_ready"])

    @property
    def fit_ready(self) -> bool:
        return bool(self.readiness["fit_ready"])

    @property
    def identify_ready(self) -> bool:
        return bool(self.readiness["identify_ready"])

    @property
    def mapped_state_ids(self) -> tuple[str, ...]:
        return tuple(item.state_id for item in self.mapping)

    @property
    def report_digest(self) -> str:
        payload = self._base_payload()
        payload["data"].pop("dataset_uri", None)
        return stable_digest(payload)

    def _base_payload(self) -> dict[str, Any]:
        return {
            "schema": STAGE_G_REAL_DATA_OBSERVATION_SCHEMA,
            "scope": self.scope,
            "data": {
                "snapshot_id": self.data_snapshot_id,
                "provider": self.data_provider,
                "dataset_name": self.data_dataset_name,
                "dataset_url": self.data_dataset_url,
                "license": self.data_license,
                "citation": self.data_citation,
                "manifest_sha256": self.data_manifest_sha256,
                "snapshot_digest": self.data_snapshot_digest,
                "source_files": _jsonable(self.data_source_files),
                "subset_files": _jsonable(self.data_subset_files),
                "dataset_sha256": self.dataset_sha256,
                "dataset_uri": self.dataset_uri,
                "context_id": self.data_context_id,
                "organism": self.data_organism,
                "organism_common_name": self.data_organism_common_name,
                "taxon_id": self.data_taxon_id,
                "condition": self.data_condition,
                "sample_ids": list(self.sample_ids),
                "times": list(self.times),
                "time_unit": self.time_unit,
                "time_origin": self.time_origin,
                "time_design": self.time_design,
                "n_mapped_states": len(self.mapping),
                "n_unmapped_analytes": len(self.unmapped),
                "n_samples": len(self.sample_ids),
                "n_values": len(self.mapping) * len(self.sample_ids),
            },
            "rhea": {
                "release": self.rhea_release,
                "snapshot_sha256": self.rhea_snapshot_sha256,
                "projection_digest": self.rhea_projection_digest,
                "entity_map_digest": self.rhea_entity_map_digest,
                "reaction_ids": list(self.rhea_reaction_ids),
                "organism": self.structure_organism,
                "taxon_id": self.structure_taxon_id,
                "role": "independent structural evidence; not the observation source",
            },
            "entity_map": {
                "version": self.entity_map_version,
                "digest": self.entity_map_digest,
            },
            "mapping": [item.to_dict() for item in self.mapping],
            "unmapped": [item.to_dict() for item in self.unmapped],
            "gates": [item.to_dict() for item in self.gates],
            "thresholds": _jsonable(self.thresholds),
            "cross_taxon": _jsonable(self.cross_taxon),
            "integration_decision": self.integration_decision,
            "integration_blockers": list(self.integration_blockers),
            "readiness": _jsonable(self.readiness),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._base_payload()
        payload["report_digest"] = self.report_digest
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        lines: list[str] = [
            "# Stage-G species-neutral real-data observation analysis",
            "",
            f"- **Schema**: `{STAGE_G_REAL_DATA_OBSERVATION_SCHEMA}`",
            f"- **Scope**: {self.scope}",
            f"- **Report digest**: `{self.report_digest}`",
            f"- **Integration decision**: `{self.integration_decision}` "
            f"(blockers: {', '.join(self.integration_blockers)})",
            f"- **Readiness**: {_short(self.readiness)}",
            "",
            "## Organisms (never conflated)",
            "",
            "| Role | Organism | NCBI taxon | Identity |",
            "|---|---|---|---|",
            f"| Observations | {self.data_organism} | {self.data_taxon_id} | "
            f"`{self.data_snapshot_id}`, {self.data_condition} |",
            f"| Structure | {self.structure_organism} | {self.structure_taxon_id} | "
            f"independent Rhea/UniProt evidence, release `{self.rhea_release}` |",
            "",
            "## Sources",
            "",
            "| Role | Identity | Digest |",
            "|---|---|---|",
            f"| Data manifest | `{self.data_snapshot_id}` ({self.data_provider}, {self.data_license}) "
            f"| `{self.data_manifest_sha256}` |",
            f"| Rhea snapshot | release `{self.rhea_release}`, reactions "
            f"`{', '.join(self.rhea_reaction_ids)}` | `{self.rhea_snapshot_sha256}` |",
            f"| Rhea projection | map `{self.entity_map_version}` | `{self.rhea_projection_digest}` |",
            f"| Observation NPZ | deterministic artifact | `{self.dataset_sha256}` |",
            "",
            "## Exact analyte / state identity map (observation layer only)",
            "",
            "| G1 state | Qualified state | Rhea analyte | ChEBI | Source analyte | Source row |",
            "|---|---|---|---|---|---|",
        ]
        for item in self.mapping:
            lines.append(
                f"| {item.state_id} | `{item.qualified_state_id}` | {item.rhea_analyte} "
                f"| `{item.chebi_id}` | {item.source_analyte_name} | {item.source_row} |"
            )
        lines.extend([
            "",
            "## Explicitly unmapped analytes",
            "",
            "| Analyte | Source row | Reason |",
            "|---|---|---|",
        ])
        for item in self.unmapped:
            lines.append(f"| {item.analyte} | {item.source_row} | {item.reason} |")
        lines.extend([
            "",
            "## Sample / time axis",
            "",
            f"- Times (`{self.time_unit}`): {', '.join(str(item) for item in self.times)}",
            f"- Source sample IDs: {', '.join(self.sample_ids)}",
            f"- Origin: {self.time_origin}",
            f"- Design: {self.time_design}",
            "",
            "## Gates",
            "",
            "| Gate | Status | Expected | Actual |",
            "|---|---|---|---|",
        ])
        for gate in self.gates:
            lines.append(
                f"| `{gate.gate_id}` | {gate.status.value} | {_short(gate.expected, 90)} "
                f"| {_short(gate.actual, 90)} |"
            )
        lines.extend([
            "",
            "## Cross-taxon decision",
            "",
            f"- Data organism: {self.data_organism} (taxon {self.data_taxon_id})",
            f"- Structure organism: {self.structure_organism} (taxon {self.structure_taxon_id})",
            f"- Binding refused: `E-CONTEXT-001` before any binding",
            f"- Integration decision: `{self.integration_decision}`",
            "",
        ])
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class StageGRealDataObservationAnalysis:
    """Verified species-neutral observation analysis (never bound to a model)."""

    projection: RheaPathwayProjection
    snapshot: IntensityTableSnapshot
    table: IntensityTable
    entity_map: AnalyteEntityMapSpec
    panel: RealIntensityPanel
    mapping: tuple[StageGRealObservationMapping, ...]
    unmapped: tuple[StageGRealUnmappedAnalyte, ...]
    gates: tuple[StageGRealDataGate, ...]
    thresholds: Mapping[str, Any]
    times: tuple[float, ...]
    samples: tuple[str, ...]
    path: Path
    dataset_ref: Mapping[str, Any]
    report: StageGRealDataObservationReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_ref", FrozenMap(self.dataset_ref))
        object.__setattr__(self, "mapping", tuple(self.mapping))
        object.__setattr__(self, "unmapped", tuple(self.unmapped))
        object.__setattr__(self, "gates", tuple(self.gates))
        object.__setattr__(self, "thresholds", FrozenMap(self.thresholds))
        object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.report, StageGRealDataObservationReport):
            _fail(
                "E-SCHEMA-001", "/report", "StageGRealDataObservationReport",
                type(self.report).__name__,
            )

    @property
    def integration_decision(self) -> str:
        return self.report.integration_decision

    @property
    def blockers(self) -> tuple[str, ...]:
        return self.report.integration_blockers

    @property
    def readiness(self) -> Mapping[str, bool]:
        return self.report.readiness

    @property
    def data_organism(self) -> str:
        return self.report.data_organism

    @property
    def data_taxon_id(self) -> int:
        return self.report.data_taxon_id

    @property
    def structure_organism(self) -> str:
        return self.report.structure_organism

    @property
    def structure_taxon_id(self) -> int:
        return self.report.structure_taxon_id

    @property
    def mapped_state_ids(self) -> tuple[str, ...]:
        return self.report.mapped_state_ids

    @property
    def digest(self) -> str:
        return self.report.report_digest

    def to_dict(self) -> dict[str, Any]:
        return self.report.to_dict()


# ---------------------------------------------------------------------------
# Public builders


def default_stage_g_real_data_fixture() -> Path:
    """Return the pinned Anopheles gambiae metabolome time-series fixture path."""

    return (
        Path(__file__).resolve().parents[2]
        / "tests" / "fixtures" / "plos_biology_metabolome_time_subset"
    )


def _time_gate(
    snapshot: IntensityTableSnapshot,
    table: IntensityTable,
    expected_times: tuple[float, ...],
    expected_samples: tuple[str, ...],
) -> StageGRealDataGate:
    declaration = snapshot.subset_rule.get("time")
    expected = {
        "kind": "physical",
        "times": list(expected_times),
        "unit": G1_REAL_DATA_TIME_UNIT,
        "origin": G1_REAL_DATA_TIME_ORIGIN,
        "sample_ids": list(expected_samples),
        "minimum_slices": G1_REAL_DATA_THRESHOLDS["required_time_slices"],
    }
    actual: dict[str, Any] = {"declaration": _jsonable(declaration) if declaration is not None else None}
    passed = False
    if isinstance(declaration, Mapping):
        kind = declaration.get("kind")
        origin = declaration.get("origin")
        design = declaration.get("design")
        raw_values = declaration.get("values")
        declared_samples = declaration.get("sample_ids")
        try:
            values = _finite_times(raw_values, "/snapshot.json/subset_rule/time/values")
        except ContractError:
            values = ()
        try:
            samples = _text_tuple(declared_samples, "/snapshot.json/subset_rule/time/sample_ids")
        except ContractError:
            samples = ()
        passed = bool(
            kind == "physical"
            and declaration.get("unit") == G1_REAL_DATA_TIME_UNIT
            and isinstance(origin, str) and origin.strip()
            and isinstance(design, str) and "not an individual trajectory" in design.lower()
            and values == expected_times
            and samples == expected_samples
            and samples == tuple(table.sample_ids)
            and len(values) >= int(G1_REAL_DATA_THRESHOLDS["required_time_slices"])
            and len(values) == len(samples)
        )
        actual = {
            "kind": kind,
            "values": list(values),
            "unit": declaration.get("unit"),
            "origin": origin,
            "design": design,
            "sample_ids": list(samples),
            "table_sample_ids": list(table.sample_ids),
        }
    return _gate(
        "G1-REAL-PHYSICAL-TIME",
        "E-TIME-001",
        expected=expected,
        actual=actual,
        passed=passed,
        detail=(
            "Use the pinned physical 6/24/38 h labels with the declared source sample IDs; "
            "cross-sectional samples are not an individual trajectory."
        ),
    )


def _structure_gate(projection: RheaPathwayProjection) -> StageGRealDataGate:
    expected = {
        "release": G1_RELEASE,
        "snapshot_sha256": G1_SNAPSHOT_DIGEST,
        "reaction_count": G1_REAL_DATA_THRESHOLDS["required_reactions"],
        "mapped_analytes": list(G1_REAL_DATA_MAPPED_ANALYTES),
        "unmapped_analytes": list(G1_REAL_DATA_UNMAPPED_ANALYTES),
        "structure_taxon_id": G1_REAL_DATA_STRUCTURE_TAXON_ID,
    }
    actual = {
        "release": projection.release,
        "snapshot_sha256": projection.snapshot_digest,
        "reaction_count": len(projection.reactions),
        "reaction_ids": [item.reaction_id for item in projection.reactions],
        "mapped_analytes": list(projection.mapped_analytes),
        "unmapped_analytes": list(projection.unmapped_analytes),
        "context_taxon_id": projection.context_taxon_id,
        "structure_organism": G1_REAL_DATA_STRUCTURE_ORGANISM,
        "structure_ready": bool(projection.readiness.get("structure_ready", False)),
    }
    passed = bool(
        projection.release == G1_RELEASE
        and projection.snapshot_digest == G1_SNAPSHOT_DIGEST
        and len(projection.reactions) == int(G1_REAL_DATA_THRESHOLDS["required_reactions"])
        and set(projection.mapped_analytes) == set(G1_REAL_DATA_MAPPED_ANALYTES)
        and set(projection.unmapped_analytes) == set(G1_REAL_DATA_UNMAPPED_ANALYTES)
        and projection.context_taxon_id == G1_REAL_DATA_STRUCTURE_TAXON_ID
        and bool(projection.readiness.get("structure_ready", False))
    )
    return _gate(
        "G1-REAL-RHEA-STRUCTURE",
        "E-SOURCE-002",
        expected=expected,
        actual=actual,
        passed=passed,
        detail=(
            "Only the pinned Rhea 2026_04 pyrimidine slice with the independent "
            "Drosophila melanogaster taxon 7227 structure may be reused as structural evidence."
        ),
    )


def _build_mapping(
    projection: RheaPathwayProjection,
    table: IntensityTable,
) -> tuple[tuple[StageGRealObservationMapping, ...], tuple[StageGRealUnmappedAnalyte, ...]]:
    dynamic_chebi = {
        canonical: chebi for chebi, canonical in projection.canonical_by_chebi.items()
    }
    mappings: list[StageGRealObservationMapping] = []
    for rhea_analyte, local_state in G1_STATE_IDS:
        row = table.analyte_index(rhea_analyte)
        if row is None:
            _fail(
                "E-MAP-001", "/mapping",
                f"a verified source row for Rhea analyte {rhea_analyte!r}",
                list(table.analyte_ids),
            )
        name = table.analyte_names[row]
        if name != rhea_analyte:
            _fail(
                "E-MAP-001", f"/mapping/{rhea_analyte}/name",
                "an exact name-level match between source and Rhea analyte label", name,
            )
        chebi = dynamic_chebi[rhea_analyte]
        mappings.append(StageGRealObservationMapping(
            state_id=local_state,
            qualified_state_id=f"{G1_MODULE_ID}:{local_state}",
            rhea_analyte=rhea_analyte,
            chebi_id=chebi,
            source_analyte_id=table.analyte_ids[row],
            source_analyte_name=name,
            source_row=row,
            evidence=(
                f"exact Rhea {projection.release} analyte label {rhea_analyte!r} -> ChEBI {chebi} "
                f"-> G1 state {local_state!r}; snapshot {projection.snapshot_digest[:16]}..."
            ),
        ))
    mapped_labels = {item.rhea_analyte for item in mappings}
    unmapped = tuple(
        StageGRealUnmappedAnalyte(
            analyte=table.analyte_ids[row],
            reason=G1_REAL_DATA_UNMAPPED_REASON,
            source_row=row,
        )
        for row in range(len(table.analyte_ids))
        if table.analyte_ids[row] not in mapped_labels
    )
    return tuple(mappings), unmapped


def _observation_spec(
    *,
    observation_id: str,
    snapshot: IntensityTableSnapshot,
    dataset_ref: Mapping[str, Any],
    entity_map: AnalyteEntityMapSpec,
    mapping: Sequence[StageGRealObservationMapping],
    projection: RheaPathwayProjection,
    model: ModelSpec,
    response_scale: float,
    sigma: float,
    times: tuple[float, ...],
    time_origin: str,
    time_design: str,
    intended_claims: tuple[str, ...],
) -> ObservationSpec:
    entities = []
    mapping_by_entity = {item.qualified_state_id: item for item in mapping}
    for entry in entity_map.entries:
        item = mapping_by_entity[entry.entity_id]
        reaction_ids = tuple(
            reaction.reaction_id
            for reaction in projection.reactions
            if any(
                participant.chebi_id == item.chebi_id
                for participant in reaction.reactants + reaction.products
            )
        )
        entities.append({
            "entity_id": entry.entity_id,
            "entity_type": entry.entity_type,
            "compartment": entry.compartment,
            "external_ids": {
                "source_analyte_id": item.source_analyte_id,
                "rhea_analyte": item.rhea_analyte,
                "chebi": item.chebi_id,
                "rhea_reaction_ids": list(reaction_ids),
            },
            "mapping_evidence": item.evidence,
        })
    time_values = tuple(float(item) for item in times)
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality=G1_REAL_DATA_MODALITY,
        dataset_ref=dataset_ref,
        entity_map={
            "map_version": entity_map.map_version,
            "entities": tuple(entities),
            "mapping_source": f"Rhea {projection.release} {projection.snapshot_digest}",
        },
        observed_variables=(
            {
                "name": f"{observation_id}_values",
                "values_ref": "values",
                "data_type": "float",
                "support": "positive_real",
                "unit": "1",
                "semantics": G1_REAL_DATA_SEMANTICS,
                "axes": ("time", "analyte"),
            },
        ),
        state={
            "dynamic_layers": ("ODE",),
            "variables": tuple(
                {
                    "state_id": item.qualified_state_id,
                    "entity_id": item.qualified_state_id,
                    "semantics": "dimensionless_pyrimidine_carrier_state",
                    "unit": "1",
                    "support": "nonnegative_real",
                    "volume_ref": None,
                }
                for item in mapping
            ),
            "physical_decoder_ref": None,
        },
        coordinates={
            "sample_key": "time",
            "entity_axis": "analyte",
            "entity_label": G1_REAL_DATA_ENTITY_LABEL,
            "time": {
                "kind": "physical",
                "values_ref": "time",
                "unit": G1_REAL_DATA_TIME_UNIT,
                "origin": time_origin,
                "design": time_design,
                "values": list(time_values),
                "source_sample_ids": [],
            },
        },
        design={
            "context_key": "biological_context",
            "batch_key": "processing_batch",
            "sample_manifest_ref": f"{snapshot.snapshot_id}-sample-manifest-v1",
            "context_id": G1_REAL_DATA_CONTEXT_ID,
            "organism": G1_REAL_DATA_ORGANISM,
            "organism_taxon_id": G1_REAL_DATA_TAXON_ID,
            "independence": time_design,
            "cross_context_stitched": False,
            "calibration_state": "uncalibrated",
        },
        observation_operator={
            "kernel_ref": observation_id,
            "operator_type": "instrument_response",
            "expression_ref": "lognormal_intensity_response:1.0",
            "parameters": {
                "response_scale": {
                    "role": "declared dimensionless response hypothesis; never estimated",
                    "value": response_scale,
                },
                "sigma": {
                    "role": "declared log-scale measurement-noise hypothesis; never estimated",
                    "value": sigma,
                },
                "detection_limit": None,
                "calibration_refs": dict(snapshot.calibration_refs),
            },
            "map_from_state_to_observation": "I = response_scale * C * exp(eps), eps ~ Normal(0, sigma^2)",
            "state_unit": "1",
            "observed_unit": "1",
        },
        likelihood={
            "family": "lognormal",
            "support": "positive_real",
            "dispersion_semantics": "declared log-scale measurement noise; not identified from the panel",
            "parameter_refs": {"sigma": "sigma"},
            "independence_assumptions": ("state_element",),
        },
        intended_claims=intended_claims,
        identifiability={
            "assumptions": (
                "declared_instrument_response_hypothesis",
                "no_absolute_calibration",
                "conditional_independence_per_state_element",
                "cross_sectional_samples_not_individual_trajectory",
            ),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": G1_REAL_DATA_NONIDENTIFIABLE,
            "calibration_state": "uncalibrated",
        },
        validation={
            "compile_policy_ref": "stage-g1-real-data-observation-v1",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64", "stream": "unused_without_simulation"},
            "model_digest": model.model_digest,
        },
    )


def _calibration_state(snapshot: IntensityTableSnapshot) -> tuple[str, str]:
    refs = {str(key): str(value) for key, value in snapshot.calibration_refs.items()}
    curve = refs.get("calibration_curve", "").lower()
    standard = refs.get("internal_standard", "").lower()
    if "none declared" in curve and "none declared" in standard:
        reason = refs.get(
            "note",
            "the source declares no spike-in, internal standard or calibration curve",
        )
        return "uncalibrated", reason
    return "declared_unverified", json.dumps(refs, sort_keys=True)


@dataclass(frozen=True)
class _PreparedRealDataObservation:
    """Internal species-neutral observation verification result (never bound)."""

    projection: RheaPathwayProjection
    snapshot: IntensityTableSnapshot
    table: IntensityTable
    entity_map: AnalyteEntityMapSpec
    panel: RealIntensityPanel
    mapping: tuple[StageGRealObservationMapping, ...]
    unmapped: tuple[StageGRealUnmappedAnalyte, ...]
    gates: tuple[StageGRealDataGate, ...]
    times: tuple[float, ...]
    samples: tuple[str, ...]
    path: Path
    dataset_ref: Mapping[str, Any]
    dataset_file_ref: Mapping[str, Any]
    dataset_sha256: str
    manifest_sha256: str
    readiness: Mapping[str, bool]
    response_scale: float
    sigma: float
    observation_id: str
    intended_claims: tuple[str, ...]


def _prepare_real_data_observation(
    fixture_directory: str | Path | None = None,
    work_directory: str | Path | None = None,
    *,
    rhea_snapshot_path: str | Path | None = None,
    expected_rhea_digest: str = G1_SNAPSHOT_DIGEST,
    expected_data_manifest_sha256: str = G1_REAL_DATA_MANIFEST_SHA256,
    expected_source_digests: Mapping[str, str] | None = None,
    expected_times: Sequence[float] = G1_REAL_DATA_TIMES,
    expected_samples: Sequence[str] = G1_REAL_DATA_SAMPLES,
    response_scale: float = G1_REAL_DATA_RESPONSE_SCALE,
    sigma: float = G1_REAL_DATA_SIGMA,
    observation_id: str = G1_REAL_DATA_OBSERVATION_ID,
    intended_claims: Sequence[str] = G1_REAL_DATA_INTENDED_CLAIMS,
) -> _PreparedRealDataObservation:
    """Verify the pinned source and build the observation panel without binding.

    This is the shared, species-neutral preparation step.  It never calls
    ``bind_observation``, ``bind_problem``, ``attach_observation_data`` or
    ``load_intensity_data``.
    """

    expected_rhea_digest = _sha256_text(expected_rhea_digest, "/expected_rhea_digest")
    expected_manifest = _sha256_text(
        expected_data_manifest_sha256, "/expected_data_manifest_sha256",
    )
    times = _finite_times(expected_times, "/expected_times")
    samples = _text_tuple(expected_samples, "/expected_samples")
    if len(times) != len(samples):
        _fail(
            "E-TIME-001", "/expected_times", "one physical time per declared sample",
            {"times": times, "samples": samples},
        )
    if len(times) < int(G1_REAL_DATA_THRESHOLDS["required_time_slices"]):
        _fail(
            "E-TIME-001", "/expected_times",
            f"at least {G1_REAL_DATA_THRESHOLDS['required_time_slices']} physical time slices",
            times,
        )
    scale = _positive(response_scale, "/response_scale")
    noise = _positive(sigma, "/sigma")
    observation_id = _text(observation_id, "/observation_id")
    claims = _text_tuple(intended_claims, "/intended_claims")
    disallowed = sorted(set(claims) - set(INTENSITY_ALLOWED_CLAIMS))
    if disallowed:
        _fail(
            "E-CLAIM-001", "/intended_claims",
            f"only {list(INTENSITY_ALLOWED_CLAIMS)} for a relative-intensity panel", disallowed,
        )
    validate_intensity_declarations(
        intended_claims=claims,
        nonidentifiable_claims=G1_REAL_DATA_NONIDENTIFIABLE,
        mandatory_nonidentifiable=METABOLOME_NONIDENTIFIABLE,
        identifiable_parameter_refs=(),
        time={
            "kind": "physical",
            "values_ref": "time",
            "unit": G1_REAL_DATA_TIME_UNIT,
            "origin": G1_REAL_DATA_TIME_ORIGIN,
            "values": list(times),
        },
        design={"batch_key": "processing_batch", "context_key": "biological_context"},
    )

    projection = load_g1_rhea_projection(rhea_snapshot_path)
    if projection.snapshot_digest != expected_rhea_digest:
        _fail(
            "E-REF-001", "/rhea/snapshot_sha256", expected_rhea_digest,
            projection.snapshot_digest,
            remedy="The Stage-G1 pinned Rhea snapshot is the only accepted structure source.",
        )

    fixture = (
        Path(fixture_directory) if fixture_directory is not None
        else default_stage_g_real_data_fixture()
    )
    if not fixture.is_dir():
        _fail("E-REF-001", "/fixture_directory", "an existing pinned fixture directory", str(fixture))
    manifest_path = fixture / "snapshot.json"
    manifest_sha256 = _sha256_file(manifest_path)
    if manifest_sha256 != expected_manifest:
        _fail(
            "E-REF-001", "/manifest_sha256", expected_manifest, manifest_sha256,
            remedy="The data manifest bytes are pinned; a changed manifest is a different source declaration.",
        )
    source_digests = (
        dict(expected_source_digests)
        if expected_source_digests is not None else dict(G1_REAL_DATA_SUBSET_FILES)
    )
    snapshot = load_intensity_table_snapshot(fixture, expected_digests=source_digests)
    table = read_intensity_table(fixture, snapshot)

    gates: list[StageGRealDataGate] = []
    gates.append(_structure_gate(projection))
    gates.append(_gate(
        "G1-REAL-SOURCE-IDENTITY",
        "E-SOURCE-001",
        expected={
            "snapshot_id": G1_REAL_DATA_SOURCE_ID,
            "provider": G1_REAL_DATA_PROVIDER,
            "license": G1_REAL_DATA_LICENSE,
            "dataset_url": G1_REAL_DATA_DATASET_URL,
            "manifest_sha256": expected_manifest,
            "source_files": _jsonable(G1_REAL_DATA_SOURCE_FILES),
        },
        actual={
            "snapshot_id": snapshot.snapshot_id,
            "provider": snapshot.provider,
            "license": snapshot.license,
            "dataset_url": snapshot.dataset_url,
            "manifest_sha256": manifest_sha256,
            "source_files": _jsonable(_flat_digest_map(snapshot.source_files)),
        },
        passed=bool(
            snapshot.snapshot_id == G1_REAL_DATA_SOURCE_ID
            and snapshot.provider == G1_REAL_DATA_PROVIDER
            and snapshot.license == G1_REAL_DATA_LICENSE
            and snapshot.dataset_url == G1_REAL_DATA_DATASET_URL
            and _flat_digest_map(snapshot.source_files) == dict(G1_REAL_DATA_SOURCE_FILES)
        ),
        detail="Only the pinned PLOS Biology source with its declared licence and full-source bytes may be ingested.",
    ))
    gates.append(_time_gate(snapshot, table, times, samples))
    _enforce(gates)

    mapping, unmapped = _build_mapping(projection, table)
    selected = tuple(item.rhea_analyte for item in mapping)
    entity_map = AnalyteEntityMapSpec(
        map_version=G1_REAL_DATA_ENTITY_MAP_VERSION,
        entries=tuple(
            AnalyteEntityMapEntry(
                analyte_id=item.source_analyte_id,
                analyte_name=item.source_analyte_name,
                entity_id=item.qualified_state_id,
                entity_type="metabolite",
                compartment=G1_COMPARTMENT,
            )
            for item in mapping
        ),
    )
    gates.append(_gate(
        "G1-REAL-ENTITY-MAP",
        "E-MAP-001",
        expected={
            "version": G1_REAL_DATA_ENTITY_MAP_VERSION,
            "states": list(G1_REAL_DATA_STATE_IDS),
            "qualified_states": list(G1_REAL_DATA_QUALIFIED_STATE_IDS),
            "analyte_order": list(G1_REAL_DATA_MAPPED_ANALYTES),
            "entries": int(G1_REAL_DATA_THRESHOLDS["required_mapped_states"]),
        },
        actual={
            "version": entity_map.map_version,
            "states": [item.state_id for item in mapping],
            "qualified_states": [item.qualified_state_id for item in mapping],
            "analyte_order": [item.source_analyte_id for item in mapping],
            "entries": len(mapping),
            "entry_ids": [item.entity_id for item in entity_map.entries],
        },
        passed=bool(
            entity_map.map_version == G1_REAL_DATA_ENTITY_MAP_VERSION
            and tuple(item.state_id for item in mapping) == G1_REAL_DATA_STATE_IDS
            and tuple(item.source_analyte_id for item in mapping) == G1_REAL_DATA_MAPPED_ANALYTES
            and len(mapping) == int(G1_REAL_DATA_THRESHOLDS["required_mapped_states"])
        ),
        detail="The map is exact and versioned: Rhea analyte label, ChEBI identity and qualified G1 state must agree.",
    ))
    gates.append(_gate(
        "G1-REAL-UNMAPPED-ANALYTES",
        "E-MAP-001",
        expected={
            "analytes": list(G1_REAL_DATA_UNMAPPED_ANALYTES),
            "count": int(G1_REAL_DATA_THRESHOLDS["required_unmapped_analytes"]),
        },
        actual={
            "analytes": [item.analyte for item in unmapped],
            "rows": [item.source_row for item in unmapped],
            "reasons": [item.reason for item in unmapped],
        },
        passed=bool(
            tuple(item.analyte for item in unmapped) == G1_REAL_DATA_UNMAPPED_ANALYTES
            and len(unmapped) == int(G1_REAL_DATA_THRESHOLDS["required_unmapped_analytes"])
            and all(item.reason.strip() for item in unmapped)
        ),
        detail="Every measured analyte outside the slice must be listed with a reason; silent dropping is forbidden.",
    ))
    _enforce(gates)

    panel = adapt_intensity_table(
        table,
        entity_map,
        selected,
        sample_selection=samples,
        panel_id=G1_REAL_DATA_PANEL_ID,
        unit="1",
        semantics=G1_REAL_DATA_SEMANTICS,
    )
    if tuple(panel.state_refs) != G1_REAL_DATA_QUALIFIED_STATE_IDS:
        _fail(
            "E-MAP-001", "/panel/state_refs", G1_REAL_DATA_QUALIFIED_STATE_IDS, panel.state_refs,
        )
    row_index = {label: index for index, label in enumerate(table.analyte_ids)}
    column_index = {sample: index for index, sample in enumerate(table.sample_ids)}
    source_values = table.values[
        [row_index[item.source_analyte_id] for item in mapping]
    ][:, [column_index[sample] for sample in samples]]
    observed_gate = _gate(
        "G1-REAL-OBSERVED-VALUES",
        "E-OBS-001",
        expected={
            "shape": [len(mapping), len(samples)],
            "n_values": int(G1_REAL_DATA_THRESHOLDS["minimum_positive_values"]),
            "missing": int(G1_REAL_DATA_THRESHOLDS["maximum_missing_values"]),
            "positive": "strictly greater than 0",
            "source_values": "byte-identical after row/sample selection",
        },
        actual={
            "shape": list(panel.values.shape),
            "n_values": int(panel.values.size),
            "missing": int(np.count_nonzero(panel.missing_mask)),
            "minimum": float(panel.values.min()),
            "maximum": float(panel.values.max()),
            "source_exact": bool(np.array_equal(panel.values, source_values)),
            "detection_limit": panel.detection_limit,
        },
        passed=bool(
            panel.values.shape == (len(mapping), len(samples))
            and panel.values.size == int(G1_REAL_DATA_THRESHOLDS["minimum_positive_values"])
            and np.count_nonzero(panel.missing_mask) == int(G1_REAL_DATA_THRESHOLDS["maximum_missing_values"])
            and np.all(np.isfinite(panel.values))
            and np.all(panel.values > G1_REAL_DATA_THRESHOLDS["minimum_intensity"])
            and np.array_equal(panel.values, source_values)
            and panel.detection_limit is None
        ),
        detail="Relative peak areas are copied verbatim: no normalization, imputation, censoring or sign change.",
    )
    gates.append(observed_gate)
    _enforce([observed_gate])

    if work_directory is not None:
        work = Path(work_directory)
        work.mkdir(parents=True, exist_ok=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="cytoweave-stage-g-real-data-"))
    path = work / "g1-real-metabolome-relative-intensity.npz"
    dataset_file_ref = write_intensity_npz(
        panel,
        path,
        entity_label=G1_REAL_DATA_ENTITY_LABEL,
        physical_times=times,
    )
    npz_sha256 = _sha256_file(path)
    # Content-addressed identity for the observation record: the absolute
    # extraction path is provenance, not scientific identity, so the record
    # itself carries a location-independent URN.  The adapter-produced file
    # reference is still kept on the result and in the report.
    dataset_identity_ref = {
        "uri": f"urn:cytoweave:sha256:{npz_sha256}",
        "sha256": npz_sha256,
        "media_type": "application/x-npz",
    }

    byte_gate = _gate(
        "G1-REAL-SOURCE-BYTES",
        "E-REF-001",
        expected={
            "manifest_sha256": expected_manifest,
            "subset_files": _jsonable(G1_REAL_DATA_SUBSET_FILES),
            "source_files": _jsonable(G1_REAL_DATA_SOURCE_FILES),
            "dataset_sha256": npz_sha256,
        },
        actual={
            "manifest_sha256": manifest_sha256,
            "subset_files": _jsonable(snapshot.file_digests),
            "source_files": _jsonable(_flat_digest_map(snapshot.source_files)),
            "dataset_sha256": npz_sha256,
        },
        passed=bool(
            manifest_sha256 == expected_manifest
            and dict(snapshot.file_digests) == dict(G1_REAL_DATA_SUBSET_FILES)
            and _flat_digest_map(snapshot.source_files) == dict(G1_REAL_DATA_SOURCE_FILES)
        ),
        detail="Manifest bytes, full-source digests, the ingested table and the observation NPZ must all agree.",
    )
    claims_gate = _gate(
        "G1-REAL-CLAIMS",
        "E-CLAIM-001",
        expected={
            "intended_claims": list(G1_REAL_DATA_INTENDED_CLAIMS),
            "mandatory_nonidentifiable": list(METABOLOME_NONIDENTIFIABLE),
            "identifiable_parameter_refs": [],
        },
        actual={
            "intended_claims": list(claims),
            "nonidentifiable_claims": list(G1_REAL_DATA_NONIDENTIFIABLE),
            "identifiable_parameter_refs": [],
        },
        passed=bool(
            tuple(claims) == G1_REAL_DATA_INTENDED_CLAIMS
            and set(METABOLOME_NONIDENTIFIABLE) <= set(G1_REAL_DATA_NONIDENTIFIABLE)
        ),
        detail="Only distribution-level claims are open; absolute scale, dynamics, flux and mechanism remain non-identifiable.",
    )
    readiness = {
        "observation_analysis_ready": True,
        "observation_binding_ready": False,
        "simulation_ready": False,
        "fit_ready": False,
        "identify_ready": False,
    }
    readiness_gate = _gate(
        "G1-REAL-READINESS",
        "E-CLAIM-001",
        expected={
            "observation_analysis_ready": True,
            "observation_binding_ready": False,
            "simulation_ready": False,
            "fit_ready": False,
            "identify_ready": False,
        },
        actual=readiness,
        passed=bool(
            readiness["observation_analysis_ready"] is True
            and readiness["observation_binding_ready"] is False
            and readiness["simulation_ready"] is False
            and readiness["fit_ready"] is False
            and readiness["identify_ready"] is False
        ),
        detail=(
            "The observation analysis is ready, but the cross-taxon binding is refused "
            "and simulation, fitting and identification stay closed."
        ),
    )
    calibration_gate = _gate(
        "G1-REAL-CALIBRATION",
        "E-CLAIM-001",
        expected="a spike-in, internal standard or calibration curve covering the observed range",
        actual=_jsonable(snapshot.calibration_refs),
        passed=False,
        status=TestStatus.NOT_TESTABLE,
        blocking=False,
        detail=(
            "The pinned manifest declares no calibration curve and no internal standard. "
            "Relative peak areas therefore do not identify an absolute scale; G4 is NO_GO."
        ),
    )
    gates.extend([byte_gate, claims_gate, readiness_gate, calibration_gate])
    _enforce([byte_gate, claims_gate, readiness_gate])

    return _PreparedRealDataObservation(
        projection=projection,
        snapshot=snapshot,
        table=table,
        entity_map=entity_map,
        panel=panel,
        mapping=mapping,
        unmapped=unmapped,
        gates=tuple(gates),
        times=times,
        samples=samples,
        path=path,
        dataset_ref=dataset_identity_ref,
        dataset_file_ref=dataset_file_ref,
        dataset_sha256=npz_sha256,
        manifest_sha256=manifest_sha256,
        readiness=readiness,
        response_scale=scale,
        sigma=noise,
        observation_id=observation_id,
        intended_claims=claims,
    )


def build_stage_g_real_data_observation(
    fixture_directory: str | Path | None = None,
    work_directory: str | Path | None = None,
    *,
    rhea_snapshot_path: str | Path | None = None,
    expected_rhea_digest: str = G1_SNAPSHOT_DIGEST,
    expected_data_manifest_sha256: str = G1_REAL_DATA_MANIFEST_SHA256,
    expected_source_digests: Mapping[str, str] | None = None,
    expected_times: Sequence[float] = G1_REAL_DATA_TIMES,
    expected_samples: Sequence[str] = G1_REAL_DATA_SAMPLES,
    response_scale: float = G1_REAL_DATA_RESPONSE_SCALE,
    sigma: float = G1_REAL_DATA_SIGMA,
    observation_id: str = G1_REAL_DATA_OBSERVATION_ID,
    intended_claims: Sequence[str] = G1_REAL_DATA_INTENDED_CLAIMS,
) -> StageGRealDataObservationAnalysis:
    """Verify the pinned source and return a species-neutral observation analysis.

    The analysis records the data organism (*Anopheles gambiae*, taxon ``7165``)
    and the independent structure organism (*Drosophila melanogaster*, taxon
    ``7227``) separately, keeps the exact four-state analyte identity map and the
    explicit unmapped analytes, and reports ``integration_decision = "NO_GO"``
    with the ``cross_taxon_binding`` blocker.  It never binds any observation to
    a model and never simulates, fits or identifies a parameter.
    """

    prepared = _prepare_real_data_observation(
        fixture_directory,
        work_directory,
        rhea_snapshot_path=rhea_snapshot_path,
        expected_rhea_digest=expected_rhea_digest,
        expected_data_manifest_sha256=expected_data_manifest_sha256,
        expected_source_digests=expected_source_digests,
        expected_times=expected_times,
        expected_samples=expected_samples,
        response_scale=response_scale,
        sigma=sigma,
        observation_id=observation_id,
        intended_claims=intended_claims,
    )
    structure_taxon_id = prepared.projection.context_taxon_id
    cross_taxon = {
        "data_organism": G1_REAL_DATA_ORGANISM,
        "data_taxon_id": G1_REAL_DATA_TAXON_ID,
        "structure_organism": G1_REAL_DATA_STRUCTURE_ORGANISM,
        "structure_taxon_id": structure_taxon_id,
        "same_taxon": G1_REAL_DATA_TAXON_ID == structure_taxon_id,
        "binding_refused": G1_REAL_DATA_TAXON_ID != structure_taxon_id,
        "code": "E-CONTEXT-001",
    }
    report = StageGRealDataObservationReport(
        data_snapshot_id=prepared.snapshot.snapshot_id,
        data_provider=prepared.snapshot.provider,
        data_dataset_name=prepared.snapshot.dataset_name,
        data_dataset_url=prepared.snapshot.dataset_url,
        data_license=prepared.snapshot.license,
        data_citation=G1_REAL_DATA_CITATION,
        data_manifest_sha256=prepared.manifest_sha256,
        data_source_files=_flat_digest_map(prepared.snapshot.source_files),
        data_subset_files=dict(prepared.snapshot.file_digests),
        data_snapshot_digest=prepared.snapshot.snapshot_digest,
        data_context_id=G1_REAL_DATA_CONTEXT_ID,
        data_organism=G1_REAL_DATA_ORGANISM,
        data_organism_common_name=G1_REAL_DATA_ORGANISM_COMMON_NAME,
        data_taxon_id=G1_REAL_DATA_TAXON_ID,
        data_condition=G1_REAL_DATA_CONDITION,
        rhea_release=prepared.projection.release,
        rhea_snapshot_sha256=prepared.projection.snapshot_digest,
        rhea_projection_digest=prepared.projection.projection_digest,
        rhea_entity_map_digest=prepared.projection.map_digest,
        rhea_reaction_ids=tuple(item.reaction_id for item in prepared.projection.reactions),
        structure_organism=G1_REAL_DATA_STRUCTURE_ORGANISM,
        structure_taxon_id=structure_taxon_id,
        entity_map_version=prepared.entity_map.map_version,
        entity_map_digest=prepared.entity_map.map_digest,
        sample_ids=prepared.samples,
        times=prepared.times,
        time_unit=G1_REAL_DATA_TIME_UNIT,
        time_origin=G1_REAL_DATA_TIME_ORIGIN,
        time_design=G1_REAL_DATA_TIME_DESIGN,
        mapping=prepared.mapping,
        unmapped=prepared.unmapped,
        gates=prepared.gates,
        thresholds=dict(G1_REAL_DATA_THRESHOLDS),
        integration_decision="NO_GO",
        integration_blockers=(G1_REAL_DATA_CROSS_TAXON_BLOCKER,),
        cross_taxon=cross_taxon,
        readiness=prepared.readiness,
        dataset_sha256=prepared.dataset_sha256,
        dataset_uri=str(prepared.dataset_file_ref["uri"]),
    )
    return StageGRealDataObservationAnalysis(
        projection=prepared.projection,
        snapshot=prepared.snapshot,
        table=prepared.table,
        entity_map=prepared.entity_map,
        panel=prepared.panel,
        mapping=prepared.mapping,
        unmapped=prepared.unmapped,
        gates=prepared.gates,
        thresholds=G1_REAL_DATA_THRESHOLDS,
        times=prepared.times,
        samples=prepared.samples,
        path=prepared.path,
        dataset_ref=prepared.dataset_ref,
        report=report,
    )


def _cross_taxon_gate(prepared: _PreparedRealDataObservation) -> StageGRealDataGate:
    """Blocking gate: observations and structure must share one NCBI taxon."""

    data_taxon_id = G1_REAL_DATA_TAXON_ID
    structure_taxon_id = prepared.projection.context_taxon_id
    same_taxon = data_taxon_id == structure_taxon_id
    return _gate(
        "G1-REAL-CROSS-TAXON",
        "E-CONTEXT-001",
        expected={
            "same_taxon": True,
            "data_taxon_id": data_taxon_id,
            "structure_taxon_id": structure_taxon_id,
        },
        actual={
            "data_organism": G1_REAL_DATA_ORGANISM,
            "data_taxon_id": data_taxon_id,
            "structure_organism": G1_REAL_DATA_STRUCTURE_ORGANISM,
            "structure_taxon_id": structure_taxon_id,
            "same_taxon": same_taxon,
            "binding_allowed": same_taxon,
        },
        passed=same_taxon,
        detail=(
            "Observations from Anopheles gambiae (taxon 7165) may not be bound to the "
            "Drosophila melanogaster (taxon 7227) Rhea structure. The binding is refused "
            "before any bind_observation/bind_problem/attach_observation_data call."
        ),
    )


def build_stage_g_real_data_integration(
    fixture_directory: str | Path | None = None,
    work_directory: str | Path | None = None,
    *,
    rhea_snapshot_path: str | Path | None = None,
    expected_rhea_digest: str = G1_SNAPSHOT_DIGEST,
    expected_data_manifest_sha256: str = G1_REAL_DATA_MANIFEST_SHA256,
    expected_source_digests: Mapping[str, str] | None = None,
    expected_times: Sequence[float] = G1_REAL_DATA_TIMES,
    expected_samples: Sequence[str] = G1_REAL_DATA_SAMPLES,
    response_scale: float = G1_REAL_DATA_RESPONSE_SCALE,
    sigma: float = G1_REAL_DATA_SIGMA,
    observation_id: str = G1_REAL_DATA_OBSERVATION_ID,
    intended_claims: Sequence[str] = G1_REAL_DATA_INTENDED_CLAIMS,
) -> StageGRealDataIntegration:
    """Verify the pinned source and bind it only when the taxa match.

    The pinned observations are *Anopheles gambiae* (taxon ``7165``) while the
    pinned Rhea structure is *Drosophila melanogaster* (taxon ``7227``).  The
    entrypoint therefore raises :class:`cytoweave.ContractError` carrying
    ``E-CONTEXT-001`` **before any binding**.  The species-neutral observation
    analysis remains available through
    :func:`build_stage_g_real_data_observation`.

    The (same-taxon-only) binding path below is kept for a future source whose
    observations and structure really share one taxon; it never runs for the
    pinned cross-taxon source.
    """

    prepared = _prepare_real_data_observation(
        fixture_directory,
        work_directory,
        rhea_snapshot_path=rhea_snapshot_path,
        expected_rhea_digest=expected_rhea_digest,
        expected_data_manifest_sha256=expected_data_manifest_sha256,
        expected_source_digests=expected_source_digests,
        expected_times=expected_times,
        expected_samples=expected_samples,
        response_scale=response_scale,
        sigma=sigma,
        observation_id=observation_id,
        intended_claims=intended_claims,
    )
    # Hard cross-taxon rejection: nothing below this line runs for the pinned
    # Anopheles gambiae observations and the Drosophila melanogaster structure.
    _enforce([_cross_taxon_gate(prepared)])

    projection = prepared.projection
    snapshot = prepared.snapshot
    panel = prepared.panel
    entity_map = prepared.entity_map
    mapping = prepared.mapping
    unmapped = prepared.unmapped
    times = prepared.times
    samples = prepared.samples
    path = prepared.path
    dataset_ref = dict(prepared.dataset_ref)
    npz_sha256 = prepared.dataset_sha256
    scale = prepared.response_scale
    noise = prepared.sigma
    claims = prepared.intended_claims
    gates = list(prepared.gates)

    slice_ = g1_assembly(projection)
    rate_bindings = dict(declared_rate_bindings(slice_))
    kernel = lognormal_intensity_kernel(
        prepared.observation_id,
        panel.state_refs,
        scale,
        noise,
        observed_axes=("time", "analyte"),
        observed_unit="1",
        response_unit="1",
        detection_limit=None,
        design_requirements={
            "time_role": "physical_cross_sectional",
            "source_sample_ids": samples,
            "calibration_state": "uncalibrated",
        },
    )
    model = bind_observation(slice_.model, kernel)
    local_by_global = {
        global_id: global_id.rsplit(":", 1)[-1] for global_id in model.state_order
    }
    initial = {
        global_id: float(G1_DEFAULT_INITIAL[local])
        for global_id, local in local_by_global.items()
    }
    context = {
        "stage": "G1-real-observation",
        "data_role": "verified_real_relative_intensity_observation",
        "is_experimental_data": True,
        "calibrated": False,
        "real_kinetics_claimed": False,
        "fit_executed": False,
        "identify_executed": False,
        "rhea_release": projection.release,
        "rhea_snapshot_digest": projection.snapshot_digest,
        "rhea_projection_digest": projection.projection_digest,
        "rhea_entity_map_digest": projection.map_digest,
        "data_snapshot_id": snapshot.snapshot_id,
        "data_snapshot_digest": snapshot.snapshot_digest,
        "data_manifest_sha256": prepared.manifest_sha256,
        "data_source_files": _flat_digest_map(snapshot.source_files),
        "context_id": G1_REAL_DATA_CONTEXT_ID,
        "organism": G1_REAL_DATA_ORGANISM,
        "organism_taxon_id": G1_REAL_DATA_TAXON_ID,
        "structure_organism": G1_REAL_DATA_STRUCTURE_ORGANISM,
        "structure_taxon_id": projection.context_taxon_id,
        "time_axis": {
            "kind": "physical",
            "unit": G1_REAL_DATA_TIME_UNIT,
            "values": list(times),
            "origin": G1_REAL_DATA_TIME_ORIGIN,
            "design": G1_REAL_DATA_TIME_DESIGN,
        },
        "calibration_state": "uncalibrated",
        "calibration_refs": dict(snapshot.calibration_refs),
        "claims_policy": "distribution_fit_only",
    }
    problem = bind_problem(
        model,
        rate_bindings,
        StateInitial(initial),
        (times[0], times[-1]),
        {},
        {},
        context,
        (),
        slice_.approximations,
        times,
    )
    spec = _observation_spec(
        observation_id=prepared.observation_id,
        snapshot=snapshot,
        dataset_ref=dataset_ref,
        entity_map=entity_map,
        mapping=mapping,
        projection=projection,
        model=problem.model,
        response_scale=scale,
        sigma=noise,
        times=times,
        time_origin=G1_REAL_DATA_TIME_ORIGIN,
        time_design=G1_REAL_DATA_TIME_DESIGN,
        intended_claims=claims,
    )
    binding = attach_observation_data(problem, spec)
    dataset = load_intensity_data(binding, path)

    calibration_state, calibration_reason = _calibration_state(snapshot)
    readiness = {
        "observation_binding_ready": dataset.readiness.observation_binding_ready,
        "simulation_ready": dataset.readiness.simulation_ready,
        "fit_ready": dataset.readiness.fit_ready,
        "identify_ready": dataset.readiness.identify_ready,
        "time_kind": dataset.readiness.time_kind,
        "n_time_slices": dataset.readiness.n_time_slices,
        "scope": dataset.readiness.scope,
    }
    dataset_values = dataset.values[:, :, 0] if dataset.values.ndim == 3 else dataset.values
    values_gate = _gate(
        "G1-REAL-DATASET-RELOAD",
        "E-OBS-001",
        expected={"shape": list(panel.values.shape), "source_exact": True},
        actual={
            "shape": list(dataset_values.shape),
            "source_exact": bool(np.array_equal(dataset_values, panel.values)),
            "readiness_scope": dataset.readiness.scope,
        },
        passed=bool(
            dataset_values.shape == panel.values.shape
            and np.array_equal(dataset_values, panel.values)
        ),
        detail="The reloaded IntensityDataset must return the same values as the adapted panel.",
    )
    context_gate = _gate(
        "G1-REAL-CONTEXT",
        "E-CONTEXT-001",
        expected={
            "context_id": G1_REAL_DATA_CONTEXT_ID,
            "organism": G1_REAL_DATA_ORGANISM,
            "taxon_id": G1_REAL_DATA_TAXON_ID,
            "structure_taxon_id": G1_REAL_DATA_TAXON_ID,
            "cross_context_stitched": False,
        },
        actual={
            "context_id": problem.context["context_id"],
            "organism": problem.context["organism"],
            "taxon_id": problem.context["organism_taxon_id"],
            "structure_taxon_id": projection.context_taxon_id,
            "cross_context_stitched": spec.design["cross_context_stitched"],
        },
        passed=bool(
            problem.context["context_id"] == G1_REAL_DATA_CONTEXT_ID
            and problem.context["organism"] == G1_REAL_DATA_ORGANISM
            and problem.context["organism_taxon_id"] == G1_REAL_DATA_TAXON_ID
            and projection.context_taxon_id == problem.context["organism_taxon_id"]
            and spec.design["cross_context_stitched"] is False
        ),
        detail="The data context is the declared Anopheles gambiae embryo context; no cross-context stitching.",
    )
    claims_gate = _gate(
        "G1-REAL-CLAIMS",
        "E-CLAIM-001",
        expected={
            "intended_claims": list(G1_REAL_DATA_INTENDED_CLAIMS),
            "mandatory_nonidentifiable": list(METABOLOME_NONIDENTIFIABLE),
            "identifiable_parameter_refs": [],
        },
        actual={
            "intended_claims": list(spec.intended_claims),
            "nonidentifiable_claims": list(spec.identifiability["nonidentifiable_claims"]),
            "identifiable_parameter_refs": list(spec.identifiability["identifiable_parameter_refs"]),
        },
        passed=bool(
            tuple(spec.intended_claims) == G1_REAL_DATA_INTENDED_CLAIMS
            and set(METABOLOME_NONIDENTIFIABLE) <= set(spec.identifiability["nonidentifiable_claims"])
            and not spec.identifiability["identifiable_parameter_refs"]
        ),
        detail="Only distribution-level claims are open; absolute scale, dynamics, flux and mechanism remain non-identifiable.",
    )
    readiness_gate = _gate(
        "G1-REAL-READINESS",
        "E-CLAIM-001",
        expected={
            "observation_binding_ready": True,
            "simulation_ready": False,
            "fit_ready": False,
            "identify_ready": False,
        },
        actual=readiness,
        passed=bool(
            readiness["observation_binding_ready"] is True
            and readiness["simulation_ready"] is False
            and readiness["fit_ready"] is False
            and readiness["identify_ready"] is False
        ),
        detail="Integrating real observations must not open simulation, fitting or identification.",
    )
    calibration_gate = _gate(
        "G1-REAL-CALIBRATION",
        "E-CLAIM-001",
        expected="a spike-in, internal standard or calibration curve covering the observed range",
        actual=_jsonable(snapshot.calibration_refs),
        passed=False,
        status=TestStatus.NOT_TESTABLE,
        blocking=False,
        detail=(
            "The pinned manifest declares no calibration curve and no internal standard. "
            "Relative peak areas therefore do not identify an absolute scale; G4 is NO_GO."
        ),
    )
    gates.extend([values_gate, context_gate, claims_gate, readiness_gate, calibration_gate])
    _enforce([values_gate, context_gate, claims_gate, readiness_gate])

    g4_decision = "GO" if calibration_state == "calibrated" and not G1_REAL_DATA_G4_BLOCKERS else "NO_GO"
    g4_blockers = () if g4_decision == "GO" else G1_REAL_DATA_G4_BLOCKERS
    report = StageGRealDataIntegrationReport(
        rhea_release=projection.release,
        rhea_snapshot_sha256=projection.snapshot_digest,
        rhea_projection_digest=projection.projection_digest,
        rhea_entity_map_digest=projection.map_digest,
        rhea_reaction_ids=tuple(item.reaction_id for item in projection.reactions),
        rhea_context_taxon_id=projection.context_taxon_id,
        data_context_id=G1_REAL_DATA_CONTEXT_ID,
        data_organism=G1_REAL_DATA_ORGANISM,
        data_taxon_id=G1_REAL_DATA_TAXON_ID,
        structure_organism=G1_REAL_DATA_STRUCTURE_ORGANISM,
        structure_taxon_id=projection.context_taxon_id,
        data_snapshot_id=snapshot.snapshot_id,
        data_provider=snapshot.provider,
        data_dataset_name=snapshot.dataset_name,
        data_dataset_url=snapshot.dataset_url,
        data_license=snapshot.license,
        data_manifest_sha256=prepared.manifest_sha256,
        data_source_files=_flat_digest_map(snapshot.source_files),
        data_subset_files=dict(snapshot.file_digests),
        data_snapshot_digest=snapshot.snapshot_digest,
        dataset_sha256=dataset.file_sha256,
        dataset_uri=str(dataset_ref["uri"]),
        entity_map_version=entity_map.map_version,
        entity_map_digest=entity_map.map_digest,
        sample_ids=samples,
        times=times,
        time_unit=G1_REAL_DATA_TIME_UNIT,
        time_origin=G1_REAL_DATA_TIME_ORIGIN,
        time_design=G1_REAL_DATA_TIME_DESIGN,
        mapping=mapping,
        unmapped=unmapped,
        gates=tuple(gates),
        thresholds=dict(G1_REAL_DATA_THRESHOLDS),
        readiness=readiness,
        calibration_state=calibration_state,
        calibration_reason=calibration_reason,
        calibration_refs=dict(snapshot.calibration_refs),
        g4_decision=g4_decision,
        g4_blockers=g4_blockers,
        intended_claims=spec.intended_claims,
        nonidentifiable_claims=tuple(spec.identifiability["nonidentifiable_claims"]),
        disabled_claims=G1_REAL_DATA_DISABLED_CLAIMS,
        problem_digest=problem.problem_digest,
        model_digest=problem.model.model_digest,
        observation_spec_digest=binding.observation_spec_digest,
    )
    return StageGRealDataIntegration(
        slice=slice_,
        projection=projection,
        snapshot=snapshot,
        table=prepared.table,
        entity_map=entity_map,
        panel=panel,
        kernel=kernel,
        problem=problem,
        model=problem.model,
        binding=binding,
        dataset=dataset,
        dataset_ref=dataset_ref,
        path=path,
        mapping=mapping,
        unmapped=unmapped,
        report=report,
    )

def stage_g_real_data_observation_report(
    fixture_directory: str | Path | None = None,
    work_directory: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build the species-neutral observation analysis and return its report dict."""

    return build_stage_g_real_data_observation(
        fixture_directory, work_directory, **kwargs,
    ).report.to_dict()


def stage_g_real_data_report(
    fixture_directory: str | Path | None = None,
    work_directory: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Attempt the cross-taxon binding and raise ``E-CONTEXT-001``.

    The pinned observations are *Anopheles gambiae* and the pinned structure is
    *Drosophila melanogaster*; this helper deliberately does **not** return a
    report for that crossing.  Use :func:`stage_g_real_data_observation_report`
    for the truthful, species-neutral NO_GO report.
    """

    return build_stage_g_real_data_integration(
        fixture_directory, work_directory, **kwargs,
    ).report.to_dict()


__all__ = [
    "G1_REAL_DATA_CITATION",
    "G1_REAL_DATA_CONDITION",
    "G1_REAL_DATA_CONTEXT_ID",
    "G1_REAL_DATA_CROSS_TAXON_BLOCKER",
    "G1_REAL_DATA_DATASET_URL",
    "G1_REAL_DATA_DISABLED_CLAIMS",
    "G1_REAL_DATA_G4_BLOCKERS",
    "G1_REAL_DATA_INTENDED_CLAIMS",
    "G1_REAL_DATA_LEGACY_DROSOPHILA_CONTEXT_ID",
    "G1_REAL_DATA_LICENSE",
    "G1_REAL_DATA_MANIFEST_SHA256",
    "G1_REAL_DATA_MAPPED_ANALYTES",
    "G1_REAL_DATA_NONIDENTIFIABLE",
    "G1_REAL_DATA_OBSERVATION_ID",
    "G1_REAL_DATA_OBSERVATION_SCOPE",
    "G1_REAL_DATA_ORGANISM",
    "G1_REAL_DATA_ORGANISM_COMMON_NAME",
    "G1_REAL_DATA_QUALIFIED_STATE_IDS",
    "G1_REAL_DATA_RESPONSE_SCALE",
    "G1_REAL_DATA_SAMPLES",
    "G1_REAL_DATA_SCOPE",
    "G1_REAL_DATA_SIGMA",
    "G1_REAL_DATA_SOURCE_FILES",
    "G1_REAL_DATA_SOURCE_ID",
    "G1_REAL_DATA_STATE_IDS",
    "G1_REAL_DATA_STRUCTURE_ORGANISM",
    "G1_REAL_DATA_STRUCTURE_TAXON_ID",
    "G1_REAL_DATA_SUBSET_FILES",
    "G1_REAL_DATA_TAXON_ID",
    "G1_REAL_DATA_THRESHOLDS",
    "G1_REAL_DATA_TIMES",
    "G1_REAL_DATA_TIME_DESIGN",
    "G1_REAL_DATA_TIME_ORIGIN",
    "G1_REAL_DATA_TIME_UNIT",
    "G1_REAL_DATA_UNMAPPED_ANALYTES",
    "STAGE_G_REAL_DATA_OBSERVATION_SCHEMA",
    "STAGE_G_REAL_DATA_SCHEMA",
    "StageGRealDataGate",
    "StageGRealDataIntegration",
    "StageGRealDataIntegrationReport",
    "StageGRealDataObservationAnalysis",
    "StageGRealDataObservationReport",
    "StageGRealObservationMapping",
    "StageGRealUnmappedAnalyte",
    "build_stage_g_real_data_integration",
    "build_stage_g_real_data_observation",
    "default_stage_g_real_data_fixture",
    "stage_g_real_data_observation_report",
    "stage_g_real_data_report",
]
