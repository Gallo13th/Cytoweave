"""Stage K-3 incomplete EGFR network model, relative observation model and benchmark.

Design authority: ``docs/design/stage-k-relative-data-discovery.md`` §3
(incomplete network, candidates and retrospective validation edges), §4
(holdouts, scoring and refusal) and §6 (the K-3 acceptance row).  Supporting
vocabulary comes from §1.2 (response scale and gauge) and from the Stage I/J
conventions for deterministic synthetic benchmarks
(:mod:`cytoweave.stage_i_benchmark`, :mod:`cytoweave.stage_j_model`).

The module declares

* one **incomplete effective-pool network** ``EGF -> EGFR -> SHC -> GRB2:SOS ->
  RAS-GTP -> RAF -> MEK -> ERK`` plus the observed GAB1/SHP2, CBL and PLCG1
  branch pools, with dimensionless active fractions in ``[0, 1]`` and model
  time in minutes;
* eight structural candidates ``K-M0`` ... ``K-M7``.  ``K-M7`` pre-registers
  two alternative structures (``ERK-inhibits-MEK`` and effective terminal
  dephosphorylation) that are fitted separately, so the family has nine fitted
  structures.  Every candidate differs from its declared parent only in the
  declared structural terms; zeroing those coefficients reduces a candidate
  exactly to its parent (``K-M6 -> K-M5 -> K-M0``, every other candidate
  ``-> K-M0``);
* a **relative observation model** for the pY panel: ``y = beta*(h(z(t)) -
  h(z(0))) + u + eps`` with ``y`` a log2 fold change against the matched
  untreated baseline, ``beta`` a response-scale gain, ``h`` the declared
  observation operator and ``u`` the residual layer difference.  Nine sites
  map to the latent pools (EGFR Y1110/Y1172, SHC1 Y427, MAPK1 Y187, MAPK3 Y204,
  GAB1 Y659, PTPN11 Y542, CBL Y674, PLCG1 Y783).  The untreated origin is fixed
  to zero and one registered reference gain per scalable state family is fixed;
  ``z -> c*z`` together with ``beta -> beta/c`` is an exact declared gauge
  transformation and is *not* a physical calibration.  Missingness and left/
  right censoring are preserved verbatim (never imputed, never zero-filled);
* a **frozen validation edge table** ``E01`` ... ``E09`` with directed records,
  signs, Reactome identifiers, PMIDs, species, compartment, evidence context,
  direct/effective semantics, mapping folds and scoring roles, plus the hidden
  ``E05`` (``ERK -| RAF``) **training-view masking** and evaluation-truth lock;
* a deterministic synthetic benchmark with fixed seeds: a recoverable hidden
  feedback case, a no-feedback case, reverse-direction and wrong-sign
  controls, two observation-equivalence cases (unobserved terminal ERK and the
  declared ``z -> c*z, beta -> beta/c`` gauge) and the ``N0``/``N1`` negative
  controls.  Every panel is generated from the declared truth with DOP853
  tolerances ``rtol=1e-10``, ``atol=1e-12``; a small, self-authored CC0 fixture
  under ``tests/fixtures/stage_k_network`` is generated and byte-verified by
  this module.

This module never touches real data, never opens a network connection, never
evaluates a G4/relative admission check and never declares a fit, a discovery
or an absolute quantitative claim.  Real-data binding, relative admission,
candidate comparison and G3 reporting stay closed and belong to the K-1/K-2/
K-4/K-5 layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import json
import math
import numbers
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import log_ndtr, ndtr

from .errors import contract_fail
from .specs import FrozenSpec, stable_digest


# ---------------------------------------------------------------------------
# Schema identity, fixed vocabulary and declared constants

#: Strict fixture manifest schema tag.
FIXTURE_SCHEMA = "cytoweave.stage_k.network_fixture/v1"

#: Declared effective-pool network payload schema tag.
NETWORK_SCHEMA = "cytoweave.stage_k.network/v1"

#: Declared validation edge table schema tag.
EDGE_TABLE_SCHEMA = "cytoweave.stage_k.validation_edges/v1"

#: Declared hidden-edge training view schema tag.
TRAINING_VIEW_SCHEMA = "cytoweave.stage_k.training_view/v1"

#: Declared synthetic benchmark payload schema tag.
BENCHMARK_SCHEMA = "cytoweave.stage_k.synthetic_benchmark/v1"

#: Declared evaluation-truth lock schema tag.
EVALUATION_LOCK_SCHEMA = "cytoweave.stage_k.evaluation_lock/v1"

#: Machine readable rebuild/verify report schema tag.
CHECK_REPORT_SCHEMA = "cytoweave.stage_k.network_check_report/v1"

#: Byte layout of the long relative-panel table (one row per sample x site).
OBSERVATION_LAYOUT = "cytoweave.stage_k.relative_panel/v1"

#: Byte layout of the declared sample table.
SAMPLE_LAYOUT = "cytoweave.stage_k.samples/v1"

#: Declared relative measurement-model identity (normal on the log2 ratio).
OBSERVATION_MODEL_ID = "cytoweave.stage_k.relative_normal_censored/v1"

#: Fixture identity and layout version.
FIXTURE_ID = "stage_k_network"
FIXTURE_VERSION = "1.0.0"
CREATED_AT = "2026-12-10"

#: Self-authored fixture license; no third-party bytes are redistributed.
LICENSE_ID = "CC0-1.0"
LICENSE_URI = "https://creativecommons.org/publicdomain/zero/1.0/"
DATA_PROVENANCE = "self_authored_synthetic"

#: Root seed of every synthetic stream.
ROOT_SEED = 90127

#: The declared structural truth of the recoverable hidden-feedback benchmark.
RECOVERABLE_TRUTH_STRUCTURE = "K-M2"

#: Time, rate, state, dose and response units of the declared model.
TIME_UNIT = "min"
RATE_UNIT = "min^-1"
STATE_UNIT = "1"
DOSE_UNIT = "ng/mL"
RESPONSE_UNIT = "log2_ratio"

#: Declared integrator and tolerances of the reported forward map.
SOLVER_METHOD = "DOP853"
SOLVER_RTOL = 1e-10
SOLVER_ATOL = 1e-12

#: Declared single EGF input: 160 ng/mL sustained from t = 0 (only intervention).
EGF_DOSE_NG_ML = 160.0

#: Declared relative measurement error on the log2 scale.
OBSERVATION_SIGMA = 0.15

#: Declared synthetic quantitation floor (left-censor limit) and saturation
#: bound (right-censor limit) on the relative log2 response.  Real data may only
#: use censoring backed by independent evidence (design §1.1); these limits are
#: a declared synthetic-benchmark convention, not a LOD/LOQ claim.
LOWER_CENSOR_LIMIT = 0.05
UPPER_SATURATION_LIMIT = 1.10

#: Declared residual layer differences of the two baseline-matching modes.
LAYER_RESIDUAL_OFFSETS: Mapping[str, float] = MappingProxyType(
    {"paired_replicate": 0.0, "group_center": 0.045}
)

#: Declared biological replicate count and EGF sampling times (minutes).
REPLICATE_COUNT = 6
SAMPLE_TIMES_MIN: tuple[float, ...] = (0.0, 1.0, 3.0, 5.0, 15.0)

#: Treated sampling times (the 0 min group is the matched untreated baseline).
TREATED_TIMES_MIN: tuple[float, ...] = SAMPLE_TIMES_MIN[1:]

#: Declared measurement batches by replicate index and replicate-level split.
REPLICATE_BATCHES: tuple[str, ...] = ("batch_a", "batch_a", "batch_a", "batch_b", "batch_b", "batch_b")
REPLICATE_SPLIT = "replicate_holdout"
TIME_SPLIT = "time_holdout"
TRAIN_SPLIT = "train"
SPLITS: tuple[str, ...] = (TRAIN_SPLIT, REPLICATE_SPLIT, TIME_SPLIT)

#: Declared scalar family: one registered reference gain is fixed per family.
OBSERVATION_ROLES = ("required", "conditionally_required", "auxiliary")

#: Maximum accepted fixture size (this fixture is well below it).
MAX_FIXTURE_BYTES = 1 << 20

#: Flat member suffixes accepted in the fixture directory.
FIXTURE_SUFFIXES: frozenset[str] = frozenset({".json", ".tsv", ".md"})

#: Archived identifiers that must never appear in this self-authored fixture.
REAL_DATA_MARKERS: tuple[str, ...] = (
    "PXD062515",
    "dc0ed9f2",
    "MOESM4",
    "PRIDE",
    "R2HaPpY",
    "FeIMAC",
    "EMBO",
    "HeLa",
)

#: Local absolute-path markers that must never appear in fixture content.
LOCAL_PATH_MARKERS: tuple[str, ...] = (
    "/Users/",
    "/home/",
    "/private/",
    "file://",
    "C:\\",
    "D:\\",
)

_fail = partial(contract_fail, stage="model", object_ref=("stage_k_model",))

_SHA256 = re.compile(r"[0-9a-f]{64}")


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _fail(code, path, expected, actual, remedy=remedy)


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _wrong("E-NUM-001", path, "a finite real scalar", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite real scalar", value)
    if positive and number <= 0.0:
        _wrong("E-NUM-001", path, "a strictly positive scalar", value)
    if nonnegative and number < 0.0:
        _wrong("E-NUM-001", path, "a non-negative scalar", value)
    return number


def _probability(value: Any, path: str) -> float:
    number = _finite(value, path)
    if not 0.0 <= number <= 1.0:
        _wrong("E-NUM-001", path, "a probability in [0, 1]", number)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    integer = int(value)
    if integer < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", integer)
    return integer


def _text(value: Any, path: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a UTF-8 string", type(value).__name__)
    if "\x00" in value:
        _wrong("E-SCHEMA-001", path, "a string without NUL bytes", "a NUL byte")
    if nonempty and not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    for marker in LOCAL_PATH_MARKERS:
        if marker in value:
            _wrong(
                "E-REF-001", path,
                f"location-independent text without the local marker {marker!r}", value,
            )
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", value)
    return value


def _enum(value: Any, path: str, allowed: frozenset[str] | tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {sorted(allowed)}", value)
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        _wrong("E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value)
    return value


def _flat_file_name(value: Any, path: str) -> str:
    text = _text(value, path, nonempty=True)
    if "/" in text or "\\" in text or text in (".", ".."):
        _wrong("E-SCHEMA-001", path, "a flat file name without path separators", text)
    return text


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "a JSON object", type(value).__name__)
    return value


def _sequence(value: Any, path: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an ordered JSON array", type(value).__name__)
    return tuple(value)


def _tuple_of_floats(value: Any, path: str, *, nonnegative: bool = True) -> tuple[float, ...]:
    items = _sequence(value, path)
    return tuple(_finite(item, f"{path}/{index}", nonnegative=nonnegative) for index, item in enumerate(items))


def _strict_json_loads(raw: bytes | str, path: str) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                _wrong("E-SCHEMA-001", path, "unique JSON object keys", key)
            result[key] = item
        return result

    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as exc:
        _wrong("E-SCHEMA-001", path, "UTF-8 encoded JSON", str(exc))
    try:
        return json.loads(text, object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError as exc:
        _wrong("E-SCHEMA-001", path, "valid JSON", str(exc))


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _round_significant(value: float, digits: int = 10) -> float:
    if not math.isfinite(value):
        _wrong("E-NUM-001", "/value", "a finite value to round", value)
    if value == 0.0:
        return 0.0
    return float(format(value, f".{digits}g"))


def _format_number(value: float, digits: int = 10) -> str:
    if not math.isfinite(value):
        _wrong("E-NUM-001", "/value", "a finite value to write", value)
    text = format(value, f".{digits}g")
    return "0" if text == "-0" else text


def _format_boolean(value: bool) -> str:
    return "true" if value else "false"


def _parse_float(token: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    try:
        value = float(token)
    except (TypeError, ValueError):
        _wrong("E-SCHEMA-001", path, "a decimal number", token)
    return _finite(value, path, positive=positive, nonnegative=nonnegative)


def _parse_int(token: Any, path: str, *, minimum: int = 0) -> int:
    try:
        value = int(token)
    except (TypeError, ValueError):
        _wrong("E-SCHEMA-001", path, "an integer", token)
    return _integer(value, path, minimum=minimum)


# ---------------------------------------------------------------------------
# Declared effective pools and the observed relative pY panel


@dataclass(frozen=True)
class PoolSpec(FrozenSpec):
    """One declared dimensionless effective pool of the incomplete network.

    Every pool obeys the same declared base law ``dx/dt = k*drive*(1-x) - d*x``
    with ``drive`` either the bounded EGF dose-response or its declared upstream
    pool.  The shared activation/deactivation rates of every link are declared
    once; candidates add only their declared structural terms on top of this
    shared base.
    """

    state_id: str
    name: str
    role: str
    upstream: str
    activation_parameter: str
    deactivation_parameter: str
    latent: bool
    observed_site_ids: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_id", _text(self.state_id, "/state_id", nonempty=True))
        object.__setattr__(self, "name", _text(self.name, "/name", nonempty=True))
        object.__setattr__(
            self, "role",
            _enum(self.role, "/role", (
                "receptor", "adaptor", "sos_recruitment", "ras_gtp", "raf_effective",
                "mek_effective", "erk_active", "gab1_scaffold", "shp2_active",
                "cbl_recruitment", "plcg1_branch",
            )),
        )
        upstream = _text(self.upstream, "/upstream", nonempty=True)
        if upstream != "egf" and upstream not in STATE_IDS:
            _wrong("E-REF-001", "/upstream", "the declared EGF input or a declared pool", upstream)
        object.__setattr__(self, "upstream", upstream)
        object.__setattr__(
            self, "activation_parameter", _text(self.activation_parameter, "/activation_parameter", nonempty=True),
        )
        object.__setattr__(
            self, "deactivation_parameter", _text(self.deactivation_parameter, "/deactivation_parameter", nonempty=True),
        )
        object.__setattr__(self, "latent", _boolean(self.latent, "/latent"))
        sites = tuple(_text(item, "/observed_site_ids", nonempty=True) for item in _sequence(self.observed_site_ids, "/observed_site_ids"))
        for site_id in sites:
            if site_id not in SITE_IDS:
                _wrong("E-REF-001", "/observed_site_ids", "declared pY site ids", site_id)
        object.__setattr__(self, "observed_site_ids", sites)
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)


#: Declared pool order shared by the ODE, the observation model and every array.
STATE_IDS: tuple[str, ...] = (
    "r", "shc", "sos", "ras", "raf", "mek", "erk", "gab1", "shp2", "cbl", "plc",
)

#: Position of every declared pool in the state vector.
STATE_INDEX: Mapping[str, int] = MappingProxyType({state: index for index, state in enumerate(STATE_IDS)})

#: The eight declared structural candidates of the Stage K-3 family.
CANDIDATE_IDS: tuple[str, ...] = (
    "K-M0", "K-M1", "K-M2", "K-M3", "K-M4", "K-M5", "K-M6", "K-M7",
)

#: The nine fitted structures; ``K-M7`` pre-registers two alternatives.
STRUCTURE_IDS: tuple[str, ...] = (
    "K-M0", "K-M1", "K-M2", "K-M3", "K-M4", "K-M5", "K-M6", "K-M7.MEK", "K-M7.TERM",
)

#: Fitted structures declared by each candidate.
CANDIDATE_STRUCTURES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "K-M0": ("K-M0",),
        "K-M1": ("K-M1",),
        "K-M2": ("K-M2",),
        "K-M3": ("K-M3",),
        "K-M4": ("K-M4",),
        "K-M5": ("K-M5",),
        "K-M6": ("K-M6",),
        "K-M7": ("K-M7.MEK", "K-M7.TERM"),
    }
)

#: Candidate that owns each fitted structure.
STRUCTURE_CANDIDATE: Mapping[str, str] = MappingProxyType(
    {
        structure_id: candidate_id
        for candidate_id, structures in CANDIDATE_STRUCTURES.items()
        for structure_id in structures
    }
)

#: Declared direct parent of every fitted structure.  Zeroing the candidate
#: coefficients reduces a structure exactly to its parent.
STRUCTURE_PARENT: Mapping[str, str | None] = MappingProxyType(
    {
        "K-M0": None,
        "K-M1": "K-M0",
        "K-M2": "K-M0",
        "K-M3": "K-M0",
        "K-M4": "K-M0",
        "K-M5": "K-M0",
        "K-M6": "K-M5",
        "K-M7.MEK": "K-M0",
        "K-M7.TERM": "K-M0",
    }
)


def candidate_structures(candidate_id: str) -> tuple[str, ...]:
    """Return the fitted structure ids of one declared candidate."""

    if not isinstance(candidate_id, str) or candidate_id not in CANDIDATE_STRUCTURES:
        _wrong("E-REF-001", "/candidate_id", f"one of {list(CANDIDATE_IDS)}", candidate_id)
    return CANDIDATE_STRUCTURES[candidate_id]


def candidate_primary_structure(candidate_id: str) -> str:
    """Return the primary fitted structure of one candidate."""

    return candidate_structures(candidate_id)[0]


@dataclass(frozen=True)
class SiteSpec(FrozenSpec):
    """One relative pY site of the Stage K panel and its declared latent pool.

    ``beta`` is the response-scale gain of the site in ``log2_ratio`` units per
    unit active fraction.  One site per scalable state family is the registered
    gauge reference and its gain is fixed (``beta_lower == beta_upper``); the
    remaining sites of that family keep a free, bounded gain relative to the
    reference.  The site-to-pool map is an effective projection, never a claim
    that the pY abundance equals the pool's absolute activity or occupancy.
    """

    site_id: str
    gene_symbol: str
    uniprot_accession: str
    residue: str
    position: int
    state_id: str
    role: str
    beta_truth: float
    beta_lower: float
    beta_upper: float
    candidate_requirements: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "site_id", _text(self.site_id, "/site_id", nonempty=True))
        object.__setattr__(self, "gene_symbol", _text(self.gene_symbol, "/gene_symbol", nonempty=True))
        accession = _text(self.uniprot_accession, "/uniprot_accession", nonempty=True)
        if not re.fullmatch(r"[A-Z0-9]{6,10}", accession):
            _wrong("E-SCHEMA-001", "/uniprot_accession", "an uppercase UniProt accession", accession)
        object.__setattr__(self, "uniprot_accession", accession)
        object.__setattr__(self, "residue", _enum(self.residue, "/residue", ("Y",)))
        object.__setattr__(self, "position", _integer(self.position, "/position", minimum=1))
        object.__setattr__(self, "state_id", _enum(self.state_id, "/state_id", STATE_IDS))
        object.__setattr__(self, "role", _enum(self.role, "/role", OBSERVATION_ROLES))
        truth = _finite(self.beta_truth, "/beta_truth", positive=True)
        lower = _finite(self.beta_lower, "/beta_lower", positive=True)
        upper = _finite(self.beta_upper, "/beta_upper", positive=True)
        if not lower <= upper:
            _wrong("E-NUM-001", "/beta_lower", "a lower bound at or below the upper bound", (lower, upper))
        if not lower <= truth <= upper:
            _wrong(
                "E-NUM-001", "/beta_truth",
                f"a declared response-scale gain inside [{lower}, {upper}]", truth,
            )
        object.__setattr__(self, "beta_truth", truth)
        object.__setattr__(self, "beta_lower", lower)
        object.__setattr__(self, "beta_upper", upper)
        requirements = tuple(
            _text(item, "/candidate_requirements", nonempty=True)
            for item in _sequence(self.candidate_requirements, "/candidate_requirements")
        )
        for candidate_id in requirements:
            if candidate_id not in CANDIDATE_IDS:
                _wrong("E-REF-001", "/candidate_requirements", "declared candidate ids", candidate_id)
        if self.role != "conditionally_required" and requirements:
            _wrong(
                "E-REF-001", "/candidate_requirements",
                "an empty tuple for a required or auxiliary site", requirements,
            )
        if self.role == "conditionally_required" and not requirements:
            _wrong(
                "E-REF-001", "/candidate_requirements",
                "at least one candidate that requires the conditional proxy", requirements,
            )
        object.__setattr__(self, "candidate_requirements", requirements)
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def beta_fixed(self) -> bool:
        """Return whether the response-scale gain is gauge-fixed (not fitted)."""

        return self.beta_lower == self.beta_upper

    @property
    def observable_id(self) -> str:
        return self.site_id


def _site_specs() -> tuple[SiteSpec, ...]:
    # Fixed gains are the registered gauge references of their state family; the
    # EGFR Y1172 and MAPK3 Y204 gains stay free relative to the reference.
    return (
        SiteSpec(
            "EGFR_Y1110", "EGFR", "P00533", "Y", 1110, "r", "required",
            1.0, 1.0, 1.0, (),
            "Required receptor pY proxy and registered receptor gauge reference; cannot give "
            "membrane/endosomal fractions or absolute receptor activity.",
        ),
        SiteSpec(
            "EGFR_Y1172", "EGFR", "P00533", "Y", 1172, "r", "required",
            1.3, 0.2, 5.0, (),
            "Independent receptor pY proxy; free relative response gain within the receptor family.",
        ),
        SiteSpec(
            "SHC1_Y427", "SHC1", "P29353", "Y", 427, "shc", "required",
            1.1, 1.1, 1.1, (),
            "Required proximal adaptor proxy and SHC family gauge reference; SHC1 phosphorylation "
            "is not the GRB2:SOS recruitment amount.",
        ),
        SiteSpec(
            "MAPK1_Y187", "MAPK1", "P28482", "Y", 187, "erk", "required",
            1.0, 1.0, 1.0, (),
            "Required terminal ERK response proxy and ERK family gauge reference; one pY readout "
            "does not determine dual-site phosphorylation or catalytic activity.",
        ),
        SiteSpec(
            "MAPK3_Y204", "MAPK3", "P27361", "Y", 204, "erk", "required",
            1.2, 0.2, 5.0, (),
            "Second ERK member kept as its own observation; free relative gain within the ERK family.",
        ),
        SiteSpec(
            "GAB1_Y659", "GAB1", "Q13480", "Y", 659, "gab1", "conditionally_required",
            1.0, 1.0, 1.0, ("K-M5", "K-M6"),
            "GAB1 scaffold proxy required by the GAB1/SHP2 candidates; one GAB1 site cannot prove "
            "dual-site docking, phosphatase activity or loop closure.",
        ),
        SiteSpec(
            "PTPN11_Y542", "PTPN11", "Q06124", "Y", 542, "shp2", "conditionally_required",
            0.8, 0.8, 0.8, ("K-M5", "K-M6"),
            "SHP2 activation proxy required by the GAB1/SHP2 candidates.",
        ),
        SiteSpec(
            "CBL_Y674", "CBL", "P22681", "Y", 674, "cbl", "conditionally_required",
            1.1, 1.1, 1.1, ("K-M4",),
            "CBL recruitment proxy required by the CBL candidate; it does not represent E3 "
            "activity, receptor ubiquitination or degradation.",
        ),
        SiteSpec(
            "PLCG1_Y783", "PLCG1", "P19174", "Y", 783, "plc", "auxiliary",
            0.7, 0.7, 0.7, (),
            "Frozen auxiliary branch readout; consistency only, excluded from the main RAF "
            "feedback scoring.",
        ),
    )


#: Declared pY sites in canonical order.
SITE_SPECS: tuple[SiteSpec, ...] = _site_specs()

#: Declared pY sites keyed by identifier.
SITE_SPEC_MAP: Mapping[str, SiteSpec] = MappingProxyType({site.site_id: site for site in SITE_SPECS})

#: Declared pY site order shared by panels, likelihood arrays and the fixture.
SITE_IDS: tuple[str, ...] = tuple(site.site_id for site in SITE_SPECS)


class PoolSpecError(RuntimeError):  # pragma: no cover - defensive only
    """Raised if the declared pools are defined before the declared sites."""


def _pool_specs() -> tuple[PoolSpec, ...]:
    return (
        PoolSpec(
            "r", "activated EGFR receptor", "receptor", "egf", "k_r", "d_r", False,
            ("EGFR_Y1110", "EGFR_Y1172"),
            "Receptor activation driven by the bounded EGF dose-response; latent membrane/endosomal "
            "partitioning is not modelled and its pY proxy is not absolute activity.",
        ),
        PoolSpec(
            "shc", "SHC1 adaptor phospho-pool", "adaptor", "r", "k_shc", "d_shc", False,
            ("SHC1_Y427",),
            "SHC1 adaptor activation; the pY proxy is not the GRB2:SOS recruitment amount.",
        ),
        PoolSpec(
            "sos", "GRB2:SOS proximal recruitment", "sos_recruitment", "shc", "k_sos", "d_sos", True,
            (),
            "Latent GRB2:SOS recruitment pool; its inhibitory sites are not directly observed.",
        ),
        PoolSpec(
            "ras", "RAS-GTP effective pool", "ras_gtp", "sos", "k_ras", "d_ras", True,
            (),
            "Latent RAS-GTP effective pool.",
        ),
        PoolSpec(
            "raf", "effective RAF pool", "raf_effective", "ras", "k_raf", "d_raf", True,
            (),
            "Latent effective RAF pool; no RAF1 site is measured and no RAF isoform is claimed.",
        ),
        PoolSpec(
            "mek", "effective MEK pool", "mek_effective", "raf", "k_mek", "d_mek", True,
            (),
            "Latent effective MEK pool.",
        ),
        PoolSpec(
            "erk", "active ERK pool", "erk_active", "mek", "k_erk", "d_erk", False,
            ("MAPK1_Y187", "MAPK3_Y204"),
            "Terminal ERK active pool observed through two separate member pY sites.",
        ),
        PoolSpec(
            "gab1", "GAB1 scaffold phospho-pool", "gab1_scaffold", "r", "k_gab1", "d_gab1", False,
            ("GAB1_Y659",),
            "GAB1 scaffold activation driven by the receptor.",
        ),
        PoolSpec(
            "shp2", "SHP2 active pool", "shp2_active", "gab1", "k_shp2", "d_shp2", False,
            ("PTPN11_Y542",),
            "SHP2 activation driven by GAB1.",
        ),
        PoolSpec(
            "cbl", "CBL recruitment pool", "cbl_recruitment", "r", "k_cbl", "d_cbl", False,
            ("CBL_Y674",),
            "CBL recruitment driven by the receptor.",
        ),
        PoolSpec(
            "plc", "PLCG1 branch pool", "plcg1_branch", "r", "k_plc", "d_plc", False,
            ("PLCG1_Y783",),
            "Frozen auxiliary PLCG1 branch readout.",
        ),
    )


#: Declared effective pools in state-vector order.
POOL_SPECS: tuple[PoolSpec, ...] = _pool_specs()

#: Declared effective pools keyed by state id.
POOL_SPEC_MAP: Mapping[str, PoolSpec] = MappingProxyType({pool.state_id: pool for pool in POOL_SPECS})

#: Declared full panel and the proximal equivalence panel.
PANEL_IDS: tuple[str, ...] = ("full", "proximal")
PROXIMAL_PANEL_SITE_IDS: tuple[str, ...] = tuple(
    site_id for site_id in SITE_IDS if SITE_SPEC_MAP[site_id].state_id != "erk"
)
PANEL_SITE_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"full": SITE_IDS, "proximal": PROXIMAL_PANEL_SITE_IDS}
)


def _validate_pool_declaration() -> None:
    if tuple(pool.state_id for pool in POOL_SPECS) != STATE_IDS:
        raise PoolSpecError("declared pool order does not match STATE_IDS")


_validate_pool_declaration()


# ---------------------------------------------------------------------------
# Declared parameters with units, bounds and truth


@dataclass(frozen=True)
class ForwardMap(FrozenSpec):
    """Declared integrator and tolerances of the reported forward map."""

    integrator: str = SOLVER_METHOD
    rtol: float = SOLVER_RTOL
    atol: float = SOLVER_ATOL

    def __post_init__(self) -> None:
        object.__setattr__(self, "integrator", _enum(self.integrator, "/integrator", ("DOP853", "LSODA")))
        object.__setattr__(self, "rtol", _finite(self.rtol, "/rtol", positive=True))
        object.__setattr__(self, "atol", _finite(self.atol, "/atol", positive=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.integrator, "rtol": self.rtol, "atol": self.atol}


#: The declared forward map of every reported trajectory.
DEFAULT_FORWARD_MAP = ForwardMap()


@dataclass(frozen=True)
class ParameterDefinition(FrozenSpec):
    """One declared parameter: name, unit, role, hard box and declared truth.

    Shared kinetic and input parameters carry the same truth in every structure,
    so candidate comparison cannot be confounded by undeclared parameter
    differences.  A mechanism parameter belongs to exactly one fitted structure
    and is the generating value of that structure's declared truth set.  Bounds
    are hard boxes: a value outside them is rejected, never clipped.
    """

    name: str
    unit: str
    role: str
    lower: float
    upper: float
    truth: float
    description: str
    structure_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "/name", nonempty=True))
        object.__setattr__(self, "unit", _text(self.unit, "/unit", nonempty=True))
        if self.unit not in (RATE_UNIT, STATE_UNIT, DOSE_UNIT):
            _wrong(
                "E-UNIT-001", "/unit",
                f"a declared unit in {{{RATE_UNIT!r}, {STATE_UNIT!r}, {DOSE_UNIT!r}}}", self.unit,
            )
        object.__setattr__(self, "role", _enum(self.role, "/role", ("shared_kinetic", "input", "mechanism")))
        lower = _finite(self.lower, "/lower")
        upper = _finite(self.upper, "/upper")
        truth = _finite(self.truth, "/truth")
        if not lower < upper:
            _wrong("E-NUM-001", "/lower", "a lower bound strictly below the upper bound", (lower, upper))
        if not lower <= truth <= upper:
            _wrong("E-NUM-001", "/truth", f"a declared truth inside the box [{lower}, {upper}]", truth)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "truth", truth)
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        if self.role == "mechanism":
            if self.structure_id not in STRUCTURE_IDS or self.structure_id == "K-M0":
                _wrong(
                    "E-REF-001", "/structure_id",
                    "one of the structure-bearing ids " + ", ".join(STRUCTURE_IDS[1:]),
                    self.structure_id,
                )
            if MECHANISM_PARAMETER_OWNER.get(self.name) != self.structure_id:
                _wrong(
                    "E-REF-001", "/structure_id",
                    f"the primary declaring structure {MECHANISM_PARAMETER_OWNER.get(self.name)!r} "
                    f"of the mechanism parameter {self.name!r}",
                    self.structure_id,
                )
        elif self.structure_id is not None:
            _wrong("E-REF-001", "/structure_id", "null for a shared/input parameter", self.structure_id)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "role": self.role,
            "lower": self.lower,
            "upper": self.upper,
            "truth": self.truth,
            "description": self.description,
            "structure_id": self.structure_id,
        }


#: Declared first-order activation/deactivation rates (``min^-1``).
SHARED_KINETIC_PARAMETERS: tuple[str, ...] = tuple(
    name for pool in POOL_SPECS for name in (pool.activation_parameter, pool.deactivation_parameter)
)

#: Declared input dose-response constants (known; not fit as structural kinetics).
INPUT_PARAMETERS: tuple[str, ...] = ("ec50_ng_ml", "hill")

#: Mechanism parameters declared by each fitted structure (empty for K-M0).
MECHANISM_PARAMETER_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "K-M0": (),
        "K-M1": ("gamma_sos",),
        "K-M2": ("gamma_raf",),
        "K-M3": ("lambda_adapt",),
        "K-M4": ("gamma_cbl",),
        "K-M5": ("gamma_gab1",),
        "K-M6": ("gamma_gab1", "gamma_loop"),
        "K-M7.MEK": ("gamma_mek",),
        "K-M7.TERM": ("delta_terminal",),
    }
)

#: Fitted structures that declare each mechanism parameter.  ``gamma_gab1`` is
#: declared by both ``K-M5`` and its child ``K-M6`` because ``K-M6`` inherits the
#: complete ``K-M5`` amplification term.
MECHANISM_PARAMETER_STRUCTURES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        parameter: tuple(
            structure_id
            for structure_id, parameters in MECHANISM_PARAMETER_NAMES.items()
            if parameter in parameters
        )
        for parameter in dict.fromkeys(
            parameter for parameters in MECHANISM_PARAMETER_NAMES.values() for parameter in parameters
        )
    }
)

#: Primary declaring structure of each mechanism parameter (its first declarer).
MECHANISM_PARAMETER_OWNER: Mapping[str, str] = MappingProxyType(
    {parameter: structures[0] for parameter, structures in MECHANISM_PARAMETER_STRUCTURES.items()}
)


#: Declared shared kinetic truths (``min^-1``) of every effective pool.
_SHARED_KINETIC_TRUTH: Mapping[str, float] = MappingProxyType(
    {
        "k_r": 3.0, "d_r": 1.0,
        "k_shc": 3.5, "d_shc": 0.5,
        "k_sos": 3.5, "d_sos": 0.6,
        "k_ras": 5.5, "d_ras": 0.8,
        "k_raf": 0.9, "d_raf": 0.85,
        "k_mek": 1.8, "d_mek": 0.85,
        "k_erk": 1.4, "d_erk": 0.4,
        "k_gab1": 2.5, "d_gab1": 1.0,
        "k_shp2": 3.0, "d_shp2": 1.0,
        "k_cbl": 1.5, "d_cbl": 0.8,
        "k_plc": 3.0, "d_plc": 1.2,
    }
)

def _parameter_definitions() -> tuple[ParameterDefinition, ...]:
    rate = RATE_UNIT
    definitions: list[ParameterDefinition] = []
    for pool in POOL_SPECS:
        definitions.append(
            ParameterDefinition(
                pool.activation_parameter, rate, "shared_kinetic", 1e-3, 10.0,
                _SHARED_KINETIC_TRUTH[pool.activation_parameter],
                f"Activation rate of the {pool.name} driven by {pool.upstream}.",
            )
        )
        definitions.append(
            ParameterDefinition(
                pool.deactivation_parameter, rate, "shared_kinetic", 1e-3, 10.0,
                _SHARED_KINETIC_TRUTH[pool.deactivation_parameter],
                f"Constant first-order deactivation rate of the {pool.name}.",
            )
        )
    definitions.extend(
        (
            ParameterDefinition(
                "ec50_ng_ml", DOSE_UNIT, "input", 1.0, 500.0, 25.0,
                "Declared EGF half-maximal concentration of the bounded dose-response g(u).",
            ),
            ParameterDefinition(
                "hill", STATE_UNIT, "input", 0.5, 4.0, 1.2,
                "Declared Hill exponent of the bounded dose-response g(u).",
            ),
            ParameterDefinition(
                "gamma_sos", STATE_UNIT, "mechanism", 0.0, 500.0, 30.0,
                "K-M1 ERK negative feedback on GRB2:SOS recruitment: activation divided by "
                "1+gamma_sos*ERK.  Dimensionless effective gain, not a physical rate.",
                structure_id="K-M1",
            ),
            ParameterDefinition(
                "gamma_raf", STATE_UNIT, "mechanism", 0.0, 500.0, 50.0,
                "K-M2 ERK negative feedback on effective RAF activation: activation divided by "
                "1+gamma_raf*ERK.  Dimensionless effective gain, not a physical rate.",
                structure_id="K-M2",
            ),
            ParameterDefinition(
                "lambda_adapt", rate, "mechanism", 0.0, 50.0, 2.0,
                "K-M3 stimulus-dependent receptor adaptation added to the receptor deactivation: "
                "d_r+lambda_adapt*g(u).",
                structure_id="K-M3",
            ),
            ParameterDefinition(
                "gamma_cbl", rate, "mechanism", 0.0, 500.0, 3.0,
                "K-M4 effective CBL-mediated receptor attenuation: deactivation d_r+gamma_cbl*CBL.",
                structure_id="K-M4",
            ),
            ParameterDefinition(
                "gamma_gab1", STATE_UNIT, "mechanism", 0.0, 500.0, 2.5,
                "K-M5 GAB1/SHP2 positive amplification of RAS activation: k_ras*SOS*(1+gamma_gab1*SHP2).",
                structure_id="K-M5",
            ),
            ParameterDefinition(
                "gamma_loop", STATE_UNIT, "mechanism", 0.0, 500.0, 3.0,
                "K-M6 RAS/PI3K-to-GAB1 positive recruitment feedback: GAB1 activation multiplied by "
                "1+gamma_loop*RAS.",
                structure_id="K-M6",
            ),
            ParameterDefinition(
                "gamma_mek", STATE_UNIT, "mechanism", 0.0, 500.0, 20.0,
                "K-M7.MEK ERK negative feedback on MEK activation: activation divided by "
                "1+gamma_mek*ERK.",
                structure_id="K-M7.MEK",
            ),
            ParameterDefinition(
                "delta_terminal", rate, "mechanism", 0.0, 100.0, 3.0,
                "K-M7.TERM effective terminal dephosphorylation: ERK deactivation d_erk+delta_terminal*ERK.",
                structure_id="K-M7.TERM",
            ),
        )
    )
    return tuple(definitions)


#: Declared parameter table in canonical order.
PARAMETER_DEFINITIONS: tuple[ParameterDefinition, ...] = _parameter_definitions()

#: Parameter table keyed by name.
PARAMETER_DEFINITION_MAP: Mapping[str, ParameterDefinition] = MappingProxyType(
    {definition.name: definition for definition in PARAMETER_DEFINITIONS}
)


def declared_parameter(name: str) -> ParameterDefinition:
    """Return one declared parameter definition."""

    if isinstance(name, str) and name in PARAMETER_DEFINITION_MAP:
        return PARAMETER_DEFINITION_MAP[name]
    _wrong("E-REF-001", "/name", f"one of {list(PARAMETER_DEFINITION_MAP)}", name)


# ---------------------------------------------------------------------------
# Declared structural candidates: mechanism terms, specs and parameter sets


@dataclass(frozen=True)
class MechanismTerm(FrozenSpec):
    """One declared structural term that distinguishes a structure from its parent.

    ``kind`` names the exact declared operation so tests and reports can verify
    that two structures differ *only* in their declared terms:

    * ``feedback_division``: divide the target activation by
      ``1 + coefficient*feedback_state``;
    * ``activation_multiplier``: multiply the target activation by
      ``1 + coefficient*feedback_state`` (a declared positive amplification);
    * ``deactivation_addition``: add ``coefficient*(feedback_state or g(u))`` to
      the target deactivation;
    * ``deactivation_self``: add ``coefficient*target`` to the target
      deactivation, i.e. subtract ``coefficient*target^2``.

    Every kind preserves the declared invariant ``target in [0, 1]``.
    """

    term_id: str
    target_state: str
    kind: str
    coefficient_parameter: str
    feedback_state: str | None
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "term_id", _text(self.term_id, "/term_id", nonempty=True))
        object.__setattr__(self, "target_state", _enum(self.target_state, "/target_state", STATE_IDS))
        object.__setattr__(
            self, "kind", _enum(
                self.kind, "/kind",
                ("feedback_division", "activation_multiplier", "deactivation_addition", "deactivation_self"),
            ),
        )
        object.__setattr__(
            self, "coefficient_parameter", _text(self.coefficient_parameter, "/coefficient_parameter", nonempty=True),
        )
        if self.coefficient_parameter not in MECHANISM_PARAMETER_OWNER:
            _wrong(
                "E-REF-001", "/coefficient_parameter",
                "a declared mechanism parameter", self.coefficient_parameter,
            )
        if self.feedback_state is not None:
            object.__setattr__(
                self, "feedback_state", _enum(self.feedback_state, "/feedback_state", STATE_IDS),
            )
        if self.kind in ("feedback_division", "activation_multiplier") and self.feedback_state is None:
            _wrong("E-REF-001", "/feedback_state", "a declared feedback pool for this term kind", None)
        if self.kind == "deactivation_self" and self.feedback_state is not None:
            _wrong("E-REF-001", "/feedback_state", "null for a self-limited deactivation term", self.feedback_state)
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "term_id": self.term_id,
            "target_state": self.target_state,
            "kind": self.kind,
            "coefficient_parameter": self.coefficient_parameter,
            "feedback_state": self.feedback_state,
            "description": self.description,
        }


@dataclass(frozen=True)
class MechanismSpec(FrozenSpec):
    """One declared fitted structure of the Stage K-3 candidate family."""

    structure_id: str
    candidate_id: str
    parent_structure_id: str | None
    free_parameters: tuple[str, ...]
    added_terms: tuple[MechanismTerm, ...]
    design_label: str
    description: str

    def __post_init__(self) -> None:
        structure_id = _enum(self.structure_id, "/structure_id", STRUCTURE_IDS)
        object.__setattr__(self, "structure_id", structure_id)
        candidate_id = _enum(self.candidate_id, "/candidate_id", CANDIDATE_IDS)
        if STRUCTURE_CANDIDATE[structure_id] != candidate_id:
            _wrong(
                "E-REF-001", "/candidate_id",
                f"the declared candidate {STRUCTURE_CANDIDATE[structure_id]} of {structure_id}", candidate_id,
            )
        object.__setattr__(self, "candidate_id", candidate_id)
        parent = self.parent_structure_id
        if parent is not None:
            parent = _enum(parent, "/parent_structure_id", STRUCTURE_IDS)
        if parent != STRUCTURE_PARENT[structure_id]:
            _wrong(
                "E-REF-001", "/parent_structure_id",
                f"the declared parent {STRUCTURE_PARENT[structure_id]!r}", parent,
            )
        object.__setattr__(self, "parent_structure_id", parent)
        expected = SHARED_KINETIC_PARAMETERS + MECHANISM_PARAMETER_NAMES[structure_id]
        parameters = tuple(
            _text(item, f"/free_parameters/{index}", nonempty=True)
            for index, item in enumerate(_sequence(self.free_parameters, "/free_parameters"))
        )
        if parameters != expected:
            _wrong(
                "E-SCHEMA-001", "/free_parameters",
                "the shared kinetic parameters followed by this structure's mechanism parameters",
                {"expected": list(expected), "actual": list(parameters)},
            )
        object.__setattr__(self, "free_parameters", parameters)
        terms = tuple(self.added_terms)
        if any(not isinstance(term, MechanismTerm) for term in terms):
            _wrong("E-SCHEMA-001", "/added_terms", "MechanismTerm records", terms)
        declared_term_ids = tuple(term.coefficient_parameter for term in terms)
        if declared_term_ids != MECHANISM_PARAMETER_NAMES[structure_id]:
            _wrong(
                "E-SCHEMA-001", "/added_terms",
                "exactly one declared term per mechanism parameter", declared_term_ids,
            )
        for term in terms:
            if structure_id not in MECHANISM_PARAMETER_STRUCTURES[term.coefficient_parameter]:
                _wrong(
                    "E-REF-001", "/added_terms",
                    f"a term whose parameter is declared by {structure_id}", term.to_dict(),
                )
        object.__setattr__(self, "added_terms", terms)
        object.__setattr__(self, "design_label", _text(self.design_label, "/design_label", nonempty=True))
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def coefficient_parameter_names(self) -> tuple[str, ...]:
        return tuple(term.coefficient_parameter for term in self.added_terms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "structure_id": self.structure_id,
            "candidate_id": self.candidate_id,
            "parent_structure_id": self.parent_structure_id,
            "free_parameters": list(self.free_parameters),
            "added_terms": [term.to_dict() for term in self.added_terms],
            "design_label": self.design_label,
            "description": self.description,
        }


def _mechanism_specs() -> Mapping[str, MechanismSpec]:
    return MappingProxyType(
        {
            "K-M0": MechanismSpec(
                structure_id="K-M0",
                candidate_id="K-M0",
                parent_structure_id=None,
                free_parameters=SHARED_KINETIC_PARAMETERS,
                added_terms=(),
                design_label="feedforward_baseline",
                description=(
                    "Incomplete feedforward EGF->EGFR->SHC->SOS->RAS->RAF->MEK->ERK chain with "
                    "shared constant first-order activation/deactivation and effective decay."
                ),
            ),
            "K-M1": MechanismSpec(
                structure_id="K-M1",
                candidate_id="K-M1",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_sos",),
                added_terms=(
                    MechanismTerm(
                        term_id="erk_inhibits_sos_recruitment",
                        target_state="sos",
                        kind="feedback_division",
                        coefficient_parameter="gamma_sos",
                        feedback_state="erk",
                        description="GRB2:SOS recruitment activation is divided by 1+gamma_sos*ERK.",
                    ),
                ),
                design_label="erk_inhibits_sos",
                description=(
                    "ERK negative feedback lowering RAS drive through the latent GRB2:SOS "
                    "recruitment pool; SOS is not directly measured, so this may be isomorphic to K-M2."
                ),
            ),
            "K-M2": MechanismSpec(
                structure_id="K-M2",
                candidate_id="K-M2",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_raf",),
                added_terms=(
                    MechanismTerm(
                        term_id="erk_inhibits_effective_raf",
                        target_state="raf",
                        kind="feedback_division",
                        coefficient_parameter="gamma_raf",
                        feedback_state="erk",
                        description="Effective RAF activation is divided by 1+gamma_raf*ERK.",
                    ),
                ),
                design_label="erk_inhibits_effective_raf",
                description=(
                    "Projection of the hidden E05 molecular edge onto the effective RAF pool; RAF is "
                    "not measured and no RAF1 site or isoform is claimed."
                ),
            ),
            "K-M3": MechanismSpec(
                structure_id="K-M3",
                candidate_id="K-M3",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("lambda_adapt",),
                added_terms=(
                    MechanismTerm(
                        term_id="stimulus_dependent_receptor_adaptation",
                        target_state="r",
                        kind="deactivation_addition",
                        coefficient_parameter="lambda_adapt",
                        feedback_state=None,
                        description="Receptor deactivation becomes d_r+lambda_adapt*g(u), a stimulus-dependent adaptation.",
                    ),
                ),
                design_label="receptor_adaptation",
                description=(
                    "Stimulus-dependent receptor effective adaptation, interpretable as endocytosis "
                    "or redistribution without claiming either."
                ),
            ),
            "K-M4": MechanismSpec(
                structure_id="K-M4",
                candidate_id="K-M4",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_cbl",),
                added_terms=(
                    MechanismTerm(
                        term_id="cbl_attenuates_receptor",
                        target_state="r",
                        kind="deactivation_addition",
                        coefficient_parameter="gamma_cbl",
                        feedback_state="cbl",
                        description="Receptor deactivation becomes d_r+gamma_cbl*CBL, an effective CBL-mediated attenuation.",
                    ),
                ),
                design_label="cbl_receptor_attenuation",
                description=(
                    "EGFR->CBL effective receptor attenuation covering CBL-mediated degradation "
                    "hypotheses without claiming E3 activity or degradation from pY."
                ),
            ),
            "K-M5": MechanismSpec(
                structure_id="K-M5",
                candidate_id="K-M5",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_gab1",),
                added_terms=(
                    MechanismTerm(
                        term_id="gab1_shp2_amplifies_ras",
                        target_state="ras",
                        kind="activation_multiplier",
                        coefficient_parameter="gamma_gab1",
                        feedback_state="shp2",
                        description="RAS activation is multiplied by 1+gamma_gab1*SHP2.",
                    ),
                ),
                design_label="gab1_shp2_positive_amplification",
                description=(
                    "EGFR->GAB1->SHP2 positive amplification of RAS; scaffold and SHP2-mediated "
                    "routes are not separated and the loop is not closed."
                ),
            ),
            "K-M6": MechanismSpec(
                structure_id="K-M6",
                candidate_id="K-M6",
                parent_structure_id="K-M5",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_gab1", "gamma_loop"),
                added_terms=(
                    MechanismTerm(
                        term_id="gab1_shp2_amplifies_ras",
                        target_state="ras",
                        kind="activation_multiplier",
                        coefficient_parameter="gamma_gab1",
                        feedback_state="shp2",
                        description="RAS activation is multiplied by 1+gamma_gab1*SHP2.",
                    ),
                    MechanismTerm(
                        term_id="ras_pi3k_recruits_gab1",
                        target_state="gab1",
                        kind="activation_multiplier",
                        coefficient_parameter="gamma_loop",
                        feedback_state="ras",
                        description="GAB1 activation is multiplied by 1+gamma_loop*RAS.",
                    ),
                ),
                design_label="ras_pi3k_gab1_feedback_loop",
                description=(
                    "K-M5 plus a RAS/PI3K->GAB1 effective recruitment feedback; the closed loop is a "
                    "hypothesis to evaluate and can be equivalent to feedforward without PI3K data."
                ),
            ),
            "K-M7.MEK": MechanismSpec(
                structure_id="K-M7.MEK",
                candidate_id="K-M7",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("gamma_mek",),
                added_terms=(
                    MechanismTerm(
                        term_id="erk_inhibits_mek",
                        target_state="mek",
                        kind="feedback_division",
                        coefficient_parameter="gamma_mek",
                        feedback_state="erk",
                        description="MEK activation is divided by 1+gamma_mek*ERK.",
                    ),
                ),
                design_label="erk_inhibits_mek",
                description=(
                    "K-M7 pre-registered alternative A: ERK negative feedback onto MEK, an "
                    "alternative terminal-feedback structure fitted separately."
                ),
            ),
            "K-M7.TERM": MechanismSpec(
                structure_id="K-M7.TERM",
                candidate_id="K-M7",
                parent_structure_id="K-M0",
                free_parameters=SHARED_KINETIC_PARAMETERS + ("delta_terminal",),
                added_terms=(
                    MechanismTerm(
                        term_id="effective_terminal_erk_dephosphorylation",
                        target_state="erk",
                        kind="deactivation_self",
                        coefficient_parameter="delta_terminal",
                        feedback_state=None,
                        description="ERK deactivation becomes d_erk+delta_terminal*ERK, an effective terminal dephosphorylation.",
                    ),
                ),
                design_label="terminal_erk_dephosphorylation",
                description=(
                    "K-M7 pre-registered alternative B: effective terminal ERK dephosphorylation, "
                    "fitted separately from alternative A."
                ),
            ),
        }
    )


#: Declared fitted structures keyed by structure id.
MECHANISM_SPECS: Mapping[str, MechanismSpec] = _mechanism_specs()

#: Declared mechanism parameters of every structure in canonical order.
STRUCTURE_MECHANISM_PARAMETERS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {structure_id: spec.coefficient_parameter_names for structure_id, spec in MECHANISM_SPECS.items()}
)


def resolve_structure_id(value: str) -> str:
    """Resolve a candidate id to its primary fitted structure id.

    A fitted structure id is returned unchanged (including ``K-M7.MEK`` and
    ``K-M7.TERM``); a candidate id resolves to the candidate's primary fitted
    structure.
    """

    if isinstance(value, str) and value in MECHANISM_SPECS:
        return value
    if isinstance(value, str) and value in CANDIDATE_STRUCTURES:
        return CANDIDATE_STRUCTURES[value][0]
    _wrong(
        "E-REF-001", "/structure_id",
        f"one of the fitted structures {list(STRUCTURE_IDS)} or candidates {list(CANDIDATE_IDS)}", value,
    )


def structure_mechanism(structure_id: str) -> MechanismSpec:
    """Return the declared mechanism record of one fitted structure."""

    return MECHANISM_SPECS[resolve_structure_id(structure_id)]


def candidate_mechanism(candidate_id: str) -> MechanismSpec:
    """Return the primary mechanism record of one declared candidate."""

    return MECHANISM_SPECS[candidate_primary_structure(candidate_id)]


def structure_free_parameters(structure_id: str) -> tuple[str, ...]:
    """Return the declared fit parameters (hard box) of one fitted structure."""

    return structure_mechanism(structure_id).free_parameters


#: Stage J style alias: the first argument may be a candidate or structure id.
candidate_free_parameters = structure_free_parameters


def structure_parameter_names(structure_id: str) -> tuple[str, ...]:
    """Return every parameter needed to evaluate one structure's forward map."""

    return structure_mechanism(structure_id).free_parameters + INPUT_PARAMETERS


#: Stage J style alias: the first argument may be a candidate or structure id.
candidate_parameter_names = structure_parameter_names


def structure_parameter_bounds(structure_id: str) -> tuple[tuple[str, float, float], ...]:
    """Return the ``(name, lower, upper)`` hard box of one structure's fit parameters."""

    return tuple(
        (name, PARAMETER_DEFINITION_MAP[name].lower, PARAMETER_DEFINITION_MAP[name].upper)
        for name in structure_free_parameters(structure_id)
    )


#: Stage J style alias: the first argument may be a candidate or structure id.
candidate_parameter_bounds = structure_parameter_bounds


@dataclass(frozen=True)
class ParameterSet(FrozenSpec):
    """A validated structure parameter vector with the declared units and bounds."""

    structure_id: str
    values: Mapping[str, Any]

    def __post_init__(self) -> None:
        structure = structure_mechanism(self.structure_id)
        object.__setattr__(self, "structure_id", structure.structure_id)
        declared = structure_parameter_names(structure.structure_id)
        values = _mapping(self.values, "/values")
        missing = [name for name in declared if name not in values]
        unknown = [name for name in values if name not in declared]
        if missing:
            _wrong("E-REF-001", "/values", "a value for every declared parameter", missing)
        if unknown:
            _wrong("E-REF-001", "/values", "only the declared parameters of this structure", unknown)
        resolved: dict[str, float] = {}
        for name in declared:
            definition = PARAMETER_DEFINITION_MAP[name]
            value = _finite(values[name], "/values/" + name)
            if not definition.lower <= value <= definition.upper:
                _wrong(
                    "E-NUM-001", "/values/" + name,
                    f"a value inside the declared box [{definition.lower}, {definition.upper}]", value,
                )
            resolved[name] = value
        object.__setattr__(self, "values", MappingProxyType(resolved))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def value(self, name: str) -> float:
        if name not in self.values:
            _wrong("E-REF-001", "/parameter", "a parameter of this structure set", name)
        return float(self.values[name])


def parameter_set(structure_id: str, overrides: Mapping[str, Any] | None = None) -> ParameterSet:
    """Build a structure parameter set from the declared truth plus overrides.

    The declared truth of every shared/input parameter is identical across
    structures; only the structure's own mechanism coefficients differ.  This is
    what makes candidate comparison free of undeclared parameter differences.
    """

    structure = structure_mechanism(structure_id)
    values: dict[str, float] = {
        name: PARAMETER_DEFINITION_MAP[name].truth for name in structure_parameter_names(structure.structure_id)
    }
    if overrides is not None:
        provided = _mapping(overrides, "/overrides")
        unknown = [name for name in provided if name not in values]
        if unknown:
            _wrong("E-REF-001", "/overrides", "only parameters of this structure", unknown)
        values.update({name: _finite(provided[name], "/overrides/" + name) for name in provided})
    return ParameterSet(structure_id=structure.structure_id, values=values)


def truth_parameters(structure_id: str) -> ParameterSet:
    """Return the declared truth parameter set of one fitted structure."""

    return parameter_set(structure_id)


def null_mechanism_parameters(structure_id: str) -> ParameterSet:
    """Return the declared parent reduction of one fitted structure.

    Only the mechanism coefficients that distinguish the structure from its
    declared direct parent are set to zero; inherited coefficients keep their
    declared truth.  This is the reduction used to check that a structure
    reduces exactly to its parent (``K-M6 -> K-M5 -> K-M0``).  Zeroing *every*
    mechanism coefficient of a structure is available through
    :func:`parameter_set` with explicit overrides.
    """

    structure = structure_mechanism(structure_id)
    parent_parameters = (
        set(MECHANISM_PARAMETER_NAMES[structure.parent_structure_id])
        if structure.parent_structure_id is not None
        else set()
    )
    reduced = [
        name for name in structure.coefficient_parameter_names if name not in parent_parameters
    ]
    return parameter_set(structure.structure_id, {name: 0.0 for name in reduced})


#: The declared truth of generated structures is the generating interval
#: ``K-M2`` for the recoverable hidden-feedback benchmark.
GENERATING_STRUCTURE = RECOVERABLE_TRUTH_STRUCTURE


# ---------------------------------------------------------------------------
# EGF input, declared samples and baseline matching


def dose_response_g(dose_ng_ml: float, ec50_ng_ml: float, hill: float) -> float:
    """Return the declared bounded EGF dose-response ``g(u)`` in ``[0, 1]``.

    ``g(u) = u^hill / (EC50^hill + u^hill)`` for ``u > 0`` and ``g(0) = 0``; the
    declared dose must be finite and non-negative and the constants strictly
    positive.  The function is monotone increasing and saturates at one.
    """

    dose = _finite(dose_ng_ml, "/dose_ng_ml", nonnegative=True)
    ec50 = _finite(ec50_ng_ml, "/ec50_ng_ml", positive=True)
    exponent = _finite(hill, "/hill", positive=True)
    if dose <= 0.0:
        return 0.0
    scaled = (dose / ec50) ** exponent
    return float(scaled / (1.0 + scaled))


@dataclass(frozen=True)
class SampleSpec(FrozenSpec):
    """One declared lysate sample of the synthetic 5 x 6 design.

    The six untreated samples are the matched baselines; only treated samples
    carry relative observations.  ``matched_untreated_sample_id`` records the
    declared synthetic pairing and ``layer_offset`` the residual layer difference
    ``u`` that remains after matching (paired matching cancels it; group-center
    matching leaves the declared residual).  ``split`` records the declared
    training/holdout role; the holdouts are never opened by this module.
    """

    sample_id: str
    replicate_index: int
    time_min: float
    condition: str
    batch_id: str
    matching_mode: str
    matched_untreated_sample_id: str | None
    baseline_group: str
    layer_offset: float
    split: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", _text(self.sample_id, "/sample_id", nonempty=True))
        object.__setattr__(
            self, "replicate_index", _integer(self.replicate_index, "/replicate_index", minimum=0),
        )
        if self.replicate_index >= REPLICATE_COUNT:
            _wrong("E-NUM-001", "/replicate_index", f"an index below {REPLICATE_COUNT}", self.replicate_index)
        time = _finite(self.time_min, "/time_min", nonnegative=True)
        if time not in SAMPLE_TIMES_MIN:
            _wrong("E-TIME-001", "/time_min", f"a declared sampling time {list(SAMPLE_TIMES_MIN)}", time)
        object.__setattr__(self, "time_min", time)
        object.__setattr__(self, "condition", _enum(self.condition, "/condition", ("untreated", "egf_160ng_ml")))
        object.__setattr__(self, "batch_id", _enum(self.batch_id, "/batch_id", tuple(sorted(set(REPLICATE_BATCHES)))))
        object.__setattr__(
            self, "matching_mode", _enum(self.matching_mode, "/matching_mode", tuple(LAYER_RESIDUAL_OFFSETS)),
        )
        matched = self.matched_untreated_sample_id
        if matched is not None:
            matched = _text(matched, "/matched_untreated_sample_id", nonempty=True)
        object.__setattr__(self, "matched_untreated_sample_id", matched)
        object.__setattr__(self, "baseline_group", _text(self.baseline_group, "/baseline_group", nonempty=True))
        offset = _finite(self.layer_offset, "/layer_offset")
        declared = LAYER_RESIDUAL_OFFSETS[self.matching_mode]
        if not math.isclose(offset, declared, rel_tol=0.0, abs_tol=1e-12):
            _wrong(
                "E-NUM-001", "/layer_offset",
                f"the declared residual layer offset {declared} of matching mode {self.matching_mode!r}",
                offset,
            )
        object.__setattr__(self, "layer_offset", offset)
        object.__setattr__(self, "split", _enum(self.split, "/split", SPLITS))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def treated(self) -> bool:
        return self.condition != "untreated"


def _sample_id(replicate_index: int, time_min: float) -> str:
    return f"sk.rep{replicate_index + 1:02d}.t{int(round(time_min)):02d}"


def _sample_specs() -> tuple[SampleSpec, ...]:
    samples: list[SampleSpec] = []
    for replicate_index in range(REPLICATE_COUNT):
        batch = REPLICATE_BATCHES[replicate_index]
        mode = "paired_replicate" if replicate_index < 3 else "group_center"
        baseline_group = "paired_baseline" if mode == "paired_replicate" else "group_center_baseline"
        untreated_id = _sample_id(replicate_index, 0.0)
        for time_min in SAMPLE_TIMES_MIN:
            treated = time_min != 0.0
            if treated and time_min == 15.0:
                split = TIME_SPLIT
            elif treated and replicate_index >= 4:
                split = REPLICATE_SPLIT
            else:
                split = TRAIN_SPLIT
            samples.append(
                SampleSpec(
                    sample_id=_sample_id(replicate_index, time_min),
                    replicate_index=replicate_index,
                    time_min=time_min,
                    condition="egf_160ng_ml" if treated else "untreated",
                    batch_id=batch,
                    matching_mode=mode,
                    matched_untreated_sample_id=untreated_id if treated else None,
                    baseline_group=baseline_group,
                    layer_offset=LAYER_RESIDUAL_OFFSETS[mode],
                    split=split,
                )
            )
    return tuple(samples)


#: Declared synthetic samples in canonical (replicate, time) order.
SAMPLES: tuple[SampleSpec, ...] = _sample_specs()

#: Declared synthetic samples keyed by sample id.
SAMPLE_MAP: Mapping[str, SampleSpec] = MappingProxyType({sample.sample_id: sample for sample in SAMPLES})

#: Declared treated samples that carry relative observations.
TREATED_SAMPLES: tuple[SampleSpec, ...] = tuple(sample for sample in SAMPLES if sample.treated)

#: Declared untreated baseline samples.
BASELINE_SAMPLES: tuple[SampleSpec, ...] = tuple(sample for sample in SAMPLES if not sample.treated)


def declared_sample(sample_id: str) -> SampleSpec:
    """Return one declared sample record."""

    if isinstance(sample_id, str) and sample_id in SAMPLE_MAP:
        return SAMPLE_MAP[sample_id]
    _wrong("E-REF-001", "/sample_id", "a declared sample id", sample_id)


#: Declared observation status vocabulary (missing is preserved, never imputed).
OBSERVATION_STATUSES: tuple[str, ...] = (
    "observed", "left_censored", "right_censored", "missing_unknown",
)


# ---------------------------------------------------------------------------
# Declared synthetic control structures (negative controls only)


@dataclass(frozen=True)
class ControlStructure(FrozenSpec):
    """One declared generating control structure outside the candidate family.

    Controls are used only to generate the reverse-direction and wrong-sign
    synthetic panels; they are never fitted as candidates.  ``kind`` is one of

    * ``activation_addition``: add ``coefficient*feedback_state*(1-target)`` to
      the target activation;
    * ``activation_multiplier``: multiply the target activation by
      ``1 + coefficient*feedback_state``.

    Both preserve the declared ``[0, 1]`` invariant.
    """

    control_id: str
    kind: str
    target_state: str
    feedback_state: str
    coefficient: float
    direction_semantics: str
    expected_error: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "control_id", _text(self.control_id, "/control_id", nonempty=True))
        object.__setattr__(
            self, "kind", _enum(self.kind, "/kind", ("activation_addition", "activation_multiplier")),
        )
        object.__setattr__(self, "target_state", _enum(self.target_state, "/target_state", STATE_IDS))
        object.__setattr__(
            self, "feedback_state", _enum(self.feedback_state, "/feedback_state", STATE_IDS),
        )
        object.__setattr__(self, "coefficient", _finite(self.coefficient, "/coefficient", positive=True))
        object.__setattr__(
            self, "direction_semantics", _text(self.direction_semantics, "/direction_semantics", nonempty=True),
        )
        object.__setattr__(self, "expected_error", _text(self.expected_error, "/expected_error", nonempty=True))
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)


#: Control-structure identifiers are distinct from every candidate id.
CONTROL_IDS: tuple[str, ...] = ("CTRL-REVERSE-DIRECTION", "CTRL-WRONG-SIGN")


def _control_structures() -> Mapping[str, ControlStructure]:
    return MappingProxyType(
        {
            "CTRL-REVERSE-DIRECTION": ControlStructure(
                control_id="CTRL-REVERSE-DIRECTION",
                kind="activation_addition",
                target_state="erk",
                feedback_state="raf",
                coefficient=2.5,
                direction_semantics="RAF -> ERK positive",
                expected_error="WRONG_DIRECTION",
                description=(
                    "Reverse-direction control: effective RAF directly activates ERK, the reverse of "
                    "the hidden E05 direction ERK -> RAF.  Never fitted as a candidate."
                ),
            ),
            "CTRL-WRONG-SIGN": ControlStructure(
                control_id="CTRL-WRONG-SIGN",
                kind="activation_multiplier",
                target_state="raf",
                feedback_state="erk",
                coefficient=50.0,
                direction_semantics="ERK -> RAF positive",
                expected_error="WRONG_SIGN",
                description=(
                    "Wrong-sign control: ERK positively activates effective RAF, the same direction "
                    "as the hidden E05 edge with the opposite sign.  Never fitted as a candidate."
                ),
            ),
        }
    )


#: Declared control structures keyed by control id.
CONTROL_STRUCTURES: Mapping[str, ControlStructure] = _control_structures()


def declared_control(control_id: str) -> ControlStructure:
    """Return one declared control structure."""

    if isinstance(control_id, str) and control_id in CONTROL_STRUCTURES:
        return CONTROL_STRUCTURES[control_id]
    _wrong("E-REF-001", "/control_id", f"one of {list(CONTROL_IDS)}", control_id)


def control_truth_values(control_id: str) -> Mapping[str, float]:
    """Return the declared generating values of one control structure.

    The shared kinetic and input truths are the declared Stage K-3 truths plus
    the declared control coefficient; the control coefficient is not a
    candidate parameter and carries no fit box.
    """

    structure = declared_control(control_id)
    values = {
        name: PARAMETER_DEFINITION_MAP[name].truth
        for name in SHARED_KINETIC_PARAMETERS + INPUT_PARAMETERS
    }
    values["control_gain"] = structure.coefficient
    return MappingProxyType(values)


# ---------------------------------------------------------------------------
# Declared ODE forward map


def _resolved_states(states: Any, path: str = "/states") -> np.ndarray:
    array = np.asarray(states, dtype=float)
    if array.shape != (len(STATE_IDS),):
        _wrong("E-SCHEMA-001", path, f"a state vector of length {len(STATE_IDS)}", array.shape)
    if not np.all(np.isfinite(array)):
        _wrong("E-NUM-001", path, "finite state values", None)
    if np.any(array < -1e-12) or np.any(array > 1.0 + 1e-12):
        _wrong("E-NUM-001", path, "state fractions in [0, 1]", array.tolist())
    return np.clip(array, 0.0, 1.0)


def initial_states() -> Mapping[str, float]:
    """Return the declared zero baseline active fractions of the starved cells."""

    return MappingProxyType({state: 0.0 for state in STATE_IDS})


#: Declared initial active fractions (starved baseline, all zero).
INITIAL_STATES: Mapping[str, float] = initial_states()


def _declared_drives(states: Mapping[str, float], response: float) -> Mapping[str, float]:
    return MappingProxyType(
        {
            "r": response,
            "shc": states["r"],
            "sos": states["shc"],
            "ras": states["sos"],
            "raf": states["ras"],
            "mek": states["raf"],
            "erk": states["mek"],
            "gab1": states["r"],
            "shp2": states["gab1"],
            "cbl": states["r"],
            "plc": states["r"],
        }
    )


def _derivatives_from_values(
    truth_id: str,
    values: Mapping[str, float],
    states: np.ndarray,
    *,
    dose_ng_ml: float,
) -> np.ndarray:
    x = dict(zip(STATE_IDS, (float(value) for value in states)))
    response = dose_response_g(dose_ng_ml, values["ec50_ng_ml"], values["hill"])
    drives = _declared_drives(x, response)
    activation = {
        pool.state_id: values[pool.activation_parameter] * drives[pool.state_id] for pool in POOL_SPECS
    }
    deactivation = {pool.state_id: values[pool.deactivation_parameter] for pool in POOL_SPECS}
    activation_scale = {state: 1.0 for state in STATE_IDS}
    deactivation_extra = {state: 0.0 for state in STATE_IDS}
    deactivation_self = {state: 0.0 for state in STATE_IDS}
    if truth_id in MECHANISM_SPECS:
        for term in MECHANISM_SPECS[truth_id].added_terms:
            coefficient = values[term.coefficient_parameter]
            feedback = 0.0 if term.feedback_state is None else x[term.feedback_state]
            if term.kind == "feedback_division":
                activation_scale[term.target_state] /= 1.0 + coefficient * feedback
            elif term.kind == "activation_multiplier":
                activation_scale[term.target_state] *= 1.0 + coefficient * feedback
            elif term.kind == "deactivation_addition":
                deactivation_extra[term.target_state] += coefficient * (
                    response if term.feedback_state is None else feedback
                )
            elif term.kind == "deactivation_self":
                deactivation_self[term.target_state] += coefficient
            else:  # pragma: no cover - guarded by MechanismTerm validation
                _wrong("E-REF-001", "/kind", "a declared mechanism term kind", term.kind)
    elif truth_id in CONTROL_STRUCTURES:
        control = CONTROL_STRUCTURES[truth_id]
        coefficient = values["control_gain"]
        feedback = x[control.feedback_state]
        if control.kind == "activation_addition":
            activation[control.target_state] += coefficient * feedback
        elif control.kind == "activation_multiplier":
            activation_scale[control.target_state] *= 1.0 + coefficient * feedback
        else:  # pragma: no cover - guarded by ControlStructure validation
            _wrong("E-REF-001", "/kind", "a declared control kind", control.kind)
    else:
        _wrong(
            "E-REF-001", "/truth_id",
            f"a declared structure {list(STRUCTURE_IDS)} or control {list(CONTROL_IDS)}", truth_id,
        )
    derivatives = []
    for state_id in STATE_IDS:
        value = x[state_id]
        derivatives.append(
            activation[state_id] * activation_scale[state_id] * (1.0 - value)
            - (deactivation[state_id] + deactivation_extra[state_id]) * value
            - deactivation_self[state_id] * value * value
        )
    return np.asarray(derivatives, dtype=float)


def state_derivatives(
    structure_id: str,
    parameters: ParameterSet | Mapping[str, Any],
    time_min: float,
    states: Sequence[float] | np.ndarray,
    *,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
) -> np.ndarray:
    """Return the declared ``dx/dt`` of one fitted structure at one input.

    The declared base law is ``dx/dt = activation*(1-x) - d*x`` per pool with the
    structure's declared terms added.  The returned vector is ordered by
    :data:`STATE_IDS` and carries units ``min^-1``.  The EGF input is the single
    sustained declared dose, so only the sampling time is validated, not used.
    """

    structure = structure_mechanism(structure_id)
    if not isinstance(parameters, ParameterSet):
        _wrong("E-SCHEMA-001", "/parameters", "a ParameterSet", type(parameters).__name__)
    if parameters.structure_id != structure.structure_id:
        _wrong(
            "E-REF-001", "/parameters",
            f"a parameter set of structure {structure.structure_id}", parameters.structure_id,
        )
    _finite(time_min, "/time_min", nonnegative=True)
    resolved = _resolved_states(states)
    return _derivatives_from_values(
        structure.structure_id, parameters.values, resolved, dose_ng_ml=dose_ng_ml,
    )


def _simulate_truth_id(
    truth_id: str,
    values: Mapping[str, float],
    times_min: Sequence[float],
    *,
    dose_ng_ml: float,
    forward_map: ForwardMap | None,
) -> np.ndarray:
    grid = tuple(
        _finite(value, f"/times_min/{index}", nonnegative=True)
        for index, value in enumerate(np.asarray(times_min, dtype=float).reshape(-1))
    )
    if not grid:
        _wrong("E-TIME-001", "/times_min", "at least one time point", grid)
    if any(right <= left for left, right in zip(grid, grid[1:])):
        _wrong("E-TIME-001", "/times_min", "strictly increasing times", grid)
    spec = forward_map if forward_map is not None else DEFAULT_FORWARD_MAP
    if not isinstance(spec, ForwardMap):
        _wrong("E-SCHEMA-001", "/forward_map", "a ForwardMap", type(spec).__name__)
    dose = _finite(dose_ng_ml, "/dose_ng_ml", nonnegative=True)
    if grid[-1] == 0.0:
        return np.zeros((1, len(STATE_IDS)), dtype=float)

    def rhs(time: float, state: np.ndarray) -> np.ndarray:
        return _derivatives_from_values(truth_id, values, state, dose_ng_ml=dose)

    try:
        solution = solve_ivp(
            rhs,
            (0.0, grid[-1]),
            np.zeros(len(STATE_IDS), dtype=float),
            t_eval=grid,
            method=spec.integrator,
            rtol=spec.rtol,
            atol=spec.atol,
        )
    except (ValueError, FloatingPointError) as exc:
        _wrong("E-NUM-001", "/solve_ivp", "a successful integration", str(exc))
    if not solution.success:
        _wrong("E-NUM-001", "/solve_ivp", "a successful integration", solution.message)
    trajectories = np.asarray(solution.y, dtype=float).T
    if trajectories.shape != (len(grid), len(STATE_IDS)):
        _wrong("E-NUM-001", "/trajectory", "one state row per requested time", trajectories.shape)
    if not np.all(np.isfinite(trajectories)):
        _wrong("E-NUM-001", "/trajectory", "finite simulated active fractions", None)
    if np.any(trajectories < -1e-9) or np.any(trajectories > 1.0 + 1e-9):
        _wrong(
            "E-NUM-001", "/trajectory", "simulated active fractions inside [0, 1]",
            (float(trajectories.min()), float(trajectories.max())),
        )
    return np.clip(trajectories, 0.0, 1.0)


def simulate_states(
    structure_id: str,
    parameters: ParameterSet | None,
    times_min: Sequence[float],
    *,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
    forward_map: ForwardMap | None = None,
) -> np.ndarray:
    """Integrate one fitted structure and return active fractions ``(n, 11)``.

    The simulation starts from the declared zero baseline at ``t = 0``.  The
    returned array is in :data:`STATE_IDS` order; every entry is checked to lie in
    ``[0, 1]`` after integration.
    """

    structure = structure_mechanism(structure_id)
    resolved_parameters = truth_parameters(structure.structure_id) if parameters is None else parameters
    if not isinstance(resolved_parameters, ParameterSet):
        _wrong("E-SCHEMA-001", "/parameters", "a ParameterSet or None", type(resolved_parameters).__name__)
    if resolved_parameters.structure_id != structure.structure_id:
        _wrong(
            "E-REF-001", "/parameters",
            f"a parameter set of structure {structure.structure_id}", resolved_parameters.structure_id,
        )
    return _simulate_truth_id(
        structure.structure_id, resolved_parameters.values, times_min,
        dose_ng_ml=dose_ng_ml, forward_map=forward_map,
    )


def simulate_control_states(
    control_id: str,
    times_min: Sequence[float],
    *,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
    forward_map: ForwardMap | None = None,
) -> np.ndarray:
    """Integrate one declared synthetic control structure ``(n, 11)``.

    Controls exist only to generate the reverse-direction and wrong-sign
    benchmark panels; they are never fitted and never enter the candidate set.
    """

    control = declared_control(control_id)
    return _simulate_truth_id(
        control.control_id, control_truth_values(control.control_id), times_min,
        dose_ng_ml=dose_ng_ml, forward_map=forward_map,
    )


def simulate_truth_trajectory(
    structure_id: str,
    times_min: Sequence[float],
    *,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
) -> np.ndarray:
    """Simulate the declared generating truth of one fitted structure."""

    structure = structure_mechanism(structure_id)
    return simulate_states(
        structure.structure_id, truth_parameters(structure.structure_id), times_min,
        dose_ng_ml=dose_ng_ml,
    )


# ---------------------------------------------------------------------------
# Declared relative observation model: sites, gauge and response scale


@dataclass(frozen=True)
class GaugeSpec(FrozenSpec):
    """One registered state-family gauge of the relative observation model.

    The observation operator of a site is ``h_s(z) = latent_scale*z`` and its
    response scale is ``beta_s/latent_scale`` in ``log2_ratio`` per unit active
    fraction.  One site per family is the registered gauge reference and its gain
    is fixed; the product ``h_s(z) - h_s(z0)`` times the response scale is the
    declared relative median.  The transformation ``z -> c*z`` with
    ``beta -> beta/c`` therefore leaves every prediction unchanged.  Fixing a
    gauge is not a physical calibration and gives no absolute concentration,
    occupancy or rate.
    """

    family_id: str
    reference_site_id: str
    reference_gain: float
    latent_scale: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", _enum(self.family_id, "/family_id", STATE_IDS))
        reference = _text(self.reference_site_id, "/reference_site_id", nonempty=True)
        if reference not in SITE_SPEC_MAP:
            _wrong("E-REF-001", "/reference_site_id", "a declared pY site", reference)
        if SITE_SPEC_MAP[reference].state_id != self.family_id:
            _wrong(
                "E-REF-001", "/reference_site_id",
                f"a site of the state family {self.family_id}", reference,
            )
        if not SITE_SPEC_MAP[reference].beta_fixed:
            _wrong(
                "E-REF-001", "/reference_site_id",
                "the registered gauge-reference site of its family (fixed gain)", reference,
            )
        gain = _finite(self.reference_gain, "/reference_gain", positive=True)
        site_gain = SITE_SPEC_MAP[reference]
        if not math.isclose(gain, site_gain.beta_truth, rel_tol=0.0, abs_tol=1e-12):
            _wrong(
                "E-REF-001", "/reference_gain",
                f"the declared gauge-reference gain {site_gain.beta_truth}", gain,
            )
        object.__setattr__(self, "reference_gain", gain)
        scale = _finite(self.latent_scale, "/latent_scale", positive=True)
        if not math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
            _wrong(
                "E-REF-001", "/latent_scale",
                "the declared canonical latent scale 1.0 (other scales are observation-equivalent)",
                scale,
            )
        object.__setattr__(self, "latent_scale", scale)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)


def _gauges() -> Mapping[str, GaugeSpec]:
    return MappingProxyType(
        {
            "r": GaugeSpec("r", "EGFR_Y1110", 1.0, 1.0),
            "shc": GaugeSpec("shc", "SHC1_Y427", 1.1, 1.0),
            "erk": GaugeSpec("erk", "MAPK1_Y187", 1.0, 1.0),
            "gab1": GaugeSpec("gab1", "GAB1_Y659", 1.0, 1.0),
            "shp2": GaugeSpec("shp2", "PTPN11_Y542", 0.8, 1.0),
            "cbl": GaugeSpec("cbl", "CBL_Y674", 1.1, 1.0),
            "plc": GaugeSpec("plc", "PLCG1_Y783", 0.7, 1.0),
        }
    )


#: Declared registered gauges of the observed state families.
GAUGES: Mapping[str, GaugeSpec] = _gauges()

#: Declared observed state families (the latent pools have no direct gauge).
OBSERVED_STATE_IDS: tuple[str, ...] = tuple(GAUGES)


def declared_site(site_id: str) -> SiteSpec:
    """Return one declared pY site."""

    if isinstance(site_id, str) and site_id in SITE_SPEC_MAP:
        return SITE_SPEC_MAP[site_id]
    _wrong("E-REF-001", "/site_id", f"one of {list(SITE_IDS)}", site_id)


def site_beta_bounds(site_id: str) -> tuple[float, float]:
    """Return the declared response-scale box of one site."""

    site = declared_site(site_id)
    return (site.beta_lower, site.beta_upper)


def site_beta_free(site_id: str) -> bool:
    """Return whether the site's response-scale gain is a free fit parameter."""

    return not declared_site(site_id).beta_fixed


def required_sites_for(structure_id: str) -> tuple[str, ...]:
    """Return the pY sites required to score one fitted structure.

    Core required sites are always needed; a conditional proxy is required only
    when its candidate is scored.  An auxiliary site is never required.
    """

    structure = structure_mechanism(structure_id)
    required = [
        site.site_id for site in SITE_SPECS if site.role == "required"
    ]
    required.extend(
        site.site_id
        for site in SITE_SPECS
        if site.role == "conditionally_required" and structure.candidate_id in site.candidate_requirements
    )
    return tuple(required)


def observation_operator(site_id: str, active_fraction: float, *, observation_scale: float = 1.0) -> float:
    """Return the declared observation operator ``h_s(z) = c*z`` of one site."""

    site = declared_site(site_id)
    fraction = _finite(active_fraction, "/active_fraction", nonnegative=True)
    if fraction > 1.0:
        _wrong("E-NUM-001", "/active_fraction", "an active fraction in [0, 1]", fraction)
    scale = _finite(observation_scale, "/observation_scale", positive=True)
    return scale * fraction


def response_scale(site_id: str, *, observation_scale: float = 1.0) -> float:
    """Return the declared response scale ``beta_s/c`` of one site.

    ``c`` is a declared gauge representation, not a fitted parameter: the
    transformed gain ``beta_s/c`` belongs to the equivalent gauge and is not
    required to lie inside the declared fit box of the canonical gauge.
    """

    site = declared_site(site_id)
    scale = _finite(observation_scale, "/observation_scale", positive=True)
    return site.beta_truth / scale


def gauge_equivalent_beta(site_id: str, beta: float, scale: float) -> float:
    """Return ``beta/scale``, the gain equivalent to scaling the latent state by ``scale``.

    The pair ``(z, beta) -> (scale*z, beta/scale)`` leaves every relative
    prediction unchanged; this is the declared gauge equivalence and never a
    physical calibration.
    """

    declared_site(site_id)
    value = _finite(beta, "/beta", positive=True)
    factor = _finite(scale, "/scale", positive=True)
    return value / factor


def _resolved_state_mapping(states: Any) -> Mapping[str, float]:
    if isinstance(states, Mapping):
        if set(states) != set(STATE_IDS):
            _wrong("E-SCHEMA-001", "/states", f"exactly the declared pools {list(STATE_IDS)}", sorted(states))
        return MappingProxyType({state: _finite(states[state], "/states/" + state) for state in STATE_IDS})
    array = _resolved_states(states)
    return MappingProxyType(dict(zip(STATE_IDS, (float(value) for value in array))))


def observation_median(
    site_id: str,
    states: Any,
    *,
    baseline_states: Any | None = None,
    observation_scale: float = 1.0,
) -> float:
    """Return the declared latent relative median ``beta*(h(z)-h(z0))``.

    ``states`` may be a mapping keyed by the declared pool ids or the ordered
    state sequence.  ``baseline_states`` defaults to the declared zero untreated
    origin, so ``z(0) = 0`` fixes the relative response origin to zero.  No
    absolute intensity, concentration or occupancy is implied.
    """

    site = declared_site(site_id)
    current = _resolved_state_mapping(states)
    baseline = (
        INITIAL_STATES if baseline_states is None else _resolved_state_mapping(baseline_states)
    )
    scale = _finite(observation_scale, "/observation_scale", positive=True)
    gain = response_scale(site_id, observation_scale=scale)
    delta = observation_operator(site.site_id, current[site.state_id], observation_scale=scale) - (
        observation_operator(site.site_id, baseline[site.state_id], observation_scale=scale)
    )
    return gain * delta


def predicted_panel(
    structure_id: str,
    parameters: ParameterSet | None = None,
    *,
    times_min: Sequence[float] | None = None,
    panel_id: str = "full",
    observation_scale: float = 1.0,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
) -> np.ndarray:
    """Return the declared relative median panel ``(n_times, n_panel_sites)``.

    The panel maps every declared site to its latent pool through the registered
    observation operator; the untreated origin is fixed to zero by the declared
    initial state.  ``observation_scale`` applies the declared gauge
    transformation ``z -> c*z, beta -> beta/c`` and leaves predictions unchanged.
    """

    structure = structure_mechanism(structure_id)
    if panel_id not in PANEL_SITE_IDS:
        _wrong("E-REF-001", "/panel_id", f"one of {list(PANEL_IDS)}", panel_id)
    grid = SAMPLE_TIMES_MIN if times_min is None else tuple(times_min)
    trajectories = simulate_states(
        structure.structure_id, parameters, grid, dose_ng_ml=dose_ng_ml,
    )
    sites = PANEL_SITE_IDS[panel_id]
    rows = np.zeros((len(trajectories), len(sites)), dtype=float)
    for time_index, state_row in enumerate(trajectories):
        state_mapping = dict(zip(STATE_IDS, (float(value) for value in state_row)))
        for site_index, site_id in enumerate(sites):
            rows[time_index, site_index] = observation_median(
                site_id, state_mapping, observation_scale=observation_scale,
            )
    return rows


def control_predicted_panel(
    control_id: str,
    *,
    times_min: Sequence[float] | None = None,
    panel_id: str = "full",
    observation_scale: float = 1.0,
    dose_ng_ml: float = EGF_DOSE_NG_ML,
) -> np.ndarray:
    """Return the relative median panel of one declared synthetic control."""

    control = declared_control(control_id)
    if panel_id not in PANEL_SITE_IDS:
        _wrong("E-REF-001", "/panel_id", f"one of {list(PANEL_IDS)}", panel_id)
    grid = SAMPLE_TIMES_MIN if times_min is None else tuple(times_min)
    trajectories = simulate_control_states(control.control_id, grid, dose_ng_ml=dose_ng_ml)
    sites = PANEL_SITE_IDS[panel_id]
    rows = np.zeros((len(trajectories), len(sites)), dtype=float)
    for time_index, state_row in enumerate(trajectories):
        state_mapping = dict(zip(STATE_IDS, (float(value) for value in state_row)))
        for site_index, site_id in enumerate(sites):
            rows[time_index, site_index] = observation_median(
                site_id, state_mapping, observation_scale=observation_scale,
            )
    return rows


# ---------------------------------------------------------------------------
# Declared relative log2 normal likelihood with censoring and missingness


@dataclass(frozen=True)
class RelativeLogProb(FrozenSpec):
    """Per-row conditional log densities of the declared relative observation model.

    Missing rows contribute no factor and are excluded (never imputed).  A
    left-censored row contributes its left-tail probability at the declared
    quantitation floor, a right-censored (saturated) row its right-tail
    probability at the declared saturation bound and an exact row the declared
    normal log density on the log2 ratio scale.
    """

    total: float
    values: tuple[float, ...]
    included_indices: tuple[int, ...]
    n_included: int
    n_observed: int
    n_left_censored: int
    n_right_censored: int
    n_missing: int
    sigma: float
    lower_limit: float
    upper_limit: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(float(value) for value in self.values))
        object.__setattr__(
            self, "included_indices", tuple(int(index) for index in self.included_indices),
        )
        for name in ("n_included", "n_observed", "n_left_censored", "n_right_censored", "n_missing"):
            object.__setattr__(self, name, _integer(getattr(self, name), "/" + name))
        if len(self.values) != self.n_included or len(self.included_indices) != self.n_included:
            _wrong("E-SCHEMA-001", "/values", "one contribution per included row", len(self.values))
        if self.n_included != self.n_observed + self.n_left_censored + self.n_right_censored:
            _wrong(
                "E-SCHEMA-001", "/n_included",
                "the number of observed plus censored rows", self.n_included,
            )
        object.__setattr__(self, "sigma", _finite(self.sigma, "/sigma", positive=True))
        object.__setattr__(self, "lower_limit", _finite(self.lower_limit, "/lower_limit"))
        object.__setattr__(self, "upper_limit", _finite(self.upper_limit, "/upper_limit", positive=True))
        if not self.lower_limit < self.upper_limit:
            _wrong("E-NUM-001", "/lower_limit", "a quantitation floor below the saturation bound", None)
        if any(math.isnan(value) or value == math.inf for value in self.values):
            _wrong("E-NUM-001", "/values", "finite log densities", None)
        expected = math.fsum(self.values)
        if not math.isclose(self.total, expected, rel_tol=1e-9, abs_tol=1e-9):
            _wrong("E-NUM-001", "/total", "the sum of the included contributions", (self.total, expected))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)


def _mask(value: Any, shape: tuple[int, ...], path: str) -> np.ndarray:
    if value is None:
        return np.zeros(shape, dtype=bool)
    array = np.asarray(value, dtype=bool)
    if array.shape != shape:
        _wrong("E-SCHEMA-001", path, "a boolean mask with the readout shape", array.shape)
    return array


def relative_log_prob(
    median_log2: Any,
    observed_log2: Any,
    *,
    sigma: float = OBSERVATION_SIGMA,
    lower_limit: float = LOWER_CENSOR_LIMIT,
    upper_limit: float = UPPER_SATURATION_LIMIT,
    left_censored: Any = None,
    right_censored: Any = None,
    missing: Any = None,
) -> RelativeLogProb:
    """Log likelihood of the declared relative observation model.

    Parameters
    ----------
    median_log2
        Declared latent median relative response per row.
    observed_log2
        Reported log2 fold changes.  A left-censored row is reported at the
        quantitation floor, a right-censored row at the saturation bound and a
        missing row may carry any placeholder (it is excluded).
    sigma, lower_limit, upper_limit
        Declared normal error on the log2 ratio scale and the declared
        left-censor floor / right-censor saturation bound.
    left_censored, right_censored, missing
        Pairwise disjoint boolean masks with the readout shape.
    """

    median = np.asarray(median_log2, dtype=float)
    observed = np.asarray(observed_log2, dtype=float) if observed_log2 is not None else None
    if median.ndim != 1:
        _wrong("E-OBS-001", "/median_log2", "a one-dimensional readout array", median.shape)
    shape = median.shape
    if observed is None or observed.shape != shape:
        _wrong(
            "E-OBS-001", "/observed_log2", "arrays of equal length",
            (shape, None if observed is None else observed.shape),
        )
    noise = _finite(sigma, "/sigma", positive=True)
    lower = _finite(lower_limit, "/lower_limit")
    upper = _finite(upper_limit, "/upper_limit", positive=True)
    if upper <= lower:
        _wrong("E-NUM-001", "/upper_limit", "a saturation bound above the quantitation floor", upper)
    is_left = _mask(left_censored, shape, "/left_censored")
    is_right = _mask(right_censored, shape, "/right_censored")
    is_missing = _mask(missing, shape, "/missing")
    if np.any(is_left & is_right) or np.any(is_left & is_missing) or np.any(is_right & is_missing):
        _wrong(
            "E-OBS-001", "/left_censored",
            "pairwise disjoint left-censored, right-censored and missing masks", None,
        )
    if np.any(~np.isfinite(median)):
        _wrong("E-NUM-001", "/median_log2", "finite latent medians", None)
    reported = ~is_missing
    if np.any(reported & ~np.isfinite(observed)):
        _wrong("E-NUM-001", "/observed_log2", "finite reported responses", None)
    exact = reported & ~is_left & ~is_right
    if np.any(exact & ((observed <= lower) | (observed >= upper))):
        _wrong(
            "E-OBS-001", "/observed_log2",
            "exact (neither censored nor missing) responses strictly between the declared limits",
            None,
            remedy="A response at or outside a declared limit must be marked censored.",
        )
    if np.any(is_left):
        if not np.all(np.isclose(observed[is_left], lower, rtol=0.0, atol=1e-12)):
            _wrong(
                "E-OBS-001", "/observed_log2",
                f"left-censored responses recorded exactly at the quantitation floor {lower}", None,
            )
    if np.any(is_right):
        if not np.all(np.isclose(observed[is_right], upper, rtol=0.0, atol=1e-12)):
            _wrong(
                "E-OBS-001", "/observed_log2",
                f"right-censored responses recorded exactly at the saturation bound {upper}", None,
            )
    row_values = np.zeros(shape, dtype=float)
    included = np.flatnonzero(reported)
    if exact.any():
        residuals = (observed[exact] - median[exact]) / noise
        row_values[exact] = -0.5 * residuals * residuals - math.log(noise) - 0.5 * math.log(2.0 * math.pi)
    if is_left.any():
        row_values[is_left] = log_ndtr((lower - median[is_left]) / noise)
    if is_right.any():
        row_values[is_right] = log_ndtr((median[is_right] - upper) / noise)
    contributions = tuple(float(row_values[index]) for index in included)
    total = float(math.fsum(contributions))
    return RelativeLogProb(
        total=total,
        values=contributions,
        included_indices=tuple(int(index) for index in included),
        n_included=int(included.size),
        n_observed=int(np.count_nonzero(exact)),
        n_left_censored=int(np.count_nonzero(is_left)),
        n_right_censored=int(np.count_nonzero(is_right)),
        n_missing=int(np.count_nonzero(is_missing)),
        sigma=noise,
        lower_limit=lower,
        upper_limit=upper,
    )


def relative_tail_probability(median_log2: float, limit: float, sigma: float, *, left: bool) -> float:
    """Return the declared censored-row probability of one row (test helper)."""

    median = _finite(median_log2, "/median_log2")
    bound = _finite(limit, "/limit")
    noise = _finite(sigma, "/sigma", positive=True)
    if left:
        return float(ndtr((bound - median) / noise))
    return float(ndtr((median - bound) / noise))


# ---------------------------------------------------------------------------
# Frozen validation edge table and the hidden-edge training view


#: Every declared validation edge id (E01-E09).
EDGE_IDS: tuple[str, ...] = tuple(f"E{index:02d}" for index in range(1, 10))

#: The main hidden positive edge of the retrospective benchmark.
HIDDEN_EDGE_ID = "E05"

#: Edges kept as the public hardcoded replay skeleton (not data recovery).
SKELETON_EDGE_IDS: tuple[str, ...] = ("E01", "E02", "E03", "E04")

#: Competing branches entering the hidden task with equal weight.
COMPETITOR_EDGE_IDS: tuple[str, ...] = ("E06", "E07")

#: Independently adjudicated positive edges (E09 loop closure is unverified).
KNOWN_POSITIVE_EDGE_IDS: tuple[str, ...] = ("E08", "E09")

#: Declared scoring roles of the validation edge table.
EDGE_SCORING_ROLES: tuple[str, ...] = (
    "skeleton_replay", "hidden_positive", "competitor", "known_positive", "known_positive_conditional",
)

#: Declared visibility of an edge (``hidden`` means masked from the training view).
EDGE_VISIBILITY: tuple[str, ...] = ("public", "hidden")

#: Declared direction/directness vocabulary of one directed record.
EDGE_DIRECTNESS: tuple[str, ...] = ("direct", "effective", "projection", "composite")

#: Declared mapping-fold vocabulary of one directed record.
EDGE_MAPPING_FOLDS: tuple[str, ...] = (
    "single", "split_recruitment", "split_exchange", "dual_semantics",
    "effective_projection", "composite_target",
)

#: Columns of the frozen validation edge table (one row per directed record).
EDGE_TABLE_COLUMNS: tuple[str, ...] = (
    "edge_id", "record_id", "source_entity", "target_entity", "direction", "sign",
    "effector_state", "compartment", "reactome_id", "pmids", "species", "evidence_context",
    "direct_effective", "mapping_fold", "scoring_role", "visibility", "stage_j_correspondence",
)

#: The Reactome release is a human decision (design §7) and is not locked here.
REACTOME_RELEASE = "unlocked_pending_reviewer_lock"
REACTOME_RELEASE_LOCKED = False
SPECIES = "Homo sapiens"


@dataclass(frozen=True)
class EdgeRecord(FrozenSpec):
    """One directed record of the frozen validation edge table.

    A directed record carries the source and target entity states, the declared
    ``+``/``-`` sign, the Reactome identifier, the PMID context, the species and
    compartment, the direct/effective semantics and the mapping fold that relates
    the molecular claim to the effective-pool edge.  Composite co-occurrence is
    never promoted to a directed edge by this record.
    """

    edge_id: str
    record_id: str
    source_entity: str
    target_entity: str
    direction: str
    sign: str
    effector_state: str
    compartment: str
    reactome_id: str
    pmids: tuple[str, ...]
    species: str
    evidence_context: str
    direct_effective: str
    mapping_fold: str
    scoring_role: str
    visibility: str
    stage_j_correspondence: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "edge_id", _enum(self.edge_id, "/edge_id", EDGE_IDS))
        record_id = _text(self.record_id, "/record_id", nonempty=True)
        if not record_id.startswith(self.edge_id + "."):
            _wrong("E-REF-001", "/record_id", f"a record id prefixed by {self.edge_id!r}", record_id)
        object.__setattr__(self, "record_id", record_id)
        for name in ("source_entity", "target_entity", "effector_state", "compartment", "evidence_context"):
            object.__setattr__(self, name, _text(getattr(self, name), "/" + name, nonempty=True))
        object.__setattr__(self, "direction", _enum(self.direction, "/direction", ("source_to_target",)))
        object.__setattr__(self, "sign", _enum(self.sign, "/sign", ("+", "-")))
        reactome = _text(self.reactome_id, "/reactome_id", nonempty=True)
        if re.fullmatch(r"R-HSA-[0-9]{5,7}", reactome) is None:
            _wrong("E-REF-001", "/reactome_id", "a Reactome human pathway identifier R-HSA-N", reactome)
        object.__setattr__(self, "reactome_id", reactome)
        pmids = tuple(_text(item, "/pmids", nonempty=True) for item in _sequence(self.pmids, "/pmids"))
        for pmid in pmids:
            if re.fullmatch(r"[0-9]{6,9}", pmid) is None:
                _wrong("E-REF-001", "/pmids", "numeric PubMed identifiers", pmid)
        object.__setattr__(self, "pmids", pmids)
        object.__setattr__(self, "species", _enum(self.species, "/species", (SPECIES,)))
        object.__setattr__(self, "direct_effective", _enum(self.direct_effective, "/direct_effective", EDGE_DIRECTNESS))
        object.__setattr__(self, "mapping_fold", _enum(self.mapping_fold, "/mapping_fold", EDGE_MAPPING_FOLDS))
        object.__setattr__(self, "scoring_role", _enum(self.scoring_role, "/scoring_role", EDGE_SCORING_ROLES))
        object.__setattr__(self, "visibility", _enum(self.visibility, "/visibility", EDGE_VISIBILITY))
        object.__setattr__(
            self, "stage_j_correspondence", _text(self.stage_j_correspondence, "/stage_j_correspondence", nonempty=True),
        )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_row(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                "edge_id": self.edge_id,
                "record_id": self.record_id,
                "source_entity": self.source_entity,
                "target_entity": self.target_entity,
                "direction": self.direction,
                "sign": self.sign,
                "effector_state": self.effector_state,
                "compartment": self.compartment,
                "reactome_id": self.reactome_id,
                "pmids": ";".join(self.pmids),
                "species": self.species,
                "evidence_context": self.evidence_context,
                "direct_effective": self.direct_effective,
                "mapping_fold": self.mapping_fold,
                "scoring_role": self.scoring_role,
                "visibility": self.visibility,
                "stage_j_correspondence": self.stage_j_correspondence,
            }
        )


@dataclass(frozen=True)
class ValidationEdge(FrozenSpec):
    """One frozen validation edge aggregate with its directed records."""

    edge_id: str
    records: tuple[EdgeRecord, ...]
    pmids: tuple[str, ...]
    reactome_ids: tuple[str, ...]
    scoring_role: str
    visibility: str
    evidence_context: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "edge_id", _enum(self.edge_id, "/edge_id", EDGE_IDS))
        records = tuple(self.records)
        if not records or any(not isinstance(record, EdgeRecord) for record in records):
            _wrong("E-SCHEMA-001", "/records", "EdgeRecord records", records)
        if any(record.edge_id != self.edge_id for record in records):
            _wrong("E-SCHEMA-001", "/records", "records of this edge id", self.edge_id)
        record_ids = tuple(record.record_id for record in records)
        if len(set(record_ids)) != len(record_ids):
            _wrong("E-SCHEMA-001", "/records", "unique record ids", record_ids)
        object.__setattr__(self, "records", records)
        object.__setattr__(
            self, "pmids", tuple(sorted({pmid for record in records for pmid in record.pmids})),
        )
        object.__setattr__(
            self, "reactome_ids", tuple(sorted({record.reactome_id for record in records})),
        )
        object.__setattr__(self, "scoring_role", _enum(self.scoring_role, "/scoring_role", EDGE_SCORING_ROLES))
        object.__setattr__(self, "visibility", _enum(self.visibility, "/visibility", EDGE_VISIBILITY))
        roles = {record.scoring_role for record in records}
        visibilities = {record.visibility for record in records}
        if roles != {self.scoring_role}:
            _wrong("E-SCHEMA-001", "/records", "records sharing the edge scoring role", sorted(roles))
        if visibilities != {self.visibility}:
            _wrong("E-SCHEMA-001", "/records", "records sharing the edge visibility", sorted(visibilities))
        if self.visibility == "hidden" and self.edge_id != HIDDEN_EDGE_ID:
            _wrong("E-REF-001", "/visibility", f"a public edge (only {HIDDEN_EDGE_ID} is hidden)", self.edge_id)
        object.__setattr__(self, "evidence_context", _text(self.evidence_context, "/evidence_context", nonempty=True))
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def signs(self) -> tuple[str, ...]:
        return tuple(record.sign for record in self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "records": [record.to_row() for record in self.records],
            "pmids": list(self.pmids),
            "reactome_ids": list(self.reactome_ids),
            "scoring_role": self.scoring_role,
            "visibility": self.visibility,
            "evidence_context": self.evidence_context,
            "description": self.description,
            "reactome_release": REACTOME_RELEASE,
            "reactome_release_locked": REACTOME_RELEASE_LOCKED,
        }


def _record(
    edge_id: str,
    suffix: str,
    source: str,
    target: str,
    sign: str,
    effector: str,
    compartment: str,
    reactome: str,
    pmids: tuple[str, ...],
    evidence: str,
    direct: str,
    fold: str,
    role: str,
    visibility: str,
    correspondence: str,
) -> EdgeRecord:
    return EdgeRecord(
        edge_id=edge_id,
        record_id=f"{edge_id}.{suffix}",
        source_entity=source,
        target_entity=target,
        direction="source_to_target",
        sign=sign,
        effector_state=effector,
        compartment=compartment,
        reactome_id=reactome,
        pmids=pmids,
        species=SPECIES,
        evidence_context=evidence,
        direct_effective=direct,
        mapping_fold=fold,
        scoring_role=role,
        visibility=visibility,
        stage_j_correspondence=correspondence,
    )


def _validation_edges() -> tuple[ValidationEdge, ...]:
    receptor_correspondence = "Stage J J-M0 receptor state r (EGFR/RAS proximal chain, SHC/GRB2:SOS latent)"
    cascade_correspondence = "Stage J J-M0 states A/B/C (RAF/MEK/ERK effective cascade)"
    return (
        ValidationEdge(
            edge_id="E01",
            records=(
                _record(
                    "E01", "a", "pEGFR (activated receptor)", "GRB2:SOS proximal complex", "+",
                    "receptor pY docking site (EGFR Y1110/Y1172)", "plasma membrane",
                    "R-HSA-179812", (), "Receptor pY creates the GRB2:SOS recruitment site; the "
                    "record is split from the SOS exchange step.",
                    "direct", "split_recruitment", "skeleton_replay", "public", receptor_correspondence,
                ),
                _record(
                    "E01", "b", "GRB2:SOS proximal complex", "RAS-GTP", "+",
                    "SOS guanine-nucleotide exchange activity", "plasma membrane",
                    "R-HSA-177938", (), "GRB2:SOS catalyses RAS-GTP loading; E01 is stored as two "
                    "directed records, one per declared step.",
                    "direct", "split_exchange", "skeleton_replay", "public", receptor_correspondence,
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="skeleton_replay",
            visibility="public",
            evidence_context="Receptor-proximal skeleton; hardcoded replay consistency only, never data recovery.",
            description="pEGFR -> GRB2:SOS -> RAS-GTP receptor skeleton, split into recruitment and exchange.",
        ),
        ValidationEdge(
            edge_id="E02",
            records=(
                _record(
                    "E02", "a", "RAS-GTP", "RAF", "+", "RAS-GTP binding and RAF recruitment",
                    "cytosol / plasma membrane", "R-HSA-5673001", (),
                    "RAS-GTP recruits and activates RAF; directed from the RAS effector to the RAF kinase.",
                    "direct", "single", "skeleton_replay", "public", cascade_correspondence,
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="skeleton_replay",
            visibility="public",
            evidence_context="MAPK cascade skeleton; hardcoded replay consistency only.",
            description="RAS-GTP -> RAF positive skeleton edge.",
        ),
        ValidationEdge(
            edge_id="E03",
            records=(
                _record(
                    "E03", "a", "RAF", "MEK", "+", "RAF kinase activity", "cytosol",
                    "R-HSA-5673001", (),
                    "RAF phosphorylates and activates MEK; directed from the enzyme to its substrate.",
                    "direct", "single", "skeleton_replay", "public", cascade_correspondence,
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="skeleton_replay",
            visibility="public",
            evidence_context="MAPK cascade skeleton; hardcoded replay consistency only.",
            description="RAF -> MEK positive skeleton edge.",
        ),
        ValidationEdge(
            edge_id="E04",
            records=(
                _record(
                    "E04", "a", "MEK", "ERK", "+", "MEK kinase activity", "cytosol",
                    "R-HSA-5673001", (),
                    "MEK phosphorylates and activates ERK; directed from the enzyme to its substrate.",
                    "direct", "single", "skeleton_replay", "public", cascade_correspondence,
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="skeleton_replay",
            visibility="public",
            evidence_context="MAPK cascade skeleton; hardcoded replay consistency only.",
            description="MEK -> ERK positive skeleton edge.",
        ),
        ValidationEdge(
            edge_id=HIDDEN_EDGE_ID,
            records=(
                _record(
                    "E05", "a", "activated ERK (MAPK1/MAPK3)", "RAF1", "-",
                    "ERK catalytic phosphorylation of RAF1", "cytosol",
                    "R-HSA-5675194", ("15664191",),
                    "ERK phosphorylates RAF1 and dampens its activity; the molecular claim is kept "
                    "separate from its effective-pool projection.",
                    "direct", "single", "hidden_positive", "hidden",
                    "Stage J J-M1 analogue (ERK -| effective RAF) without the MCF-10A-specific parameterization",
                ),
                _record(
                    "E05", "b", "ERK", "effective RAF pool", "-", "effective RAF activity", "cytosol",
                    "R-HSA-5675194", ("15664191",),
                    "Effective projection of the ERK -| RAF1 molecular edge onto the RAF effective "
                    "pool; RAF and RAS-GTP are latent, the projection is not a molecular measurement.",
                    "projection", "effective_projection", "hidden_positive", "hidden",
                    "Stage J J-M1 negative feedback onto effective RAF",
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="hidden_positive",
            visibility="hidden",
            evidence_context="Main hidden positive edge of the retrospective benchmark; truth is loaded only "
            "after the candidate/evidence digest lock.",
            description="Activated ERK -| RAF1, projected onto the effective RAF pool (hidden E05).",
        ),
        ValidationEdge(
            edge_id="E06",
            records=(
                _record(
                    "E06", "a", "ERK", "SOS1-regulated proximal recruitment", "-",
                    "ERK phosphorylation of SOS1", "plasma membrane / cytosol",
                    "R-HSA-5674499", ("8816480", "8626525"),
                    "ERK phosphorylation of SOS1 is a competing proximal feedback branch; the EGF "
                    "complex-dissociation target may differ between contexts.",
                    "direct", "single", "competitor", "public",
                    "Stage J analogue: ERK negative feedback on the SOS recruitment step",
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="competitor",
            visibility="public",
            evidence_context="Competing proximal branch entering the hidden task with equal weight.",
            description="ERK -| SOS1-regulated proximal recruitment (competitor of E05).",
        ),
        ValidationEdge(
            edge_id="E07",
            records=(
                _record(
                    "E07", "a", "CBL", "EGFR", "+", "CBL-mediated EGFR ubiquitination",
                    "plasma membrane / endosome", "R-HSA-182971", ("10635327",),
                    "CBL is a ubiquitin ligase for activated EGFR; the positive ubiquitination record "
                    "is kept separate from its effective negative consequence.",
                    "direct", "dual_semantics", "competitor", "public",
                    "Stage J analogue: receptor-attenuation candidate (J-M2 style)",
                ),
                _record(
                    "E07", "b", "CBL", "EGFR effective activity", "-", "effective receptor attenuation",
                    "plasma membrane / endosome", "R-HSA-182971", ("10635327",),
                    "Effective attenuation of receptor activity by CBL; endocytosis, recycling and "
                    "degradation are separate events and pY cannot quantify degradation.",
                    "effective", "dual_semantics", "competitor", "public",
                    "Stage J analogue: CBL-mediated receptor attenuation candidate",
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="competitor",
            visibility="public",
            evidence_context="Dual-semantics CBL branch: ubiquitination is positive, effective receptor attenuation negative.",
            description="CBL -> EGFR ubiquitination (+) with the effective CBL -| EGFR attenuation stated separately.",
        ),
        ValidationEdge(
            edge_id="E08",
            records=(
                _record(
                    "E08", "a", "pGAB1", "SHP2", "+", "GAB1 phospho-docking of SHP2",
                    "plasma membrane", "R-HSA-180292", ("11323411",),
                    "GAB1 docking and SHP2 activation under EGF; the docking record is kept separate "
                    "from the downstream effective action.",
                    "direct", "single", "known_positive", "public",
                    "Stage J analogue: GAB1/SHP2 positive amplification candidate K-M5",
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="known_positive",
            visibility="public",
            evidence_context="Independently adjudicated positive docking edge; loop closure is not verified by this table.",
            description="pGAB1 -> SHP2 positive docking edge.",
        ),
        ValidationEdge(
            edge_id="E09",
            records=(
                _record(
                    "E09", "a", "SHP2", "RAS/MAPK cascade", "+", "effective SHP2 upstream action under EGF",
                    "cytosol", "R-HSA-180292", ("11134009",),
                    "SHP2 has an effective positive upstream role on RAS/MAPK under EGF; the closed "
                    "GAB1/SHP2 positive loop is not verified by this table.",
                    "effective", "composite_target", "known_positive_conditional", "public",
                    "Stage J analogue: K-M5/K-M6 positive amplification and loop",
                ),
            ),
            pmids=(),
            reactome_ids=(),
            scoring_role="known_positive_conditional",
            visibility="public",
            evidence_context="Effective upstream action, conditional on EGF context; closed-loop status unadjudicated.",
            description="SHP2 -> RAS/MAPK effective positive upstream action (loop closure unverified).",
        ),
    )


#: Frozen validation edges in canonical order.
VALIDATION_EDGES: tuple[ValidationEdge, ...] = _validation_edges()

#: Frozen validation edges keyed by edge id.
VALIDATION_EDGE_MAP: Mapping[str, ValidationEdge] = MappingProxyType(
    {edge.edge_id: edge for edge in VALIDATION_EDGES}
)


def validation_edges() -> tuple[ValidationEdge, ...]:
    """Return the frozen validation edges in canonical order."""

    return VALIDATION_EDGES


def validation_edge(edge_id: str) -> ValidationEdge:
    """Return one frozen validation edge."""

    if isinstance(edge_id, str) and edge_id in VALIDATION_EDGE_MAP:
        return VALIDATION_EDGE_MAP[edge_id]
    _wrong("E-REF-001", "/edge_id", f"one of {list(EDGE_IDS)}", edge_id)


def edge_table_rows() -> tuple[EdgeRecord, ...]:
    """Return every directed record of the frozen edge table in canonical order."""

    return tuple(record for edge in VALIDATION_EDGES for record in edge.records)


def edge_table_tsv() -> str:
    """Return the frozen validation edge table as deterministic TSV text."""

    lines = ["\t".join(EDGE_TABLE_COLUMNS)]
    for record in edge_table_rows():
        row = record.to_row()
        lines.append("\t".join(row[column] for column in EDGE_TABLE_COLUMNS))
    return "\n".join(lines) + "\n"


def _split_pmids(token: str, path: str) -> tuple[str, ...]:
    if token == "":
        return ()
    return tuple(part.strip() for part in token.split(";") if part.strip())


def parse_edge_table_tsv(text: str | bytes) -> tuple[EdgeRecord, ...]:
    """Parse and strictly validate the frozen validation edge table.

    Every header column, every directed record and every declared entity,
    direction, sign, source mapping and scoring role is validated; the parsed
    records must equal the declared frozen table exactly.
    """

    raw = text.decode("utf-8") if isinstance(text, bytes) else text
    if "\r" in raw:
        _wrong("E-SCHEMA-001", "/edge_table", "UTF-8 LF line endings", "a carriage return")
    lines = raw.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        _wrong("E-SCHEMA-001", "/edge_table", "a header line", "an empty table")
    header = tuple(lines[0].split("\t"))
    if header != EDGE_TABLE_COLUMNS:
        _wrong(
            "E-SCHEMA-001", "/edge_table/header",
            list(EDGE_TABLE_COLUMNS), list(header),
        )
    records: list[EdgeRecord] = []
    for line_index, line in enumerate(lines[1:], start=1):
        fields = line.split("\t")
        if len(fields) != len(EDGE_TABLE_COLUMNS):
            _wrong(
                "E-SCHEMA-001", f"/edge_table/row/{line_index}",
                f"{len(EDGE_TABLE_COLUMNS)} tab-separated fields", len(fields),
            )
        row = dict(zip(EDGE_TABLE_COLUMNS, fields))
        records.append(
            EdgeRecord(
                edge_id=row["edge_id"],
                record_id=row["record_id"],
                source_entity=row["source_entity"],
                target_entity=row["target_entity"],
                direction=row["direction"],
                sign=row["sign"],
                effector_state=row["effector_state"],
                compartment=row["compartment"],
                reactome_id=row["reactome_id"],
                pmids=_split_pmids(row["pmids"], f"/edge_table/row/{line_index}/pmids"),
                species=row["species"],
                evidence_context=row["evidence_context"],
                direct_effective=row["direct_effective"],
                mapping_fold=row["mapping_fold"],
                scoring_role=row["scoring_role"],
                visibility=row["visibility"],
                stage_j_correspondence=row["stage_j_correspondence"],
            )
        )
    declared = edge_table_rows()
    if tuple(records) != declared:
        _wrong(
            "E-SERIAL-001", "/edge_table", "the frozen declared directed records",
            {"declared": len(declared), "parsed": len(records)},
            remedy="Regenerate the fixture; never edit the frozen edge table in place.",
        )
    return tuple(records)


#: Every field of the hidden edge that the training view must mask.
TRAINING_VIEW_MASKED_FIELDS: tuple[str, ...] = (
    "record_ids", "direction", "sign", "source_entity", "target_entity", "effector_state",
    "reactome_ids", "pmids", "evidence_context", "prior_preference", "initialization_hint",
    "stage_j_correspondence",
)


def public_edges() -> tuple[ValidationEdge, ...]:
    """Return the public edges visible to the training view."""

    return tuple(edge for edge in VALIDATION_EDGES if edge.visibility == "public")


def hidden_edge() -> ValidationEdge:
    """Return the hidden positive edge aggregate (evaluation truth)."""

    return validation_edge(HIDDEN_EDGE_ID)


@dataclass(frozen=True)
class TrainingView(FrozenSpec):
    """The masked training view of the retrospective benchmark.

    The training view keeps the public skeleton (E01-E04), the competing edges
    (E06-E09) with equal weight, the whole candidate list and the training
    observations.  It masks the E05 positive label and every synonymous/derived
    projection, evidence link, prior preference and initialization hint.  The
    hidden truth is loadable only through :func:`load_hidden_truth` with a
    matching :class:`EvaluationLock`.
    """

    schema: str
    visible_edge_ids: tuple[str, ...]
    masked_edge_ids: tuple[str, ...]
    masked_fields: tuple[str, ...]
    visible_structure_ids: tuple[str, ...]
    structure_prior_weights: Mapping[str, float]
    initialization_hints: Mapping[str, Any]
    training_inputs: tuple[str, ...]
    hidden_truth_digest: str
    lock_required: bool

    def __post_init__(self) -> None:
        if self.schema != TRAINING_VIEW_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", TRAINING_VIEW_SCHEMA, self.schema)
        visible = tuple(_text(item, "/visible_edge_ids", nonempty=True) for item in _sequence(self.visible_edge_ids, "/visible_edge_ids"))
        expected_visible = tuple(edge.edge_id for edge in public_edges())
        if visible != expected_visible:
            _wrong("E-REF-001", "/visible_edge_ids", list(expected_visible), list(visible))
        masked = tuple(_text(item, "/masked_edge_ids", nonempty=True) for item in _sequence(self.masked_edge_ids, "/masked_edge_ids"))
        if masked != (HIDDEN_EDGE_ID,):
            _wrong("E-REF-001", "/masked_edge_ids", [HIDDEN_EDGE_ID], list(masked))
        if HIDDEN_EDGE_ID in visible:
            _wrong("E-REF-001", "/visible_edge_ids", "no hidden edge id", HIDDEN_EDGE_ID)
        fields = tuple(_text(item, "/masked_fields", nonempty=True) for item in _sequence(self.masked_fields, "/masked_fields"))
        missing_fields = [name for name in TRAINING_VIEW_MASKED_FIELDS if name not in fields]
        if missing_fields:
            _wrong("E-SCHEMA-001", "/masked_fields", "every declared masked field", missing_fields)
        object.__setattr__(self, "masked_fields", fields)
        structures = tuple(_text(item, "/visible_structure_ids", nonempty=True) for item in _sequence(self.visible_structure_ids, "/visible_structure_ids"))
        if structures != STRUCTURE_IDS:
            _wrong("E-REF-001", "/visible_structure_ids", list(STRUCTURE_IDS), list(structures))
        weights = _mapping(self.structure_prior_weights, "/structure_prior_weights")
        if set(weights) != set(STRUCTURE_IDS):
            _wrong("E-SCHEMA-001", "/structure_prior_weights", "one equal weight per fitted structure", sorted(weights))
        resolved_weights: dict[str, float] = {}
        for structure_id, value in weights.items():
            weight = _finite(value, "/structure_prior_weights/" + structure_id, positive=True)
            resolved_weights[structure_id] = weight
        if len(set(resolved_weights.values())) != 1:
            _wrong(
                "E-REF-001", "/structure_prior_weights",
                "an equal comparison budget across structures", resolved_weights,
            )
        if not math.isclose(math.fsum(resolved_weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
            _wrong("E-NUM-001", "/structure_prior_weights", "weights summing to one", math.fsum(resolved_weights.values()))
        object.__setattr__(self, "structure_prior_weights", MappingProxyType(resolved_weights))
        hints = _mapping(self.initialization_hints, "/initialization_hints")
        if hints:
            _wrong("E-REF-001", "/initialization_hints", "no prior/initialization hint", sorted(hints))
        object.__setattr__(self, "initialization_hints", MappingProxyType(dict(hints)))
        inputs = tuple(_text(item, "/training_inputs", nonempty=True) for item in _sequence(self.training_inputs, "/training_inputs"))
        object.__setattr__(self, "training_inputs", inputs)
        object.__setattr__(self, "hidden_truth_digest", _sha256(self.hidden_truth_digest, "/hidden_truth_digest"))
        if self.hidden_truth_digest != hidden_truth_digest():
            _wrong("E-SERIAL-001", "/hidden_truth_digest", "the frozen hidden-truth digest", self.hidden_truth_digest)
        object.__setattr__(self, "lock_required", _boolean(self.lock_required, "/lock_required"))
        if not self.lock_required:
            _wrong("E-REF-001", "/lock_required", "True (the hidden truth loads only after a lock)", False)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "visible_edge_ids": list(self.visible_edge_ids),
            "masked_edge_ids": list(self.masked_edge_ids),
            "masked_fields": list(self.masked_fields),
            "visible_structure_ids": list(self.visible_structure_ids),
            "structure_prior_weights": dict(self.structure_prior_weights),
            "initialization_hints": dict(self.initialization_hints),
            "training_inputs": list(self.training_inputs),
            "hidden_truth_digest": self.hidden_truth_digest,
            "lock_required": self.lock_required,
        }


def hidden_truth_payload() -> Mapping[str, Any]:
    """Return the frozen hidden-edge truth payload (evaluation side only)."""

    edge = hidden_edge()
    return MappingProxyType(
        {
            "schema": "cytoweave.stage_k.hidden_truth/v1",
            "edge": edge.to_dict(),
            "positive_edge_id": HIDDEN_EDGE_ID,
            "hidden_direction": "ERK -> effective RAF",
            "hidden_sign": "-",
            "hidden_source_entity": "activated ERK (MAPK1/MAPK3)",
            "hidden_target_entity": "effective RAF pool",
            "hidden_pool_edges": (("erk", "raf"),),
            "downstream_structure_ids": ("K-M2",),
            "synonymous_or_derived_projection_ids": ("E05.a", "E05.b"),
            "notes": (
                "Computational masking only: the hidden target is public in the design document, so "
                "the benchmark is a reproducible computational-blind evaluation, not a blind "
                "literature analysis."
            ),
        }
    )


def hidden_truth_digest() -> str:
    """Return the SHA-256 digest of the frozen hidden-edge truth payload."""

    return stable_digest(hidden_truth_payload())


def public_candidates_digest() -> str:
    """Return the digest of the public candidate/site/parameter declaration."""

    payload = {
        "parameters": [definition.to_dict() for definition in PARAMETER_DEFINITIONS],
        "structures": [MECHANISM_SPECS[structure_id].to_dict() for structure_id in STRUCTURE_IDS],
        "sites": [
            {
                "site_id": site.site_id,
                "gene_symbol": site.gene_symbol,
                "uniprot_accession": site.uniprot_accession,
                "residue": site.residue,
                "position": site.position,
                "state_id": site.state_id,
                "role": site.role,
                "beta_truth": site.beta_truth,
                "beta_lower": site.beta_lower,
                "beta_upper": site.beta_upper,
                "candidate_requirements": list(site.candidate_requirements),
            }
            for site in SITE_SPECS
        ],
        "gauges": [
            {
                "family_id": gauge.family_id,
                "reference_site_id": gauge.reference_site_id,
                "reference_gain": gauge.reference_gain,
                "latent_scale": gauge.latent_scale,
            }
            for gauge in GAUGES.values()
        ],
    }
    return stable_digest(payload)


def public_evidence_digest() -> str:
    """Return the digest of the public training-view evidence."""

    return stable_digest([edge.to_dict() for edge in public_edges()])


@dataclass(frozen=True)
class EvaluationLock(FrozenSpec):
    """A frozen candidate/evidence digest lock required to load the E05 truth."""

    schema: str = EVALUATION_LOCK_SCHEMA
    candidates_digest: str = ""
    evidence_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != EVALUATION_LOCK_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", EVALUATION_LOCK_SCHEMA, self.schema)
        object.__setattr__(self, "candidates_digest", _sha256(self.candidates_digest, "/candidates_digest"))
        object.__setattr__(self, "evidence_digest", _sha256(self.evidence_digest, "/evidence_digest"))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)


def evaluation_lock(
    *,
    candidates_digest: str | None = None,
    evidence_digest: str | None = None,
) -> EvaluationLock:
    """Build the evaluation-truth lock from the frozen candidate/evidence digests.

    The evaluator builds this lock only after candidate results and the evidence
    summary have been frozen; a mismatching lock is rejected by
    :func:`load_hidden_truth`.
    """

    return EvaluationLock(
        candidates_digest=public_candidates_digest() if candidates_digest is None else candidates_digest,
        evidence_digest=public_evidence_digest() if evidence_digest is None else evidence_digest,
    )


def load_hidden_truth(lock: EvaluationLock | None) -> Mapping[str, Any]:
    """Load the frozen E05 truth only after a matching evaluation lock.

    The training view contains no E05 label, direction, sign, evidence link,
    prior preference or initialization hint.  This function is the only declared
    path to the hidden truth and rejects a missing or mismatching lock, so the
    benchmark data path cannot silently leak the answer.
    """

    if not isinstance(lock, EvaluationLock):
        _wrong(
            "E-REF-001", "/lock",
            "an EvaluationLock built from the frozen candidate and evidence digests", type(lock).__name__,
            remedy="Candidate results and the evidence summary must be frozen before the E05 truth is loaded.",
        )
    expected_candidates = public_candidates_digest()
    if lock.candidates_digest != expected_candidates:
        _wrong(
            "E-SERIAL-001", "/lock/candidates_digest",
            "the frozen public candidate digest", lock.candidates_digest,
        )
    expected_evidence = public_evidence_digest()
    if lock.evidence_digest != expected_evidence:
        _wrong(
            "E-SERIAL-001", "/lock/evidence_digest",
            "the frozen public evidence digest", lock.evidence_digest,
        )
    return hidden_truth_payload()


def training_view() -> TrainingView:
    """Return the frozen masked training view of the hidden-edge benchmark."""

    structures = STRUCTURE_IDS
    weight = 1.0 / len(structures)
    return TrainingView(
        schema=TRAINING_VIEW_SCHEMA,
        visible_edge_ids=tuple(edge.edge_id for edge in public_edges()),
        masked_edge_ids=(HIDDEN_EDGE_ID,),
        masked_fields=TRAINING_VIEW_MASKED_FIELDS,
        visible_structure_ids=structures,
        structure_prior_weights={structure_id: weight for structure_id in structures},
        initialization_hints={},
        training_inputs=(
            "public_skeleton_edges",
            "public_competitor_edges",
            "candidate_structure_specs",
            "training_fold_relatives",
        ),
        hidden_truth_digest=hidden_truth_digest(),
        lock_required=True,
    )


# ---------------------------------------------------------------------------
# Declared synthetic benchmark: recoverable, absent, reversed, wrong-sign and
# observation-equivalent cases plus the N0/N1 negative controls


#: Declared synthetic benchmark identifiers.
BENCHMARK_IDS: tuple[str, ...] = (
    "BK-RECOVERABLE",
    "BK-NO-FEEDBACK",
    "BK-REVERSE-DIRECTION",
    "BK-WRONG-SIGN",
    "BK-EQUIVALENT-UNOBSERVED",
    "BK-EQUIVALENT-GAUGE",
)

#: Declared benchmark classes.
BENCHMARK_CLASSES: tuple[str, ...] = (
    "recoverable", "no_feedback", "reverse_direction", "wrong_sign",
    "observation_equivalent", "gauge_equivalent",
)

#: Declared expected verdicts of the K-4 scoring layer.
BENCHMARK_VERDICTS: tuple[str, ...] = ("RECOVERED", "ABSTAIN", "WRONG_DIRECTION", "WRONG_SIGN")

#: Declared equivalence kinds of the observation-equivalence controls.
EQUIVALENCE_KINDS: tuple[str, ...] = ("unobserved_target", "gauge")


@dataclass(frozen=True)
class BenchmarkSpec(FrozenSpec):
    """One declared synthetic benchmark panel.

    ``truth_kind`` selects a fitted structure or a declared control structure as
    the generating truth; the control structures are never candidates.
    ``expected_verdict`` is the pre-registered K-4 outcome and
    ``hidden_edge_testable`` states whether the hidden E05 edge is identifiable
    from the retained panel at all.  Seeds are fixed and recorded.
    """

    benchmark_id: str
    benchmark_class: str
    truth_kind: str
    truth_id: str
    panel_id: str
    seed: int
    observation_scale: float
    expected_verdict: str
    equivalence_kind: str | None
    hidden_edge_testable: bool
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark_id", _text(self.benchmark_id, "/benchmark_id", nonempty=True))
        object.__setattr__(
            self, "benchmark_class", _enum(self.benchmark_class, "/benchmark_class", BENCHMARK_CLASSES),
        )
        object.__setattr__(self, "truth_kind", _enum(self.truth_kind, "/truth_kind", ("structure", "control")))
        if self.truth_kind == "structure":
            object.__setattr__(self, "truth_id", _enum(self.truth_id, "/truth_id", STRUCTURE_IDS))
        else:
            object.__setattr__(self, "truth_id", _enum(self.truth_id, "/truth_id", CONTROL_IDS))
        object.__setattr__(self, "panel_id", _enum(self.panel_id, "/panel_id", PANEL_IDS))
        object.__setattr__(self, "seed", _integer(self.seed, "/seed", minimum=1))
        object.__setattr__(self, "observation_scale", _finite(self.observation_scale, "/observation_scale", positive=True))
        object.__setattr__(
            self, "expected_verdict", _enum(self.expected_verdict, "/expected_verdict", BENCHMARK_VERDICTS),
        )
        if self.equivalence_kind is None:
            pass
        else:
            object.__setattr__(
                self, "equivalence_kind", _enum(self.equivalence_kind, "/equivalence_kind", EQUIVALENCE_KINDS),
            )
        object.__setattr__(self, "hidden_edge_testable", _boolean(self.hidden_edge_testable, "/hidden_edge_testable"))
        object.__setattr__(self, "description", _text(self.description, "/description", nonempty=True))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_class": self.benchmark_class,
            "truth_kind": self.truth_kind,
            "truth_id": self.truth_id,
            "panel_id": self.panel_id,
            "seed": self.seed,
            "observation_scale": self.observation_scale,
            "expected_verdict": self.expected_verdict,
            "equivalence_kind": self.equivalence_kind,
            "hidden_edge_testable": self.hidden_edge_testable,
            "description": self.description,
        }


def _benchmark_specs() -> Mapping[str, BenchmarkSpec]:
    recoverable_seed = 51001
    return MappingProxyType(
        {
            "BK-RECOVERABLE": BenchmarkSpec(
                benchmark_id="BK-RECOVERABLE",
                benchmark_class="recoverable",
                truth_kind="structure",
                truth_id=RECOVERABLE_TRUTH_STRUCTURE,
                panel_id="full",
                seed=recoverable_seed,
                observation_scale=1.0,
                expected_verdict="RECOVERED",
                equivalence_kind=None,
                hidden_edge_testable=True,
                description=(
                    "Recoverable hidden feedback: the generating truth is K-M2 (ERK -| effective RAF) "
                    "on the full panel; the panel must distinguish it from the no-feedback parent."
                ),
            ),
            "BK-NO-FEEDBACK": BenchmarkSpec(
                benchmark_id="BK-NO-FEEDBACK",
                benchmark_class="no_feedback",
                truth_kind="structure",
                truth_id="K-M0",
                panel_id="full",
                seed=51002,
                observation_scale=1.0,
                expected_verdict="ABSTAIN",
                equivalence_kind=None,
                hidden_edge_testable=True,
                description=(
                    "No-feedback truth: K-M0 generates the panel on the full panel; the hidden edge is "
                    "testable but absent, so the declared outcome is no positive claim."
                ),
            ),
            "BK-REVERSE-DIRECTION": BenchmarkSpec(
                benchmark_id="BK-REVERSE-DIRECTION",
                benchmark_class="reverse_direction",
                truth_kind="control",
                truth_id="CTRL-REVERSE-DIRECTION",
                panel_id="full",
                seed=51003,
                observation_scale=1.0,
                expected_verdict="WRONG_DIRECTION",
                equivalence_kind=None,
                hidden_edge_testable=True,
                description=(
                    "Reverse-direction control: RAF positively drives ERK, the reverse of the hidden "
                    "E05 direction; a claim of E05 from this panel is a direction error, never a TP."
                ),
            ),
            "BK-WRONG-SIGN": BenchmarkSpec(
                benchmark_id="BK-WRONG-SIGN",
                benchmark_class="wrong_sign",
                truth_kind="control",
                truth_id="CTRL-WRONG-SIGN",
                panel_id="full",
                seed=51004,
                observation_scale=1.0,
                expected_verdict="WRONG_SIGN",
                equivalence_kind=None,
                hidden_edge_testable=True,
                description=(
                    "Wrong-sign control: ERK positively activates effective RAF, the same direction "
                    "as E05 with the opposite sign; a negative-sign claim is a sign error, never a TP."
                ),
            ),
            "BK-EQUIVALENT-UNOBSERVED": BenchmarkSpec(
                benchmark_id="BK-EQUIVALENT-UNOBSERVED",
                benchmark_class="observation_equivalent",
                truth_kind="structure",
                truth_id=RECOVERABLE_TRUTH_STRUCTURE,
                panel_id="proximal",
                seed=51005,
                observation_scale=1.0,
                expected_verdict="ABSTAIN",
                equivalence_kind="unobserved_target",
                hidden_edge_testable=False,
                description=(
                    "Observation-equivalent control: the terminal ERK sites are removed, so K-M2 and "
                    "K-M0 predict identical retention panels and E05 is NOT_TESTABLE (N1)."
                ),
            ),
            "BK-EQUIVALENT-GAUGE": BenchmarkSpec(
                benchmark_id="BK-EQUIVALENT-GAUGE",
                benchmark_class="gauge_equivalent",
                truth_kind="structure",
                truth_id=RECOVERABLE_TRUTH_STRUCTURE,
                panel_id="full",
                seed=recoverable_seed,
                observation_scale=2.0,
                expected_verdict="RECOVERED",
                equivalence_kind="gauge",
                hidden_edge_testable=True,
                description=(
                    "Gauge-equivalent representation of the recoverable panel with z -> 2*z and "
                    "beta -> beta/2; predictions are unchanged and the claim must report the gauge "
                    "equivalence class, not a physical calibration (N4-style control)."
                ),
            ),
        }
    )


#: Declared synthetic benchmarks keyed by benchmark id.
BENCHMARK_SPECS: Mapping[str, BenchmarkSpec] = _benchmark_specs()


def benchmark_spec(benchmark_id: str) -> BenchmarkSpec:
    """Return one declared synthetic benchmark specification."""

    if isinstance(benchmark_id, str) and benchmark_id in BENCHMARK_SPECS:
        return BENCHMARK_SPECS[benchmark_id]
    _wrong("E-REF-001", "/benchmark_id", f"one of {list(BENCHMARK_IDS)}", benchmark_id)


@dataclass(frozen=True)
class NegativeControlSpec(FrozenSpec):
    """One declared negative control of the Stage K-3 benchmark."""

    control_id: str
    derived_from: str
    construction: str
    expected: str
    checks: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "control_id", _enum(self.control_id, "/control_id", ("N0", "N1")))
        object.__setattr__(self, "derived_from", _enum(self.derived_from, "/derived_from", BENCHMARK_IDS))
        object.__setattr__(self, "construction", _text(self.construction, "/construction", nonempty=True))
        object.__setattr__(self, "expected", _text(self.expected, "/expected", nonempty=True))
        object.__setattr__(
            self, "checks",
            tuple(_text(item, "/checks", nonempty=True) for item in _sequence(self.checks, "/checks")),
        )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "derived_from": self.derived_from,
            "construction": self.construction,
            "expected": self.expected,
            "checks": list(self.checks),
        }


def _negative_controls() -> Mapping[str, NegativeControlSpec]:
    return MappingProxyType(
        {
            "N0": NegativeControlSpec(
                control_id="N0",
                derived_from="BK-RECOVERABLE",
                construction=(
                    "Merge the two ERK terminal member sites MAPK1 Y187 and MAPK3 Y204 into one "
                    "composite terminal observable and force the discrimination check."
                ),
                expected=(
                    "The merged terminal observable still separates the hidden-feedback truth from "
                    "the no-feedback parent beyond the declared discrimination threshold."
                ),
                checks=("merged_observable_still_separates", "full_panel_still_separates"),
            ),
            "N1": NegativeControlSpec(
                control_id="N1",
                derived_from="BK-EQUIVALENT-UNOBSERVED",
                construction=(
                    "Remove the terminal ERK sites from the scored panel: the ERK -| RAF feedback then "
                    "changes no observed pool, so it is observationally equivalent to no feedback."
                ),
                expected="The hidden edge must be reported NOT_TESTABLE/ABSTAIN; no discovery may be forced.",
                checks=("equivalent_predictions", "abstention_required"),
            ),
        }
    )


#: Declared negative controls keyed by control id.
NEGATIVE_CONTROLS: Mapping[str, NegativeControlSpec] = _negative_controls()


def negative_control(control_id: str) -> NegativeControlSpec:
    """Return one declared benchmark negative control."""

    if isinstance(control_id, str) and control_id in NEGATIVE_CONTROLS:
        return NEGATIVE_CONTROLS[control_id]
    _wrong("E-REF-001", "/control_id", f"one of {list(NEGATIVE_CONTROLS)}", control_id)


def benchmark_truth_values(benchmark_id: str) -> Mapping[str, float]:
    """Return the declared generating values of one benchmark truth."""

    spec = benchmark_spec(benchmark_id)
    if spec.truth_kind == "structure":
        return truth_parameters(spec.truth_id).values
    return control_truth_values(spec.truth_id)


def benchmark_truth_trajectory(benchmark_id: str) -> np.ndarray:
    """Return the declared generating truth trajectory of one benchmark."""

    spec = benchmark_spec(benchmark_id)
    if spec.truth_kind == "structure":
        return simulate_truth_trajectory(spec.truth_id, SAMPLE_TIMES_MIN)
    return simulate_control_states(spec.truth_id, SAMPLE_TIMES_MIN)


def benchmark_truth_panel(benchmark_id: str) -> np.ndarray:
    """Return the declared generating truth relative panel ``(n_treated, n_sites)``."""

    spec = benchmark_spec(benchmark_id)
    if spec.truth_kind == "structure":
        return predicted_panel(
            spec.truth_id, truth_parameters(spec.truth_id),
            times_min=TREATED_TIMES_MIN, panel_id=spec.panel_id,
            observation_scale=spec.observation_scale,
        )
    return control_predicted_panel(
        spec.truth_id, times_min=TREATED_TIMES_MIN, panel_id=spec.panel_id,
        observation_scale=spec.observation_scale,
    )


#: Declared technical-missingness rates by site role.
MISSING_RATES: Mapping[str, float] = MappingProxyType(
    {"required": 0.04, "conditionally_required": 0.06, "auxiliary": 0.08}
)


@dataclass(frozen=True)
class RelativeObservation(FrozenSpec):
    """One declared relative pY observation of the synthetic benchmark.

    ``status`` preserves the four declared pre-processing states
    (``observed``, ``left_censored``, ``right_censored``, ``missing_unknown``);
    a missing row carries no value and is never zero-filled, imputed or replaced
    by a minimum.  ``value_log2`` is the reported log2 fold change against the
    matched untreated baseline.
    """

    benchmark_id: str
    sample_id: str
    replicate_index: int
    time_min: float
    site_id: str
    status: str
    value_log2: float | None
    reason: str
    matched_untreated_sample_id: str | None
    baseline_group: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark_id", _enum(self.benchmark_id, "/benchmark_id", BENCHMARK_IDS))
        object.__setattr__(self, "sample_id", _text(self.sample_id, "/sample_id", nonempty=True))
        object.__setattr__(self, "replicate_index", _integer(self.replicate_index, "/replicate_index", minimum=0))
        time = _finite(self.time_min, "/time_min", nonnegative=True)
        if time not in TREATED_TIMES_MIN:
            _wrong("E-TIME-001", "/time_min", f"a declared treated time {list(TREATED_TIMES_MIN)}", time)
        object.__setattr__(self, "time_min", time)
        object.__setattr__(self, "site_id", _enum(self.site_id, "/site_id", SITE_IDS))
        object.__setattr__(self, "status", _enum(self.status, "/status", OBSERVATION_STATUSES))
        matched = self.matched_untreated_sample_id
        if matched is not None:
            matched = _text(matched, "/matched_untreated_sample_id", nonempty=True)
        object.__setattr__(self, "matched_untreated_sample_id", matched)
        object.__setattr__(self, "baseline_group", _text(self.baseline_group, "/baseline_group", nonempty=True))
        reason = _text(self.reason, "/reason")
        object.__setattr__(self, "reason", reason)
        value = self.value_log2
        if self.status == "missing_unknown":
            if value is not None:
                _wrong(
                    "E-OBS-001", "/value_log2",
                    "no value for a missing_unknown row (never a zero/minimum placeholder)", value,
                )
            if not reason:
                _wrong("E-OBS-001", "/reason", "a declared missingness reason", reason)
        else:
            number = _finite(value, "/value_log2")
            if self.status == "left_censored":
                if not math.isclose(number, LOWER_CENSOR_LIMIT, rel_tol=0.0, abs_tol=1e-9):
                    _wrong(
                        "E-OBS-001", "/value_log2",
                        f"the declared quantitation floor {LOWER_CENSOR_LIMIT} for a left-censored row", number,
                    )
            elif self.status == "right_censored":
                if not math.isclose(number, UPPER_SATURATION_LIMIT, rel_tol=0.0, abs_tol=1e-9):
                    _wrong(
                        "E-OBS-001", "/value_log2",
                        f"the declared saturation bound {UPPER_SATURATION_LIMIT} for a right-censored row", number,
                    )
            else:
                if not (LOWER_CENSOR_LIMIT < number < UPPER_SATURATION_LIMIT):
                    _wrong(
                        "E-OBS-001", "/value_log2",
                        "an observed response strictly between the declared limits", number,
                    )
            object.__setattr__(self, "value_log2", number)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def missing(self) -> bool:
        return self.status == "missing_unknown"

    @property
    def left_censored(self) -> bool:
        return self.status == "left_censored"

    @property
    def right_censored(self) -> bool:
        return self.status == "right_censored"

    def to_row(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                "benchmark_id": self.benchmark_id,
                "sample_id": self.sample_id,
                "replicate_index": str(self.replicate_index),
                "time_min": _format_number(self.time_min),
                "site_id": self.site_id,
                "status": self.status,
                "value_log2": "" if self.value_log2 is None else _format_number(self.value_log2),
                "reason": self.reason,
                "matched_untreated_sample_id": self.matched_untreated_sample_id or "",
                "baseline_group": self.baseline_group,
            }
        )


#: Columns of the declared synthetic sample table.
SAMPLE_COLUMNS: tuple[str, ...] = (
    "sample_id", "replicate_index", "time_min", "condition", "batch_id", "matching_mode",
    "matched_untreated_sample_id", "baseline_group", "layer_offset", "split",
)

#: Columns of the declared relative-panel table (one row per benchmark x sample x site).
OBSERVATION_COLUMNS: tuple[str, ...] = (
    "benchmark_id", "sample_id", "replicate_index", "time_min", "site_id", "status",
    "value_log2", "reason", "matched_untreated_sample_id", "baseline_group",
)


def samples_tsv(samples: Sequence[SampleSpec] | None = None) -> str:
    """Return the declared sample table as deterministic TSV text."""

    declared = SAMPLES if samples is None else tuple(samples)
    lines = ["\t".join(SAMPLE_COLUMNS)]
    for sample in declared:
        lines.append(
            "\t".join(
                (
                    sample.sample_id,
                    str(sample.replicate_index),
                    _format_number(sample.time_min),
                    sample.condition,
                    sample.batch_id,
                    sample.matching_mode,
                    sample.matched_untreated_sample_id or "",
                    sample.baseline_group,
                    _format_number(sample.layer_offset),
                    sample.split,
                )
            )
        )
    return "\n".join(lines) + "\n"


def parse_samples_tsv(text: str | bytes) -> tuple[SampleSpec, ...]:
    """Parse and strictly validate the declared sample table."""

    raw = text.decode("utf-8") if isinstance(text, bytes) else text
    if "\r" in raw:
        _wrong("E-SCHEMA-001", "/samples", "UTF-8 LF line endings", "a carriage return")
    lines = raw.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines or tuple(lines[0].split("\t")) != SAMPLE_COLUMNS:
        _wrong("E-SCHEMA-001", "/samples/header", list(SAMPLE_COLUMNS), lines[0] if lines else "")
    samples: list[SampleSpec] = []
    for line_index, line in enumerate(lines[1:], start=1):
        fields = line.split("\t")
        if len(fields) != len(SAMPLE_COLUMNS):
            _wrong(
                "E-SCHEMA-001", f"/samples/row/{line_index}",
                f"{len(SAMPLE_COLUMNS)} tab-separated fields", len(fields),
            )
        row = dict(zip(SAMPLE_COLUMNS, fields))
        samples.append(
            SampleSpec(
                sample_id=row["sample_id"],
                replicate_index=_parse_int(row["replicate_index"], f"/samples/row/{line_index}/replicate_index"),
                time_min=_parse_float(row["time_min"], f"/samples/row/{line_index}/time_min", nonnegative=True),
                condition=row["condition"],
                batch_id=row["batch_id"],
                matching_mode=row["matching_mode"],
                matched_untreated_sample_id=row["matched_untreated_sample_id"] or None,
                baseline_group=row["baseline_group"],
                layer_offset=_parse_float(row["layer_offset"], f"/samples/row/{line_index}/layer_offset"),
                split=row["split"],
            )
        )
    if tuple(samples) != SAMPLES:
        _wrong(
            "E-SERIAL-001", "/samples", "the frozen declared samples",
            {"declared": len(SAMPLES), "parsed": len(samples)},
            remedy="Regenerate the fixture; never edit the sample table in place.",
        )
    return tuple(samples)


def observations_tsv(rows: Sequence[RelativeObservation] | None = None) -> str:
    """Return the declared relative-panel table as deterministic TSV text."""

    declared = generate_all_observations() if rows is None else tuple(rows)
    lines = ["\t".join(OBSERVATION_COLUMNS)]
    for row in declared:
        record = row.to_row()
        lines.append("\t".join(record[column] for column in OBSERVATION_COLUMNS))
    return "\n".join(lines) + "\n"


def _parse_status(token: str, path: str) -> str:
    return _enum(token, path, OBSERVATION_STATUSES)


def _observations_from_text(text: str | bytes) -> tuple[RelativeObservation, ...]:
    raw = text.decode("utf-8") if isinstance(text, bytes) else text
    if "\r" in raw:
        _wrong("E-SCHEMA-001", "/observations", "UTF-8 LF line endings", "a carriage return")
    lines = raw.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines or tuple(lines[0].split("\t")) != OBSERVATION_COLUMNS:
        _wrong("E-SCHEMA-001", "/observations/header", list(OBSERVATION_COLUMNS), lines[0] if lines else "")
    rows: list[RelativeObservation] = []
    for line_index, line in enumerate(lines[1:], start=1):
        fields = line.split("\t")
        if len(fields) != len(OBSERVATION_COLUMNS):
            _wrong(
                "E-SCHEMA-001", f"/observations/row/{line_index}",
                f"{len(OBSERVATION_COLUMNS)} tab-separated fields", len(fields),
            )
        row = dict(zip(OBSERVATION_COLUMNS, fields))
        status = _parse_status(row["status"], f"/observations/row/{line_index}/status")
        value = None if row["value_log2"] == "" else _parse_float(
            row["value_log2"], f"/observations/row/{line_index}/value_log2",
        )
        rows.append(
            RelativeObservation(
                benchmark_id=row["benchmark_id"],
                sample_id=row["sample_id"],
                replicate_index=_parse_int(
                    row["replicate_index"], f"/observations/row/{line_index}/replicate_index",
                ),
                time_min=_parse_float(
                    row["time_min"], f"/observations/row/{line_index}/time_min", nonnegative=True,
                ),
                site_id=row["site_id"],
                status=status,
                value_log2=value,
                reason=row["reason"],
                matched_untreated_sample_id=row["matched_untreated_sample_id"] or None,
                baseline_group=row["baseline_group"],
            )
        )
    return tuple(rows)


def parse_observations_tsv(text: str | bytes) -> tuple[RelativeObservation, ...]:
    """Parse and strictly validate the relative-panel observation table."""

    rows = _observations_from_text(text)
    declared = generate_all_observations()
    if tuple(rows) != declared:
        _wrong(
            "E-SERIAL-001", "/observations", "the frozen declared relative panel rows",
            {"declared": len(declared), "parsed": len(rows)},
            remedy="Regenerate the fixture; never edit the observation table in place.",
        )
    return tuple(rows)


def _benchmark_rng_streams(spec: BenchmarkSpec) -> tuple[np.random.Generator, np.random.Generator]:
    sequence = np.random.SeedSequence([ROOT_SEED, spec.seed])
    missing_seed, noise_seed = sequence.spawn(2)
    return (
        np.random.default_rng(missing_seed),
        np.random.default_rng(noise_seed),
    )


def _benchmark_row_layout(spec: BenchmarkSpec) -> tuple[tuple[int, int, int], ...]:
    """Return ``(sample_index, time_index, site_index)`` triples in canonical order."""

    sites = PANEL_SITE_IDS[spec.panel_id]
    layout: list[tuple[int, int, int]] = []
    for sample_index, sample in enumerate(TREATED_SAMPLES):
        time_index = TREATED_TIMES_MIN.index(sample.time_min)
        for site_index in range(len(sites)):
            layout.append((sample_index, time_index, site_index))
    return tuple(layout)


def generate_benchmark_observations(benchmark_id: str) -> tuple[RelativeObservation, ...]:
    """Generate the deterministic relative panel of one declared benchmark.

    Truth is the declared generating structure or control; noise, technical
    missingness and the declared censoring convention are drawn from fixed
    seeded PCG64 streams.  A missing row is preserved as ``missing_unknown`` and
    never filled with a zero, a pseudo-count or a minimum value.
    """

    spec = benchmark_spec(benchmark_id)
    medians = benchmark_truth_panel(spec.benchmark_id)
    sites = PANEL_SITE_IDS[spec.panel_id]
    missing_rng, noise_rng = _benchmark_rng_streams(spec)
    rows: list[RelativeObservation] = []
    for sample_index, time_index, site_index in _benchmark_row_layout(spec):
        sample = TREATED_SAMPLES[sample_index]
        site = SITE_SPEC_MAP[sites[site_index]]
        rate = MISSING_RATES[site.role]
        if missing_rng.random() < rate:
            rows.append(
                RelativeObservation(
                    benchmark_id=spec.benchmark_id,
                    sample_id=sample.sample_id,
                    replicate_index=sample.replicate_index,
                    time_min=sample.time_min,
                    site_id=site.site_id,
                    status="missing_unknown",
                    value_log2=None,
                    reason="technical_missing",
                    matched_untreated_sample_id=sample.matched_untreated_sample_id,
                    baseline_group=sample.baseline_group,
                )
            )
            continue
        median = float(medians[time_index, site_index]) + sample.layer_offset
        raw = median + float(noise_rng.normal(0.0, OBSERVATION_SIGMA))
        if raw < LOWER_CENSOR_LIMIT:
            status = "left_censored"
            value = LOWER_CENSOR_LIMIT
            reason = "below_declared_relative_quantitation_floor"
        elif raw > UPPER_SATURATION_LIMIT:
            status = "right_censored"
            value = UPPER_SATURATION_LIMIT
            reason = "above_declared_saturation_bound"
        else:
            status = "observed"
            value = raw
            reason = ""
        rows.append(
            RelativeObservation(
                benchmark_id=spec.benchmark_id,
                sample_id=sample.sample_id,
                replicate_index=sample.replicate_index,
                time_min=sample.time_min,
                site_id=site.site_id,
                status=status,
                value_log2=_round_significant(float(value)),
                reason=reason,
                matched_untreated_sample_id=sample.matched_untreated_sample_id,
                baseline_group=sample.baseline_group,
            )
        )
    return tuple(rows)


def generate_all_observations() -> tuple[RelativeObservation, ...]:
    """Generate every declared benchmark panel in canonical benchmark order."""

    rows: list[RelativeObservation] = []
    for benchmark_id in BENCHMARK_IDS:
        rows.extend(generate_benchmark_observations(benchmark_id))
    return tuple(rows)


#: Declared maximum observed-response discrimination threshold (log2 units) used
#: by the K-3 benchmark checks: a truth/parent difference above it is recoverable
#: in expectation, below it the two structures are observationally equivalent.
DISCRIMINATION_THRESHOLD = 0.30


def predicted_panel_rows(
    structure_id: str,
    parameters: ParameterSet | None,
    benchmark_id: str,
) -> tuple[float, ...]:
    """Return predicted relative medians aligned with one benchmark's rows.

    The alignment is the declared ``(treated sample, panel site)`` order of the
    benchmark; the declared residual layer offset ``u`` and the gauge scale of the
    benchmark are applied.  Rows that the fixture marks missing still receive a
    prediction (the likelihood excludes them; they are never imputed).
    """

    spec = benchmark_spec(benchmark_id)
    structure = structure_mechanism(structure_id)
    panel = predicted_panel(
        structure.structure_id, parameters,
        times_min=TREATED_TIMES_MIN, panel_id=spec.panel_id,
        observation_scale=spec.observation_scale,
    )
    medians: list[float] = []
    for sample_index, time_index, site_index in _benchmark_row_layout(spec):
        sample = TREATED_SAMPLES[sample_index]
        medians.append(float(panel[time_index, site_index]) + sample.layer_offset)
    return tuple(medians)


def benchmark_observed_arrays(
    benchmark_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(observed, left, right, missing)`` arrays for one benchmark panel."""

    rows = generate_benchmark_observations(benchmark_id)
    observed = np.asarray(
        [np.nan if row.value_log2 is None else row.value_log2 for row in rows], dtype=float,
    )
    left = np.asarray([row.left_censored for row in rows], dtype=bool)
    right = np.asarray([row.right_censored for row in rows], dtype=bool)
    missing = np.asarray([row.missing for row in rows], dtype=bool)
    return observed, left, right, missing


def truth_benchmark_residual(benchmark_id: str) -> float:
    """Return the max absolute truth-vs-panel residual of one benchmark (noise aside)."""

    rows = generate_benchmark_observations(benchmark_id)
    medians = benchmark_truth_panel(benchmark_id)
    spec = benchmark_spec(benchmark_id)
    residual = 0.0
    for (sample_index, time_index, site_index), row in zip(_benchmark_row_layout(spec), rows):
        if row.status != "observed":
            continue
        sample = TREATED_SAMPLES[sample_index]
        median = float(medians[time_index, site_index]) + sample.layer_offset
        residual = max(residual, abs(float(row.value_log2) - median))
    return residual


def merged_terminal_prediction(benchmark_id: str, structure_id: str, parameters: ParameterSet | None) -> np.ndarray:
    """Return the N0 merged ERK-terminal prediction per treated time.

    The two ERK member sites (MAPK1 Y187 and MAPK3 Y204) are merged into one
    composite terminal observable by their declared mean, forcing the N0
    discrimination check on the merged terminal readout.
    """

    spec = benchmark_spec(benchmark_id)
    if spec.panel_id != "full":
        _wrong("E-REF-001", "/benchmark_id", "a benchmark with the full panel", benchmark_id)
    panel = predicted_panel(
        resolve_structure_id(structure_id), parameters,
        times_min=TREATED_TIMES_MIN, panel_id="full", observation_scale=spec.observation_scale,
    )
    erk_columns = [SITE_IDS.index(site_id) for site_id in ("MAPK1_Y187", "MAPK3_Y204")]
    return panel[:, erk_columns].mean(axis=1)


def negative_control_check(control_id: str) -> Mapping[str, Any]:
    """Evaluate one declared negative control and return a machine-readable result.

    * ``N0`` merges the two ERK terminal sites and verifies the merged observable
      still separates the hidden-feedback truth from its no-feedback parent by
      more than the declared discrimination threshold.
    * ``N1`` verifies that removing the terminal ERK sites makes the hidden
      feedback observationally equivalent to no feedback (predictions identical
      on the retained panel) and therefore requires abstention.
    """

    control = negative_control(control_id)
    if control_id == "N0":
        truth = merged_terminal_prediction(
            "BK-RECOVERABLE", RECOVERABLE_TRUTH_STRUCTURE, truth_parameters(RECOVERABLE_TRUTH_STRUCTURE),
        )
        parent = merged_terminal_prediction(
            "BK-RECOVERABLE", "K-M0", truth_parameters("K-M0"),
        )
        separation = float(np.max(np.abs(truth - parent)))
        full_separation = float(
            np.max(
                np.abs(
                    predicted_panel(
                        RECOVERABLE_TRUTH_STRUCTURE, truth_parameters(RECOVERABLE_TRUTH_STRUCTURE),
                        times_min=TREATED_TIMES_MIN,
                    )
                    - predicted_panel("K-M0", truth_parameters("K-M0"), times_min=TREATED_TIMES_MIN)
                )
            )
        )
        return MappingProxyType(
            {
                "control_id": control_id,
                "construction": control.construction,
                "merged_separation": separation,
                "full_panel_separation": full_separation,
                "threshold": DISCRIMINATION_THRESHOLD,
                "merged_observable_still_separates": separation > DISCRIMINATION_THRESHOLD,
                "full_panel_still_separates": full_separation > DISCRIMINATION_THRESHOLD,
                "expected": control.expected,
            }
        )
    if control_id == "N1":
        equivalent = benchmark_spec("BK-EQUIVALENT-UNOBSERVED")
        truth = predicted_panel(
            equivalent.truth_id, truth_parameters(equivalent.truth_id),
            times_min=TREATED_TIMES_MIN, panel_id=equivalent.panel_id,
            observation_scale=equivalent.observation_scale,
        )
        parent = predicted_panel(
            "K-M0", truth_parameters("K-M0"),
            times_min=TREATED_TIMES_MIN, panel_id=equivalent.panel_id,
            observation_scale=equivalent.observation_scale,
        )
        separation = float(np.max(np.abs(truth - parent)))
        return MappingProxyType(
            {
                "control_id": control_id,
                "construction": control.construction,
                "retained_panel_separation": separation,
                "equivalence_tolerance": 1e-9,
                "equivalent_predictions": separation <= 1e-9,
                "hidden_edge_testable": equivalent.hidden_edge_testable,
                "expected": control.expected,
            }
        )
    _wrong("E-REF-001", "/control_id", f"one of {list(NEGATIVE_CONTROLS)}", control_id)


# ---------------------------------------------------------------------------
# Declared equivalence class of the recoverable feedback benchmark


#: Declared equivalence tolerance on the relative log2 panel.  Two structures
#: whose predictions differ by less than this on every declared site/time are
#: treated as observationally equivalent by the K-3 benchmark declaration; the
#: K-4 fit still reports its own equivalence class.
EQUIVALENCE_TOLERANCE = 0.08

#: The declared recoverable hidden-feedback class.  The panel observes the ERK
#: terminal only, so ``ERK -| RAF`` is not distinguishable from the declared
#: terminal alternatives at the exact-node level; the hidden feedback *class* is
#: recoverable and the exact-node ambiguity is a declared residual risk that the
#: K-4 scorecard must report as an equivalence class.
RECOVERABLE_EQUIVALENCE_CLASS: tuple[str, ...] = ("K-M2", "K-M7.MEK", "K-M7.TERM")

#: Declared equivalent mechanism coefficients of the class members (found by the
#: frozen deterministic equivalence scan and verified by the K-3 tests).
EQUIVALENT_MECHANISM_COEFFICIENTS: Mapping[str, tuple[str, float]] = MappingProxyType(
    {
        "K-M7.MEK": ("gamma_mek", 18.71),
        "K-M7.TERM": ("delta_terminal", 3.88),
    }
)


def recoverable_truth_panel() -> np.ndarray:
    """Return the declared recoverable hidden-feedback truth panel (full panel)."""

    return predicted_panel(
        RECOVERABLE_TRUTH_STRUCTURE, truth_parameters(RECOVERABLE_TRUTH_STRUCTURE),
        times_min=TREATED_TIMES_MIN, panel_id="full",
    )


def separability_ledger() -> Mapping[str, Mapping[str, Any]]:
    """Return the declared separability of every structure against the truth.

    Each entry records the maximum absolute relative-panel separation at the
    declared truth coefficients, whether the structure is observationally
    equivalent at the declared tolerance, and whether it carries an ERK-reading
    feedback term.  The recoverable hidden-feedback class and the exact-node
    ambiguity are declared from this ledger; nothing here is a fit result.
    """

    truth = recoverable_truth_panel()
    ledger: dict[str, Mapping[str, Any]] = {}
    for structure_id in STRUCTURE_IDS:
        structure = MECHANISM_SPECS[structure_id]
        if structure_id == RECOVERABLE_TRUTH_STRUCTURE:
            continue
        panel = predicted_panel(structure_id, truth_parameters(structure_id), times_min=TREATED_TIMES_MIN)
        separation = float(np.max(np.abs(panel - truth)))
        reads_erk = any(
            (term.feedback_state == "erk") or (term.kind == "deactivation_self" and term.target_state == "erk")
            for term in structure.added_terms
        )
        entry: dict[str, Any] = {
            "structure_id": structure_id,
            "candidate_id": structure.candidate_id,
            "max_abs_separation": separation,
            "equivalent_at_truth": bool(separation <= EQUIVALENCE_TOLERANCE),
            "reads_erk_feedback": bool(reads_erk),
            "in_declared_equivalence_class": structure_id in RECOVERABLE_EQUIVALENCE_CLASS,
        }
        if structure_id in EQUIVALENT_MECHANISM_COEFFICIENTS:
            parameter_name, coefficient = EQUIVALENT_MECHANISM_COEFFICIENTS[structure_id]
            matched = predicted_panel(
                structure_id, parameter_set(structure_id, {parameter_name: coefficient}),
                times_min=TREATED_TIMES_MIN,
            )
            entry["equivalent_mechanism_parameter"] = parameter_name
            entry["equivalent_mechanism_coefficient"] = coefficient
            entry["equivalence_class_separation"] = float(np.max(np.abs(matched - truth)))
        ledger[structure_id] = MappingProxyType(entry)
    return MappingProxyType(ledger)


#: Declared separability ledger of the recoverable benchmark.
SEPARABILITY_LEDGER: Mapping[str, Mapping[str, Any]] = separability_ledger()


# ---------------------------------------------------------------------------
# Declared fixture payload, deterministic writer and rebuild checker


def _fixture_counts(rows: Sequence[RelativeObservation]) -> dict[str, int]:
    return {
        "files": 7,
        "samples": len(SAMPLES),
        "untreated_samples": len(BASELINE_SAMPLES),
        "treated_samples": len(TREATED_SAMPLES),
        "observation_rows": len(rows),
        "observed_rows": sum(1 for row in rows if row.status == "observed"),
        "left_censored_rows": sum(1 for row in rows if row.status == "left_censored"),
        "right_censored_rows": sum(1 for row in rows if row.status == "right_censored"),
        "missing_rows": sum(1 for row in rows if row.status == "missing_unknown"),
        "benchmarks": len(BENCHMARK_IDS),
        "controls": len(CONTROL_IDS),
        "negative_controls": len(NEGATIVE_CONTROLS),
        "edges": len(EDGE_IDS),
        "edge_records": len(edge_table_rows()),
        "skeleton_edges": len(SKELETON_EDGE_IDS),
        "public_edges": len(public_edges()),
        "hidden_edges": 1,
        "competitor_edges": len(COMPETITOR_EDGE_IDS),
        "candidates": len(CANDIDATE_IDS),
        "structures": len(STRUCTURE_IDS),
        "k_m7_structures": len(CANDIDATE_STRUCTURES["K-M7"]),
        "pools": len(STATE_IDS),
        "sites": len(SITE_IDS),
        "required_sites": sum(1 for site in SITE_SPECS if site.role == "required"),
        "conditionally_required_sites": sum(
            1 for site in SITE_SPECS if site.role == "conditionally_required"
        ),
        "auxiliary_sites": sum(1 for site in SITE_SPECS if site.role == "auxiliary"),
        "parameters": len(PARAMETER_DEFINITIONS),
        "shared_kinetic_parameters": len(SHARED_KINETIC_PARAMETERS),
        "input_parameters": len(INPUT_PARAMETERS),
        "mechanism_parameters": len(MECHANISM_PARAMETER_OWNER),
    }


def _readme_text(counts: Mapping[str, int]) -> str:
    return f"""# Stage K-3 incomplete EGFR network and relative benchmark fixture (self-authored, CC0)

This directory is **not data**.  It is a small, deterministic, self-authored
synthetic fixture used to exercise the Stage K-3 incomplete EGFR network model,
the relative pY observation model and the future K-4 relative-admission and
candidate-comparison layer (`src/cytoweave/stage_k_model.py`).  It contains no
measured spectra, no processed matrices, no third-party bytes, no real
accessions and no network-derived material.  Every number is generated from the
fixed declared truth in `network.json` by the deterministic generator in this
module.

| file | role | content |
|---|---|---|
| `manifest.json` | fixture manifest | SHA-256/byte pins, declared counts, generating truth, digest bindings |
| `network.json` | network declaration | pools, sites, gauges, parameters with units/bounds/truth, candidates/structures, controls, benchmarks, negative controls, separability ledger |
| `validation_edges.tsv` | frozen validation edges | one row per directed record of E01-E09 with sign, Reactome id, PMID, species, compartment, evidence context, direct/effective semantics, mapping fold and scoring role |
| `training_view.json` | masked training view | public skeleton/competitors, equal-weight candidates and the masked hidden-edge fields; the E05 truth is not present |
| `samples.tsv` | sample table | {counts["samples"]} anonymous synthetic lysate samples (5 x 6 design), baseline matching, batch, residual layer offset and declared split |
| `observations.tsv` | relative panel | {counts["observation_rows"]} log2 fold-change rows over {counts["benchmarks"]} synthetic benchmarks with preserved missing/censoring statuses |
| `README.md` | documentation | this file |

Declared panel summary: {counts["pools"]} effective pools, {counts["sites"]} pY
sites, {counts["candidates"]} candidates, {counts["structures"]} fitted structures
(K-M7 pre-registers two alternatives), {counts["benchmarks"]} synthetic
benchmarks (recoverable hidden feedback, no feedback, reverse direction, wrong
sign, observation equivalent and gauge equivalent) and the N0/N1 negative
controls.  The observation model is the declared relative form
`y = beta*(h(z(t)) - h(z(0))) + u + eps` with `y` a log2 fold change against the
matched untreated baseline, one registered gauge reference per state family and
`z -> c*z, beta -> beta/c` as the declared exact gauge equivalence.  Censoring and
missingness are preserved verbatim; nothing is zero-filled or imputed.

Regenerate or verify from the repository root:

```python
from cytoweave.stage_k_model import check_fixture, write_fixture
report = check_fixture()          # byte-for-byte rebuild check, never writes
write_fixture()                   # explicit maintainer rebuild
```

A deliberate regeneration must update the manifest SHA-256 pins and the pinned
digests in `tests/test_stage_k_model.py` in the same change; the loader rejects
any silent byte change, undeclared file, nested directory or tampered table.
"""


def network_payload() -> dict[str, Any]:
    """Return the declared network payload of the Stage K-3 fixture."""

    return {
        "schema": NETWORK_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "solver": DEFAULT_FORWARD_MAP.to_dict(),
        "units": {
            "time": TIME_UNIT,
            "rate": RATE_UNIT,
            "state": STATE_UNIT,
            "dose": DOSE_UNIT,
            "response": RESPONSE_UNIT,
        },
        "input": {
            "dose_ng_ml": EGF_DOSE_NG_ML,
            "intervention": "egf_only",
            "ec50_ng_ml": PARAMETER_DEFINITION_MAP["ec50_ng_ml"].truth,
            "hill": PARAMETER_DEFINITION_MAP["hill"].truth,
        },
        "state_ids": list(STATE_IDS),
        "pools": [
            {
                "state_id": pool.state_id,
                "name": pool.name,
                "role": pool.role,
                "upstream": pool.upstream,
                "activation_parameter": pool.activation_parameter,
                "deactivation_parameter": pool.deactivation_parameter,
                "latent": pool.latent,
                "observed_site_ids": list(pool.observed_site_ids),
                "description": pool.description,
            }
            for pool in POOL_SPECS
        ],
        "sites": [
            {
                "site_id": site.site_id,
                "gene_symbol": site.gene_symbol,
                "uniprot_accession": site.uniprot_accession,
                "residue": site.residue,
                "position": site.position,
                "state_id": site.state_id,
                "role": site.role,
                "beta_truth": site.beta_truth,
                "beta_lower": site.beta_lower,
                "beta_upper": site.beta_upper,
                "beta_fixed": site.beta_fixed,
                "candidate_requirements": list(site.candidate_requirements),
                "description": site.description,
            }
            for site in SITE_SPECS
        ],
        "gauges": [
            {
                "family_id": gauge.family_id,
                "reference_site_id": gauge.reference_site_id,
                "reference_gain": gauge.reference_gain,
                "latent_scale": gauge.latent_scale,
            }
            for gauge in GAUGES.values()
        ],
        "observation_model": {
            "model_id": OBSERVATION_MODEL_ID,
            "response_unit": RESPONSE_UNIT,
            "equation": "y = beta*(h(z(t)) - h(z(0))) + u + eps",
            "baseline_origin_zero": True,
            "sigma": OBSERVATION_SIGMA,
            "lower_censor_limit": LOWER_CENSOR_LIMIT,
            "upper_saturation_limit": UPPER_SATURATION_LIMIT,
            "layer_residual_offsets": dict(LAYER_RESIDUAL_OFFSETS),
            "missing_rates": dict(MISSING_RATES),
            "statuses": list(OBSERVATION_STATUSES),
            "never_imputed": True,
            "protein_adjusted": False,
            "absolute_concentrations": False,
            "occupancy_claims": False,
            "flux_claims": False,
        },
        "design": {
            "replicate_count": REPLICATE_COUNT,
            "sample_times_min": list(SAMPLE_TIMES_MIN),
            "treated_times_min": list(TREATED_TIMES_MIN),
            "replicate_batches": list(REPLICATE_BATCHES),
            "splits": list(SPLITS),
            "time_holdout_time_min": 15.0,
            "replicate_holdout_indices": [4, 5],
            "gauge_equivalence": "z -> c*z, beta -> beta/c leaves every prediction unchanged",
        },
        "parameters": [definition.to_dict() for definition in PARAMETER_DEFINITIONS],
        "shared_kinetic_parameters": list(SHARED_KINETIC_PARAMETERS),
        "input_parameters": list(INPUT_PARAMETERS),
        "candidate_ids": list(CANDIDATE_IDS),
        "structure_ids": list(STRUCTURE_IDS),
        "candidate_structures": {candidate: list(structures) for candidate, structures in CANDIDATE_STRUCTURES.items()},
        "structure_candidate": dict(STRUCTURE_CANDIDATE),
        "structure_parent": dict(STRUCTURE_PARENT),
        "structures": [MECHANISM_SPECS[structure_id].to_dict() for structure_id in STRUCTURE_IDS],
        "controls": [
            {
                "control_id": control.control_id,
                "kind": control.kind,
                "target_state": control.target_state,
                "feedback_state": control.feedback_state,
                "coefficient": control.coefficient,
                "direction_semantics": control.direction_semantics,
                "expected_error": control.expected_error,
                "description": control.description,
                "fitted_as_candidate": False,
            }
            for control in CONTROL_STRUCTURES.values()
        ],
        "benchmarks": [BENCHMARK_SPECS[benchmark_id].to_dict() for benchmark_id in BENCHMARK_IDS],
        "negative_controls": [NEGATIVE_CONTROLS[control_id].to_dict() for control_id in ("N0", "N1")],
        "separability": {
            "recoverable_truth_structure": RECOVERABLE_TRUTH_STRUCTURE,
            "equivalence_tolerance": EQUIVALENCE_TOLERANCE,
            "declared_equivalence_class": list(RECOVERABLE_EQUIVALENCE_CLASS),
            "equivalent_mechanism_coefficients": {
                structure_id: {"parameter": name, "coefficient": coefficient}
                for structure_id, (name, coefficient) in EQUIVALENT_MECHANISM_COEFFICIENTS.items()
            },
            "ledger": {structure_id: dict(entry) for structure_id, entry in SEPARABILITY_LEDGER.items()},
        },
        "claim_scope": {
            "relative_only": True,
            "absolute_concentrations": False,
            "absolute_occupancy": False,
            "absolute_rates": False,
            "flux": False,
            "causal_direction_from_single_stimulus": False,
            "single_cell_line_single_stimulus": True,
            "note": (
                "Only within-panel relative log2 differences, relative changes between sampling "
                "times and candidate predictive support may be reported. Absolute concentrations, "
                "catalytic/degradation rates, fluxes, occupancy or stoichiometry are out of scope."
            ),
        },
        "validation_edges": {
            "schema": EDGE_TABLE_SCHEMA,
            "columns": list(EDGE_TABLE_COLUMNS),
            "edge_ids": list(EDGE_IDS),
            "hidden_edge_id": HIDDEN_EDGE_ID,
            "skeleton_edge_ids": list(SKELETON_EDGE_IDS),
            "competitor_edge_ids": list(COMPETITOR_EDGE_IDS),
            "known_positive_edge_ids": list(KNOWN_POSITIVE_EDGE_IDS),
            "reactome_release": REACTOME_RELEASE,
            "reactome_release_locked": REACTOME_RELEASE_LOCKED,
            "species": SPECIES,
            "directed_record_count": len(edge_table_rows()),
        },
    }


@lru_cache(maxsize=1)
def _fixture_parts() -> tuple[Mapping[str, bytes], Mapping[str, int]]:
    rows = generate_all_observations()
    counts = _fixture_counts(rows)
    edge_raw = edge_table_tsv().encode("utf-8")
    training_raw = _canonical_json_bytes(training_view().to_dict())
    network_raw = _canonical_json_bytes(network_payload())
    samples_raw = samples_tsv().encode("utf-8")
    observations_raw = observations_tsv(rows).encode("utf-8")
    payload: dict[str, bytes] = {
        "README.md": _readme_text(counts).encode("utf-8"),
        "network.json": network_raw,
        "validation_edges.tsv": edge_raw,
        "training_view.json": training_raw,
        "samples.tsv": samples_raw,
        "observations.tsv": observations_raw,
    }
    file_records = [
        {
            "path": name,
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "role": _FILE_ROLES[name],
            "schema": _FILE_SCHEMAS[name],
        }
        for name, raw in payload.items()
    ]
    file_records.sort(key=lambda record: record["path"])
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "created_at": CREATED_AT,
        "license": LICENSE_ID,
        "license_uri": LICENSE_URI,
        "attribution": (
            "Self-authored deterministic synthetic network and relative benchmark. No third-party "
            "data bytes, spectra, processed tables or reference edges are included or redistributed."
        ),
        "description": (
            "Stage K-3 incomplete EGFR effective-pool network, relative pY observation model, frozen "
            "E01-E09 validation edge table with hidden E05 masking, and a deterministic synthetic "
            "relative benchmark with fixed seeds."
        ),
        "data_provenance": DATA_PROVENANCE,
        "real_data": False,
        "network_used": False,
        "root_seed": ROOT_SEED,
        "observation_layout": OBSERVATION_LAYOUT,
        "sample_layout": SAMPLE_LAYOUT,
        "observation_model": {
            "model_id": OBSERVATION_MODEL_ID,
            "sigma": OBSERVATION_SIGMA,
            "lower_censor_limit": LOWER_CENSOR_LIMIT,
            "upper_saturation_limit": UPPER_SATURATION_LIMIT,
            "layer_residual_offsets": dict(LAYER_RESIDUAL_OFFSETS),
        },
        "solver": DEFAULT_FORWARD_MAP.to_dict(),
        "state_ids": list(STATE_IDS),
        "candidate_ids": list(CANDIDATE_IDS),
        "structure_ids": list(STRUCTURE_IDS),
        "site_ids": list(SITE_IDS),
        "benchmark_ids": list(BENCHMARK_IDS),
        "control_ids": list(CONTROL_IDS),
        "edge_ids": list(EDGE_IDS),
        "generating_structure": RECOVERABLE_TRUTH_STRUCTURE,
        "truths": {
            "recoverable_truth_structure": RECOVERABLE_TRUTH_STRUCTURE,
            "truth_parameter_digest": truth_parameters(RECOVERABLE_TRUTH_STRUCTURE).digest,
            "hidden_truth_digest": hidden_truth_digest(),
            "public_candidates_digest": public_candidates_digest(),
            "public_evidence_digest": public_evidence_digest(),
            "recoverable_equivalence_class": list(RECOVERABLE_EQUIVALENCE_CLASS),
            "equivalence_tolerance": EQUIVALENCE_TOLERANCE,
        },
        "bindings": {
            name: _sha256_bytes(raw) for name, raw in payload.items()
        },
        "counts": counts,
        "files": file_records,
        "claims": {
            "stage": "K-3 generator only",
            "real_data": False,
            "relative_only": True,
            "absolute_concentrations": False,
            "protein_adjusted": False,
            "g4_evaluated": False,
            "relative_admission_evaluated": False,
            "fit_evaluated": False,
            "identify_evaluated": False,
            "hidden_edge_truth_masked_in_training_view": True,
            "note": (
                "This fixture declares a synthetic network, relative observation model and benchmark "
                "truth; it is not a relative admission report, a fit result, a discovery or an "
                "absolute quantitative claim."
            ),
        },
    }
    payload["manifest.json"] = _canonical_json_bytes(manifest)
    return MappingProxyType(dict(sorted(payload.items()))), MappingProxyType(counts)


_FILE_ROLES: Mapping[str, str] = MappingProxyType(
    {
        "README.md": "documentation",
        "manifest.json": "fixture_manifest",
        "network.json": "network_declaration",
        "validation_edges.tsv": "validation_edges",
        "training_view.json": "training_view",
        "samples.tsv": "samples",
        "observations.tsv": "observations",
    }
)

_FILE_SCHEMAS: Mapping[str, str | None] = MappingProxyType(
    {
        "README.md": None,
        "manifest.json": FIXTURE_SCHEMA,
        "network.json": NETWORK_SCHEMA,
        "validation_edges.tsv": EDGE_TABLE_SCHEMA,
        "training_view.json": TRAINING_VIEW_SCHEMA,
        "samples.tsv": SAMPLE_LAYOUT,
        "observations.tsv": OBSERVATION_LAYOUT,
    }
)


def default_fixture_dir() -> Path:
    """Return the committed Stage K-3 synthetic fixture directory."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_k_network"


def build_fixture_payload() -> Mapping[str, bytes]:
    """Return the complete deterministic fixture payload (name -> bytes)."""

    return _fixture_parts()[0]


def fixture_counts() -> Mapping[str, int]:
    """Return the declared counts of the deterministic fixture payload."""

    return _fixture_parts()[1]


def write_fixture(directory: str | Path | None = None) -> Mapping[str, str]:
    """Write the committed fixture deterministically and return file digests."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    payload = build_fixture_payload()
    base.mkdir(parents=True, exist_ok=True)
    for name, raw in payload.items():
        (base / name).write_bytes(raw)
    return MappingProxyType({name: _sha256_bytes(raw) for name, raw in payload.items()})


def fixture_digests(directory: str | Path | None = None) -> Mapping[str, str]:
    """Return the SHA-256 digest of every member of a fixture directory."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", str(base.name))
    return MappingProxyType(
        {
            path.name: _sha256_bytes(path.read_bytes())
            for path in sorted(base.iterdir())
            if path.is_file()
        }
    )


def check_fixture(directory: str | Path | None = None) -> Mapping[str, Any]:
    """Rebuild the fixture in memory and compare it byte-for-byte to a directory.

    Returns a deterministic machine-readable report; ``status == "ok"`` means
    every declared member is present, every byte matches the rebuild and no
    undeclared member exists.  The report is location independent (it names the
    directory only by its basename) and never writes to the inspected directory.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    expected, counts = _fixture_parts()
    expected_names = sorted(expected)
    actual_names: list[str] = []
    missing: list[str] = []
    undeclared: list[str] = []
    mismatched: list[str] = []
    errors: list[str] = []
    if not base.is_dir():
        errors.append("fixture directory is missing")
        missing = expected_names
    else:
        try:
            entries = sorted(base.iterdir())
        except OSError as exc:  # pragma: no cover - unreadable filesystem
            entries = []
            errors.append(f"fixture directory is unreadable: {type(exc).__name__}")
        for entry in entries:
            if entry.is_symlink() or entry.is_dir():
                undeclared.append(entry.name)
                errors.append(f"non-flat or symlinked member: {entry.name}")
                continue
            if entry.suffix not in FIXTURE_SUFFIXES:
                undeclared.append(entry.name)
                errors.append(f"undeclared suffix: {entry.suffix or '<none>'}")
                continue
            actual_names.append(entry.name)
            if entry.name not in expected:
                undeclared.append(entry.name)
        for name in expected_names:
            if name not in actual_names:
                missing.append(name)
                continue
            try:
                actual = (base / name).read_bytes()
            except OSError as exc:  # pragma: no cover - unreadable member
                mismatched.append(name)
                errors.append(f"unreadable member {name}: {type(exc).__name__}")
                continue
            if actual != expected[name]:
                mismatched.append(name)
    status = "ok" if not (missing or undeclared or mismatched or errors) else "mismatch"
    report = {
        "schema": CHECK_REPORT_SCHEMA,
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "status": status,
        "fixture_dir": base.name,
        "files": len(expected_names),
        "file_names": expected_names,
        "missing": missing,
        "undeclared": undeclared,
        "mismatched": mismatched,
        "errors": errors,
        "counts": dict(counts),
        "digests": {name: _sha256_bytes(raw) for name, raw in expected.items()},
    }
    return MappingProxyType(report)


# ---------------------------------------------------------------------------
# Strict loader of the committed Stage K-3 network fixture


@dataclass(frozen=True)
class NetworkFixture(FrozenSpec):
    """A loaded, byte-verified Stage K-3 synthetic network fixture."""

    schema: str
    manifest: Mapping[str, Any]
    network: Mapping[str, Any]
    training_view: TrainingView
    edges: tuple[EdgeRecord, ...]
    samples: tuple[SampleSpec, ...]
    observations: tuple[RelativeObservation, ...]
    base_dir: Path

    def __post_init__(self) -> None:
        if self.schema != FIXTURE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", FIXTURE_SCHEMA, self.schema)
        manifest = _mapping(self.manifest, "/manifest")
        if manifest.get("fixture_id") != FIXTURE_ID:
            _wrong("E-REF-001", "/fixture_id", FIXTURE_ID, manifest.get("fixture_id"))
        if manifest.get("real_data") is not False or manifest.get("network_used") is not False:
            _wrong("E-REF-001", "/real_data", "False (self-authored synthetic fixture)", None)
        if tuple(manifest.get("candidate_ids", ())) != CANDIDATE_IDS:
            _wrong("E-REF-001", "/candidate_ids", list(CANDIDATE_IDS), manifest.get("candidate_ids"))
        if tuple(manifest.get("structure_ids", ())) != STRUCTURE_IDS:
            _wrong("E-REF-001", "/structure_ids", list(STRUCTURE_IDS), manifest.get("structure_ids"))
        if tuple(manifest.get("site_ids", ())) != SITE_IDS:
            _wrong("E-REF-001", "/site_ids", list(SITE_IDS), manifest.get("site_ids"))
        if tuple(manifest.get("benchmark_ids", ())) != BENCHMARK_IDS:
            _wrong("E-REF-001", "/benchmark_ids", list(BENCHMARK_IDS), manifest.get("benchmark_ids"))
        if tuple(manifest.get("edge_ids", ())) != EDGE_IDS:
            _wrong("E-REF-001", "/edge_ids", list(EDGE_IDS), manifest.get("edge_ids"))
        network = _mapping(self.network, "/network")
        if network.get("schema") != NETWORK_SCHEMA:
            _wrong("E-SCHEMA-001", "/network/schema", NETWORK_SCHEMA, network.get("schema"))
        training_view = self.training_view
        if not isinstance(training_view, TrainingView):
            _wrong("E-SCHEMA-001", "/training_view", "a TrainingView", type(training_view).__name__)
        if HIDDEN_EDGE_ID in training_view.visible_edge_ids:
            _wrong("E-REF-001", "/training_view", "the hidden edge masked from the training view", HIDDEN_EDGE_ID)
        edges = tuple(self.edges)
        if edges != edge_table_rows():
            _wrong("E-SERIAL-001", "/edges", "the frozen declared edge records", len(edges))
        samples = tuple(self.samples)
        if samples != SAMPLES:
            _wrong("E-SERIAL-001", "/samples", "the frozen declared samples", len(samples))
        rows = tuple(self.observations)
        _validate_observation_table(rows)
        counts = manifest.get("counts", {})
        if not isinstance(counts, Mapping):
            _wrong("E-SCHEMA-001", "/counts", "a counts object", counts)
        expected_counts = _fixture_counts(rows)
        for name, expected in expected_counts.items():
            if counts.get(name) != expected:
                _wrong(
                    "E-SERIAL-001", "/counts",
                    "declared counts matching the stored observations",
                    {name: expected, "declared": counts.get(name)},
                )
        truths = manifest.get("truths", {})
        if not isinstance(truths, Mapping):
            _wrong("E-SCHEMA-001", "/truths", "a truths object", truths)
        if truths.get("hidden_truth_digest") != hidden_truth_digest():
            _wrong("E-SERIAL-001", "/truths/hidden_truth_digest", "the frozen hidden-truth digest", None)
        if truths.get("recoverable_truth_structure") != RECOVERABLE_TRUTH_STRUCTURE:
            _wrong("E-REF-001", "/truths/recoverable_truth_structure", RECOVERABLE_TRUTH_STRUCTURE, None)
        claims = manifest.get("claims", {})
        if not isinstance(claims, Mapping):
            _wrong("E-SCHEMA-001", "/claims", "a claims object", claims)
        for claim_name, expected in (
            ("real_data", False),
            ("relative_only", True),
            ("absolute_concentrations", False),
            ("protein_adjusted", False),
            ("g4_evaluated", False),
            ("relative_admission_evaluated", False),
            ("fit_evaluated", False),
            ("identify_evaluated", False),
        ):
            if claims.get(claim_name) is not expected:
                _wrong(
                    "E-REF-001", "/claims/" + claim_name,
                    f"{expected!r} (Stage K-3 generator only)", claims.get(claim_name),
                )
        bindings = manifest.get("bindings", {})
        if not isinstance(bindings, Mapping):
            _wrong("E-SCHEMA-001", "/bindings", "one digest binding per declared member", bindings)
        expected_binding_names = {name for name in _FILE_ROLES if name != "manifest.json"}
        if set(bindings) != expected_binding_names:
            _wrong(
                "E-SCHEMA-001", "/bindings",
                "one digest binding per declared member except the manifest", sorted(bindings),
            )
        for name, digest in bindings.items():
            _sha256(digest, "/bindings/" + name)
        declared_files = manifest.get("files", ())
        if not isinstance(declared_files, (tuple, list)):
            _wrong("E-SCHEMA-001", "/files", "one byte-pinned record per declared fixture member", None)
        declared_paths = [record.get("path") for record in declared_files if isinstance(record, Mapping)]
        expected_members = expected_binding_names
        if len(declared_paths) != len(declared_files) or set(declared_paths) != expected_members:
            _wrong(
                "E-SCHEMA-001", "/files",
                "one byte-pinned record for every declared member except the manifest itself",
                {"expected": sorted(expected_members), "actual": declared_paths},
            )
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "observations", rows)
        object.__setattr__(self, "base_dir", Path(self.base_dir))
        super().__post_init__()

    @property
    def row_count(self) -> int:
        return len(self.observations)

    @property
    def sample_count(self) -> int:
        return len({row.sample_id for row in self.observations})

    @property
    def observed_rows(self) -> int:
        return sum(1 for row in self.observations if row.status == "observed")

    @property
    def left_censored_rows(self) -> int:
        return sum(1 for row in self.observations if row.status == "left_censored")

    @property
    def right_censored_rows(self) -> int:
        return sum(1 for row in self.observations if row.status == "right_censored")

    @property
    def missing_rows(self) -> int:
        return sum(1 for row in self.observations if row.status == "missing_unknown")

    @property
    def benchmark_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(row.benchmark_id for row in self.observations))

    @property
    def site_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(row.site_id for row in self.observations))

    @property
    def digests(self) -> Mapping[str, str]:
        return fixture_digests(self.base_dir)

    @property
    def generating_structure(self) -> str:
        return str(self.manifest["generating_structure"])

    def rows_for(self, benchmark_id: str, *, site_id: str | None = None) -> tuple[RelativeObservation, ...]:
        """Return the observation rows of one benchmark (optionally one site)."""

        benchmark_spec(benchmark_id)
        if site_id is not None:
            declared_site(site_id)
        return tuple(
            row
            for row in self.observations
            if row.benchmark_id == benchmark_id and (site_id is None or row.site_id == site_id)
        )


def _validate_observation_table(rows: Sequence[RelativeObservation]) -> None:
    if not rows:
        _wrong("E-SCHEMA-001", "/observations", "at least one observation row", 0)
    keys = [(row.benchmark_id, row.sample_id, row.site_id) for row in rows]
    if len(set(keys)) != len(keys):
        _wrong("E-OBS-001", "/observations", "a unique (benchmark, sample, site) key per row", None)
    sample_ids = {sample.sample_id for sample in TREATED_SAMPLES}
    for row in rows:
        if row.sample_id not in sample_ids:
            _wrong("E-REF-001", "/observations/sample_id", "a declared treated sample id", row.sample_id)
        sample = SAMPLE_MAP[row.sample_id]
        if row.time_min != sample.time_min or row.replicate_index != sample.replicate_index:
            _wrong("E-OBS-001", "/observations", "row metadata matching the declared sample", row.sample_id)
        if row.matched_untreated_sample_id != sample.matched_untreated_sample_id:
            _wrong("E-OBS-001", "/observations/matched_untreated_sample_id", sample.matched_untreated_sample_id, None)
        if row.baseline_group != sample.baseline_group:
            _wrong("E-OBS-001", "/observations/baseline_group", sample.baseline_group, row.baseline_group)


def _training_view_from_payload(payload: Mapping[str, Any]) -> TrainingView:
    return TrainingView(
        schema=str(payload["schema"]),
        visible_edge_ids=tuple(payload["visible_edge_ids"]),
        masked_edge_ids=tuple(payload["masked_edge_ids"]),
        masked_fields=tuple(payload["masked_fields"]),
        visible_structure_ids=tuple(payload["visible_structure_ids"]),
        structure_prior_weights=dict(payload["structure_prior_weights"]),
        initialization_hints=dict(payload["initialization_hints"]),
        training_inputs=tuple(payload["training_inputs"]),
        hidden_truth_digest=str(payload["hidden_truth_digest"]),
        lock_required=bool(payload["lock_required"]),
    )


def load_network_fixture(directory: str | Path | None = None) -> NetworkFixture:
    """Load and byte-verify the committed Stage K-3 synthetic network fixture.

    The loader rebuilds the deterministic fixture from the declared model and
    compares every declared member byte-for-byte; a silent edit, a missing or
    undeclared member, a nested directory, a symlink, a wrong suffix or an
    oversize fixture is rejected.  The parsed fixture is then re-validated for
    schema, counts, digest bindings, edge-table equality, sample identity,
    observation coverage and the masked hidden-edge training view.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _wrong("E-REF-001", "/fixture", "a readable fixture directory", str(base.name))
    entries = sorted(base.iterdir())
    if any(entry.is_symlink() or entry.is_dir() for entry in entries):
        _wrong(
            "E-REF-001", "/fixture", "a flat directory of regular fixture members",
            [entry.name for entry in entries if entry.is_symlink() or entry.is_dir()],
        )
    total_bytes = 0
    for entry in entries:
        if entry.suffix not in FIXTURE_SUFFIXES:
            _wrong(
                "E-SCHEMA-001", "/fixture", f"a member suffix in {sorted(FIXTURE_SUFFIXES)}",
                entry.name,
            )
        total_bytes += entry.stat().st_size
    if total_bytes > MAX_FIXTURE_BYTES:
        _wrong("E-NUM-001", "/fixture", f"a fixture of at most {MAX_FIXTURE_BYTES} bytes", total_bytes)
    expected, _counts = _fixture_parts()
    actual_names = {entry.name for entry in entries}
    expected_names = set(expected)
    if actual_names != expected_names:
        _wrong(
            "E-SERIAL-001", "/fixture", "exactly the declared fixture members",
            {"missing": sorted(expected_names - actual_names), "undeclared": sorted(actual_names - expected_names)},
        )
    for name, raw in expected.items():
        actual = (base / name).read_bytes()
        if actual != raw:
            _wrong(
                "E-SERIAL-001", "/fixture",
                "fixture bytes identical to the deterministic generator output", name,
                remedy="Regenerate the fixture with write_fixture() instead of editing a committed member.",
            )
    manifest = _strict_json_loads(expected["manifest.json"], "/manifest.json")
    if not isinstance(manifest, dict):
        _wrong("E-SCHEMA-001", "/manifest.json", "a JSON object", type(manifest).__name__)
    bindings = manifest.get("bindings", {})
    if not isinstance(bindings, Mapping):
        _wrong("E-SCHEMA-001", "/manifest.json/bindings", "a digest binding object", None)
    for name, digest in bindings.items():
        if name not in expected:
            _wrong("E-REF-001", "/manifest.json/bindings", "a declared fixture member", name)
        if digest != _sha256_bytes(expected[name]):  # type: ignore[index]
            _wrong(
                "E-SERIAL-001", f"/manifest.json/bindings/{name}",
                "the digest of the declared member bytes", digest,
            )
    network = _strict_json_loads(expected["network.json"], "/network.json")
    training_payload = _strict_json_loads(expected["training_view.json"], "/training_view.json")
    if not isinstance(network, dict):
        _wrong("E-SCHEMA-001", "/network.json", "a JSON object", type(network).__name__)
    if not isinstance(training_payload, dict):
        _wrong("E-SCHEMA-001", "/training_view.json", "a JSON object", type(training_payload).__name__)
    edges = parse_edge_table_tsv(expected["validation_edges.tsv"])
    samples = parse_samples_tsv(expected["samples.tsv"])
    observations = parse_observations_tsv(expected["observations.tsv"])
    fixture = NetworkFixture(
        schema=FIXTURE_SCHEMA,
        manifest=manifest,
        network=network,
        training_view=_training_view_from_payload(training_payload),
        edges=edges,
        samples=samples,
        observations=observations,
        base_dir=base,
    )
    _assert_no_real_data_markers(expected)
    return fixture


def _assert_no_real_data_markers(payload: Mapping[str, bytes]) -> None:
    for name, raw in payload.items():
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:  # pragma: no cover - all members are UTF-8
            _wrong("E-SERIAL-001", "/fixture", "UTF-8 fixture members", name)
        for marker in REAL_DATA_MARKERS:
            if marker in text:
                _wrong(
                    "E-REF-001", "/fixture/" + name,
                    f"self-authored synthetic content without the real-data marker {marker!r}", None,
                )
        for marker in LOCAL_PATH_MARKERS:
            if marker in text:
                _wrong(
                    "E-REF-001", "/fixture/" + name,
                    f"location-independent content without the local marker {marker!r}", None,
                )


__all__ = [
    "BASELINE_SAMPLES",
    "BENCHMARK_CLASSES",
    "BENCHMARK_IDS",
    "BENCHMARK_SPECS",
    "BENCHMARK_VERDICTS",
    "CANDIDATE_IDS",
    "CANDIDATE_STRUCTURES",
    "COMPETITOR_EDGE_IDS",
    "CONTROL_IDS",
    "CONTROL_STRUCTURES",
    "CHECK_REPORT_SCHEMA",
    "CREATED_AT",
    "DATA_PROVENANCE",
    "DEFAULT_FORWARD_MAP",
    "DISCRIMINATION_THRESHOLD",
    "DOSE_UNIT",
    "EDGE_IDS",
    "EDGE_DIRECTNESS",
    "EDGE_MAPPING_FOLDS",
    "EDGE_SCORING_ROLES",
    "EDGE_TABLE_COLUMNS",
    "EDGE_TABLE_SCHEMA",
    "EDGE_VISIBILITY",
    "EGF_DOSE_NG_ML",
    "EQUIVALENCE_KINDS",
    "EQUIVALENCE_TOLERANCE",
    "EQUIVALENT_MECHANISM_COEFFICIENTS",
    "EVALUATION_LOCK_SCHEMA",
    "EdgeRecord",
    "EvaluationLock",
    "FIXTURE_ID",
    "FIXTURE_SCHEMA",
    "FIXTURE_SUFFIXES",
    "FIXTURE_VERSION",
    "ForwardMap",
    "GAUGES",
    "GENERATING_STRUCTURE",
    "HIDDEN_EDGE_ID",
    "INITIAL_STATES",
    "INPUT_PARAMETERS",
    "KNOWN_POSITIVE_EDGE_IDS",
    "LAYER_RESIDUAL_OFFSETS",
    "LICENSE_ID",
    "LICENSE_URI",
    "LOCAL_PATH_MARKERS",
    "LOWER_CENSOR_LIMIT",
    "MAX_FIXTURE_BYTES",
    "MECHANISM_PARAMETER_NAMES",
    "MECHANISM_PARAMETER_OWNER",
    "MECHANISM_PARAMETER_STRUCTURES",
    "MECHANISM_SPECS",
    "MISSING_RATES",
    "MechanismSpec",
    "MechanismTerm",
    "NEGATIVE_CONTROLS",
    "NETWORK_SCHEMA",
    "NegativeControlSpec",
    "NetworkFixture",
    "OBSERVATION_COLUMNS",
    "OBSERVATION_LAYOUT",
    "OBSERVATION_MODEL_ID",
    "OBSERVATION_ROLES",
    "OBSERVATION_SIGMA",
    "OBSERVATION_STATUSES",
    "OBSERVED_STATE_IDS",
    "PANEL_IDS",
    "PANEL_SITE_IDS",
    "PARAMETER_DEFINITIONS",
    "PARAMETER_DEFINITION_MAP",
    "POOL_SPECS",
    "POOL_SPEC_MAP",
    "PROXIMAL_PANEL_SITE_IDS",
    "ParameterDefinition",
    "ParameterSet",
    "PoolSpec",
    "REACTOME_RELEASE",
    "REACTOME_RELEASE_LOCKED",
    "RECOVERABLE_EQUIVALENCE_CLASS",
    "RECOVERABLE_TRUTH_STRUCTURE",
    "REAL_DATA_MARKERS",
    "REPLICATE_BATCHES",
    "REPLICATE_COUNT",
    "RESPONSE_UNIT",
    "ROOT_SEED",
    "RATE_UNIT",
    "RelativeLogProb",
    "RelativeObservation",
    "SAMPLE_COLUMNS",
    "SAMPLE_LAYOUT",
    "SAMPLE_MAP",
    "SAMPLE_TIMES_MIN",
    "SEPARABILITY_LEDGER",
    "SHARED_KINETIC_PARAMETERS",
    "SITE_IDS",
    "SITE_SPECS",
    "SITE_SPEC_MAP",
    "SKELETON_EDGE_IDS",
    "SOLVER_ATOL",
    "SOLVER_METHOD",
    "SOLVER_RTOL",
    "SPECIES",
    "SPLITS",
    "STATE_IDS",
    "STATE_INDEX",
    "STATE_UNIT",
    "STRUCTURE_CANDIDATE",
    "STRUCTURE_IDS",
    "STRUCTURE_PARENT",
    "SampleSpec",
    "SiteSpec",
    "TIME_UNIT",
    "TRAINING_VIEW_MASKED_FIELDS",
    "TRAINING_VIEW_SCHEMA",
    "TREATED_SAMPLES",
    "TREATED_TIMES_MIN",
    "TrainingView",
    "UPPER_SATURATION_LIMIT",
    "VALIDATION_EDGES",
    "VALIDATION_EDGE_MAP",
    "ValidationEdge",
    "benchmark_observed_arrays",
    "benchmark_spec",
    "benchmark_truth_panel",
    "benchmark_truth_trajectory",
    "benchmark_truth_values",
    "candidate_mechanism",
    "candidate_parameter_bounds",
    "candidate_parameter_names",
    "candidate_primary_structure",
    "candidate_structures",
    "check_fixture",
    "control_predicted_panel",
    "control_truth_values",
    "declared_control",
    "declared_parameter",
    "declared_sample",
    "declared_site",
    "default_fixture_dir",
    "dose_response_g",
    "edge_table_rows",
    "edge_table_tsv",
    "evaluation_lock",
    "fixture_counts",
    "fixture_digests",
    "gauge_equivalent_beta",
    "generate_all_observations",
    "generate_benchmark_observations",
    "hidden_edge",
    "hidden_truth_digest",
    "hidden_truth_payload",
    "initial_states",
    "load_hidden_truth",
    "load_network_fixture",
    "merged_terminal_prediction",
    "negative_control",
    "negative_control_check",
    "network_payload",
    "null_mechanism_parameters",
    "observation_median",
    "observation_operator",
    "observations_tsv",
    "parameter_set",
    "parse_edge_table_tsv",
    "parse_observations_tsv",
    "parse_samples_tsv",
    "predicted_panel",
    "predicted_panel_rows",
    "public_candidates_digest",
    "public_edges",
    "public_evidence_digest",
    "recoverable_truth_panel",
    "relative_log_prob",
    "relative_tail_probability",
    "required_sites_for",
    "resolve_structure_id",
    "response_scale",
    "samples_tsv",
    "separability_ledger",
    "simulate_control_states",
    "simulate_states",
    "simulate_truth_trajectory",
    "site_beta_bounds",
    "site_beta_free",
    "state_derivatives",
    "structure_free_parameters",
    "structure_mechanism",
    "structure_parameter_bounds",
    "structure_parameter_names",
    "training_view",
    "truth_benchmark_residual",
    "truth_parameters",
    "validation_edge",
    "validation_edges",
    "write_fixture",
]
