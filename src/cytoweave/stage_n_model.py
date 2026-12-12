"""Stage N-2 mechanistic ERK effective-AUC model, validation and claims.

Design authority: ``docs/design/stage-n-erk-mechanistic.md`` §3 (first-version
effective model), §4 (PRISM/DepMap data and the 75/25 cell-line split), §5
(metrics, literature claims, negative controls, adjudication) and §7 (stop
conditions).  Data audit: ``docs/reports/stage-n-n0-data-audit.md`` §2-§5
(structure + cell-line inputs + end-point dose response; **no** time-resolved
data, so no time-constant recovery is claimed).

What this module is
-------------------
A declared, auditable **steady-state effective model** fitted to end-point
dose-response data.  It is not an ODE and not a black box:

* **Model formula** (frozen by Stage N-1, evaluated with the N-1 link
  functions :func:`cytoweave.stage_n_pathways.pathway_activity` and
  :func:`cytoweave.stage_n_pathways.auc_link`)::

      log(u_c) = b . x_c                       # x_c = declared pathway inputs
      response_cd = sigmoid(a_d + log(u_c) - logK_d)

  with ``x_c`` the three frozen hotspot flags (``BRAF``/``KRAS``/``NRAS``) and
  the six declared expression z-scores (``EGFR``, ``RAF1``, ``MAP2K1``,
  ``MAPK1``, ``MAPK3``, ``DUSP6``); the ``BRAF`` expression z-coefficient is
  fixed at 0 exactly as the N-1 registry declares.  ``b`` is **global**: there
  is no per-cell-line parameter and no per-cell residual.
* **Observation model** (declared, closed form): a Gaussian on the logit link
  scale with unit variance, i.e. least squares on
  ``logit(response) = b . x_c + theta_d``.  That model is *linear* in the
  declared parameters, so the fit is a deterministic closed-form least-squares
  solve (``numpy.linalg.lstsq``, SVD based).  There is no iterative optimiser,
  no convergence guess and no random initialisation; rank/condition diagnostics
  decide ``FIT`` versus ``RANK_DEFICIENT`` (a refusal, never a silent answer).
* **Gauge declarations**.  From end-point dose response only the combination
  ``a_d - logK_d`` (equivalently ``theta_d``) is identifiable per drug; the
  individual ``a_d`` and ``logK_d`` are not.  This module therefore fixes the
  declared gauge ``a_d = 0`` for every drug, reports ``logK_d = -theta_d`` as a
  *drug-level effective link coordinate* (the frozen formula's sign convention:
  a larger reported log-potency lowers the predicted response) and states
  explicitly that it is **not** a molar concentration.  Likewise the global
  intercept is fixed by the gauge ``b_intercept = 0``; it is absorbed by the
  per-drug intercepts.  Both gauges are declared in the fit payload.
* **Train-fold-only z-scores**.  Expression z-scores are computed on the
  training cell lines only (population standard deviation, ddof=0, the N-1
  ``cohort_population_std_ddof0`` rule) and applied unchanged to held-out cell
  lines; a gene with fewer than two training observations or zero variance
  reports a missing z which enters the link as a declared zero contribution
  (the N-1 imputation semantics), never as a train/validation cross-fit.  The
  fixture loader additionally reproduces the N-1 full-cohort z-scores from the
  raw fixture expression values, which pins the two rules to each other.
* **Aggregation policy**.  Multiple PRISM screen rows for the same cell-drug
  pair (for example the ``MTS010`` technical redo) are aggregated by the
  declared **median** over the rows that passed STR profiling and carry a
  finite AUC; the row count is reported, not hidden.  A drug without
  dose-response data stays ``UNADJUDICATED`` (N-1) and is excluded from fitting
  and prediction, with the reason surfaced in every report.
* **Response transform**.  The synthetic path models the declared bounded
  response coordinate directly (``identity_auc_fraction``).  The real PRISM
  ``auc`` column is not bounded to (0, 1) (audited range 0.004-4.89), so the
  real runner declares the parameter-free monotone transform
  ``response = auc / (1 + auc)`` (``prism_auc_relative``); it is strictly
  increasing, so direction claims are stated on the same coordinate and the raw
  AUC difference is reported alongside.  Predictions can be inverse-mapped to
  the published AUC scale for interpretability, without an absolute/clinical
  claim.
* **Variants** (declared and compared, never selected post hoc): ``shared``
  (one global ``b`` for all drugs) and ``class_specific`` (one ``b`` per drug
  class group: RAF-only, MEK-only and the dual RAF+MEK group, which is its own
  declared group and is never split or forced into a class).  Both use the same
  frozen link with unit slope; a Hill slope is **not** released here (the N-1
  registry fixes it at 1.0 and N-2 makes no Hill-slope claim).  The selection
  rule is declared: the fit variant with the lower held-out response RMSE
  among the variants whose fit status is ``FIT``; ties keep ``shared``.
* **Baselines** (design §4): per-drug training mean and global training mean,
  scored on exactly the same held-out observations.  The report states
  ``NO_IMPROVEMENT`` if the model does not beat the per-drug mean baseline; it
  never turns a non-improvement into a success by retuning on the holdout.
* **Claims** (design §5), frozen before fitting: ``N-C01`` BRAF hotspot lowers
  the response to RAF/MEK inhibitors, ``N-C02`` KRAS hotspot lowers the
  response to MEK inhibitors, ``N-C03`` NRAS hotspot lowers the response to MEK
  inhibitors.  Each claim reports the observed and model-predicted group
  difference on the held-out cells with a cell-line cluster bootstrap interval
  (the same cells sit in many drug rows, so the cell line is the resampling
  unit) and is adjudicated ``SUPPORTED`` / ``CONTRADICTED`` / ``NOT_TESTABLE``
  by a frozen rule.  ``SUPPORTED`` requires *both* the observed and the
  predicted interval to exclude zero in the literature direction; anything
  else refuses.
* **Negative controls** (design §5): shuffled response labels, shuffled
  hotspot labels, and random pathway-input features (with the real claim labels
  kept for grouping).  A control that produces one ``SUPPORTED`` claim fails;
  no false support is admitted.
* **Boundaries**: ``network_used = False``; real PRISM/DepMap bytes are
  local-only and never committed or echoed (the payload carries no path);
  causal, clinical, absolute-concentration and time-resolved-dynamics claims
  are closed in the readiness flags; the synthetic path is the only path
  available to the offline verifier.

Fixed public API: :func:`load_fixture_dataset`,
:func:`simulate_synthetic_dataset`, :func:`build_model_dataset`,
:func:`group_splits`, :func:`fit_mechanistic_model`, :func:`predict_dataset`,
:func:`evaluate_predictions`, :func:`evaluate_claims`,
:func:`run_negative_controls`, :func:`run_model_pipeline`, :func:`load_real_dataset`,
:func:`run_real`, the frozen dataclasses they return, :data:`MODEL_VARIANTS`,
:data:`CLAIM_SPECS` and :data:`DEFAULT_CONFIG`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from .errors import contract_fail
from .specs import FrozenSpec, stable_digest
from .stage_n_drugs import (
    ADJUDICATED,
    CLASSIFIED,
    DOSE_RESPONSE_COLUMNS,
    DOSE_RESPONSE_FILENAME,
    DOSE_RESPONSE_SCHEMA,
    MEK_INHIBITOR,
    MODULE_CLASSES,
    RAF_INHIBITOR,
    TREATMENT_FILENAME,
    DoseResponseExclusion,
    DoseResponseRecord,
    DoseResponseTable,
    classify_annotation,
    join_treatment_and_dose_response,
    load_drug_fixture,
    load_treatment_info,
)
from .stage_n_pathways import (
    ACTIVITY_EXPRESSION_GENES,
    COPY_NUMBER_GENES,
    EXPRESSION_COEFFICIENT_PARAMETERS,
    EXPRESSION_GENES,
    FIXTURE_DIR as PATHWAY_FIXTURE_DIR,
    HOTSPOT_GENES,
    INTERCEPT_PARAMETER,
    MUTATION_COEFFICIENT_PARAMETERS,
    ZSCORE_RULE,
    ActivityCoefficients,
    CellLineFeatures,
    CellLineProfile,
    ExpressionRecord,
    auc_link,
    compute_expression_zscores,
    is_hotspot_variant,
    load_feature_fixture,
    pathway_activity,
)


# ---------------------------------------------------------------------------
# Schema identity, declared constants and frozen vocabulary

MODEL_ID = "stage_n_erk_effective_auc"
MODEL_VERSION = "1.0.0"
MODEL_SCHEMA = "cytoweave.stage_n.model_report/v1"
DATASET_SCHEMA = "cytoweave.stage_n.model_dataset/v1"
CONFIG_SCHEMA = "cytoweave.stage_n.model_config/v1"
SPLIT_SCHEMA = "cytoweave.stage_n.cell_line_split/v1"
FOLD_SCHEMA = "cytoweave.stage_n.fold_features/v1"
FIT_SCHEMA = "cytoweave.stage_n.mechanistic_fit/v1"
PREDICTION_SCHEMA = "cytoweave.stage_n.prediction_table/v1"
EVALUATION_SCHEMA = "cytoweave.stage_n.evaluation_report/v1"
CLAIM_SCHEMA = "cytoweave.stage_n.claim_result/v1"
NEGATIVE_CONTROL_SCHEMA = "cytoweave.stage_n.negative_controls/v1"
READINESS_SCHEMA = "cytoweave.stage_n.model_readiness/v1"

CREATED_AT = "2026-12-12"

#: Frozen Stage N-1 model link (N-2 evaluates it, never redefines it).
MODEL_FORMULA = (
    "response_cd = sigmoid(a_d + log(u_c) - logK_d); "
    "log(u_c) = b . x_c; x_c = declared hotspot flags + expression z-scores"
)
OBSERVATION_MODEL = "gaussian_on_logit_link_least_squares"
FIT_METHOD = "closed_form_svd_least_squares"

#: Declared response transforms (strictly monotone, parameter-free).
TRANSFORM_IDENTITY = "identity_auc_fraction"
TRANSFORM_PRISM = "prism_auc_relative"
TRANSFORMS: tuple[str, ...] = (TRANSFORM_IDENTITY, TRANSFORM_PRISM)
#: The published PRISM ``auc`` is not in (0, 1); ``auc / (1 + auc)`` is a
#: parameter-free monotone map onto the bounded modelled coordinate.
TRANSFORM_FORMULAS: Mapping[str, str] = MappingProxyType(
    {
        TRANSFORM_IDENTITY: "response = auc",
        TRANSFORM_PRISM: "response = auc / (1 + auc)",
    }
)

SOURCE_SYNTHETIC_FIXTURE = "synthetic_fixture"
SOURCE_SYNTHETIC_GENERATED = "synthetic_generated"
SOURCE_REAL_LOCAL = "real_local"
SOURCE_KINDS: tuple[str, ...] = (
    SOURCE_SYNTHETIC_FIXTURE,
    SOURCE_SYNTHETIC_GENERATED,
    SOURCE_REAL_LOCAL,
)

SPLIT_ROLE_TRAIN = "train"
SPLIT_ROLE_VALIDATION = "validation"
SPLIT_ROLES: tuple[str, ...] = (SPLIT_ROLE_TRAIN, SPLIT_ROLE_VALIDATION)
SPLIT_STRATEGY = "cell_line_grouped_stratified_by_hotspot_genotype"

#: Declared activity feature vector: the frozen N-1 activity-link inputs.
ACTIVITY_FEATURE_NAMES: tuple[str, ...] = (
    MUTATION_COEFFICIENT_PARAMETERS["BRAF"],
    MUTATION_COEFFICIENT_PARAMETERS["KRAS"],
    MUTATION_COEFFICIENT_PARAMETERS["NRAS"],
    EXPRESSION_COEFFICIENT_PARAMETERS["EGFR"],
    EXPRESSION_COEFFICIENT_PARAMETERS["RAF1"],
    EXPRESSION_COEFFICIENT_PARAMETERS["MAP2K1"],
    EXPRESSION_COEFFICIENT_PARAMETERS["MAPK1"],
    EXPRESSION_COEFFICIENT_PARAMETERS["MAPK3"],
    EXPRESSION_COEFFICIENT_PARAMETERS["DUSP6"],
)

#: Declared gauges: the parameters that are fixed rather than fitted.
B_INTERCEPT_GAUGE = 0.0
DRUG_OFFSET_GAUGE = 0.0
BRAF_EXPRESSION_GAUGE = 0.0
LINK_SLOPE_GAUGE = 1.0  # N-1 fixes the declared sigmoid slope at 1.0

#: Frozen adjudication vocabulary (design §5).
SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_TESTABLE = "NOT_TESTABLE"
CLAIM_STATUSES: tuple[str, ...] = (SUPPORTED, CONTRADICTED, NOT_TESTABLE)
DIRECTION_LOWER = "lower"
DIRECTION_HIGHER = "higher"
CLAIM_DIRECTIONS: tuple[str, ...] = (DIRECTION_LOWER, DIRECTION_HIGHER)

#: Declared fit statuses; only ``FIT`` allows a prediction/claim statement.
FIT_OK = "FIT"
FIT_RANK_DEFICIENT = "RANK_DEFICIENT"
FIT_INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
FIT_STATUSES: tuple[str, ...] = (FIT_OK, FIT_RANK_DEFICIENT, FIT_INSUFFICIENT_DATA)

#: Declared variant scopes.
B_SCOPE_SHARED = "shared"
B_SCOPE_CLASS_GROUP = "class_group"
B_SCOPES: tuple[str, ...] = (B_SCOPE_SHARED, B_SCOPE_CLASS_GROUP)
SHARED_GROUP = "shared"

#: Declared improvement vocabulary (design §7 stop condition).
IMPROVEMENT = "IMPROVEMENT"
NO_IMPROVEMENT = "NO_IMPROVEMENT"

#: Declared observation-exclusion reasons.
EXCLUSION_UNANNOTATED = "unannotated_drug"
EXCLUSION_UNADJUDICATED = "unadjudicated_module_drug"
EXCLUSION_MISSING_AUC = "missing_auc_row"
EXCLUSION_FAILED_STR = "failed_str_profiling_row"
EXCLUSION_MISSING_CELL = "cell_line_without_molecular_inputs"
EXCLUSION_MISSING_DRUG = "drug_without_dose_response"
EXCLUSION_KINDS: tuple[str, ...] = (
    EXCLUSION_UNANNOTATED,
    EXCLUSION_UNADJUDICATED,
    EXCLUSION_MISSING_AUC,
    EXCLUSION_FAILED_STR,
    EXCLUSION_MISSING_CELL,
    EXCLUSION_MISSING_DRUG,
)

#: Declared claim reason vocabulary.
CLAIM_REASONS: frozenset[str] = frozenset(
    {
        "no_adjudicated_module_drug",
        "insufficient_mutant_cells",
        "insufficient_wild_type_cells",
        "insufficient_observations",
        "observed_effect_not_established",
        "predicted_effect_not_established",
        "observed_direction_opposite_expected",
        "predicted_direction_opposite_observed",
        "raw_scale_direction_disagrees",
        "observed_and_predicted_direction_agree",
        "observed_and_predicted_effect_established",
        "fit_refused",
        "control_fit_refused",
        "negative_controls_not_run",
    }
)

#: Prohibited claim categories for every payload of this module.
FORBIDDEN_CLAIMS: frozenset[str] = frozenset(
    {
        "time_resolved_dynamics",
        "causal_effect",
        "clinical_benefit",
        "absolute_concentration",
        "black_box_prediction",
        "per_cell_parameters",
    }
)

#: Import guard used by the offline verifier.
FORBIDDEN_NETWORK_MODULES: tuple[str, ...] = (
    "aiohttp",
    "ftplib",
    "http",
    "httpx",
    "requests",
    "socket",
    "smtplib",
    "urllib",
)

_BROAD_ID = re.compile(r"^BRD-[A-Za-z0-9][A-Za-z0-9-]{2,63}$")
_CELL_LINE_ID = re.compile(r"^ACH-[0-9]{6}$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_TEXT = re.compile(r"^[^\t\r\n]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

REPO_ROOT = Path(__file__).resolve().parents[2]
DRUG_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "stage_n_data" / "drugs"


def _fail(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    contract_fail(
        code,
        path if str(path).startswith("/") else "/" + str(path),
        expected,
        actual,
        stage="schema",
        object_ref=("stage_n_model",),
        remedy=remedy,
    )


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None,
          expected: str = "a non-empty string") -> str:
    if not isinstance(value, str) or not value:
        _fail("E-SCHEMA-001", path, expected, value)
    if pattern is not None and not pattern.fullmatch(value):
        _fail("E-SCHEMA-001", path, expected, value)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("E-NUM-001", path, "a finite real number", value)
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite real number", value)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("E-SCHEMA-001", path, "an integer", value)
    if value < minimum:
        _fail("E-SCHEMA-001", path, f"an integer >= {minimum}", value)
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail("E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value)
    return value


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "a mapping", type(value).__name__)
    return value


def _sequence(value: Any, path: str, *, minimum: int = 0) -> tuple[Any, ...]:
    if not isinstance(value, (tuple, list)):
        _fail("E-SCHEMA-001", path, "a tuple", type(value).__name__)
    if len(value) < minimum:
        _fail("E-SCHEMA-001", path, f"at least {minimum} items", len(value))
    return tuple(value)


def _plain(value: Any) -> Any:
    """Convert a frozen tree into JSON-serialisable plain data.

    Dataclasses are converted field by field; their ``to_dict`` methods are used
    explicitly where a canonical payload exists, so this helper never recurses
    through a ``to_dict`` that calls back into ``_plain``.
    """

    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _plain(getattr(value, item.name))
            for item in dataclass_fields(value)
        }
    return value


def _rng(seed: int, *parts: str) -> np.random.Generator:
    """Deterministic PCG64 stream keyed by ``(seed, parts...)``."""

    payload = "|".join((str(seed), *parts)).encode("utf-8")
    key = np.frombuffer(hashlib.sha256(payload).digest(), dtype=np.uint64)
    return np.random.Generator(np.random.PCG64(key))


def _clip(value: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(value, clip, 1.0 - clip)


def _apply_transform(transform: str, raw_auc: float) -> float:
    if transform == TRANSFORM_IDENTITY:
        value = float(raw_auc)
    elif transform == TRANSFORM_PRISM:
        raw = float(raw_auc)
        if raw <= 0.0:
            _fail("E-NUM-001", "transform/auc", "a positive PRISM AUC", raw_auc)
        value = raw / (1.0 + raw)
    else:
        _fail("E-SCHEMA-001", "transform", list(TRANSFORMS), transform)
        raise AssertionError("unreachable")
    if not 0.0 < value < 1.0:
        _fail(
            "E-NUM-001",
            "transform/response",
            "a response strictly inside (0, 1)",
            {"transform": transform, "raw_auc": raw_auc, "response": value},
            remedy="The declared link is bounded; the published AUC is monotone-mapped.",
        )
    return value


def _inverse_transform(transform: str, response: float) -> float:
    value = float(response)
    if not 0.0 < value < 1.0:
        _fail("E-NUM-001", "inverse_transform/response",
              "a response strictly inside (0, 1)", response)
    if transform == TRANSFORM_IDENTITY:
        return value
    if transform == TRANSFORM_PRISM:
        return value / (1.0 - value)
    _fail("E-SCHEMA-001", "transform", list(TRANSFORMS), transform)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Declared numeric budget


DEFAULT_SEED = 20261212
DEFAULT_VALIDATION_FRACTION = 0.25
DEFAULT_N_BOOTSTRAP = 500
DEFAULT_MIN_GROUP_CELLS = 2
DEFAULT_MIN_OBSERVATIONS = 8
DEFAULT_RESPONSE_CLIP = 1e-6
DEFAULT_CONTROL_SEED_OFFSET = 10_000


@dataclass(frozen=True)
class ModelConfig(FrozenSpec):
    """Declared numerical budget of one Stage N-2 run.

    The claim adjudication rule, the split policy and the aggregation policy are
    frozen module declarations, not per-run options; only the numerical budget
    is configurable (and it never changes a decision threshold).
    """

    schema: str = CONFIG_SCHEMA
    seed: int = DEFAULT_SEED
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP
    min_group_cells: int = DEFAULT_MIN_GROUP_CELLS
    min_observations: int = DEFAULT_MIN_OBSERVATIONS
    response_clip: float = DEFAULT_RESPONSE_CLIP
    control_seed_offset: int = DEFAULT_CONTROL_SEED_OFFSET

    def __post_init__(self) -> None:
        if self.schema != CONFIG_SCHEMA:
            _fail("E-SCHEMA-001", "config/schema", CONFIG_SCHEMA, self.schema)
        object.__setattr__(self, "seed", _integer(self.seed, "config/seed"))
        fraction = _number(self.validation_fraction, "config/validation_fraction")
        if not 0.0 < fraction < 1.0:
            _fail("E-NUM-001", "config/validation_fraction", "a value in (0, 1)", fraction)
        object.__setattr__(self, "validation_fraction", fraction)
        object.__setattr__(self, "n_bootstrap",
                           _integer(self.n_bootstrap, "config/n_bootstrap", minimum=20))
        object.__setattr__(self, "min_group_cells",
                           _integer(self.min_group_cells, "config/min_group_cells", minimum=2))
        object.__setattr__(self, "min_observations",
                           _integer(self.min_observations, "config/min_observations", minimum=2))
        clip = _number(self.response_clip, "config/response_clip")
        if not 0.0 < clip < 0.5:
            _fail("E-NUM-001", "config/response_clip", "a value in (0, 0.5)", clip)
        object.__setattr__(self, "response_clip", clip)
        object.__setattr__(self, "control_seed_offset",
                           _integer(self.control_seed_offset, "config/control_seed_offset"))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"config_digest": self.digest}


DEFAULT_CONFIG = ModelConfig()


# ---------------------------------------------------------------------------
# Declared model variants (frozen specifications, compared not cherry-picked)


@dataclass(frozen=True)
class ModelVariantSpec(FrozenSpec):
    """One declared model variant: the scope of the global pathway-input ``b``."""

    name: str
    description: str
    b_scope: str

    def __post_init__(self) -> None:
        _text(self.name, "variant/name")
        _text(self.description, "variant/description")
        if self.b_scope not in B_SCOPES:
            _fail("E-SCHEMA-001", "variant/b_scope", list(B_SCOPES), self.b_scope)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "b_scope": self.b_scope,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


MODEL_VARIANTS: tuple[ModelVariantSpec, ...] = (
    ModelVariantSpec(
        name="shared",
        description=(
            "one global pathway-input coefficient vector b across all RAF/MEK "
            "drugs (the design §3 first-version link)"
        ),
        b_scope=B_SCOPE_SHARED,
    ),
    ModelVariantSpec(
        name="class_specific",
        description=(
            "one pathway-input coefficient vector b per drug class group "
            "(RAF-only, MEK-only, dual RAF+MEK); the same frozen link and drugs"
        ),
        b_scope=B_SCOPE_CLASS_GROUP,
    ),
)
_VARIANT_BY_NAME: Mapping[str, ModelVariantSpec] = MappingProxyType(
    {variant.name: variant for variant in MODEL_VARIANTS}
)


def resolve_variant(variant: str | ModelVariantSpec) -> ModelVariantSpec:
    """Return a declared variant by name or spec; unknown variants are rejected."""

    if isinstance(variant, ModelVariantSpec):
        if variant.name not in _VARIANT_BY_NAME:
            _fail("E-MAP-001", "variant/name", sorted(_VARIANT_BY_NAME), variant.name)
        return _VARIANT_BY_NAME[variant.name]
    if not isinstance(variant, str) or variant not in _VARIANT_BY_NAME:
        _fail("E-MAP-001", "variant", sorted(_VARIANT_BY_NAME), variant)
    return _VARIANT_BY_NAME[variant]


# ---------------------------------------------------------------------------
# Declared literature claims (frozen before any fit)


@dataclass(frozen=True)
class ClaimSpec(FrozenSpec):
    """One frozen Stage N-2 literature claim."""

    claim_id: str
    gene: str
    drug_classes: tuple[str, ...]
    expected_direction: str
    description: str

    def __post_init__(self) -> None:
        _text(self.claim_id, "claim/claim_id")
        if self.gene not in HOTSPOT_GENES:
            _fail("E-MAP-001", "claim/gene", list(HOTSPOT_GENES), self.gene)
        classes = _sequence(self.drug_classes, "claim/drug_classes", minimum=1)
        for item in classes:
            if item not in MODULE_CLASSES:
                _fail("E-MAP-001", "claim/drug_classes", list(MODULE_CLASSES), item)
        if tuple(sorted(set(classes))) != tuple(sorted(classes)):
            _fail("E-SCHEMA-001", "claim/drug_classes", "unique drug classes", classes)
        if self.expected_direction not in CLAIM_DIRECTIONS:
            _fail("E-SCHEMA-001", "claim/expected_direction",
                  list(CLAIM_DIRECTIONS), self.expected_direction)
        _text(self.description, "claim/description")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "gene": self.gene,
            "drug_classes": list(self.drug_classes),
            "expected_direction": self.expected_direction,
            "description": self.description,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


CLAIM_SPECS: tuple[ClaimSpec, ...] = (
    ClaimSpec(
        claim_id="N-C01",
        gene="BRAF",
        drug_classes=(RAF_INHIBITOR, MEK_INHIBITOR),
        expected_direction=DIRECTION_LOWER,
        description=(
            "BRAF hotspot mutation lowers the response (published AUC) to RAF "
            "and MEK inhibitors relative to BRAF-wild-type cell lines"
        ),
    ),
    ClaimSpec(
        claim_id="N-C02",
        gene="KRAS",
        drug_classes=(MEK_INHIBITOR,),
        expected_direction=DIRECTION_LOWER,
        description=(
            "KRAS hotspot mutation lowers the response (published AUC) to MEK "
            "inhibitors relative to KRAS-wild-type cell lines"
        ),
    ),
    ClaimSpec(
        claim_id="N-C03",
        gene="NRAS",
        drug_classes=(MEK_INHIBITOR,),
        expected_direction=DIRECTION_LOWER,
        description=(
            "NRAS hotspot mutation lowers the response (published AUC) to MEK "
            "inhibitors relative to NRAS-wild-type cell lines"
        ),
    ),
)


# ---------------------------------------------------------------------------
# Frozen dataset objects


@dataclass(frozen=True)
class CellLineInputs(FrozenSpec):
    """Declared molecular inputs of one cell line (raw values, never fitted)."""

    profile: CellLineProfile
    hotspot_variants: Mapping[str, tuple[str, ...]]
    expression_log2: Mapping[str, float | None]

    def __post_init__(self) -> None:
        if not isinstance(self.profile, CellLineProfile):
            _fail("E-SCHEMA-001", "cell/profile", "a CellLineProfile",
                  type(self.profile).__name__)
        super().__post_init__()
        variants = _mapping(self.hotspot_variants, "cell/hotspot_variants")
        unknown = set(variants) - set(HOTSPOT_GENES)
        if unknown:
            _fail("E-MAP-001", "cell/hotspot_variants", list(HOTSPOT_GENES), sorted(unknown))
        from .stage_n_pathways import is_hotspot_variant  # local import: frozen rule

        ordered: dict[str, tuple[str, ...]] = {}
        for gene in HOTSPOT_GENES:
            if gene not in variants:
                continue
            values = _sequence(variants[gene], f"cell/hotspot_variants/{gene}", minimum=1)
            for value in values:
                _text(value, f"cell/hotspot_variants/{gene}")
                if not is_hotspot_variant(gene, value):
                    _fail("E-EVIDENCE-001", f"cell/hotspot_variants/{gene}",
                          "a declared hotspot variant", value,
                          remedy="Non-hotspot calls never enter the activity link.")
            tuples = tuple(sorted(values))
            if len(set(tuples)) != len(tuples):
                _fail("E-MAP-001", f"cell/hotspot_variants/{gene}", "unique variants", values)
            ordered[gene] = tuples
        object.__setattr__(self, "hotspot_variants", MappingProxyType(ordered))
        expression = _mapping(self.expression_log2, "cell/expression_log2")
        if set(expression) != set(EXPRESSION_GENES):
            _fail("E-MAP-001", "cell/expression_log2", list(EXPRESSION_GENES),
                  sorted(expression))
        values_out: dict[str, float | None] = {}
        for gene in EXPRESSION_GENES:
            value = expression[gene]
            values_out[gene] = None if value is None else _number(
                value, f"cell/expression_log2/{gene}")
        object.__setattr__(self, "expression_log2", MappingProxyType(values_out))

    @property
    def depmap_id(self) -> str:
        return self.profile.depmap_id

    def hotspot_call(self, gene: str) -> bool:
        return gene in self.hotspot_variants

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "hotspot_variants": {
                gene: list(values) for gene, values in self.hotspot_variants.items()
            },
            "expression_log2": dict(self.expression_log2),
        }


@dataclass(frozen=True)
class ModelDrug(FrozenSpec):
    """One adjudicated RAF/MEK module drug (fitted drug-level parameters)."""

    broad_id: str
    name: str
    classes: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.broad_id, "drug/broad_id", pattern=_BROAD_ID)
        _text(self.name, "drug/name")
        classes = _sequence(self.classes, "drug/classes", minimum=1)
        for item in classes:
            if item not in MODULE_CLASSES:
                _fail("E-MAP-001", "drug/classes", list(MODULE_CLASSES), item)
        ordered = tuple(item for item in MODULE_CLASSES if item in set(classes))
        if ordered != classes:
            _fail("E-SCHEMA-001", "drug/classes", "canonical MODULE_CLASSES order", classes)
        super().__post_init__()

    @property
    def group(self) -> str:
        return "+".join(self.classes)

    def to_dict(self) -> dict[str, Any]:
        return {"broad_id": self.broad_id, "name": self.name, "classes": list(self.classes)}


@dataclass(frozen=True)
class UnadjudicatedDrug(FrozenSpec):
    """One classified module drug with no usable dose-response data (design §7)."""

    broad_id: str
    name: str
    classes: tuple[str, ...]
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.broad_id, "unadjudicated/broad_id", pattern=_BROAD_ID)
        _text(self.name, "unadjudicated/name")
        classes = _sequence(self.classes, "unadjudicated/classes", minimum=1)
        for item in classes:
            if item not in MODULE_CLASSES:
                _fail("E-MAP-001", "unadjudicated/classes", list(MODULE_CLASSES), item)
        reasons = _sequence(self.reasons, "unadjudicated/reasons", minimum=1)
        for reason in reasons:
            _text(reason, "unadjudicated/reasons")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "name": self.name,
            "classes": list(self.classes),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ObservationExclusion(FrozenSpec):
    """One audited exclusion count: nothing is silently dropped."""

    kind: str
    count: int
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in EXCLUSION_KINDS:
            _fail("E-SCHEMA-001", "exclusion/kind", list(EXCLUSION_KINDS), self.kind)
        _integer(self.count, "exclusion/count", minimum=1)
        if not isinstance(self.detail, str):
            _fail("E-SCHEMA-001", "exclusion/detail", "a string", self.detail)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "count": self.count, "detail": self.detail}


@dataclass(frozen=True)
class CellDrugObservation(FrozenSpec):
    """One aggregated cell-drug response (declared median over screen rows)."""

    depmap_id: str
    broad_id: str
    response: float
    raw_auc: float
    n_screen_rows: int
    screen_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.depmap_id, "observation/depmap_id", pattern=_CELL_LINE_ID)
        _text(self.broad_id, "observation/broad_id", pattern=_BROAD_ID)
        response = _number(self.response, "observation/response")
        if not 0.0 < response < 1.0:
            _fail("E-NUM-001", "observation/response", "a value in (0, 1)", response)
        raw = _number(self.raw_auc, "observation/raw_auc")
        if raw <= 0.0:
            _fail("E-NUM-001", "observation/raw_auc", "a positive AUC", raw)
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "raw_auc", raw)
        _integer(self.n_screen_rows, "observation/n_screen_rows", minimum=1)
        screens = _sequence(self.screen_ids, "observation/screen_ids", minimum=1)
        for item in screens:
            _text(item, "observation/screen_ids")
        if tuple(sorted(set(screens))) != tuple(sorted(screens)):
            _fail("E-MAP-001", "observation/screen_ids", "unique sorted screen ids", screens)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "broad_id": self.broad_id,
            "response": self.response,
            "raw_auc": self.raw_auc,
            "n_screen_rows": self.n_screen_rows,
            "screen_ids": list(self.screen_ids),
        }


@dataclass(frozen=True)
class ModelDataset(FrozenSpec):
    """Frozen fit-ready dataset: declared molecular inputs, drugs and responses."""

    schema: str
    source_kind: str
    transform: str
    cells: tuple[CellLineInputs, ...]
    drugs: tuple[ModelDrug, ...]
    unadjudicated: tuple[UnadjudicatedDrug, ...]
    observations: tuple[CellDrugObservation, ...]
    excluded: tuple[ObservationExclusion, ...]
    source_summary: Mapping[str, Any]
    content_digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != DATASET_SCHEMA:
            _fail("E-SCHEMA-001", "dataset/schema", DATASET_SCHEMA, self.schema)
        if self.source_kind not in SOURCE_KINDS:
            _fail("E-SCHEMA-001", "dataset/source_kind", list(SOURCE_KINDS), self.source_kind)
        if self.transform not in TRANSFORMS:
            _fail("E-SCHEMA-001", "dataset/transform", list(TRANSFORMS), self.transform)
        cells = _sequence(self.cells, "dataset/cells", minimum=1)
        for item in cells:
            if not isinstance(item, CellLineInputs):
                _fail("E-SCHEMA-001", "dataset/cells", "CellLineInputs",
                      type(item).__name__)
        cell_ids = tuple(item.depmap_id for item in cells)
        if len(set(cell_ids)) != len(cell_ids):
            _fail("E-MAP-001", "dataset/cells", "unique cell-line ids", cell_ids)
        if tuple(sorted(cell_ids)) != cell_ids:
            _fail("E-SCHEMA-001", "dataset/cells", "ascending cell-line order", cell_ids)
        drugs = _sequence(self.drugs, "dataset/drugs", minimum=1)
        for item in drugs:
            if not isinstance(item, ModelDrug):
                _fail("E-SCHEMA-001", "dataset/drugs", "ModelDrug", type(item).__name__)
        drug_ids = tuple(item.broad_id for item in drugs)
        if len(set(drug_ids)) != len(drug_ids):
            _fail("E-MAP-001", "dataset/drugs", "unique broad_id values", drug_ids)
        if tuple(sorted(drug_ids)) != drug_ids:
            _fail("E-SCHEMA-001", "dataset/drugs", "ascending broad_id order", drug_ids)
        unadjudicated_ids = tuple(item.broad_id for item in self.unadjudicated)
        if set(unadjudicated_ids) & set(drug_ids):
            _fail("E-MAP-001", "dataset/unadjudicated", "disjoint from adjudicated drugs",
                  sorted(set(unadjudicated_ids) & set(drug_ids)))
        if tuple(sorted(unadjudicated_ids)) != unadjudicated_ids:
            _fail("E-SCHEMA-001", "dataset/unadjudicated", "ascending broad_id order",
                  unadjudicated_ids)
        observations = _sequence(self.observations, "dataset/observations", minimum=1)
        keys = tuple((item.depmap_id, item.broad_id) for item in observations)
        if len(set(keys)) != len(keys):
            _fail("E-MAP-001", "dataset/observations", "unique (cell, drug) rows", keys)
        if tuple(sorted(keys)) != keys:
            _fail("E-SCHEMA-001", "dataset/observations", "sorted (cell, drug) order", keys)
        known_cells = set(cell_ids)
        known_drugs = set(drug_ids)
        for item in observations:
            if item.depmap_id not in known_cells:
                _fail("E-MAP-001", "dataset/observations/depmap_id",
                      "a declared cell line", item.depmap_id)
            if item.broad_id not in known_drugs:
                _fail("E-MAP-001", "dataset/observations/broad_id",
                      "a declared adjudicated drug", item.broad_id)
            expected = _apply_transform(self.transform, item.raw_auc)
            if abs(expected - item.response) > 1e-9:
                _fail("E-REF-001", "dataset/observations/response",
                      expected, item.response,
                      remedy="The declared transform binds response to raw AUC.")
        excluded = _sequence(self.excluded, "dataset/excluded")
        for item in excluded:
            if not isinstance(item, ObservationExclusion):
                _fail("E-SCHEMA-001", "dataset/excluded", "ObservationExclusion",
                      type(item).__name__)
        summary = _mapping(self.source_summary, "dataset/source_summary")
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "source_kind": self.source_kind,
            "transform": self.transform,
            "cells": [item.to_dict() for item in self.cells],
            "drugs": [item.to_dict() for item in self.drugs],
            "unadjudicated": [item.to_dict() for item in self.unadjudicated],
            "observations": [item.to_dict() for item in self.observations],
            "excluded": [item.to_dict() for item in self.excluded],
            "source_summary": _plain(self.source_summary),
        }
        computed = stable_digest(payload)
        if self.content_digest and self.content_digest != computed:
            _fail("E-REF-001", "dataset/content_digest", computed, self.content_digest)
        object.__setattr__(self, "content_digest", computed)

    @property
    def digest(self) -> str:
        return self.content_digest

    @property
    def cell_line_ids(self) -> tuple[str, ...]:
        return tuple(cell.depmap_id for cell in self.cells)

    @property
    def drug_ids(self) -> tuple[str, ...]:
        return tuple(drug.broad_id for drug in self.drugs)

    @property
    def cell_map(self) -> Mapping[str, CellLineInputs]:
        return MappingProxyType({cell.depmap_id: cell for cell in self.cells})

    @property
    def drug_map(self) -> Mapping[str, ModelDrug]:
        return MappingProxyType({drug.broad_id: drug for drug in self.drugs})

    @property
    def observation_map(self) -> Mapping[tuple[str, str], CellDrugObservation]:
        return MappingProxyType(
            {(item.depmap_id, item.broad_id): item for item in self.observations}
        )

    def labels(self) -> Mapping[str, Mapping[str, bool]]:
        """Return ``cell -> hotspot gene -> bool`` (claim grouping labels)."""

        return MappingProxyType(
            {
                cell.depmap_id: MappingProxyType(
                    {gene: cell.hotspot_call(gene) for gene in HOTSPOT_GENES}
                )
                for cell in self.cells
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_kind": self.source_kind,
            "transform": self.transform,
            "transform_formula": TRANSFORM_FORMULAS[self.transform],
            "cells": [item.to_dict() for item in self.cells],
            "drugs": [item.to_dict() for item in self.drugs],
            "unadjudicated": [item.to_dict() for item in self.unadjudicated],
            "observations": [item.to_dict() for item in self.observations],
            "excluded": [item.to_dict() for item in self.excluded],
            "source_summary": _plain(self.source_summary),
            "content_digest": self.content_digest,
        }


def build_model_dataset(
    cells: Sequence[CellLineInputs],
    drugs: Sequence[ModelDrug],
    observations: Sequence[CellDrugObservation],
    *,
    transform: str,
    source_kind: str,
    unadjudicated: Sequence[UnadjudicatedDrug] = (),
    excluded: Sequence[ObservationExclusion] = (),
    source_summary: Mapping[str, Any] | None = None,
) -> ModelDataset:
    """Freeze a fit-ready dataset from declared parts (sorted, validated)."""

    cell_rows = tuple(sorted(cells, key=lambda item: item.depmap_id))
    drug_rows = tuple(sorted(drugs, key=lambda item: item.broad_id))
    unadjudicated_rows = tuple(
        sorted(unadjudicated, key=lambda item: item.broad_id)
    )
    observation_rows = tuple(
        sorted(observations, key=lambda item: (item.depmap_id, item.broad_id))
    )
    excluded_rows = tuple(
        sorted(excluded, key=lambda item: (item.kind, item.detail, item.count))
    )
    summary = MappingProxyType(dict(source_summary or {}))
    return ModelDataset(
        schema=DATASET_SCHEMA,
        source_kind=source_kind,
        transform=transform,
        cells=cell_rows,
        drugs=drug_rows,
        unadjudicated=unadjudicated_rows,
        observations=observation_rows,
        excluded=excluded_rows,
        source_summary=summary,
    )


# ---------------------------------------------------------------------------
# Fixture path: the committed N-1 synthetic fixture (offline, no real bytes)


def _read_fixture_expression_tsv(directory: Path) -> tuple[ExpressionRecord, ...]:
    """Read raw fixture expression values; shape and semantics are strict.

    The committed pathway fixture is the only source of *raw* log2 expression in
    the repository (the N-1 feature dataset exposes cohort z-scores only).  This
    reader is declared and is cross-checked against the N-1 full-cohort z-scores
    in :func:`load_fixture_dataset`, so the train-fold rule cannot drift from
    the N-1 rule unnoticed.
    """

    import csv

    path = Path(directory) / "expression.tsv"
    if not path.is_file():
        _fail("E-REF-001", "fixture/expression.tsv", "an existing member file", str(path))
    text = path.read_text(encoding="utf-8")
    if "\r" in text:
        _fail("E-SCHEMA-001", "fixture/expression.tsv", "LF line endings only", "CR")
    if not text.endswith("\n"):
        _fail("E-SCHEMA-001", "fixture/expression.tsv", "a trailing newline", "none")
    rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    if not rows:
        _fail("E-SCHEMA-001", "fixture/expression.tsv", "a header row", 0)
    expected_header = ["cell_line", "gene", "log2_expression"]
    if rows[0] != expected_header:
        _fail("E-SCHEMA-001", "fixture/expression.tsv/header", expected_header, rows[0])
    records: list[ExpressionRecord] = []
    for offset, row in enumerate(rows[1:], start=2):
        if len(row) != 3:
            _fail("E-SCHEMA-001", f"fixture/expression.tsv/row[{offset}]",
                  "3 columns", len(row))
        cell_line, gene, token = row
        if token == "NA":
            value: float | None = None
        else:
            try:
                value = float(token)
            except ValueError:
                _fail("E-NUM-001", f"fixture/expression.tsv/row[{offset}]/log2_expression",
                      "a finite number or NA", token)
                raise AssertionError("unreachable") from None
            if not math.isfinite(value):
                _fail("E-NUM-001", f"fixture/expression.tsv/row[{offset}]/log2_expression",
                      "a finite number", token)
        records.append(
            ExpressionRecord(cell_line=cell_line, gene=gene, log2_expression=value)
        )
    return tuple(records)


def _cross_check_fixture_zscores(
    feature_dataset: Any,
    profiles: tuple[CellLineProfile, ...],
    expression: tuple[ExpressionRecord, ...],
) -> None:
    """Verify the declared full-cohort z rule reproduces the N-1 feature dataset."""

    recomputed = compute_expression_zscores(profiles, expression)
    for feature in feature_dataset.features:
        expected = feature.expression_z
        actual = recomputed[feature.depmap_id]
        for gene in EXPRESSION_GENES:
            left = expected[gene]
            right = actual[gene]
            if left is None or right is None:
                if left is not None or right is not None:
                    _fail("E-REF-001", f"fixture/expression_z/{feature.depmap_id}/{gene}",
                          left, right,
                          remedy="Raw fixture expression and the N-1 z-score rule disagree.")
                continue
            if abs(float(left) - float(right)) > 1e-9:
                _fail("E-REF-001", f"fixture/expression_z/{feature.depmap_id}/{gene}",
                      left, right,
                      remedy="Raw fixture expression and the N-1 z-score rule disagree.")


def _cell_inputs_from_feature_dataset(
    feature_dataset: Any,
    expression: tuple[ExpressionRecord, ...],
) -> tuple[CellLineInputs, ...]:
    raw: dict[tuple[str, str], float | None] = {
        (record.cell_line, record.gene): record.log2_expression for record in expression
    }
    features = {feature.depmap_id: feature for feature in feature_dataset.features}
    cells: list[CellLineInputs] = []
    for profile in feature_dataset.cell_lines:
        feature = features[profile.depmap_id]
        cells.append(
            CellLineInputs(
                profile=profile,
                hotspot_variants={
                    gene: tuple(feature.hotspot_variants[gene])
                    for gene in HOTSPOT_GENES
                    if gene in feature.hotspot_variants
                },
                expression_log2={
                    gene: raw[(profile.depmap_id, gene)] for gene in EXPRESSION_GENES
                },
            )
        )
    return tuple(cells)


def _aggregate_dose_response(
    dose_response: DoseResponseTable,
    *,
    module_drugs: tuple[Any, ...],
    cell_ids: set[str],
    transform: str,
) -> tuple[tuple[CellDrugObservation, ...], tuple[ObservationExclusion, ...]]:
    """Aggregate screen rows to one cell-drug response by the declared median."""

    adjudicated = {drug.broad_id for drug in module_drugs if drug.summary is not None}
    by_pair: dict[tuple[str, str], list[tuple[float, str]]] = {}
    missing_auc = 0
    failed_str = 0
    for record in dose_response.records:
        if record.broad_id not in adjudicated:
            continue
        if record.depmap_id not in cell_ids:
            continue
        if not record.passed_str_profiling:
            failed_str += 1
            continue
        if record.auc is None:
            missing_auc += 1
            continue
        by_pair.setdefault((record.depmap_id, record.broad_id), []).append(
            (float(record.auc), record.screen_id)
        )
    observations: list[CellDrugObservation] = []
    for (cell, broad_id), rows in sorted(by_pair.items()):
        values = np.asarray([value for value, _screen in rows], dtype=np.float64)
        median = float(np.median(values))
        observations.append(
            CellDrugObservation(
                depmap_id=cell,
                broad_id=broad_id,
                response=_apply_transform(transform, median),
                raw_auc=median,
                n_screen_rows=len(rows),
                screen_ids=tuple(sorted({screen for _value, screen in rows})),
            )
        )
    excluded: list[ObservationExclusion] = []
    if failed_str:
        excluded.append(ObservationExclusion(
            kind=EXCLUSION_FAILED_STR, count=failed_str,
            detail="module drug rows that failed STR profiling",
        ))
    if missing_auc:
        excluded.append(ObservationExclusion(
            kind=EXCLUSION_MISSING_AUC, count=missing_auc,
            detail="module drug rows with a missing published AUC",
        ))
    return tuple(observations), tuple(excluded)


def load_fixture_dataset(
    pathway_directory: str | Path = PATHWAY_FIXTURE_DIR,
    drug_directory: str | Path = DRUG_FIXTURE_DIR,
) -> ModelDataset:
    """Load the committed N-1 synthetic fixtures through the N-1 loaders.

    The raw expression member is read by this module only to support
    train-fold-only z-scores; the resulting full-cohort z-scores are verified
    against the N-1 feature dataset before any fit.  No real PRISM/DepMap bytes
    are read and no network access is possible.
    """

    feature_dataset = load_feature_fixture(pathway_directory)
    drug_dataset = load_drug_fixture(drug_directory)
    expression = _read_fixture_expression_tsv(Path(pathway_directory))
    _cross_check_fixture_zscores(feature_dataset, feature_dataset.cell_lines, expression)
    cells = _cell_inputs_from_feature_dataset(feature_dataset, expression)
    module_table = drug_dataset.module_drugs
    adjudicated_drugs = tuple(
        ModelDrug(
            broad_id=drug.broad_id,
            name=drug.annotation.name,
            classes=tuple(drug.classification.classes),
        )
        for drug in module_table.drugs
        if drug.adjudication == ADJUDICATED and drug.summary is not None
    )
    unadjudicated_drugs = tuple(
        UnadjudicatedDrug(
            broad_id=drug.broad_id,
            name=drug.annotation.name,
            classes=tuple(drug.classification.classes),
            reasons=tuple(drug.reasons),
        )
        for drug in module_table.unadjudicated
    )
    observations, excluded = _aggregate_dose_response(
        drug_dataset.dose_response,
        module_drugs=module_table.drugs,
        cell_ids=set(feature_dataset.cell_line_ids),
        transform=TRANSFORM_IDENTITY,
    )
    excluded = excluded + (
        (ObservationExclusion(
            kind=EXCLUSION_UNADJUDICATED,
            count=len(unadjudicated_drugs),
            detail="classified RAF/MEK drugs with no usable dose-response data",
        ),) if unadjudicated_drugs else ()
    )
    summary = {
        "pathway_fixture_digest": feature_dataset.fixture_manifest_digest,
        "drug_fixture_digest": drug_dataset.fixture_manifest_digest,
        "feature_dataset_digest": feature_dataset.digest,
        "drug_dataset_digest": drug_dataset.digest,
        "dose_response_rows": len(drug_dataset.dose_response.records),
        "module_drugs": len(module_table.drugs),
        "adjudicated_module_drugs": len(adjudicated_drugs),
        "unadjudicated_module_drugs": len(unadjudicated_drugs),
        "cell_lines": len(cells),
        "cell_drug_pairs": len(observations),
        "aggregation_policy": "median_over_passed_str_profiling_rows",
        "real_data": False,
        "network_used": False,
    }
    return build_model_dataset(
        cells,
        adjudicated_drugs,
        observations,
        transform=TRANSFORM_IDENTITY,
        source_kind=SOURCE_SYNTHETIC_FIXTURE,
        unadjudicated=unadjudicated_drugs,
        excluded=excluded,
        source_summary=summary,
    )


# ---------------------------------------------------------------------------
# Synthetic generator: declared truth for recovery and negative-control tests


#: Declared synthetic genotype categories and variants.
_SYNTHETIC_GENOTYPES: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "none": {},
        "BRAF": {"BRAF": ("p.V600E",)},
        "KRAS": {"KRAS": ("p.G12D",)},
        "NRAS": {"NRAS": ("p.Q61R",)},
    }
)
_SYNTHETIC_GENOTYPE_SHARES: tuple[tuple[str, float], ...] = (
    ("none", 0.52),
    ("BRAF", 0.20),
    ("KRAS", 0.20),
    ("NRAS", 0.08),
)
#: Declared synthetic expression z truth (well inside the N-1 fit bounds).
_SYNTHETIC_EXPRESSION_EFFECTS: Mapping[str, float] = MappingProxyType(
    {
        "EGFR": 0.10,
        "RAF1": 0.07,
        "MAP2K1": 0.055,
        "MAPK1": 0.03,
        "MAPK3": -0.02,
        "DUSP6": 0.09,
    }
)
#: Declared class-specific synthetic truth: BRAF addiction hits both classes,
#: KRAS/NRAS resistance acts on MEK inhibition (design §5 literature claims).
_SYNTHETIC_CLASS_TRUTH: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        RAF_INHIBITOR: MappingProxyType(
            {"BRAF": -1.30, "KRAS": -0.10, "NRAS": -0.15}
        ),
        MEK_INHIBITOR: MappingProxyType(
            {"BRAF": -1.20, "KRAS": -1.35, "NRAS": -1.30}
        ),
    }
)
_SYNTHETIC_SHARED_TRUTH: Mapping[str, float] = MappingProxyType(
    {"BRAF": -1.20, "KRAS": -0.70, "NRAS": -0.80}
)


@dataclass(frozen=True)
class SyntheticConfig(FrozenSpec):
    """Declared synthetic data generator budget (truth is frozen, not fitted)."""

    schema: str = CONFIG_SCHEMA
    seed: int = 20261213
    n_cells: int = 200
    n_raf_drugs: int = 7
    n_mek_drugs: int = 7
    noise_sigma: float = 0.12
    class_specific_truth: bool = True
    expression_mean: float = 6.0
    expression_sd: float = 1.0

    def __post_init__(self) -> None:
        if self.schema != CONFIG_SCHEMA:
            _fail("E-SCHEMA-001", "synthetic/schema", CONFIG_SCHEMA, self.schema)
        object.__setattr__(self, "seed", _integer(self.seed, "synthetic/seed"))
        object.__setattr__(self, "n_cells",
                           _integer(self.n_cells, "synthetic/n_cells", minimum=8))
        object.__setattr__(self, "n_raf_drugs",
                           _integer(self.n_raf_drugs, "synthetic/n_raf_drugs", minimum=1))
        object.__setattr__(self, "n_mek_drugs",
                           _integer(self.n_mek_drugs, "synthetic/n_mek_drugs", minimum=1))
        sigma = _number(self.noise_sigma, "synthetic/noise_sigma")
        if sigma <= 0.0:
            _fail("E-NUM-001", "synthetic/noise_sigma", "a positive value", sigma)
        object.__setattr__(self, "noise_sigma", sigma)
        if not isinstance(self.class_specific_truth, bool):
            _fail("E-SCHEMA-001", "synthetic/class_specific_truth", "a boolean",
                  self.class_specific_truth)
        mean = _number(self.expression_mean, "synthetic/expression_mean")
        sd = _number(self.expression_sd, "synthetic/expression_sd")
        if sd <= 0.0:
            _fail("E-NUM-001", "synthetic/expression_sd", "a positive value", sd)
        object.__setattr__(self, "expression_mean", mean)
        object.__setattr__(self, "expression_sd", sd)
        super().__post_init__()


def _synthetic_genotype_assignment(
    config: SyntheticConfig,
) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    remaining = config.n_cells
    for index, (name, share) in enumerate(_SYNTHETIC_GENOTYPE_SHARES):
        if index == len(_SYNTHETIC_GENOTYPE_SHARES) - 1:
            count = remaining
        else:
            count = int(round(share * config.n_cells))
            count = min(count, remaining)
        counts[name] = count
        remaining -= count
    labels: list[str] = []
    for name, _share in _SYNTHETIC_GENOTYPE_SHARES:
        labels.extend([name] * counts[name])
    rng = _rng(config.seed, "synthetic", "genotypes")
    order = rng.permutation(len(labels))
    return tuple(labels[index] for index in order)


def _synthetic_drugs(config: SyntheticConfig) -> tuple[tuple[ModelDrug, float], ...]:
    rng = _rng(config.seed, "synthetic", "drugs")
    entries: list[tuple[ModelDrug, float]] = []
    for index in range(config.n_raf_drugs):
        entries.append((
            ModelDrug(
                broad_id=f"BRD-N2SYNRAF{index:03d}-001-01-1",
                name=f"syn-raf-inhibitor-{index + 1}",
                classes=(RAF_INHIBITOR,),
            ),
            -(1.9 + 0.12 * index + float(rng.normal(0.0, 0.05))),
        ))
    for index in range(config.n_mek_drugs):
        entries.append((
            ModelDrug(
                broad_id=f"BRD-N2SYNMEK{index:03d}-001-01-1",
                name=f"syn-mek-inhibitor-{index + 1}",
                classes=(MEK_INHIBITOR,),
            ),
            -(1.7 + 0.10 * index + float(rng.normal(0.0, 0.05))),
        ))
    return tuple(entries)


def _synthetic_activity(
    genotype: str,
    expression_z: Mapping[str, float],
    *,
    class_key: str,
    truth: Mapping[str, Mapping[str, float]] | Mapping[str, float],
) -> float:
    if class_key == SHARED_GROUP:
        mutation_truth = truth  # shared truth mapping
    else:
        mutation_truth = truth[class_key]  # type: ignore[index]
    log_activity = B_INTERCEPT_GAUGE
    if genotype != "none":
        log_activity += float(mutation_truth[genotype])  # type: ignore[index]
    for gene, effect in _SYNTHETIC_EXPRESSION_EFFECTS.items():
        log_activity += effect * float(expression_z[gene])
    return log_activity


def simulate_synthetic_dataset(
    config: SyntheticConfig | None = None,
) -> ModelDataset:
    """Generate a deterministic declared-truth synthetic dataset (no files).

    The generator declares its truth in ``source_summary['truth']`` (never
    fitted): class-specific BRAF/KRAS/NRAS effects on the two drug classes, the
    expression effects, the drug log-potencies, the noise scale and the
    genotype shares.  It is the recovery/negative-control substrate of the
    offline tests and verifier.
    """

    generator = config or SyntheticConfig()
    genotypes = _synthetic_genotype_assignment(generator)
    rng = _rng(generator.seed, "synthetic", "cells")
    cells: list[CellLineInputs] = []
    expression_z_by_cell: dict[str, Mapping[str, float]] = {}
    for index, genotype in enumerate(genotypes):
        cell_id = f"ACH-9{index + 1:05d}"
        variants: dict[str, tuple[str, ...]] = dict(_SYNTHETIC_GENOTYPES[genotype])
        raw: dict[str, float] = {
            gene: float(generator.expression_mean + generator.expression_sd * rng.normal())
            for gene in EXPRESSION_GENES
        }
        cells.append(
            CellLineInputs(
                profile=CellLineProfile(
                    depmap_id=cell_id,
                    ccle_name=f"SYN_{index + 1:04d}",
                    tissue="synthetic_tissue",
                    lineage="synthetic_lineage",
                ),
                hotspot_variants={gene: tuple(values) for gene, values in variants.items()},
                expression_log2=raw,
            )
        )
        expression_z_by_cell[cell_id] = MappingProxyType(
            {
                gene: (raw[gene] - generator.expression_mean) / generator.expression_sd
                for gene in ACTIVITY_EXPRESSION_GENES
            }
        )
    truth = _SYNTHETIC_CLASS_TRUTH if generator.class_specific_truth else _SYNTHETIC_SHARED_TRUTH
    drugs: list[ModelDrug] = []
    observations: list[CellDrugObservation] = []
    for drug, log_potency in _synthetic_drugs(generator):
        class_key = drug.group if generator.class_specific_truth else SHARED_GROUP
        if not generator.class_specific_truth and drug.classes == (
            RAF_INHIBITOR, MEK_INHIBITOR,
        ):  # pragma: no cover - no dual synthetic drug exists
            class_key = SHARED_GROUP
        drugs.append(drug)
        for cell, genotype in zip(cells, genotypes):
            log_activity = _synthetic_activity(
                genotype,
                expression_z_by_cell[cell.depmap_id],
                class_key=class_key,
                truth=truth,
            )
            argument = DRUG_OFFSET_GAUGE + log_activity - log_potency
            noise = float(rng.normal(0.0, generator.noise_sigma))
            response = float(1.0 / (1.0 + math.exp(-(argument + noise)))) if (
                argument + noise
            ) >= 0.0 else float(
                math.exp(argument + noise) / (1.0 + math.exp(argument + noise))
            )
            response = min(max(response, 1e-6), 1.0 - 1e-6)
            observations.append(
                CellDrugObservation(
                    depmap_id=cell.depmap_id,
                    broad_id=drug.broad_id,
                    response=response,
                    raw_auc=response,
                    n_screen_rows=1,
                    screen_ids=("SYN_SCREEN",),
                )
            )
    truth_payload: dict[str, Any] = {
        "generator": "simulate_synthetic_dataset",
        "seed": generator.seed,
        "noise_sigma": generator.noise_sigma,
        "class_specific_truth": generator.class_specific_truth,
        "genotypes": list(_SYNTHETIC_GENOTYPE_SHARES),
        "expression_effects": dict(_SYNTHETIC_EXPRESSION_EFFECTS),
        "mutation_truth": (
            {group: dict(values) for group, values in _SYNTHETIC_CLASS_TRUTH.items()}
            if generator.class_specific_truth else dict(_SYNTHETIC_SHARED_TRUTH)
        ),
        "drug_log_potencies": {
            drug.broad_id: float(log_potency) for drug, log_potency in _synthetic_drugs(generator)
        },
        "response_transform": TRANSFORM_IDENTITY,
        "declared_bounds": {"mutation_effect": [-5.0, 5.0], "expression_effect": [-5.0, 5.0]},
    }
    summary = {
        "synthetic_truth": truth_payload,
        "cell_lines": len(cells),
        "drugs": len(drugs),
        "cell_drug_pairs": len(observations),
        "real_data": False,
        "network_used": False,
        "aggregation_policy": "one_synthetic_row_per_pair",
    }
    return build_model_dataset(
        cells,
        drugs,
        observations,
        transform=TRANSFORM_IDENTITY,
        source_kind=SOURCE_SYNTHETIC_GENERATED,
        source_summary=summary,
    )


# ---------------------------------------------------------------------------
# Declared cell-line-grouped, genotype-stratified 75/25 split


@dataclass(frozen=True)
class StratumAllocation(FrozenSpec):
    """One genotype stratum of the declared split."""

    key: str
    n_cells: int
    n_validation: int

    def __post_init__(self) -> None:
        _text(self.key, "stratum/key")
        _integer(self.n_cells, "stratum/n_cells", minimum=1)
        _integer(self.n_validation, "stratum/n_validation")
        if self.n_validation >= self.n_cells and self.n_cells > 1:
            _fail("E-NUM-001", "stratum/n_validation",
                  f"less than n_cells ({self.n_cells})", self.n_validation)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "n_cells": self.n_cells,
            "n_validation": self.n_validation,
        }


@dataclass(frozen=True)
class SplitPlan(FrozenSpec):
    """Frozen cell-line-grouped split: every cell line lives on exactly one side."""

    schema: str
    seed: int
    validation_fraction: float
    strategy: str
    train_cell_lines: tuple[str, ...]
    validation_cell_lines: tuple[str, ...]
    allocations: tuple[StratumAllocation, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _fail("E-SCHEMA-001", "split/schema", SPLIT_SCHEMA, self.schema)
        if self.strategy != SPLIT_STRATEGY:
            _fail("E-SCHEMA-001", "split/strategy", SPLIT_STRATEGY, self.strategy)
        _integer(self.seed, "split/seed")
        fraction = _number(self.validation_fraction, "split/validation_fraction")
        if not 0.0 < fraction < 1.0:
            _fail("E-NUM-001", "split/validation_fraction", "a value in (0, 1)", fraction)
        for name, values in (
            ("train_cell_lines", self.train_cell_lines),
            ("validation_cell_lines", self.validation_cell_lines),
        ):
            rows = _sequence(values, f"split/{name}")
            for item in rows:
                _text(item, f"split/{name}", pattern=_CELL_LINE_ID)
            if tuple(sorted(rows)) != rows:
                _fail("E-SCHEMA-001", f"split/{name}", "ascending order", rows)
            if len(set(rows)) != len(rows):
                _fail("E-MAP-001", f"split/{name}", "unique cell lines", rows)
        overlap = set(self.train_cell_lines) & set(self.validation_cell_lines)
        if overlap:
            _fail("E-MAP-001", "split", "a disjoint cell-line partition", sorted(overlap))
        if not self.validation_cell_lines:
            _fail("E-NUM-001", "split/validation_cell_lines", "at least one cell line", 0)
        allocations = _sequence(self.allocations, "split/allocations", minimum=1)
        for item in allocations:
            if not isinstance(item, StratumAllocation):
                _fail("E-SCHEMA-001", "split/allocations", "StratumAllocation",
                      type(item).__name__)
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "strategy": self.strategy,
            "train_cell_lines": list(self.train_cell_lines),
            "validation_cell_lines": list(self.validation_cell_lines),
            "allocations": [item.to_dict() for item in self.allocations],
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "split/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    @property
    def train_set(self) -> frozenset[str]:
        return frozenset(self.train_cell_lines)

    @property
    def validation_set(self) -> frozenset[str]:
        return frozenset(self.validation_cell_lines)

    def role_of(self, cell_line: str) -> str:
        if cell_line in self.train_set:
            return SPLIT_ROLE_TRAIN
        if cell_line in self.validation_set:
            return SPLIT_ROLE_VALIDATION
        _fail("E-MAP-001", "split/role_of", "a declared cell line", cell_line)
        raise AssertionError("unreachable")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "strategy": self.strategy,
            "train_cell_lines": list(self.train_cell_lines),
            "validation_cell_lines": list(self.validation_cell_lines),
            "allocations": [item.to_dict() for item in self.allocations],
            "digest": self.digest,
        }


def genotype_key(cell: CellLineInputs) -> str:
    """Declared stratification key: the hotspot genes present, or ``none``."""

    genes = tuple(gene for gene in HOTSPOT_GENES if cell.hotspot_call(gene))
    return "+".join(genes) if genes else "none"


def group_splits(
    dataset: ModelDataset,
    *,
    seed: int = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> SplitPlan:
    """Return the declared 75/25 cell-line split stratified by genotype.

    Every cell line lives entirely on one side (all its drug rows follow it),
    and each observed genotype stratum contributes ``max(1, round(fraction*n))``
    validation cell lines (capped at ``n-1``; a single-cell stratum is training
    only).  The permutation is seeded and stable.
    """

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "split/dataset", "a ModelDataset", type(dataset).__name__)
    seed = _integer(seed, "split/seed")
    fraction = _number(validation_fraction, "split/validation_fraction")
    if not 0.0 < fraction < 1.0:
        _fail("E-NUM-001", "split/validation_fraction", "a value in (0, 1)", fraction)
    if len(dataset.cells) < 2:
        _fail("E-NUM-001", "split/cells", "at least two cell lines", len(dataset.cells))
    strata: dict[str, list[str]] = {}
    for cell in dataset.cells:
        strata.setdefault(genotype_key(cell), []).append(cell.depmap_id)
    train: list[str] = []
    validation: list[str] = []
    allocations: list[StratumAllocation] = []
    for key in sorted(strata):
        members = sorted(strata[key])
        rng = _rng(seed, "split", key)
        order = [members[index] for index in rng.permutation(len(members))]
        if len(members) == 1:
            n_validation = 0
        else:
            n_validation = max(1, int(round(fraction * len(members))))
            n_validation = min(n_validation, len(members) - 1)
        validation.extend(order[:n_validation])
        train.extend(order[n_validation:])
        allocations.append(
            StratumAllocation(
                key=key, n_cells=len(members), n_validation=n_validation
            )
        )
    if not validation:  # pragma: no cover - only for a one-cell dataset
        _fail("E-NUM-001", "split/validation_cell_lines", "at least one cell line", 0)
    return SplitPlan(
        schema=SPLIT_SCHEMA,
        seed=seed,
        validation_fraction=fraction,
        strategy=SPLIT_STRATEGY,
        train_cell_lines=tuple(sorted(train)),
        validation_cell_lines=tuple(sorted(validation)),
        allocations=tuple(allocations),
    )


# ---------------------------------------------------------------------------
# Train-fold-only features and the declared closed-form fit


@dataclass(frozen=True)
class FoldFeatures(FrozenSpec):
    """Train-fold z-scores applied unchanged to the held-out cell lines."""

    schema: str
    train_cell_lines: tuple[str, ...]
    validation_cell_lines: tuple[str, ...]
    zscore_rule: str
    zscore_mean: Mapping[str, float]
    zscore_std: Mapping[str, float]
    imputed_genes: tuple[str, ...]
    features: tuple[CellLineFeatures, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != FOLD_SCHEMA:
            _fail("E-SCHEMA-001", "fold/schema", FOLD_SCHEMA, self.schema)
        if self.zscore_rule != ZSCORE_RULE:
            _fail("E-SCHEMA-001", "fold/zscore_rule", ZSCORE_RULE, self.zscore_rule)
        for name, values in (
            ("train_cell_lines", self.train_cell_lines),
            ("validation_cell_lines", self.validation_cell_lines),
        ):
            rows = _sequence(values, f"fold/{name}", minimum=1)
            for item in rows:
                _text(item, f"fold/{name}", pattern=_CELL_LINE_ID)
        if set(self.train_cell_lines) & set(self.validation_cell_lines):
            _fail("E-MAP-001", "fold", "disjoint train/validation cell lines",
                  sorted(set(self.train_cell_lines) & set(self.validation_cell_lines)))
        for name in ("zscore_mean", "zscore_std"):
            values = _mapping(getattr(self, name), f"fold/{name}")
            if set(values) != set(EXPRESSION_GENES):
                _fail("E-MAP-001", f"fold/{name}", list(EXPRESSION_GENES),
                      sorted(values))
            for gene in EXPRESSION_GENES:
                _number(values[gene], f"fold/{name}/{gene}")
        imputed = _sequence(self.imputed_genes, "fold/imputed_genes")
        if set(imputed) - set(EXPRESSION_GENES):
            _fail("E-MAP-001", "fold/imputed_genes", list(EXPRESSION_GENES),
                  sorted(set(imputed) - set(EXPRESSION_GENES)))
        features = _sequence(self.features, "fold/features", minimum=1)
        for item in features:
            if not isinstance(item, CellLineFeatures):
                _fail("E-SCHEMA-001", "fold/features", "CellLineFeatures",
                      type(item).__name__)
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "train_cell_lines": list(self.train_cell_lines),
            "validation_cell_lines": list(self.validation_cell_lines),
            "zscore_rule": self.zscore_rule,
            "zscore_mean": dict(self.zscore_mean),
            "zscore_std": dict(self.zscore_std),
            "imputed_genes": list(self.imputed_genes),
            "features": [
                {
                    "depmap_id": item.depmap_id,
                    "hotspot_variants": {
                        gene: list(values)
                        for gene, values in item.hotspot_variants.items()
                    },
                    "expression_z": dict(item.expression_z),
                }
                for item in self.features
            ],
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "fold/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    @property
    def feature_map(self) -> Mapping[str, CellLineFeatures]:
        return MappingProxyType({item.depmap_id: item for item in self.features})

    def feature(self, cell_line: str) -> CellLineFeatures:
        for item in self.features:
            if item.depmap_id == cell_line:
                return item
        _fail("E-MAP-001", "fold/feature", "a declared cell line", cell_line)
        raise AssertionError("unreachable")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "train_cell_lines": list(self.train_cell_lines),
            "validation_cell_lines": list(self.validation_cell_lines),
            "zscore_rule": self.zscore_rule,
            "zscore_mean": dict(self.zscore_mean),
            "zscore_std": dict(self.zscore_std),
            "imputed_genes": list(self.imputed_genes),
            "n_features": len(self.features),
            "digest": self.digest,
        }


def fit_fold_features(dataset: ModelDataset, split: SplitPlan) -> FoldFeatures:
    """Compute the declared train-fold-only z-scores and fold feature table."""

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "fold/dataset", "a ModelDataset", type(dataset).__name__)
    if not isinstance(split, SplitPlan):
        _fail("E-SCHEMA-001", "fold/split", "a SplitPlan", type(split).__name__)
    train = split.train_set
    validation = split.validation_set
    if train | validation != set(dataset.cell_line_ids):
        _fail("E-MAP-001", "fold/split",
              "a split covering exactly the dataset cell lines",
              sorted((train | validation) ^ set(dataset.cell_line_ids)))
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    imputed: list[str] = []
    for gene in EXPRESSION_GENES:
        values = [
            float(cell.expression_log2[gene])
            for cell in dataset.cells
            if cell.depmap_id in train and cell.expression_log2[gene] is not None
        ]
        if len(values) < 2:
            imputed.append(gene)
            means[gene] = 0.0
            stds[gene] = 0.0
            continue
        mean = math.fsum(values) / len(values)
        variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(max(variance, 0.0))
        if std == 0.0:
            imputed.append(gene)
            means[gene] = 0.0
            stds[gene] = 0.0
            continue
        means[gene] = mean
        stds[gene] = std
    features: list[CellLineFeatures] = []
    for cell in dataset.cells:
        z: dict[str, float | None] = {}
        for gene in EXPRESSION_GENES:
            raw = cell.expression_log2[gene]
            if raw is None or gene in imputed:
                z[gene] = None
            else:
                z[gene] = (float(raw) - means[gene]) / stds[gene]
        features.append(
            CellLineFeatures(
                depmap_id=cell.depmap_id,
                hotspot_variants={
                    gene: tuple(values)
                    for gene, values in cell.hotspot_variants.items()
                },
                expression_z=z,
                copy_number={gene: None for gene in COPY_NUMBER_GENES},
            )
        )
    return FoldFeatures(
        schema=FOLD_SCHEMA,
        train_cell_lines=split.train_cell_lines,
        validation_cell_lines=split.validation_cell_lines,
        zscore_rule=ZSCORE_RULE,
        zscore_mean=MappingProxyType(means),
        zscore_std=MappingProxyType(stds),
        imputed_genes=tuple(sorted(imputed)),
        features=tuple(features),
    )


def _feature_vector(features: CellLineFeatures) -> np.ndarray:
    """Return the declared 9-dim activity feature vector (BRAF z excluded)."""

    values: list[float] = []
    for gene in HOTSPOT_GENES:
        values.append(1.0 if features.hotspot_call(gene) else 0.0)
    for gene in ACTIVITY_EXPRESSION_GENES:
        raw = features.expression_z[gene]
        values.append(0.0 if raw is None else float(raw))
    return np.asarray(values, dtype=np.float64)


def _drug_group(drug: ModelDrug, variant: ModelVariantSpec) -> str:
    if variant.b_scope == B_SCOPE_SHARED:
        return SHARED_GROUP
    return drug.group


def _activity_coefficients(values: Mapping[str, float]) -> ActivityCoefficients:
    return ActivityCoefficients(
        intercept=values[INTERCEPT_PARAMETER],
        mutation_effects={
            gene: values[MUTATION_COEFFICIENT_PARAMETERS[gene]] for gene in HOTSPOT_GENES
        },
        expression_effects={
            gene: values[EXPRESSION_COEFFICIENT_PARAMETERS[gene]]
            for gene in EXPRESSION_GENES
        },
    )


@dataclass(frozen=True)
class DrugParameterEstimate(FrozenSpec):
    """One fitted drug-level parameter pair (gauge ``a_d = 0``, effective link)."""

    broad_id: str
    name: str
    classes: tuple[str, ...]
    group: str
    drug_offset_a: float
    drug_log_potency: float
    drug_logit_intercept: float
    standard_error: float | None
    n_train_observations: int

    def __post_init__(self) -> None:
        _text(self.broad_id, "drug_parameter/broad_id", pattern=_BROAD_ID)
        _text(self.name, "drug_parameter/name")
        _text(self.group, "drug_parameter/group")
        for name in ("drug_offset_a", "drug_log_potency", "drug_logit_intercept"):
            _number(getattr(self, name), f"drug_parameter/{name}")
        if self.standard_error is not None:
            value = _number(self.standard_error, "drug_parameter/standard_error")
            if value < 0.0:
                _fail("E-NUM-001", "drug_parameter/standard_error",
                      "a non-negative value", value)
        _integer(self.n_train_observations, "drug_parameter/n_train_observations")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "name": self.name,
            "classes": list(self.classes),
            "group": self.group,
            "drug_offset_a": self.drug_offset_a,
            "drug_log_potency": self.drug_log_potency,
            "drug_logit_intercept": self.drug_logit_intercept,
            "standard_error": self.standard_error,
            "n_train_observations": self.n_train_observations,
        }


@dataclass(frozen=True)
class MechanisticFit(FrozenSpec):
    """Frozen closed-form fit of the declared effective model."""

    schema: str
    model_id: str
    variant: str
    b_scope: str
    dataset_digest: str
    transform: str
    seed: int
    fold: FoldFeatures
    groups: tuple[str, ...]
    feature_names: tuple[str, ...]
    activity: Mapping[str, Mapping[str, float]]
    activity_standard_error: Mapping[str, Mapping[str, float | None]]
    drugs: tuple[DrugParameterEstimate, ...]
    drug_groups: Mapping[str, str]
    n_observations: int
    n_parameters: int
    n_activity_parameters: int
    n_drug_parameters: int
    rank: int
    condition_number: float | None
    residual_std: float | None
    response_clip: float
    status: str
    reasons: tuple[str, ...]
    gauge: Mapping[str, Any]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _fail("E-SCHEMA-001", "fit/schema", FIT_SCHEMA, self.schema)
        if self.model_id != MODEL_ID:
            _fail("E-SCHEMA-001", "fit/model_id", MODEL_ID, self.model_id)
        resolve_variant(self.variant)
        if self.status not in FIT_STATUSES:
            _fail("E-SCHEMA-001", "fit/status", list(FIT_STATUSES), self.status)
        _sha256(self.dataset_digest, "fit/dataset_digest")
        groups = _sequence(self.groups, "fit/groups", minimum=1)
        if tuple(sorted(groups)) != groups:
            _fail("E-SCHEMA-001", "fit/groups", "ascending order", groups)
        if not isinstance(self.fold, FoldFeatures):
            _fail("E-SCHEMA-001", "fit/fold", "a FoldFeatures",
                  type(self.fold).__name__)
        activity = _mapping(self.activity, "fit/activity")
        if set(activity) != set(groups):
            _fail("E-MAP-001", "fit/activity", "one parameter map per group",
                  sorted(activity))
        for group in groups:
            values = _mapping(activity[group], f"fit/activity/{group}")
            if set(values) != set(ACTIVITY_FEATURE_NAMES) | {
                INTERCEPT_PARAMETER,
                EXPRESSION_COEFFICIENT_PARAMETERS["BRAF"],
            }:
                _fail("E-MAP-001", f"fit/activity/{group}",
                      "the declared N-1 activity parameters", sorted(values))
            for name, value in values.items():
                _number(value, f"fit/activity/{group}/{name}")
        errors = _mapping(self.activity_standard_error, "fit/activity_standard_error")
        if set(errors) != set(groups):
            _fail("E-MAP-001", "fit/activity_standard_error",
                  "one error map per group", sorted(errors))
        drugs = _sequence(self.drugs, "fit/drugs", minimum=0)
        for item in drugs:
            if not isinstance(item, DrugParameterEstimate):
                _fail("E-SCHEMA-001", "fit/drugs", "DrugParameterEstimate",
                      type(item).__name__)
        drug_ids = tuple(item.broad_id for item in drugs)
        if len(set(drug_ids)) != len(drug_ids):
            _fail("E-MAP-001", "fit/drugs", "unique broad_id values", drug_ids)
        if tuple(sorted(drug_ids)) != drug_ids:
            _fail("E-SCHEMA-001", "fit/drugs", "ascending broad_id order", drug_ids)
        drug_groups = _mapping(self.drug_groups, "fit/drug_groups")
        if set(drug_groups) != set(drug_ids):
            _fail("E-MAP-001", "fit/drug_groups", "one group per fitted drug",
                  sorted(drug_groups))
        for broad_id, group in drug_groups.items():
            if group not in groups:
                _fail("E-MAP-001", f"fit/drug_groups/{broad_id}",
                      "a declared group", group)
        _integer(self.n_observations, "fit/n_observations")
        _integer(self.n_parameters, "fit/n_parameters", minimum=1)
        _integer(self.n_activity_parameters, "fit/n_activity_parameters", minimum=1)
        _integer(self.n_drug_parameters, "fit/n_drug_parameters")
        if self.n_parameters != self.n_activity_parameters + self.n_drug_parameters:
            _fail("E-REF-001", "fit/n_parameters",
                  self.n_activity_parameters + self.n_drug_parameters,
                  self.n_parameters)
        _integer(self.rank, "fit/rank")
        if self.rank > self.n_parameters:
            _fail("E-NUM-001", "fit/rank", "<= n_parameters", self.rank)
        for name in ("condition_number", "residual_std"):
            value = getattr(self, name)
            if value is not None:
                number = _number(value, f"fit/{name}")
                if number < 0.0:
                    _fail("E-NUM-001", f"fit/{name}", "a non-negative value", number)
        clip = _number(self.response_clip, "fit/response_clip")
        if not 0.0 < clip < 0.5:
            _fail("E-NUM-001", "fit/response_clip", "a value in (0, 0.5)", clip)
        reasons = _sequence(self.reasons, "fit/reasons")
        for reason in reasons:
            _text(reason, "fit/reasons")
        _mapping(self.gauge, "fit/gauge")
        super().__post_init__()
        if self.status == FIT_OK and self.rank != self.n_parameters:
            _fail("E-REF-001", "fit/status", FIT_OK, "rank-deficient but FIT")
        if self.status != FIT_OK and not self.reasons:
            _fail("E-SCHEMA-001", "fit/reasons", "a refusal reason", ())
        payload = self._payload()
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "fit/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "variant": self.variant,
            "b_scope": self.b_scope,
            "dataset_digest": self.dataset_digest,
            "transform": self.transform,
            "seed": self.seed,
            "fold_digest": self.fold.digest,
            "groups": list(self.groups),
            "feature_names": list(self.feature_names),
            "activity": {group: dict(values) for group, values in self.activity.items()},
            "activity_standard_error": {
                group: dict(values) for group, values in self.activity_standard_error.items()
            },
            "drugs": [item.to_dict() for item in self.drugs],
            "drug_groups": dict(self.drug_groups),
            "n_observations": self.n_observations,
            "n_parameters": self.n_parameters,
            "n_activity_parameters": self.n_activity_parameters,
            "n_drug_parameters": self.n_drug_parameters,
            "rank": self.rank,
            "condition_number": self.condition_number,
            "residual_std": self.residual_std,
            "response_clip": self.response_clip,
            "status": self.status,
            "reasons": list(self.reasons),
            "gauge": _plain(self.gauge),
        }

    @property
    def digest_value(self) -> str:
        return self.digest

    @property
    def is_fit(self) -> bool:
        return self.status == FIT_OK

    @property
    def activity_coefficients(self) -> Mapping[str, ActivityCoefficients]:
        return MappingProxyType(
            {
                group: _activity_coefficients(self.activity[group])
                for group in self.groups
            }
        )

    @property
    def drug_parameter_map(self) -> Mapping[str, DrugParameterEstimate]:
        return MappingProxyType({item.broad_id: item for item in self.drugs})

    def to_dict(self) -> dict[str, Any]:
        return self._payload() | {"digest": self.digest}


_DECLARED_GAUGE: Mapping[str, Any] = MappingProxyType(
    {
        "b_intercept": B_INTERCEPT_GAUGE,
        "braf_expression_coefficient": BRAF_EXPRESSION_GAUGE,
        "drug_offset_a": DRUG_OFFSET_GAUGE,
        "link_slope": LINK_SLOPE_GAUGE,
        "identifiable_drug_combination": "a_d - logK_d",
        "declaration": (
            "Only the drug-level combination a_d - logK_d is identifiable from "
            "end-point dose response; the declared gauge fixes a_d = 0 and "
            "reports logK_d = -theta_d as an effective link coordinate that is "
            "not a molar concentration. The global intercept is absorbed by the "
            "per-drug intercepts (b_intercept = 0 gauge). The N-1 frozen sigmoid "
            "slope remains 1.0 (no Hill-slope claim)."
        ),
    }
)


def _logit(values: np.ndarray) -> np.ndarray:
    return np.log(values / (1.0 - values))


def fit_mechanistic_model(
    dataset: ModelDataset,
    split: SplitPlan | None = None,
    variant: str | ModelVariantSpec = "shared",
    *,
    config: ModelConfig | None = None,
) -> MechanisticFit:
    """Fit the declared effective model by closed-form least squares.

    The design matrix has one block of nine activity features per declared group
    plus one per-drug intercept column; the target is ``logit(response)`` on the
    training cell lines only.  The solve, rank, singular values and standard
    errors are deterministic; a rank-deficient or under-sized design returns a
    refusal status instead of a fitted answer.
    """

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "fit/dataset", "a ModelDataset", type(dataset).__name__)
    configuration = config or DEFAULT_CONFIG
    if not isinstance(configuration, ModelConfig):
        _fail("E-SCHEMA-001", "fit/config", "a ModelConfig",
              type(configuration).__name__)
    spec = resolve_variant(variant)
    plan = split or group_splits(
        dataset,
        seed=configuration.seed,
        validation_fraction=configuration.validation_fraction,
    )
    if not isinstance(plan, SplitPlan):
        _fail("E-SCHEMA-001", "fit/split", "a SplitPlan", type(plan).__name__)
    fold = fit_fold_features(dataset, plan)
    train_set = plan.train_set
    drug_groups = {
        drug.broad_id: _drug_group(drug, spec) for drug in dataset.drugs
    }
    groups = tuple(sorted(set(drug_groups.values())))
    group_index = {group: index for index, group in enumerate(groups)}
    drug_index = {drug.broad_id: index for index, drug in enumerate(dataset.drugs)}
    features = fold.feature_map
    train_observations = [
        observation
        for observation in dataset.observations
        if observation.depmap_id in train_set
    ]
    n_features = len(ACTIVITY_FEATURE_NAMES)
    n_columns = n_features * len(groups) + len(dataset.drugs)
    n_observations = len(train_observations)
    activity_values: dict[str, dict[str, float]] = {
        group: {
            INTERCEPT_PARAMETER: B_INTERCEPT_GAUGE,
            **{name: 0.0 for name in ACTIVITY_FEATURE_NAMES},
            EXPRESSION_COEFFICIENT_PARAMETERS["BRAF"]: BRAF_EXPRESSION_GAUGE,
        }
        for group in groups
    }
    activity_errors: dict[str, dict[str, float | None]] = {
        group: {
            INTERCEPT_PARAMETER: None,
            **{name: None for name in ACTIVITY_FEATURE_NAMES},
            EXPRESSION_COEFFICIENT_PARAMETERS["BRAF"]: None,
        }
        for group in groups
    }
    n_train_observations_by_drug: dict[str, int] = {
        broad_id: 0 for broad_id in dataset.drug_ids
    }
    for observation in train_observations:
        n_train_observations_by_drug[observation.broad_id] += 1
    if n_observations < n_columns:
        return _refused_fit(
            dataset=dataset,
            plan=plan,
            fold=fold,
            spec=spec,
            configuration=configuration,
            groups=groups,
            drug_groups=drug_groups,
            activity_values=activity_values,
            activity_errors=activity_errors,
            drugs=_drug_estimates(
                dataset, drug_groups, {}, {},
                n_train_observations_by_drug,
            ),
            n_observations=n_observations,
            n_columns=n_columns,
            n_features=n_features,
            rank=0,
            condition_number=None,
            residual_std=None,
            status=FIT_INSUFFICIENT_DATA,
            reasons=("training_observations_below_parameter_count",),
        )
    design = np.zeros((n_observations, n_columns), dtype=np.float64)
    response = np.zeros(n_observations, dtype=np.float64)
    for row, observation in enumerate(train_observations):
        cell_features = features[observation.depmap_id]
        group = drug_groups[observation.broad_id]
        offset = group_index[group] * n_features
        design[row, offset:offset + n_features] = _feature_vector(cell_features)
        design[row, n_features * len(groups) + drug_index[observation.broad_id]] = 1.0
        response[row] = observation.response
    target = _logit(_clip(response, configuration.response_clip))
    coefficients, _residuals, rank, singular_values = np.linalg.lstsq(
        design, target, rcond=None
    )
    condition_number: float | None = None
    if singular_values.size and float(singular_values[-1]) > 0.0:
        condition_number = float(singular_values[0] / singular_values[-1])
    residual = target - design @ coefficients
    degrees = n_observations - int(rank)
    residual_std: float | None = None
    standard_errors: np.ndarray | None = None
    if degrees > 0:
        residual_std = float(math.sqrt(float(residual @ residual) / degrees))
    if rank == n_columns:
        covariance = np.linalg.pinv(design.T @ design)
        variance = (
            float(residual @ residual) / degrees if degrees > 0 else 0.0
        )
        diagonal = np.diag(covariance) * variance
        standard_errors = np.sqrt(np.clip(diagonal, 0.0, None))
    for group in groups:
        offset = group_index[group] * n_features
        fitted = coefficients[offset:offset + n_features]
        for position, (name, value) in enumerate(
            zip(ACTIVITY_FEATURE_NAMES, fitted)
        ):
            activity_values[group][name] = float(value)
            if standard_errors is not None:
                activity_errors[group][name] = float(standard_errors[offset + position])
    drug_intercepts: dict[str, float] = {}
    drug_intercept_errors: dict[str, float | None] = {}
    drug_column_offset = n_features * len(groups)
    for drug in dataset.drugs:
        position = drug_column_offset + drug_index[drug.broad_id]
        drug_intercepts[drug.broad_id] = float(coefficients[position])
        drug_intercept_errors[drug.broad_id] = (
            None if standard_errors is None else float(standard_errors[position])
        )
    drugs = _drug_estimates(
        dataset,
        drug_groups,
        drug_intercepts,
        drug_intercept_errors,
        n_train_observations_by_drug,
    )
    reasons: tuple[str, ...] = ()
    status = FIT_OK
    if rank < n_columns:
        status = FIT_RANK_DEFICIENT
        reasons = ("design_matrix_rank_deficient",)
    elif n_observations < n_columns + len(groups):
        status = FIT_OK
        reasons = ("low_degrees_of_freedom",)
    return MechanisticFit(
        schema=FIT_SCHEMA,
        model_id=MODEL_ID,
        variant=spec.name,
        b_scope=spec.b_scope,
        dataset_digest=dataset.digest,
        transform=dataset.transform,
        seed=configuration.seed,
        fold=fold,
        groups=groups,
        feature_names=ACTIVITY_FEATURE_NAMES,
        activity=MappingProxyType(
            {group: MappingProxyType(dict(values))
             for group, values in activity_values.items()}
        ),
        activity_standard_error=MappingProxyType(
            {group: MappingProxyType(dict(values))
             for group, values in activity_errors.items()}
        ),
        drugs=drugs,
        drug_groups=MappingProxyType(dict(drug_groups)),
        n_observations=n_observations,
        n_parameters=n_columns,
        n_activity_parameters=n_features * len(groups),
        n_drug_parameters=len(dataset.drugs),
        rank=int(rank),
        condition_number=condition_number,
        residual_std=residual_std,
        response_clip=configuration.response_clip,
        status=status,
        reasons=reasons,
        gauge=_DECLARED_GAUGE,
    )


def _drug_estimates(
    dataset: ModelDataset,
    drug_groups: Mapping[str, str],
    drug_intercepts: Mapping[str, float],
    drug_intercept_errors: Mapping[str, float | None],
    n_train_observations_by_drug: Mapping[str, int],
) -> tuple[DrugParameterEstimate, ...]:
    estimates: list[DrugParameterEstimate] = []
    for drug in dataset.drugs:
        theta = float(drug_intercepts.get(drug.broad_id, 0.0))
        estimates.append(
            DrugParameterEstimate(
                broad_id=drug.broad_id,
                name=drug.name,
                classes=drug.classes,
                group=drug_groups[drug.broad_id],
                drug_offset_a=DRUG_OFFSET_GAUGE,
                drug_log_potency=-theta,
                drug_logit_intercept=theta,
                standard_error=drug_intercept_errors.get(drug.broad_id),
                n_train_observations=n_train_observations_by_drug[drug.broad_id],
            )
        )
    return tuple(estimates)


def _refused_fit(
    *,
    dataset: ModelDataset,
    plan: SplitPlan,
    fold: FoldFeatures,
    spec: ModelVariantSpec,
    configuration: ModelConfig,
    groups: tuple[str, ...],
    drug_groups: Mapping[str, str],
    activity_values: Mapping[str, Mapping[str, float]],
    activity_errors: Mapping[str, Mapping[str, float | None]],
    drugs: tuple[DrugParameterEstimate, ...],
    n_observations: int,
    n_columns: int,
    n_features: int,
    rank: int,
    condition_number: float | None,
    residual_std: float | None,
    status: str,
    reasons: tuple[str, ...],
) -> MechanisticFit:
    """Build a frozen refusal fit (never a silent point answer)."""

    return MechanisticFit(
        schema=FIT_SCHEMA,
        model_id=MODEL_ID,
        variant=spec.name,
        b_scope=spec.b_scope,
        dataset_digest=dataset.digest,
        transform=dataset.transform,
        seed=configuration.seed,
        fold=fold,
        groups=groups,
        feature_names=ACTIVITY_FEATURE_NAMES,
        activity=MappingProxyType(
            {group: MappingProxyType(dict(values))
             for group, values in activity_values.items()}
        ),
        activity_standard_error=MappingProxyType(
            {group: MappingProxyType(dict(values))
             for group, values in activity_errors.items()}
        ),
        drugs=drugs,
        drug_groups=MappingProxyType(dict(drug_groups)),
        n_observations=n_observations,
        n_parameters=n_columns,
        n_activity_parameters=n_features * len(groups),
        n_drug_parameters=len(dataset.drugs),
        rank=rank,
        condition_number=condition_number,
        residual_std=residual_std,
        response_clip=configuration.response_clip,
        status=status,
        reasons=reasons,
        gauge=_DECLARED_GAUGE,
    )


# ---------------------------------------------------------------------------
# Prediction through the frozen N-1 link functions


@dataclass(frozen=True)
class Prediction(FrozenSpec):
    """One held-out or training prediction with its observed counterpart."""

    depmap_id: str
    broad_id: str
    classes: tuple[str, ...]
    role: str
    observed_response: float
    predicted_response: float
    observed_raw_auc: float
    predicted_raw_auc: float
    residual: float

    def __post_init__(self) -> None:
        _text(self.depmap_id, "prediction/depmap_id", pattern=_CELL_LINE_ID)
        _text(self.broad_id, "prediction/broad_id", pattern=_BROAD_ID)
        classes = _sequence(self.classes, "prediction/classes", minimum=1)
        for item in classes:
            if item not in MODULE_CLASSES:
                _fail("E-MAP-001", "prediction/classes", list(MODULE_CLASSES), item)
        if self.role not in SPLIT_ROLES:
            _fail("E-SCHEMA-001", "prediction/role", list(SPLIT_ROLES), self.role)
        response = _number(self.observed_response, "prediction/observed_response")
        predicted = _number(self.predicted_response, "prediction/predicted_response")
        for value, path in (
            (response, "prediction/observed_response"),
            (predicted, "prediction/predicted_response"),
        ):
            if not 0.0 < value < 1.0:
                _fail("E-NUM-001", path, "a value in (0, 1)", value)
        raw = _number(self.observed_raw_auc, "prediction/observed_raw_auc")
        predicted_raw = _number(self.predicted_raw_auc, "prediction/predicted_raw_auc")
        if raw <= 0.0 or predicted_raw <= 0.0:
            _fail("E-NUM-001", "prediction/raw_auc", "positive AUC values",
                  {"observed": raw, "predicted": predicted_raw})
        _number(self.residual, "prediction/residual")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "depmap_id": self.depmap_id,
            "broad_id": self.broad_id,
            "classes": list(self.classes),
            "role": self.role,
            "observed_response": self.observed_response,
            "predicted_response": self.predicted_response,
            "observed_raw_auc": self.observed_raw_auc,
            "predicted_raw_auc": self.predicted_raw_auc,
            "residual": self.residual,
        }


@dataclass(frozen=True)
class PredictionTable(FrozenSpec):
    """Frozen prediction table for the whole declared dataset."""

    schema: str
    dataset_digest: str
    fit_digest: str
    variant: str
    transform: str
    predictions: tuple[Prediction, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != PREDICTION_SCHEMA:
            _fail("E-SCHEMA-001", "predictions/schema", PREDICTION_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "predictions/dataset_digest")
        _sha256(self.fit_digest, "predictions/fit_digest")
        resolve_variant(self.variant)
        if self.transform not in TRANSFORMS:
            _fail("E-SCHEMA-001", "predictions/transform", list(TRANSFORMS), self.transform)
        rows = _sequence(self.predictions, "predictions/predictions", minimum=1)
        for item in rows:
            if not isinstance(item, Prediction):
                _fail("E-SCHEMA-001", "predictions/predictions", "Prediction",
                      type(item).__name__)
        keys = tuple((item.depmap_id, item.broad_id) for item in rows)
        if len(set(keys)) != len(keys):
            _fail("E-MAP-001", "predictions/predictions", "unique (cell, drug) rows", keys)
        if tuple(sorted(keys)) != keys:
            _fail("E-SCHEMA-001", "predictions/predictions", "sorted keys", keys)
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "fit_digest": self.fit_digest,
            "variant": self.variant,
            "transform": self.transform,
            "predictions": [item.to_dict() for item in self.predictions],
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "predictions/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def subset(self, roles: Sequence[str]) -> tuple[Prediction, ...]:
        wanted = set(roles)
        return tuple(item for item in self.predictions if item.role in wanted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "fit_digest": self.fit_digest,
            "variant": self.variant,
            "transform": self.transform,
            "n_predictions": len(self.predictions),
            "predictions": [item.to_dict() for item in self.predictions],
            "digest": self.digest,
        }


def predict_dataset(
    dataset: ModelDataset,
    fit: MechanisticFit,
    split: SplitPlan | None = None,
) -> PredictionTable:
    """Predict every declared cell-drug pair through the frozen N-1 link.

    A rank-deficient or under-sized fit refuses here: an unfit model never emits
    a point prediction.  Every prediction record is produced by
    :func:`cytoweave.stage_n_pathways.pathway_activity` and
    :func:`cytoweave.stage_n_pathways.auc_link`; no shortcut path exists.
    """

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "predict/dataset", "a ModelDataset", type(dataset).__name__)
    if not isinstance(fit, MechanisticFit):
        _fail("E-SCHEMA-001", "predict/fit", "a MechanisticFit", type(fit).__name__)
    if fit.status != FIT_OK:
        _fail(
            "E-EVIDENCE-001",
            "predict/fit_status",
            FIT_OK,
            fit.status,
            remedy="A rank-deficient or under-sized fit refuses to predict (design §7).",
        )
    if dataset.digest != fit.dataset_digest:
        _fail("E-REF-001", "predict/dataset_digest", fit.dataset_digest, dataset.digest)
    plan = split
    if plan is None:
        plan = _fold_split_plan(dataset, fit)
    if not isinstance(plan, SplitPlan):
        _fail("E-SCHEMA-001", "predict/split", "a SplitPlan", type(plan).__name__)
    if (
        set(plan.train_cell_lines) != set(fit.fold.train_cell_lines)
        or set(plan.validation_cell_lines) != set(fit.fold.validation_cell_lines)
    ):
        _fail("E-MAP-001", "predict/split", "the fit fold cell lines",
              {"train": list(plan.train_cell_lines),
               "validation": list(plan.validation_cell_lines)})
    feature_map = fit.fold.feature_map
    coefficient_map = fit.activity_coefficients
    drug_parameters = fit.drug_parameter_map
    clip = fit.response_clip
    predictions: list[Prediction] = []
    for observation in dataset.observations:
        features = feature_map[observation.depmap_id]
        group = fit.drug_groups[observation.broad_id]
        activity = pathway_activity(features, coefficient_map[group])
        parameter = drug_parameters[observation.broad_id]
        predicted = auc_link(
            activity.log_activity,
            drug_offset=parameter.drug_offset_a,
            log_potency=parameter.drug_log_potency,
        )
        predicted = min(max(predicted, clip), 1.0 - clip)
        predicted_raw = _inverse_transform(fit.transform, predicted)
        predictions.append(
            Prediction(
                depmap_id=observation.depmap_id,
                broad_id=observation.broad_id,
                classes=dataset.drug_map[observation.broad_id].classes,
                role=plan.role_of(observation.depmap_id),
                observed_response=observation.response,
                predicted_response=predicted,
                observed_raw_auc=observation.raw_auc,
                predicted_raw_auc=predicted_raw,
                residual=observation.response - predicted,
            )
        )
    return PredictionTable(
        schema=PREDICTION_SCHEMA,
        dataset_digest=dataset.digest,
        fit_digest=fit.digest,
        variant=fit.variant,
        transform=fit.transform,
        predictions=tuple(sorted(
            predictions, key=lambda item: (item.depmap_id, item.broad_id)
        )),
    )


def _fold_split_plan(dataset: ModelDataset, fit: MechanisticFit) -> SplitPlan:
    """Reconstruct the frozen split from a fit's fold (used by prediction)."""

    return SplitPlan(
        schema=SPLIT_SCHEMA,
        seed=fit.seed,
        validation_fraction=len(fit.fold.validation_cell_lines) / len(dataset.cells),
        strategy=SPLIT_STRATEGY,
        train_cell_lines=fit.fold.train_cell_lines,
        validation_cell_lines=fit.fold.validation_cell_lines,
        allocations=tuple(
            StratumAllocation(
                key=genotype_key(dataset.cell_map[cell]), n_cells=1, n_validation=0
            )
            for cell in fit.fold.train_cell_lines
        ) if fit.fold.train_cell_lines else (
            StratumAllocation(key="none", n_cells=1, n_validation=0),
        ),
    )


# ---------------------------------------------------------------------------
# Metrics, baselines and held-out evaluation


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    position = 0
    while position < values.size:
        end = position
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[position]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        ranks[order[position:end + 1]] = average
        position = end + 1
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or x.size != y.size:
        return None
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    value = float(np.corrcoef(x, y)[0, 1])
    return value if math.isfinite(value) else None


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3:
        return None
    return _pearson(_average_ranks(x), _average_ranks(y))


def _rmse(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if observed.size == 0:
        return None
    return float(math.sqrt(float(np.mean((observed - predicted) ** 2))))


def _mae(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if observed.size == 0:
        return None
    return float(np.mean(np.abs(observed - predicted)))


def _calibration_slope(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if observed.size < 3:
        return None
    variance = float(np.var(predicted))
    if variance == 0.0:
        return None
    covariance = float(
        np.mean((predicted - predicted.mean()) * (observed - observed.mean()))
    )
    return covariance / variance


def _percentile_interval(
    samples: Sequence[float], level: float = 0.95,
) -> tuple[float, float] | None:
    values = np.asarray(
        [value for value in samples if math.isfinite(value)], dtype=np.float64
    )
    if values.size < 2:
        return None
    lower = float(np.quantile(values, (1.0 - level) / 2.0))
    upper = float(np.quantile(values, 1.0 - (1.0 - level) / 2.0))
    return (lower, upper)


@dataclass(frozen=True)
class MetricSet(FrozenSpec):
    """Declared prediction metrics for one scope (no cherry-picked subset)."""

    scope: str
    n: int
    n_cells: int
    rmse: float | None
    mae: float | None
    pearson: float | None
    spearman: float | None
    calibration_slope: float | None
    calibration_in_the_large: float | None
    rmse_ci: tuple[float, float] | None
    pearson_ci: tuple[float, float] | None
    spearman_ci: tuple[float, float] | None
    raw_rmse: float | None
    raw_mae: float | None
    raw_pearson: float | None
    raw_spearman: float | None

    def __post_init__(self) -> None:
        _text(self.scope, "metric/scope")
        _integer(self.n, "metric/n")
        _integer(self.n_cells, "metric/n_cells")
        for name in (
            "rmse", "mae", "pearson", "spearman", "calibration_slope",
            "calibration_in_the_large", "raw_rmse", "raw_mae", "raw_pearson",
            "raw_spearman",
        ):
            value = getattr(self, name)
            if value is not None:
                _number(value, f"metric/{name}")
        for name in ("rmse_ci", "pearson_ci", "spearman_ci"):
            value = getattr(self, name)
            if value is not None:
                pair = _sequence(value, f"metric/{name}", minimum=2)
                if len(pair) != 2:
                    _fail("E-SCHEMA-001", f"metric/{name}", "a (lower, upper) pair", pair)
                for item in pair:
                    _number(item, f"metric/{name}")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "n": self.n,
            "n_cells": self.n_cells,
            "rmse": self.rmse,
            "mae": self.mae,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "calibration_slope": self.calibration_slope,
            "calibration_in_the_large": self.calibration_in_the_large,
            "rmse_ci": None if self.rmse_ci is None else list(self.rmse_ci),
            "pearson_ci": None if self.pearson_ci is None else list(self.pearson_ci),
            "spearman_ci": None if self.spearman_ci is None else list(self.spearman_ci),
            "raw_rmse": self.raw_rmse,
            "raw_mae": self.raw_mae,
            "raw_pearson": self.raw_pearson,
            "raw_spearman": self.raw_spearman,
        }


def _metric_set(
    scope: str,
    observed: np.ndarray,
    predicted: np.ndarray,
    cells: Sequence[str],
    *,
    seed: int,
    n_bootstrap: int,
    raw_observed: np.ndarray | None = None,
    raw_predicted: np.ndarray | None = None,
) -> MetricSet:
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    cell_array = tuple(cells)
    unique_cells = tuple(sorted(set(cell_array)))
    index_by_cell: dict[str, np.ndarray] = {
        cell: np.asarray(
            [index for index, value in enumerate(cell_array) if value == cell],
            dtype=np.intp,
        )
        for cell in unique_cells
    }
    observed_mean = float(observed.mean()) if observed.size else 0.0
    predicted_mean = float(predicted.mean()) if predicted.size else 0.0
    raw_rmse = raw_mae = raw_pearson = raw_spearman = None
    if raw_observed is not None and raw_predicted is not None:
        raw_obs = np.asarray(raw_observed, dtype=np.float64)
        raw_pred = np.asarray(raw_predicted, dtype=np.float64)
        raw_rmse = _rmse(raw_obs, raw_pred)
        raw_mae = _mae(raw_obs, raw_pred)
        raw_pearson = _pearson(raw_obs, raw_pred)
        raw_spearman = _spearman(raw_obs, raw_pred)
    rmse_samples: list[float] = []
    pearson_samples: list[float] = []
    spearman_samples: list[float] = []
    if len(unique_cells) >= 2 and n_bootstrap > 0:
        rng = _rng(seed, "metric", scope)
        for _ in range(n_bootstrap):
            chosen = rng.integers(0, len(unique_cells), size=len(unique_cells))
            indices = np.concatenate(
                [index_by_cell[unique_cells[index]] for index in chosen]
            )
            sampled_observed = observed[indices]
            sampled_predicted = predicted[indices]
            value = _rmse(sampled_observed, sampled_predicted)
            if value is not None:
                rmse_samples.append(value)
            value = _pearson(sampled_observed, sampled_predicted)
            if value is not None:
                pearson_samples.append(value)
            value = _spearman(sampled_observed, sampled_predicted)
            if value is not None:
                spearman_samples.append(value)
    return MetricSet(
        scope=scope,
        n=int(observed.size),
        n_cells=len(unique_cells),
        rmse=_rmse(observed, predicted),
        mae=_mae(observed, predicted),
        pearson=_pearson(observed, predicted),
        spearman=_spearman(observed, predicted),
        calibration_slope=_calibration_slope(observed, predicted),
        calibration_in_the_large=(
            observed_mean - predicted_mean if observed.size else None
        ),
        rmse_ci=_percentile_interval(rmse_samples),
        pearson_ci=_percentile_interval(pearson_samples),
        spearman_ci=_percentile_interval(spearman_samples),
        raw_rmse=raw_rmse,
        raw_mae=raw_mae,
        raw_pearson=raw_pearson,
        raw_spearman=raw_spearman,
    )


@dataclass(frozen=True)
class DrugMetric(FrozenSpec):
    """Per-drug held-out skill (reported, never used to select the model)."""

    broad_id: str
    name: str
    classes: tuple[str, ...]
    n: int
    n_cells: int
    rmse: float | None
    mae: float | None
    spearman: float | None
    raw_rmse: float | None
    raw_mae: float | None
    raw_spearman: float | None

    def __post_init__(self) -> None:
        _text(self.broad_id, "drug_metric/broad_id", pattern=_BROAD_ID)
        _text(self.name, "drug_metric/name")
        _sequence(self.classes, "drug_metric/classes", minimum=1)
        _integer(self.n, "drug_metric/n")
        _integer(self.n_cells, "drug_metric/n_cells")
        for name in ("rmse", "mae", "spearman", "raw_rmse", "raw_mae", "raw_spearman"):
            value = getattr(self, name)
            if value is not None:
                _number(value, f"drug_metric/{name}")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "broad_id": self.broad_id,
            "name": self.name,
            "classes": list(self.classes),
            "n": self.n,
            "n_cells": self.n_cells,
            "rmse": self.rmse,
            "mae": self.mae,
            "spearman": self.spearman,
            "raw_rmse": self.raw_rmse,
            "raw_mae": self.raw_mae,
            "raw_spearman": self.raw_spearman,
        }


@dataclass(frozen=True)
class EvaluationReport(FrozenSpec):
    """Held-out evaluation against the declared baselines and stop status."""

    schema: str
    dataset_digest: str
    fit_digest: str
    variant: str
    transform: str
    model: MetricSet
    model_train: MetricSet
    by_class: Mapping[str, MetricSet]
    per_drug: tuple[DrugMetric, ...]
    baseline_per_drug: MetricSet
    baseline_global: MetricSet
    delta_per_drug_rmse: float | None
    delta_global_rmse: float | None
    beats_per_drug_baseline: bool
    beats_global_baseline: bool
    status: str
    reasons: tuple[str, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != EVALUATION_SCHEMA:
            _fail("E-SCHEMA-001", "evaluation/schema", EVALUATION_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "evaluation/dataset_digest")
        _sha256(self.fit_digest, "evaluation/fit_digest")
        resolve_variant(self.variant)
        for name in ("model", "model_train", "baseline_per_drug", "baseline_global"):
            if not isinstance(getattr(self, name), MetricSet):
                _fail("E-SCHEMA-001", f"evaluation/{name}", "a MetricSet",
                      type(getattr(self, name)).__name__)
        classes = _mapping(self.by_class, "evaluation/by_class")
        for item in classes.values():
            if not isinstance(item, MetricSet):
                _fail("E-SCHEMA-001", "evaluation/by_class", "MetricSet",
                      type(item).__name__)
        for item in _sequence(self.per_drug, "evaluation/per_drug"):
            if not isinstance(item, DrugMetric):
                _fail("E-SCHEMA-001", "evaluation/per_drug", "DrugMetric",
                      type(item).__name__)
        for name in ("delta_per_drug_rmse", "delta_global_rmse"):
            value = getattr(self, name)
            if value is not None:
                _number(value, f"evaluation/{name}")
        for name in ("beats_per_drug_baseline", "beats_global_baseline"):
            if not isinstance(getattr(self, name), bool):
                _fail("E-SCHEMA-001", f"evaluation/{name}", "a boolean",
                      getattr(self, name))
        if self.status not in (IMPROVEMENT, NO_IMPROVEMENT):
            _fail("E-SCHEMA-001", "evaluation/status",
                  [IMPROVEMENT, NO_IMPROVEMENT], self.status)
        if self.status == IMPROVEMENT and not self.beats_per_drug_baseline:
            _fail("E-EVIDENCE-001", "evaluation/status",
                  "an improvement only when the per-drug baseline is beaten",
                  IMPROVEMENT)
        reasons = _sequence(self.reasons, "evaluation/reasons")
        for reason in reasons:
            _text(reason, "evaluation/reasons")
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "fit_digest": self.fit_digest,
            "variant": self.variant,
            "transform": self.transform,
            "model": self.model.to_dict(),
            "model_train": self.model_train.to_dict(),
            "by_class": {key: value.to_dict() for key, value in self.by_class.items()},
            "per_drug": [item.to_dict() for item in self.per_drug],
            "baseline_per_drug": self.baseline_per_drug.to_dict(),
            "baseline_global": self.baseline_global.to_dict(),
            "delta_per_drug_rmse": self.delta_per_drug_rmse,
            "delta_global_rmse": self.delta_global_rmse,
            "beats_per_drug_baseline": self.beats_per_drug_baseline,
            "beats_global_baseline": self.beats_global_baseline,
            "status": self.status,
            "reasons": list(self.reasons),
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "evaluation/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "fit_digest": self.fit_digest,
            "variant": self.variant,
            "transform": self.transform,
            "model": self.model.to_dict(),
            "model_train": self.model_train.to_dict(),
            "by_class": {key: value.to_dict() for key, value in self.by_class.items()},
            "per_drug": [item.to_dict() for item in self.per_drug],
            "baseline_per_drug": self.baseline_per_drug.to_dict(),
            "baseline_global": self.baseline_global.to_dict(),
            "delta_per_drug_rmse": self.delta_per_drug_rmse,
            "delta_global_rmse": self.delta_global_rmse,
            "beats_per_drug_baseline": self.beats_per_drug_baseline,
            "beats_global_baseline": self.beats_global_baseline,
            "status": self.status,
            "reasons": list(self.reasons),
            "digest": self.digest,
        }


def _training_means(
    dataset: ModelDataset, split: SplitPlan
) -> tuple[Mapping[str, float], Mapping[str, float], float, float]:
    train = split.train_set
    by_drug: dict[str, list[float]] = {}
    by_drug_raw: dict[str, list[float]] = {}
    all_values: list[float] = []
    all_raw: list[float] = []
    for observation in dataset.observations:
        if observation.depmap_id not in train:
            continue
        by_drug.setdefault(observation.broad_id, []).append(observation.response)
        by_drug_raw.setdefault(observation.broad_id, []).append(observation.raw_auc)
        all_values.append(observation.response)
        all_raw.append(observation.raw_auc)
    global_mean = float(np.mean(all_values)) if all_values else 0.0
    global_raw_mean = float(np.mean(all_raw)) if all_raw else 0.0
    return (
        MappingProxyType(
            {broad_id: float(np.mean(values)) for broad_id, values in by_drug.items()}
        ),
        MappingProxyType(
            {broad_id: float(np.mean(values)) for broad_id, values in by_drug_raw.items()}
        ),
        global_mean,
        global_raw_mean,
    )


def evaluate_predictions(
    predictions: PredictionTable,
    dataset: ModelDataset,
    fit: MechanisticFit,
    *,
    config: ModelConfig | None = None,
) -> EvaluationReport:
    """Score the held-out predictions against the declared baselines."""

    if not isinstance(predictions, PredictionTable):
        _fail("E-SCHEMA-001", "evaluation/predictions", "a PredictionTable",
              type(predictions).__name__)
    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "evaluation/dataset", "a ModelDataset",
              type(dataset).__name__)
    configuration = config or DEFAULT_CONFIG
    validation = predictions.subset((SPLIT_ROLE_VALIDATION,))
    training = predictions.subset((SPLIT_ROLE_TRAIN,))
    if not validation:
        _fail("E-NUM-001", "evaluation/validation", "at least one prediction", 0)
    observed = np.asarray(
        [item.observed_response for item in validation], dtype=np.float64
    )
    predicted = np.asarray(
        [item.predicted_response for item in validation], dtype=np.float64
    )
    cells = tuple(item.depmap_id for item in validation)
    raw_observed = np.asarray(
        [item.observed_raw_auc for item in validation], dtype=np.float64
    )
    raw_predicted = np.asarray(
        [item.predicted_raw_auc for item in validation], dtype=np.float64
    )
    model = _metric_set(
        "validation", observed, predicted, cells,
        seed=configuration.seed, n_bootstrap=configuration.n_bootstrap,
        raw_observed=raw_observed, raw_predicted=raw_predicted,
    )
    train_observed = np.asarray(
        [item.observed_response for item in training], dtype=np.float64
    )
    train_predicted = np.asarray(
        [item.predicted_response for item in training], dtype=np.float64
    )
    model_train = _metric_set(
        "train", train_observed, train_predicted,
        tuple(item.depmap_id for item in training),
        seed=configuration.seed, n_bootstrap=0,
        raw_observed=np.asarray(
            [item.observed_raw_auc for item in training], dtype=np.float64
        ),
        raw_predicted=np.asarray(
            [item.predicted_raw_auc for item in training], dtype=np.float64
        ),
    )
    by_class: dict[str, MetricSet] = {}
    for drug_class in MODULE_CLASSES:
        mask = np.asarray([drug_class in item.classes for item in validation], dtype=bool)
        if not mask.any():
            continue
        by_class[drug_class] = _metric_set(
            f"validation:{drug_class}",
            observed[mask], predicted[mask],
            tuple(cell for cell, keep in zip(cells, mask) if keep),
            seed=configuration.seed, n_bootstrap=configuration.n_bootstrap,
            raw_observed=raw_observed[mask], raw_predicted=raw_predicted[mask],
        )
    per_drug: list[DrugMetric] = []
    for drug in dataset.drugs:
        mask = np.asarray(
            [item.broad_id == drug.broad_id for item in validation], dtype=bool
        )
        if not mask.any():
            continue
        subset_cells = tuple(cell for cell, keep in zip(cells, mask) if keep)
        per_drug.append(
            DrugMetric(
                broad_id=drug.broad_id,
                name=drug.name,
                classes=drug.classes,
                n=int(mask.sum()),
                n_cells=len(set(subset_cells)),
                rmse=_rmse(observed[mask], predicted[mask]),
                mae=_mae(observed[mask], predicted[mask]),
                spearman=_spearman(observed[mask], predicted[mask]),
                raw_rmse=_rmse(raw_observed[mask], raw_predicted[mask]),
                raw_mae=_mae(raw_observed[mask], raw_predicted[mask]),
                raw_spearman=_spearman(raw_observed[mask], raw_predicted[mask]),
            )
        )
    plan = _fold_split_plan(dataset, fit)
    drug_means, drug_raw_means, global_mean, global_raw_mean = _training_means(
        dataset, plan
    )
    baseline_response = np.asarray(
        [drug_means.get(item.broad_id, global_mean) for item in validation],
        dtype=np.float64,
    )
    baseline_raw = np.asarray(
        [drug_raw_means.get(item.broad_id, global_raw_mean) for item in validation],
        dtype=np.float64,
    )
    baseline_per_drug = _metric_set(
        "validation:baseline_per_drug_mean", observed, baseline_response, cells,
        seed=configuration.seed, n_bootstrap=configuration.n_bootstrap,
        raw_observed=raw_observed, raw_predicted=baseline_raw,
    )
    global_response = np.full(observed.shape, global_mean, dtype=np.float64)
    global_raw = np.full(observed.shape, global_raw_mean, dtype=np.float64)
    baseline_global = _metric_set(
        "validation:baseline_global_mean", observed, global_response, cells,
        seed=configuration.seed, n_bootstrap=configuration.n_bootstrap,
        raw_observed=raw_observed, raw_predicted=global_raw,
    )
    delta_per_drug: float | None = None
    delta_global: float | None = None
    reasons: list[str] = []
    beats_per_drug = False
    beats_global = False
    if model.rmse is not None and baseline_per_drug.rmse is not None:
        delta_per_drug = model.rmse - baseline_per_drug.rmse
        beats_per_drug = delta_per_drug < 0.0
        reasons.append(
            "beats_per_drug_mean_baseline" if beats_per_drug
            else "does_not_beat_per_drug_mean_baseline"
        )
    if model.rmse is not None and baseline_global.rmse is not None:
        delta_global = model.rmse - baseline_global.rmse
        beats_global = delta_global < 0.0
        reasons.append(
            "beats_global_mean_baseline" if beats_global
            else "does_not_beat_global_mean_baseline"
        )
    status = IMPROVEMENT if beats_per_drug else NO_IMPROVEMENT
    if not reasons:  # pragma: no cover - guarded by validation non-empty
        reasons.append("metrics_unavailable")
        status = NO_IMPROVEMENT
    return EvaluationReport(
        schema=EVALUATION_SCHEMA,
        dataset_digest=dataset.digest,
        fit_digest=fit.digest,
        variant=fit.variant,
        transform=fit.transform,
        model=model,
        model_train=model_train,
        by_class=MappingProxyType(by_class),
        per_drug=tuple(per_drug),
        baseline_per_drug=baseline_per_drug,
        baseline_global=baseline_global,
        delta_per_drug_rmse=delta_per_drug,
        delta_global_rmse=delta_global,
        beats_per_drug_baseline=beats_per_drug,
        beats_global_baseline=beats_global,
        status=status,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Literature claims: observed versus predicted group differences with CI


def _cluster_difference_ci(
    values: np.ndarray,
    cells: Sequence[str],
    mutant_cells: frozenset[str],
    *,
    seed: int,
    part: str,
    n_bootstrap: int,
) -> tuple[float, tuple[float, float] | None]:
    """Cell-line cluster bootstrap of ``mean(mutant) - mean(wild type)``.

    The cell line is the resampling unit because one cell line contributes many
    drug rows; resampling rows would understate the interval.
    """

    values = np.asarray(values, dtype=np.float64)
    grouped: dict[str, list[float]] = {}
    for value, cell in zip(values, cells):
        grouped.setdefault(cell, []).append(float(value))
    mutant_present = sorted(cell for cell in grouped if cell in mutant_cells)
    wild_present = sorted(cell for cell in grouped if cell not in mutant_cells)
    if not mutant_present or not wild_present:
        return float("nan"), None
    arrays = {cell: np.asarray(items, dtype=np.float64) for cell, items in grouped.items()}

    def _mean(cell_list: Sequence[str]) -> float:
        stacked = np.concatenate([arrays[cell] for cell in cell_list])
        return float(stacked.mean())

    point = _mean(mutant_present) - _mean(wild_present)
    if n_bootstrap <= 0 or len(mutant_present) < 2 or len(wild_present) < 2:
        return point, None
    rng = _rng(seed, "cluster_difference", part)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        mutant_draw = [
            mutant_present[index]
            for index in rng.integers(0, len(mutant_present), size=len(mutant_present))
        ]
        wild_draw = [
            wild_present[index]
            for index in rng.integers(0, len(wild_present), size=len(wild_present))
        ]
        samples.append(_mean(mutant_draw) - _mean(wild_draw))
    interval = _percentile_interval(samples)
    return point, interval


@dataclass(frozen=True)
class ClaimResult(FrozenSpec):
    """Frozen adjudication of one declared literature claim."""

    schema: str
    claim_id: str
    gene: str
    drug_classes: tuple[str, ...]
    expected_direction: str
    status: str
    reasons: tuple[str, ...]
    eligible_drugs: tuple[str, ...]
    unadjudicated_module_drugs: tuple[str, ...]
    n_mutant_cells: int
    n_wild_type_cells: int
    n_mutant_observations: int
    n_wild_type_observations: int
    observed_diff: float | None
    observed_ci: tuple[float, float] | None
    predicted_diff: float | None
    predicted_ci: tuple[float, float] | None
    observed_raw_diff: float | None
    observed_raw_ci: tuple[float, float] | None
    predicted_raw_diff: float | None
    predicted_raw_ci: tuple[float, float] | None
    audit_full_cohort_observed_diff: float | None
    bootstrap_replicates: int
    seed: int
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != CLAIM_SCHEMA:
            _fail("E-SCHEMA-001", "claim/schema", CLAIM_SCHEMA, self.schema)
        _text(self.claim_id, "claim/claim_id")
        if self.gene not in HOTSPOT_GENES:
            _fail("E-MAP-001", "claim/gene", list(HOTSPOT_GENES), self.gene)
        _sequence(self.drug_classes, "claim/drug_classes", minimum=1)
        if self.expected_direction not in CLAIM_DIRECTIONS:
            _fail("E-SCHEMA-001", "claim/expected_direction",
                  list(CLAIM_DIRECTIONS), self.expected_direction)
        if self.status not in CLAIM_STATUSES:
            _fail("E-SCHEMA-001", "claim/status", list(CLAIM_STATUSES), self.status)
        reasons = _sequence(self.reasons, "claim/reasons")
        for reason in reasons:
            if reason not in CLAIM_REASONS:
                _fail("E-SCHEMA-001", "claim/reasons", sorted(CLAIM_REASONS), reason)
        for name in ("eligible_drugs", "unadjudicated_module_drugs"):
            for item in _sequence(getattr(self, name), f"claim/{name}"):
                _text(item, f"claim/{name}")
        for name in (
            "n_mutant_cells", "n_wild_type_cells", "n_mutant_observations",
            "n_wild_type_observations", "bootstrap_replicates",
        ):
            _integer(getattr(self, name), f"claim/{name}")
        _integer(self.seed, "claim/seed")
        for name in (
            "observed_diff", "predicted_diff", "observed_raw_diff",
            "predicted_raw_diff", "audit_full_cohort_observed_diff",
        ):
            value = getattr(self, name)
            if value is not None:
                _number(value, f"claim/{name}")
        for name in (
            "observed_ci", "predicted_ci", "observed_raw_ci", "predicted_raw_ci",
        ):
            value = getattr(self, name)
            if value is not None:
                pair = _sequence(value, f"claim/{name}", minimum=2)
                if len(pair) != 2:
                    _fail("E-SCHEMA-001", f"claim/{name}",
                          "a (lower, upper) pair", pair)
        if self.status == SUPPORTED:
            if self.observed_ci is None or self.predicted_ci is None:
                _fail("E-EVIDENCE-001", "claim/status",
                      "bootstrap intervals for a SUPPORTED claim", None)
        if self.status == NOT_TESTABLE and not reasons:
            _fail("E-SCHEMA-001", "claim/reasons", "a refusal reason", ())
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "claim_id": self.claim_id,
            "gene": self.gene,
            "drug_classes": list(self.drug_classes),
            "expected_direction": self.expected_direction,
            "status": self.status,
            "reasons": list(self.reasons),
            "eligible_drugs": list(self.eligible_drugs),
            "unadjudicated_module_drugs": list(self.unadjudicated_module_drugs),
            "n_mutant_cells": self.n_mutant_cells,
            "n_wild_type_cells": self.n_wild_type_cells,
            "n_mutant_observations": self.n_mutant_observations,
            "n_wild_type_observations": self.n_wild_type_observations,
            "observed_diff": self.observed_diff,
            "observed_ci": None if self.observed_ci is None else list(self.observed_ci),
            "predicted_diff": self.predicted_diff,
            "predicted_ci": (
                None if self.predicted_ci is None else list(self.predicted_ci)
            ),
            "observed_raw_diff": self.observed_raw_diff,
            "observed_raw_ci": (
                None if self.observed_raw_ci is None else list(self.observed_raw_ci)
            ),
            "predicted_raw_diff": self.predicted_raw_diff,
            "predicted_raw_ci": (
                None if self.predicted_raw_ci is None else list(self.predicted_raw_ci)
            ),
            "audit_full_cohort_observed_diff": self.audit_full_cohort_observed_diff,
            "bootstrap_replicates": self.bootstrap_replicates,
            "seed": self.seed,
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "claim/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "claim_id": self.claim_id,
            "gene": self.gene,
            "drug_classes": list(self.drug_classes),
            "expected_direction": self.expected_direction,
            "status": self.status,
            "reasons": list(self.reasons),
            "eligible_drugs": list(self.eligible_drugs),
            "unadjudicated_module_drugs": list(self.unadjudicated_module_drugs),
            "n_mutant_cells": self.n_mutant_cells,
            "n_wild_type_cells": self.n_wild_type_cells,
            "n_mutant_observations": self.n_mutant_observations,
            "n_wild_type_observations": self.n_wild_type_observations,
            "observed_diff": self.observed_diff,
            "observed_ci": None if self.observed_ci is None else list(self.observed_ci),
            "predicted_diff": self.predicted_diff,
            "predicted_ci": (
                None if self.predicted_ci is None else list(self.predicted_ci)
            ),
            "observed_raw_diff": self.observed_raw_diff,
            "observed_raw_ci": (
                None if self.observed_raw_ci is None else list(self.observed_raw_ci)
            ),
            "predicted_raw_diff": self.predicted_raw_diff,
            "predicted_raw_ci": (
                None if self.predicted_raw_ci is None else list(self.predicted_raw_ci)
            ),
            "audit_full_cohort_observed_diff": self.audit_full_cohort_observed_diff,
            "bootstrap_replicates": self.bootstrap_replicates,
            "seed": self.seed,
            "digest": self.digest,
        }


def _adjudicate_claim(
    claim: ClaimSpec,
    *,
    n_mutant_cells: int,
    n_wild_type_cells: int,
    n_mutant_observations: int,
    n_wild_type_observations: int,
    observed_diff: float | None,
    observed_ci: tuple[float, float] | None,
    predicted_diff: float | None,
    predicted_ci: tuple[float, float] | None,
    observed_raw_diff: float | None,
    config: ModelConfig,
) -> tuple[str, tuple[str, ...]]:
    """Frozen adjudication rule: both effects must be established to support."""

    if n_mutant_cells < config.min_group_cells:
        return NOT_TESTABLE, ("insufficient_mutant_cells",)
    if n_wild_type_cells < config.min_group_cells:
        return NOT_TESTABLE, ("insufficient_wild_type_cells",)
    if (
        n_mutant_observations < config.min_observations
        or n_wild_type_observations < config.min_observations
    ):
        return NOT_TESTABLE, ("insufficient_observations",)
    if observed_ci is None or predicted_ci is None:
        return NOT_TESTABLE, ("observed_effect_not_established",)
    lower_expected = claim.expected_direction == DIRECTION_LOWER
    observed_expected = (
        observed_ci[1] < 0.0 if lower_expected else observed_ci[0] > 0.0
    )
    observed_opposite = (
        observed_ci[0] > 0.0 if lower_expected else observed_ci[1] < 0.0
    )
    predicted_expected = (
        predicted_ci[1] < 0.0 if lower_expected else predicted_ci[0] > 0.0
    )
    predicted_opposite = (
        predicted_ci[0] > 0.0 if lower_expected else predicted_ci[1] < 0.0
    )
    if (
        observed_raw_diff is not None
        and observed_diff is not None
        and abs(observed_raw_diff) > 1e-12
        and abs(observed_diff) > 1e-12
        and (observed_raw_diff < 0.0) != (observed_diff < 0.0)
    ):
        return NOT_TESTABLE, ("raw_scale_direction_disagrees",)
    if observed_opposite:
        return CONTRADICTED, ("observed_direction_opposite_expected",)
    if not observed_expected:
        return NOT_TESTABLE, ("observed_effect_not_established",)
    if predicted_opposite:
        return CONTRADICTED, ("predicted_direction_opposite_observed",)
    if predicted_expected:
        return SUPPORTED, ("observed_and_predicted_effect_established",)
    return NOT_TESTABLE, ("predicted_effect_not_established",)


def _claim_result(
    claim: ClaimSpec,
    *,
    status: str,
    reasons: tuple[str, ...],
    eligible_drugs: tuple[str, ...] = (),
    unadjudicated: tuple[str, ...] = (),
    n_mutant_cells: int = 0,
    n_wild_type_cells: int = 0,
    n_mutant_observations: int = 0,
    n_wild_type_observations: int = 0,
    observed_diff: float | None = None,
    observed_ci: tuple[float, float] | None = None,
    predicted_diff: float | None = None,
    predicted_ci: tuple[float, float] | None = None,
    observed_raw_diff: float | None = None,
    observed_raw_ci: tuple[float, float] | None = None,
    predicted_raw_diff: float | None = None,
    predicted_raw_ci: tuple[float, float] | None = None,
    audit_full_cohort_observed_diff: float | None = None,
    bootstrap_replicates: int = 0,
    seed: int = 0,
) -> ClaimResult:
    return ClaimResult(
        schema=CLAIM_SCHEMA,
        claim_id=claim.claim_id,
        gene=claim.gene,
        drug_classes=claim.drug_classes,
        expected_direction=claim.expected_direction,
        status=status,
        reasons=reasons,
        eligible_drugs=eligible_drugs,
        unadjudicated_module_drugs=unadjudicated,
        n_mutant_cells=n_mutant_cells,
        n_wild_type_cells=n_wild_type_cells,
        n_mutant_observations=n_mutant_observations,
        n_wild_type_observations=n_wild_type_observations,
        observed_diff=observed_diff,
        observed_ci=observed_ci,
        predicted_diff=predicted_diff,
        predicted_ci=predicted_ci,
        observed_raw_diff=observed_raw_diff,
        observed_raw_ci=observed_raw_ci,
        predicted_raw_diff=predicted_raw_diff,
        predicted_raw_ci=predicted_raw_ci,
        audit_full_cohort_observed_diff=audit_full_cohort_observed_diff,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )


def _point_difference(
    values: np.ndarray, cells: Sequence[str], mutant_cells: frozenset[str]
) -> float | None:
    grouped: dict[str, list[float]] = {}
    for value, cell in zip(values, cells):
        grouped.setdefault(cell, []).append(float(value))
    mutant_values = [
        value for cell, items in grouped.items() if cell in mutant_cells
        for value in items
    ]
    wild_values = [
        value for cell, items in grouped.items() if cell not in mutant_cells
        for value in items
    ]
    if not mutant_values or not wild_values:
        return None
    return float(np.mean(mutant_values) - np.mean(wild_values))


def evaluate_claims(
    predictions: PredictionTable,
    dataset: ModelDataset,
    fit: MechanisticFit,
    *,
    config: ModelConfig | None = None,
    labels: Mapping[str, Mapping[str, bool]] | None = None,
) -> tuple[ClaimResult, ...]:
    """Adjudicate the frozen claims on the held-out cells only.

    Observed and predicted group differences are both computed on the
    validation cell lines with a cell-line cluster bootstrap interval; the
    full-cohort observed difference is reported separately as an audit value
    and never used for the status.
    """

    if not isinstance(predictions, PredictionTable):
        _fail("E-SCHEMA-001", "claims/predictions", "a PredictionTable",
              type(predictions).__name__)
    configuration = config or DEFAULT_CONFIG
    claim_labels = dataset.labels() if labels is None else labels
    if not isinstance(claim_labels, Mapping):
        _fail("E-SCHEMA-001", "claims/labels", "a cell -> genes mapping", type(claim_labels))
    for cell in dataset.cell_line_ids:
        if cell not in claim_labels:
            _fail("E-MAP-001", "claims/labels", "a label for every cell line", cell)
        for gene in HOTSPOT_GENES:
            if gene not in claim_labels[cell]:
                _fail("E-MAP-001", "claims/labels", "a label for every hotspot gene",
                      (cell, gene))
    validation = predictions.subset((SPLIT_ROLE_VALIDATION,))
    all_predictions = predictions.predictions
    if not validation:
        _fail("E-NUM-001", "claims/validation", "at least one prediction", 0)
    results: list[ClaimResult] = []
    for index, claim in enumerate(CLAIM_SPECS):
        classes = set(claim.drug_classes)
        eligible = tuple(
            sorted(
                drug.broad_id
                for drug in dataset.drugs
                if classes & set(drug.classes)
            )
        )
        unadjudicated = tuple(
            sorted(
                item.broad_id
                for item in dataset.unadjudicated
                if classes & set(item.classes)
            )
        )
        subset = [item for item in validation if item.broad_id in set(eligible)]
        if not eligible or not subset:
            results.append(_claim_result(
                claim,
                status=NOT_TESTABLE,
                reasons=("no_adjudicated_module_drug",),
                eligible_drugs=eligible,
                unadjudicated=unadjudicated,
                seed=configuration.seed,
            ))
            continue
        mutant_all = frozenset(
            cell for cell in dataset.cell_line_ids if claim_labels[cell][claim.gene]
        )
        wild_all = frozenset(dataset.cell_line_ids) - mutant_all
        present = {item.depmap_id for item in subset}
        mutant_cells = mutant_all & present
        wild_cells = wild_all & present
        mutant_rows = [item for item in subset if item.depmap_id in mutant_cells]
        wild_rows = [item for item in subset if item.depmap_id in wild_cells]
        if not mutant_rows or not wild_rows:
            results.append(_claim_result(
                claim,
                status=NOT_TESTABLE,
                reasons=(
                    "insufficient_mutant_cells" if not mutant_rows
                    else "insufficient_wild_type_cells",
                ),
                eligible_drugs=eligible,
                unadjudicated=unadjudicated,
                n_mutant_cells=len(mutant_cells),
                n_wild_type_cells=len(wild_cells),
                n_mutant_observations=len(mutant_rows),
                n_wild_type_observations=len(wild_rows),
                seed=configuration.seed,
            ))
            continue
        observed = np.asarray(
            [item.observed_response for item in subset], dtype=np.float64
        )
        predicted = np.asarray(
            [item.predicted_response for item in subset], dtype=np.float64
        )
        raw_observed = np.asarray(
            [item.observed_raw_auc for item in subset], dtype=np.float64
        )
        raw_predicted = np.asarray(
            [item.predicted_raw_auc for item in subset], dtype=np.float64
        )
        cells = tuple(item.depmap_id for item in subset)
        observed_diff, observed_ci = _cluster_difference_ci(
            observed, cells, mutant_cells,
            seed=configuration.seed, part=f"{claim.claim_id}:observed",
            n_bootstrap=configuration.n_bootstrap,
        )
        predicted_diff, predicted_ci = _cluster_difference_ci(
            predicted, cells, mutant_cells,
            seed=configuration.seed, part=f"{claim.claim_id}:predicted",
            n_bootstrap=configuration.n_bootstrap,
        )
        observed_raw_diff, observed_raw_ci = _cluster_difference_ci(
            raw_observed, cells, mutant_cells,
            seed=configuration.seed, part=f"{claim.claim_id}:observed_raw",
            n_bootstrap=configuration.n_bootstrap,
        )
        predicted_raw_diff, predicted_raw_ci = _cluster_difference_ci(
            raw_predicted, cells, mutant_cells,
            seed=configuration.seed, part=f"{claim.claim_id}:predicted_raw",
            n_bootstrap=configuration.n_bootstrap,
        )
        audit_values = np.asarray(
            [item.observed_response for item in all_predictions
             if item.broad_id in set(eligible)],
            dtype=np.float64,
        )
        audit_cells = tuple(
            item.depmap_id for item in all_predictions if item.broad_id in set(eligible)
        )
        audit_diff = _point_difference(audit_values, audit_cells, mutant_all)
        status, reasons = _adjudicate_claim(
            claim,
            n_mutant_cells=len(mutant_cells),
            n_wild_type_cells=len(wild_cells),
            n_mutant_observations=len(mutant_rows),
            n_wild_type_observations=len(wild_rows),
            observed_diff=observed_diff,
            observed_ci=observed_ci,
            predicted_diff=predicted_diff,
            predicted_ci=predicted_ci,
            observed_raw_diff=observed_raw_diff,
            config=configuration,
        )
        results.append(_claim_result(
            claim,
            status=status,
            reasons=reasons,
            eligible_drugs=eligible,
            unadjudicated=unadjudicated,
            n_mutant_cells=len(mutant_cells),
            n_wild_type_cells=len(wild_cells),
            n_mutant_observations=len(mutant_rows),
            n_wild_type_observations=len(wild_rows),
            observed_diff=observed_diff,
            observed_ci=observed_ci,
            predicted_diff=predicted_diff,
            predicted_ci=predicted_ci,
            observed_raw_diff=observed_raw_diff,
            observed_raw_ci=observed_raw_ci,
            predicted_raw_diff=predicted_raw_diff,
            predicted_raw_ci=predicted_raw_ci,
            audit_full_cohort_observed_diff=audit_diff,
            bootstrap_replicates=configuration.n_bootstrap,
            seed=configuration.seed + index,
        ))
    return tuple(results)


def _refused_claims(
    reason: str,
    config: ModelConfig,
    dataset: ModelDataset | None = None,
) -> tuple[ClaimResult, ...]:
    results: list[ClaimResult] = []
    for claim in CLAIM_SPECS:
        classes = set(claim.drug_classes)
        eligible = (
            tuple(sorted(
                drug.broad_id for drug in dataset.drugs
                if classes & set(drug.classes)
            )) if dataset is not None else ()
        )
        unadjudicated = (
            tuple(sorted(
                item.broad_id for item in dataset.unadjudicated
                if classes & set(item.classes)
            )) if dataset is not None else ()
        )
        results.append(_claim_result(
            claim,
            status=NOT_TESTABLE,
            reasons=(reason,),
            eligible_drugs=eligible,
            unadjudicated=unadjudicated,
            bootstrap_replicates=0,
            seed=config.seed,
        ))
    return tuple(results)


# ---------------------------------------------------------------------------
# Negative controls: shuffled labels, shuffled genotypes and random features


_CONTROL_HOTSPOT_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "BRAF": ("p.V600E", "p.K601E", "p.G469A"),
        "KRAS": ("p.G12D", "p.G12C", "p.Q61H", "p.G13D"),
        "NRAS": ("p.Q61R", "p.G13D", "p.G12D"),
    }
)


def _rebuild_dataset(
    dataset: ModelDataset,
    *,
    cells: Sequence[CellLineInputs],
    observations: Sequence[CellDrugObservation],
    control_id: str,
) -> ModelDataset:
    summary = dict(dataset.source_summary)
    summary["negative_control"] = control_id
    return build_model_dataset(
        cells,
        dataset.drugs,
        observations,
        transform=dataset.transform,
        source_kind=dataset.source_kind,
        unadjudicated=dataset.unadjudicated,
        excluded=dataset.excluded,
        source_summary=summary,
    )


def _permuted_response_dataset(dataset: ModelDataset, seed: int) -> ModelDataset:
    rng = _rng(seed, "control", "shuffled_response_labels")
    order = rng.permutation(len(dataset.observations))
    observations = tuple(
        CellDrugObservation(
            depmap_id=observation.depmap_id,
            broad_id=observation.broad_id,
            response=dataset.observations[int(source_index)].response,
            raw_auc=dataset.observations[int(source_index)].raw_auc,
            n_screen_rows=observation.n_screen_rows,
            screen_ids=observation.screen_ids,
        )
        for observation, source_index in zip(dataset.observations, order)
    )
    return _rebuild_dataset(
        dataset,
        cells=dataset.cells,
        observations=observations,
        control_id="shuffled_response_labels",
    )


def _permuted_genotype_dataset(dataset: ModelDataset, seed: int) -> ModelDataset:
    rng = _rng(seed, "control", "shuffled_mutation_labels")
    order = rng.permutation(len(dataset.cells))
    cells = tuple(
        CellLineInputs(
            profile=cell.profile,
            hotspot_variants={
                gene: tuple(values)
                for gene, values in dataset.cells[int(source_index)].hotspot_variants.items()
            },
            expression_log2=dict(cell.expression_log2),
        )
        for cell, source_index in zip(dataset.cells, order)
    )
    return _rebuild_dataset(
        dataset,
        cells=cells,
        observations=dataset.observations,
        control_id="shuffled_mutation_labels",
    )


def _random_feature_dataset(dataset: ModelDataset, seed: int) -> ModelDataset:
    from .stage_n_pathways import is_hotspot_variant  # frozen rule

    rng = _rng(seed, "control", "random_pathway_features")
    prevalence: dict[str, float] = {}
    for gene in HOTSPOT_GENES:
        calls = sum(1 for cell in dataset.cells if cell.hotspot_call(gene))
        prevalence[gene] = calls / len(dataset.cells)
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for gene in EXPRESSION_GENES:
        values = [
            float(cell.expression_log2[gene])
            for cell in dataset.cells
            if cell.expression_log2[gene] is not None
        ]
        means[gene] = float(np.mean(values)) if values else 0.0
        stds[gene] = float(np.std(values)) if len(values) > 1 else 0.0
    cells: list[CellLineInputs] = []
    for cell in dataset.cells:
        variants: dict[str, tuple[str, ...]] = {}
        for gene in HOTSPOT_GENES:
            if float(rng.random()) >= prevalence[gene]:
                continue
            choices = _CONTROL_HOTSPOT_VARIANTS[gene]
            variant = choices[int(rng.integers(0, len(choices)))]
            if not is_hotspot_variant(gene, variant):  # pragma: no cover - frozen rule
                _fail("E-EVIDENCE-001", "control/hotspot", "a hotspot variant", variant)
            variants[gene] = (variant,)
        expression = {
            gene: (
                None
                if stds[gene] == 0.0
                else float(means[gene] + stds[gene] * rng.normal())
            )
            for gene in EXPRESSION_GENES
        }
        cells.append(
            CellLineInputs(
                profile=cell.profile,
                hotspot_variants=variants,
                expression_log2=expression,
            )
        )
    return _rebuild_dataset(
        dataset,
        cells=tuple(cells),
        observations=dataset.observations,
        control_id="random_pathway_features",
    )


@dataclass(frozen=True)
class NegativeControlCase(FrozenSpec):
    """One declared negative control: it must not produce a supported claim."""

    control_id: str
    description: str
    dataset_digest: str
    split_digest: str
    fit_status: str
    fit_digest: str
    claims: tuple[ClaimResult, ...]
    supported_claim_ids: tuple[str, ...]
    passed: bool
    reasons: tuple[str, ...]
    seed: int

    def __post_init__(self) -> None:
        _text(self.control_id, "negative_control/control_id")
        _text(self.description, "negative_control/description")
        _sha256(self.dataset_digest, "negative_control/dataset_digest")
        _sha256(self.split_digest, "negative_control/split_digest")
        if self.fit_status not in FIT_STATUSES:
            _fail("E-SCHEMA-001", "negative_control/fit_status",
                  list(FIT_STATUSES), self.fit_status)
        _sha256(self.fit_digest, "negative_control/fit_digest")
        for item in _sequence(self.claims, "negative_control/claims"):
            if not isinstance(item, ClaimResult):
                _fail("E-SCHEMA-001", "negative_control/claims", "ClaimResult",
                      type(item).__name__)
        for item in _sequence(self.supported_claim_ids,
                              "negative_control/supported_claim_ids"):
            _text(item, "negative_control/supported_claim_ids")
        if not isinstance(self.passed, bool):
            _fail("E-SCHEMA-001", "negative_control/passed", "a boolean", self.passed)
        if self.passed and self.supported_claim_ids:
            _fail("E-EVIDENCE-001", "negative_control/passed",
                  "a passing control without a supported claim",
                  self.supported_claim_ids)
        for reason in _sequence(self.reasons, "negative_control/reasons"):
            _text(reason, "negative_control/reasons")
        _integer(self.seed, "negative_control/seed")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "description": self.description,
            "dataset_digest": self.dataset_digest,
            "split_digest": self.split_digest,
            "fit_status": self.fit_status,
            "fit_digest": self.fit_digest,
            "claims": [item.to_dict() for item in self.claims],
            "supported_claim_ids": list(self.supported_claim_ids),
            "passed": self.passed,
            "reasons": list(self.reasons),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class NegativeControlReport(FrozenSpec):
    """Frozen negative-control evidence (false support is a hard failure)."""

    schema: str
    cases: tuple[NegativeControlCase, ...]
    passed: bool
    policy: Mapping[str, Any]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != NEGATIVE_CONTROL_SCHEMA:
            _fail("E-SCHEMA-001", "negative_controls/schema",
                  NEGATIVE_CONTROL_SCHEMA, self.schema)
        cases = _sequence(self.cases, "negative_controls/cases", minimum=1)
        ids = []
        for item in cases:
            if not isinstance(item, NegativeControlCase):
                _fail("E-SCHEMA-001", "negative_controls/cases",
                      "NegativeControlCase", type(item).__name__)
            ids.append(item.control_id)
        if tuple(sorted(ids)) != tuple(ids):
            _fail("E-SCHEMA-001", "negative_controls/cases", "sorted control ids", ids)
        if not isinstance(self.passed, bool):
            _fail("E-SCHEMA-001", "negative_controls/passed", "a boolean", self.passed)
        expected_passed = all(item.passed for item in cases)
        if self.passed is not expected_passed:
            _fail("E-REF-001", "negative_controls/passed", expected_passed, self.passed)
        _mapping(self.policy, "negative_controls/policy")
        super().__post_init__()
        payload = {
            "schema": self.schema,
            "cases": [item.to_dict() for item in self.cases],
            "passed": self.passed,
            "policy": _plain(self.policy),
        }
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "negative_controls/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "cases": [item.to_dict() for item in self.cases],
            "passed": self.passed,
            "policy": _plain(self.policy),
            "digest": self.digest,
        }


_NEGATIVE_CONTROL_POLICY: Mapping[str, Any] = MappingProxyType(
    {
        "controls_required": True,
        "false_support_tolerance": 0,
        "resampling_unit": "cell_line",
        "shuffled_response_labels": "permute observed responses across the fixed design",
        "shuffled_mutation_labels": "permute hotspot calls across cell lines",
        "random_pathway_features": (
            "replace hotspot calls and expression values with seeded random "
            "features while grouping the claims by the real labels"
        ),
    }
)


def run_negative_controls(
    dataset: ModelDataset,
    *,
    config: ModelConfig | None = None,
    variant: str | ModelVariantSpec = "shared",
) -> NegativeControlReport:
    """Run the three declared negative controls; support is a hard failure."""

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "controls/dataset", "a ModelDataset",
              type(dataset).__name__)
    configuration = config or DEFAULT_CONFIG
    spec = resolve_variant(variant)
    controls = (
        (
            "shuffled_response_labels",
            _permuted_response_dataset,
            "real",
            "permute observed responses across the fixed cell-drug design",
        ),
        (
            "shuffled_mutation_labels",
            _permuted_genotype_dataset,
            "control",
            "permute hotspot calls across cell lines",
        ),
        (
            "random_pathway_features",
            _random_feature_dataset,
            "real",
            "replace pathway input features with seeded random values",
        ),
    )
    cases: list[NegativeControlCase] = []
    for index, (control_id, builder, label_source, description) in enumerate(controls):
        seed = configuration.seed + configuration.control_seed_offset + index
        control_dataset = builder(dataset, seed)
        plan = group_splits(
            control_dataset,
            seed=configuration.seed,
            validation_fraction=configuration.validation_fraction,
        )
        fit = fit_mechanistic_model(control_dataset, plan, spec, config=configuration)
        if fit.status != FIT_OK:
            claims = _refused_claims("control_fit_refused", configuration, control_dataset)
            cases.append(
                NegativeControlCase(
                    control_id=control_id,
                    description=description,
                    dataset_digest=control_dataset.digest,
                    split_digest=plan.digest,
                    fit_status=fit.status,
                    fit_digest=fit.digest,
                    claims=claims,
                    supported_claim_ids=(),
                    passed=True,
                    reasons=(f"control fit {fit.status} refuses to adjudicate",),
                    seed=seed,
                )
            )
            continue
        predictions = predict_dataset(control_dataset, fit, plan)
        labels = dataset.labels() if label_source == "real" else control_dataset.labels()
        claims = evaluate_claims(
            predictions, control_dataset, fit, config=configuration, labels=labels
        )
        supported = tuple(
            claim.claim_id for claim in claims if claim.status == SUPPORTED
        )
        cases.append(
            NegativeControlCase(
                control_id=control_id,
                description=description,
                dataset_digest=control_dataset.digest,
                split_digest=plan.digest,
                fit_status=fit.status,
                fit_digest=fit.digest,
                claims=claims,
                supported_claim_ids=supported,
                passed=not supported,
                reasons=(
                    () if not supported
                    else (f"false_support:{','.join(supported)}",)
                ),
                seed=seed,
            )
        )
    cases.sort(key=lambda item: item.control_id)
    return NegativeControlReport(
        schema=NEGATIVE_CONTROL_SCHEMA,
        cases=tuple(cases),
        passed=all(item.passed for item in cases),
        policy=_NEGATIVE_CONTROL_POLICY,
    )


# ---------------------------------------------------------------------------
# Frozen model report and the declared pipeline


@dataclass(frozen=True)
class VariantResult(FrozenSpec):
    """One declared variant: its fit, its held-out evaluation and its claims."""

    variant: ModelVariantSpec
    fit: MechanisticFit
    prediction_digest: str | None
    evaluation: EvaluationReport | None
    claims: tuple[ClaimResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.variant, ModelVariantSpec):
            _fail("E-SCHEMA-001", "variant_result/variant", "a ModelVariantSpec",
                  type(self.variant).__name__)
        if not isinstance(self.fit, MechanisticFit):
            _fail("E-SCHEMA-001", "variant_result/fit", "a MechanisticFit",
                  type(self.fit).__name__)
        if self.fit.variant != self.variant.name:
            _fail("E-MAP-001", "variant_result/variant", self.fit.variant,
                  self.variant.name)
        if self.prediction_digest is not None:
            _sha256(self.prediction_digest, "variant_result/prediction_digest")
        if self.evaluation is not None:
            if not isinstance(self.evaluation, EvaluationReport):
                _fail("E-SCHEMA-001", "variant_result/evaluation",
                      "an EvaluationReport", type(self.evaluation).__name__)
            if self.fit.status != FIT_OK:
                _fail("E-EVIDENCE-001", "variant_result/evaluation",
                      "no evaluation for a refused fit", self.fit.status)
        for item in _sequence(self.claims, "variant_result/claims"):
            if not isinstance(item, ClaimResult):
                _fail("E-SCHEMA-001", "variant_result/claims", "ClaimResult",
                      type(item).__name__)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant.to_dict(),
            "fit": self.fit.to_dict(),
            "prediction_digest": self.prediction_digest,
            "evaluation": (
                None if self.evaluation is None else self.evaluation.to_dict()
            ),
            "claims": [item.to_dict() for item in self.claims],
        }


@dataclass(frozen=True)
class ModelReadiness(FrozenSpec):
    """Frozen readiness flags: the closed claims stay closed."""

    schema: str
    prediction_ready: bool
    mechanism_claim_ready: bool
    causal_claim_ready: bool
    absolute_claim_ready: bool
    time_resolved_claim_ready: bool
    network_used: bool
    real_data: bool
    synthetic_only: bool
    per_cell_parameters: bool
    black_box: bool
    claims_adjudicated: bool

    def __post_init__(self) -> None:
        if self.schema != READINESS_SCHEMA:
            _fail("E-SCHEMA-001", "readiness/schema", READINESS_SCHEMA, self.schema)
        for item in dataclass_fields(self):
            if item.name == "schema":
                continue
            value = getattr(self, item.name)
            if not isinstance(value, bool):
                _fail("E-SCHEMA-001", f"readiness/{item.name}", "a boolean", value)
        for name in (
            "mechanism_claim_ready",
            "causal_claim_ready",
            "absolute_claim_ready",
            "time_resolved_claim_ready",
            "network_used",
            "per_cell_parameters",
            "black_box",
        ):
            if getattr(self, name):
                _fail("E-EVIDENCE-001", f"readiness/{name}", False, True,
                      remedy="The Stage N-2 boundaries are closed by declaration.")
        if self.real_data is self.synthetic_only:
            _fail("E-MAP-001", "readiness", "exactly one data provenance",
                  {"real_data": self.real_data, "synthetic_only": self.synthetic_only})
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "prediction_ready": self.prediction_ready,
            "mechanism_claim_ready": self.mechanism_claim_ready,
            "causal_claim_ready": self.causal_claim_ready,
            "absolute_claim_ready": self.absolute_claim_ready,
            "time_resolved_claim_ready": self.time_resolved_claim_ready,
            "network_used": self.network_used,
            "real_data": self.real_data,
            "synthetic_only": self.synthetic_only,
            "per_cell_parameters": self.per_cell_parameters,
            "black_box": self.black_box,
            "claims_adjudicated": self.claims_adjudicated,
        }


_DECLARED_POLICY: Mapping[str, Any] = MappingProxyType(
    {
        "model_formula": MODEL_FORMULA,
        "observation_model": OBSERVATION_MODEL,
        "fit_method": FIT_METHOD,
        "variants_compared": True,
        "train_fold_zscore_only": True,
        "aggregation_policy": "median_over_passed_str_profiling_rows",
        "grouped_by_cell_line": True,
        "no_per_cell_parameters": True,
        "no_black_box": True,
        "baselines_required": True,
        "claims_preregistered": True,
        "negative_controls_required": True,
        "unadjudicated_excluded": True,
        "no_absolute_concentration_claim": True,
        "no_time_resolved_claim": True,
        "no_causal_claim": True,
        "no_clinical_claim": True,
        "network_used": False,
    }
)


def _dataset_summary(dataset: ModelDataset) -> dict[str, Any]:
    return {
        "source_kind": dataset.source_kind,
        "transform": dataset.transform,
        "transform_formula": TRANSFORM_FORMULAS[dataset.transform],
        "cell_lines": len(dataset.cells),
        "drugs": len(dataset.drugs),
        "unadjudicated_module_drugs": len(dataset.unadjudicated),
        "observations": len(dataset.observations),
        "excluded_rows": {
            item.kind: item.count for item in dataset.excluded
        },
        "content_digest": dataset.digest,
    }


@dataclass(frozen=True)
class ModelReport(FrozenSpec):
    """Frozen Stage N-2 report: fits, baselines, claims, controls, readiness."""

    schema: str
    model_id: str
    model_version: str
    created_at: str
    source_kind: str
    transform: str
    dataset_digest: str
    dataset_summary: Mapping[str, Any]
    config_summary: Mapping[str, Any]
    split: SplitPlan
    variants: tuple[VariantResult, ...]
    selected_variant: str
    selection_rule: str
    claims: tuple[ClaimResult, ...]
    negative_controls: NegativeControlReport
    unadjudicated: tuple[UnadjudicatedDrug, ...]
    excluded: tuple[ObservationExclusion, ...]
    source_summary: Mapping[str, Any]
    readiness: ModelReadiness
    policy: Mapping[str, Any]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != MODEL_SCHEMA:
            _fail("E-SCHEMA-001", "report/schema", MODEL_SCHEMA, self.schema)
        if self.model_id != MODEL_ID:
            _fail("E-SCHEMA-001", "report/model_id", MODEL_ID, self.model_id)
        if self.model_version != MODEL_VERSION:
            _fail("E-SCHEMA-001", "report/model_version", MODEL_VERSION,
                  self.model_version)
        if not isinstance(self.created_at, str) or not re.fullmatch(
            r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", self.created_at
        ):
            _fail("E-SCHEMA-001", "report/created_at", "an ISO-8601 date",
                  self.created_at)
        if self.source_kind not in SOURCE_KINDS:
            _fail("E-SCHEMA-001", "report/source_kind", list(SOURCE_KINDS),
                  self.source_kind)
        if self.transform not in TRANSFORMS:
            _fail("E-SCHEMA-001", "report/transform", list(TRANSFORMS), self.transform)
        _sha256(self.dataset_digest, "report/dataset_digest")
        if not isinstance(self.split, SplitPlan):
            _fail("E-SCHEMA-001", "report/split", "a SplitPlan",
                  type(self.split).__name__)
        variants = _sequence(self.variants, "report/variants", minimum=1)
        names: list[str] = []
        for item in variants:
            if not isinstance(item, VariantResult):
                _fail("E-SCHEMA-001", "report/variants", "VariantResult",
                      type(item).__name__)
            names.append(item.variant.name)
        if tuple(sorted(names)) != tuple(sorted(set(names))):
            _fail("E-MAP-001", "report/variants", "unique variant names", names)
        if self.selected_variant not in names:
            _fail("E-MAP-001", "report/selected_variant", names, self.selected_variant)
        _text(self.selection_rule, "report/selection_rule")
        for item in _sequence(self.claims, "report/claims"):
            if not isinstance(item, ClaimResult):
                _fail("E-SCHEMA-001", "report/claims", "ClaimResult",
                      type(item).__name__)
        if not isinstance(self.negative_controls, NegativeControlReport):
            _fail("E-SCHEMA-001", "report/negative_controls",
                  "a NegativeControlReport", type(self.negative_controls).__name__)
        if not isinstance(self.readiness, ModelReadiness):
            _fail("E-SCHEMA-001", "report/readiness", "a ModelReadiness",
                  type(self.readiness).__name__)
        _mapping(self.dataset_summary, "report/dataset_summary")
        _mapping(self.config_summary, "report/config_summary")
        _mapping(self.source_summary, "report/source_summary")
        _mapping(self.policy, "report/policy")
        for item in _sequence(self.unadjudicated, "report/unadjudicated"):
            if not isinstance(item, UnadjudicatedDrug):
                _fail("E-SCHEMA-001", "report/unadjudicated", "UnadjudicatedDrug",
                      type(item).__name__)
        for item in _sequence(self.excluded, "report/excluded"):
            if not isinstance(item, ObservationExclusion):
                _fail("E-SCHEMA-001", "report/excluded", "ObservationExclusion",
                      type(item).__name__)
        super().__post_init__()
        payload = self._payload()
        computed = stable_digest(payload)
        if self.digest and self.digest != computed:
            _fail("E-REF-001", "report/digest", computed, self.digest)
        object.__setattr__(self, "digest", computed)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "created_at": self.created_at,
            "source_kind": self.source_kind,
            "transform": self.transform,
            "dataset_digest": self.dataset_digest,
            "dataset_summary": _plain(self.dataset_summary),
            "config_summary": _plain(self.config_summary),
            "split": self.split.to_dict(),
            "variants": [item.to_dict() for item in self.variants],
            "selected_variant": self.selected_variant,
            "selection_rule": self.selection_rule,
            "claims": [item.to_dict() for item in self.claims],
            "negative_controls": self.negative_controls.to_dict(),
            "unadjudicated": [item.to_dict() for item in self.unadjudicated],
            "excluded": [item.to_dict() for item in self.excluded],
            "source_summary": _plain(self.source_summary),
            "readiness": self.readiness.to_dict(),
            "policy": _plain(self.policy),
        }

    @property
    def selected(self) -> VariantResult:
        for item in self.variants:
            if item.variant.name == self.selected_variant:
                return item
        _fail("E-MAP-001", "report/selected_variant",
              "a declared variant", self.selected_variant)
        raise AssertionError("unreachable")

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


_SELECTION_RULE = (
    "lowest held-out response-scale RMSE among variants whose fit status is "
    "FIT; ties keep the declared variant order (shared before class_specific). "
    "A held-out metric never retunes the fit."
)


def run_model_pipeline(
    dataset: ModelDataset,
    *,
    config: ModelConfig | None = None,
    variants: Sequence[str | ModelVariantSpec] | None = None,
    include_negative_controls: bool = True,
) -> ModelReport:
    """Fit the declared variants, select by held-out RMSE, adjudicate and report."""

    if not isinstance(dataset, ModelDataset):
        _fail("E-SCHEMA-001", "pipeline/dataset", "a ModelDataset",
              type(dataset).__name__)
    configuration = config or DEFAULT_CONFIG
    variant_specs = (
        tuple(resolve_variant(item) for item in variants)
        if variants is not None else MODEL_VARIANTS
    )
    if not variant_specs:
        _fail("E-SCHEMA-001", "pipeline/variants", "at least one variant", 0)
    plan = group_splits(
        dataset,
        seed=configuration.seed,
        validation_fraction=configuration.validation_fraction,
    )
    results: list[VariantResult] = []
    for spec in variant_specs:
        fit = fit_mechanistic_model(dataset, plan, spec, config=configuration)
        if fit.status != FIT_OK:
            results.append(
                VariantResult(
                    variant=spec,
                    fit=fit,
                    prediction_digest=None,
                    evaluation=None,
                    claims=_refused_claims("fit_refused", configuration, dataset),
                )
            )
            continue
        predictions = predict_dataset(dataset, fit, plan)
        evaluation = evaluate_predictions(
            predictions, dataset, fit, config=configuration
        )
        claims = evaluate_claims(
            predictions, dataset, fit, config=configuration
        )
        results.append(
            VariantResult(
                variant=spec,
                fit=fit,
                prediction_digest=predictions.digest,
                evaluation=evaluation,
                claims=claims,
            )
        )
    fitted = [
        (index, item) for index, item in enumerate(results)
        if item.fit.is_fit and item.evaluation is not None
    ]
    if fitted:
        def _key(pair: tuple[int, VariantResult]) -> tuple[float, int]:
            rmse = pair[1].evaluation.model.rmse
            return (float("inf") if rmse is None else float(rmse), pair[0])

        selected_index, selected = min(fitted, key=_key)
    else:  # pragma: no cover - requires every variant to be refused
        selected_index, selected = 0, results[0]
    negative_controls = (
        run_negative_controls(dataset, config=configuration, variant=selected.variant)
        if include_negative_controls
        else NegativeControlReport(
            schema=NEGATIVE_CONTROL_SCHEMA,
            cases=(
                NegativeControlCase(
                    control_id="not_run",
                    description="negative controls were not requested for this run",
                    dataset_digest=dataset.digest,
                    split_digest=plan.digest,
                    fit_status=FIT_INSUFFICIENT_DATA,
                    fit_digest="0" * 64,
                    claims=_refused_claims("negative_controls_not_run", configuration, dataset),
                    supported_claim_ids=(),
                    passed=True,
                    reasons=("negative_controls_not_run",),
                    seed=configuration.seed,
                ),
            ),
            passed=True,
            policy=_NEGATIVE_CONTROL_POLICY,
        )
    )
    claims = results[selected_index].claims
    readiness = ModelReadiness(
        schema=READINESS_SCHEMA,
        prediction_ready=selected.fit.is_fit,
        mechanism_claim_ready=False,
        causal_claim_ready=False,
        absolute_claim_ready=False,
        time_resolved_claim_ready=False,
        network_used=False,
        real_data=dataset.source_kind == SOURCE_REAL_LOCAL,
        synthetic_only=dataset.source_kind != SOURCE_REAL_LOCAL,
        per_cell_parameters=False,
        black_box=False,
        claims_adjudicated=all(
            item.status in CLAIM_STATUSES for item in claims
        ),
    )
    return ModelReport(
        schema=MODEL_SCHEMA,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        created_at=CREATED_AT,
        source_kind=dataset.source_kind,
        transform=dataset.transform,
        dataset_digest=dataset.digest,
        dataset_summary=MappingProxyType(_dataset_summary(dataset)),
        config_summary=MappingProxyType({
            "seed": configuration.seed,
            "validation_fraction": configuration.validation_fraction,
            "n_bootstrap": configuration.n_bootstrap,
            "min_group_cells": configuration.min_group_cells,
            "min_observations": configuration.min_observations,
            "response_clip": configuration.response_clip,
            "control_seed_offset": configuration.control_seed_offset,
            "config_digest": configuration.digest,
        }),
        split=plan,
        variants=tuple(results),
        selected_variant=selected.variant.name,
        selection_rule=_SELECTION_RULE,
        claims=claims,
        negative_controls=negative_controls,
        unadjudicated=dataset.unadjudicated,
        excluded=dataset.excluded,
        source_summary=MappingProxyType(dict(dataset.source_summary)),
        readiness=readiness,
        policy=_DECLARED_POLICY,
    )


# ---------------------------------------------------------------------------
# Local-only real-data path: PRISM 19Q4 + DepMap 19Q4, no network


def _resolve_local_data_dir(data_dir: str | Path) -> Path:
    text = str(data_dir)
    if "://" in text or text.startswith(("http:", "https:", "ftp:", "s3:", "gs:")):
        _fail("E-SCHEMA-001", "real/data_dir",
              "a local filesystem path (no network URL)", text,
              remedy="The Stage N-2 real path is offline-only and never fetches a URL.")
    root = Path(text).resolve()
    if not root.is_dir():
        _fail("E-REF-001", "real/data_dir", "an existing local data directory", text)
    repository = REPO_ROOT.resolve()
    if root == repository or repository in root.parents:
        _fail("E-SCHEMA-001", "real/data_dir",
              "a local-only directory outside the repository", text,
              remedy="Real PRISM/DepMap bytes are never committed or read from the repo.")
    return root


def _published_float(token: Any, path: str) -> float | None:
    """Parse one published numeric token; NA/non-finite stay missing."""

    text = "" if token is None else str(token).strip()
    if text in {"", "NA", "NaN", "nan", "Inf", "-Inf", "inf", "-inf", "Infinity",
                "-Infinity"}:
        return None
    try:
        value = float(text)
    except ValueError:
        _fail("E-NUM-001", path, "a finite decimal number or NA", text)
        raise AssertionError("unreachable") from None
    if not math.isfinite(value):
        return None
    return value


def _published_text(token: Any, path: str) -> str | None:
    text = "" if token is None else str(token).strip()
    if text in {"", "NA"}:
        return None
    if "\t" in text or "\n" in text:
        _fail("E-SCHEMA-001", path, "a single-line text value", text)
    return text


def _read_prism_module_table(
    prism_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    """Filtered PRISM loader: read only the RAF/MEK rows, then reuse N-1 joins.

    The full 701,004-row published table is filtered to the 38 classified
    RAF/MEK drugs before the frozen N-1 records are constructed; the declared
    MOA classification, the adjudication policy and the join are exactly the
    N-1 implementation.  The strict full-table loader remains available as
    ``stage_n_drugs.load_prism_directory``.
    """

    import pandas as pd

    treatment_path = prism_dir / TREATMENT_FILENAME
    dose_response_path = prism_dir / DOSE_RESPONSE_FILENAME
    for path in (treatment_path, dose_response_path):
        if not path.is_file():
            _fail("E-REF-001", "real/prism_file", "an existing PRISM file", path.name)
    treatment = load_treatment_info(treatment_path)
    classifications = {
        annotation.broad_id: classify_annotation(annotation)
        for annotation in treatment.annotations
    }
    module_ids = frozenset(
        broad_id for broad_id, item in classifications.items()
        if item.status == CLASSIFIED
    )
    columns = [name for name in DOSE_RESPONSE_COLUMNS if name != "smiles"]
    parts: list[Any] = []
    total_rows = 0
    for chunk in pd.read_csv(
        dose_response_path,
        usecols=columns,
        dtype=str,
        chunksize=200_000,
        keep_default_na=False,
    ):
        total_rows += len(chunk)
        filtered = chunk[chunk["broad_id"].isin(module_ids)]
        if not filtered.empty:
            parts.append(filtered)
    frame = (
        pd.concat(parts, ignore_index=True)
        if parts else pd.DataFrame(columns=columns)
    )
    records: list[DoseResponseRecord] = []
    exclusions: dict[tuple[str, str, str], int] = {}
    for row in frame.to_dict(orient="records"):
        broad_id = str(row["broad_id"])
        depmap_id = str(row["depmap_id"])
        key_suffix = f"real/dose_response/{broad_id}"
        if depmap_id in {"", "NA"}:
            exclusion_key = (broad_id, depmap_id or "NA", "missing_depmap_id")
            exclusions[exclusion_key] = exclusions.get(exclusion_key, 0) + 1
            continue
        passed = str(row["passed_str_profiling"])
        if passed not in {"TRUE", "FALSE"}:
            _fail("E-SCHEMA-001", f"{key_suffix}/passed_str_profiling",
                  "TRUE or FALSE", passed)
        records.append(
            DoseResponseRecord(
                broad_id=broad_id,
                depmap_id=depmap_id,
                ccle_name=str(row["ccle_name"]),
                screen_id=str(row["screen_id"]),
                upper_limit=_published_float(row["upper_limit"], f"{key_suffix}/upper_limit"),
                lower_limit=_published_float(row["lower_limit"], f"{key_suffix}/lower_limit"),
                slope=_published_float(row["slope"], f"{key_suffix}/slope"),
                r2=_published_float(row["r2"], f"{key_suffix}/r2"),
                auc=_published_float(row["auc"], f"{key_suffix}/auc"),
                ec50=_published_float(row["ec50"], f"{key_suffix}/ec50"),
                ic50=_published_float(row["ic50"], f"{key_suffix}/ic50"),
                name=str(row["name"]),
                moa=_published_text(row["moa"], f"{key_suffix}/moa"),
                target=_published_text(row["target"], f"{key_suffix}/target"),
                disease_area=_published_text(
                    row["disease.area"], f"{key_suffix}/disease.area"
                ),
                indication=_published_text(
                    row["indication"], f"{key_suffix}/indication"
                ),
                phase=_published_text(row["phase"], f"{key_suffix}/phase"),
                passed_str_profiling=passed == "TRUE",
                row_name=str(row["row_name"]),
            )
        )
    table = DoseResponseTable(
        schema=DOSE_RESPONSE_SCHEMA,
        records=tuple(
            sorted(
                records,
                key=lambda item: (item.broad_id, item.depmap_id, item.screen_id),
            )
        ),
        excluded_rows=tuple(
            DoseResponseExclusion(
                broad_id=broad_id,
                depmap_id_raw=depmap_id_raw,
                reason=reason,
                count=count,
            )
            for (broad_id, depmap_id_raw, reason), count in sorted(exclusions.items())
        ),
    )
    dataset = join_treatment_and_dose_response(treatment, table)
    module_table = dataset.module_drugs
    counts = {
        "prism_treatment_rows": treatment.row_count,
        "prism_treatment_drugs": len(treatment.annotations),
        "prism_classified_module_drugs": len(module_ids),
        "prism_dose_response_rows_total": total_rows,
        "prism_dose_response_module_rows": len(frame),
        "prism_module_drugs_with_data": len(module_table.adjudicated),
        "prism_unadjudicated_module_drugs": len(module_table.unadjudicated),
        "prism_dose_response_cell_lines": len({item.depmap_id for item in table.records}),
        "prism_cell_drug_pairs": sum(
            len(item.summary.cell_line_ids)
            for item in module_table.drugs
            if item.summary is not None
        ),
    }
    return dataset, counts


def _read_depmap_inputs(
    depmap_dir: Path,
    cell_ids: set[str],
) -> tuple[tuple[CellLineInputs, ...], dict[str, Any]]:
    """Filtered DepMap loader: sample info, three hotspot genes and seven genes."""

    import pandas as pd

    sample_path = depmap_dir / "sample_info.csv"
    mutations_path = depmap_dir / "CCLE_mutations.csv"
    expression_path = depmap_dir / "CCLE_expression.csv"
    for path in (sample_path, mutations_path, expression_path):
        if not path.is_file():
            _fail("E-REF-001", "real/depmap_file", "an existing DepMap file", path.name)
    sample = pd.read_csv(
        sample_path,
        usecols=["DepMap_ID", "CCLE_Name", "lineage", "disease"],
        dtype=str,
        keep_default_na=False,
    )
    profiles: dict[str, CellLineProfile] = {}
    sample_rows = 0
    for row in sample.to_dict(orient="records"):
        depmap_id = str(row["DepMap_ID"])
        if depmap_id not in cell_ids:
            continue
        sample_rows += 1
        profiles[depmap_id] = CellLineProfile(
            depmap_id=depmap_id,
            ccle_name=str(row["CCLE_Name"]) or depmap_id,
            tissue=str(row["lineage"]) or "unknown",
            lineage=str(row["disease"]) or "unknown",
        )
    hotspot_by_cell: dict[str, dict[str, set[str]]] = {}
    mutation_rows = 0
    for chunk in pd.read_csv(
        mutations_path,
        usecols=["Hugo_Symbol", "Protein_Change", "Variant_Classification", "DepMap_ID"],
        dtype=str,
        chunksize=200_000,
        keep_default_na=False,
    ):
        filtered = chunk[
            chunk["Hugo_Symbol"].isin(HOTSPOT_GENES)
            & chunk["DepMap_ID"].isin(cell_ids)
        ]
        if filtered.empty:
            continue
        for row in filtered.to_dict(orient="records"):
            mutation_rows += 1
            gene = str(row["Hugo_Symbol"])
            protein_change = str(row["Protein_Change"]).strip()
            if not protein_change:
                continue
            if not is_hotspot_variant(gene, protein_change):
                continue
            hotspot_by_cell.setdefault(str(row["DepMap_ID"]), {}).setdefault(
                gene, set()
            ).add(protein_change)
    with expression_path.open("r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split(",")
    gene_columns: dict[str, int] = {}
    for gene in EXPRESSION_GENES:
        matches = [
            index for index, name in enumerate(header) if name.startswith(f"{gene} (")
        ]
        if len(matches) != 1:
            _fail("E-REF-001", f"real/expression_column/{gene}",
                  "exactly one expression column", matches)
        gene_columns[gene] = matches[0]
    frame = pd.read_csv(
        expression_path,
        usecols=[0] + [gene_columns[gene] for gene in EXPRESSION_GENES],
        dtype=str,
        keep_default_na=False,
    )
    frame.columns = ["DepMap_ID"] + list(EXPRESSION_GENES)
    frame = frame[frame["DepMap_ID"].isin(cell_ids)]
    expression_by_cell: dict[str, dict[str, float | None]] = {}
    for row in frame.to_dict(orient="records"):
        expression_by_cell[str(row["DepMap_ID"])] = {
            gene: _published_float(row[gene], f"real/expression/{gene}")
            for gene in EXPRESSION_GENES
        }
    cells: list[CellLineInputs] = []
    for depmap_id in sorted(set(expression_by_cell) & set(profiles)):
        variants = {
            gene: tuple(sorted(values))
            for gene, values in hotspot_by_cell.get(depmap_id, {}).items()
        }
        cells.append(
            CellLineInputs(
                profile=profiles[depmap_id],
                hotspot_variants=variants,
                expression_log2=expression_by_cell[depmap_id],
            )
        )
    hotspot_counts = {gene: 0 for gene in HOTSPOT_GENES}
    for cell in cells:
        for gene in cell.hotspot_variants:
            hotspot_counts[gene] += 1
    counts = {
        "depmap_sample_rows": len(sample),
        "depmap_sample_rows_in_prism": sample_rows,
        "depmap_mutation_rows_scanned_for_hotspots": mutation_rows,
        "depmap_expression_rows_total": int(len(frame)),
        "depmap_cells_with_inputs": len(cells),
        "depmap_hotspot_cell_counts": hotspot_counts,
    }
    return tuple(cells), counts


def load_real_dataset(data_dir: str | Path) -> ModelDataset:
    """Load the local-only PRISM/DepMap 19Q4 subset (no network, no writes).

    The published PRISM ``auc`` is mapped through the declared parameter-free
    monotone ``response = auc / (1 + auc)``; the raw AUC is carried for the
    reported raw-scale metrics and the observed claim differences.
    """

    root = _resolve_local_data_dir(data_dir)
    prism_dir = root / "prism"
    depmap_dir = root / "depmap"
    for directory in (prism_dir, depmap_dir):
        if not directory.is_dir():
            _fail("E-REF-001", "real/subdirectory", "an existing PRISM/DepMap directory",
                  directory.name)
    drug_dataset, prism_counts = _read_prism_module_table(prism_dir)
    module_table = drug_dataset.module_drugs
    adjudicated_drugs = tuple(
        ModelDrug(
            broad_id=drug.broad_id,
            name=drug.annotation.name,
            classes=tuple(drug.classification.classes),
        )
        for drug in module_table.adjudicated
    )
    unadjudicated_drugs = tuple(
        UnadjudicatedDrug(
            broad_id=drug.broad_id,
            name=drug.annotation.name,
            classes=tuple(drug.classification.classes),
            reasons=tuple(drug.reasons),
        )
        for drug in module_table.unadjudicated
    )
    prism_cells = set(drug_dataset.dose_response.cell_lines)
    cells, depmap_counts = _read_depmap_inputs(depmap_dir, prism_cells)
    cell_ids = {cell.depmap_id for cell in cells}
    observations, excluded = _aggregate_dose_response(
        drug_dataset.dose_response,
        module_drugs=module_table.drugs,
        cell_ids=cell_ids,
        transform=TRANSFORM_PRISM,
    )
    dropped_pairs = len({
        (record.depmap_id, record.broad_id)
        for record in drug_dataset.dose_response.records
        if record.depmap_id in prism_cells - cell_ids
    })
    excluded = excluded + tuple(
        item for item in (
            ObservationExclusion(
                kind=EXCLUSION_MISSING_CELL,
                count=dropped_pairs,
                detail="module cell-drug pairs without DepMap molecular inputs",
            ) if dropped_pairs else None,
            ObservationExclusion(
                kind=EXCLUSION_UNADJUDICATED,
                count=len(unadjudicated_drugs),
                detail="classified RAF/MEK drugs with no usable dose-response data",
            ) if unadjudicated_drugs else None,
        ) if item is not None
    )
    summary: dict[str, Any] = dict(prism_counts)
    summary.update(depmap_counts)
    summary.update(
        {
            "transform": TRANSFORM_PRISM,
            "transform_formula": TRANSFORM_FORMULAS[TRANSFORM_PRISM],
            "aggregation_policy": "median_over_passed_str_profiling_rows",
            "design_reference": {
                "module_drugs": 38,
                "cell_lines": 477,
                "cell_drug_pairs": 16623,
                "source": "docs/design/stage-n-erk-mechanistic.md §4; "
                          "docs/reports/stage-n-n0-data-audit.md §1-§2",
            },
            "real_data": True,
            "network_used": False,
            "local_only": True,
        }
    )
    return build_model_dataset(
        cells,
        adjudicated_drugs,
        observations,
        transform=TRANSFORM_PRISM,
        source_kind=SOURCE_REAL_LOCAL,
        unadjudicated=unadjudicated_drugs,
        excluded=excluded,
        source_summary=summary,
    )


def run_real(
    data_dir: str | Path,
    *,
    config: ModelConfig | None = None,
    variants: Sequence[str | ModelVariantSpec] | None = None,
) -> ModelReport:
    """Run the full Stage N-2 pipeline on the local PRISM/DepMap data.

    Local-only, offline and report-only: the returned report makes no causal,
    clinical, absolute-concentration or time-resolved claim and carries no local
    path.
    """

    dataset = load_real_dataset(data_dir)
    return run_model_pipeline(dataset, config=config, variants=variants)


def _report_summary(report: ModelReport) -> dict[str, Any]:
    selected = report.selected
    summary: dict[str, Any] = {
        "model_id": report.model_id,
        "model_version": report.model_version,
        "source_kind": report.source_kind,
        "transform": report.transform,
        "dataset_digest": report.dataset_digest,
        "report_digest": report.digest,
        "selected_variant": report.selected_variant,
        "fit_status": selected.fit.status,
        "fit_digest": selected.fit.digest,
        "n_train_cell_lines": len(report.split.train_cell_lines),
        "n_validation_cell_lines": len(report.split.validation_cell_lines),
        "n_observations": selected.fit.n_observations,
        "n_parameters": selected.fit.n_parameters,
        "rank": selected.fit.rank,
        "condition_number": selected.fit.condition_number,
        "residual_std": selected.fit.residual_std,
        "negative_controls_passed": report.negative_controls.passed,
        "readiness": report.readiness.to_dict(),
    }
    if selected.evaluation is not None:
        evaluation = selected.evaluation
        summary["evaluation"] = {
            "status": evaluation.status,
            "model": evaluation.model.to_dict(),
            "baseline_per_drug": evaluation.baseline_per_drug.to_dict(),
            "baseline_global": evaluation.baseline_global.to_dict(),
            "delta_per_drug_rmse": evaluation.delta_per_drug_rmse,
            "delta_global_rmse": evaluation.delta_global_rmse,
            "by_class": {
                key: value.to_dict() for key, value in evaluation.by_class.items()
            },
        }
    summary["claims"] = [
        {
            "claim_id": claim.claim_id,
            "gene": claim.gene,
            "drug_classes": list(claim.drug_classes),
            "status": claim.status,
            "reasons": list(claim.reasons),
            "observed_diff": claim.observed_diff,
            "observed_ci": None if claim.observed_ci is None else list(claim.observed_ci),
            "predicted_diff": claim.predicted_diff,
            "predicted_ci": (
                None if claim.predicted_ci is None else list(claim.predicted_ci)
            ),
            "observed_raw_diff": claim.observed_raw_diff,
            "observed_raw_ci": (
                None if claim.observed_raw_ci is None else list(claim.observed_raw_ci)
            ),
            "n_mutant_cells": claim.n_mutant_cells,
            "n_wild_type_cells": claim.n_wild_type_cells,
        }
        for claim in report.claims
    ]
    summary["variants"] = [
        {
            "name": item.variant.name,
            "fit_status": item.fit.status,
            "rmse": (
                None if item.evaluation is None else item.evaluation.model.rmse
            ),
            "raw_rmse": (
                None if item.evaluation is None else item.evaluation.model.raw_rmse
            ),
            "status": None if item.evaluation is None else item.evaluation.status,
        }
        for item in report.variants
    ]
    return summary


def _main(argv: Sequence[str] | None = None) -> int:
    """Command-line real-data runner (local-only, offline, report-only)."""

    import argparse
    import json as json_module

    parser = argparse.ArgumentParser(
        description="Stage N-2 local PRISM/DepMap effective-AUC model runner "
                    "(offline, report-only).",
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="local data root containing prism/ and depmap/")
    parser.add_argument("--json", type=Path, default=None,
                        help="write the complete frozen report JSON here")
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--variant", choices=[item.name for item in MODEL_VARIANTS],
                        default=None, help="restrict to one declared variant")
    arguments = parser.parse_args(argv)
    config = ModelConfig(n_bootstrap=arguments.n_bootstrap)
    variants = None if arguments.variant is None else (arguments.variant,)
    report = run_real(arguments.data_dir, config=config, variants=variants)
    summary = _report_summary(report)
    print(json_module.dumps(summary, indent=2, sort_keys=True))
    if arguments.json is not None:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(
            json_module.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


__all__ = [
    "ACTIVITY_FEATURE_NAMES",
    "ADJUDICATED",
    "B_INTERCEPT_GAUGE",
    "B_SCOPES",
    "B_SCOPE_CLASS_GROUP",
    "B_SCOPE_SHARED",
    "CLAIM_DIRECTIONS",
    "CLAIM_REASONS",
    "CLAIM_SCHEMA",
    "CLAIM_SPECS",
    "CLAIM_STATUSES",
    "CONFIG_SCHEMA",
    "CONTRADICTED",
    "CREATED_AT",
    "CellDrugObservation",
    "CellLineInputs",
    "ClaimResult",
    "ClaimSpec",
    "DATASET_SCHEMA",
    "DEFAULT_CONFIG",
    "DEFAULT_N_BOOTSTRAP",
    "DEFAULT_SEED",
    "DEFAULT_VALIDATION_FRACTION",
    "DRUG_OFFSET_GAUGE",
    "DrugMetric",
    "DrugParameterEstimate",
    "EVALUATION_SCHEMA",
    "EvaluationReport",
    "FIT_INSUFFICIENT_DATA",
    "FIT_OK",
    "FIT_RANK_DEFICIENT",
    "FIT_SCHEMA",
    "FIT_STATUSES",
    "FIT_METHOD",
    "FOLD_SCHEMA",
    "FoldFeatures",
    "FORBIDDEN_CLAIMS",
    "FORBIDDEN_NETWORK_MODULES",
    "IMPROVEMENT",
    "MODEL_ID",
    "MODEL_SCHEMA",
    "MODEL_VARIANTS",
    "MODEL_VERSION",
    "MODEL_FORMULA",
    "MetricSet",
    "MechanisticFit",
    "ModelConfig",
    "ModelDataset",
    "ModelDrug",
    "ModelReadiness",
    "ModelReport",
    "ModelVariantSpec",
    "NEGATIVE_CONTROL_SCHEMA",
    "NOT_TESTABLE",
    "NO_IMPROVEMENT",
    "NegativeControlCase",
    "NegativeControlReport",
    "OBSERVATION_MODEL",
    "ObservationExclusion",
    "PREDICTION_SCHEMA",
    "Prediction",
    "PredictionTable",
    "READINESS_SCHEMA",
    "SOURCE_KINDS",
    "SOURCE_REAL_LOCAL",
    "SOURCE_SYNTHETIC_FIXTURE",
    "SOURCE_SYNTHETIC_GENERATED",
    "SPLIT_ROLES",
    "SPLIT_SCHEMA",
    "SPLIT_STRATEGY",
    "SUPPORTED",
    "SplitPlan",
    "StratumAllocation",
    "SyntheticConfig",
    "TRANSFORMS",
    "TRANSFORM_IDENTITY",
    "TRANSFORM_PRISM",
    "UnadjudicatedDrug",
    "VariantResult",
    "build_model_dataset",
    "evaluate_claims",
    "evaluate_predictions",
    "fit_fold_features",
    "fit_mechanistic_model",
    "genotype_key",
    "group_splits",
    "load_fixture_dataset",
    "load_real_dataset",
    "predict_dataset",
    "resolve_variant",
    "run_model_pipeline",
    "run_negative_controls",
    "run_real",
    "simulate_synthetic_dataset",
]


if __name__ == "__main__":  # pragma: no cover - local-only CLI
    raise SystemExit(_main())
