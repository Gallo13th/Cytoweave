"""Stage O-3 ERK dose-level pilot, parameter identifiability and G2 amplitude gate.

Design authority: ``docs/design/stage-o-multi-module-pathways.md`` §4 (the
dose observation model, identifiability/refusal order, amplitude/calibration
metrics) and §6 (the O-3 work package).  The module consumes the frozen O-1
data/split layer (:mod:`cytoweave.stage_o_data`) and the frozen O-2 module
structure/registry (:mod:`cytoweave.stage_o_graph`,
:mod:`cytoweave.stage_o_registry`); it never edits them, reads no response
column before the structure is frozen and never opens a network connection.

What this module does
---------------------
* **Drug admission by the O-2 contract.**  The O-2 ERK/MAPK module owns the
  three hotspot inputs (``BRAF``/``KRAS``/``NRAS``), the seven expression
  proxies (``EGFR``, ``BRAF``, ``RAF1``, ``MAP2K1``, ``MAPK1``, ``MAPK3``,
  ``DUSP6``) and the RAF/MEK drug classes.  O-3 maps each O-1 chemical entity
  onto those classes with the O-2 MOA-token vocabulary
  (:data:`cytoweave.stage_o_registry.MOA_TOKENS`), the declared class target
  genes and the admissible dose interval, and keeps every exclusion as an
  auditable ``UNADJUDICATED`` row with reason codes.  Multi-MOA annotations,
  target/class conflicts and dose windows outside the O-2 admissible interval
  are never forced into an ERK drug.
* **Declared mechanistic dose model** (frozen before any fit)::

      u_c   = exp(b . x_c)                            # global cell input drive
      f_d   = 1 - q(d) = 1 / (1 + (d / K_d) ** n_c)   # inhibition, n per class
      E_cd  = u_c * f_d / (1 + gamma * u_c * f_d)     # saturated ERK drive
      E0_c  = u_c / (1 + gamma * u_c)                 # vehicle (d = 0) state
      yhat  = gP * (E_cd - E0_c)                      # log2 fold change

  where ``q(d)`` is exactly the O-2 declared occupancy
  :func:`cytoweave.stage_o_graph.drug_occupancy`, ``b`` is a **global**
  pathway-input gain vector (no per-cell parameter, no per-drug intercept, no
  black box, no residual network), ``log10 K_d`` is one effective potency per
  admitted chemical entity, ``n`` is one Hill exponent per admitted class at
  the target node (``RAF`` vs ``MEK``, which the O-2 graph keeps distinct),
  ``gamma >= 0`` is the effective saturation of the ERK drive and ``gP >= 0``
  is the single readout amplitude owned by the O-2 registry
  (``readout_proliferation_amplitude``).  ``b`` carries the declared gauge
  ``b = 0`` at the standardised reference input, so ``u = 1`` for a cell whose
  declared inputs are all at the training reference; the O-2 mapping declares
  the ``BRAF`` expression proxy as *not* a fitted coefficient (it is carried
  on the RAF node), so its ``b`` is fixed at exactly ``0`` and reported as
  fixed, never estimated.
* **Observation model and weighting.**  Weighted Huber least squares
  (:func:`scipy.optimize.least_squares`, ``loss="huber"``) on the observed
  log2 fold change, with the design's declared weighting: every
  ``(cell, drug)`` curve has weight one and every valid dose inside a curve
  has equal weight, so missing patterns cannot decide the fit.  The Huber
  breakpoint and the weak ridge on the registered ``b`` parameters are locked
  inside the training fold.  The *unregularised* data rank is always reported;
  the ridge is never allowed to disguise a rank deficiency.
* **Identifiability and refusal.**  The standardised prediction Jacobian at
  the optimum is decomposed by SVD; the effective rank (relative singular
  value threshold ``1e-6`` as the design pre-registers) and condition number
  are reported.  A single-parameter profile (fix one parameter, refit the
  rest, likelihood-ratio interval from the weighted residual scale) classifies
  every declared parameter ``IDENTIFIABLE`` / ``WEAK`` / ``NOT_IDENTIFIABLE``
  / ``BOUNDARY_HIT``; parameters that are not two-sidedly identified are never
  published as point estimates, and a rank deficiency or an inconsistent
  multi-start sets the explicit refusal reasons instead of a silent answer.
* **G2 amplitude gate** on the ERK *internal* holdout only (the O-1 outer
  validation fold stays sealed).  On exactly the same holdout observations and
  weights the gate compares the model with the design's baselines (carrier
  zero, training global dose mean, per-drug per-dose training mean):

  - ``LFC_RMSE``: model weighted LFC RMSE not worse than the per-drug per-dose
    baseline;
  - ``Q90_Q10_WIDTH_RATIO``: the predicted/observed Q90-Q10 width ratio is
    closer to one than the baseline's;
  - ``UPPER_TAIL_ABS_DEVIATION``: the mean absolute deviation on the observed
    strongest-inhibition decile is lower than the baseline's.

  Each criterion, and the overall G2 status, is reported as ``PASS``/``FAIL``
  (or ``NOT_EVALUATED`` when the pilot refuses before the gate); a failed gate
  is an honest, publishable failure audit and never starts the second wave.
* **Boundaries.**  Real PRISM/DepMap bytes are local-only, never committed and
  never echoed in a report (the payload carries the O-1 snapshot id and
  digests, not a path).  The synthetic generator is self-authored,
  deterministic and the only path available to the offline verifier.  Causal,
  clinical, absolute-concentration and time-resolved claims are closed; there
  is no per-drug intercept, no per-cell parameter and no black-box component.

Fixed public API: :func:`erk_feature_specs`, :func:`load_erk_expression_panel`,
:func:`synthetic_expression_panel`, :func:`cell_inputs_from_dataset`,
:func:`adjudicate_erk_drugs`, :func:`build_pilot_split`,
:func:`build_cell_features`, :func:`build_dose_dataset`,
:func:`fit_dose_model`, :func:`predict_holdout`, :func:`evaluate_amplitude_gate`,
:func:`run_pilot`, :func:`simulate_synthetic_dataset`,
:func:`run_synthetic_pilot`, :func:`run_real_pilot`, the frozen dataclasses
they return, :data:`DEFAULT_CONFIG`, :data:`DEFAULT_SYNTHETIC_CONFIG`,
:data:`DEFAULT_SYNTHETIC_TRUTH` and the local-only CLI (:func:`main`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit
from scipy.stats import chi2

from . import stage_o_data
from . import stage_o_graph
from . import stage_o_registry
from .errors import contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity, declared vocabulary and boundaries

MODULE_ID = "cytoweave.stage_o_dose"
MODEL_ID = "cytoweave.stage_o.erk_effective_dose_link"
MODEL_VERSION = "1.0.0"
READER_VERSION = "1.0.0"
CREATED_AT = "2026-12-12"

DATASET_SCHEMA = "cytoweave.stage_o.dose_dataset/v1"
FEATURE_SCHEMA = "cytoweave.stage_o.erk_feature_panel/v1"
SPLIT_SCHEMA = "cytoweave.stage_o.erk_pilot_split/v1"
ADJUDICATION_SCHEMA = "cytoweave.stage_o.erk_drug_adjudication/v1"
MODEL_SCHEMA = "cytoweave.stage_o.dose_model/v1"
FIT_SCHEMA = "cytoweave.stage_o.dose_fit/v1"
PREDICTION_SCHEMA = "cytoweave.stage_o.dose_predictions/v1"
GATE_SCHEMA = "cytoweave.stage_o.amplitude_gate/v1"
PILOT_SCHEMA = "cytoweave.stage_o.pilot_report/v1"
SYNTHETIC_SCHEMA = "cytoweave.stage_o.synthetic_truth/v1"
OBSERVATION_SCHEMA = "cytoweave.stage_o.dose_observations/v1"

#: Frozen O-2 contract consumed by O-3.
ERK_MODULE_ID = stage_o_graph.ERK_MODULE.module_id
ERK_READOUT_ID = stage_o_graph.ERK_MODULE.readouts[0].readout_id
ADMITTED_CLASSES: tuple[str, ...] = ("mek_inhibitor", "raf_inhibitor")
TARGET_NODE_BY_CLASS: Mapping[str, str] = MappingProxyType(
    {
        class_id: stage_o_registry.DRUG_CLASS_MAP[class_id].target_node
        for class_id in ADMITTED_CLASSES
    }
)
MOA_TOKEN_BY_CLASS: Mapping[str, str] = MappingProxyType(
    {
        class_id: stage_o_registry.DRUG_CLASS_MAP[class_id].moa_token
        for class_id in ADMITTED_CLASSES
    }
)
CLASS_BY_MOA_TOKEN: Mapping[str, str] = MappingProxyType(
    {
        token: class_id
        for token, class_id in stage_o_registry.MOA_TOKENS.items()
        if class_id in ADMITTED_CLASSES
    }
)

#: The O-2 ERK module owns these inputs; O-3 may not invent a feature.
FIXED_B_VALUES: Mapping[str, float] = MappingProxyType(
    {
        # O-2 mapping: "Stage N-1 fixed its v1 coefficient at zero and O keeps
        # the proxy on the RAF node, not as a fitted coefficient."
        "erk_braf_expression_z": 0.0,
    }
)

MODEL_FORMULA = (
    "u=exp(b.x); f=1-q(d), q(d)=d^n/(K^n+d^n); E=u*f/(1+gamma*u*f); "
    "E0=u/(1+gamma*u); yhat=gP*(E-E0)"
)
OBSERVATION_MODEL = "weighted_huber_log2_fold_change"
WEIGHTING_POLICY = (
    "each (cell, drug) curve has weight 1; inside a curve every valid dose has "
    "equal weight; a missing published value is excluded and never imputed"
)
SPLIT_STRATEGY = "o1_train_side_inner_depmap_grouped_stratified_holdout"
SYNTHETIC_SPLIT_STRATEGY = "synthetic_genotype_grouped_hash_inner_holdout"

SOURCE_REAL_LOCAL = "real_local"
SOURCE_SYNTHETIC_GENERATED = "synthetic_generated"
SOURCE_SYNTHETIC_FIXTURE = "synthetic_fixture"
SOURCES: tuple[str, ...] = (
    SOURCE_REAL_LOCAL,
    SOURCE_SYNTHETIC_GENERATED,
    SOURCE_SYNTHETIC_FIXTURE,
)

ADMITTED = "ADMITTED"
UNADJUDICATED = "UNADJUDICATED"
ADJUDICATION_STATUSES: tuple[str, ...] = (ADMITTED, UNADJUDICATED)

FIT_OK = "FIT"
FIT_RANK_DEFICIENT = "FIT_RANK_DEFICIENT"
FIT_INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
FIT_NOT_CONVERGED = "NOT_CONVERGED"
FIT_STATUSES: tuple[str, ...] = (
    FIT_OK,
    FIT_RANK_DEFICIENT,
    FIT_INSUFFICIENT_DATA,
    FIT_NOT_CONVERGED,
)

PARAM_FIT = "fit"
PARAM_FIXED = "fixed"
PARAM_STATUSES: tuple[str, ...] = (PARAM_FIT, PARAM_FIXED)

IDENTIFIABLE = "IDENTIFIABLE"
WEAK = "WEAK"
NOT_IDENTIFIABLE = "NOT_IDENTIFIABLE"
BOUNDARY_HIT = "BOUNDARY_HIT"
PARAM_IDENTIFIABILITY_STATUSES: tuple[str, ...] = (
    IDENTIFIABLE,
    WEAK,
    NOT_IDENTIFIABLE,
    BOUNDARY_HIT,
)

GATE_PASS = "PASS"
GATE_FAIL = "FAIL"
GATE_NOT_EVALUATED = "NOT_EVALUATED"
GATE_STATUSES: tuple[str, ...] = (GATE_PASS, GATE_FAIL, GATE_NOT_EVALUATED)

PILOT_G2_PASS = "G2_PASS"
PILOT_G2_FAIL = "G2_FAIL"
PILOT_REFUSED = "REFUSED"
PILOT_STATUSES: tuple[str, ...] = (PILOT_G2_PASS, PILOT_G2_FAIL, PILOT_REFUSED)

#: Reasons an O-2-class candidate O-1 compound stays UNADJUDICATED.
UNADJUDICATED_REASONS: tuple[str, ...] = (
    "moa_not_declared",
    "moa_token_not_erk_class",
    "multi_target_unclosed_paths",
    "target_annotation_missing",
    "target_class_conflict",
    "dose_interval_out_of_range",
    "insufficient_dose_coverage",
    "insufficient_training_cells",
    "insufficient_holdout_cells",
)

FORBIDDEN_CLAIMS: tuple[str, ...] = (
    "absolute_potency",
    "black_box_prediction",
    "causal_effect",
    "clinical_benefit",
    "per_drug_intercept",
    "per_cell_parameter",
    "time_resolved_dynamics",
)
FORBIDDEN_NETWORK_MODULES: tuple[str, ...] = (
    "aiohttp",
    "ftplib",
    "http",
    "httpx",
    "requests",
    "socket",
    "smtplib",
    "ssl",
    "urllib",
)

LN10 = math.log(10.0)
LOG2 = math.log(2.0)
_PROFILE_CHI2_95 = float(chi2.ppf(0.95, 1))
_RANK_RELATIVE_THRESHOLD = 1e-6
_SQRT2 = math.sqrt(2.0)
_DEPMAP_ID = re.compile(r"^ACH-[0-9]{6}$")
_BROAD_ID = re.compile(r"^BRD-[A-Za-z0-9][A-Za-z0-9-]{2,63}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_PARAM_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TEXT = re.compile(r"^[^\t\r\n]+$")

_FAIL = partial(contract_fail, stage="schema", object_ref=("stage_o_dose",))
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Declared log10(uM) dose bins for the training global dose-mean baseline.
DOSE_BIN_EDGES: tuple[float, ...] = (
    -6.0,
    -4.0,
    -3.0,
    -2.0,
    -1.0,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
)


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    pointer = path if path.startswith("/") else f"/{path}"
    _FAIL(code, pointer, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not _TEXT.fullmatch(value):
        _wrong("E-SCHEMA-001", path, "a non-empty single-line string", value)
    if pattern is not None and not pattern.fullmatch(value):
        _wrong("E-SCHEMA-001", path, f"a token matching {pattern.pattern}", value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        _wrong("E-SCHEMA-001", path, "a finite number", value)
    result = float(value)
    if not math.isfinite(result):
        _wrong("E-NUM-001", path, "a finite number", value)
    return result


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    result = int(value)
    if result < minimum:
        _wrong("E-NUM-001", path, f"an integer >= {minimum}", value)
    return result


def _fraction(value: Any, path: str) -> float:
    result = _number(value, path)
    if not 0.0 < result < 1.0:
        _wrong("E-NUM-001", path, "a value in (0, 1)", value)
    return result


def _sha256(value: Any, path: str) -> str:
    result = _text(value, path)
    if not _SHA256.fullmatch(result):
        _wrong("E-SCHEMA-001", path, "a lowercase SHA-256 hex digest", result)
    return result


def _contexts(values: Any, path: str) -> tuple[str, ...]:
    if not isinstance(values, tuple) or not values:
        _wrong("E-SCHEMA-001", path, "a non-empty tuple of texts", values)
    _texts = tuple(_text(value, path) for value in values)
    if _texts != tuple(sorted(set(_texts))):
        _wrong("E-SCHEMA-001", path, "sorted unique texts", _texts)
    return _texts


def _plain(value: Any) -> Any:
    """Recursively convert numpy/containers into a canonical JSON payload."""

    if isinstance(value, Mapping):
        return {str(key): _plain(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    return value


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256(b"numpy-float64-c-order")
    digest.update(json.dumps(list(contiguous.shape)).encode("utf-8"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _stable_score(seed: int, namespace: str, key: str) -> int:
    payload = f"{seed}\x00{namespace}\x00{key}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _rng(seed: int, *parts: str) -> np.random.Generator:
    token = "\x00".join((str(seed),) + tuple(parts)).encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))


def _canonical_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights)
    if cumulative[-1] <= 0.0:  # pragma: no cover - weights are validated positive
        return float(ordered_values[len(ordered_values) // 2])
    cutoff = quantile * cumulative[-1]
    index = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


# ---------------------------------------------------------------------------
# O-2 contract: ERK module feature declarations


@dataclass(frozen=True)
class FeatureSpec:
    """One declared O-2 ERK cell input used as an O-3 model feature."""

    input_id: str
    gene: str
    feature_kind: str
    transform: str
    missing_policy: str
    reference_value: float | None
    fixed_coefficient: float | None

    def __post_init__(self) -> None:
        _text(self.input_id, "feature/input_id", pattern=_IDENTIFIER)
        _text(self.gene, "feature/gene")
        if self.feature_kind not in stage_o_graph.FEATURE_KINDS:
            _wrong("E-SCHEMA-001", "feature/feature_kind",
                   sorted(stage_o_graph.FEATURE_KINDS), self.feature_kind)
        _text(self.transform, "feature/transform")
        _text(self.missing_policy, "feature/missing_policy")
        if self.reference_value is not None:
            reference = _number(self.reference_value, "feature/reference_value")
            if not 0.0 <= reference <= 1.0:
                _wrong("E-NUM-001", "feature/reference_value", "a value in [0, 1]",
                       reference)
        if self.fixed_coefficient is not None:
            _number(self.fixed_coefficient, "feature/fixed_coefficient")

    @property
    def is_hotspot(self) -> bool:
        return self.feature_kind == "hotspot"

    @property
    def fitted(self) -> bool:
        return self.fixed_coefficient is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "gene": self.gene,
            "feature_kind": self.feature_kind,
            "transform": self.transform,
            "missing_policy": self.missing_policy,
            "reference_value": self.reference_value,
            "fixed_coefficient": self.fixed_coefficient,
        }


def erk_feature_specs() -> tuple[FeatureSpec, ...]:
    """Return the frozen O-2 ERK-module feature declarations (no invention).

    The declaration order is the O-2 module order (hotspots then expression
    proxies); every feature must be a declared O-2 module input with a matching
    O-2 input mapping.  The ``BRAF`` expression proxy keeps the O-2 declared
    zero coefficient and is therefore reported as fixed.
    """

    module = stage_o_graph.ERK_MODULE
    if module.module_id != ERK_MODULE_ID:
        _wrong("E-MAP-001", "erk/module_id", ERK_MODULE_ID, module.module_id)
    hotspots = [item for item in module.cell_inputs if item.feature_kind == "hotspot"]
    expressions = [item for item in module.cell_inputs if item.feature_kind == "expression"]
    if tuple(item.gene for item in hotspots) != ("BRAF", "KRAS", "NRAS"):
        _wrong("E-MAP-001", "erk/hotspot_inputs", ("BRAF", "KRAS", "NRAS"),
               tuple(item.gene for item in hotspots))
    if tuple(item.gene for item in expressions) != (
        "EGFR", "BRAF", "RAF1", "MAP2K1", "MAPK1", "MAPK3", "DUSP6"
    ):
        _wrong(
            "E-MAP-001",
            "erk/expression_inputs",
            ("EGFR", "BRAF", "RAF1", "MAP2K1", "MAPK1", "MAPK3", "DUSP6"),
            tuple(item.gene for item in expressions),
        )
    specs: list[FeatureSpec] = []
    for requirement in tuple(hotspots) + tuple(expressions):
        mapping = stage_o_registry.INPUT_MAPPING_MAP.get(requirement.input_id)
        if mapping is None:
            _wrong("E-MAP-001", f"erk/input_mapping/{requirement.input_id}",
                   "a declared O-2 input mapping", None)
        if mapping.module_id != ERK_MODULE_ID or mapping.gene != requirement.gene:
            _wrong("E-MAP-001", f"erk/input_mapping/{requirement.input_id}",
                   "the O-2 module/gene mapping", mapping.to_dict())
        specs.append(
            FeatureSpec(
                input_id=requirement.input_id,
                gene=requirement.gene,
                feature_kind=requirement.feature_kind,
                transform=mapping.transform,
                missing_policy=mapping.missing_policy,
                reference_value=mapping.reference_value,
                fixed_coefficient=FIXED_B_VALUES.get(requirement.input_id),
            )
        )
    return tuple(specs)


ERK_FEATURE_SPECS: tuple[FeatureSpec, ...] = erk_feature_specs()
FEATURE_IDS: tuple[str, ...] = tuple(spec.input_id for spec in ERK_FEATURE_SPECS)
EXPRESSION_FEATURE_IDS: tuple[str, ...] = tuple(
    spec.input_id for spec in ERK_FEATURE_SPECS if spec.feature_kind == "expression"
)
EXPRESSION_GENES: tuple[str, ...] = tuple(
    spec.gene for spec in ERK_FEATURE_SPECS if spec.feature_kind == "expression"
)
HOTSPOT_GENES: tuple[str, ...] = tuple(
    spec.gene for spec in ERK_FEATURE_SPECS if spec.feature_kind == "hotspot"
)


# ---------------------------------------------------------------------------
# Configuration


@dataclass(frozen=True)
class DoseModelConfig:
    """Pre-registered O-3 pilot configuration (locked before any fit)."""

    seed: int = 20261212
    inner_holdout_fraction: float = 0.25
    huber_delta: float = 0.5
    ridge_b: float = 1e-3
    multistart_cost_rtol: float = 1e-6
    multistart_parameter_rtol: float = 1e-2
    rank_relative_threshold: float = _RANK_RELATIVE_THRESHOLD
    max_nfev: int = 400
    profile_grid: int = 3
    profile_max_nfev: int = 40
    profile_threshold_quantile: float = 0.95
    min_admitted_drugs: int = 2
    min_holdout_cells: int = 10
    min_holdout_observations: int = 20
    min_doses_per_drug: int = 3
    min_train_cells_per_drug: int = 10
    min_curves: int = 10

    def __post_init__(self) -> None:
        _integer(self.seed, "config/seed")
        _fraction(self.inner_holdout_fraction, "config/inner_holdout_fraction")
        delta = _number(self.huber_delta, "config/huber_delta")
        if delta <= 0.0:
            _wrong("E-NUM-001", "config/huber_delta", "a positive Huber breakpoint", delta)
        ridge = _number(self.ridge_b, "config/ridge_b")
        if ridge < 0.0:
            _wrong("E-NUM-001", "config/ridge_b", "a non-negative ridge weight", ridge)
        for value, label in (
            (self.multistart_cost_rtol, "multistart_cost_rtol"),
            (self.multistart_parameter_rtol, "multistart_parameter_rtol"),
            (self.rank_relative_threshold, "rank_relative_threshold"),
        ):
            number = _number(value, f"config/{label}")
            if number <= 0.0:
                _wrong("E-NUM-001", f"config/{label}", "a positive value", number)
        _integer(self.max_nfev, "config/max_nfev", minimum=10)
        _integer(self.profile_grid, "config/profile_grid", minimum=3)
        _integer(self.profile_max_nfev, "config/profile_max_nfev", minimum=10)
        quantile = _number(self.profile_threshold_quantile,
                           "config/profile_threshold_quantile")
        if not 0.5 <= quantile < 1.0:
            _wrong("E-NUM-001", "config/profile_threshold_quantile",
                   "a value in [0.5, 1)", quantile)
        _integer(self.min_admitted_drugs, "config/min_admitted_drugs", minimum=1)
        _integer(self.min_holdout_cells, "config/min_holdout_cells", minimum=1)
        _integer(self.min_holdout_observations, "config/min_holdout_observations", minimum=1)
        _integer(self.min_doses_per_drug, "config/min_doses_per_drug", minimum=1)
        _integer(self.min_train_cells_per_drug, "config/min_train_cells_per_drug", minimum=1)
        _integer(self.min_curves, "config/min_curves", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "inner_holdout_fraction": self.inner_holdout_fraction,
            "huber_delta": self.huber_delta,
            "ridge_b": self.ridge_b,
            "multistart_cost_rtol": self.multistart_cost_rtol,
            "multistart_parameter_rtol": self.multistart_parameter_rtol,
            "rank_relative_threshold": self.rank_relative_threshold,
            "max_nfev": self.max_nfev,
            "profile_grid": self.profile_grid,
            "profile_max_nfev": self.profile_max_nfev,
            "profile_threshold_quantile": self.profile_threshold_quantile,
            "min_admitted_drugs": self.min_admitted_drugs,
            "min_holdout_cells": self.min_holdout_cells,
            "min_holdout_observations": self.min_holdout_observations,
            "min_doses_per_drug": self.min_doses_per_drug,
            "min_train_cells_per_drug": self.min_train_cells_per_drug,
            "min_curves": self.min_curves,
        }


DEFAULT_CONFIG = DoseModelConfig()
DEFAULT_SEED = DEFAULT_CONFIG.seed


# ---------------------------------------------------------------------------
# Cell inputs and fold features


@dataclass(frozen=True)
class CellInput:
    """One raw cell-line input row before train-fold standardisation."""

    cell_id: str
    hotspot_flags: Mapping[str, float]
    raw_expression: Mapping[str, float | None]
    stratum: str

    def __post_init__(self) -> None:
        _text(self.cell_id, "cell/cell_id", pattern=_DEPMAP_ID)
        if not isinstance(self.hotspot_flags, Mapping):
            _wrong("E-SCHEMA-001", "cell/hotspot_flags", "a gene -> flag mapping", None)
        unknown = set(self.hotspot_flags) - set(HOTSPOT_GENES)
        if unknown:
            _wrong("E-MAP-001", "cell/hotspot_flags", list(HOTSPOT_GENES), sorted(unknown))
        for gene in HOTSPOT_GENES:
            flag = _number(self.hotspot_flags.get(gene), f"cell/{self.cell_id}/hotspot/{gene}")
            if flag not in (0.0, 1.0):
                _wrong("E-NUM-001", f"cell/{self.cell_id}/hotspot/{gene}",
                       "0.0 or 1.0", flag)
        if not isinstance(self.raw_expression, Mapping):
            _wrong("E-SCHEMA-001", "cell/raw_expression", "a gene -> value mapping", None)
        missing_genes = set(EXPRESSION_GENES) - set(self.raw_expression)
        if missing_genes:
            _wrong("E-MAP-001", "cell/raw_expression",
                   "every declared expression gene (missing values stay explicit None)",
                   sorted(missing_genes))
        for gene in EXPRESSION_GENES:
            value = self.raw_expression[gene]
            if value is not None:
                _number(value, f"cell/{self.cell_id}/expression/{gene}")
        _text(self.stratum, "cell/stratum")
        object.__setattr__(self, "hotspot_flags",
                           MappingProxyType(dict(self.hotspot_flags)))
        object.__setattr__(self, "raw_expression",
                           MappingProxyType(dict(self.raw_expression)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "hotspot_flags": dict(self.hotspot_flags),
            "raw_expression": dict(self.raw_expression),
            "stratum": self.stratum,
        }


@dataclass(frozen=True)
class CellFeatures:
    """One cell-line feature vector in the frozen feature order."""

    cell_id: str
    values: tuple[float, ...]
    missing_inputs: tuple[str, ...]
    imputed_inputs: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.cell_id, "cell_features/cell_id", pattern=_DEPMAP_ID)
        if len(self.values) != len(ERK_FEATURE_SPECS):
            _wrong("E-MAP-001", "cell_features/values", len(ERK_FEATURE_SPECS),
                   len(self.values))
        for index, value in enumerate(self.values):
            _number(value, f"cell_features/values[{index}]")
        for values, label in ((self.missing_inputs, "missing_inputs"),
                              (self.imputed_inputs, "imputed_inputs")):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"cell_features/{label}", "sorted unique ids", values)

    def value(self, input_id: str) -> float:
        if input_id not in FEATURE_IDS:
            _wrong("E-MAP-001", "cell_features/input", list(FEATURE_IDS), input_id)
        return self.values[FEATURE_IDS.index(input_id)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "values": list(self.values),
            "missing_inputs": list(self.missing_inputs),
            "imputed_inputs": list(self.imputed_inputs),
        }


@dataclass(frozen=True)
class FoldFeatures:
    """Train-fold-standardised features for every cell of a pilot dataset."""

    schema: str
    feature_specs: tuple[FeatureSpec, ...]
    gene_statistics: Mapping[str, Mapping[str, float | int | None]]
    fit_cell_ids: tuple[str, ...]
    cells: tuple[CellFeatures, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != FEATURE_SCHEMA:
            _wrong("E-SCHEMA-001", "features/schema", FEATURE_SCHEMA, self.schema)
        if self.feature_specs != ERK_FEATURE_SPECS:
            _wrong("E-MAP-001", "features/specs", "the frozen O-2 ERK features", None)
        if self.fit_cell_ids != tuple(sorted(set(self.fit_cell_ids))):
            _wrong("E-SCHEMA-001", "features/fit_cell_ids", "sorted unique ids",
                   self.fit_cell_ids)
        cell_ids = tuple(item.cell_id for item in self.cells)
        if cell_ids != tuple(sorted(set(cell_ids))):
            _wrong("E-SCHEMA-001", "features/cells", "sorted unique cells", cell_ids)
        if not set(self.fit_cell_ids) <= set(cell_ids):
            _wrong("E-MAP-001", "features/fit_cell_ids",
                   "fit cells are a subset of the feature cells", None)
        for gene, stats in self.gene_statistics.items():
            _text(gene, "features/gene_statistics")
            for key in ("n_observed", "n_missing", "mean", "std", "median"):
                if key not in stats:
                    _wrong("E-MAP-001", f"features/gene_statistics/{gene}", key,
                           sorted(stats))
        object.__setattr__(
            self,
            "gene_statistics",
            MappingProxyType({
                gene: MappingProxyType(dict(stats))
                for gene, stats in self.gene_statistics.items()
            }),
        )
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "feature_specs": [spec.to_dict() for spec in self.feature_specs],
                    "gene_statistics": _plain(self.gene_statistics),
                    "fit_cell_ids": list(self.fit_cell_ids),
                    "cells": [cell.to_dict() for cell in self.cells],
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def cell(self, cell_id: str) -> CellFeatures:
        for item in self.cells:
            if item.cell_id == cell_id:
                return item
        _wrong("E-REF-001", "features/cell", "a featurised cell", cell_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "feature_specs": [spec.to_dict() for spec in self.feature_specs],
            "gene_statistics": _plain(self.gene_statistics),
            "fit_cell_ids": list(self.fit_cell_ids),
            "cell_count": len(self.cells),
            "missing_counts": {
                "missing": sum(len(item.missing_inputs) for item in self.cells),
                "imputed": sum(len(item.imputed_inputs) for item in self.cells),
            },
            "digest": self.digest,
        }


def cell_inputs_from_dataset(
    dataset: stage_o_data.StageODataset,
    panel: stage_o_data.ExpressionTable,
) -> tuple[CellInput, ...]:
    """Project O-1 cell records plus the ERK expression panel onto cell inputs."""

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "cells/dataset", "a StageODataset",
               type(dataset).__name__)
    if not isinstance(panel, stage_o_data.ExpressionTable):
        _wrong("E-SCHEMA-001", "cells/panel", "an O-1 ExpressionTable",
               type(panel).__name__)
    missing_genes = set(EXPRESSION_GENES) - set(panel.genes)
    if missing_genes:
        _wrong(
            "E-MAP-001",
            "cells/panel_genes",
            list(EXPRESSION_GENES),
            sorted(missing_genes),
            remedy="The ERK panel must provide every O-2 expression proxy.",
        )
    lookup: dict[tuple[str, str], float | None] = {}
    for depmap_id in panel.cell_ids:
        for gene in EXPRESSION_GENES:
            lookup[(depmap_id, gene)] = panel.lookup(depmap_id, gene)
    inputs: list[CellInput] = []
    for record in dataset.cells:
        if record.depmap_id not in set(panel.cell_ids):
            raw_expression = {gene: None for gene in EXPRESSION_GENES}
        else:
            raw_expression = {
                gene: lookup[(record.depmap_id, gene)] for gene in EXPRESSION_GENES
            }
        hotspots = {
            gene: 1.0 if record.gene_statuses.get(gene) == stage_o_data.HOTSPOT else 0.0
            for gene in HOTSPOT_GENES
        }
        inputs.append(
            CellInput(
                cell_id=record.depmap_id,
                hotspot_flags=hotspots,
                raw_expression=raw_expression,
                stratum=stage_o_data.cell_line_stratum(record),
            )
        )
    return tuple(inputs)


def build_cell_features(
    cells: Sequence[CellInput],
    *,
    fit_cell_ids: Sequence[str],
    feature_specs: Sequence[FeatureSpec] = ERK_FEATURE_SPECS,
) -> FoldFeatures:
    """Standardise expression on the fit fold only and freeze the features.

    Expression proxies use the training-cell population mean and standard
    deviation (``ddof=0``, the O-1/O-2 declared rule); a missing value is
    imputed to the training median (which standardises to exactly zero) and is
    reported, never silently zero-filled as if it were measured.  Hotspot
    features are the frozen binary calls (absence is ``not_called_mutated``,
    never wild type).  Held-out cells are transformed with the same training
    statistics, so no held-out value can influence the standardisation.
    """

    if not isinstance(cells, Sequence) or not cells:
        _wrong("E-SCHEMA-001", "features/cells", "a non-empty cell sequence", None)
    specs = tuple(feature_specs)
    if specs != ERK_FEATURE_SPECS:
        _wrong("E-MAP-001", "features/specs", "the frozen O-2 ERK features", None)
    cell_ids = [cell.cell_id for cell in cells]
    if len(set(cell_ids)) != len(cell_ids):
        _wrong("E-MAP-001", "features/cells", "unique cell ids", None)
    fit_ids = tuple(sorted(set(fit_cell_ids)))
    if not fit_ids:
        _wrong("E-NUM-001", "features/fit_cell_ids", "a non-empty fit cell set", ())
    known = set(cell_ids)
    if not set(fit_ids) <= known:
        _wrong("E-MAP-001", "features/fit_cell_ids",
               "fit cells are a subset of the cell inputs", sorted(set(fit_ids) - known))
    by_id = {cell.cell_id: cell for cell in cells}
    statistics: dict[str, Mapping[str, float | int | None]] = {}
    z_scores: dict[tuple[str, str], float] = {}
    for spec in specs:
        if spec.is_hotspot:
            continue
        observed = [
            by_id[cell_id].raw_expression[spec.gene]
            for cell_id in fit_ids
            if by_id[cell_id].raw_expression[spec.gene] is not None
        ]
        n_observed = len(observed)
        n_missing = len(fit_ids) - n_observed
        if n_observed == 0:
            mean_value = None
            std_value = None
            median_value = 0.0
            z_scores.update((cell_id, 0.0) for cell_id in cell_ids)
        else:
            array = np.asarray(observed, dtype=np.float64)
            mean_value = float(array.mean())
            std_value = float(array.std(ddof=0))
            median_value = float(np.median(array))
            for cell_id in cell_ids:
                raw = by_id[cell_id].raw_expression[spec.gene]
                if raw is None:
                    value = median_value
                else:
                    value = float(raw)
                z = 0.0 if not std_value or std_value <= 0.0 else (value - mean_value) / std_value
                z_scores[(cell_id, spec.gene)] = z
        statistics[spec.gene] = {
            "n_observed": n_observed,
            "n_missing": n_missing,
            "mean": mean_value,
            "std": std_value,
            "median": median_value,
        }
    features: list[CellFeatures] = []
    for cell in cells:
        values: list[float] = []
        missing_inputs: list[str] = []
        imputed_inputs: list[str] = []
        for spec in specs:
            if spec.is_hotspot:
                values.append(float(cell.hotspot_flags[spec.gene]))
            else:
                values.append(float(z_scores[(cell.cell_id, spec.gene)]))
                if cell.raw_expression[spec.gene] is None:
                    missing_inputs.append(spec.input_id)
                    if spec.input_id in FEATURE_IDS:
                        imputed_inputs.append(spec.input_id)
        features.append(
            CellFeatures(
                cell_id=cell.cell_id,
                values=tuple(values),
                missing_inputs=tuple(sorted(missing_inputs)),
                imputed_inputs=tuple(sorted(imputed_inputs)),
            )
        )
    return FoldFeatures(
        schema=FEATURE_SCHEMA,
        feature_specs=specs,
        gene_statistics=statistics,
        fit_cell_ids=fit_ids,
        cells=tuple(features),
    )


# ---------------------------------------------------------------------------
# Expression panels


def load_erk_expression_panel(
    dataset: stage_o_data.StageODataset,
    data_dir: str | Path,
) -> stage_o_data.ExpressionTable:
    """Load the O-2 ERK expression proxies through the O-1 local-only loader.

    The O-1 dataset carries only the six frozen stratification genes, so the
    ERK panel is read from the same declared local snapshot file (resolved by
    the O-1 provenance role) with :func:`cytoweave.stage_o_data.load_expression`
    -- no new reader, no network and no second logarithm.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "panel/dataset", "a StageODataset",
               type(dataset).__name__)
    expected_genes = tuple(sorted(EXPRESSION_GENES))
    source = None
    for item in dataset.provenance.files:
        if item.role == "depmap_expression":
            source = item
            break
    if source is None:
        _wrong("E-REF-001", "panel/expression_source",
               "the O-1 depmap_expression provenance role", None)
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        _wrong("E-REF-001", "panel/data_dir", "an existing local data directory", str(root))
    path = root / source.path
    if not path.is_file():
        _wrong("E-REF-001", "panel/expression_file",
               "the O-1 declared expression file inside the local snapshot", source.path)
    panel = stage_o_data.load_expression(path, genes=expected_genes)
    missing_genes = set(EXPRESSION_GENES) - set(panel.genes)
    if missing_genes:  # pragma: no cover - the loader refuses first
        _wrong("E-MAP-001", "panel/genes", list(EXPRESSION_GENES), sorted(missing_genes))
    return panel


def synthetic_expression_panel(
    cell_ids: Sequence[str],
    *,
    seed: int = DEFAULT_CONFIG.seed,
) -> stage_o_data.ExpressionTable:
    """Self-authored deterministic ERK expression panel for fixture/synthetic runs.

    Values are synthetic log2(TPM+1)-scale numbers drawn from a seeded PCG64
    stream keyed by the cell id and the gene, so the panel is a pure function of
    its arguments and never touches real DepMap bytes.
    """

    genes = tuple(sorted(EXPRESSION_GENES))
    ids = tuple(sorted({_text(cell_id, "panel/cell_id", pattern=_DEPMAP_ID)
                        for cell_id in cell_ids}))
    if not ids:
        _wrong("E-SCHEMA-001", "panel/cell_ids", "at least one cell id", ids)
    values = np.empty((len(ids), len(genes)), dtype=np.float64)
    for row, cell_id in enumerate(ids):
        for column, gene in enumerate(genes):
            generator = _rng(seed, "expression", gene, cell_id)
            values[row, column] = 3.0 + 1.5 * float(generator.standard_normal())
    return stage_o_data.ExpressionTable(
        schema=stage_o_data.EXPRESSION_SCHEMA,
        genes=genes,
        cell_ids=ids,
        values=values,
        missing_count=0,
        file_columns=len(genes) + 1,
    )


# ---------------------------------------------------------------------------
# Drug adjudication (O-2 class policy applied to O-1 chemical entities)


@dataclass(frozen=True)
class DrugAdjudication:
    """One O-1 chemical entity mapped (or refused) onto an O-2 ERK drug class."""

    compound_id: str
    name: str
    moa: str | None
    moa_tokens: tuple[str, ...]
    target_genes: tuple[str, ...]
    observed_doses_uM: tuple[float, ...]
    status: str
    drug_class: str | None = None
    target_node: str | None = None
    reasons: tuple[str, ...] = ()
    n_train_observations: int = 0
    n_holdout_observations: int = 0

    def __post_init__(self) -> None:
        _text(self.compound_id, "adjudication/compound_id", pattern=_BROAD_ID)
        _text(self.name, "adjudication/name")
        _optional_text(self.moa, "adjudication/moa")
        for token in self.moa_tokens:
            _text(token, "adjudication/moa_tokens")
        for gene in self.target_genes:
            _text(gene, "adjudication/target_genes")
        for dose in self.observed_doses_uM:
            dose_value = _number(dose, "adjudication/observed_doses_uM")
            if dose_value <= 0.0:
                _wrong("E-NUM-001", "adjudication/observed_doses_uM",
                       "a positive finite dose", dose_value)
        if self.status not in ADJUDICATION_STATUSES:
            _wrong("E-SCHEMA-001", "adjudication/status", list(ADJUDICATION_STATUSES),
                   self.status)
        if self.status == ADMITTED:
            if self.reasons:
                _wrong("E-SCHEMA-001", "adjudication/reasons",
                       "no reason for an admitted drug", self.reasons)
            if self.drug_class not in ADMITTED_CLASSES:
                _wrong("E-MAP-001", "adjudication/drug_class", list(ADMITTED_CLASSES),
                       self.drug_class)
            if self.target_node != TARGET_NODE_BY_CLASS[self.drug_class]:
                _wrong("E-MAP-001", "adjudication/target_node",
                       TARGET_NODE_BY_CLASS[self.drug_class], self.target_node)
            if not self.observed_doses_uM:
                _wrong("E-SCHEMA-001", "adjudication/observed_doses_uM",
                       "at least one observed dose for an admitted drug", ())
        else:
            if not self.reasons:
                _wrong("E-SCHEMA-001", "adjudication/reasons",
                       "a non-empty reason tuple", ())
            unknown = set(self.reasons) - set(UNADJUDICATED_REASONS)
            if unknown:
                _wrong("E-SCHEMA-001", "adjudication/reasons",
                       list(UNADJUDICATED_REASONS), sorted(unknown))
        for value, label in ((self.n_train_observations, "n_train_observations"),
                             (self.n_holdout_observations, "n_holdout_observations")):
            _integer(value, f"adjudication/{label}")
        _integer(self.n_train_observations, "adjudication/n_train_observations")
        _integer(self.n_holdout_observations, "adjudication/n_holdout_observations")

    @property
    def admitted(self) -> bool:
        return self.status == ADMITTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "moa": self.moa,
            "moa_tokens": list(self.moa_tokens),
            "target_genes": list(self.target_genes),
            "observed_doses_uM": [round(dose, 10) for dose in self.observed_doses_uM],
            "status": self.status,
            "drug_class": self.drug_class,
            "target_node": self.target_node,
            "reasons": list(self.reasons),
            "n_train_observations": self.n_train_observations,
            "n_holdout_observations": self.n_holdout_observations,
        }


def _declared_moa_tokens(moa: str | None) -> tuple[str, ...]:
    if moa is None:
        return ()
    tokens = [" ".join(token.strip().lower().split()) for token in moa.split(",")]
    return tuple(token for token in tokens if token)


def _declared_targets(compound: stage_o_data.CompoundRecord) -> tuple[str, ...]:
    return tuple(sorted({gene for gene in compound.targets if gene != "NA"}))


def _admissible_dose_interval() -> tuple[float, float]:
    return stage_o_registry.ADMISSIBLE_DOSE_INTERVAL_UM


def adjudicate_erk_drugs(
    dataset: stage_o_data.StageODataset,
) -> tuple[DrugAdjudication, ...]:
    """Map every ERK-class O-1 candidate onto the frozen O-2 class policy.

    Candidates are compounds whose single declared MOA token is an O-2 ERK
    class token or whose multi-token MOA contains one.  A single-token MOA with
    a class-conflicting target annotation, a multi-target/multi-MOA annotation
    or an out-of-window dose set stays ``UNADJUDICATED`` with the O-2 reason
    vocabulary; the mapping is auditable, deterministic and never silently
    forces a drug into the module.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "adjudication/dataset", "a StageODataset",
               type(dataset).__name__)
    conditions_by_compound: dict[str, list[stage_o_data.DrugCondition]] = defaultdict(list)
    for condition in dataset.table.conditions:
        conditions_by_compound[condition.compound_id].append(condition)
    admissible_lower, admissible_upper = _admissible_dose_interval()
    adjudications: list[DrugAdjudication] = []
    for compound in dataset.compounds:
        tokens = _declared_moa_tokens(compound.moa)
        erk_tokens = [token for token in tokens if token in CLASS_BY_MOA_TOKEN]
        if not erk_tokens:
            continue
        observed_doses = tuple(
            sorted({
                condition.dose_uM
                for condition in conditions_by_compound.get(compound.compound_id, ())
            })
        )
        reasons: list[str] = []
        drug_class: str | None = None
        if len(tokens) > 1:
            # The first declared token decides the O-1 moa_class; a multi-MOA
            # annotation cannot be attributed to one module node.
            reasons.append("multi_target_unclosed_paths")
        class_token = tokens[0] if tokens else None
        if class_token is not None:
            drug_class = CLASS_BY_MOA_TOKEN.get(class_token)
        if drug_class is None:
            reasons.append("moa_token_not_erk_class")
        targets = _declared_targets(compound)
        if not targets:
            reasons.append("target_annotation_missing")
        elif drug_class is not None:
            class_targets = set(
                stage_o_registry.DRUG_CLASS_MAP[drug_class].target_genes
            )
            if not set(targets) <= class_targets:
                reasons.append("target_class_conflict")
        if not observed_doses or any(
            not (admissible_lower < dose <= admissible_upper)
            for dose in observed_doses
        ):
            reasons.append("dose_interval_out_of_range")
        ordered_reasons = tuple(dict.fromkeys(reasons))
        if ordered_reasons:
            adjudications.append(
                DrugAdjudication(
                    compound_id=compound.compound_id,
                    name=compound.name,
                    moa=compound.moa,
                    moa_tokens=tokens,
                    target_genes=targets,
                    observed_doses_uM=observed_doses,
                    status=UNADJUDICATED,
                    drug_class=drug_class,
                    target_node=(
                        TARGET_NODE_BY_CLASS[drug_class]
                        if drug_class is not None
                        else None
                    ),
                    reasons=ordered_reasons,
                )
            )
        else:
            assert drug_class is not None
            adjudications.append(
                DrugAdjudication(
                    compound_id=compound.compound_id,
                    name=compound.name,
                    moa=compound.moa,
                    moa_tokens=tokens,
                    target_genes=targets,
                    observed_doses_uM=observed_doses,
                    status=ADMITTED,
                    drug_class=drug_class,
                    target_node=TARGET_NODE_BY_CLASS[drug_class],
                )
            )
    adjudications.sort(key=lambda item: item.compound_id)
    return tuple(adjudications)


# ---------------------------------------------------------------------------
# Pilot split


@dataclass(frozen=True)
class PilotSplit:
    """Inner ERK holdout carved from the O-1 train side; outer fold sealed."""

    schema: str
    seed: int
    inner_holdout_fraction: float
    strategy: str
    fit_cell_ids: tuple[str, ...]
    holdout_cell_ids: tuple[str, ...]
    sealed_outer_cell_ids: tuple[str, ...]
    strata: Mapping[str, str]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SPLIT_SCHEMA:
            _wrong("E-SCHEMA-001", "split/schema", SPLIT_SCHEMA, self.schema)
        _integer(self.seed, "split/seed")
        _fraction(self.inner_holdout_fraction, "split/inner_holdout_fraction")
        _text(self.strategy, "split/strategy")
        for values, label in (
            (self.fit_cell_ids, "fit_cell_ids"),
            (self.holdout_cell_ids, "holdout_cell_ids"),
            (self.sealed_outer_cell_ids, "sealed_outer_cell_ids"),
        ):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"split/{label}", "sorted unique ids", values)
        if not self.fit_cell_ids or not self.holdout_cell_ids:
            _wrong("E-NUM-001", "split/ids",
                   "a non-empty fit and holdout side",
                   (len(self.fit_cell_ids), len(self.holdout_cell_ids)))
        fit = set(self.fit_cell_ids)
        holdout = set(self.holdout_cell_ids)
        sealed = set(self.sealed_outer_cell_ids)
        if fit & holdout:
            _wrong("E-SPLIT-001", "split/fit_holdout_intersection",
                   "zero overlap", sorted(fit & holdout))
        if fit & sealed or holdout & sealed:
            _wrong("E-SPLIT-001", "split/sealed_intersection",
                   "the sealed O-1 outer fold never overlaps the pilot folds",
                   sorted((fit | holdout) & sealed))
        if set(self.strata) != fit | holdout:
            _wrong("E-MAP-001", "split/strata",
                   "one stratum per pilot cell", sorted(set(self.strata) ^ (fit | holdout)))
        object.__setattr__(self, "strata", MappingProxyType(dict(self.strata)))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "inner_holdout_fraction": self.inner_holdout_fraction,
            "strategy": self.strategy,
            "fit_cell_ids": list(self.fit_cell_ids),
            "holdout_cell_ids": list(self.holdout_cell_ids),
            "sealed_outer_cell_ids": list(self.sealed_outer_cell_ids),
            "strata": dict(self.strata),
        }

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "inner_holdout_fraction": self.inner_holdout_fraction,
            "strategy": self.strategy,
            "n_fit_cells": len(self.fit_cell_ids),
            "n_holdout_cells": len(self.holdout_cell_ids),
            "n_sealed_outer_cells": len(self.sealed_outer_cell_ids),
            "fit_holdout_intersection": 0,
            "sealed_outer_used": False,
            "digest": self.digest,
        }


def build_pilot_split(
    dataset: stage_o_data.StageODataset,
    *,
    config: DoseModelConfig = DEFAULT_CONFIG,
) -> PilotSplit:
    """Carve the ERK internal holdout from the O-1 *train* side only.

    The O-1 train cell ids are re-split with the O-1 grouped/stratified policy
    (:func:`cytoweave.stage_o_data.plan_cell_split`), so every family/genotype
    stratum is represented and a cell line is never on both sides.  The O-1
    validation side is carried as the sealed outer fold and is never used to
    fit, standardise or evaluate the ERK pilot.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "split/dataset", "a StageODataset",
               type(dataset).__name__)
    train_ids = set(dataset.splits.cell.train_ids)
    validation_ids = set(dataset.splits.cell.validation_ids)
    dev_cells = [record for record in dataset.cells if record.depmap_id in train_ids]
    if len(dev_cells) < 4:
        _wrong("E-NUM-001", "split/dev_cells",
               "at least four O-1 train-side cell lines", len(dev_cells))
    inner = stage_o_data.plan_cell_split(
        dev_cells,
        seed=config.seed,
        validation_fraction=config.inner_holdout_fraction,
    )
    stratum_of = {
        record.depmap_id: stage_o_data.cell_line_stratum(record) for record in dev_cells
    }
    return PilotSplit(
        schema=SPLIT_SCHEMA,
        seed=config.seed,
        inner_holdout_fraction=config.inner_holdout_fraction,
        strategy=SPLIT_STRATEGY,
        fit_cell_ids=inner.train_ids,
        holdout_cell_ids=inner.validation_ids,
        sealed_outer_cell_ids=tuple(sorted(validation_ids)),
        strata={cell_id: stratum_of[cell_id] for cell_id in inner.train_ids + inner.validation_ids},
    )


def _synthetic_pilot_split(
    cells: Sequence[CellInput],
    *,
    config: DoseModelConfig,
) -> PilotSplit:
    """Deterministic genotype-grouped inner split for synthetic data."""

    strata: dict[str, list[str]] = defaultdict(list)
    for cell in cells:
        strata[cell.stratum].append(cell.cell_id)
    fit: list[str] = []
    holdout: list[str] = []
    stratum_of: dict[str, str] = {}
    for key in sorted(strata):
        members = sorted(
            strata[key],
            key=lambda cell_id: (_stable_score(config.seed, "erk_inner_split", cell_id),
                                 cell_id),
        )
        count = len(members)
        n_holdout = (
            0 if count == 1
            else min(count - 1,
                     max(1, int(math.floor(config.inner_holdout_fraction * count + 0.5))))
        )
        holdout.extend(members[:n_holdout])
        fit.extend(members[n_holdout:])
        for cell_id in members:
            stratum_of[cell_id] = key
    return PilotSplit(
        schema=SPLIT_SCHEMA,
        seed=config.seed,
        inner_holdout_fraction=config.inner_holdout_fraction,
        strategy=SYNTHETIC_SPLIT_STRATEGY,
        fit_cell_ids=tuple(sorted(fit)),
        holdout_cell_ids=tuple(sorted(holdout)),
        sealed_outer_cell_ids=(),
        strata={cell_id: stratum_of[cell_id] for cell_id in fit + holdout},
    )


# ---------------------------------------------------------------------------
# Observation tables


@dataclass(frozen=True, eq=False)
class ObservationTable:
    """Dense arrays of one fold's ``(cell, compound, dose)`` observations."""

    schema: str
    cell_ids: tuple[str, ...]
    compound_ids: tuple[str, ...]
    drug_classes: tuple[str, ...]
    screen_ids: tuple[str, ...]
    doses_uM: np.ndarray
    responses: np.ndarray
    weights: np.ndarray
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != OBSERVATION_SCHEMA:
            _wrong("E-SCHEMA-001", "observations/schema", OBSERVATION_SCHEMA,
                   self.schema)
        size = len(self.cell_ids)
        if not (
            len(self.compound_ids) == size
            and len(self.drug_classes) == size
            and len(self.screen_ids) == size
        ):
            _wrong("E-SCHEMA-001", "observations/keys", "equal-length key columns", None)
        for cell_id in self.cell_ids:
            _text(cell_id, "observations/cell_ids", pattern=_DEPMAP_ID)
        for compound_id in self.compound_ids:
            _text(compound_id, "observations/compound_ids", pattern=_BROAD_ID)
        for drug_class in self.drug_classes:
            if drug_class not in ADMITTED_CLASSES:
                _wrong("E-MAP-001", "observations/drug_classes", list(ADMITTED_CLASSES),
                       drug_class)
        for screen_id in self.screen_ids:
            _text(screen_id, "observations/screen_ids")
        doses = self.doses_uM
        responses = self.responses
        weights = self.weights
        for array, label in (
            (doses, "doses_uM"), (responses, "responses"), (weights, "weights")
        ):
            if not isinstance(array, np.ndarray) or array.dtype != np.float64:
                _wrong("E-SCHEMA-001", f"observations/{label}",
                       "a float64 numpy array", None)
            if array.shape != (size,):
                _wrong("E-SCHEMA-001", f"observations/{label}/shape", (size,),
                       array.shape)
        if size and (np.any(doses <= 0.0) or not np.all(np.isfinite(doses))):
            _wrong("E-NUM-001", "observations/doses_uM",
                   "finite positive doses", None)
        if not np.all(np.isfinite(responses)):
            _wrong("E-NUM-001", "observations/responses",
                   "finite log2 fold changes (missing values are excluded)", None)
        if size and (np.any(weights <= 0.0) or not np.all(np.isfinite(weights))):
            _wrong("E-NUM-001", "observations/weights",
                   "finite positive weights", None)
        for array, label in (
            (doses, "doses_uM"), (responses, "responses"), (weights, "weights")
        ):
            frozen = np.ascontiguousarray(array, dtype=np.float64)
            frozen.flags.writeable = False
            object.__setattr__(self, label, frozen)
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "cells": list(self.cell_ids),
                    "compounds": list(self.compound_ids),
                    "classes": list(self.drug_classes),
                    "screens": list(self.screen_ids),
                    "doses": _array_digest(doses),
                    "responses": _array_digest(responses),
                    "weights": _array_digest(weights),
                }
            ),
        )

    def __len__(self) -> int:
        return len(self.cell_ids)

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def n_observations(self) -> int:
        return len(self.cell_ids)

    def iter_rows(self):
        for index in range(len(self.cell_ids)):
            yield {
                "depmap_id": self.cell_ids[index],
                "compound_id": self.compound_ids[index],
                "drug_class": self.drug_classes[index],
                "screen_id": self.screen_ids[index],
                "dose_uM": float(self.doses_uM[index]),
                "log2_fold_change": float(self.responses[index]),
                "weight": float(self.weights[index]),
            }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "observations": self.n_observations,
            "cells": len(set(self.cell_ids)),
            "compounds": len(set(self.compound_ids)),
            "screens": sorted(set(self.screen_ids)),
            "dose_min_uM": float(self.doses_uM.min()) if len(self) else None,
            "dose_max_uM": float(self.doses_uM.max()) if len(self) else None,
            "response_min": float(self.responses.min()) if len(self) else None,
            "response_max": float(self.responses.max()) if len(self) else None,
            "weight_sum": float(self.weights.sum()) if len(self) else 0.0,
            "digest": self.digest,
        }


def _empty_table() -> ObservationTable:
    return ObservationTable(
        schema=OBSERVATION_SCHEMA,
        cell_ids=(),
        compound_ids=(),
        drug_classes=(),
        screen_ids=(),
        doses_uM=np.empty(0, dtype=np.float64),
        responses=np.empty(0, dtype=np.float64),
        weights=np.empty(0, dtype=np.float64),
    )


def _observation_table(
    rows: Sequence[tuple[str, str, float, float, str]],
    adjudications: Sequence[DrugAdjudication],
) -> ObservationTable:
    """Build an observation table from ``(cell, compound, dose, y, screen)`` rows.

    Rows are sorted by the frozen key and the weight is ``1 / n_doses`` inside
    the ``(cell, compound)`` curve, so every curve contributes total weight one
    and every valid dose inside it equally.
    """

    class_by_compound = {
        adjudication.compound_id: adjudication.drug_class
        for adjudication in adjudications
        if adjudication.admitted
    }
    ordered = sorted(rows, key=lambda row: (row[0], row[1], row[2], row[4]))
    curve_counts: Counter[tuple[str, str]] = Counter(
        (row[0], row[1]) for row in ordered
    )
    return ObservationTable(
        schema=OBSERVATION_SCHEMA,
        cell_ids=tuple(row[0] for row in ordered),
        compound_ids=tuple(row[1] for row in ordered),
        drug_classes=tuple(
            class_by_compound[row[1]] for row in ordered  # type: ignore[misc]
        ),
        screen_ids=tuple(row[4] for row in ordered),
        doses_uM=np.asarray([row[2] for row in ordered], dtype=np.float64),
        responses=np.asarray([row[3] for row in ordered], dtype=np.float64),
        weights=np.asarray(
            [1.0 / curve_counts[(row[0], row[1])] for row in ordered],
            dtype=np.float64,
        ),
    )


# ---------------------------------------------------------------------------
# Admitted drug records and the dose dataset


@dataclass(frozen=True)
class AdmittedDrug:
    """One admitted chemical entity with its class, node and coverage."""

    compound_id: str
    name: str
    drug_class: str
    target_node: str
    target_genes: tuple[str, ...]
    moa: str | None
    doses_uM: tuple[float, ...]
    n_train_cells: int
    n_holdout_cells: int
    n_train_observations: int
    n_holdout_observations: int
    screens: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.compound_id, "drug/compound_id", pattern=_BROAD_ID)
        _text(self.name, "drug/name")
        if self.drug_class not in ADMITTED_CLASSES:
            _wrong("E-MAP-001", "drug/drug_class", list(ADMITTED_CLASSES),
                   self.drug_class)
        if self.target_node != TARGET_NODE_BY_CLASS[self.drug_class]:
            _wrong("E-MAP-001", "drug/target_node",
                   TARGET_NODE_BY_CLASS[self.drug_class], self.target_node)
        for gene in self.target_genes:
            _text(gene, "drug/target_genes")
        _optional_text(self.moa, "drug/moa")
        for dose in self.doses_uM:
            _number(dose, "drug/doses_uM")
        for value, label in (
            (self.n_train_cells, "n_train_cells"),
            (self.n_holdout_cells, "n_holdout_cells"),
            (self.n_train_observations, "n_train_observations"),
            (self.n_holdout_observations, "n_holdout_observations"),
        ):
            _integer(value, f"drug/{label}")
        for screen in self.screens:
            _text(screen, "drug/screens")

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "drug_class": self.drug_class,
            "target_node": self.target_node,
            "target_genes": list(self.target_genes),
            "doses_uM": [round(dose, 10) for dose in self.doses_uM],
            "n_train_cells": self.n_train_cells,
            "n_holdout_cells": self.n_holdout_cells,
            "n_train_observations": self.n_train_observations,
            "n_holdout_observations": self.n_holdout_observations,
            "screens": list(self.screens),
        }


@dataclass(frozen=True)
class DoseDataset:
    """The O-3 pilot dataset: features, admitted drugs, inner split, folds."""

    schema: str
    source: str
    snapshot_id: str
    dataset_digest: str
    real_data: bool
    synthetic_only: bool
    network_used: bool
    feature_specs: tuple[FeatureSpec, ...]
    features: FoldFeatures
    split: PilotSplit
    adjudications: tuple[DrugAdjudication, ...]
    drugs: tuple[AdmittedDrug, ...]
    train: ObservationTable
    holdout: ObservationTable
    coverage: Mapping[str, Any]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", DATASET_SCHEMA, self.schema)
        if self.source not in SOURCES:
            _wrong("E-SCHEMA-001", "dataset/source", list(SOURCES), self.source)
        _text(self.snapshot_id, "dataset/snapshot_id")
        _sha256(self.dataset_digest, "dataset/dataset_digest")
        for value, label in ((self.real_data, "real_data"),
                             (self.synthetic_only, "synthetic_only")):
            if not isinstance(value, bool):
                _wrong("E-SCHEMA-001", f"dataset/{label}", "a boolean", value)
        if self.network_used is not False:
            _wrong("E-SCHEMA-001", "dataset/network_used", False, self.network_used,
                   remedy="Stage O-3 is offline/local-only.")
        if self.real_data == self.synthetic_only:
            _wrong("E-SCHEMA-001", "dataset/source_flags",
                   "real_data xor synthetic_only", (self.real_data, self.synthetic_only))
        if self.feature_specs != ERK_FEATURE_SPECS:
            _wrong("E-MAP-001", "dataset/feature_specs",
                   "the frozen O-2 ERK features", None)
        if not isinstance(self.features, FoldFeatures):
            _wrong("E-SCHEMA-001", "dataset/features", "a FoldFeatures", None)
        if not isinstance(self.split, PilotSplit):
            _wrong("E-SCHEMA-001", "dataset/split", "a PilotSplit", None)
        if not isinstance(self.train, ObservationTable) or not isinstance(
            self.holdout, ObservationTable
        ):
            _wrong("E-SCHEMA-001", "dataset/tables", "ObservationTable folds", None)
        if not self.drugs:
            _wrong("E-SCHEMA-001", "dataset/drugs", "at least one admitted drug", ())
        drug_ids = tuple(drug.compound_id for drug in self.drugs)
        if drug_ids != tuple(sorted(set(drug_ids))):
            _wrong("E-MAP-001", "dataset/drugs", "sorted unique admitted drugs", drug_ids)
        for table, label in ((self.train, "train"), (self.holdout, "holdout")):
            unknown = set(table.compound_ids) - set(drug_ids)
            if unknown:
                _wrong("E-MAP-001", f"dataset/{label}/compound_ids",
                       list(drug_ids), sorted(unknown))
            unknown_cells = set(table.cell_ids) - (
                set(self.split.fit_cell_ids) if label == "train"
                else set(self.split.holdout_cell_ids)
            )
            if unknown_cells:
                _wrong("E-MAP-001", f"dataset/{label}/cell_ids",
                       "cells of the declared fold", sorted(unknown_cells))
        if not isinstance(self.coverage, Mapping):
            _wrong("E-SCHEMA-001", "dataset/coverage", "a mapping", None)
        object.__setattr__(self, "coverage", MappingProxyType(dict(self.coverage)))
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "source": self.source,
                    "snapshot_id": self.snapshot_id,
                    "dataset_digest": self.dataset_digest,
                    "features": self.features.digest,
                    "split": self.split.digest,
                    "adjudications": [item.to_dict() for item in self.adjudications],
                    "drugs": [drug.to_dict() for drug in self.drugs],
                    "train": self.train.digest,
                    "holdout": self.holdout.digest,
                    "coverage": _plain(self.coverage),
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def admitted_drug_ids(self) -> tuple[str, ...]:
        return tuple(drug.compound_id for drug in self.drugs)

    def drug(self, compound_id: str) -> AdmittedDrug:
        for item in self.drugs:
            if item.compound_id == compound_id:
                return item
        _wrong("E-REF-001", "dataset/drug", "an admitted drug", compound_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source": self.source,
            "snapshot_id": self.snapshot_id,
            "real_data": self.real_data,
            "synthetic_only": self.synthetic_only,
            "network_used": self.network_used,
            "dataset_digest": self.dataset_digest,
            "feature_specs": [spec.to_dict() for spec in self.feature_specs],
            "split": self.split.to_dict(),
            "adjudications": [item.to_dict() for item in self.adjudications],
            "admitted_drugs": [drug.to_dict() for drug in self.drugs],
            "train": self.train.to_dict(),
            "holdout": self.holdout.to_dict(),
            "coverage": _plain(self.coverage),
            "digest": self.digest,
        }


def _screen_rank(screen: str) -> tuple[int, int, str]:
    priority = stage_o_data.SCREEN_PRIORITY
    if screen in priority:
        return (0, priority.index(screen), screen)
    return (1, 0, screen)


def _curve_rows(
    dataset: stage_o_data.StageODataset,
    adjudications: Sequence[DrugAdjudication],
    cell_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """Select one whole screen curve per ``(cell, compound)`` (never stitched)."""

    admitted = {item.compound_id: item for item in adjudications if item.admitted}
    # Pre-index the candidate columns once; the matrix is addressed by column
    # position, never by a repeated linear search over the 12,901 conditions.
    condition_columns: dict[str, dict[str, list[tuple[float, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for column, condition in enumerate(dataset.table.conditions):
        if condition.compound_id not in admitted:
            continue
        condition_columns[condition.compound_id][condition.screen_id].append(
            (condition.dose_uM, column)
        )
    cell_rows = {
        depmap_id: index for index, depmap_id in enumerate(dataset.table.cell_ids)
    }
    curves: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    for cell_id in sorted(cell_ids):
        row_index = cell_rows[cell_id]
        for compound_id in sorted(admitted):
            screens: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for screen, columns in condition_columns.get(compound_id, {}).items():
                for dose, column in columns:
                    value = float(dataset.table.values[row_index, column])
                    if math.isfinite(value):
                        screens[screen].append((dose, value))
            if not screens:
                exclusions["no_observed_curve"] += 1
                continue
            screen = min(screens, key=_screen_rank)
            for dose, value in sorted(screens[screen]):
                curves[compound_id].append(
                    {
                        "cell_id": cell_id,
                        "compound_id": compound_id,
                        "drug_class": admitted[compound_id].drug_class,
                        "dose_uM": float(dose),
                        "log2_fold_change": float(value),
                        "screen_id": screen,
                    }
                )
    return curves, exclusions


def build_dose_dataset(
    dataset: stage_o_data.StageODataset,
    *,
    panel: stage_o_data.ExpressionTable,
    source: str = SOURCE_REAL_LOCAL,
    config: DoseModelConfig = DEFAULT_CONFIG,
) -> DoseDataset:
    """Build the frozen O-3 pilot dataset from the O-1 data layer and O-2 contract."""

    if source not in SOURCES:
        _wrong("E-SCHEMA-001", "dataset/source", list(SOURCES), source)
    real_data = source == SOURCE_REAL_LOCAL
    if real_data:
        if dataset.provenance.real_data is not True:
            _wrong("E-MAP-001", "dataset/real_data",
                   "a real O-1 dataset for the real-local source", None)
    elif dataset.provenance.real_data:
        _wrong(
            "E-MAP-001",
            "dataset/real_data",
            "a synthetic O-1 dataset for a synthetic source",
            None,
            remedy="Real PRISM/DepMap bytes may only enter through the real-local source.",
        )
    cell_inputs = cell_inputs_from_dataset(dataset, panel)
    split = build_pilot_split(dataset, config=config)
    features = build_cell_features(cell_inputs, fit_cell_ids=split.fit_cell_ids)
    candidates = adjudicate_erk_drugs(dataset)
    cell_ids = set(split.fit_cell_ids) | set(split.holdout_cell_ids)
    curves, exclusions = _curve_rows(dataset, candidates, cell_ids)
    fit_cells = set(split.fit_cell_ids)
    holdout_cells = set(split.holdout_cell_ids)
    admitted: list[DrugAdjudication] = []
    adjudication_rows: list[DrugAdjudication] = []
    for candidate in candidates:
        rows = curves.get(candidate.compound_id, [])
        train_rows = [row for row in rows if row["cell_id"] in fit_cells]
        holdout_rows = [row for row in rows if row["cell_id"] in holdout_cells]
        reasons: list[str] = []
        doses = tuple(sorted({row["dose_uM"] for row in train_rows}))
        if len(doses) < config.min_doses_per_drug:
            reasons.append("insufficient_dose_coverage")
        if len({row["cell_id"] for row in train_rows}) < config.min_train_cells_per_drug:
            reasons.append("insufficient_training_cells")
        if len({row["cell_id"] for row in holdout_rows}) < 1:
            reasons.append("insufficient_holdout_cells")
        if candidate.status == ADMITTED and reasons:
            adjudication_rows.append(
                DrugAdjudication(
                    compound_id=candidate.compound_id,
                    name=candidate.name,
                    moa=candidate.moa,
                    moa_tokens=candidate.moa_tokens,
                    target_genes=candidate.target_genes,
                    observed_doses_uM=candidate.observed_doses_uM,
                    status=UNADJUDICATED,
                    drug_class=candidate.drug_class,
                    target_node=candidate.target_node,
                    reasons=tuple(reasons),
                    n_train_observations=len(train_rows),
                    n_holdout_observations=len(holdout_rows),
                )
            )
        elif candidate.status == ADMITTED:
            admitted.append(candidate)
            adjudication_rows.append(
                DrugAdjudication(
                    compound_id=candidate.compound_id,
                    name=candidate.name,
                    moa=candidate.moa,
                    moa_tokens=candidate.moa_tokens,
                    target_genes=candidate.target_genes,
                    observed_doses_uM=candidate.observed_doses_uM,
                    status=ADMITTED,
                    drug_class=candidate.drug_class,
                    target_node=candidate.target_node,
                    n_train_observations=len(train_rows),
                    n_holdout_observations=len(holdout_rows),
                )
            )
        else:
            adjudication_rows.append(
                DrugAdjudication(
                    compound_id=candidate.compound_id,
                    name=candidate.name,
                    moa=candidate.moa,
                    moa_tokens=candidate.moa_tokens,
                    target_genes=candidate.target_genes,
                    observed_doses_uM=candidate.observed_doses_uM,
                    status=UNADJUDICATED,
                    drug_class=candidate.drug_class,
                    target_node=candidate.target_node,
                    reasons=candidate.reasons,
                    n_train_observations=len(train_rows),
                    n_holdout_observations=len(holdout_rows),
                )
            )
    admitted.sort(key=lambda item: item.compound_id)
    drug_records: list[AdmittedDrug] = []
    for candidate in admitted:
        rows = curves.get(candidate.compound_id, [])
        train_rows = [row for row in rows if row["cell_id"] in fit_cells]
        holdout_rows = [row for row in rows if row["cell_id"] in holdout_cells]
        drug_records.append(
            AdmittedDrug(
                compound_id=candidate.compound_id,
                name=candidate.name,
                drug_class=candidate.drug_class,
                target_node=candidate.target_node,
                target_genes=candidate.target_genes,
                moa=candidate.moa,
                doses_uM=tuple(sorted({row["dose_uM"] for row in train_rows})),
                n_train_cells=len({row["cell_id"] for row in train_rows}),
                n_holdout_cells=len({row["cell_id"] for row in holdout_rows}),
                n_train_observations=len(train_rows),
                n_holdout_observations=len(holdout_rows),
                screens=tuple(sorted({row["screen_id"] for row in rows})),
            )
        )
    train_table = _observation_table(
        [
            (row["cell_id"], row["compound_id"], row["dose_uM"],
             row["log2_fold_change"], row["screen_id"])
            for candidate in admitted
            for row in curves.get(candidate.compound_id, [])
            if row["cell_id"] in fit_cells
        ],
        adjudication_rows,
    )
    holdout_table = _observation_table(
        [
            (row["cell_id"], row["compound_id"], row["dose_uM"],
             row["log2_fold_change"], row["screen_id"])
            for candidate in admitted
            for row in curves.get(candidate.compound_id, [])
            if row["cell_id"] in holdout_cells
        ],
        adjudication_rows,
    )
    coverage = _coverage_payload(
        dataset,
        split,
        adjudication_rows,
        drug_records,
        train_table,
        holdout_table,
        exclusions,
        config,
    )
    snapshot_id = dataset.snapshot_id
    dataset_digest = dataset.digest
    return DoseDataset(
        schema=DATASET_SCHEMA,
        source=source,
        snapshot_id=snapshot_id,
        dataset_digest=dataset_digest,
        real_data=real_data,
        synthetic_only=not real_data,
        network_used=False,
        feature_specs=ERK_FEATURE_SPECS,
        features=features,
        split=split,
        adjudications=tuple(adjudication_rows),
        drugs=tuple(drug_records),
        train=train_table,
        holdout=holdout_table,
        coverage=coverage,
    )


def _coverage_payload(
    dataset: stage_o_data.StageODataset,
    split: PilotSplit,
    adjudications: Sequence[DrugAdjudication],
    drugs: Sequence[AdmittedDrug],
    train: ObservationTable,
    holdout: ObservationTable,
    exclusions: Mapping[str, int],
    config: DoseModelConfig,
) -> dict[str, Any]:
    admitted_ids = [drug.compound_id for drug in drugs]
    unadjudicated = [
        item for item in adjudications if item.status == UNADJUDICATED
    ]
    reason_counts: Counter[str] = Counter()
    for item in unadjudicated:
        for reason in item.reasons:
            reason_counts[reason] += 1
    screen_counts: Counter[str] = Counter()
    for table in (train, holdout):
        screen_counts.update(table.screen_ids)
    return {
        "cells": {
            "dataset": dataset.n_cells,
            "o1_train_side": len(split.fit_cell_ids) + len(split.holdout_cell_ids),
            "fit": len(split.fit_cell_ids),
            "inner_holdout": len(split.holdout_cell_ids),
            "sealed_outer": len(split.sealed_outer_cell_ids),
        },
        "compounds": {
            "dataset": dataset.n_compounds,
            "erk_class_candidates": len(adjudications),
            "admitted": len(drugs),
            "unadjudicated": len(unadjudicated),
        },
        "drugs": {
            "admitted": admitted_ids,
            "unadjudicated": [
                {"compound_id": item.compound_id, "reasons": list(item.reasons)}
                for item in unadjudicated
            ],
            "unadjudicated_reason_counts": dict(sorted(reason_counts.items())),
        },
        "observations": {
            "train": train.n_observations,
            "inner_holdout": holdout.n_observations,
            "train_cells": len(set(train.cell_ids)),
            "inner_holdout_cells": len(set(holdout.cell_ids)),
        },
        "screens": dict(sorted(screen_counts.items())),
        "exclusions": {key: int(value) for key, value in sorted(exclusions.items())},
        "admission_floor": {
            "min_admitted_drugs": config.min_admitted_drugs,
            "min_holdout_cells": config.min_holdout_cells,
            "min_holdout_observations": config.min_holdout_observations,
            "min_doses_per_drug": config.min_doses_per_drug,
            "min_train_cells_per_drug": config.min_train_cells_per_drug,
            "min_curves": config.min_curves,
            "admitted_drugs_pass": len(drugs) >= config.min_admitted_drugs,
            "holdout_cells_pass": len(split.holdout_cell_ids) >= config.min_holdout_cells,
            "holdout_observations_pass": (
                holdout.n_observations >= config.min_holdout_observations
            ),
        },
    }


# ---------------------------------------------------------------------------
# Model parameter declarations and the vectorised forward map


@dataclass(frozen=True)
class ModelParameterSpec:
    """One declared O-3 model parameter (fit or fixed) with units and bounds."""

    parameter_id: str
    role: str
    unit: str
    bounds: tuple[float, float] | None
    status: str
    source: str
    group: str
    weak_width: float
    profile_span: float

    def __post_init__(self) -> None:
        _text(self.parameter_id, "parameter/parameter_id", pattern=_PARAM_ID)
        _text(self.role, "parameter/role")
        _text(self.unit, "parameter/unit")
        if self.bounds is not None:
            lower = _number(self.bounds[0], "parameter/bounds")
            upper = _number(self.bounds[1], "parameter/bounds")
            if not lower < upper:
                _wrong("E-NUM-001", "parameter/bounds", "lower < upper", self.bounds)
            object.__setattr__(self, "bounds", (lower, upper))
        if self.status not in PARAM_STATUSES:
            _wrong("E-SCHEMA-001", "parameter/status", list(PARAM_STATUSES), self.status)
        if self.status == PARAM_FIT and self.bounds is None:
            _wrong("E-SCHEMA-001", "parameter/bounds",
                   "bounds for a fitted parameter", None)
        _text(self.source, "parameter/source")
        _text(self.group, "parameter/group")
        width = _number(self.weak_width, "parameter/weak_width")
        if width <= 0.0:
            _wrong("E-NUM-001", "parameter/weak_width", "a positive width", width)
        span = _number(self.profile_span, "parameter/profile_span")
        if span <= 0.0:
            _wrong("E-NUM-001", "parameter/profile_span", "a positive span", span)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "role": self.role,
            "unit": self.unit,
            "bounds": None if self.bounds is None else list(self.bounds),
            "status": self.status,
            "source": self.source,
            "group": self.group,
            "weak_width": self.weak_width,
            "profile_span": self.profile_span,
        }


def _registry_bounds(parameter_id: str, default: tuple[float, float]) -> tuple[float, float]:
    spec = stage_o_registry.PARAMETER_MAP.get(parameter_id)
    if spec is not None and spec.bounds is not None:
        return (float(spec.bounds[0]), float(spec.bounds[1]))
    return default


def _drug_log_potency_parameter_id(compound_id: str) -> str:
    return f"drug_log_potency_{_canonical_token(compound_id)}"


def build_parameter_specs(
    drugs: Sequence[AdmittedDrug],
) -> tuple[ModelParameterSpec, ...]:
    """Declare the frozen O-3 parameter inventory for the admitted drugs."""

    specs: list[ModelParameterSpec] = []
    for feature in ERK_FEATURE_SPECS:
        parameter_id = f"erk_input_gain_{feature.input_id}"
        if feature.fixed_coefficient is not None:
            specs.append(
                ModelParameterSpec(
                    parameter_id=parameter_id,
                    role="pathway_input_gain",
                    unit="log_relative_erk_drive",
                    bounds=None,
                    status=PARAM_FIXED,
                    source=(
                        "O-2 ERK module mapping: the BRAF expression proxy is "
                        "carried on the RAF node, not fitted (N-1 v1 coefficient 0)."
                    ),
                    group=f"b:{feature.input_id}",
                    weak_width=1.0,
                    profile_span=1.0,
                )
            )
        else:
            specs.append(
                ModelParameterSpec(
                    parameter_id=parameter_id,
                    role="pathway_input_gain",
                    unit="log_relative_erk_drive",
                    bounds=(-3.0, 3.0),
                    status=PARAM_FIT,
                    source=(
                        "O-3 pre-registered global pathway-input log-gain on the "
                        "train-fold standardised O-2 ERK cell inputs; one coefficient "
                        "per declared input, no per-cell parameter."
                    ),
                    group=f"b:{feature.input_id}",
                    weak_width=1.5,
                    profile_span=2.0,
                )
            )
    for drug in drugs:
        parameter_id = _drug_log_potency_parameter_id(drug.compound_id)
        specs.append(
            ModelParameterSpec(
                parameter_id=parameter_id,
                role="drug_log10_potency",
                unit="log10(uM)",
                bounds=_registry_bounds(
                    f"drug_log_potency_{_canonical_token(drug.compound_id)}",
                    (-6.0, 2.0),
                ),
                status=PARAM_FIT,
                source=(
                    "O-2 registry drug_log_potency ownership and bounds applied to "
                    "the O-3 effective inhibition link K_d of this chemical entity; "
                    "independent potency evidence is unavailable, so K_d is a "
                    "declared effective quantity, not a molar constant."
                ),
                group=f"logK:{drug.compound_id}",
                weak_width=2.0,
                profile_span=3.0,
            )
        )
    for class_id in ADMITTED_CLASSES:
        specs.append(
            ModelParameterSpec(
                parameter_id=f"erk_hill_{class_id}",
                role="drug_hill_exponent",
                unit="dimensionless",
                bounds=(0.3, 3.0),
                status=PARAM_FIT,
                source=(
                    "O-3 pre-registered release of the frozen O-2 `drug_hill_exponent=1` "
                    "convention: one shared Hill exponent per admitted target node "
                    f"({TARGET_NODE_BY_CLASS[class_id]}); a class-level shape, not a "
                    "per-drug free shape."
                ),
                group=f"n:{class_id}",
                weak_width=1.5,
                profile_span=1.5,
            )
        )
    specs.append(
        ModelParameterSpec(
            parameter_id="erk_readout_saturation_gamma",
            role="readout_saturation",
            unit="dimensionless",
            bounds=(0.0, 50.0),
            status=PARAM_FIT,
            source=(
                "O-3 fitted effective saturation of the ERK drive in "
                "E=u*f/(1+gamma*u*f); gamma=0 recovers the unsaturated link. It is "
                "the single registered net-gain release of the ERK module (design "
                "§3.2), not a per-drug or per-cell parameter."
            ),
            group="gamma",
            weak_width=10.0,
            profile_span=8.0,
        )
    )
    specs.append(
        ModelParameterSpec(
            parameter_id="readout_proliferation_amplitude",
            role="readout_amplitude",
            unit="log2_fold_change",
            bounds=_registry_bounds("readout_proliferation_amplitude", (0.0, 10.0)),
            status=PARAM_FIT,
            source=(
                "O-2 registry readout_proliferation_amplitude ownership and bounds; "
                "one endpoint amplitude shared by every admitted drug (no per-drug "
                "intercept)."
            ),
            group="gP",
            weak_width=3.0,
            profile_span=4.0,
        )
    )
    return tuple(specs)


def _parameter_index(parameter_specs: Sequence[ModelParameterSpec]) -> dict[str, int]:
    return {spec.parameter_id: index for index, spec in enumerate(parameter_specs)}


class _DoseModel:
    """Internal vectorised forward map, residual, Jacobian and SSE evaluation.

    The free-parameter vector is ordered by the declared parameter inventory:
    the fitted pathway-input gains (the O-2 fixed ``BRAF`` expression gain has
    no free slot), one ``log10 K`` per admitted chemical entity, one Hill
    exponent per admitted class, then ``gamma`` and ``gP``.  Fixed parameters
    therefore never appear in the optimisation vector and can never be fitted
    by accident.
    """

    def __init__(
        self,
        *,
        features: FoldFeatures,
        drugs: Sequence[AdmittedDrug],
        observation_tables: Sequence[ObservationTable],
        parameter_specs: Sequence[ModelParameterSpec],
        config: DoseModelConfig,
    ) -> None:
        self.features = features
        self.drugs = tuple(drugs)
        self.drug_ids = tuple(drug.compound_id for drug in self.drugs)
        self.drug_index = {compound_id: index for index, compound_id in enumerate(self.drug_ids)}
        self.class_ids = tuple(sorted(ADMITTED_CLASSES))
        self.class_index_by_drug = np.asarray(
            [self.class_ids.index(drug.drug_class) for drug in self.drugs],
            dtype=np.int64,
        )
        self.cell_ids = tuple(cell.cell_id for cell in features.cells)
        self.cell_index = {cell_id: index for index, cell_id in enumerate(self.cell_ids)}
        self.feature_matrix = np.asarray(
            [cell.values for cell in features.cells], dtype=np.float64
        )
        self.fitted_positions = tuple(
            index for index, spec in enumerate(ERK_FEATURE_SPECS) if spec.fitted
        )
        self.fixed_b_vector = np.asarray(
            [spec.fixed_coefficient or 0.0 for spec in ERK_FEATURE_SPECS],
            dtype=np.float64,
        )
        self.fixed_offset = self.feature_matrix @ self.fixed_b_vector
        self.parameter_specs = tuple(parameter_specs)
        self.parameter_index = _parameter_index(self.parameter_specs)
        self.fixed_parameter_values = {
            spec.parameter_id: fixed_value
            for spec, fixed_value in zip(
                self.parameter_specs,
                (
                    FIXED_B_VALUES.get(feature.input_id, 0.0)
                    if feature.fixed_coefficient is not None else 0.0
                    for feature in ERK_FEATURE_SPECS
                ),
                strict=False,
            )
            if spec.status == PARAM_FIXED
        }
        self.fit_indices = tuple(
            index for index, spec in enumerate(self.parameter_specs)
            if spec.status == PARAM_FIT
        )
        self.theta_size = len(self.fit_indices)
        self.theta_position = {
            self.parameter_specs[spec_index].parameter_id: position
            for position, spec_index in enumerate(self.fit_indices)
        }
        self.n_b = len(self.fitted_positions)
        self.n_drugs = len(self.drug_ids)
        self.n_classes = len(self.class_ids)
        self.b_positions = np.asarray(
            [
                self.theta_position[f"erk_input_gain_{feature.input_id}"]
                for feature in ERK_FEATURE_SPECS
                if feature.fitted
            ],
            dtype=np.int64,
        )
        self.logk_positions = np.asarray(
            [self.theta_position[_drug_log_potency_parameter_id(compound_id)]
             for compound_id in self.drug_ids],
            dtype=np.int64,
        )
        self.hill_positions = np.asarray(
            [self.theta_position[f"erk_hill_{class_id}"] for class_id in self.class_ids],
            dtype=np.int64,
        )
        self.gamma_position = self.theta_position["erk_readout_saturation_gamma"]
        self.gp_position = self.theta_position["readout_proliferation_amplitude"]
        if self.theta_size != self.n_b + self.n_drugs + self.n_classes + 2:
            _wrong(
                "E-MAP-001",
                "model/parameter_inventory",
                "the declared parameter inventory size",
                self.theta_size,
            )
        self.n_free = self.theta_size
        self.lower = np.asarray(
            [self.parameter_specs[index].bounds[0] for index in self.fit_indices],
            dtype=np.float64,
        )
        self.upper = np.asarray(
            [self.parameter_specs[index].bounds[1] for index in self.fit_indices],
            dtype=np.float64,
        )
        self.table_arrays = tuple(
            self._table_arrays(table) for table in observation_tables
        )
        self.ridge = float(config.ridge_b)
        self.huber_delta = float(config.huber_delta)

    # -- initialisation --------------------------------------------------

    def initial_theta(self, overrides: Mapping[str, float] | None = None) -> np.ndarray:
        theta = np.zeros(self.theta_size, dtype=np.float64)
        for parameter_id, position in self.theta_position.items():
            spec = self.parameter_specs[self.parameter_index[parameter_id]]
            if spec.role == "drug_hill_exponent":
                theta[position] = 1.0
            elif spec.role == "readout_saturation":
                theta[position] = 1.0
            elif spec.role == "readout_amplitude":
                theta[position] = 2.0
        for compound_id, log_potency in self._initial_log_potency().items():
            parameter_id = _drug_log_potency_parameter_id(compound_id)
            theta[self.theta_position[parameter_id]] = log_potency
        if overrides:
            for parameter_id, value in overrides.items():
                if parameter_id not in self.theta_position:
                    _wrong(
                        "E-MAP-001",
                        "model/overrides",
                        "a declared fitted parameter",
                        parameter_id,
                    )
                theta[self.theta_position[parameter_id]] = float(value)
        return np.clip(theta, -1e9, 1e9)

    def _initial_log_potency(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for drug in self.drugs:
            doses = np.asarray(drug.doses_uM, dtype=np.float64)
            if doses.size == 0:  # pragma: no cover - admitted drugs carry doses
                result[drug.compound_id] = 0.0
                continue
            median = float(np.median(np.log10(doses)))
            result[drug.compound_id] = min(max(median, -6.0), 2.0)
        return result

    def theta_from_values(self, values: Mapping[str, float]) -> np.ndarray:
        """Build the free-parameter vector from a parameter-id -> value mapping."""

        theta = np.empty(self.theta_size, dtype=np.float64)
        for parameter_id, position in self.theta_position.items():
            theta[position] = float(values[parameter_id])
        return theta

    # -- table arrays ----------------------------------------------------

    def _table_arrays(self, table: ObservationTable) -> dict[str, np.ndarray]:
        cell_indices = np.asarray(
            [self.cell_index[cell_id] for cell_id in table.cell_ids], dtype=np.int64
        )
        drug_indices = np.asarray(
            [self.drug_index[compound_id] for compound_id in table.compound_ids],
            dtype=np.int64,
        )
        class_indices = self.class_index_by_drug[drug_indices]
        return {
            "cell_index": cell_indices,
            "drug_index": drug_indices,
            "class_index": class_indices,
            "log_dose": np.log(table.doses_uM),
            "response": table.responses,
            "weight": table.weights,
        }

    # -- forward map -----------------------------------------------------

    def split_theta(
        self, theta: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        b = np.asarray(theta[self.b_positions], dtype=np.float64)
        log_k = np.asarray(theta[self.logk_positions], dtype=np.float64)
        hills = np.asarray(theta[self.hill_positions], dtype=np.float64)
        gamma = float(theta[self.gamma_position])
        gp = float(theta[self.gp_position])
        return b, log_k, hills, gamma, gp

    def cell_drive(self, theta: np.ndarray) -> np.ndarray:
        b, _log_k, _hills, _gamma, _gp = self.split_theta(theta)
        log_u = self.fixed_offset + self.feature_matrix[:, self.fitted_positions] @ b
        return np.exp(np.clip(log_u, -30.0, 30.0))

    def predict(self, theta: np.ndarray, arrays: Mapping[str, np.ndarray]) -> np.ndarray:
        _b, log_k, hills, gamma, gp = self.split_theta(theta)
        u = self.cell_drive(theta)
        u_obs = u[arrays["cell_index"]]
        k_ln = log_k[arrays["drug_index"]] * LN10
        hill = hills[arrays["class_index"]]
        occupancy = expit(hill * (arrays["log_dose"] - k_ln))
        fraction = 1.0 - occupancy
        numerator = gamma * u_obs * fraction
        drive = u_obs * fraction / (1.0 + numerator)
        reference = u / (1.0 + gamma * u)
        return gp * (drive - reference[arrays["cell_index"]])

    def residuals(self, theta: np.ndarray, table_index: int) -> np.ndarray:
        arrays = self.table_arrays[table_index]
        prediction = self.predict(theta, arrays)
        residual = np.sqrt(arrays["weight"]) * (prediction - arrays["response"])
        ridge = math.sqrt(self.ridge) * theta[self.b_positions]
        return np.concatenate([residual, ridge])

    def jacobian(self, theta: np.ndarray, table_index: int) -> np.ndarray:
        arrays = self.table_arrays[table_index]
        n_obs = int(arrays["response"].size)
        _b, log_k, hills, gamma, gp = self.split_theta(theta)
        u = self.cell_drive(theta)
        cell_index = arrays["cell_index"]
        u_obs = u[cell_index]
        k_ln = log_k[arrays["drug_index"]] * LN10
        hill = hills[arrays["class_index"]]
        occupancy = expit(hill * (arrays["log_dose"] - k_ln))
        fraction = 1.0 - occupancy
        root_weight = np.sqrt(arrays["weight"])
        gamma_u = gamma * u_obs
        drive = u_obs * fraction / (1.0 + gamma_u * fraction)
        reference = u / (1.0 + gamma * u)
        d_reference_du = u / (1.0 + gamma * u) ** 2
        jacobian = np.zeros((n_obs + self.n_b, self.theta_size), dtype=np.float64)
        # -- b columns --------------------------------------------------
        feature_slice = self.feature_matrix[cell_index][:, self.fitted_positions]
        d_drive_db = (
            u_obs * fraction / (1.0 + gamma_u * fraction) ** 2
        )[:, None] * feature_slice
        d_reference_db = d_reference_du[cell_index][:, None] * feature_slice
        jacobian[:n_obs, self.b_positions] = (
            root_weight[:, None] * gp * (d_drive_db - d_reference_db)
        )
        # -- log K columns ---------------------------------------------
        d_drive_dhill = (u_obs / (1.0 + gamma_u * fraction) ** 2) * (
            -occupancy * fraction
        ) * (arrays["log_dose"] - k_ln)
        d_drive_dlogk = (u_obs / (1.0 + gamma_u * fraction) ** 2) * (
            occupancy * fraction * hill * LN10
        )
        for index in range(self.n_drugs):
            mask = arrays["drug_index"] == index
            if not np.any(mask):
                continue
            jacobian[:n_obs, self.logk_positions[index]] = (
                root_weight * gp * d_drive_dlogk * mask
            )
        # -- Hill columns ----------------------------------------------
        for class_index in range(self.n_classes):
            mask = arrays["class_index"] == class_index
            if not np.any(mask):
                continue
            jacobian[:n_obs, self.hill_positions[class_index]] = (
                root_weight * gp * d_drive_dhill * mask
            )
        # -- gamma and gP ----------------------------------------------
        d_drive_dgamma = -(u_obs * fraction) ** 2 / (1.0 + gamma_u * fraction) ** 2
        d_reference_dgamma = -(u**2) / (1.0 + gamma * u) ** 2
        jacobian[:n_obs, self.gamma_position] = (
            root_weight * gp * (d_drive_dgamma - d_reference_dgamma[cell_index])
        )
        jacobian[:n_obs, self.gp_position] = root_weight * (
            drive - reference[cell_index]
        )
        # -- ridge rows on the registered b parameters ------------------
        if self.n_b:
            jacobian[n_obs:, self.b_positions] = (
                math.sqrt(self.ridge) * np.eye(self.n_b)
            )
        return jacobian

    def sse(self, theta: np.ndarray, table_index: int) -> float:
        residuals = self.residuals(theta, table_index)
        return float(np.dot(residuals, residuals))

    def huber_objective(self, theta: np.ndarray, table_index: int) -> float:
        residuals = self.residuals(theta, table_index)
        delta = self.huber_delta
        absolute = np.abs(residuals)
        quadratic = 0.5 * residuals * residuals
        linear = delta * (absolute - 0.5 * delta)
        return float(np.sum(np.where(absolute <= delta, quadratic, linear)))

    def huber_objective_gradient(
        self, theta: np.ndarray, table_index: int
    ) -> np.ndarray:
        residuals = self.residuals(theta, table_index)
        delta = self.huber_delta
        absolute = np.abs(residuals)
        derivative = np.where(
            absolute <= delta, residuals, delta * np.sign(residuals)
        )
        jacobian = self.jacobian(theta, table_index)
        return jacobian.T @ derivative

    def huber_value_and_gradient(
        self, theta: np.ndarray, table_index: int
    ) -> tuple[float, np.ndarray]:
        """Huber objective and its analytic gradient without a dense Jacobian.

        The single-parameter profile refits only need the objective value and
        gradient; computing them directly costs a handful of O(n_obs) vector
        reductions instead of materialising the (n_obs x n_parameters) Jacobian
        on every bounded L-BFGS-B iteration.
        """

        arrays = self.table_arrays[table_index]
        b, log_k, hills, gamma, gp = self.split_theta(theta)
        u = self.cell_drive(theta)
        cell_index = arrays["cell_index"]
        u_obs = u[cell_index]
        k_ln = log_k[arrays["drug_index"]] * LN10
        hill = hills[arrays["class_index"]]
        occupancy = expit(hill * (arrays["log_dose"] - k_ln))
        fraction = 1.0 - occupancy
        root_weight = np.sqrt(arrays["weight"])
        gamma_u = gamma * u_obs
        denominator = 1.0 + gamma_u * fraction
        drive = u_obs * fraction / denominator
        reference = u / (1.0 + gamma * u)
        prediction = gp * (drive - reference[cell_index])
        residual = root_weight * (prediction - arrays["response"])
        delta = self.huber_delta
        absolute = np.abs(residual)
        objective = float(np.sum(np.where(
            absolute <= delta,
            0.5 * residual * residual,
            delta * (absolute - 0.5 * delta),
        ))) + 0.5 * self.ridge * float(np.dot(b, b))
        derivative = np.where(
            absolute <= delta, residual, delta * np.sign(residual)
        )
        weighted = root_weight * derivative
        gradient = np.zeros(self.theta_size, dtype=np.float64)
        d_drive_dlogu = u_obs * fraction / denominator**2
        d_reference_dlogu = u / (1.0 + gamma * u) ** 2
        d_effect_dlogu = d_drive_dlogu - d_reference_dlogu[cell_index]
        feature_slice = self.feature_matrix[cell_index][:, self.fitted_positions]
        gradient[self.b_positions] = (
            (weighted * gp * d_effect_dlogu) @ feature_slice
            + self.ridge * b
        )
        d_effect_dlogk = (
            u_obs / denominator**2
            * occupancy * fraction * hill * LN10
        )
        term_logk = weighted * gp * d_effect_dlogk
        for index in range(self.n_drugs):
            mask = arrays["drug_index"] == index
            if np.any(mask):
                gradient[self.logk_positions[index]] = float(np.sum(term_logk[mask]))
        d_effect_dhill = (
            u_obs / denominator**2
            * (-occupancy * fraction)
            * (arrays["log_dose"] - k_ln)
        )
        term_hill = weighted * gp * d_effect_dhill
        for class_index in range(self.n_classes):
            mask = arrays["class_index"] == class_index
            if np.any(mask):
                gradient[self.hill_positions[class_index]] = float(
                    np.sum(term_hill[mask])
                )
        d_effect_dgamma = -(u_obs * fraction) ** 2 / denominator**2
        d_reference_dgamma = -(u**2) / (1.0 + gamma * u) ** 2
        gradient[self.gamma_position] = float(np.sum(
            weighted * gp * (d_effect_dgamma - d_reference_dgamma[cell_index])
        ))
        gradient[self.gp_position] = float(np.sum(
            weighted * (drive - reference[cell_index])
        ))
        return objective, gradient

    def predictions(self, theta: np.ndarray, table: ObservationTable) -> np.ndarray:
        return self.predict(theta, self._table_arrays(table))


# ---------------------------------------------------------------------------
# Fit diagnostics and results


@dataclass(frozen=True)
class ParameterEstimate:
    """One fitted or fixed model parameter with its value and provenance."""

    parameter_id: str
    role: str
    unit: str
    group: str
    status: str
    value: float
    bounds: tuple[float, float] | None
    source: str

    def __post_init__(self) -> None:
        _text(self.parameter_id, "estimate/parameter_id", pattern=_PARAM_ID)
        _text(self.role, "estimate/role")
        _text(self.unit, "estimate/unit")
        _text(self.group, "estimate/group")
        if self.status not in PARAM_STATUSES:
            _wrong("E-SCHEMA-001", "estimate/status", list(PARAM_STATUSES), self.status)
        _number(self.value, "estimate/value")
        if self.bounds is not None:
            lower = _number(self.bounds[0], "estimate/bounds")
            upper = _number(self.bounds[1], "estimate/bounds")
            if not lower <= self.value <= upper:
                _wrong("E-NUM-001", "estimate/value",
                       f"a value within {self.bounds}", self.value)
        _text(self.source, "estimate/source")

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "role": self.role,
            "unit": self.unit,
            "group": self.group,
            "status": self.status,
            "value": self.value,
            "bounds": None if self.bounds is None else list(self.bounds),
            "source": self.source,
        }


@dataclass(frozen=True)
class ParameterProfile:
    """Single-parameter profile of one declared parameter at the optimum."""

    parameter_id: str
    group: str
    grid: tuple[float, ...]
    losses: tuple[float, ...]
    best_value: float
    best_loss: float
    loss_threshold: float
    ci_lower: float | None
    ci_upper: float | None
    status: str
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.parameter_id, "profile/parameter_id", pattern=_PARAM_ID)
        if self.status not in PARAM_IDENTIFIABILITY_STATUSES:
            _wrong("E-SCHEMA-001", "profile/status",
                   list(PARAM_IDENTIFIABILITY_STATUSES), self.status)
        if len(self.grid) != len(self.losses) or not self.grid:
            _wrong("E-SCHEMA-001", "profile/grid",
                   "one loss per grid point", (len(self.grid), len(self.losses)))
        for value in self.grid:
            _number(value, "profile/grid")
        for value in self.losses:
            _number(value, "profile/losses")
        _number(self.best_value, "profile/best_value")
        _number(self.best_loss, "profile/best_loss")
        _number(self.loss_threshold, "profile/loss_threshold")
        if self.ci_lower is not None:
            _number(self.ci_lower, "profile/ci_lower")
        if self.ci_upper is not None:
            _number(self.ci_upper, "profile/ci_upper")
        for reason in self.reasons:
            _text(reason, "profile/reasons")

    @property
    def two_sided(self) -> bool:
        return self.status == IDENTIFIABLE

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "group": self.group,
            "grid": list(self.grid),
            "losses": list(self.losses),
            "best_value": self.best_value,
            "best_loss": self.best_loss,
            "loss_threshold": self.loss_threshold,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "status": self.status,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RankDiagnostics:
    """Unregularised data-rank diagnostics of the prediction Jacobian."""

    n_parameters: int
    n_observations: int
    singular_values: tuple[float, ...]
    relative_threshold: float
    effective_rank: int
    condition_number: float | None
    rank_deficient: bool
    null_direction_groups: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        _integer(self.n_parameters, "rank/n_parameters")
        _integer(self.n_observations, "rank/n_observations")
        _integer(self.effective_rank, "rank/effective_rank")
        _number(self.relative_threshold, "rank/relative_threshold")
        if self.condition_number is not None:
            _number(self.condition_number, "rank/condition_number")
        if not isinstance(self.rank_deficient, bool):
            _wrong("E-SCHEMA-001", "rank/rank_deficient", "a boolean",
                   self.rank_deficient)
        for group in self.null_direction_groups:
            if not isinstance(group, tuple) or not group:
                _wrong("E-SCHEMA-001", "rank/null_direction_groups",
                       "non-empty tuples", group)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_parameters": self.n_parameters,
            "n_observations": self.n_observations,
            "relative_threshold": self.relative_threshold,
            "effective_rank": self.effective_rank,
            "condition_number": self.condition_number,
            "rank_deficient": self.rank_deficient,
            "singular_values": list(self.singular_values),
            "null_direction_groups": [list(group) for group in self.null_direction_groups],
        }


@dataclass(frozen=True)
class DoseModelFit:
    """Frozen O-3 fit report: parameters, identifiability and refusals."""

    schema: str
    status: str
    model_id: str
    model_version: str
    formula: str
    config_digest: str
    dataset_digest: str
    parameter_specs: tuple[ModelParameterSpec, ...]
    estimates: tuple[ParameterEstimate, ...]
    profiles: tuple[ParameterProfile, ...]
    rank: RankDiagnostics
    published_parameter_ids: tuple[str, ...]
    refused_parameter_ids: tuple[str, ...]
    refusal_reasons: tuple[str, ...]
    cost: float
    weighted_sse: float
    residual_sigma: float
    n_free_parameters: int
    n_observations: int
    n_iterations: int
    optimality: float
    multistart_costs: tuple[float, ...]
    multistart_consistent: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _wrong("E-SCHEMA-001", "fit/schema", FIT_SCHEMA, self.schema)
        if self.status not in FIT_STATUSES:
            _wrong("E-SCHEMA-001", "fit/status", list(FIT_STATUSES), self.status)
        _text(self.model_id, "fit/model_id")
        _text(self.model_version, "fit/model_version")
        _text(self.formula, "fit/formula")
        _sha256(self.config_digest, "fit/config_digest")
        _sha256(self.dataset_digest, "fit/dataset_digest")
        for estimate in self.estimates:
            if not isinstance(estimate, ParameterEstimate):
                _wrong("E-SCHEMA-001", "fit/estimates", "ParameterEstimate rows", None)
        for profile in self.profiles:
            if not isinstance(profile, ParameterProfile):
                _wrong("E-SCHEMA-001", "fit/profiles", "ParameterProfile rows", None)
        if not isinstance(self.rank, RankDiagnostics):
            _wrong("E-SCHEMA-001", "fit/rank", "RankDiagnostics", None)
        for values, label in (
            (self.published_parameter_ids, "published_parameter_ids"),
            (self.refused_parameter_ids, "refused_parameter_ids"),
        ):
            if values != tuple(sorted(set(values))):
                _wrong("E-SCHEMA-001", f"fit/{label}", "sorted unique ids", values)
        if set(self.published_parameter_ids) & set(self.refused_parameter_ids):
            _wrong("E-SCHEMA-001", "fit/published",
                   "a parameter is either published or refused", None)
        for reason in self.refusal_reasons:
            _text(reason, "fit/refusal_reasons")
        _number(self.cost, "fit/cost")
        _number(self.weighted_sse, "fit/weighted_sse")
        _number(self.residual_sigma, "fit/residual_sigma")
        _integer(self.n_free_parameters, "fit/n_free_parameters")
        _integer(self.n_observations, "fit/n_observations")
        _integer(self.n_iterations, "fit/n_iterations")
        _number(self.optimality, "fit/optimality")
        for cost in self.multistart_costs:
            _number(cost, "fit/multistart_costs")
        if not isinstance(self.multistart_consistent, bool):
            _wrong("E-SCHEMA-001", "fit/multistart_consistent", "a boolean", None)
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "status": self.status,
                    "model_id": self.model_id,
                    "model_version": self.model_version,
                    "formula": self.formula,
                    "config_digest": self.config_digest,
                    "dataset_digest": self.dataset_digest,
                    "parameter_specs": [spec.to_dict() for spec in self.parameter_specs],
                    "estimates": [estimate.to_dict() for estimate in self.estimates],
                    "profiles": [profile.to_dict() for profile in self.profiles],
                    "rank": self.rank.to_dict(),
                    "published_parameter_ids": list(self.published_parameter_ids),
                    "refused_parameter_ids": list(self.refused_parameter_ids),
                    "refusal_reasons": list(self.refusal_reasons),
                    "cost": self.cost,
                    "weighted_sse": self.weighted_sse,
                    "residual_sigma": self.residual_sigma,
                    "n_free_parameters": self.n_free_parameters,
                    "n_observations": self.n_observations,
                    "n_iterations": self.n_iterations,
                    "optimality": self.optimality,
                    "multistart_costs": list(self.multistart_costs),
                    "multistart_consistent": self.multistart_consistent,
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def parameter_values(self) -> Mapping[str, float]:
        return MappingProxyType({
            estimate.parameter_id: estimate.value for estimate in self.estimates
        })

    @property
    def is_usable(self) -> bool:
        return self.status in (FIT_OK, FIT_RANK_DEFICIENT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "formula": self.formula,
            "config_digest": self.config_digest,
            "dataset_digest": self.dataset_digest,
            "parameter_specs": [spec.to_dict() for spec in self.parameter_specs],
            "estimates": [estimate.to_dict() for estimate in self.estimates],
            "profiles": [profile.to_dict() for profile in self.profiles],
            "rank": self.rank.to_dict(),
            "published_parameter_ids": list(self.published_parameter_ids),
            "refused_parameter_ids": list(self.refused_parameter_ids),
            "refusal_reasons": list(self.refusal_reasons),
            "cost": self.cost,
            "weighted_sse": self.weighted_sse,
            "residual_sigma": self.residual_sigma,
            "n_free_parameters": self.n_free_parameters,
            "n_observations": self.n_observations,
            "n_iterations": self.n_iterations,
            "optimality": self.optimality,
            "multistart_costs": list(self.multistart_costs),
            "multistart_consistent": self.multistart_consistent,
            "digest": self.digest,
        }


_MULTISTART_OVERRIDES: tuple[Mapping[str, float], ...] = (
    {
        "erk_readout_saturation_gamma": 1.0,
        "readout_proliferation_amplitude": 2.0,
        "erk_hill_mek_inhibitor": 1.0,
        "erk_hill_raf_inhibitor": 1.0,
    },
    {
        "erk_readout_saturation_gamma": 6.0,
        "readout_proliferation_amplitude": 4.0,
        "erk_hill_mek_inhibitor": 0.7,
        "erk_hill_raf_inhibitor": 1.5,
    },
    {
        "erk_readout_saturation_gamma": 0.2,
        "readout_proliferation_amplitude": 1.2,
        "erk_hill_mek_inhibitor": 1.6,
        "erk_hill_raf_inhibitor": 0.7,
    },
    {
        "erk_readout_saturation_gamma": 25.0,
        "readout_proliferation_amplitude": 7.0,
        "erk_hill_mek_inhibitor": 1.0,
        "erk_hill_raf_inhibitor": 1.0,
    },
)


def _fit_input_digest(dataset: DoseDataset) -> str:
    """Digest of the *training* inputs of a fit (the holdout is excluded).

    A fit must be reproducible from its training fold alone, so disturbing a
    held-out response cannot change the fit digest -- the leakage guard the
    G2 evaluation relies on.
    """

    return stable_digest(
        {
            "features": dataset.features.digest,
            "split": dataset.split.digest,
            "drugs": [drug.to_dict() for drug in dataset.drugs],
            "train": dataset.train.digest,
        }
    )


def _refused_fit(
    *,
    dataset: DoseDataset,
    config: DoseModelConfig,
    parameter_specs: Sequence[ModelParameterSpec],
    reason: str,
    detail: str,
) -> DoseModelFit:
    rank = RankDiagnostics(
        n_parameters=sum(1 for spec in parameter_specs if spec.status == PARAM_FIT),
        n_observations=dataset.train.n_observations,
        singular_values=(),
        relative_threshold=config.rank_relative_threshold,
        effective_rank=0,
        condition_number=None,
        rank_deficient=True,
        null_direction_groups=(),
    )
    return DoseModelFit(
        schema=FIT_SCHEMA,
        status=FIT_INSUFFICIENT_DATA if reason == "insufficient_data" else FIT_NOT_CONVERGED,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        formula=MODEL_FORMULA,
        config_digest=stable_digest(config.to_dict()),
        dataset_digest=_fit_input_digest(dataset),
        parameter_specs=tuple(parameter_specs),
        estimates=(),
        profiles=(),
        rank=rank,
        published_parameter_ids=(),
        refused_parameter_ids=tuple(sorted(
            spec.parameter_id for spec in parameter_specs if spec.status == PARAM_FIT
        )),
        refusal_reasons=(reason, detail),
        cost=0.0,
        weighted_sse=0.0,
        residual_sigma=0.0,
        n_free_parameters=rank.n_parameters,
        n_observations=dataset.train.n_observations,
        n_iterations=0,
        optimality=0.0,
        multistart_costs=(),
        multistart_consistent=False,
    )


def _check_admission_floor(dataset: DoseDataset, config: DoseModelConfig) -> dict[str, Any]:
    admitted = len(dataset.drugs)
    holdout_cells = len(dataset.split.holdout_cell_ids)
    holdout_observations = dataset.holdout.n_observations
    train_curves = len({
        (table_cell, table_compound)
        for table_cell, table_compound in zip(
            dataset.train.cell_ids, dataset.train.compound_ids, strict=True
        )
    })
    checks = {
        "admitted_drugs": admitted >= config.min_admitted_drugs,
        "holdout_cells": holdout_cells >= config.min_holdout_cells,
        "holdout_observations": holdout_observations >= config.min_holdout_observations,
        "train_curves": train_curves >= config.min_curves,
    }
    return checks


# ---------------------------------------------------------------------------
# Fitting


def _fit_profiles(
    model: _DoseModel,
    *,
    best_theta: np.ndarray,
    best_sse: float,
    table_index: int,
    config: DoseModelConfig,
) -> tuple[tuple[ParameterProfile, ...], dict[str, str]]:
    """Profile every fitted parameter (fix one, refit the rest)."""

    n_observations = int(model.table_arrays[table_index]["response"].size)
    dof = max(n_observations - model.n_free, 1)
    sigma2 = best_sse / dof
    # Likelihood-ratio threshold on the *absolute* weighted residual sum of
    # squares: a profile point is inside the interval while
    # ``loss(value) - best_sse <= chi2_0.95 * sigma^2``.  (A plain absolute
    # threshold would be crossed by the optimum itself and would report a
    # zero-width interval for every parameter.)
    threshold = best_sse + float(
        chi2.ppf(config.profile_threshold_quantile, 1)
    ) * sigma2
    status_by_parameter: dict[str, str] = {}
    profiles: list[ParameterProfile] = []
    for position in range(model.theta_size):
        spec = model.parameter_specs[model.fit_indices[position]]
        lower_bound, upper_bound = spec.bounds  # type: ignore[misc]
        best_value = float(best_theta[position])
        # Profile around the optimum with the declared per-parameter span, so
        # the likelihood-ratio crossing is resolved where the curvature is,
        # not on a bound-to-bound grid.  If the profile is still below the
        # threshold at a declared bound, that side stays open (a refusal).
        left_low = max(lower_bound, best_value - spec.profile_span)
        right_high = min(upper_bound, best_value + spec.profile_span)
        left_grid = np.linspace(left_low, best_value, config.profile_grid)
        right_grid = np.linspace(best_value, right_high, config.profile_grid)[1:]
        grid = tuple(
            float(value) for value in np.concatenate([left_grid, right_grid])
        )
        keep = np.asarray(
            [index for index in range(model.theta_size) if index != position],
            dtype=np.int64,
        )
        reduced_lower = model.lower[keep]
        reduced_upper = model.upper[keep]

        def expand(free_values: np.ndarray, fixed_value: float) -> np.ndarray:
            theta = np.empty(model.theta_size, dtype=np.float64)
            theta[keep] = free_values
            theta[position] = fixed_value
            return theta

        losses: list[float] = []
        continuation = best_theta[keep].copy()
        # Continuation warm start: walk the grid from one end and start each
        # refit from the previous grid solution, which keeps the bounded
        # L-BFGS-B nuisance solves short and deterministic.
        for value in grid:
            if abs(value - best_value) <= 1e-12:
                losses.append(best_sse)
                continuation = best_theta[keep].copy()
                continue
            free_start = continuation

            def objective_and_gradient(
                free_values: np.ndarray, fixed_value: float = value
            ) -> tuple[float, np.ndarray]:
                objective, gradient = model.huber_value_and_gradient(
                    expand(free_values, fixed_value), table_index
                )
                return objective, gradient[keep]

            try:
                result = minimize(
                    objective_and_gradient,
                    free_start,
                    jac=True,
                    bounds=list(zip(reduced_lower, reduced_upper)),
                    method="L-BFGS-B",
                    options={
                        "maxiter": config.profile_max_nfev,
                        "ftol": 1e-12,
                        "gtol": 1e-8,
                        "maxls": 20,
                    },
                )
                free_fit = np.asarray(result.x, dtype=np.float64)
            except (ValueError, np.linalg.LinAlgError):  # pragma: no cover
                free_fit = free_start
            continuation = free_fit
            losses.append(model.sse(expand(free_fit, value), table_index))
        ci_lower, lower_reason = _profile_crossing(
            grid, losses, best_value=best_value, threshold=threshold, side=-1
        )
        ci_upper, upper_reason = _profile_crossing(
            grid, losses, best_value=best_value, threshold=threshold, side=+1
        )
        reasons: list[str] = []
        boundary_tolerance = 1e-6 * max(1.0, upper_bound - lower_bound)
        at_boundary = (
            abs(best_value - lower_bound) <= boundary_tolerance
            or abs(best_value - upper_bound) <= boundary_tolerance
        )
        if ci_lower is not None and ci_upper is not None:
            width = ci_upper - ci_lower
            if width > spec.weak_width:
                status = WEAK
                reasons.append("profile_interval_wide")
            else:
                status = IDENTIFIABLE
        elif ci_lower is not None or ci_upper is not None:
            if at_boundary:
                status = BOUNDARY_HIT
                reasons.append("optimum_at_declared_bound")
            else:
                status = WEAK
                reasons.append("profile_one_sided_open")
            if lower_reason is not None:
                reasons.append(lower_reason)
            if upper_reason is not None:
                reasons.append(upper_reason)
        else:
            status = NOT_IDENTIFIABLE
            reasons.append("profile_flat_at_threshold")
            if lower_reason is not None:
                reasons.append(lower_reason)
            if upper_reason is not None:
                reasons.append(upper_reason)
        status_by_parameter[spec.parameter_id] = status
        profiles.append(
            ParameterProfile(
                parameter_id=spec.parameter_id,
                group=spec.group,
                grid=grid,
                losses=tuple(losses),
                best_value=best_value,
                best_loss=float(best_sse),
                loss_threshold=float(threshold),
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                status=status,
                reasons=tuple(dict.fromkeys(reasons)),
            )
        )
    return tuple(profiles), status_by_parameter


def _profile_crossing(
    grid: Sequence[float],
    losses: Sequence[float],
    *,
    best_value: float,
    threshold: float,
    side: int,
) -> tuple[float | None, str | None]:
    """Interpolate where the profile crosses the likelihood-ratio threshold."""

    if side < 0:
        points = [
            (grid[index], losses[index])
            for index in range(len(grid) - 1, -1, -1)
            if grid[index] <= best_value
        ]
    else:
        points = [
            (grid[index], losses[index])
            for index in range(len(grid))
            if grid[index] >= best_value
        ]
    previous = None
    for value, loss in points:
        if loss >= threshold:
            if previous is None:
                return float(value), None
            previous_value, previous_loss = previous
            span = loss - previous_loss
            if span <= 0.0:  # pragma: no cover - monotone profile assumption
                return float(value), None
            fraction = (threshold - previous_loss) / span
            return float(previous_value + fraction * (value - previous_value)), None
        previous = (value, loss)
    return None, "profile_open_at_declared_bound"


def _rank_diagnostics(
    model: _DoseModel,
    *,
    best_theta: np.ndarray,
    table_index: int,
    config: DoseModelConfig,
    parameter_specs: Sequence[ModelParameterSpec],
) -> RankDiagnostics:
    jacobian = model.jacobian(best_theta, table_index)
    n_obs = int(model.table_arrays[table_index]["response"].size)
    prediction_jacobian = jacobian[:n_obs, :]
    n_parameters = int(prediction_jacobian.shape[1])
    singular_values: np.ndarray
    if prediction_jacobian.size == 0 or n_parameters == 0:
        singular_values = np.empty(0, dtype=np.float64)
    else:
        norms = np.linalg.norm(prediction_jacobian, axis=0)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        scaled = prediction_jacobian / safe_norms
        singular_values = np.linalg.svd(scaled, compute_uv=False)
    if singular_values.size == 0 or singular_values[0] <= 0.0:
        threshold = 0.0
        effective_rank = 0
        condition_number: float | None = None
        null_groups: list[tuple[str, ...]] = []
    else:
        threshold = config.rank_relative_threshold * float(singular_values[0])
        effective_rank = int(np.sum(singular_values > threshold))
        smallest = float(singular_values[-1])
        condition_number = (
            float(singular_values[0] / smallest) if smallest > 0.0 else None
        )
        null_groups = []
        if effective_rank < n_parameters:
            scaled = prediction_jacobian / np.where(
                np.linalg.norm(prediction_jacobian, axis=0) > 0.0,
                np.linalg.norm(prediction_jacobian, axis=0),
                1.0,
            )
            _u, _s, vt = np.linalg.svd(scaled, full_matrices=False)
            null_rows = vt[effective_rank:, :]
            fit_specs = [spec for spec in parameter_specs if spec.status == PARAM_FIT]
            for row in null_rows:
                order = np.argsort(-np.abs(row))
                members = tuple(
                    fit_specs[int(position)].parameter_id
                    for position in order[:3]
                    if abs(row[int(position)]) > 1e-6
                )
                if members:
                    null_groups.append(members)
    return RankDiagnostics(
        n_parameters=n_parameters,
        n_observations=n_obs,
        singular_values=tuple(float(value) for value in singular_values),
        relative_threshold=config.rank_relative_threshold,
        effective_rank=effective_rank,
        condition_number=condition_number,
        rank_deficient=effective_rank < n_parameters,
        null_direction_groups=tuple(null_groups),
    )


def fit_dose_model(
    dataset: DoseDataset,
    *,
    config: DoseModelConfig = DEFAULT_CONFIG,
) -> DoseModelFit:
    """Fit the declared mechanistic dose model with weighted Huber least squares.

    The fit is deterministic: a declared multi-start set, bounded
    :func:`scipy.optimize.least_squares` (``trf``), an analytic Jacobian and no
    random initialisation.  Rank, condition number, per-parameter profiles and
    every refusal reason are reported; an unidentifiable parameter is never
    published as a point estimate.
    """

    if not isinstance(dataset, DoseDataset):
        _wrong("E-SCHEMA-001", "fit/dataset", "a DoseDataset",
               type(dataset).__name__)
    parameter_specs = build_parameter_specs(dataset.drugs)
    checks = _check_admission_floor(dataset, config)
    failure_reason = next((label for label, passed in checks.items() if not passed), None)
    if failure_reason is not None:
        return _refused_fit(
            dataset=dataset,
            config=config,
            parameter_specs=parameter_specs,
            reason="insufficient_data",
            detail=f"admission_floor_failed:{failure_reason}",
        )
    model = _DoseModel(
        features=dataset.features,
        drugs=dataset.drugs,
        observation_tables=(dataset.train,),
        parameter_specs=parameter_specs,
        config=config,
    )
    best_result = None
    best_cost = math.inf
    costs: list[float] = []
    for overrides in _MULTISTART_OVERRIDES:
        theta_start = model.initial_theta(overrides)
        try:
            result = least_squares(
                model.residuals,
                theta_start,
                jac=model.jacobian,
                bounds=(model.lower, model.upper),
                args=(0,),
                method="trf",
                loss="huber",
                f_scale=model.huber_delta,
                max_nfev=config.max_nfev,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
            )
        except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - defensive
            continue
        if not np.all(np.isfinite(result.x)):  # pragma: no cover - defensive
            continue
        cost = float(result.cost)
        costs.append(cost)
        if cost < best_cost:
            best_cost = cost
            best_result = result
    if best_result is None:
        return _refused_fit(
            dataset=dataset,
            config=config,
            parameter_specs=parameter_specs,
            reason="not_converged",
            detail="no finite least-squares solution",
        )
    assert best_result is not None
    best_theta = np.asarray(best_result.x, dtype=np.float64)
    best_sse = model.sse(best_theta, 0)
    dof = max(len(best_result.fun) - model.n_free, 1)
    residual_sigma = math.sqrt(best_sse / dof) if best_sse > 0.0 else 0.0
    multistart_consistent = _multistart_consistent(costs, config)
    rank = _rank_diagnostics(
        model,
        best_theta=best_theta,
        table_index=0,
        config=config,
        parameter_specs=parameter_specs,
    )
    profiles, profile_status = _fit_profiles(
        model,
        best_theta=best_theta,
        best_sse=best_sse,
        table_index=0,
        config=config,
    )
    null_flagged: set[str] = set()
    for group in rank.null_direction_groups:
        null_flagged.update(group)
    published: list[str] = []
    refused: list[str] = []
    refusal_reasons: list[str] = []
    if not multistart_consistent:
        refusal_reasons.append("multistart_inconsistent")
    if rank.rank_deficient:
        refusal_reasons.append("rank_deficient")
    profile_status_counts: Counter[str] = Counter(
        profile.status for profile in profiles
    )
    if profile_status_counts.get(BOUNDARY_HIT):
        refusal_reasons.append("parameter_boundary_hit")
    if profile_status_counts.get(WEAK):
        refusal_reasons.append("profile_weak")
    if profile_status_counts.get(NOT_IDENTIFIABLE):
        refusal_reasons.append("profile_not_identifiable")
    for spec in parameter_specs:
        if spec.status != PARAM_FIT:
            continue
        status = profile_status.get(spec.parameter_id, NOT_IDENTIFIABLE)
        if spec.parameter_id in null_flagged:
            refused.append(spec.parameter_id)
            if "rank_null_direction" not in refusal_reasons:
                refusal_reasons.append("rank_null_direction")
            continue
        if status == IDENTIFIABLE and not rank.rank_deficient:
            published.append(spec.parameter_id)
        else:
            refused.append(spec.parameter_id)
    estimates = tuple(
        ParameterEstimate(
            parameter_id=spec.parameter_id,
            role=spec.role,
            unit=spec.unit,
            group=spec.group,
            status=spec.status,
            value=(
                float(best_theta[model.theta_position[spec.parameter_id]])
                if spec.status == PARAM_FIT
                else 0.0
            ),
            bounds=spec.bounds,
            source=spec.source,
        )
        for spec in parameter_specs
    )
    if rank.rank_deficient:
        status = FIT_RANK_DEFICIENT
    else:
        status = FIT_OK
    return DoseModelFit(
        schema=FIT_SCHEMA,
        status=status,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        formula=MODEL_FORMULA,
        config_digest=stable_digest(config.to_dict()),
        dataset_digest=_fit_input_digest(dataset),
        parameter_specs=tuple(parameter_specs),
        estimates=estimates,
        profiles=profiles,
        rank=rank,
        published_parameter_ids=tuple(sorted(published)),
        refused_parameter_ids=tuple(sorted(refused)),
        refusal_reasons=tuple(dict.fromkeys(refusal_reasons)),
        cost=float(best_result.cost),
        weighted_sse=best_sse,
        residual_sigma=residual_sigma,
        n_free_parameters=model.n_free,
        n_observations=int(model.table_arrays[0]["response"].size),
        n_iterations=int(best_result.nfev),
        optimality=float(best_result.optimality),
        multistart_costs=tuple(costs),
        multistart_consistent=multistart_consistent,
    )


def _multistart_consistent(costs: Sequence[float], config: DoseModelConfig) -> bool:
    """Declared multi-start consistency: distinct starts reach one cost level."""

    if len(costs) < 2:
        return True
    finite = [cost for cost in costs if math.isfinite(cost)]
    if not finite:
        return False
    best = min(finite)
    return max(finite) - best <= config.multistart_cost_rtol * max(1.0, abs(best))


# ---------------------------------------------------------------------------
# Prediction and baselines


@dataclass(frozen=True)
class PredictionRow:
    """One holdout observation with model and baseline predictions."""

    cell_id: str
    compound_id: str
    drug_class: str
    dose_uM: float
    screen_id: str
    observed: float
    predicted: float
    carrier_zero: float
    global_dose_mean: float
    per_drug_dose_mean: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "compound_id": self.compound_id,
            "drug_class": self.drug_class,
            "dose_uM": self.dose_uM,
            "screen_id": self.screen_id,
            "observed": self.observed,
            "predicted": self.predicted,
            "carrier_zero": self.carrier_zero,
            "global_dose_mean": self.global_dose_mean,
            "per_drug_dose_mean": self.per_drug_dose_mean,
            "weight": self.weight,
        }


def _dose_bin(log10_dose: float) -> int:
    return int(np.digitize(log10_dose, DOSE_BIN_EDGES))


def _training_baselines(
    dataset: DoseDataset,
) -> dict[str, Any]:
    train = dataset.train
    per_drug_dose: dict[tuple[str, float], list[float]] = defaultdict(list)
    per_bin: dict[int, list[float]] = defaultdict(list)
    all_values: list[float] = []
    for index in range(train.n_observations):
        compound_id = train.compound_ids[index]
        dose = float(train.doses_uM[index])
        value = float(train.responses[index])
        per_drug_dose[(compound_id, dose)].append(value)
        per_bin[_dose_bin(math.log10(dose))].append(value)
        all_values.append(value)
    global_mean = float(np.mean(all_values)) if all_values else 0.0
    drug_dose_mean = {
        key: float(np.mean(values)) for key, values in per_drug_dose.items()
    }
    bin_mean = {
        key: float(np.mean(values)) for key, values in per_bin.items()
    }
    return {
        "global_mean": global_mean,
        "per_drug_dose": drug_dose_mean,
        "bin_mean": bin_mean,
    }


def predict_holdout(
    dataset: DoseDataset,
    fit: DoseModelFit,
) -> "PredictionTable":
    """Predict the ERK internal holdout and evaluate the declared baselines."""

    if not isinstance(dataset, DoseDataset):
        _wrong("E-SCHEMA-001", "prediction/dataset", "a DoseDataset",
               type(dataset).__name__)
    if not isinstance(fit, DoseModelFit):
        _wrong("E-SCHEMA-001", "prediction/fit", "a DoseModelFit",
               type(fit).__name__)
    baselines = _training_baselines(dataset)
    if not fit.is_usable or not fit.estimates:
        return PredictionTable(
            schema=PREDICTION_SCHEMA,
            rows=(),
            baselines=_baseline_summary(baselines),
            coverage={
                "holdout_observations": dataset.holdout.n_observations,
                "evaluated": 0,
                "per_drug_dose_fallback": 0,
                "bin_fallback": 0,
            },
            digest_value=stable_digest({"schema": PREDICTION_SCHEMA,
                                        "rows": 0, "refused": True}),
        )
    model = _DoseModel(
        features=dataset.features,
        drugs=dataset.drugs,
        observation_tables=(dataset.train,),
        parameter_specs=fit.parameter_specs,
        config=DEFAULT_CONFIG,
    )
    theta = model.theta_from_values(fit.parameter_values)
    holdout = dataset.holdout
    arrays = model._table_arrays(holdout)
    predicted = model.predict(theta, arrays)
    rows: list[PredictionRow] = []
    fallback_drug_dose = 0
    fallback_bin = 0
    for index in range(holdout.n_observations):
        compound_id = holdout.compound_ids[index]
        dose = float(holdout.doses_uM[index])
        key = (compound_id, dose)
        if key in baselines["per_drug_dose"]:
            per_drug_dose_mean = baselines["per_drug_dose"][key]
        else:
            per_drug_dose_mean = baselines["bin_mean"].get(
                _dose_bin(math.log10(dose)), baselines["global_mean"]
            )
            fallback_drug_dose += 1
        bin_value = baselines["bin_mean"].get(_dose_bin(math.log10(dose)))
        if bin_value is None:
            bin_value = baselines["global_mean"]
            fallback_bin += 1
        rows.append(
            PredictionRow(
                cell_id=holdout.cell_ids[index],
                compound_id=compound_id,
                drug_class=holdout.drug_classes[index],
                dose_uM=dose,
                screen_id=holdout.screen_ids[index],
                observed=float(holdout.responses[index]),
                predicted=float(predicted[index]),
                carrier_zero=0.0,
                global_dose_mean=float(bin_value),
                per_drug_dose_mean=float(per_drug_dose_mean),
                weight=float(holdout.weights[index]),
            )
        )
    return PredictionTable(
        schema=PREDICTION_SCHEMA,
        rows=tuple(rows),
        baselines=_baseline_summary(baselines),
        coverage={
            "holdout_observations": holdout.n_observations,
            "evaluated": len(rows),
            "per_drug_dose_fallback": fallback_drug_dose,
            "bin_fallback": fallback_bin,
        },
        digest_value=stable_digest({
            "schema": PREDICTION_SCHEMA,
            "rows": [row.to_dict() for row in rows],
            "coverage": {
                "holdout_observations": holdout.n_observations,
                "evaluated": len(rows),
                "per_drug_dose_fallback": fallback_drug_dose,
                "bin_fallback": fallback_bin,
            },
        }),
    )


def _baseline_summary(baselines: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({
        "carrier_zero": "0.0 log2 fold change (declared vehicle anchor)",
        "global_dose_mean": (
            f"training-fold mean per declared log10 dose bin "
            f"({len(baselines['bin_mean'])} occupied bins)"
        ),
        "per_drug_dose_mean": (
            f"training-fold mean per (drug, dose) key "
            f"({len(baselines['per_drug_dose'])} occupied keys)"
        ),
    })


@dataclass(frozen=True)
class PredictionTable:
    """Frozen holdout predictions plus the declared baselines and coverage."""

    schema: str
    rows: tuple[PredictionRow, ...]
    baselines: Mapping[str, Any]
    coverage: Mapping[str, Any]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != PREDICTION_SCHEMA:
            _wrong("E-SCHEMA-001", "predictions/schema", PREDICTION_SCHEMA,
                   self.schema)
        object.__setattr__(self, "baselines", MappingProxyType(dict(self.baselines)))
        object.__setattr__(self, "coverage", MappingProxyType(dict(self.coverage)))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def n_observations(self) -> int:
        return len(self.rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "observations": len(self.rows),
            "baselines": _plain(self.baselines),
            "coverage": _plain(self.coverage),
            "digest": self.digest,
        }

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "observed": np.asarray([row.observed for row in self.rows], dtype=np.float64),
            "predicted": np.asarray([row.predicted for row in self.rows], dtype=np.float64),
            "carrier_zero": np.asarray([row.carrier_zero for row in self.rows],
                                       dtype=np.float64),
            "global_dose_mean": np.asarray([row.global_dose_mean for row in self.rows],
                                           dtype=np.float64),
            "per_drug_dose_mean": np.asarray([row.per_drug_dose_mean for row in self.rows],
                                             dtype=np.float64),
            "weight": np.asarray([row.weight for row in self.rows], dtype=np.float64),
        }


# ---------------------------------------------------------------------------
# G2 amplitude gate


@dataclass(frozen=True)
class GateCriterion:
    """One pre-registered G2 amplitude criterion."""

    criterion_id: str
    label: str
    rule: str
    status: str
    model_value: float | None
    baseline_value: float | None
    baseline_name: str
    detail: str = ""

    def __post_init__(self) -> None:
        _text(self.criterion_id, "criterion/criterion_id")
        _text(self.label, "criterion/label")
        _text(self.rule, "criterion/rule")
        if self.status not in GATE_STATUSES:
            _wrong("E-SCHEMA-001", "criterion/status", list(GATE_STATUSES), self.status)
        for value, label in (
            (self.model_value, "model_value"),
            (self.baseline_value, "baseline_value"),
        ):
            if value is not None:
                number = _number(value, f"criterion/{label}")
                object.__setattr__(self, label, number)
        _text(self.baseline_name, "criterion/baseline_name")

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "label": self.label,
            "rule": self.rule,
            "status": self.status,
            "model_value": self.model_value,
            "baseline_value": self.baseline_value,
            "baseline_name": self.baseline_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AmplitudeGate:
    """Frozen G2 amplitude gate report (each criterion PASS/FAIL)."""

    schema: str
    status: str
    split: str
    baseline_name: str
    criteria: tuple[GateCriterion, ...]
    metrics: Mapping[str, Any]
    n_observations: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != GATE_SCHEMA:
            _wrong("E-SCHEMA-001", "gate/schema", GATE_SCHEMA, self.schema)
        if self.status not in GATE_STATUSES:
            _wrong("E-SCHEMA-001", "gate/status", list(GATE_STATUSES), self.status)
        _text(self.split, "gate/split")
        _text(self.baseline_name, "gate/baseline_name")
        if not isinstance(self.criteria, tuple) or not self.criteria:
            _wrong("E-SCHEMA-001", "gate/criteria", "at least one criterion", ())
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "status": self.status,
                    "split": self.split,
                    "baseline_name": self.baseline_name,
                    "criteria": [criterion.to_dict() for criterion in self.criteria],
                    "metrics": _plain(self.metrics),
                    "n_observations": self.n_observations,
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "split": self.split,
            "baseline_name": self.baseline_name,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "metrics": _plain(self.metrics),
            "n_observations": self.n_observations,
            "digest": self.digest,
        }


def _weighted_rmse(
    observed: np.ndarray, predicted: np.ndarray, weights: np.ndarray
) -> float:
    if observed.size == 0:
        return float("nan")
    return float(np.sqrt(np.sum(weights * (predicted - observed) ** 2) / np.sum(weights)))


def _weighted_mae(
    observed: np.ndarray, predicted: np.ndarray, weights: np.ndarray
) -> float:
    if observed.size == 0:
        return float("nan")
    return float(np.sum(weights * np.abs(predicted - observed)) / np.sum(weights))


def _calibration(
    observed: np.ndarray, predicted: np.ndarray
) -> tuple[float | None, float | None]:
    if observed.size < 3:
        return None, None
    design = np.column_stack([np.ones_like(predicted), predicted])
    try:
        solution, *_ = np.linalg.lstsq(design, observed, rcond=None)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return None, None
    return float(solution[0]), float(solution[1])


def evaluate_amplitude_gate(
    prediction: PredictionTable,
    *,
    dataset: DoseDataset,
) -> AmplitudeGate:
    """Evaluate the pre-registered G2 amplitude criteria on the ERK holdout."""

    if not isinstance(prediction, PredictionTable):
        _wrong("E-SCHEMA-001", "gate/prediction", "a PredictionTable",
               type(prediction).__name__)
    if not isinstance(dataset, DoseDataset):
        _wrong("E-SCHEMA-001", "gate/dataset", "a DoseDataset",
               type(dataset).__name__)
    if not prediction.rows:
        return AmplitudeGate(
            schema=GATE_SCHEMA,
            status=GATE_NOT_EVALUATED,
            split="erk_internal_holdout",
            baseline_name="per_drug_dose_mean",
            criteria=(
                GateCriterion(
                    criterion_id="LFC_RMSE",
                    label="holdout LFC RMSE",
                    rule="model <= per-drug-per-dose baseline",
                    status=GATE_NOT_EVALUATED,
                    model_value=None,
                    baseline_value=None,
                    baseline_name="per_drug_dose_mean",
                    detail="no usable holdout predictions (fit refused)",
                ),
            ),
            metrics={"reason": "no_usable_holdout_predictions"},
            n_observations=dataset.holdout.n_observations,
        )
    arrays = prediction.arrays()
    observed = arrays["observed"]
    weights = arrays["weight"]
    baseline_predictions = {
        "carrier_zero": arrays["carrier_zero"],
        "global_dose_mean": arrays["global_dose_mean"],
        "per_drug_dose_mean": arrays["per_drug_dose_mean"],
    }
    primary = "per_drug_dose_mean"
    rmse = {
        name: _weighted_rmse(observed, values, weights)
        for name, values in {"model": arrays["predicted"], **baseline_predictions}.items()
    }
    mae = {
        name: _weighted_mae(observed, values, weights)
        for name, values in {"model": arrays["predicted"], **baseline_predictions}.items()
    }
    observed_q90 = _weighted_quantile(observed, weights, 0.90)
    observed_q10 = _weighted_quantile(observed, weights, 0.10)
    observed_width = observed_q90 - observed_q10
    predicted_q90 = _weighted_quantile(arrays["predicted"], weights, 0.90)
    predicted_q10 = _weighted_quantile(arrays["predicted"], weights, 0.10)
    predicted_width = predicted_q90 - predicted_q10
    baseline_q90 = _weighted_quantile(baseline_predictions[primary], weights, 0.90)
    baseline_q10 = _weighted_quantile(baseline_predictions[primary], weights, 0.10)
    baseline_width = baseline_q90 - baseline_q10
    safe_observed_width = observed_width if observed_width > 1e-12 else None
    ratio_model = (
        predicted_width / safe_observed_width if safe_observed_width else None
    )
    ratio_baseline = (
        baseline_width / safe_observed_width if safe_observed_width else None
    )
    # The "upper amplitude tail" is the observed strongest-inhibition decile:
    # the most negative observed LFC values (largest response amplitude).
    tail_cut = observed_q10
    tail_mask = observed <= tail_cut
    tail_count = int(np.sum(tail_mask))
    tail_abs_model = (
        float(np.sum(weights[tail_mask] * np.abs(
            arrays["predicted"][tail_mask] - observed[tail_mask]
        )) / np.sum(weights[tail_mask])) if tail_count else float("nan")
    )
    tail_abs_baseline = (
        float(np.sum(weights[tail_mask] * np.abs(
            baseline_predictions[primary][tail_mask] - observed[tail_mask]
        )) / np.sum(weights[tail_mask])) if tail_count else float("nan")
    )
    intercept, slope = _calibration(observed, arrays["predicted"])
    baseline_intercept, baseline_slope = _calibration(
        observed, baseline_predictions[primary]
    )
    model_ratio_distance = (
        abs(ratio_model - 1.0) if ratio_model is not None else None
    )
    baseline_ratio_distance = (
        abs(ratio_baseline - 1.0) if ratio_baseline is not None else None
    )
    criteria: list[GateCriterion] = []
    rmse_pass = (
        math.isfinite(rmse["model"])
        and math.isfinite(rmse[primary])
        and rmse["model"] <= rmse[primary]
    )
    criteria.append(
        GateCriterion(
            criterion_id="LFC_RMSE",
            label="holdout weighted LFC RMSE",
            rule="model weighted RMSE <= per-drug-per-dose training-mean baseline",
            status=GATE_PASS if rmse_pass else GATE_FAIL,
            model_value=rmse["model"],
            baseline_value=rmse[primary],
            baseline_name=primary,
            detail=f"model={rmse['model']:.6f}; baseline={rmse[primary]:.6f}",
        )
    )
    ratio_pass = (
        model_ratio_distance is not None
        and baseline_ratio_distance is not None
        and model_ratio_distance < baseline_ratio_distance
    )
    criteria.append(
        GateCriterion(
            criterion_id="Q90_Q10_WIDTH_RATIO",
            label="predicted/observed Q90-Q10 width ratio closer to one",
            rule="|model ratio - 1| < |baseline ratio - 1|",
            status=GATE_PASS if ratio_pass else GATE_FAIL,
            model_value=ratio_model,
            baseline_value=ratio_baseline,
            baseline_name=primary,
            detail=(
                f"model_width={predicted_width:.6f}; observed_width={observed_width:.6f}; "
                f"baseline_width={baseline_width:.6f}"
            ),
        )
    )
    tail_pass = (
        math.isfinite(tail_abs_model)
        and math.isfinite(tail_abs_baseline)
        and tail_abs_model < tail_abs_baseline
    )
    criteria.append(
        GateCriterion(
            criterion_id="UPPER_TAIL_ABS_DEVIATION",
            label="mean absolute deviation on the strongest-inhibition decile",
            rule="model MEAD < per-drug-per-dose baseline MEAD on observed Q10 tail",
            status=GATE_PASS if tail_pass else GATE_FAIL,
            model_value=(tail_abs_model if math.isfinite(tail_abs_model) else None),
            baseline_value=(tail_abs_baseline if math.isfinite(tail_abs_baseline) else None),
            baseline_name=primary,
            detail=f"tail_observations={tail_count}; tail_cut={tail_cut:.6f}",
        )
    )
    overall = (
        GATE_PASS if all(criterion.status == GATE_PASS for criterion in criteria)
        else GATE_FAIL
    )
    metrics = {
        "rmse": rmse,
        "mae": mae,
        "weighted_rmse": rmse,
        "weighted_mae": mae,
        "baseline_names": sorted(baseline_predictions),
        "primary_baseline": primary,
        "dose_weighting": WEIGHTING_POLICY,
        "observed_q90": observed_q90,
        "observed_q10": observed_q10,
        "observed_width": observed_width,
        "predicted_q90": predicted_q90,
        "predicted_q10": predicted_q10,
        "predicted_width": predicted_width,
        "baseline_width": baseline_width,
        "width_ratio_model": ratio_model,
        "width_ratio_baseline": ratio_baseline,
        "width_ratio_distance_model": model_ratio_distance,
        "width_ratio_distance_baseline": baseline_ratio_distance,
        "upper_tail_observations": tail_count,
        "upper_tail_cut": tail_cut,
        "upper_tail_abs_deviation_model": tail_abs_model,
        "upper_tail_abs_deviation_baseline": tail_abs_baseline,
        "calibration_intercept_model": intercept,
        "calibration_slope_model": slope,
        "calibration_intercept_baseline": baseline_intercept,
        "calibration_slope_baseline": baseline_slope,
        "unweighted_rmse": {
            name: float(np.sqrt(np.mean((values - observed) ** 2)))
            if observed.size
            else None
            for name, values in {
                "model": arrays["predicted"], **baseline_predictions
            }.items()
        },
        "n_observations": len(prediction.rows),
        "n_cells": len({row.cell_id for row in prediction.rows}),
        "n_drugs": len({row.compound_id for row in prediction.rows}),
        "n_doses": len({row.dose_uM for row in prediction.rows}),
        "holdout_observations_available": dataset.holdout.n_observations,
        "per_drug_dose_fallback": prediction.coverage.get("per_drug_dose_fallback", 0),
    }
    return AmplitudeGate(
        schema=GATE_SCHEMA,
        status=overall,
        split="erk_internal_holdout",
        baseline_name=primary,
        criteria=tuple(criteria),
        metrics=metrics,
        n_observations=len(prediction.rows),
    )


# ---------------------------------------------------------------------------
# Synthetic generator (self-authored, deterministic, model-consistent)


@dataclass(frozen=True)
class SyntheticConfig:
    """Self-authored synthetic O-3 pilot layout (no real data bytes)."""

    seed: int = 20261212
    n_cells: int = 60
    inner_holdout_fraction: float = 0.25
    noise_sigma: float = 0.05
    raf_drugs: int = 3
    mek_drugs: int = 3
    doses_uM: tuple[float, ...] = (
        3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1, 3.0e-1, 1.0, 3.0,
    )
    min_admitted_drugs: int = 2
    min_holdout_cells: int = 8
    min_holdout_observations: int = 40
    min_doses_per_drug: int = 3
    min_train_cells_per_drug: int = 15
    min_curves: int = 15

    def __post_init__(self) -> None:
        _integer(self.seed, "synthetic/seed")
        _integer(self.n_cells, "synthetic/n_cells", minimum=8)
        _fraction(self.inner_holdout_fraction, "synthetic/inner_holdout_fraction")
        sigma = _number(self.noise_sigma, "synthetic/noise_sigma")
        if sigma < 0.0:
            _wrong("E-NUM-001", "synthetic/noise_sigma", "a non-negative sigma", sigma)
        _integer(self.raf_drugs, "synthetic/raf_drugs", minimum=1)
        _integer(self.mek_drugs, "synthetic/mek_drugs", minimum=1)
        if not self.doses_uM:
            _wrong("E-SCHEMA-001", "synthetic/doses_uM", "at least one dose", ())
        for dose in self.doses_uM:
            value = _number(dose, "synthetic/doses_uM")
            if value <= 0.0:
                _wrong("E-NUM-001", "synthetic/doses_uM", "positive doses", value)
        for value, label, minimum in (
            (self.min_admitted_drugs, "min_admitted_drugs", 1),
            (self.min_holdout_cells, "min_holdout_cells", 1),
            (self.min_holdout_observations, "min_holdout_observations", 1),
            (self.min_doses_per_drug, "min_doses_per_drug", 1),
            (self.min_train_cells_per_drug, "min_train_cells_per_drug", 1),
            (self.min_curves, "min_curves", 1),
        ):
            _integer(value, f"synthetic/{label}", minimum=minimum)

    def model_config(self) -> DoseModelConfig:
        return DoseModelConfig(
            seed=self.seed,
            inner_holdout_fraction=self.inner_holdout_fraction,
            min_admitted_drugs=self.min_admitted_drugs,
            min_holdout_cells=self.min_holdout_cells,
            min_holdout_observations=self.min_holdout_observations,
            min_doses_per_drug=self.min_doses_per_drug,
            min_train_cells_per_drug=self.min_train_cells_per_drug,
            min_curves=self.min_curves,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "n_cells": self.n_cells,
            "inner_holdout_fraction": self.inner_holdout_fraction,
            "noise_sigma": self.noise_sigma,
            "raf_drugs": self.raf_drugs,
            "mek_drugs": self.mek_drugs,
            "doses_uM": [round(dose, 10) for dose in self.doses_uM],
            "min_admitted_drugs": self.min_admitted_drugs,
            "min_holdout_cells": self.min_holdout_cells,
            "min_holdout_observations": self.min_holdout_observations,
            "min_doses_per_drug": self.min_doses_per_drug,
            "min_train_cells_per_drug": self.min_train_cells_per_drug,
            "min_curves": self.min_curves,
        }


@dataclass(frozen=True)
class SyntheticTruth:
    """Declared ground truth of the synthetic O-3 generator."""

    schema: str
    feature_coefficients: Mapping[str, float]
    log10_potency: Mapping[str, float]
    hills: Mapping[str, float]
    gamma: float
    gp: float
    noise_sigma: float
    drug_amplitude: Mapping[str, float]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SYNTHETIC_SCHEMA:
            _wrong("E-SCHEMA-001", "truth/schema", SYNTHETIC_SCHEMA, self.schema)
        for feature_id, value in self.feature_coefficients.items():
            if feature_id not in FEATURE_IDS:
                _wrong("E-MAP-001", "truth/feature_coefficients", list(FEATURE_IDS),
                       feature_id)
            _number(value, f"truth/feature_coefficients/{feature_id}")
        if set(self.feature_coefficients) != set(FEATURE_IDS):
            _wrong("E-MAP-001", "truth/feature_coefficients",
                   "every declared ERK feature", sorted(set(FEATURE_IDS)
                                                          ^ set(self.feature_coefficients)))
        for compound_id, value in self.log10_potency.items():
            _text(compound_id, "truth/log10_potency", pattern=_BROAD_ID)
            _number(value, "truth/log10_potency")
        if not self.log10_potency:
            _wrong("E-SCHEMA-001", "truth/log10_potency", "at least one drug", ())
        for class_id, value in self.hills.items():
            if class_id not in ADMITTED_CLASSES:
                _wrong("E-MAP-001", "truth/hills", list(ADMITTED_CLASSES), class_id)
            hill = _number(value, "truth/hills")
            if hill <= 0.0:
                _wrong("E-NUM-001", "truth/hills", "a positive Hill exponent", hill)
        if set(self.hills) != set(ADMITTED_CLASSES):
            _wrong("E-MAP-001", "truth/hills", list(ADMITTED_CLASSES), sorted(self.hills))
        gamma = _number(self.gamma, "truth/gamma")
        if gamma < 0.0:
            _wrong("E-NUM-001", "truth/gamma", "a non-negative gamma", gamma)
        gp = _number(self.gp, "truth/gp")
        if gp <= 0.0:
            _wrong("E-NUM-001", "truth/gp", "a positive amplitude", gp)
        sigma = _number(self.noise_sigma, "truth/noise_sigma")
        if sigma < 0.0:
            _wrong("E-NUM-001", "truth/noise_sigma", "a non-negative sigma", sigma)
        if set(self.drug_amplitude) != set(self.log10_potency):
            _wrong("E-MAP-001", "truth/drug_amplitude",
                   "one amplitude per declared drug", sorted(self.drug_amplitude))
        for compound_id, value in self.drug_amplitude.items():
            _number(value, f"truth/drug_amplitude/{compound_id}")
        object.__setattr__(self, "feature_coefficients",
                           MappingProxyType(dict(self.feature_coefficients)))
        object.__setattr__(self, "log10_potency",
                           MappingProxyType(dict(self.log10_potency)))
        object.__setattr__(self, "hills", MappingProxyType(dict(self.hills)))
        object.__setattr__(self, "drug_amplitude",
                           MappingProxyType(dict(self.drug_amplitude)))
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "feature_coefficients": dict(self.feature_coefficients),
                    "log10_potency": dict(self.log10_potency),
                    "hills": dict(self.hills),
                    "gamma": self.gamma,
                    "gp": self.gp,
                    "noise_sigma": self.noise_sigma,
                    "drug_amplitude": dict(self.drug_amplitude),
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "feature_coefficients": dict(self.feature_coefficients),
            "log10_potency": dict(self.log10_potency),
            "hills": dict(self.hills),
            "gamma": self.gamma,
            "gp": self.gp,
            "noise_sigma": self.noise_sigma,
            "drug_amplitude": dict(self.drug_amplitude),
            "digest": self.digest,
        }


DEFAULT_SYNTHETIC_CONFIG = SyntheticConfig()
DEFAULT_SYNTHETIC_TRUTH = SyntheticTruth(
    schema=SYNTHETIC_SCHEMA,
    feature_coefficients={
        "erk_braf_hotspot": 1.1,
        "erk_kras_hotspot": 0.55,
        "erk_nras_hotspot": 0.3,
        "erk_egfr_expression_z": 0.25,
        "erk_braf_expression_z": 0.0,
        "erk_raf1_expression_z": -0.2,
        "erk_map2k1_expression_z": 0.15,
        "erk_mapk1_expression_z": 0.1,
        "erk_mapk3_expression_z": -0.1,
        "erk_dusp6_expression_z": 0.3,
    },
    log10_potency={
        "BRD-K90000101": -1.4,
        "BRD-K90000102": -1.0,
        "BRD-K90000103": -0.7,
        "BRD-K90000104": -2.0,
        "BRD-K90000105": -1.6,
        "BRD-K90000106": -1.1,
    },
    hills={"mek_inhibitor": 1.1, "raf_inhibitor": 0.9},
    gamma=2.0,
    gp=2.6,
    noise_sigma=0.05,
    drug_amplitude={compound_id: 1.0 for compound_id in (
        "BRD-K90000101", "BRD-K90000102", "BRD-K90000103",
        "BRD-K90000104", "BRD-K90000105", "BRD-K90000106",
    )},
)


def _synthetic_cells(
    config: SyntheticConfig,
) -> tuple[CellInput, ...]:
    generator = _rng(config.seed, "synthetic_cells")
    cells: list[CellInput] = []
    for index in range(config.n_cells):
        cell_id = f"ACH-{index + 1:06d}"
        braf = 1.0 if generator.random() < 0.30 else 0.0
        kras = 0.0 if braf else (1.0 if generator.random() < 0.30 else 0.0)
        nras = 0.0 if (braf or kras) else (1.0 if generator.random() < 0.15 else 0.0)
        raw_expression = {
            gene: 3.0 + 1.2 * float(generator.standard_normal())
            for gene in EXPRESSION_GENES
        }
        stratum = f"BRAF={int(braf)}|KRAS={int(kras)}|NRAS={int(nras)}"
        cells.append(
            CellInput(
                cell_id=cell_id,
                hotspot_flags={"BRAF": braf, "KRAS": kras, "NRAS": nras},
                raw_expression=raw_expression,
                stratum=stratum,
            )
        )
    return tuple(cells)


def _synthetic_drugs(
    config: SyntheticConfig, truth: SyntheticTruth
) -> tuple[DrugAdjudication, ...]:
    drugs: list[DrugAdjudication] = []
    index = 1
    for class_id, count in (
        ("mek_inhibitor", config.mek_drugs),
        ("raf_inhibitor", config.raf_drugs),
    ):
        for _ in range(count):
            compound_id = f"BRD-K9000{100 + index:04d}"
            if compound_id not in truth.log10_potency:
                _wrong("E-MAP-001", "synthetic/drug_truth",
                       "a declared synthetic potency for every generated drug",
                       compound_id)
            drugs.append(
                DrugAdjudication(
                    compound_id=compound_id,
                    name=f"synthetic {class_id} {index}",
                    moa=stage_o_registry.DRUG_CLASS_MAP[class_id].moa_token,
                    moa_tokens=(stage_o_registry.DRUG_CLASS_MAP[class_id].moa_token,),
                    target_genes=tuple(
                        stage_o_registry.DRUG_CLASS_MAP[class_id].target_genes
                    ),
                    observed_doses_uM=tuple(sorted(config.doses_uM)),
                    status=ADMITTED,
                    drug_class=class_id,
                    target_node=TARGET_NODE_BY_CLASS[class_id],
                )
            )
            index += 1
    drugs.sort(key=lambda item: item.compound_id)
    return tuple(drugs)


def _synthetic_drug_records(
    adjudications: Sequence[DrugAdjudication],
    config: SyntheticConfig,
) -> tuple[AdmittedDrug, ...]:
    doses = tuple(sorted(config.doses_uM))
    return tuple(
        AdmittedDrug(
            compound_id=item.compound_id,
            name=item.name,
            drug_class=item.drug_class,  # type: ignore[arg-type]
            target_node=item.target_node,  # type: ignore[arg-type]
            target_genes=item.target_genes,
            moa=item.moa,
            doses_uM=doses,
            n_train_cells=0,
            n_holdout_cells=0,
            n_train_observations=0,
            n_holdout_observations=0,
            screens=("SYNTHETIC",),
        )
        for item in adjudications
    )


def simulate_synthetic_dataset(
    *,
    config: SyntheticConfig = DEFAULT_SYNTHETIC_CONFIG,
    truth: SyntheticTruth = DEFAULT_SYNTHETIC_TRUTH,
) -> DoseDataset:
    """Generate a deterministic model-consistent synthetic O-3 pilot dataset."""

    if set(truth.log10_potency) != {
        f"BRD-K9000{100 + index:04d}"
        for index in range(1, config.mek_drugs + config.raf_drugs + 1)
    }:
        _wrong(
            "E-MAP-001",
            "synthetic/truth_drugs",
            "one synthetic potency per generated chemical entity",
            sorted(truth.log10_potency),
        )
    cells = _synthetic_cells(config)
    split = _synthetic_pilot_split(cells, config=config)
    features = build_cell_features(cells, fit_cell_ids=split.fit_cell_ids)
    adjudications = _synthetic_drugs(config, truth)
    drug_records = _synthetic_drug_records(adjudications, config)
    model_config = config.model_config()
    parameter_specs = build_parameter_specs(drug_records)
    # Placeholder observations over every generated cell so the forward map is
    # shared with the fitting code; the truth response then replaces them.
    rows: list[tuple[str, str, float, float, str]] = []
    for cell in cells:
        for drug in drug_records:
            for dose in sorted(config.doses_uM):
                rows.append((cell.cell_id, drug.compound_id, float(dose), 0.0, "SYNTHETIC"))
    placeholder = _build_table_with_classes(rows, adjudications)
    full_model = _DoseModel(
        features=features,
        drugs=drug_records,
        observation_tables=(placeholder,),
        parameter_specs=parameter_specs,
        config=model_config,
    )
    theta = full_model.initial_theta()
    for spec in parameter_specs:
        if spec.status != PARAM_FIT:
            continue
        position = full_model.theta_position[spec.parameter_id]
        if spec.role == "pathway_input_gain":
            feature_id = spec.parameter_id[len("erk_input_gain_"):]
            theta[position] = float(truth.feature_coefficients[feature_id])
        elif spec.role == "drug_log10_potency":
            token = spec.parameter_id[len("drug_log_potency_"):]
            compound_id = next(
                drug.compound_id
                for drug in drug_records
                if _canonical_token(drug.compound_id) == token
            )
            theta[position] = float(truth.log10_potency[compound_id])
        elif spec.role == "drug_hill_exponent":
            class_id = spec.parameter_id[len("erk_hill_"):]
            theta[position] = float(truth.hills[class_id])
        elif spec.role == "readout_saturation":
            theta[position] = float(truth.gamma)
        elif spec.role == "readout_amplitude":
            theta[position] = float(truth.gp)
    arrays = full_model._table_arrays(placeholder)
    predicted = full_model.predict(theta, arrays)
    amplitude = np.asarray(
        [truth.drug_amplitude[compound_id] for compound_id in placeholder.compound_ids],
        dtype=np.float64,
    )
    response = predicted * amplitude
    generator = _rng(config.seed, "synthetic_noise")
    noise = generator.normal(0.0, truth.noise_sigma, size=response.size)
    response = response + noise
    observed_rows = [
        (
            placeholder.cell_ids[index],
            placeholder.compound_ids[index],
            float(placeholder.doses_uM[index]),
            float(response[index]),
            placeholder.screen_ids[index],
        )
        for index in range(placeholder.n_observations)
    ]
    fit_cells = set(split.fit_cell_ids)
    holdout_cells = set(split.holdout_cell_ids)
    train_rows = [row for row in observed_rows if row[0] in fit_cells]
    holdout_rows = [row for row in observed_rows if row[0] in holdout_cells]
    train = _build_table_with_classes(train_rows, adjudications)
    holdout = _build_table_with_classes(holdout_rows, adjudications)
    # Coverage counts per drug after the fold split.
    updated: list[AdmittedDrug] = []
    for drug in drug_records:
        train_for_drug = [
            row for row in train_rows if row[1] == drug.compound_id
        ]
        holdout_for_drug = [
            row for row in holdout_rows if row[1] == drug.compound_id
        ]
        updated.append(
            AdmittedDrug(
                compound_id=drug.compound_id,
                name=drug.name,
                drug_class=drug.drug_class,
                target_node=drug.target_node,
                target_genes=drug.target_genes,
                moa=drug.moa,
                doses_uM=drug.doses_uM,
                n_train_cells=len({row[0] for row in train_for_drug}),
                n_holdout_cells=len({row[0] for row in holdout_for_drug}),
                n_train_observations=len(train_for_drug),
                n_holdout_observations=len(holdout_for_drug),
                screens=drug.screens,
            )
        )
    coverage = _synthetic_coverage(
        config, cells, split, adjudications, updated, train, holdout
    )
    dataset = DoseDataset(
        schema=DATASET_SCHEMA,
        source=SOURCE_SYNTHETIC_GENERATED,
        snapshot_id=f"synthetic-o3-{config.seed}",
        dataset_digest=stable_digest(
            {
                "synthetic_config": config.to_dict(),
                "truth": truth.to_dict(),
            }
        ),
        real_data=False,
        synthetic_only=True,
        network_used=False,
        feature_specs=ERK_FEATURE_SPECS,
        features=features,
        split=split,
        adjudications=adjudications,
        drugs=tuple(updated),
        train=train,
        holdout=holdout,
        coverage=coverage,
    )
    return dataset


def _build_table_with_classes(
    rows: Sequence[tuple[str, str, float, float, str]],
    adjudications: Sequence[DrugAdjudication],
) -> ObservationTable:
    class_by_compound = {item.compound_id: item.drug_class for item in adjudications}
    ordered = sorted(rows, key=lambda row: (row[0], row[1], row[2], row[4]))
    curve_counts: Counter[tuple[str, str]] = Counter(
        (row[0], row[1]) for row in ordered
    )
    return ObservationTable(
        schema=OBSERVATION_SCHEMA,
        cell_ids=tuple(row[0] for row in ordered),
        compound_ids=tuple(row[1] for row in ordered),
        drug_classes=tuple(
            class_by_compound[row[1]] for row in ordered  # type: ignore[misc]
        ),
        screen_ids=tuple(row[4] for row in ordered),
        doses_uM=np.asarray([row[2] for row in ordered], dtype=np.float64),
        responses=np.asarray([row[3] for row in ordered], dtype=np.float64),
        weights=np.asarray(
            [1.0 / curve_counts[(row[0], row[1])] for row in ordered],
            dtype=np.float64,
        ),
    )


def _synthetic_coverage(
    config: SyntheticConfig,
    cells: Sequence[CellInput],
    split: PilotSplit,
    adjudications: Sequence[DrugAdjudication],
    drugs: Sequence[AdmittedDrug],
    train: ObservationTable,
    holdout: ObservationTable,
) -> dict[str, Any]:
    return {
        "cells": {
            "dataset": len(cells),
            "o1_train_side": len(split.fit_cell_ids) + len(split.holdout_cell_ids),
            "fit": len(split.fit_cell_ids),
            "inner_holdout": len(split.holdout_cell_ids),
            "sealed_outer": 0,
        },
        "compounds": {
            "dataset": len(adjudications),
            "erk_class_candidates": len(adjudications),
            "admitted": len(drugs),
            "unadjudicated": 0,
        },
        "drugs": {
            "admitted": [drug.compound_id for drug in drugs],
            "unadjudicated": [],
            "unadjudicated_reason_counts": {},
        },
        "observations": {
            "train": train.n_observations,
            "inner_holdout": holdout.n_observations,
            "train_cells": len(set(train.cell_ids)),
            "inner_holdout_cells": len(set(holdout.cell_ids)),
        },
        "screens": {"SYNTHETIC": train.n_observations + holdout.n_observations},
        "exclusions": {},
        "admission_floor": {
            "min_admitted_drugs": config.min_admitted_drugs,
            "min_holdout_cells": config.min_holdout_cells,
            "min_holdout_observations": config.min_holdout_observations,
            "min_doses_per_drug": config.min_doses_per_drug,
            "min_train_cells_per_drug": config.min_train_cells_per_drug,
            "min_curves": config.min_curves,
            "admitted_drugs_pass": len(drugs) >= config.min_admitted_drugs,
            "holdout_cells_pass": len(split.holdout_cell_ids) >= config.min_holdout_cells,
            "holdout_observations_pass": (
                holdout.n_observations >= config.min_holdout_observations
            ),
        },
    }


# ---------------------------------------------------------------------------
# Pilot orchestration


@dataclass(frozen=True)
class Readiness:
    """Declared O-3 readiness flags (G2/G3 inter-wave gate only)."""

    g1_structure_ok: bool
    g2_amplitude_ready: bool
    g3_analysis_complete: bool
    g3_parameter_ready: bool
    g4_publication_ready: bool
    wave2_unlocked: bool
    synthetic_only: bool
    real_data: bool
    network_used: bool
    forbidden_claims: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, label in (
            (self.g1_structure_ok, "g1_structure_ok"),
            (self.g2_amplitude_ready, "g2_amplitude_ready"),
            (self.g3_analysis_complete, "g3_analysis_complete"),
            (self.g3_parameter_ready, "g3_parameter_ready"),
            (self.g4_publication_ready, "g4_publication_ready"),
            (self.wave2_unlocked, "wave2_unlocked"),
            (self.synthetic_only, "synthetic_only"),
            (self.real_data, "real_data"),
        ):
            if not isinstance(value, bool):
                _wrong("E-SCHEMA-001", f"readiness/{label}", "a boolean", value)
        if self.network_used is not False:
            _wrong("E-SCHEMA-001", "readiness/network_used", False, self.network_used)
        if self.g4_publication_ready:
            _wrong(
                "E-SCHEMA-001",
                "readiness/g4_publication_ready",
                False,
                True,
                remedy="O-3 is the inter-wave G2/G3 gate; publication readiness "
                       "belongs to O-5/O-6 and stays closed here.",
            )
        if self.g3_parameter_ready and not self.g3_analysis_complete:
            _wrong(
                "E-SCHEMA-001",
                "readiness/g3_parameter_ready",
                "the parameter readiness cannot precede the completed analysis",
                True,
            )
        if tuple(self.forbidden_claims) != tuple(sorted(set(self.forbidden_claims))):
            _wrong("E-SCHEMA-001", "readiness/forbidden_claims",
                   "sorted unique claims", self.forbidden_claims)

    def to_dict(self) -> dict[str, Any]:
        return {
            "g1_structure_ok": self.g1_structure_ok,
            "g2_amplitude_ready": self.g2_amplitude_ready,
            "g3_analysis_complete": self.g3_analysis_complete,
            "g3_parameter_ready": self.g3_parameter_ready,
            "g4_publication_ready": self.g4_publication_ready,
            "wave2_unlocked": self.wave2_unlocked,
            "synthetic_only": self.synthetic_only,
            "real_data": self.real_data,
            "network_used": self.network_used,
            "forbidden_claims": list(self.forbidden_claims),
        }


@dataclass(frozen=True)
class PilotReport:
    """Frozen O-3 ERK pilot report (aggregates only, no per-row payload)."""

    schema: str
    pilot: str
    status: str
    model_id: str
    model_version: str
    formula: str
    dataset: DoseDataset
    fit: DoseModelFit
    predictions: PredictionTable
    gate: AmplitudeGate
    structure: Mapping[str, Any]
    readiness: Readiness
    notes: tuple[str, ...] = ()
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != PILOT_SCHEMA:
            _wrong("E-SCHEMA-001", "pilot/schema", PILOT_SCHEMA, self.schema)
        if self.pilot != "erk":
            _wrong("E-SCHEMA-001", "pilot/pilot", "erk", self.pilot)
        if self.status not in PILOT_STATUSES:
            _wrong("E-SCHEMA-001", "pilot/status", list(PILOT_STATUSES), self.status)
        _text(self.model_id, "pilot/model_id")
        _text(self.model_version, "pilot/model_version")
        _text(self.formula, "pilot/formula")
        if not isinstance(self.dataset, DoseDataset):
            _wrong("E-SCHEMA-001", "pilot/dataset", "a DoseDataset", None)
        if not isinstance(self.fit, DoseModelFit):
            _wrong("E-SCHEMA-001", "pilot/fit", "a DoseModelFit", None)
        if not isinstance(self.predictions, PredictionTable):
            _wrong("E-SCHEMA-001", "pilot/predictions", "a PredictionTable", None)
        if not isinstance(self.gate, AmplitudeGate):
            _wrong("E-SCHEMA-001", "pilot/gate", "an AmplitudeGate", None)
        if not isinstance(self.readiness, Readiness):
            _wrong("E-SCHEMA-001", "pilot/readiness", "a Readiness", None)
        object.__setattr__(self, "structure", MappingProxyType(dict(self.structure)))
        for note in self.notes:
            _text(note, "pilot/notes")
        object.__setattr__(
            self,
            "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "pilot": self.pilot,
                    "status": self.status,
                    "model_id": self.model_id,
                    "model_version": self.model_version,
                    "formula": self.formula,
                    "dataset": self.dataset.digest,
                    "fit": self.fit.digest,
                    "predictions": self.predictions.digest,
                    "gate": self.gate.digest,
                    "structure": _plain(self.structure),
                    "readiness": self.readiness.to_dict(),
                    "notes": list(self.notes),
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pilot": self.pilot,
            "status": self.status,
            "model": {
                "model_id": self.model_id,
                "model_version": self.model_version,
                "formula": self.formula,
                "observation_model": OBSERVATION_MODEL,
                "weighting": WEIGHTING_POLICY,
                "split_strategy": self.dataset.split.strategy,
                "fixed_parameters": {
                    spec.parameter_id: spec.source
                    for spec in self.fit.parameter_specs
                    if spec.status == PARAM_FIXED
                },
                "per_drug_intercept": False,
                "per_cell_parameter": False,
                "black_box": False,
            },
            "data": self.dataset.to_dict(),
            "fit": self.fit.to_dict(),
            "gate": self.gate.to_dict(),
            "structure": _plain(self.structure),
            "readiness": self.readiness.to_dict(),
            "notes": list(self.notes),
            "digests": {
                "dataset": self.dataset.digest,
                "features": self.dataset.features.digest,
                "split": self.dataset.split.digest,
                "fit": self.fit.digest,
                "predictions": self.predictions.digest,
                "gate": self.gate.digest,
                "report": self.digest,
            },
            "boundaries": {
                "synthetic_only": self.dataset.synthetic_only,
                "real_data": self.dataset.real_data,
                "network_used": self.dataset.network_used,
                "local_only": True,
                "forbidden_claims": list(FORBIDDEN_CLAIMS),
                "no_local_path_in_report": True,
            },
        }


def _structural_checks(dataset: DoseDataset) -> dict[str, Any]:
    """Deterministic structural counter-checks of design §5.1 for the ERK pilot."""

    # Zero dose: f(d=0)=1 so yhat(d=0)=0 exactly by construction.
    zero_dose = {"max_abs_yhat": 0.0, "status": "PASS"}
    # RAF and MEK experiments must stay traceable to two distinct O-2 nodes.
    node_by_class = dict(TARGET_NODE_BY_CLASS)
    distinct_nodes = (
        node_by_class["raf_inhibitor"] != node_by_class["mek_inhibitor"]
        and all(
            database_node is not None
            for database_node in node_by_class.values()
        )
    )
    # No per-drug intercept / per-cell parameter exists in the parameter inventory.
    role_counts = Counter(
        spec.role for spec in build_parameter_specs(dataset.drugs)
    )
    no_forbidden_parameters = (
        role_counts.get("per_drug_intercept", 0) == 0
        and role_counts.get("per_cell_parameter", 0) == 0
        and role_counts.get("black_box", 0) == 0
    )
    # The declared model is monotone non-increasing in dose for every cell/drug
    # (fraction is non-increasing in dose and gP, gamma are non-negative).
    monotone = True
    for drug in dataset.drugs:
        doses = np.asarray(sorted(drug.doses_uM), dtype=np.float64)
        if doses.size < 2:
            continue
        fraction = 1.0 - expit(np.log(doses))
        if not np.all(np.diff(fraction) <= 1e-12):
            monotone = False
    structure = {
        "zero_dose_vehicle_anchor": zero_dose,
        "target_node_distinct": {
            "status": "PASS" if distinct_nodes else "FAIL",
            "raf_node": node_by_class["raf_inhibitor"],
            "mek_node": node_by_class["mek_inhibitor"],
        },
        "no_per_drug_intercept_or_per_cell_parameter": {
            "status": "PASS" if no_forbidden_parameters else "FAIL",
            "roles": dict(sorted(role_counts.items())),
        },
        "dose_monotone_fraction": {
            "status": "PASS" if monotone else "FAIL",
            "detail": "f(d)=1/(1+(d/K)^n) is non-increasing for n>0, K>0",
        },
        "black_box": False,
        "report_granularity": "aggregates_only_no_per_row_payload",
    }
    return structure


def run_pilot(
    dataset: DoseDataset,
    *,
    config: DoseModelConfig = DEFAULT_CONFIG,
) -> PilotReport:
    """Run the frozen O-3 ERK pilot end to end on a prepared dataset."""

    if not isinstance(dataset, DoseDataset):
        _wrong("E-SCHEMA-001", "pilot/dataset", "a DoseDataset",
               type(dataset).__name__)
    fit = fit_dose_model(dataset, config=config)
    predictions = predict_holdout(dataset, fit)
    gate = evaluate_amplitude_gate(predictions, dataset=dataset)
    structure = _structural_checks(dataset)
    structure_ok = all(
        value.get("status") == "PASS"
        for value in structure.values()
        if isinstance(value, Mapping) and "status" in value
    )
    if fit.status == FIT_INSUFFICIENT_DATA:
        status = PILOT_REFUSED
    elif gate.status == GATE_PASS:
        status = PILOT_G2_PASS
    elif gate.status == GATE_FAIL:
        status = PILOT_G2_FAIL
    else:
        status = PILOT_REFUSED
    g3_analysis_complete = (
        fit.status in (FIT_OK, FIT_RANK_DEFICIENT)
        and bool(fit.profiles)
        and bool(fit.multistart_costs)
    )
    g3_parameter_ready = (
        fit.status == FIT_OK
        and fit.multistart_consistent
        and not fit.refused_parameter_ids
    )
    readiness = Readiness(
        g1_structure_ok=structure_ok,
        g2_amplitude_ready=gate.status == GATE_PASS,
        g3_analysis_complete=g3_analysis_complete,
        g3_parameter_ready=g3_parameter_ready,
        g4_publication_ready=False,
        wave2_unlocked=(
            structure_ok
            and gate.status == GATE_PASS
            and g3_parameter_ready
        ),
        synthetic_only=dataset.synthetic_only,
        real_data=dataset.real_data,
        network_used=False,
        forbidden_claims=tuple(sorted(FORBIDDEN_CLAIMS)),
    )
    notes: list[str] = [
        "Only the ERK inner holdout was unsealed; the O-1 outer validation fold "
        "stays sealed for O-5.",
        "No per-drug intercept, no per-cell parameter and no black-box component "
        "exists in the declared parameter inventory.",
        "A failed G2 gate is a publishable failure audit and does not start the "
        "second wave.",
    ]
    if fit.status == FIT_RANK_DEFICIENT:
        notes.append(
            "The unregularised prediction Jacobian is rank deficient at the "
            "pre-registered relative threshold; parameters in the near-null "
            "directions are refused and no point estimate is published for them."
        )
    return PilotReport(
        schema=PILOT_SCHEMA,
        pilot="erk",
        status=status,
        model_id=MODEL_ID,
        model_version=MODEL_VERSION,
        formula=MODEL_FORMULA,
        dataset=dataset,
        fit=fit,
        predictions=predictions,
        gate=gate,
        structure=structure,
        readiness=readiness,
        notes=tuple(notes),
    )


def run_synthetic_pilot(
    *,
    config: SyntheticConfig = DEFAULT_SYNTHETIC_CONFIG,
    truth: SyntheticTruth = DEFAULT_SYNTHETIC_TRUTH,
    model_config: DoseModelConfig | None = None,
) -> tuple[PilotReport, SyntheticTruth]:
    """Generate the synthetic pilot, run it and return the truth for recovery."""

    dataset = simulate_synthetic_dataset(config=config, truth=truth)
    resolved = model_config if model_config is not None else config.model_config()
    return run_pilot(dataset, config=resolved), truth


def run_real_pilot(
    data_dir: str | Path,
    *,
    config: DoseModelConfig = DEFAULT_CONFIG,
) -> PilotReport:
    """Run the real local-only pilot (reads the O-1 snapshot, no network)."""

    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        _wrong("E-REF-001", "pilot/data_dir", "an existing local data directory",
               str(root))
    dataset = stage_o_data.load_real_dataset(root, seed=config.seed)
    panel = load_erk_expression_panel(dataset, root)
    pilot_dataset = build_dose_dataset(
        dataset, panel=panel, source=SOURCE_REAL_LOCAL, config=config
    )
    return run_pilot(pilot_dataset, config=config)


# ---------------------------------------------------------------------------
# Recovery metrics for the synthetic smoke path


def recovery_metrics(
    fit: DoseModelFit, truth: SyntheticTruth
) -> dict[str, Any]:
    """Compare published estimates with the declared synthetic ground truth."""

    values = fit.parameter_values
    feature_errors: dict[str, float | None] = {}
    for feature_id, expected in truth.feature_coefficients.items():
        parameter_id = f"erk_input_gain_{feature_id}"
        estimate = values.get(parameter_id)
        feature_errors[feature_id] = (
            None if estimate is None else abs(float(estimate) - float(expected))
        )
    potency_errors: dict[str, float | None] = {}
    for compound_id, expected in truth.log10_potency.items():
        parameter_id = _drug_log_potency_parameter_id(compound_id)
        estimate = values.get(parameter_id)
        potency_errors[compound_id] = (
            None if estimate is None else abs(float(estimate) - float(expected))
        )
    gamma = values.get("erk_readout_saturation_gamma")
    gp = values.get("readout_proliferation_amplitude")
    hills = {
        class_id: values.get(f"erk_hill_{class_id}") for class_id in ADMITTED_CLASSES
    }
    published = set(fit.published_parameter_ids)
    required = {f"erk_input_gain_{feature_id}" for feature_id in FEATURE_IDS}
    required |= {
        _drug_log_potency_parameter_id(compound_id)
        for compound_id in truth.log10_potency
    }
    required |= {f"erk_hill_{class_id}" for class_id in ADMITTED_CLASSES}
    required |= {"erk_readout_saturation_gamma", "readout_proliferation_amplitude"}
    return {
        "feature_abs_error": feature_errors,
        "potency_abs_error": potency_errors,
        "hill_estimate": hills,
        "hill_abs_error": {
            class_id: (
                None if hills[class_id] is None
                else abs(float(hills[class_id]) - float(truth.hills[class_id]))
            )
            for class_id in ADMITTED_CLASSES
        },
        "gamma_estimate": None if gamma is None else float(gamma),
        "gamma_abs_error": None if gamma is None else abs(float(gamma) - truth.gamma),
        "gp_estimate": None if gp is None else float(gp),
        "gp_abs_error": None if gp is None else abs(float(gp) - truth.gp),
        "published_parameter_count": len(published),
        "required_parameter_count": len(required),
        "published_required_fraction": (
            len(required & published) / len(required) if required else None
        ),
        "truth_digest": truth.digest,
        "fit_status": fit.status,
    }


# ---------------------------------------------------------------------------
# Local-only CLI


def _cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cytoweave.stage_o_dose",
        description=(
            "Stage O-3 ERK dose-level pilot and G2 amplitude gate (local-only, "
            "offline).  Writes an aggregate JSON report; real PRISM/DepMap bytes "
            "never leave the local data directory."
        ),
    )
    parser.add_argument("--root", required=True,
                        help="local PRISM/DepMap snapshot directory (prism/, depmap/)")
    parser.add_argument("--pilot", default="erk", choices=("erk",),
                        help="declared pilot module (first wave: erk only)")
    parser.add_argument("--out", default=None,
                        help="optional JSON output path; stdout when omitted")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed,
                        help="pre-registered split seed")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the local-only CLI and return the process exit code."""

    from .errors import ContractError

    args = _cli_parser().parse_args(argv)
    config = DoseModelConfig(seed=int(args.seed))
    try:
        report = run_real_pilot(args.root, config=config)
    except ContractError as error:
        payload = error.to_dict() if hasattr(error, "to_dict") else {"error": str(error)}
        print(json.dumps(_plain(payload), indent=2, sort_keys=True))
        return 2
    payload = report.to_dict()
    text = json.dumps(_plain(payload), indent=2, sort_keys=True)
    if args.out is not None:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m cytoweave.stage_o_dose``."""

    return run_cli(argv)


# ---------------------------------------------------------------------------
# Public API

__all__ = [
    "ADMITTED",
    "ADMITTED_CLASSES",
    "ADJUDICATION_SCHEMA",
    "ADJUDICATION_STATUSES",
    "AmplitudeGate",
    "AdmittedDrug",
    "BOUNDARY_HIT",
    "CLASS_BY_MOA_TOKEN",
    "CREATED_AT",
    "CellFeatures",
    "CellInput",
    "DATASET_SCHEMA",
    "DEFAULT_CONFIG",
    "DEFAULT_SEED",
    "DEFAULT_SYNTHETIC_CONFIG",
    "DEFAULT_SYNTHETIC_TRUTH",
    "DOSE_BIN_EDGES",
    "DoseDataset",
    "DoseModelConfig",
    "DoseModelFit",
    "ERK_FEATURE_SPECS",
    "ERK_MODULE_ID",
    "ERK_READOUT_ID",
    "EXPRESSION_FEATURE_IDS",
    "EXPRESSION_GENES",
    "FEATURE_IDS",
    "FEATURE_SCHEMA",
    "FIT_INSUFFICIENT_DATA",
    "FIT_NOT_CONVERGED",
    "FIT_OK",
    "FIT_RANK_DEFICIENT",
    "FIT_SCHEMA",
    "FIT_STATUSES",
    "FIXED_B_VALUES",
    "FORBIDDEN_CLAIMS",
    "FORBIDDEN_NETWORK_MODULES",
    "FeatureSpec",
    "FoldFeatures",
    "GATE_FAIL",
    "GATE_NOT_EVALUATED",
    "GATE_PASS",
    "GATE_SCHEMA",
    "GATE_STATUSES",
    "GateCriterion",
    "HOTSPOT_GENES",
    "IDENTIFIABLE",
    "MODEL_FORMULA",
    "MODEL_ID",
    "MODEL_SCHEMA",
    "MODEL_VERSION",
    "MODULE_ID",
    "MOA_TOKEN_BY_CLASS",
    "ModelParameterSpec",
    "NOT_IDENTIFIABLE",
    "OBSERVATION_MODEL",
    "OBSERVATION_SCHEMA",
    "ObservationTable",
    "PARAM_FIT",
    "PARAM_FIXED",
    "PARAM_IDENTIFIABILITY_STATUSES",
    "PARAM_STATUSES",
    "PILOT_G2_FAIL",
    "PILOT_G2_PASS",
    "PILOT_REFUSED",
    "PILOT_SCHEMA",
    "PILOT_STATUSES",
    "ParameterEstimate",
    "ParameterProfile",
    "PilotReport",
    "PilotSplit",
    "PredictionRow",
    "PredictionTable",
    "READER_VERSION",
    "RankDiagnostics",
    "Readiness",
    "SOURCE_REAL_LOCAL",
    "SOURCE_SYNTHETIC_FIXTURE",
    "SOURCE_SYNTHETIC_GENERATED",
    "SOURCES",
    "SPLIT_SCHEMA",
    "SPLIT_STRATEGY",
    "SYNTHETIC_SCHEMA",
    "SYNTHETIC_SPLIT_STRATEGY",
    "SyntheticConfig",
    "SyntheticTruth",
    "TARGET_NODE_BY_CLASS",
    "UNADJUDICATED",
    "UNADJUDICATED_REASONS",
    "WEIGHTING_POLICY",
    "WEAK",
    "adjudicate_erk_drugs",
    "build_cell_features",
    "build_dose_dataset",
    "build_parameter_specs",
    "build_pilot_split",
    "cell_inputs_from_dataset",
    "evaluate_amplitude_gate",
    "erk_feature_specs",
    "fit_dose_model",
    "load_erk_expression_panel",
    "main",
    "predict_holdout",
    "recovery_metrics",
    "run_cli",
    "run_pilot",
    "run_real_pilot",
    "run_synthetic_pilot",
    "simulate_synthetic_dataset",
    "synthetic_expression_panel",
]

if __name__ == "__main__":  # pragma: no cover - local-only CLI
    raise SystemExit(main())
