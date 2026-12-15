"""Stage O-3b-3 two-arm amplitude-revision fit (node-level ERK solver).

Design authority: ``docs/design/stage-o-3b-amplitude-revision.md`` §1 (the
per-node ERK solver, the drug-level effective maximum inhibition ``e_j``, the
shared log2 read-out amplitude ``G`` and the requirement that an independent
target-inhibition anchor is needed to separate ``G * e_j``), §1.2 (two-arm
constraints: identical fixed node scales, ``BRAF`` expression coefficient
exactly zero, no cell-id parameter, no per-drug intercept, no per-cell scale,
no death term, positive log2 fold changes retained) and §4 (the O-3b-3
acceptance: weighted Huber on the training side, data Jacobian excluding the
ridge, a multi-start comparison of parameters and predictions, a
Huber-consistent profile and a cell-block bootstrap, boundary/open/no-platform
and rank refusals, and a low-dose counterexample).

What this module is
-------------------
The revision replaces O-3's one shared inhibition scalar with the O-3b-2
node-level ERK steady state (:mod:`cytoweave.stage_o_erk_solver`).  Every
declared ERK node activity is a bounded fraction in ``[0, 1]``; a RAF
inhibitor multiplies only the RAF production/activation term and a MEK
inhibitor only the MEK term, so the two drug classes have genuinely different
predicted dose shapes instead of the old identical high-dose limit.

The declared model is::

    # O-2 declared measurement -> bounded drive transform (fixed, not fitted)
    transform_expression = 1 / (1 + exp(-z))          # z = train-fold z-score
    transform_hotspot    = 1[hotspot]                 # 0 or 1
    activity_k           = INPUT_ACTIVITY_SCALE * transform_k
    activity_braf_expression = 0                       # design §1.2 fixed zero

    # O-3b-2 node state (fixed unit edge stoichiometry, no dimer background)
    RAS  = clip(EGFR + KRAS_hotspot + NRAS_hotspot)
    RAFp = clip(RAS + BRAF_hotspot + 0 * BRAF_expression + RAF1_expression)
    RAF  = RAFp * (1 - e_j * q_j(d))                    # only for RAF drugs
    MEKp = clip(RAF + MAP2K1_expression)
    MEK  = MEKp * (1 - e_j * q_j(d))                    # only for MEK drugs
    ERK  = clip(MEK + MAPK1_expression + MAPK3_expression
                - gamma * DUSP6)
    DUSP6 = clip(ERK + DUSP6_expression)
    q_j(d) = d / (K_j + d),   h = 1 fixed
    yhat = G * (ERK(d) - ERK(0))

What is *estimated* (and what is not)
-------------------------------------
* ``G`` (``g_p``) - the shared log2 read-out amplitude, one scalar for both
  arms.  It is identified because the anchored ``e_j`` of arm B removes the
  ``G * e_j`` product degeneracy.
* ``gamma`` - the shared DUSP6 negative-feedback gain, the O-2 registry's
  fitted ``erk_dusp6_feedback_gain`` parameter (registry bounds are honoured).
* ``log10_potency_by_drug`` - one log10(micro-molar) potency ``log10 K_j`` per
  admitted chemical entity, the O-2 registry's per-drug
  ``drug_log_potency_*`` parameter (registry bounds when declared).
* ``e_j`` is **not** estimated.  Arm A fixes it at the historical complete
  inhibition value ``1``; arm B fixes it at the verified independent anchor's
  measured maximal inhibition fraction (the contract's
  ``fixed_parameters=(("e_j", "anchor_pinned_independent_target_inhibition"),)``).
  Without that anchor ``G * e_j`` is not separable and arm B is
  ``NOT_TESTABLE`` - the design's stop, never an invented complete inhibition.
* The cell-input mapping is the O-2 declared fixed transform with one declared
  fixed input scale.  It is identical in both arms (design §1.2 "identical
  fixed node scales"), so the A/B comparison refits pharmacology only and never
  refits biology.  ``BRAF``'s expression coefficient is exactly zero and
  ``hill_by_class`` is exactly ``1`` (design §1.1).  The contract's frozen
  algorithmic declaration is reconciled explicitly through
  :data:`CONTRACT_PARAMETER_COVERAGE` and
  :func:`verify_contract_algorithm_alignment`.

Fitting and refusals
--------------------
The training objective is the declared shared weighted Huber loss
``sum_i w_i rho_delta(y_i - yhat_i) + ridge``; each ``(cell, drug)`` curve
carries equal total weight and every finite observation inside a curve equal
weight (the contract's frozen mask, all positive *and* negative fold changes
retained, missing values dropped and never imputed in the score).  The fit is
an IRLS-outer / bounded-least-squares-inner solve; the reported data
information matrix ``J_data^T W J_data`` is built from the data Jacobian only
(the ridge rows are excluded).  Three deterministic starts are compared on
cost, parameters and predictions.  A fit is *refused* (never silently scored)
when a parameter lands on a bound, when a Huber-consistent profile is open,
when a drug's training doses cannot reach a plateau (``q_max < 1/2``), when the
data information matrix is rank deficient, or when the starts disagree.  All
arithmetic is unrounded; weights and residuals are frozen into the digests.

Boundaries
----------
Real PRISM/DepMap bytes are local-only.  This module imports no network module,
never writes outside the caller's paths and performs no gate evaluation (that is
O-3b-4).  The synthetic study builder is self-authored and offline.

Fixed public API: :data:`MODULE_ID`, :data:`FIT_SCHEMA`, :data:`DATASET_SCHEMA`,
:data:`PROFILE_SCHEMA`, :data:`BOOTSTRAP_SCHEMA`, :data:`SYNTHETIC_SCHEMA`,
:data:`CREATED_AT`, :data:`MODEL_ID`, :data:`LOSS_ID`,
:data:`AGGREGATION_ID`, :data:`INPUT_ACTIVITY_SCALE`, :data:`FEATURE_IDS`,
:data:`BRAF_EXPRESSION_INPUT_ID`, :data:`CELL_STATE_FIELD_BY_INPUT`,
:data:`ESTIMATED_PARAMETER_NAMES`, :data:`CONTRACT_PARAMETER_COVERAGE`,
:data:`REFUSAL_CODES`, :data:`FitConfig`, :data:`DEFAULT_CONFIG`,
:class:`ModelParameterSpec`, :func:`build_parameter_specs`,
:func:`verify_contract_algorithm_alignment`, :class:`ModelParameters`,
:class:`FitDrug`, :class:`FitDataset`, :func:`build_fit_dataset`,
:func:`training_potency_references`, :func:`historical_admission`,
:class:`FitDiagnostics`, :class:`ProfilePoint`, :class:`ProfileResult`,
:class:`BootstrapResult`, :class:`ArmFit`, :class:`TwoArmFit`,
:func:`fit_arm`, :func:`fit_two_arms`, :func:`predict_table`,
:func:`predict_vector`, :func:`huber_loss`, :func:`huber_profile_threshold`,
:func:`profile_parameter`, :func:`cell_block_bootstrap`,
:func:`data_information_matrix`, :class:`SyntheticDrug`, :class:`SyntheticSpec`,
:class:`SyntheticTruth`, :class:`SyntheticStudy`, :func:`simulate_synthetic_study`
and :func:`feature_activity_matrix`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from . import stage_o_3b_contract as contract_module
from . import stage_o_data
from . import stage_o_dose as dose_module
from . import stage_o_erk_solver as solver
from . import stage_o_registry as registry
from .errors import ContractError, contract_fail
from .specs import stable_digest


# ---------------------------------------------------------------------------
# Schema identity and declared vocabulary

MODULE_ID = "cytoweave.stage_o_3b_fit"
FIT_SCHEMA = "cytoweave.stage_o.3b_arm_fit/v1"
DATASET_SCHEMA = "cytoweave.stage_o.3b_fit_dataset/v1"
MODEL_SCHEMA = "cytoweave.stage_o.3b_node_erk_model/v1"
PROFILE_SCHEMA = "cytoweave.stage_o.3b_huber_profile/v1"
THRESHOLD_SCHEMA = "cytoweave.stage_o.3b_huber_profile_threshold/v1"
BOOTSTRAP_SCHEMA = "cytoweave.stage_o.3b_cell_block_bootstrap/v1"
SYNTHETIC_SCHEMA = "cytoweave.stage_o.3b_synthetic_study/v1"
CREATED_AT = "2026-12-12"

MODEL_ID = "cytoweave.stage_o.3b_node_erk_huber"
LOSS_ID = "weighted_huber_least_squares"
AGGREGATION_ID = (
    "pooled_weighted_by_curve_no_per_drug_intercept_no_per_cell_parameter"
)

ARM_IDS: tuple[str, ...] = contract_module.ARM_IDS
STATUS_READY = "READY"
STATUS_REFUSED = "REFUSED"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"
FIT_STATUSES: tuple[str, ...] = (STATUS_READY, STATUS_REFUSED, STATUS_NOT_TESTABLE)

PROFILE_IDENTIFIABLE = "IDENTIFIABLE"
PROFILE_WEAK = "WEAK"
PROFILE_OPEN = "NOT_IDENTIFIABLE"
PROFILE_BOUNDARY = "BOUNDARY"
PROFILE_STATUSES: tuple[str, ...] = (
    PROFILE_IDENTIFIABLE,
    PROFILE_WEAK,
    PROFILE_OPEN,
    PROFILE_BOUNDARY,
)

REFUSAL_CODES: tuple[str, ...] = (
    "admission_not_testable",
    "arm_b_not_testable_without_anchor",
    "boundary_hit",
    "data_rank_deficient",
    "insufficient_training_data",
    "multistart_inconsistent",
    "no_plateau",
    "open_profile",
    "optimizer_not_converged",
)

#: The O-2 declared ERK feature order (hotspots then expression proxies).
FEATURE_IDS: tuple[str, ...] = tuple(dose_module.FEATURE_IDS)
FEATURE_SPECS = tuple(dose_module.ERK_FEATURE_SPECS)
#: The declared O-2 ``zscore_bounded_sigmoid`` / ``hotspot_bool`` transform
#: cannot reach the node equations at full scale: the declared fixed input scale
#: keeps the bounded drives in the non-saturated part of the cascade.  It is a
#: structural constant, identical in both arms, never a fitted parameter.
INPUT_ACTIVITY_SCALE = 0.3
BRAF_EXPRESSION_INPUT_ID = "erk_braf_expression_z"
HILL_EXPONENT = solver.OCCUPANCY_HILL_EXPONENT
RAF_DIMER_BACKGROUND = 0.0

#: ``input_id -> ERKCellState`` field (the O-2 mapping's declared destinations).
CELL_STATE_FIELD_BY_INPUT: Mapping[str, str] = MappingProxyType(
    {
        "erk_braf_hotspot": "braf_hotspot_activity",
        "erk_kras_hotspot": "kras_activity",
        "erk_nras_hotspot": "nras_activity",
        "erk_egfr_expression_z": "egfr_activity",
        "erk_braf_expression_z": "braf_expression_activity",
        "erk_raf1_expression_z": "raf1_expression_activity",
        "erk_map2k1_expression_z": "map2k1_expression_activity",
        "erk_mapk1_expression_z": "mapk1_expression_activity",
        "erk_mapk3_expression_z": "mapk3_expression_activity",
        "erk_dusp6_expression_z": "dusp6_expression_activity",
    }
)

#: Declared names of the contract's frozen algorithm declaration and how this
#: node-level revision consumes each one.  This is the explicit reconciliation
#: between O-3b-1's generic algorithmic text and O-3b-2's node-level model.
CONTRACT_PARAMETER_COVERAGE: Mapping[str, str] = MappingProxyType(
    {
        "b_features": "fixed_declared_o2_input_mapping_not_estimated",
        "g_p": "estimated_shared_readout_amplitude",
        "gamma": "estimated_erk_dusp6_feedback_gain",
        "hill_by_class": "fixed_by_design_at_one",
        "log10_potency_by_drug": "estimated_drug_log10_potency",
    }
)

#: The estimated parameters this module owns (the contract's declared names).
ESTIMATED_PARAMETER_NAMES: tuple[str, ...] = (
    "g_p",
    "gamma",
    "log10_potency_by_drug",
)

_MIN_WEIGHT = 1e-12
_MIN_STD = 1e-12
_RIDGE_DEFAULT = 1e-8


_FAIL = partial(
    contract_fail, stage="schema", object_ref=("stage_o_3b_fit",)
)


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    pointer = path if path.startswith("/") else f"/{path}"
    _FAIL(code, pointer, expected, actual, remedy=remedy)


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(
        character in value for character in "\t\r\n"
    ):
        _wrong("E-SCHEMA-001", path, "a non-empty single-line string", value)
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _wrong("E-SCHEMA-001", path, "a finite number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-NUM-001", path, "a finite number", value)
    return number


def _positive(value: Any, path: str) -> float:
    number = _number(value, path)
    if number <= 0.0:
        _wrong("E-NUM-001", path, "a positive number", number)
    return number


def _non_negative(value: Any, path: str) -> float:
    number = _number(value, path)
    if number < 0.0:
        _wrong("E-NUM-001", path, "a non-negative number", number)
    return number


def _fraction(value: Any, path: str) -> float:
    number = _number(value, path)
    if not 0.0 <= number <= 1.0:
        _wrong("E-NUM-001", path, "a value in [0, 1]", number)
    return number


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _wrong("E-SCHEMA-001", path, "an integer", type(value).__name__)
    if value < minimum:
        _wrong("E-NUM-001", path, f"an integer >= {minimum}", value)
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", type(value).__name__)
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        _wrong("E-SCHEMA-001", path, "a lowercase SHA-256 digest", value)
    return value


def _array_digest(array: np.ndarray) -> str:
    frozen = np.ascontiguousarray(array, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(frozen.shape).encode("ascii"))
    digest.update(b"|")
    digest.update(frozen.tobytes())
    return digest.hexdigest()


def _rng(seed: int, *parts: str) -> np.random.Generator:
    payload = "|".join(("o3b_fit", str(seed)) + tuple(parts)).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(entropy))


# Import-time integrity of the declared feature mapping.
if set(FEATURE_IDS) != set(CELL_STATE_FIELD_BY_INPUT):
    _wrong("E-MAP-001", "features/cell_state_fields",
           "one destination field per declared O-2 ERK input",
           sorted(set(FEATURE_IDS) ^ set(CELL_STATE_FIELD_BY_INPUT)))


# ---------------------------------------------------------------------------
# Pre-registered fit configuration


@dataclass(frozen=True)
class FitConfig:
    """Pre-registered O-3b-3 fit configuration (locked before any unseal)."""

    seed: int = 20261212
    huber_delta: float = 0.5
    ridge: float = _RIDGE_DEFAULT
    irls_iterations: int = 4
    max_nfev: int = 400
    solver_tolerance: float = 1e-6
    n_starts: int = 3
    multistart_cost_rtol: float = 1e-3
    multistart_prediction_rtol: float = 1e-2
    boundary_fraction: float = 1e-3
    rank_relative_threshold: float = 1e-8
    minimum_plateau_occupancy: float = 0.5
    profile_grid: int = 9
    profile_max_nfev: int = 80
    profile_quantile: float = 0.95
    profile_weak_width_fraction: float = 0.25
    bootstrap_replicates: int = 20
    bootstrap_seed: int = 20261213
    bootstrap_max_nfev: int = 120
    inner_fraction: float = contract_module.DEFAULT_INNER_FRACTION
    development_inner_fraction: float = contract_module.DEVELOPMENT_INNER_FRACTION
    multistart_parameter_rtol: float = 5e-2

    def __post_init__(self) -> None:
        _integer(self.seed, "config/seed")
        delta = _positive(self.huber_delta, "config/huber_delta")
        object.__setattr__(self, "huber_delta", delta)
        object.__setattr__(self, "ridge", _non_negative(self.ridge, "config/ridge"))
        _integer(self.irls_iterations, "config/irls_iterations", minimum=1)
        _integer(self.max_nfev, "config/max_nfev", minimum=10)
        tolerance = _positive(self.solver_tolerance, "config/solver_tolerance")
        if tolerance > 1e-1:
            _wrong("E-NUM-001", "config/solver_tolerance", "a value <= 0.1", tolerance)
        _integer(self.n_starts, "config/n_starts", minimum=1)
        for name in (
            "multistart_cost_rtol",
            "multistart_prediction_rtol",
            "multistart_parameter_rtol",
            "rank_relative_threshold",
        ):
            _positive(getattr(self, name), f"config/{name}")
        _fraction(self.boundary_fraction, "config/boundary_fraction")
        _fraction(self.minimum_plateau_occupancy,
                  "config/minimum_plateau_occupancy")
        _integer(self.profile_grid, "config/profile_grid")
        if 0 < self.profile_grid < 3:
            _wrong("E-NUM-001", "config/profile_grid",
                   "0 (disabled) or an integer >= 3", self.profile_grid)
        _integer(self.profile_max_nfev, "config/profile_max_nfev", minimum=10)
        _fraction(self.profile_quantile, "config/profile_quantile")
        _positive(self.profile_weak_width_fraction,
                  "config/profile_weak_width_fraction")
        _integer(self.bootstrap_replicates, "config/bootstrap_replicates")
        _integer(self.bootstrap_seed, "config/bootstrap_seed")
        _integer(self.bootstrap_max_nfev, "config/bootstrap_max_nfev", minimum=10)
        fraction = _fraction(self.inner_fraction, "config/inner_fraction")
        if not (
            contract_module.MIN_INNER_FRACTION
            <= fraction
            <= contract_module.MAX_INNER_FRACTION
        ):
            _wrong("E-NUM-001", "config/inner_fraction",
                   f"a value in [{contract_module.MIN_INNER_FRACTION}, "
                   f"{contract_module.MAX_INNER_FRACTION}]", fraction)
        object.__setattr__(self, "inner_fraction", fraction)
        _fraction(self.development_inner_fraction,
                  "config/development_inner_fraction")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "huber_delta": self.huber_delta,
            "ridge": self.ridge,
            "irls_iterations": self.irls_iterations,
            "max_nfev": self.max_nfev,
            "solver_tolerance": self.solver_tolerance,
            "n_starts": self.n_starts,
            "multistart_cost_rtol": self.multistart_cost_rtol,
            "multistart_prediction_rtol": self.multistart_prediction_rtol,
            "boundary_fraction": self.boundary_fraction,
            "rank_relative_threshold": self.rank_relative_threshold,
            "minimum_plateau_occupancy": self.minimum_plateau_occupancy,
            "profile_grid": self.profile_grid,
            "profile_max_nfev": self.profile_max_nfev,
            "profile_quantile": self.profile_quantile,
            "profile_weak_width_fraction": self.profile_weak_width_fraction,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_seed": self.bootstrap_seed,
            "bootstrap_max_nfev": self.bootstrap_max_nfev,
            "inner_fraction": self.inner_fraction,
            "development_inner_fraction": self.development_inner_fraction,
            "multistart_parameter_rtol": self.multistart_parameter_rtol,
        }

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())


DEFAULT_CONFIG = FitConfig()


# ---------------------------------------------------------------------------
# Parameter declarations


@dataclass(frozen=True)
class ModelParameterSpec:
    """One declared model parameter with its owner, unit, role and disposition."""

    parameter_id: str
    contract_name: str
    owner: str
    unit: str
    role: str
    bounds: tuple[float, float]
    fixed_value: float | None
    estimated: bool
    declaration: str

    def __post_init__(self) -> None:
        for name in ("parameter_id", "contract_name", "owner", "unit", "role",
                     "declaration"):
            _text(getattr(self, name), f"spec/{name}")
        if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
            _wrong("E-SCHEMA-001", f"spec/{self.parameter_id}/bounds",
                   "(lower, upper)", self.bounds)
        lower = _number(self.bounds[0], f"spec/{self.parameter_id}/bounds/lower")
        upper = _number(self.bounds[1], f"spec/{self.parameter_id}/bounds/upper")
        if not lower < upper and not (
            self.estimated is False
            and self.fixed_value is not None
            and lower == upper == float(self.fixed_value)
        ):
            _wrong("E-NUM-001", f"spec/{self.parameter_id}/bounds", "lower < upper",
                   (lower, upper))
        object.__setattr__(self, "bounds", (lower, upper))
        if self.fixed_value is not None:
            value = _number(self.fixed_value, f"spec/{self.parameter_id}/fixed_value")
            if not lower <= value <= upper:
                _wrong("E-NUM-001", f"spec/{self.parameter_id}/fixed_value",
                       "a value within the bounds", (value, self.bounds))
            object.__setattr__(self, "fixed_value", value)
        _boolean(self.estimated, f"spec/{self.parameter_id}/estimated")
        if self.estimated and self.fixed_value is not None:
            _wrong("E-SCHEMA-001", f"spec/{self.parameter_id}",
                   "an estimated parameter has no fixed value", self.fixed_value)
        if not self.estimated and self.fixed_value is None:
            _wrong("E-SCHEMA-001", f"spec/{self.parameter_id}",
                   "a fixed parameter declares its value", None)

    @property
    def lower(self) -> float:
        return self.bounds[0]

    @property
    def upper(self) -> float:
        return self.bounds[1]

    @property
    def span(self) -> float:
        return self.upper - self.lower

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_id": self.parameter_id,
            "contract_name": self.contract_name,
            "owner": self.owner,
            "unit": self.unit,
            "role": self.role,
            "bounds": list(self.bounds),
            "fixed_value": self.fixed_value,
            "estimated": self.estimated,
            "declaration": self.declaration,
        }


def _registry_bounds(parameter_id: str, default: tuple[float, float]) -> tuple[float, float]:
    parameter = registry.PARAMETER_MAP.get(parameter_id)
    if parameter is None or parameter.bounds is None:
        return default
    return tuple(parameter.bounds)


def _drug_log_potency_parameter_id(compound_id: str) -> str:
    token = "".join(
        character.lower() if character.isalnum() else "_" for character in compound_id
    )
    return f"drug_log_potency_{token}"


def build_parameter_specs(
    drugs: Sequence[FitDrug],
    *,
    arm_id: str,
    config: FitConfig = DEFAULT_CONFIG,
) -> tuple[ModelParameterSpec, ...]:
    """Return the declared parameter list of one arm (estimated and fixed)."""

    if arm_id not in ARM_IDS:
        _wrong("E-SCHEMA-001", "specs/arm_id", list(ARM_IDS), arm_id)
    specs: list[ModelParameterSpec] = []
    for input_id in FEATURE_IDS:
        if input_id == BRAF_EXPRESSION_INPUT_ID:
            fixed = 0.0
            declaration = "design_1_2_braf_expression_coefficient_exactly_zero"
        else:
            fixed = INPUT_ACTIVITY_SCALE
            declaration = "design_1_2_identical_fixed_o2_input_mapping"
        specs.append(
            ModelParameterSpec(
                parameter_id=f"b_{input_id}",
                contract_name="b_features",
                owner="b_features",
                unit="dimensionless",
                role="input_sensitivity",
                bounds=(0.0, INPUT_ACTIVITY_SCALE),
                fixed_value=fixed,
                estimated=False,
                declaration=declaration,
            )
        )
    for drug in drugs:
        if arm_id == "A":
            fixed = 1.0
            declaration = "arm_a_historical_complete_inhibition"
        else:
            if drug.e_max_b is None:
                _wrong(
                    "E-EVIDENCE-001",
                    f"specs/e_j/{drug.compound_id}",
                    "an anchored effective maximum inhibition for arm B",
                    None,
                    remedy="Without an independent anchor G*e_j is not separable.",
                )
            fixed = drug.e_max_b
            declaration = "arm_b_anchor_pinned_independent_target_inhibition"
        specs.append(
            ModelParameterSpec(
                parameter_id=f"e_{drug.compound_id}",
                contract_name="e_j",
                owner="e_j",
                unit="dimensionless",
                role="effective_maximum_inhibition",
                bounds=(0.0, 1.0),
                fixed_value=fixed,
                estimated=False,
                declaration=declaration,
            )
        )
    specs.append(
        ModelParameterSpec(
            parameter_id="g_p",
            contract_name="g_p",
            owner="g_p",
            unit="log2_fold_change_per_erk_activity",
            role="readout_amplitude",
            bounds=_registry_bounds(
                solver.READOUT_AMPLITUDE_PARAMETER_ID, (0.0, 10.0)
            ),
            fixed_value=None,
            estimated=True,
            declaration="estimated_shared_readout_amplitude",
        )
    )
    specs.append(
        ModelParameterSpec(
            parameter_id=solver.FEEDBACK_PARAMETER_ID,
            contract_name="gamma",
            owner="gamma",
            unit="dimensionless",
            role="module_net_gain",
            bounds=_registry_bounds(solver.FEEDBACK_PARAMETER_ID, (0.0, 10.0)),
            fixed_value=None,
            estimated=True,
            declaration="estimated_shared_dusp6_feedback_gain",
        )
    )
    specs.append(
        ModelParameterSpec(
            parameter_id="drug_hill_exponent",
            contract_name="hill_by_class",
            owner="hill_by_class",
            unit="dimensionless",
            role="drug_hill_exponent",
            bounds=(HILL_EXPONENT, HILL_EXPONENT),
            fixed_value=HILL_EXPONENT,
            estimated=False,
            declaration="design_1_1_fixed_hill_exponent_at_one",
        )
    )
    for drug in drugs:
        parameter_id = _drug_log_potency_parameter_id(drug.compound_id)
        specs.append(
            ModelParameterSpec(
                parameter_id=parameter_id,
                contract_name="log10_potency_by_drug",
                owner="log10_potency_by_drug",
                unit="log10(uM)",
                role="drug_log_potency",
                bounds=_registry_bounds(parameter_id, (-6.0, 2.0)),
                fixed_value=None,
                estimated=True,
                declaration="estimated_drug_log10_potency",
            )
        )
    return tuple(specs)


def verify_contract_algorithm_alignment(arms: contract_module.ArmPair) -> tuple[str, ...]:
    """Return violations between the frozen contract algorithm and this model.

    The contract's declared loss/aggregation/e-rule strings and the union of its
    estimated parameter names must be covered by :data:`CONTRACT_PARAMETER_COVERAGE`.
    """

    if not isinstance(arms, contract_module.ArmPair):
        _wrong("E-SCHEMA-001", "alignment/arms", "an ArmPair", type(arms).__name__)
    violations: list[str] = []
    for arm in arms.arms:
        if arm.algorithm.loss != LOSS_ID:
            violations.append(f"loss_{arm.arm_id}:{arm.algorithm.loss}")
        if arm.algorithm.aggregation != AGGREGATION_ID:
            violations.append(f"aggregation_{arm.arm_id}:{arm.algorithm.aggregation}")
        expected_e = (
            "fixed_complete_inhibition"
            if arm.arm_id == "A"
            else "anchored_maximum_inhibition"
        )
        if arm.algorithm.e_rule != expected_e:
            violations.append(f"e_rule_{arm.arm_id}:{arm.algorithm.e_rule}")
        unknown = set(arm.algorithm.estimated_parameters) - set(
            CONTRACT_PARAMETER_COVERAGE
        )
        violations.extend(f"uncovered_contract_parameter:{name}" for name in sorted(unknown))
    missing = set(CONTRACT_PARAMETER_COVERAGE) - set(
        arms.arms[0].algorithm.estimated_parameters
    )
    violations.extend(f"unused_coverage_entry:{name}" for name in sorted(missing))
    return tuple(sorted(violations))


@dataclass(frozen=True)
class ModelParameters:
    """One arm's fitted parameters (``e_j`` fixed by the arm rule)."""

    schema: str
    arm_id: str
    g_p: float
    feedback_gain: float
    log10_potency: Mapping[str, float]
    e_max: Mapping[str, float]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != MODEL_SCHEMA:
            _wrong("E-SCHEMA-001", "parameters/schema", MODEL_SCHEMA, self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "parameters/arm_id", list(ARM_IDS), self.arm_id)
        gain = _non_negative(self.g_p, "parameters/g_p")
        object.__setattr__(self, "g_p", gain)
        feedback = _non_negative(self.feedback_gain, "parameters/feedback_gain")
        object.__setattr__(self, "feedback_gain", feedback)
        if not isinstance(self.log10_potency, Mapping) or not self.log10_potency:
            _wrong("E-SCHEMA-001", "parameters/log10_potency",
                   "a non-empty compound -> log10(uM) mapping", None)
        if not isinstance(self.e_max, Mapping) or not self.e_max:
            _wrong("E-SCHEMA-001", "parameters/e_max",
                   "a non-empty compound -> e_j mapping", None)
        if set(self.log10_potency) != set(self.e_max):
            _wrong("E-MAP-001", "parameters/drugs",
                   "one e_j and one potency per admitted compound",
                   sorted(set(self.log10_potency) ^ set(self.e_max)))
        potencies: dict[str, float] = {}
        for compound_id in sorted(self.log10_potency):
            potencies[compound_id] = _number(
                self.log10_potency[compound_id], f"parameters/log10_potency/{compound_id}"
            )
        e_values: dict[str, float] = {}
        for compound_id in sorted(self.e_max):
            fraction = _number(self.e_max[compound_id],
                               f"parameters/e_max/{compound_id}")
            if not 0.0 < fraction <= 1.0:
                _wrong("E-NUM-001", f"parameters/e_max/{compound_id}",
                       "a value in (0, 1]", fraction)
            e_values[compound_id] = fraction
        object.__setattr__(self, "log10_potency",
                           MappingProxyType(dict(potencies)))
        object.__setattr__(self, "e_max", MappingProxyType(dict(e_values)))
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "g_p": self.g_p,
            "feedback_gain": self.feedback_gain,
            "log10_potency": dict(self.log10_potency),
            "e_max": dict(self.e_max),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload


# ---------------------------------------------------------------------------
# Fit dataset: contract consumption, admission, observations and features


@dataclass(frozen=True)
class FitDrug:
    """One admitted RAF/MEK chemical entity of the revision fit."""

    compound_id: str
    name: str
    drug_class: str
    target_node: str
    e_max_b: float | None
    anchor_id: str | None
    potency_reference_uM: float | None
    doses_uM: tuple[float, ...]
    n_train_cells: int
    n_train_observations: int
    n_holdout_cells: int
    n_holdout_observations: int

    def __post_init__(self) -> None:
        _text(self.compound_id, "drug/compound_id")
        _text(self.name, "drug/name")
        if self.drug_class not in contract_module.ADMITTED_DRUG_CLASSES:
            _wrong("E-MAP-001", "drug/drug_class",
                   list(contract_module.ADMITTED_DRUG_CLASSES), self.drug_class)
        expected_node = contract_module.TARGET_NODE_BY_CLASS[self.drug_class]
        if self.target_node != expected_node:
            _wrong("E-MAP-001", "drug/target_node", expected_node, self.target_node)
        if self.e_max_b is not None:
            fraction = _number(self.e_max_b, f"drug/{self.compound_id}/e_max_b")
            if not 0.0 < fraction <= 1.0:
                _wrong("E-NUM-001", f"drug/{self.compound_id}/e_max_b",
                       "a value in (0, 1]", fraction)
            object.__setattr__(self, "e_max_b", fraction)
        if self.potency_reference_uM is not None:
            object.__setattr__(
                self, "potency_reference_uM",
                _positive(self.potency_reference_uM,
                          f"drug/{self.compound_id}/potency_reference_uM"),
            )
        if not isinstance(self.doses_uM, tuple) or not self.doses_uM:
            _wrong("E-SCHEMA-001", f"drug/{self.compound_id}/doses_uM",
                   "a non-empty dose tuple", self.doses_uM)
        doses = tuple(sorted({_positive(dose, "drug/doses_uM")
                              for dose in self.doses_uM}))
        object.__setattr__(self, "doses_uM", doses)
        for name in (
            "n_train_cells",
            "n_train_observations",
            "n_holdout_cells",
            "n_holdout_observations",
        ):
            _integer(getattr(self, name), f"drug/{self.compound_id}/{name}")

    @property
    def anchored(self) -> bool:
        return self.e_max_b is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "drug_class": self.drug_class,
            "target_node": self.target_node,
            "e_max_b": self.e_max_b,
            "anchor_id": self.anchor_id,
            "potency_reference_uM": self.potency_reference_uM,
            "doses_uM": list(self.doses_uM),
            "n_train_cells": self.n_train_cells,
            "n_train_observations": self.n_train_observations,
            "n_holdout_cells": self.n_holdout_cells,
            "n_holdout_observations": self.n_holdout_observations,
        }


@dataclass(frozen=True, eq=False)
class FitDataset:
    """The frozen O-3b-3 fit dataset: contract side, admission, folds, features."""

    schema: str
    profile: str
    synthetic_only: bool
    network_used: bool
    snapshot_digest: str
    dataset_digest: str
    split_digest: str
    candidate_window_digest: str
    anchor_table_digest: str | None
    arms_digest: str
    admission_status: str
    admission_reasons: tuple[str, ...]
    arm_b_testable: bool
    historyal_arm_a_only: bool
    split: contract_module.SealedInnerSplit
    arms: contract_module.ArmPair
    drugs: tuple[FitDrug, ...]
    features: dose_module.FoldFeatures
    train: dose_module.ObservationTable
    holdout: dose_module.ObservationTable
    coverage: Mapping[str, Any]
    config_digest: str
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != DATASET_SCHEMA:
            _wrong("E-SCHEMA-001", "dataset/schema", DATASET_SCHEMA, self.schema)
        if self.profile not in contract_module.PROFILES:
            _wrong("E-SCHEMA-001", "dataset/profile",
                   list(contract_module.PROFILES), self.profile)
        _sha256(self.snapshot_digest, "dataset/snapshot_digest")
        _sha256(self.dataset_digest, "dataset/dataset_digest")
        _sha256(self.split_digest, "dataset/split_digest")
        _sha256(self.candidate_window_digest, "dataset/candidate_window_digest")
        if self.anchor_table_digest is not None:
            _sha256(self.anchor_table_digest, "dataset/anchor_table_digest")
        _sha256(self.arms_digest, "dataset/arms_digest")
        _boolean(self.synthetic_only, "dataset/synthetic_only")
        if self.network_used is not False:
            _wrong("E-SCHEMA-001", "dataset/network_used", False, self.network_used,
                   remedy="Stage O-3b is offline/local-only.")
        if self.admission_status not in (STATUS_READY, STATUS_NOT_TESTABLE):
            _wrong("E-SCHEMA-001", "dataset/admission_status",
                   [STATUS_READY, STATUS_NOT_TESTABLE], self.admission_status)
        _boolean(self.arm_b_testable, "dataset/arm_b_testable")
        _boolean(self.historyal_arm_a_only, "dataset/historical_arm_a_only")
        if self.arm_b_testable and self.historyal_arm_a_only:
            _wrong("E-CLAIM-001", "dataset/arm_modes",
                   "a testable arm B is never the historical A-only mode", None)
        if not isinstance(self.split, contract_module.SealedInnerSplit):
            _wrong("E-SCHEMA-001", "dataset/split", "a SealedInnerSplit", None)
        if not isinstance(self.arms, contract_module.ArmPair):
            _wrong("E-SCHEMA-001", "dataset/arms", "an ArmPair", None)
        if self.arms.split_digest != self.split.digest:
            _wrong("E-REF-001", "dataset/arms/split_digest", self.split.digest,
                   self.arms.split_digest)
        if not isinstance(self.features, dose_module.FoldFeatures):
            _wrong("E-SCHEMA-001", "dataset/features", "a FoldFeatures", None)
        if not isinstance(self.train, dose_module.ObservationTable) or not isinstance(
            self.holdout, dose_module.ObservationTable
        ):
            _wrong("E-SCHEMA-001", "dataset/tables", "ObservationTable folds", None)
        drug_ids = tuple(sorted(drug.compound_id for drug in self.drugs))
        if drug_ids != tuple(drug.compound_id for drug in self.drugs):
            _wrong("E-MAP-001", "dataset/drugs", "ascending compound ids", drug_ids)
        for table, label, cells in (
            (self.train, "train", set(self.split.revision_fit_cell_ids)),
            (self.holdout, "holdout", set(self.split.revision_sealed_cell_ids)),
        ):
            unknown_cells = set(table.cell_ids) - cells
            if unknown_cells:
                _wrong("E-SPLIT-001", f"dataset/{label}/cell_ids",
                       "cells of the declared revision fold",
                       sorted(unknown_cells))
            unknown_drugs = set(table.compound_ids) - set(drug_ids)
            if unknown_drugs:
                _wrong("E-MAP-001", f"dataset/{label}/compound_ids",
                       list(drug_ids), sorted(unknown_drugs))
        if not isinstance(self.coverage, Mapping):
            _wrong("E-SCHEMA-001", "dataset/coverage", "a mapping", None)
        object.__setattr__(self, "coverage", MappingProxyType(dict(self.coverage)))
        _sha256(self.config_digest, "dataset/config_digest")
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    @property
    def admitted_drug_ids(self) -> tuple[str, ...]:
        return tuple(drug.compound_id for drug in self.drugs)

    def drug(self, compound_id: str) -> FitDrug:
        for item in self.drugs:
            if item.compound_id == compound_id:
                return item
        _wrong("E-REF-001", "dataset/drug", "an admitted compound id", compound_id)

    def e_max_for_arm(self, arm_id: str) -> Mapping[str, float]:
        if arm_id == "A":
            return MappingProxyType({drug.compound_id: 1.0 for drug in self.drugs})
        if not self.arm_b_testable:
            _wrong(
                "E-EVIDENCE-001",
                "dataset/e_max_for_arm",
                "a testable arm B with an independent anchor per drug",
                None,
                remedy="Arm B is NOT_TESTABLE without an independent anchor.",
            )
        return MappingProxyType(
            {drug.compound_id: float(drug.e_max_b) for drug in self.drugs}
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile": self.profile,
            "synthetic_only": self.synthetic_only,
            "network_used": self.network_used,
            "snapshot_digest": self.snapshot_digest,
            "dataset_digest": self.dataset_digest,
            "split_digest": self.split_digest,
            "candidate_window_digest": self.candidate_window_digest,
            "anchor_table_digest": self.anchor_table_digest,
            "arms_digest": self.arms_digest,
            "admission_status": self.admission_status,
            "admission_reasons": list(self.admission_reasons),
            "arm_b_testable": self.arm_b_testable,
            "historyal_arm_a_only": self.historyal_arm_a_only,
            "split": self.split.digest,
            "arms": self.arms.digest,
            "drugs": [drug.to_dict() for drug in self.drugs],
            "features": self.features.digest,
            "train": self.train.digest,
            "holdout": self.holdout.digest,
            "coverage": dict(self.coverage),
            "config_digest": self.config_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["drugs"] = [drug.to_dict() for drug in self.drugs]
        payload["coverage"] = dict(self.coverage)
        payload["n_train_observations"] = self.train.n_observations
        payload["n_holdout_observations"] = self.holdout.n_observations
        payload["digest"] = self.digest
        return payload


# -- admission -----------------------------------------------------------------


def _selected_conditions(
    dataset: stage_o_data.StageODataset,
) -> dict[str, tuple[stage_o_data.DrugCondition, ...]]:
    grouped: dict[str, list[stage_o_data.DrugCondition]] = defaultdict(list)
    for condition in dataset.table.conditions:
        grouped[condition.compound_id].append(condition)
    return {
        compound_id: contract_module.select_published_curve(tuple(conditions))
        for compound_id, conditions in grouped.items()
    }


def _curve_rows(
    dataset: stage_o_data.StageODataset,
    selected: Mapping[str, tuple[stage_o_data.DrugCondition, ...]],
    admitted: Mapping[str, FitDrug],
    cell_ids: Sequence[str],
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """Select one whole published curve per ``(cell, compound)``, never stitched."""

    table = dataset.table
    cell_index = {cell_id: index for index, cell_id in enumerate(table.cell_ids)}
    blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    for cell_id in sorted(cell_ids):
        row = cell_index.get(cell_id)
        if row is None:
            _wrong("E-REF-001", "curves/cell", "a dataset cell id", cell_id)
        for compound_id in sorted(admitted):
            conditions = selected.get(compound_id, ())
            finite: list[tuple[float, float, str]] = []
            for condition in conditions:
                value = float(
                    table.values[
                        row,
                        table.condition_index(
                            condition.compound_id,
                            condition.screen_id,
                            condition.dose_uM,
                        ),
                    ]
                )
                if math.isfinite(value):
                    finite.append((condition.dose_uM, value, condition.screen_id))
            if not finite:
                exclusions["no_observed_curve"] += 1
                continue
            for dose, value, screen in finite:
                blocks[compound_id].append(
                    {
                        "cell_id": cell_id,
                        "compound_id": compound_id,
                        "drug_class": admitted[compound_id].drug_class,
                        "dose_uM": float(dose),
                        "log2_fold_change": float(value),
                        "screen_id": screen,
                    }
                )
    return blocks, exclusions


def _curve_table(
    rows: Sequence[Mapping[str, Any]],
    drugs: Sequence[FitDrug],
) -> dose_module.ObservationTable:
    """Build an observation table with the declared fair curve weights.

    Every ``(cell, drug)`` curve contributes total weight ``1 / n_curves`` and
    every finite observation inside it equal weight; positive and negative fold
    changes are retained without any sign-based exclusion.
    """

    class_by_compound = {drug.compound_id: drug.drug_class for drug in drugs}
    ordered = sorted(
        rows,
        key=lambda row: (row["cell_id"], row["compound_id"], row["dose_uM"],
                         row["screen_id"]),
    )
    if not ordered:
        return dose_module.ObservationTable(
            schema=dose_module.OBSERVATION_SCHEMA,
            cell_ids=(),
            compound_ids=(),
            drug_classes=(),
            screen_ids=(),
            doses_uM=np.empty(0, dtype=np.float64),
            responses=np.empty(0, dtype=np.float64),
            weights=np.empty(0, dtype=np.float64),
        )
    curve_counts = Counter((row["cell_id"], row["compound_id"]) for row in ordered)
    n_curves = len(curve_counts)
    weights = np.asarray(
        [
            1.0 / (n_curves * curve_counts[(row["cell_id"], row["compound_id"])])
            for row in ordered
        ],
        dtype=np.float64,
    )
    return dose_module.ObservationTable(
        schema=dose_module.OBSERVATION_SCHEMA,
        cell_ids=tuple(row["cell_id"] for row in ordered),
        compound_ids=tuple(row["compound_id"] for row in ordered),
        drug_classes=tuple(class_by_compound[row["compound_id"]] for row in ordered),
        screen_ids=tuple(row["screen_id"] for row in ordered),
        doses_uM=np.asarray([row["dose_uM"] for row in ordered], dtype=np.float64),
        responses=np.asarray(
            [row["log2_fold_change"] for row in ordered], dtype=np.float64
        ),
        weights=weights,
    )


def training_potency_references(
    dataset: stage_o_data.StageODataset,
    *,
    fit_cell_ids: Sequence[str],
) -> Mapping[str, float]:
    """Return a deterministic training-only potency reference per RAF/MEK entity.

    The reference is the observed dose whose training mean ``|log2 fold change|``
    is closest to half of the maximum over the published whole curve: a
    pre-registered, response-aware but holdout-free admission device.  It is
    never an anchor and never pins an absolute amplitude.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "references/dataset", "a StageODataset", None)
    cells = tuple(sorted(set(fit_cell_ids)))
    if not cells:
        _wrong("E-SCHEMA-001", "references/cells", "a non-empty fit cell set", ())
    selected = _selected_conditions(dataset)
    table = dataset.table
    cell_index = {cell_id: index for index, cell_id in enumerate(table.cell_ids)}
    rows = [cell_index[cell_id] for cell_id in cells]
    references: dict[str, float] = {}
    for compound in dataset.compounds:
        drug_class, reasons = contract_module.classify_compound(dataset, compound)
        if drug_class is None or reasons:
            continue
        if compound.compound_id not in set(dataset.splits.drug.train_compounds):
            continue
        conditions = selected.get(compound.compound_id, ())
        if not conditions:
            continue
        by_dose: dict[float, list[float]] = defaultdict(list)
        for condition in conditions:
            column = table.condition_index(
                condition.compound_id, condition.screen_id, condition.dose_uM
            )
            for row in rows:
                value = float(table.values[row, column])
                if math.isfinite(value):
                    by_dose[condition.dose_uM].append(value)
        magnitudes = [
            (dose, abs(float(np.mean(values))))
            for dose, values in sorted(by_dose.items())
            if values
        ]
        if len(magnitudes) < 2:
            continue
        maximum = max(magnitude for _, magnitude in magnitudes)
        if maximum <= 0.0:
            continue
        target = 0.5 * maximum
        reference = min(magnitudes, key=lambda item: (abs(item[1] - target), item[0]))
        references[compound.compound_id] = float(reference[0])
    return MappingProxyType(references)


def _training_statistics(
    dataset: stage_o_data.StageODataset,
    *,
    split: contract_module.SealedInnerSplit,
    compound_id: str,
) -> tuple[int, int, tuple[float, ...], int]:
    """Return ``(n_cells, n_doses, doses, n_observations)`` on the fit side."""

    selected = _selected_conditions(dataset)
    conditions = selected.get(compound_id, ())
    cells = split.revision_fit_cell_ids
    table = dataset.table
    cell_index = {cell_id: index for index, cell_id in enumerate(table.cell_ids)}
    doses: set[float] = set()
    n_cells = 0
    n_observations = 0
    for cell_id in cells:
        row = cell_index[cell_id]
        count = 0
        for condition in conditions:
            value = float(
                table.values[
                    row,
                    table.condition_index(
                        condition.compound_id, condition.screen_id, condition.dose_uM
                    ),
                ]
            )
            if math.isfinite(value):
                count += 1
                doses.add(condition.dose_uM)
        if count:
            n_cells += 1
            n_observations += count
    return n_cells, len(doses), tuple(sorted(doses)), n_observations


def historical_admission(
    dataset: stage_o_data.StageODataset,
    *,
    split: contract_module.SealedInnerSplit,
    candidates: contract_module.DrugCandidateWindow,
    thresholds: contract_module.AdmissionThresholds = contract_module.DEFAULT_THRESHOLDS,
) -> tuple[contract_module.DrugAdmission, ...]:
    """Pure training-only arm-A admission that does not require an anchor.

    The historical arm A fixes ``e_j = 1`` and therefore never needs an
    independent anchor; every other admission floor of the contract is kept.
    Arm B remains ``NOT_TESTABLE`` because it cannot resolve ``G * e_j``.
    """

    if not isinstance(split, contract_module.SealedInnerSplit):
        _wrong("E-SCHEMA-001", "historical/split", "a SealedInnerSplit", None)
    if not isinstance(candidates, contract_module.DrugCandidateWindow):
        _wrong("E-SCHEMA-001", "historical/candidates", "a DrugCandidateWindow", None)
    if not isinstance(thresholds, contract_module.AdmissionThresholds):
        _wrong("E-SCHEMA-001", "historical/thresholds", "an AdmissionThresholds", None)
    admissions: list[contract_module.DrugAdmission] = []
    for candidate in candidates.candidates:
        n_cells, n_doses, doses, n_observations = _training_statistics(
            dataset, split=split, compound_id=candidate.compound_id
        )
        reference = candidate.training_potency_reference_uM
        below = reference is not None and any(dose < reference for dose in doses)
        above = reference is not None and any(dose > reference for dose in doses)
        reasons: list[str] = []
        if reference is None:
            reasons.append("missing_potency_reference")
        if n_cells < thresholds.min_training_cells_per_drug:
            reasons.append("insufficient_training_cells")
        if n_doses < thresholds.min_training_doses_per_drug:
            reasons.append("insufficient_training_doses")
        if thresholds.require_training_dose_each_side_of_k:
            if not below:
                reasons.append("no_training_dose_below_k")
            if not above:
                reasons.append("no_training_dose_above_k")
        ordered = tuple(sorted(set(reasons)))
        admissions.append(
            contract_module.DrugAdmission(
                compound_id=candidate.compound_id,
                drug_class=candidate.drug_class,
                target_node=candidate.target_node,
                anchor_id=candidate.anchor_id or "missing_anchor",
                potency_reference_uM=reference,
                n_training_cells=n_cells,
                n_training_doses=n_doses,
                training_doses_uM=doses,
                n_training_observations=n_observations,
                dose_below_reference=below,
                dose_above_reference=above,
                status="REFUSED" if ordered else "ADMITTED",
                reasons=ordered,
            )
        )
    return tuple(admissions)


_HISTORICAL_REPORT_REASONS: tuple[str, ...] = (
    "insufficient_admitted_drugs",
    "missing_training_curve",
    "zero_width_training_curve",
    "holdout_below_floor",
    "holdout_coverage_incomplete",
)


def _historical_status(
    dataset: stage_o_data.StageODataset,
    *,
    split: contract_module.SealedInnerSplit,
    candidates: contract_module.DrugCandidateWindow,
    admissions: Sequence[contract_module.DrugAdmission],
    thresholds: contract_module.AdmissionThresholds,
) -> tuple[str, tuple[str, ...], contract_module.HoldoutCoverage]:
    coverage = contract_module.holdout_coverage(
        dataset, split=split, candidates=candidates, thresholds=thresholds
    )
    admitted = tuple(item for item in admissions if item.admitted)
    exact_keys = contract_module.training_exact_keys(
        dataset, split=split, admitted=admitted
    )
    reasons: list[str] = []
    if len(admitted) < thresholds.min_admitted_drugs:
        reasons.append("insufficient_admitted_drugs")
    if exact_keys.n_missing_curves:
        reasons.append("missing_training_curve")
    if exact_keys.n_zero_width_curves:
        reasons.append("zero_width_training_curve")
    if not (
        coverage.min_cells_pass
        and coverage.min_drugs_pass
        and coverage.min_observations_pass
    ):
        reasons.append("holdout_below_floor")
    if thresholds.require_complete_holdout_coverage and not coverage.coverage_complete:
        reasons.append("holdout_coverage_incomplete")
    ordered = tuple(sorted(set(reasons)))
    return (
        STATUS_READY if not ordered else STATUS_NOT_TESTABLE,
        ordered,
        coverage,
    )


def _assemble_fit_dataset(
    *,
    dataset: stage_o_data.StageODataset,
    panel: stage_o_data.ExpressionTable,
    profile: str,
    snapshot_digest: str,
    split: contract_module.SealedInnerSplit,
    window: contract_module.DrugCandidateWindow,
    arms: contract_module.ArmPair,
    anchor_table: contract_module.TargetInhibitionAnchorTable | None,
    candidate_admissions: Sequence[contract_module.DrugAdmission],
    admission_status: str,
    admission_reasons: tuple[str, ...],
    coverage: Mapping[str, Any],
    arm_b_testable: bool,
    historical_arm_a_only: bool,
    config: FitConfig,
) -> FitDataset:
    admitted = tuple(item for item in candidate_admissions if item.admitted)
    admitted_ids = tuple(item.compound_id for item in admitted)
    selected = _selected_conditions(dataset)
    admitted_map: dict[str, FitDrug] = {}
    drugs: list[FitDrug] = []
    for admission in sorted(admitted, key=lambda item: item.compound_id):
        candidate = window.candidate(admission.compound_id)
        anchors = anchor_table
        e_max_b = None
        anchor_id = None
        if anchors is not None and candidate.anchored:
            anchor = anchors.anchor_for(candidate.compound_id)
            e_max_b = anchor.e_max
            anchor_id = anchor.anchor_id
        drugs.append(
            FitDrug(
                compound_id=candidate.compound_id,
                name=candidate.name,
                drug_class=candidate.drug_class,
                target_node=candidate.target_node,
                e_max_b=e_max_b,
                anchor_id=anchor_id,
                potency_reference_uM=admission.potency_reference_uM,
                doses_uM=admission.training_doses_uM,
                n_train_cells=admission.n_training_cells,
                n_train_observations=admission.n_training_observations,
                n_holdout_cells=0,
                n_holdout_observations=0,
            )
        )
    for drug in drugs:
        admitted_map[drug.compound_id] = drug
    train_rows, train_exclusions = _curve_rows(
        dataset, selected, admitted_map, split.revision_fit_cell_ids
    )
    holdout_rows, holdout_exclusions = _curve_rows(
        dataset, selected, admitted_map, split.revision_sealed_cell_ids
    )
    train_table = _curve_table(
        [row for rows in train_rows.values() for row in rows], drugs
    )
    holdout_table = _curve_table(
        [row for rows in holdout_rows.values() for row in rows], drugs
    )
    recomputed: list[FitDrug] = []
    for drug in drugs:
        train_subset = list(train_rows.get(drug.compound_id, ()))
        holdout_subset = list(holdout_rows.get(drug.compound_id, ()))
        recomputed.append(
            replace(
                drug,
                doses_uM=tuple(
                    sorted({row["dose_uM"] for row in train_subset})
                    or drug.doses_uM
                ),
                n_train_cells=len({row["cell_id"] for row in train_subset}),
                n_train_observations=len(train_subset),
                n_holdout_cells=len({row["cell_id"] for row in holdout_subset}),
                n_holdout_observations=len(holdout_subset),
            )
        )
    drugs = sorted(recomputed, key=lambda item: item.compound_id)
    if admitted_map and not drugs:
        _wrong("E-NUM-001", "dataset/drugs", "at least one admitted drug", ())
    cell_inputs = dose_module.cell_inputs_from_dataset(dataset, panel)
    features = dose_module.build_cell_features(
        cell_inputs, fit_cell_ids=split.revision_fit_cell_ids
    )
    coverage_payload = {
        "admission_status": admission_status,
        "admission_reasons": list(admission_reasons),
        "n_admitted_drugs": len(drugs),
        "n_train_observations": train_table.n_observations,
        "n_holdout_observations": holdout_table.n_observations,
        "n_train_cells": len(set(train_table.cell_ids)),
        "n_holdout_cells": len(set(holdout_table.cell_ids)),
        "n_train_curves": len(
            {(row["cell_id"], row["compound_id"]) for rows in train_rows.values()
             for row in rows}
        ),
        "n_holdout_curves": len(
            {(row["cell_id"], row["compound_id"]) for rows in holdout_rows.values()
             for row in rows}
        ),
        "curve_exclusions": {
            **{f"train_{key}": int(value) for key, value in train_exclusions.items()},
            **{f"holdout_{key}": int(value) for key, value in holdout_exclusions.items()},
        },
        "admitted_compound_ids": list(admitted_ids),
        "fold_scope": {
            "revision_fit_cells": len(split.revision_fit_cell_ids),
            "revision_sealed_cells": len(split.revision_sealed_cell_ids),
            "outer_sealed_used": False,
        },
        "report_only_holdout_coverage": {
            "n_cells": coverage.n_cells if coverage is not None else 0,
        } if isinstance(coverage, contract_module.HoldoutCoverage) else {},
    }
    return FitDataset(
        schema=DATASET_SCHEMA,
        profile=profile,
        synthetic_only=profile == contract_module.PROFILE_SYNTHETIC,
        network_used=False,
        snapshot_digest=snapshot_digest,
        dataset_digest=dataset.digest,
        split_digest=split.digest,
        candidate_window_digest=window.digest,
        anchor_table_digest=None
        if anchor_table is None
        else anchor_table.digest,
        arms_digest=arms.digest,
        admission_status=admission_status,
        admission_reasons=admission_reasons,
        arm_b_testable=arm_b_testable,
        historyal_arm_a_only=historical_arm_a_only,
        split=split,
        arms=arms,
        drugs=tuple(drugs),
        features=features,
        train=train_table,
        holdout=holdout_table,
        coverage=coverage_payload,
        config_digest=config.digest,
    )


def build_fit_dataset(
    dataset: stage_o_data.StageODataset,
    *,
    panel: stage_o_data.ExpressionTable,
    snapshot_digest: str,
    config: FitConfig = DEFAULT_CONFIG,
    contract: contract_module.StageO3bContract | None = None,
    profile: str | None = None,
    thresholds: contract_module.AdmissionThresholds | None = None,
    potency_reference: Mapping[str, float] | None = None,
) -> FitDataset:
    """Freeze the O-3b-3 fit dataset from the O-1 data layer and O-3b-1 contract.

    With a frozen contract the split, candidate window, anchor table, arm pair,
    thresholds and training-only admission are consumed exactly as frozen: the
    window was built before any sealed-side response was read and no holdout
    observation can enter the fit.  Without a contract (the historical
    arm-A-only mode allowed by the design when no anchor exists) the builder
    carves the same sealed split, freezes an unanchored candidate window and
    runs an arm-A admission that keeps every floor except the anchor.

    The returned :class:`FitDataset` never exposes a response value to the
    arm fit through :attr:`FitDataset.holdout`: the arm fits accept the training
    table only.
    """

    if not isinstance(dataset, stage_o_data.StageODataset):
        _wrong("E-SCHEMA-001", "fit/dataset", "a StageODataset", None)
    if not isinstance(panel, stage_o_data.ExpressionTable):
        _wrong("E-SCHEMA-001", "fit/panel", "an O-1 ExpressionTable", None)
    if not isinstance(config, FitConfig):
        _wrong("E-SCHEMA-001", "fit/config", "a FitConfig", None)
    _sha256(snapshot_digest, "fit/snapshot_digest")
    if contract is not None:
        if not isinstance(contract, contract_module.StageO3bContract):
            _wrong("E-SCHEMA-001", "fit/contract", "a StageO3bContract", None)
        report = contract_module.verify_contract(contract)
        if not report.ok:  # pragma: no cover - frozen contract self-check
            _wrong("E-CLAIM-001", "fit/contract", "an intact frozen contract",
                   list(report.violations))
        profile = contract.profile
        if snapshot_digest != contract.data.digest:
            _wrong("E-REF-001", "fit/snapshot_digest", contract.data.digest,
                   snapshot_digest)
        split = contract.split
        window = contract.candidates
        arms = contract.arms
        anchor_table = contract.anchors
        declared_thresholds = (
            contract.thresholds if thresholds is None else thresholds
        )
        admission = contract_module.admit_candidates(
            contract, dataset, thresholds=declared_thresholds
        )
        admissions = admission.drug_admissions
        status = admission.status
        reasons = admission.reasons
        coverage = admission.holdout_coverage
        arm_b_testable = True
        historical = False
    else:
        if profile is None:
            _wrong("E-SCHEMA-001", "fit/profile",
                   "a declared profile for a historical arm-A dataset", None)
        if profile not in contract_module.PROFILES:
            _wrong("E-SCHEMA-001", "fit/profile",
                   list(contract_module.PROFILES), profile)
        split = contract_module.seal_inner_split_from_dataset(
            dataset,
            source_snapshot_digest=snapshot_digest,
            profile=profile,
            seed=config.seed,
            inner_fraction=config.inner_fraction,
            development_inner_fraction=config.development_inner_fraction,
        )
        references = (
            dict(potency_reference)
            if potency_reference is not None
            else dict(
                training_potency_references(
                    dataset, fit_cell_ids=split.revision_fit_cell_ids
                )
            )
        )
        window = contract_module.build_candidate_window(
            dataset,
            snapshot_digest=snapshot_digest,
            profile=profile,
            potency_reference=references,
            anchors=None,
        )
        arms = contract_module.build_arms(split.digest)
        anchor_table = None
        declared_thresholds = (
            contract_module.DEFAULT_THRESHOLDS if thresholds is None else thresholds
        )
        admissions = historical_admission(
            dataset, split=split, candidates=window, thresholds=declared_thresholds
        )
        status, reasons, coverage = _historical_status(
            dataset,
            split=split,
            candidates=window,
            admissions=admissions,
            thresholds=declared_thresholds,
        )
        arm_b_testable = False
        historical = True
    if not window.candidates:
        _wrong("E-NUM-001", "fit/candidates",
               "at least one frozen RAF/MEK candidate", ())
    return _assemble_fit_dataset(
        dataset=dataset,
        panel=panel,
        profile=profile,
        snapshot_digest=snapshot_digest,
        split=split,
        window=window,
        arms=arms,
        anchor_table=anchor_table,
        candidate_admissions=admissions,
        admission_status=status,
        admission_reasons=tuple(reasons),
        coverage=coverage,
        arm_b_testable=arm_b_testable,
        historical_arm_a_only=historical,
        config=config,
    )


# ---------------------------------------------------------------------------
# Feature -> bounded node drives


def feature_activity_matrix(
    features: dose_module.FoldFeatures,
    cell_ids: Sequence[str],
) -> np.ndarray:
    """Return the declared bounded node activities for ``cell_ids`` (n, 10)."""

    if not isinstance(features, dose_module.FoldFeatures):
        _wrong("E-SCHEMA-001", "activity/features", "a FoldFeatures", None)
    rows: list[tuple[float, ...]] = []
    for cell_id in cell_ids:
        rows.append(features.cell(cell_id).values)
    raw = np.asarray(rows, dtype=np.float64)
    transformed = np.empty_like(raw)
    for column, spec in enumerate(FEATURE_SPECS):
        if spec.feature_kind == "hotspot":
            transformed[:, column] = raw[:, column]
        else:
            transformed[:, column] = 1.0 / (1.0 + np.exp(-raw[:, column]))
    activities = INPUT_ACTIVITY_SCALE * transformed
    braf_column = FEATURE_IDS.index(BRAF_EXPRESSION_INPUT_ID)
    activities[:, braf_column] = 0.0
    return np.clip(activities, 0.0, 1.0)


def _cell_state_from_activities(activities: Sequence[float]) -> solver.ERKCellState:
    values = {
        field: float(activities[FEATURE_IDS.index(input_id)])
        for input_id, field in CELL_STATE_FIELD_BY_INPUT.items()
    }
    return solver.ERKCellState(**values)


# ---------------------------------------------------------------------------
# Vectorised forward map (numerically equivalent to the O-3b-2 solver)


def _clip(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def _solve_fixed_point(
    mek_drive: np.ndarray,
    mapk_drive: np.ndarray,
    dusp6_expression: np.ndarray,
    *,
    feedback_gain: float,
    iterations: int = 96,
) -> np.ndarray:
    """Vectorised bracketed bisection of the declared monotone ERK fixed point."""

    lower = np.zeros_like(mek_drive)
    upper = np.ones_like(mek_drive)
    for _ in range(iterations):
        middle = 0.5 * (lower + upper)
        dusp6 = _clip(middle + dusp6_expression)
        residual = middle - _clip(mek_drive + mapk_drive - feedback_gain * dusp6)
        positive = residual > 0.0
        upper = np.where(positive, middle, upper)
        lower = np.where(positive, lower, middle)
    root = 0.5 * (lower + upper)
    residual = root - _clip(mek_drive + mapk_drive - feedback_gain * _clip(root + dusp6_expression))
    if not np.isfinite(residual).all() or np.any(np.abs(residual) > solver.FEEDBACK_RESIDUAL_LIMIT):
        _wrong("E-APPROX-001", "vectorised/feedback_residual",
               "finite absolute residual <= 1e-9", "unclosed feedback")
    return root


def _forward_readout(
    activities: np.ndarray,
    *,
    compound_index: np.ndarray,
    target_is_raf: np.ndarray,
    target_is_mek: np.ndarray,
    doses: np.ndarray,
    log10_potency: np.ndarray,
    e_max: np.ndarray,
    feedback_gain: float,
    cell_index: np.ndarray | None = None,
    vehicle_erk: np.ndarray | None = None,
) -> np.ndarray:
    """Return the exposed ERK activity per observation (or the read-out delta)."""

    columns = {input_id: FEATURE_IDS.index(input_id) for input_id in FEATURE_IDS}
    egfr = activities[:, columns["erk_egfr_expression_z"]]
    kras = activities[:, columns["erk_kras_hotspot"]]
    nras = activities[:, columns["erk_nras_hotspot"]]
    braf_hotspot = activities[:, columns["erk_braf_hotspot"]]
    raf1 = activities[:, columns["erk_raf1_expression_z"]]
    map2k1 = activities[:, columns["erk_map2k1_expression_z"]]
    mapk1 = activities[:, columns["erk_mapk1_expression_z"]]
    mapk3 = activities[:, columns["erk_mapk3_expression_z"]]
    dusp6_expression = activities[:, columns["erk_dusp6_expression_z"]]
    ras = _clip(egfr + kras + nras)
    raf_bar = _clip(ras + braf_hotspot + raf1)
    k_uM = np.power(10.0, log10_potency[compound_index])
    q = np.divide(doses, k_uM + doses)
    q = np.where(doses > 0.0, q, 0.0)
    factor = _clip(1.0 - e_max[compound_index] * q)
    raf = np.where(target_is_raf & (doses > 0.0), raf_bar * factor, raf_bar)
    mek_bar = _clip(raf + map2k1)
    mek = np.where(target_is_mek & (doses > 0.0), mek_bar * factor, mek_bar)
    mapk = mapk1 + mapk3
    return _solve_fixed_point(
        mek, mapk, dusp6_expression, feedback_gain=feedback_gain
    )


def _vehicle_erk(activities_by_cell: np.ndarray, *, feedback_gain: float) -> np.ndarray:
    """Return the vehicle (``q = 0``) ERK activity of every unique fit cell."""

    columns = {input_id: FEATURE_IDS.index(input_id) for input_id in FEATURE_IDS}
    egfr = activities_by_cell[:, columns["erk_egfr_expression_z"]]
    kras = activities_by_cell[:, columns["erk_kras_hotspot"]]
    nras = activities_by_cell[:, columns["erk_nras_hotspot"]]
    braf_hotspot = activities_by_cell[:, columns["erk_braf_hotspot"]]
    raf1 = activities_by_cell[:, columns["erk_raf1_expression_z"]]
    map2k1 = activities_by_cell[:, columns["erk_map2k1_expression_z"]]
    mapk1 = activities_by_cell[:, columns["erk_mapk1_expression_z"]]
    mapk3 = activities_by_cell[:, columns["erk_mapk3_expression_z"]]
    dusp6_expression = activities_by_cell[:, columns["erk_dusp6_expression_z"]]
    ras = _clip(egfr + kras + nras)
    raf_bar = _clip(ras + braf_hotspot + raf1)
    mek_bar = _clip(raf_bar + map2k1)
    return _solve_fixed_point(
        mek_bar, mapk1 + mapk3, dusp6_expression, feedback_gain=feedback_gain
    )


@dataclass(frozen=True)
class _ForwardContext:
    """Immutable numeric view of one observation table used by the fit."""

    activities_by_cell: np.ndarray
    cell_ids: tuple[str, ...]
    cell_row: np.ndarray
    compound_index: np.ndarray
    target_is_raf: np.ndarray
    target_is_mek: np.ndarray
    doses: np.ndarray
    responses: np.ndarray
    weights: np.ndarray
    e_max: np.ndarray
    drug_ids: tuple[str, ...]
    estimated_ids: tuple[str, ...]
    bounds: np.ndarray
    initial: np.ndarray
    reference: np.ndarray
    ridge: float
    huber_delta: float
    g_p_index: int
    feedback_index: int
    log_potency_index: int
    digest_value: str = ""

    @property
    def digest(self) -> str:
        return stable_digest(
            {
                "activities": _array_digest(self.activities_by_cell),
                "cell_ids": list(self.cell_ids),
                "cell_row": _array_digest(self.cell_row.astype(np.float64)),
                "compound_index": _array_digest(
                    self.compound_index.astype(np.float64)
                ),
                "doses": _array_digest(self.doses),
                "responses": _array_digest(self.responses),
                "weights": _array_digest(self.weights),
                "e_max": _array_digest(self.e_max),
                "drug_ids": list(self.drug_ids),
                "estimated_ids": list(self.estimated_ids),
                "bounds": _array_digest(self.bounds),
                "initial": _array_digest(self.initial),
                "ridge": self.ridge,
                "huber_delta": self.huber_delta,
            }
        )

    @property
    def n_parameters(self) -> int:
        return len(self.estimated_ids)

    @property
    def n_observations(self) -> int:
        return int(self.doses.size)

    def unpack(self, x: np.ndarray) -> tuple[float, float, np.ndarray]:
        g_p = float(x[self.g_p_index])
        feedback = float(x[self.feedback_index])
        log_potency = np.empty(len(self.drug_ids), dtype=np.float64)
        for index in range(len(self.drug_ids)):
            log_potency[index] = x[self.log_potency_index + index]
        return g_p, feedback, log_potency

    def exposed_erk(self, x: np.ndarray) -> np.ndarray:
        _g_p, feedback, log_potency = self.unpack(x)
        return _forward_readout(
            self.activities_by_cell[self.cell_row],
            compound_index=self.compound_index,
            target_is_raf=self.target_is_raf,
            target_is_mek=self.target_is_mek,
            doses=self.doses,
            log10_potency=log_potency,
            e_max=self.e_max,
            feedback_gain=feedback,
        )

    def vehicle_erk(self, x: np.ndarray) -> np.ndarray:
        _g_p, feedback, _potency = self.unpack(x)
        return _vehicle_erk(self.activities_by_cell, feedback_gain=feedback)

    def predictions(self, x: np.ndarray) -> np.ndarray:
        g_p, _feedback, _potency = self.unpack(x)
        return g_p * (self.exposed_erk(x) - self.vehicle_erk(x)[self.cell_row])

    def residuals(self, x: np.ndarray) -> np.ndarray:
        return self.responses - self.predictions(x)

    def cost_terms(self, x: np.ndarray, free_indices: Any = None) -> tuple[float, float]:
        residuals = self.residuals(x)
        rho = huber_loss(residuals, self.huber_delta)
        data = float(np.sum(self.weights * rho))
        if free_indices is None:
            free = np.arange(self.n_parameters)
        else:
            free = np.asarray(free_indices, dtype=np.int64)
        ridge = float(
            0.5 * self.ridge * np.sum((x[free] - self.reference[free]) ** 2)
        )
        return data, ridge

    def objective(self, x: np.ndarray) -> float:
        data, ridge = self.cost_terms(x)
        return data + ridge

    def huber_weights(self, residuals: np.ndarray) -> np.ndarray:
        absolute = np.abs(residuals)
        delta = self.huber_delta
        weights = np.ones_like(absolute)
        heavy = absolute > delta
        weights[heavy] = delta / absolute[heavy]
        return weights


# ---------------------------------------------------------------------------
# Loss, profile threshold, information matrix


def huber_loss(residuals: Any, delta: float = 0.5) -> np.ndarray:
    """Return the declared Huber loss elementwise for ``|r|`` and breakpoint."""

    values = np.asarray(residuals, dtype=np.float64)
    breakpoint = _positive(delta, "huber/delta")
    absolute = np.abs(values)
    quadratic = np.minimum(absolute, breakpoint)
    return 0.5 * quadratic**2 + breakpoint * (absolute - quadratic)


@dataclass(frozen=True)
class HuberThreshold:
    """Huber-consistent quasi-LR threshold for a profile deviance."""

    schema: str
    quantile: float
    delta: float
    chi2_quantile: float
    a_sum: float
    b_sum: float
    inflation: float
    threshold: float
    n_effective: float
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != THRESHOLD_SCHEMA:
            _wrong("E-SCHEMA-001", "threshold/schema", THRESHOLD_SCHEMA, self.schema)
        _fraction(self.quantile, "threshold/quantile")
        _positive(self.delta, "threshold/delta")
        _positive(self.a_sum, "threshold/a_sum")
        _positive(self.b_sum, "threshold/b_sum")
        _positive(self.inflation, "threshold/inflation")
        _positive(self.threshold, "threshold/threshold")
        object.__setattr__(self, "digest_value", stable_digest(self.to_dict()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "quantile": self.quantile,
            "delta": self.delta,
            "chi2_quantile": self.chi2_quantile,
            "a_sum": self.a_sum,
            "b_sum": self.b_sum,
            "inflation": self.inflation,
            "threshold": self.threshold,
            "n_effective": self.n_effective,
        }


def huber_profile_threshold(
    weights: Any,
    residuals: Any,
    *,
    delta: float = 0.5,
    quantile: float = 0.95,
) -> HuberThreshold:
    """Return the Huber-consistent profile deviance threshold.

    The fit and the profile both use the same weighted Huber loss.  For a
    weighted M-estimator the profile deviance ``D = 2 (sum w rho(profile) -
    sum w rho(min))`` is compared with ``chi2_1(quantile) * B / A`` where
    ``A = sum w psi'(r)`` and ``B = sum w^2 psi(r)^2``; in the fully quadratic
    (Gaussian) case ``A = sum w``, ``B = sum w^2 r^2`` and the rule reduces to
    the exact weighted least-squares likelihood-ratio threshold.  This removes
    O-3's Huber-fit / SSE-threshold inconsistency (audit §4).
    """

    weight_array = np.asarray(weights, dtype=np.float64)
    residual_array = np.asarray(residuals, dtype=np.float64)
    if weight_array.shape != residual_array.shape:
        _wrong("E-SCHEMA-001", "threshold/shape", "matching weights and residuals",
               (weight_array.shape, residual_array.shape))
    if np.any(weight_array <= 0.0) or np.any(~np.isfinite(weight_array)):
        _wrong("E-NUM-001", "threshold/weights", "finite positive weights", None)
    if np.any(~np.isfinite(residual_array)):
        _wrong("E-NUM-001", "threshold/residuals", "finite residuals", None)
    breakpoint = _positive(delta, "threshold/delta")
    level = _fraction(quantile, "threshold/quantile")
    absolute = np.abs(residual_array)
    psi = np.where(absolute <= breakpoint, residual_array, breakpoint * np.sign(residual_array))
    psi_prime = (absolute <= breakpoint).astype(np.float64)
    a_sum = float(np.sum(weight_array * psi_prime))
    b_sum = float(np.sum(weight_array**2 * psi**2))
    if a_sum <= 0.0 or b_sum <= 0.0:
        _wrong("E-NUM-001", "threshold/curvature",
               "a positive Huber curvature and score variance", (a_sum, b_sum))
    chi2_quantile = float(chi2.ppf(level, 1))
    inflation = b_sum / a_sum
    return HuberThreshold(
        schema=THRESHOLD_SCHEMA,
        quantile=level,
        delta=breakpoint,
        chi2_quantile=chi2_quantile,
        a_sum=a_sum,
        b_sum=b_sum,
        inflation=inflation,
        threshold=chi2_quantile * inflation,
        n_effective=float(np.sum(weight_array)),
    )


def data_information_matrix(
    context: _ForwardContext,
    x: np.ndarray,
    *,
    columns: Any = None,
    robust_weights: Any = None,
    relative_step: float = 1e-6,
) -> np.ndarray:
    """Return ``J_data^T W U J_data`` from the data Jacobian only (no ridge rows).

    ``columns`` restricts the matrix to the free (non-profiled) parameter
    columns, ``robust_weights`` is the Huber IRLS weight at ``x`` (the
    estimator's own curvature), and the ridge penalty is never part of this
    matrix.
    """

    if columns is None:
        columns = np.arange(context.n_parameters)
    column_index = np.asarray(columns, dtype=np.int64)
    weights = context.weights
    if robust_weights is not None:
        weights = weights * np.asarray(robust_weights, dtype=np.float64)
    base = context.residuals(x)
    jacobian = np.empty((context.responses.size, column_index.size), dtype=np.float64)
    for position, column in enumerate(column_index):
        step = max(
            abs(float(x[column])) * relative_step,
            float(context.bounds[column, 1] - context.bounds[column, 0])
            * relative_step,
            1e-10,
        )
        probe = x.copy()
        probe[column] += step
        if probe[column] > context.bounds[column, 1]:
            probe[column] = x[column] - step
            step = x[column] - probe[column]
        jacobian[:, position] = (context.residuals(probe) - base) / step
    weighted = jacobian * np.sqrt(weights)[:, None]
    return weighted.T @ weighted


def _rank_diagnostics(
    matrix: np.ndarray, estimated_ids: Sequence[str], *, relative_threshold: float
) -> dict[str, Any]:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    largest = float(eigenvalues[0]) if eigenvalues.size else 0.0
    if largest <= 0.0:
        rank = 0
        condition = math.inf
        null_directions: list[dict[str, float]] = []
    else:
        threshold = largest * relative_threshold
        rank = int(np.sum(eigenvalues > threshold))
        positive = eigenvalues[eigenvalues > threshold]
        condition = float(largest / positive.min()) if positive.size else math.inf
        null_directions = [
            {
                estimated_ids[index]: float(eigenvectors[index, position])
                for index in range(len(estimated_ids))
            }
            for position in range(len(eigenvalues))
            if eigenvalues[position] <= threshold
        ]
    return {
        "rank": rank,
        "n_parameters": len(estimated_ids),
        "eigenvalues": [float(value) for value in eigenvalues],
        "condition_number": condition,
        "null_directions": null_directions,
    }


# ---------------------------------------------------------------------------
# Fit diagnostics and results


@dataclass(frozen=True)
class ProfilePoint:
    """One Huber profile grid point."""

    value: float
    cost_sum: float
    deviance: float
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "cost_sum": self.cost_sum,
            "deviance": self.deviance,
            "converged": self.converged,
        }


@dataclass(frozen=True)
class ProfileResult:
    """One Huber-consistent parameter profile with its closed/open interval."""

    schema: str
    arm_id: str
    parameter_id: str
    grid: tuple[float, ...]
    points: tuple[ProfilePoint, ...]
    optimum: float
    minimum_cost: float
    threshold: float
    threshold_detail: HuberThreshold
    lower: float | None
    upper: float | None
    status: str
    boundary: bool
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != PROFILE_SCHEMA:
            _wrong("E-SCHEMA-001", "profile/schema", PROFILE_SCHEMA, self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "profile/arm_id", list(ARM_IDS), self.arm_id)
        if self.status not in PROFILE_STATUSES:
            _wrong("E-SCHEMA-001", "profile/status", list(PROFILE_STATUSES),
                   self.status)
        _number(self.optimum, "profile/optimum")
        _non_negative(self.minimum_cost, "profile/minimum_cost")
        _positive(self.threshold, "profile/threshold")
        if self.lower is not None and self.upper is not None:
            if self.lower > self.upper:
                _wrong("E-NUM-001", "profile/interval", "lower <= upper",
                       (self.lower, self.upper))
        _boolean(self.boundary, "profile/boundary")
        object.__setattr__(self, "digest_value", stable_digest(self.to_dict()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "parameter_id": self.parameter_id,
            "grid": list(self.grid),
            "points": [point.to_dict() for point in self.points],
            "optimum": self.optimum,
            "minimum_cost": self.minimum_cost,
            "threshold": self.threshold,
            "threshold_detail": self.threshold_detail.to_dict(),
            "lower": self.lower,
            "upper": self.upper,
            "status": self.status,
            "boundary": self.boundary,
        }


@dataclass(frozen=True)
class FitDiagnostics:
    """Frozen multi-start, Jacobian, plateau and boundary diagnostics."""

    n_observations: int
    n_curves: int
    cost_sum: float
    data_cost: float
    ridge_cost: float
    weighted_huber_mean: float
    start_costs: tuple[float, ...]
    selected_start: int
    parameter_spread: Mapping[str, float]
    prediction_spread: float
    cost_consistent: bool
    prediction_consistent: bool
    converged: bool
    jacobian_rank: int
    n_parameters: int
    condition_number: float
    eigenvalues: tuple[float, ...]
    null_directions: tuple[Mapping[str, float], ...]
    boundary_hits: tuple[str, ...]
    max_occupancy_by_drug: Mapping[str, float]
    message: str

    def __post_init__(self) -> None:
        for name in ("n_observations", "n_curves", "jacobian_rank", "n_parameters",
                     "selected_start"):
            _integer(getattr(self, name), f"diagnostics/{name}")
        for name in ("cost_sum", "data_cost", "ridge_cost", "weighted_huber_mean",
                     "prediction_spread", "condition_number"):
            value = _number(getattr(self, name), f"diagnostics/{name}")
            if name in ("cost_sum", "ridge_cost", "prediction_spread",
                        "condition_number"):
                if value < 0.0:
                    _wrong("E-NUM-001", f"diagnostics/{name}",
                           "a non-negative value", value)
            object.__setattr__(self, name, value)
        if not self.start_costs:
            _wrong("E-MAP-001", "diagnostics/start_costs",
                   "one cost per compared start", ())
        if len(self.parameter_spread) != self.n_parameters:
            _wrong("E-MAP-001", "diagnostics/parameter_spread",
                   "one spread per estimated parameter", None)
        for name in ("cost_consistent", "prediction_consistent", "converged"):
            _boolean(getattr(self, name), f"diagnostics/{name}")
        object.__setattr__(
            self, "parameter_spread",
            MappingProxyType(dict(sorted(self.parameter_spread.items()))),
        )
        object.__setattr__(
            self, "max_occupancy_by_drug",
            MappingProxyType(dict(sorted(self.max_occupancy_by_drug.items()))),
        )
        object.__setattr__(
            self, "null_directions",
            tuple(MappingProxyType(dict(direction)) for direction in self.null_directions),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_observations": self.n_observations,
            "n_curves": self.n_curves,
            "cost_sum": self.cost_sum,
            "data_cost": self.data_cost,
            "ridge_cost": self.ridge_cost,
            "weighted_huber_mean": self.weighted_huber_mean,
            "start_costs": list(self.start_costs),
            "selected_start": self.selected_start,
            "parameter_spread": dict(self.parameter_spread),
            "prediction_spread": self.prediction_spread,
            "cost_consistent": self.cost_consistent,
            "prediction_consistent": self.prediction_consistent,
            "converged": self.converged,
            "jacobian_rank": self.jacobian_rank,
            "n_parameters": self.n_parameters,
            "condition_number": self.condition_number,
            "eigenvalues": list(self.eigenvalues),
            "null_directions": [dict(direction) for direction in self.null_directions],
            "boundary_hits": list(self.boundary_hits),
            "max_occupancy_by_drug": dict(self.max_occupancy_by_drug),
            "message": self.message,
        }


@dataclass(frozen=True)
class BootstrapResult:
    """Cell-block bootstrap parameter samples for one arm fit."""

    schema: str
    arm_id: str
    replicates: int
    seed: int
    parameter_ids: tuple[str, ...]
    samples: tuple[tuple[float, ...], ...]
    means: Mapping[str, float]
    standard_deviations: Mapping[str, float]
    lower: Mapping[str, float]
    upper: Mapping[str, float]
    n_failed: int
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != BOOTSTRAP_SCHEMA:
            _wrong("E-SCHEMA-001", "bootstrap/schema", BOOTSTRAP_SCHEMA, self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "bootstrap/arm_id", list(ARM_IDS), self.arm_id)
        _integer(self.replicates, "bootstrap/replicates", minimum=1)
        _integer(self.seed, "bootstrap/seed")
        _integer(self.n_failed, "bootstrap/n_failed")
        if self.n_failed > self.replicates:
            _wrong("E-NUM-001", "bootstrap/n_failed", "<= replicates", None)
        for name in ("means", "standard_deviations", "lower", "upper"):
            mapping = getattr(self, name)
            if set(mapping) != set(self.parameter_ids):
                _wrong("E-MAP-001", f"bootstrap/{name}",
                       list(self.parameter_ids), sorted(mapping))
            object.__setattr__(self, name, MappingProxyType(dict(sorted(mapping.items()))))
        for sample in self.samples:
            if len(sample) != len(self.parameter_ids):
                _wrong("E-SCHEMA-001", "bootstrap/samples",
                       "one value per parameter", None)
        object.__setattr__(self, "digest_value", stable_digest(self.to_dict()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "replicates": self.replicates,
            "seed": self.seed,
            "parameter_ids": list(self.parameter_ids),
            "samples": [list(sample) for sample in self.samples],
            "means": dict(self.means),
            "standard_deviations": dict(self.standard_deviations),
            "lower": dict(self.lower),
            "upper": dict(self.upper),
            "n_failed": self.n_failed,
        }


@dataclass(frozen=True)
class ArmFit:
    """One arm's frozen fit result (parameters or refusal, never both)."""

    schema: str
    arm_id: str
    model_id: str
    dataset_digest: str
    train_digest: str
    config_digest: str
    status: str
    reasons: tuple[str, ...]
    parameters: ModelParameters | None
    diagnostics: FitDiagnostics | None
    profiles: tuple[ProfileResult, ...]
    bootstrap: BootstrapResult | None
    contract_alignment: Mapping[str, str]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _wrong("E-SCHEMA-001", "fit/schema", FIT_SCHEMA, self.schema)
        if self.arm_id not in ARM_IDS:
            _wrong("E-SCHEMA-001", "fit/arm_id", list(ARM_IDS), self.arm_id)
        if self.status not in FIT_STATUSES:
            _wrong("E-SCHEMA-001", "fit/status", list(FIT_STATUSES), self.status)
        _sequence_of_text(self.reasons, "fit/reasons")
        unknown = set(self.reasons) - set(REFUSAL_CODES)
        if unknown:
            _wrong("E-SCHEMA-001", "fit/reasons", list(REFUSAL_CODES), sorted(unknown))
        if self.status == STATUS_READY:
            if not isinstance(self.parameters, ModelParameters):
                _wrong("E-SCHEMA-001", "fit/parameters",
                       "fitted parameters for a READY arm", None)
            if self.reasons:
                _wrong("E-CLAIM-001", "fit/reasons", "no reasons for READY", self.reasons)
        elif self.parameters is not None:
            _wrong("E-CLAIM-001", "fit/parameters",
                   "no published parameters for a non-READY arm", None)
        if self.status == STATUS_REFUSED and not self.reasons:
            _wrong("E-SCHEMA-001", "fit/reasons",
                   "a non-empty refusal list", self.reasons)
        for profile in self.profiles:
            if not isinstance(profile, ProfileResult):
                _wrong("E-SCHEMA-001", "fit/profiles", "ProfileResult instances", None)
        if self.bootstrap is not None and not isinstance(self.bootstrap, BootstrapResult):
            _wrong("E-SCHEMA-001", "fit/bootstrap", "a BootstrapResult", None)
        if not isinstance(self.contract_alignment, Mapping):
            _wrong("E-SCHEMA-001", "fit/contract_alignment", "a mapping", None)
        object.__setattr__(
            self, "contract_alignment",
            MappingProxyType(dict(sorted(self.contract_alignment.items()))),
        )
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "arm_id": self.arm_id,
            "model_id": self.model_id,
            "dataset_digest": self.dataset_digest,
            "train_digest": self.train_digest,
            "config_digest": self.config_digest,
            "status": self.status,
            "reasons": list(self.reasons),
            "parameters": None if self.parameters is None else self.parameters.digest,
            "diagnostics": None if self.diagnostics is None else self.diagnostics.to_dict(),
            "profiles": [profile.digest for profile in self.profiles],
            "bootstrap": None if self.bootstrap is None else self.bootstrap.digest,
            "contract_alignment": dict(self.contract_alignment),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["parameters_detail"] = (
            None if self.parameters is None else self.parameters.to_dict()
        )
        payload["diagnostics_detail"] = (
            None if self.diagnostics is None else self.diagnostics.to_dict()
        )
        payload["profiles_detail"] = [profile.to_dict() for profile in self.profiles]
        payload["bootstrap_detail"] = (
            None if self.bootstrap is None else self.bootstrap.to_dict()
        )
        payload["digest"] = self.digest
        return payload


@dataclass(frozen=True)
class TwoArmFit:
    """The frozen two-arm result consumed by the G2b gate (O-3b-4)."""

    schema: str
    model_id: str
    dataset_digest: str
    split_digest: str
    arms_digest: str
    config_digest: str
    status: str
    reasons: tuple[str, ...]
    arm_a: ArmFit | None
    arm_b: ArmFit | None
    arm_b_testable: bool
    contract_alignment: Mapping[str, str]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _wrong("E-SCHEMA-001", "two_arm/schema", FIT_SCHEMA, self.schema)
        if self.status not in FIT_STATUSES:
            _wrong("E-SCHEMA-001", "two_arm/status", list(FIT_STATUSES), self.status)
        _sequence_of_text(self.reasons, "two_arm/reasons")
        if self.arm_a is not None and not isinstance(self.arm_a, ArmFit):
            _wrong("E-SCHEMA-001", "two_arm/arm_a", "an ArmFit or None", None)
        if self.arm_b is not None and not isinstance(self.arm_b, ArmFit):
            _wrong("E-SCHEMA-001", "two_arm/arm_b", "an ArmFit or None", None)
        if self.arm_a is not None and self.arm_a.arm_id != "A":
            _wrong("E-MAP-001", "two_arm/arm_a", "A", self.arm_a.arm_id)
        if self.arm_b is not None and self.arm_b.arm_id != "B":
            _wrong("E-MAP-001", "two_arm/arm_b", "B", self.arm_b.arm_id)
        _boolean(self.arm_b_testable, "two_arm/arm_b_testable")
        if self.arm_b_testable and self.arm_b is None:
            _wrong("E-CLAIM-001", "two_arm/arm_b",
                   "a fitted arm B when it is declared testable", None)
        if not isinstance(self.contract_alignment, Mapping):
            _wrong("E-SCHEMA-001", "two_arm/contract_alignment", "a mapping", None)
        object.__setattr__(
            self, "contract_alignment",
            MappingProxyType(dict(sorted(self.contract_alignment.items()))),
        )
        object.__setattr__(self, "digest_value", stable_digest(self._payload()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "dataset_digest": self.dataset_digest,
            "split_digest": self.split_digest,
            "arms_digest": self.arms_digest,
            "config_digest": self.config_digest,
            "status": self.status,
            "reasons": list(self.reasons),
            "arm_a": None if self.arm_a is None else self.arm_a.digest,
            "arm_b": None if self.arm_b is None else self.arm_b.digest,
            "arm_b_testable": self.arm_b_testable,
            "contract_alignment": dict(self.contract_alignment),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["arm_a_detail"] = None if self.arm_a is None else self.arm_a.to_dict()
        payload["arm_b_detail"] = None if self.arm_b is None else self.arm_b.to_dict()
        payload["digest"] = self.digest
        return payload


def _sequence_of_text(values: Any, path: str) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        _wrong("E-SCHEMA-001", path, "a tuple of strings", type(values).__name__)
    for value in values:
        if not isinstance(value, str):
            _wrong("E-SCHEMA-001", path, "a tuple of strings", value)
    if tuple(sorted(set(values))) != values:
        _wrong("E-SCHEMA-001", path, "sorted unique strings", values)
    return values


# ---------------------------------------------------------------------------
# Parameter packing and context construction

_G_P_INDEX = 0
_FEEDBACK_INDEX = 1
_LOG_POTENCY_INDEX = 2


def _estimated_parameter_ids(drugs: Sequence[FitDrug]) -> tuple[str, ...]:
    return (
        "g_p",
        solver.FEEDBACK_PARAMETER_ID,
    ) + tuple(
        _drug_log_potency_parameter_id(drug.compound_id)
        for drug in sorted(drugs, key=lambda item: item.compound_id)
    )


def _pack_parameters(
    parameters: ModelParameters, drug_ids: Sequence[str]
) -> np.ndarray:
    """Pack the estimated parameters into the declared context order."""

    values = [float(parameters.g_p), float(parameters.feedback_gain)]
    for compound_id in drug_ids:
        if compound_id not in parameters.log10_potency:
            _wrong("E-REF-001", "parameters/log10_potency",
                   "one potency per context drug", compound_id)
        values.append(float(parameters.log10_potency[compound_id]))
    return np.asarray(values, dtype=np.float64)


def _interior(value: float, bounds: tuple[float, float], *, fraction: float = 1e-6) -> float:
    lower, upper = bounds
    span = upper - lower
    return float(np.clip(value, lower + fraction * span, upper - fraction * span))


def _build_context(
    features: dose_module.FoldFeatures,
    table: dose_module.ObservationTable,
    drugs: Sequence[FitDrug],
    *,
    arm_id: str,
    config: FitConfig,
) -> _ForwardContext:
    if not isinstance(features, dose_module.FoldFeatures):
        _wrong("E-SCHEMA-001", "context/features", "a FoldFeatures", None)
    if not isinstance(table, dose_module.ObservationTable):
        _wrong("E-SCHEMA-001", "context/table", "an ObservationTable", None)
    if len(table) == 0:
        _wrong("E-NUM-001", "context/table", "a non-empty observation table", ())
    if arm_id not in ARM_IDS:
        _wrong("E-SCHEMA-001", "context/arm_id", list(ARM_IDS), arm_id)
    ordered_drugs = tuple(sorted(drugs, key=lambda item: item.compound_id))
    drug_ids = tuple(drug.compound_id for drug in ordered_drugs)
    compound_position = {compound_id: index for index, compound_id in enumerate(drug_ids)}
    for compound_id in table.compound_ids:
        if compound_id not in compound_position:
            _wrong("E-REF-001", "context/table/compound", "an admitted drug", compound_id)
    cell_ids: list[str] = []
    cell_position: dict[str, int] = {}
    cell_row = np.empty(len(table), dtype=np.int64)
    for index, cell_id in enumerate(table.cell_ids):
        position = cell_position.get(cell_id)
        if position is None:
            position = len(cell_ids)
            cell_position[cell_id] = position
            cell_ids.append(cell_id)
        cell_row[index] = position
    activities_by_cell = feature_activity_matrix(features, cell_ids)
    compound_index = np.asarray(
        [compound_position[compound_id] for compound_id in table.compound_ids],
        dtype=np.int64,
    )
    target_is_raf = np.asarray(
        [ordered_drugs[index].target_node == "RAF" for index in compound_index],
        dtype=bool,
    )
    target_is_mek = np.asarray(
        [ordered_drugs[index].target_node == "MEK" for index in compound_index],
        dtype=bool,
    )
    if arm_id == "A":
        e_max = np.ones(len(drug_ids), dtype=np.float64)
    else:
        e_values = []
        for drug in ordered_drugs:
            if drug.e_max_b is None:
                _wrong("E-EVIDENCE-001", "context/e_max",
                       "an anchored e_j per arm-B drug", drug.compound_id)
            e_values.append(float(drug.e_max_b))
        e_max = np.asarray(e_values, dtype=np.float64)
    specs = build_parameter_specs(ordered_drugs, arm_id=arm_id, config=config)
    spec_by_id = {spec.parameter_id: spec for spec in specs}
    estimated_ids = _estimated_parameter_ids(ordered_drugs)
    bounds = np.asarray(
        [spec_by_id[parameter_id].bounds for parameter_id in estimated_ids],
        dtype=np.float64,
    )
    initial = np.empty(len(estimated_ids), dtype=np.float64)
    initial[_G_P_INDEX] = _interior(3.0, tuple(bounds[_G_P_INDEX]))
    initial[_FEEDBACK_INDEX] = _interior(0.5, tuple(bounds[_FEEDBACK_INDEX]))
    for offset, drug in enumerate(ordered_drugs):
        reference = (
            drug.potency_reference_uM
            if drug.potency_reference_uM is not None
            else 0.2
        )
        initial[_LOG_POTENCY_INDEX + offset] = _interior(
            math.log10(reference), tuple(bounds[_LOG_POTENCY_INDEX + offset])
        )
    return _ForwardContext(
        activities_by_cell=activities_by_cell,
        cell_ids=tuple(cell_ids),
        cell_row=cell_row,
        compound_index=compound_index,
        target_is_raf=target_is_raf,
        target_is_mek=target_is_mek,
        doses=np.asarray(table.doses_uM, dtype=np.float64),
        responses=np.asarray(table.responses, dtype=np.float64),
        weights=np.asarray(table.weights, dtype=np.float64),
        e_max=e_max,
        drug_ids=drug_ids,
        estimated_ids=estimated_ids,
        bounds=bounds,
        initial=initial,
        reference=initial.copy(),
        ridge=float(config.ridge),
        huber_delta=float(config.huber_delta),
        g_p_index=_G_P_INDEX,
        feedback_index=_FEEDBACK_INDEX,
        log_potency_index=_LOG_POTENCY_INDEX,
    )


def _subset_context(context: _ForwardContext, indices: np.ndarray) -> _ForwardContext:
    return _ForwardContext(
        activities_by_cell=context.activities_by_cell,
        cell_ids=context.cell_ids,
        cell_row=context.cell_row[indices],
        compound_index=context.compound_index[indices],
        target_is_raf=context.target_is_raf[indices],
        target_is_mek=context.target_is_mek[indices],
        doses=context.doses[indices],
        responses=context.responses[indices],
        weights=context.weights[indices],
        e_max=context.e_max,
        drug_ids=context.drug_ids,
        estimated_ids=context.estimated_ids,
        bounds=context.bounds,
        initial=context.initial,
        reference=context.reference,
        ridge=context.ridge,
        huber_delta=context.huber_delta,
        g_p_index=context.g_p_index,
        feedback_index=context.feedback_index,
        log_potency_index=context.log_potency_index,
    )


def _multi_starts(context: _ForwardContext, config: FitConfig) -> tuple[np.ndarray, ...]:
    starts = [context.initial.copy()]
    rng = _rng(config.seed, "multistart")
    for _ in range(1, config.n_starts):
        candidate = context.initial.copy()
        candidate[_G_P_INDEX] *= 10.0 ** float(rng.normal(0.0, 0.3))
        candidate[_FEEDBACK_INDEX] *= 10.0 ** float(rng.normal(0.0, 0.2))
        for offset in range(len(context.drug_ids)):
            index = _LOG_POTENCY_INDEX + offset
            candidate[index] += float(rng.normal(0.0, 0.5))
        for index in range(context.n_parameters):
            candidate[index] = _interior(
                float(candidate[index]), tuple(context.bounds[index])
            )
        starts.append(candidate)
    return tuple(starts)


def _irls(
    context: _ForwardContext,
    start: np.ndarray,
    config: FitConfig,
    *,
    fixed_indices: Sequence[int] = (),
    fixed_values: Sequence[float] = (),
    max_nfev: int | None = None,
    irls_iterations: int | None = None,
) -> tuple[np.ndarray, Any]:
    """Weighted-Huber IRLS outer loop with a bounded least-squares inner solve."""

    fixed = {int(index): float(value) for index, value in zip(fixed_indices, fixed_values)}
    free = np.asarray(
        [index for index in range(context.n_parameters) if index not in fixed],
        dtype=np.int64,
    )
    x_start = np.array(start, dtype=np.float64, copy=True)
    for index, value in fixed.items():
        x_start[index] = value
    if free.size == 0:  # pragma: no cover - only if every parameter is profiled
        return x_start, None
    lower = context.bounds[free, 0]
    upper = context.bounds[free, 1]

    def expand(values: np.ndarray) -> np.ndarray:
        expanded = x_start.copy()
        expanded[free] = np.clip(values, lower, upper)
        for index, value in fixed.items():
            expanded[index] = value
        return expanded

    current = np.clip(x_start[free], lower, upper)
    expanded = expand(current)
    result: Any = None
    iterations = config.irls_iterations if irls_iterations is None else irls_iterations
    budget = config.max_nfev if max_nfev is None else max_nfev
    for _ in range(max(1, iterations)):
        residuals = context.residuals(expanded)
        if not np.all(np.isfinite(residuals)):  # pragma: no cover - defensive
            return expanded, None
        robust = context.huber_weights(residuals)
        sqrt_scale = np.sqrt(context.weights * robust)
        ridge_scale = math.sqrt(context.ridge) if context.ridge > 0.0 else 0.0
        reference = context.reference[free]

        def function(values: np.ndarray) -> np.ndarray:
            candidate = expand(values)
            data = sqrt_scale * context.residuals(candidate)
            if ridge_scale:
                ridge = ridge_scale * (candidate[free] - reference)
                return np.concatenate([data, ridge])
            return data

        try:
            result = least_squares(
                function,
                current,
                bounds=(lower, upper),
                method="trf",
                x_scale="jac",
                ftol=config.solver_tolerance,
                xtol=config.solver_tolerance,
                gtol=config.solver_tolerance,
                max_nfev=budget,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return expanded, None
        step = (
            float(np.max(np.abs(result.x - current))) if result.x.size else 0.0
        )
        current = result.x
        expanded = expand(current)
        if step <= 1e-8:
            break
    return expanded, result


def _model_parameters(
    context: _ForwardContext,
    arm_id: str,
    values: np.ndarray,
    drugs: Sequence[FitDrug],
) -> ModelParameters:
    g_p, feedback, log_potency = context.unpack(values)
    return ModelParameters(
        schema=MODEL_SCHEMA,
        arm_id=arm_id,
        g_p=float(g_p),
        feedback_gain=float(feedback),
        log10_potency={
            compound_id: float(log_potency[index])
            for index, compound_id in enumerate(context.drug_ids)
        },
        e_max={
            drug.compound_id: (
                1.0 if arm_id == "A" else float(drug.e_max_b)
            )
            for drug in sorted(drugs, key=lambda item: item.compound_id)
        },
    )


def _boundary_hits(
    context: _ForwardContext, values: np.ndarray, *, fraction: float
) -> tuple[str, ...]:
    hits: list[str] = []
    for index, parameter_id in enumerate(context.estimated_ids):
        lower, upper = context.bounds[index]
        span = upper - lower
        margin = fraction * span
        if values[index] - lower <= margin or upper - values[index] <= margin:
            hits.append(parameter_id)
    return tuple(sorted(hits))


def _max_occupancy_by_drug(
    context: _ForwardContext, values: np.ndarray
) -> Mapping[str, float]:
    _g_p, _feedback, log_potency = context.unpack(values)
    occupancy: dict[str, float] = {}
    for index, compound_id in enumerate(context.drug_ids):
        mask = context.compound_index == index
        if not np.any(mask):
            continue
        maximum_dose = float(np.max(context.doses[mask]))
        k_uM = float(10.0 ** log_potency[index])
        occupancy[compound_id] = maximum_dose / (k_uM + maximum_dose)
    return MappingProxyType(dict(sorted(occupancy.items())))


# ---------------------------------------------------------------------------
# Arm fit


def _alignment_mapping(arms: contract_module.ArmPair) -> Mapping[str, str]:
    return MappingProxyType(
        {
            "loss": LOSS_ID,
            "aggregation": AGGREGATION_ID,
            "estimated_parameters": ",".join(ESTIMATED_PARAMETER_NAMES),
            "contract_hash": arms.digest,
            "coverage": ",".join(sorted(CONTRACT_PARAMETER_COVERAGE)),
        }
    )


def _arm_result(
    *,
    arm_id: str,
    status: str,
    reasons: Sequence[str],
    dataset: FitDataset,
    config: FitConfig,
    parameters: ModelParameters | None = None,
    diagnostics: FitDiagnostics | None = None,
    profiles: Sequence[ProfileResult] = (),
    bootstrap: BootstrapResult | None = None,
) -> ArmFit:
    return ArmFit(
        schema=FIT_SCHEMA,
        arm_id=arm_id,
        model_id=MODEL_ID,
        dataset_digest=dataset.digest,
        train_digest=dataset.train.digest,
        config_digest=config.digest,
        status=status,
        reasons=tuple(sorted(set(reasons))),
        parameters=parameters,
        diagnostics=diagnostics,
        profiles=tuple(profiles),
        bootstrap=bootstrap,
        contract_alignment=_alignment_mapping(dataset.arms),
    )


def fit_arm(
    dataset: FitDataset,
    arm_id: str,
    *,
    config: FitConfig = DEFAULT_CONFIG,
    bootstrap: bool = False,
) -> ArmFit:
    """Fit one arm on the revision fit cells only; never reads the sealed side."""

    if not isinstance(dataset, FitDataset):
        _wrong("E-SCHEMA-001", "fit_arm/dataset", "a FitDataset", None)
    if arm_id not in ARM_IDS:
        _wrong("E-SCHEMA-001", "fit_arm/arm_id", list(ARM_IDS), arm_id)
    if not isinstance(config, FitConfig):
        _wrong("E-SCHEMA-001", "fit_arm/config", "a FitConfig", None)
    if arm_id == "B" and not dataset.arm_b_testable:
        return _arm_result(
            arm_id=arm_id,
            status=STATUS_NOT_TESTABLE,
            reasons=("arm_b_not_testable_without_anchor",),
            dataset=dataset,
            config=config,
        )
    if dataset.admission_status != STATUS_READY or not dataset.drugs:
        return _arm_result(
            arm_id=arm_id,
            status=STATUS_NOT_TESTABLE,
            reasons=("admission_not_testable",),
            dataset=dataset,
            config=config,
        )
    alignment = verify_contract_algorithm_alignment(dataset.arms)
    if alignment:  # pragma: no cover - frozen contract drift
        _wrong("E-CLAIM-001", "fit_arm/contract_alignment", (), alignment)
    train = dataset.train
    n_curves = len({(cell, compound) for cell, compound in zip(train.cell_ids, train.compound_ids)})
    if train.n_observations < 20 or n_curves < 2 * len(dataset.drugs):
        return _arm_result(
            arm_id=arm_id,
            status=STATUS_NOT_TESTABLE,
            reasons=("insufficient_training_data",),
            dataset=dataset,
            config=config,
        )
    context = _build_context(
        dataset.features, train, dataset.drugs, arm_id=arm_id, config=config
    )
    starts = _multi_starts(context, config)
    solutions: list[tuple[np.ndarray, Any, float]] = []
    for start in starts:
        values, result = _irls(context, start, config)
        solutions.append((values, result, float(context.objective(values))))
    costs = [item[2] for item in solutions]
    selected = int(np.argmin(costs))
    best_values, best_result, best_cost = solutions[selected]
    best_predictions = context.predictions(best_values)
    parameter_spread: dict[str, float] = {}
    for index, parameter_id in enumerate(context.estimated_ids):
        values = np.asarray([item[0][index] for item in solutions])
        span = context.bounds[index, 1] - context.bounds[index, 0]
        parameter_spread[parameter_id] = float(
            (values.max() - values.min()) / span if span > 0 else 0.0
        )
    prediction_spread = float(
        max(
            (
                float(np.max(np.abs(context.predictions(item[0]) - best_predictions)))
                for item in solutions
            ),
            default=0.0,
        )
    )
    cost_scale = max(1.0, abs(best_cost))
    cost_consistent = bool(
        (max(costs) - min(costs)) <= config.multistart_cost_rtol * cost_scale
    )
    prediction_scale = max(1.0, float(np.max(np.abs(best_predictions))))
    prediction_consistent = bool(
        prediction_spread <= config.multistart_prediction_rtol * prediction_scale
    )
    converged = bool(best_result is not None and getattr(best_result, "success", False))
    residuals = context.residuals(best_values)
    data_cost, ridge_cost = context.cost_terms(best_values)
    information = data_information_matrix(
        context, best_values, robust_weights=context.huber_weights(residuals)
    )
    rank = _rank_diagnostics(
        information,
        context.estimated_ids,
        relative_threshold=config.rank_relative_threshold,
    )
    boundary_hits = _boundary_hits(
        context, best_values, fraction=config.boundary_fraction
    )
    occupancy = _max_occupancy_by_drug(context, best_values)
    message = ""
    if best_result is not None:
        message = str(getattr(best_result, "message", "") or "")[:200]
    diagnostics = FitDiagnostics(
        n_observations=int(train.n_observations),
        n_curves=n_curves,
        cost_sum=float(best_cost),
        data_cost=float(data_cost),
        ridge_cost=float(ridge_cost),
        weighted_huber_mean=float(
            data_cost / float(np.sum(context.weights))
            if np.sum(context.weights) > 0
            else 0.0
        ),
        start_costs=tuple(float(value) for value in costs),
        selected_start=selected,
        parameter_spread=parameter_spread,
        prediction_spread=prediction_spread,
        cost_consistent=cost_consistent,
        prediction_consistent=prediction_consistent,
        converged=converged,
        jacobian_rank=int(rank["rank"]),
        n_parameters=int(rank["n_parameters"]),
        condition_number=float(rank["condition_number"]),
        eigenvalues=tuple(float(value) for value in rank["eigenvalues"]),
        null_directions=tuple(rank["null_directions"]),
        boundary_hits=boundary_hits,
        max_occupancy_by_drug=occupancy,
        message=message,
    )
    reasons: list[str] = []
    if not converged:
        reasons.append("optimizer_not_converged")
    if boundary_hits:
        reasons.append("boundary_hit")
    if int(rank["rank"]) < int(rank["n_parameters"]):
        reasons.append("data_rank_deficient")
    if any(
        value < config.minimum_plateau_occupancy for value in occupancy.values()
    ):
        reasons.append("no_plateau")
    if not (cost_consistent and prediction_consistent):
        reasons.append("multistart_inconsistent")
    profiles: list[ProfileResult] = []
    if config.profile_grid > 0 and not reasons:
        for parameter_id in context.estimated_ids:
            profile = profile_parameter(
                dataset, arm_id, best_values, parameter_id, config=config
            )
            profiles.append(profile)
            if profile.status == PROFILE_BOUNDARY:
                reasons.append("boundary_hit")
            elif profile.status == PROFILE_OPEN:
                reasons.append("open_profile")
    status = STATUS_READY if not reasons else STATUS_REFUSED
    parameters = (
        _model_parameters(context, arm_id, best_values, dataset.drugs)
        if status == STATUS_READY
        else None
    )
    result = _arm_result(
        arm_id=arm_id,
        status=status,
        reasons=reasons,
        dataset=dataset,
        config=config,
        parameters=parameters,
        diagnostics=diagnostics,
        profiles=profiles,
    )
    if status == STATUS_READY and bootstrap:
        result = replace(
            result,
            bootstrap=cell_block_bootstrap(
                dataset, result, config=config
            ),
        )
    return result


# ---------------------------------------------------------------------------
# Huber-consistent profile


def _profile_context(
    dataset: FitDataset, arm_id: str, config: FitConfig
) -> _ForwardContext:
    return _build_context(
        dataset.features, dataset.train, dataset.drugs, arm_id=arm_id, config=config
    )


def profile_parameter(
    dataset: FitDataset,
    arm_id: str,
    values: np.ndarray,
    parameter_id: str,
    *,
    config: FitConfig = DEFAULT_CONFIG,
) -> ProfileResult:
    """Return the Huber-consistent profile of one estimated parameter."""

    if not isinstance(dataset, FitDataset):
        _wrong("E-SCHEMA-001", "profile/dataset", "a FitDataset", None)
    if arm_id not in ARM_IDS:
        _wrong("E-SCHEMA-001", "profile/arm_id", list(ARM_IDS), arm_id)
    context = _profile_context(dataset, arm_id, config)
    if parameter_id not in context.estimated_ids:
        _wrong("E-REF-001", "profile/parameter_id",
               list(context.estimated_ids), parameter_id)
    index = context.estimated_ids.index(parameter_id)
    optimum = float(values[index])
    base_residuals = context.residuals(values)
    minimum_data, _ = context.cost_terms(values, free_indices=[index])
    threshold = huber_profile_threshold(
        context.weights,
        base_residuals,
        delta=config.huber_delta,
        quantile=config.profile_quantile,
    )
    lower_bound, upper_bound = context.bounds[index]
    span = upper_bound - lower_bound
    half = max(1, (config.profile_grid - 1) // 2)
    levels = np.concatenate(
        [[0.05], np.linspace(1.0 / half, 0.95, max(2, half))]
    )
    grid_values: list[float] = [optimum]
    for level in levels:
        below = optimum - (optimum - lower_bound) * float(level)
        above = optimum + (upper_bound - optimum) * float(level)
        if below > lower_bound + 1e-3 * span:
            grid_values.append(below)
        if above < upper_bound - 1e-3 * span:
            grid_values.append(above)
    grid = tuple(sorted({round(float(value), 12) for value in grid_values}))
    points: list[ProfilePoint] = []
    for value in grid:
        if abs(value - optimum) <= 1e-12:
            points.append(
                ProfilePoint(
                    value=float(value),
                    cost_sum=float(minimum_data),
                    deviance=0.0,
                    converged=True,
                )
            )
            continue
        refit, result = _irls(
            context,
            values,
            config,
            fixed_indices=[index],
            fixed_values=[value],
            max_nfev=config.profile_max_nfev,
            irls_iterations=1,
        )
        profile_cost, _ = context.cost_terms(refit, free_indices=[index])
        deviance = 2.0 * (float(profile_cost) - float(minimum_data))
        if not math.isfinite(deviance) or deviance < 0.0:
            deviance = 0.0 if abs(deviance) < 1e-9 else math.inf
        converged = bool(result is not None and getattr(result, "success", False))
        if not converged:
            deviance = math.inf
        points.append(
            ProfilePoint(
                value=float(value),
                cost_sum=float(profile_cost),
                deviance=float(deviance),
                converged=converged,
            )
        )
    points.sort(key=lambda point: point.value)
    inside = [point.deviance <= threshold.threshold for point in points]
    nearest = int(np.argmin([abs(point.value - optimum) for point in points]))
    if not inside[nearest]:  # pragma: no cover - optimum is the minimum by definition
        inside[nearest] = True
    lower_index = nearest
    while lower_index > 0 and inside[lower_index - 1]:
        lower_index -= 1
    upper_index = nearest
    while upper_index < len(points) - 1 and inside[upper_index + 1]:
        upper_index += 1
    lower: float | None
    upper: float | None
    if lower_index == 0:
        lower = None
    else:
        left = points[lower_index - 1]
        right = points[lower_index]
        if not math.isfinite(left.deviance):
            lower = float(right.value)
        else:
            fraction = (threshold.threshold - left.deviance) / (
                right.deviance - left.deviance
            )
            lower = float(left.value + fraction * (right.value - left.value))
    if upper_index == len(points) - 1:
        upper = None
    else:
        left = points[upper_index]
        right = points[upper_index + 1]
        if not math.isfinite(right.deviance):
            upper = float(left.value)
        else:
            fraction = (threshold.threshold - left.deviance) / (
                right.deviance - left.deviance
            )
            upper = float(left.value + fraction * (right.value - left.value))
    boundary = bool(
        optimum - lower_bound <= config.boundary_fraction * span
        or upper_bound - optimum <= config.boundary_fraction * span
    )
    if boundary:
        status = PROFILE_BOUNDARY
    elif lower is None or upper is None:
        status = PROFILE_OPEN
    elif lower > optimum or upper < optimum:
        status = PROFILE_OPEN
    elif (upper - lower) > config.profile_weak_width_fraction * span:
        status = PROFILE_WEAK
    else:
        status = PROFILE_IDENTIFIABLE
    return ProfileResult(
        schema=PROFILE_SCHEMA,
        arm_id=arm_id,
        parameter_id=parameter_id,
        grid=grid,
        points=tuple(points),
        optimum=optimum,
        minimum_cost=float(minimum_data),
        threshold=float(threshold.threshold),
        threshold_detail=threshold,
        lower=lower,
        upper=upper,
        status=status,
        boundary=boundary,
    )


# ---------------------------------------------------------------------------
# Cell-block bootstrap


def cell_block_bootstrap(
    dataset: FitDataset,
    fit: ArmFit,
    *,
    config: FitConfig = DEFAULT_CONFIG,
    replicates: int | None = None,
) -> BootstrapResult:
    """Resample whole cell-line blocks with replacement and refit the arm."""

    if not isinstance(dataset, FitDataset):
        _wrong("E-SCHEMA-001", "bootstrap/dataset", "a FitDataset", None)
    if not isinstance(fit, ArmFit):
        _wrong("E-SCHEMA-001", "bootstrap/fit", "an ArmFit", None)
    if fit.status != STATUS_READY or fit.parameters is None:
        _wrong("E-CLAIM-001", "bootstrap/fit", "a READY arm fit", fit.status)
    if fit.arm_id == "B" and not dataset.arm_b_testable:  # pragma: no cover
        _wrong("E-EVIDENCE-001", "bootstrap/arm_b", "a testable arm B", None)
    count = config.bootstrap_replicates if replicates is None else replicates
    _integer(count, "bootstrap/replicates", minimum=1)
    context = _profile_context(dataset, fit.arm_id, config)
    values = _pack_parameters(fit.parameters, context.drug_ids)
    observations_by_cell: dict[int, list[int]] = defaultdict(list)
    for observation, cell in enumerate(context.cell_row):
        observations_by_cell[int(cell)].append(observation)
    cells = sorted(observations_by_cell)
    generator = np.random.Generator(np.random.PCG64(config.bootstrap_seed))
    samples: list[tuple[float, ...]] = []
    failures = 0
    for _ in range(count):
        picked = generator.integers(0, len(cells), size=len(cells))
        indices: list[int] = []
        for cell_position in picked:
            indices.extend(observations_by_cell[int(cells[int(cell_position)])])
        sub_context = _subset_context(
            context, np.asarray(indices, dtype=np.int64)
        )
        try:
            refit, result = _irls(
                sub_context,
                values,
                config,
                max_nfev=config.bootstrap_max_nfev,
                irls_iterations=2,
            )
            if result is None or not np.all(np.isfinite(refit)):
                raise FloatingPointError("bootstrap refit failed")
        except (FloatingPointError, np.linalg.LinAlgError, ValueError, ContractError):
            failures += 1
            continue
        samples.append(tuple(float(value) for value in refit))
    if samples:
        matrix = np.asarray(samples, dtype=np.float64)
        means = {
            parameter_id: float(matrix[:, index].mean())
            for index, parameter_id in enumerate(context.estimated_ids)
        }
        sds = {
            parameter_id: float(matrix[:, index].std(ddof=1))
            if matrix.shape[0] > 1
            else 0.0
            for index, parameter_id in enumerate(context.estimated_ids)
        }
        lower = {
            parameter_id: float(np.percentile(matrix[:, index], 2.5))
            for index, parameter_id in enumerate(context.estimated_ids)
        }
        upper = {
            parameter_id: float(np.percentile(matrix[:, index], 97.5))
            for index, parameter_id in enumerate(context.estimated_ids)
        }
    else:
        means = {parameter_id: 0.0 for parameter_id in context.estimated_ids}
        sds = dict(means)
        lower = dict(means)
        upper = dict(means)
    return BootstrapResult(
        schema=BOOTSTRAP_SCHEMA,
        arm_id=fit.arm_id,
        replicates=count,
        seed=config.bootstrap_seed,
        parameter_ids=tuple(context.estimated_ids),
        samples=tuple(samples),
        means=means,
        standard_deviations=sds,
        lower=lower,
        upper=upper,
        n_failed=int(failures),
    )


# ---------------------------------------------------------------------------
# Prediction (consumes the O-3b-2 node solver for the published numbers)


def predict_table(
    dataset: FitDataset,
    parameters: ModelParameters,
    table: dose_module.ObservationTable,
    *,
    backend: str = "solver",
) -> np.ndarray:
    """Predict the log2 fold change of one observation table.

    The default backend calls the frozen O-3b-2 node solver once per
    ``(cell, drug, dose)`` key; ``backend="vectorised"`` calls the numerically
    equivalent vectorised forward map used inside the fit.
    """

    if not isinstance(dataset, FitDataset):
        _wrong("E-SCHEMA-001", "predict/dataset", "a FitDataset", None)
    if not isinstance(parameters, ModelParameters):
        _wrong("E-SCHEMA-001", "predict/parameters", "ModelParameters", None)
    if backend not in ("solver", "vectorised"):
        _wrong("E-SCHEMA-001", "predict/backend", ["solver", "vectorised"], backend)
    if len(table) == 0:
        return np.empty(0, dtype=np.float64)
    for compound_id in table.compound_ids:
        if compound_id not in parameters.e_max:
            _wrong("E-REF-001", "predict/compound",
                   "an admitted drug with a fitted amplitude", compound_id)
    drug_map = {drug.compound_id: drug for drug in dataset.drugs}
    # Both paths must accept the same registered feedback and drug support.
    scales = solver.ERKNodeScales(dusp6_inhibits_erk=parameters.feedback_gain)
    if set(parameters.e_max) != set(drug_map):
        _wrong("E-REF-001", "predict/drug", "parameters for exactly the admitted drugs",
               sorted(parameters.e_max))
    for compound, kind in zip(table.compound_ids, table.drug_classes, strict=True):
        if drug_map[compound].drug_class != kind:
            _wrong("E-MAP-001", "predict/drug_class", drug_map[compound].drug_class, kind)
    for log_k in parameters.log10_potency.values():
        try:
            k = 10.0 ** log_k
        except OverflowError:
            k = math.inf
        if not math.isfinite(k) or k <= 0:
            _wrong("E-NUM-001", "predict/log10_potency", "finite positive K", log_k)
    if backend == "vectorised":
        context = _build_context(
            dataset.features,
            table,
            dataset.drugs,
            arm_id=parameters.arm_id,
            config=DEFAULT_CONFIG,
        )
        e_values = np.asarray(
            [float(parameters.e_max[compound_id]) for compound_id in context.drug_ids],
            dtype=np.float64,
        )
        context = replace(context, e_max=e_values)
        values = _pack_parameters(parameters, context.drug_ids)
        return np.asarray(context.predictions(values), dtype=np.float64)
    cell_ids: list[str] = []
    cell_index: dict[str, int] = {}
    for cell_id in table.cell_ids:
        if cell_id not in cell_index:
            cell_index[cell_id] = len(cell_ids)
            cell_ids.append(cell_id)
    activities = feature_activity_matrix(dataset.features, cell_ids)
    states = {
        cell_id: _cell_state_from_activities(activities[position])
        for position, cell_id in enumerate(cell_ids)
    }
    cache: dict[tuple[str, str, float], float] = {}
    predictions = np.empty(len(table), dtype=np.float64)
    for position in range(len(table)):
        cell_id = table.cell_ids[position]
        compound_id = table.compound_ids[position]
        dose = float(table.doses_uM[position])
        drug = drug_map.get(compound_id)
        if drug is None:
            _wrong("E-REF-001", "predict/drug", "an admitted drug", compound_id)
        key = (cell_id, compound_id, dose)
        value = cache.get(key)
        if value is None:
            response = solver.erk_dose_response_delta(
                states[cell_id],
                target_node=drug.target_node,
                e_max=float(parameters.e_max[compound_id]),
                k_uM=float(10.0 ** parameters.log10_potency[compound_id]),
                dose_uM=dose,
                amplitude=float(parameters.g_p),
                drug_id=compound_id,
                scales=scales,
            )
            value = float(response.delta)
            cache[key] = value
        predictions[position] = value
    return predictions


def predict_vector(
    dataset: FitDataset,
    parameters: ModelParameters,
    table: dose_module.ObservationTable,
) -> np.ndarray:
    """Return the vectorised-backend prediction of one observation table."""

    return predict_table(dataset, parameters, table, backend="vectorised")


# ---------------------------------------------------------------------------
# Two-arm fit


def _two_arm_reasons(
    arm_a: ArmFit,
    arm_b: ArmFit | None,
    dataset: FitDataset,
) -> tuple[str, ...]:
    reasons: set[str] = set()
    if not dataset.arm_b_testable:
        reasons.add("arm_b_not_testable_without_anchor")
    if dataset.admission_status != STATUS_READY:
        reasons.add("admission_not_testable")
    for arm in (arm_a, arm_b):
        if arm is not None and arm.status != STATUS_READY:
            reasons.update(arm.reasons)
        elif arm is not None and arm.status == STATUS_READY:
            pass
    return tuple(sorted(reasons))


def fit_two_arms(
    dataset: FitDataset,
    *,
    config: FitConfig = DEFAULT_CONFIG,
    bootstrap: bool = False,
) -> TwoArmFit:
    """Fit both arms on the same frozen training side and sealed split."""

    if not isinstance(dataset, FitDataset):
        _wrong("E-SCHEMA-001", "two_arms/dataset", "a FitDataset", None)
    alignment = verify_contract_algorithm_alignment(dataset.arms)
    if alignment:  # pragma: no cover - frozen contract drift
        _wrong("E-CLAIM-001", "two_arms/contract_alignment", (), alignment)
    arm_a = fit_arm(dataset, "A", config=config, bootstrap=bootstrap)
    arm_b: ArmFit | None = None
    if dataset.arm_b_testable:
        arm_b = fit_arm(dataset, "B", config=config, bootstrap=bootstrap)
    reasons = _two_arm_reasons(arm_a, arm_b, dataset)
    both_ready = (
        arm_a.status == STATUS_READY
        and arm_b is not None
        and arm_b.status == STATUS_READY
    )
    if both_ready and dataset.arm_b_testable and dataset.admission_status == STATUS_READY:
        status = STATUS_READY
        reasons = ()
    elif (
        dataset.admission_status != STATUS_READY
        or not dataset.arm_b_testable
        or arm_a.status == STATUS_NOT_TESTABLE
        or (arm_b is not None and arm_b.status == STATUS_NOT_TESTABLE)
    ):
        status = STATUS_NOT_TESTABLE
    else:
        status = STATUS_REFUSED
    return TwoArmFit(
        schema=FIT_SCHEMA,
        model_id=MODEL_ID,
        dataset_digest=dataset.digest,
        split_digest=dataset.split.digest,
        arms_digest=dataset.arms.digest,
        config_digest=config.digest,
        status=status,
        reasons=tuple(sorted(set(reasons))),
        arm_a=arm_a,
        arm_b=arm_b,
        arm_b_testable=dataset.arm_b_testable,
        contract_alignment=_alignment_mapping(dataset.arms),
    )


# ---------------------------------------------------------------------------
# Self-authored synthetic study (offline; no real bytes, no network)


@dataclass(frozen=True)
class SyntheticDrug:
    """One declared synthetic drug with its truth values."""

    compound_id: str
    name: str
    drug_class: str
    target_genes: tuple[str, ...]
    e_true: float
    log10_k_true: float

    def __post_init__(self) -> None:
        _text(self.compound_id, "synthetic_drug/compound_id")
        _text(self.name, "synthetic_drug/name")
        if self.drug_class not in contract_module.ADMITTED_DRUG_CLASSES:
            _wrong("E-MAP-001", "synthetic_drug/drug_class",
                   list(contract_module.ADMITTED_DRUG_CLASSES), self.drug_class)
        expected_genes = contract_module.CLASS_TARGET_GENES[self.drug_class]
        if not self.target_genes or not set(self.target_genes) <= set(expected_genes):
            _wrong("E-MAP-001", "synthetic_drug/target_genes",
                   sorted(expected_genes), list(self.target_genes))
        _fraction(self.e_true, f"synthetic_drug/{self.compound_id}/e_true")
        if not 0.0 < float(self.e_true) <= 1.0:
            _wrong("E-NUM-001", f"synthetic_drug/{self.compound_id}/e_true",
                   "a value in (0, 1]", self.e_true)
        _number(self.log10_k_true, f"synthetic_drug/{self.compound_id}/log10_k_true")

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "name": self.name,
            "drug_class": self.drug_class,
            "target_genes": list(self.target_genes),
            "e_true": self.e_true,
            "log10_k_true": self.log10_k_true,
        }


_DEFAULT_SYNTHETIC_DRUGS: tuple[SyntheticDrug, ...] = (
    SyntheticDrug("BRD-K9SYN0001-001-01-1", "syn-mek-inhibitor-1", "mek_inhibitor",
                  ("MAP2K1",), 0.55, -1.00),
    SyntheticDrug("BRD-K9SYN0002-001-01-1", "syn-mek-inhibitor-2", "mek_inhibitor",
                  ("MAP2K1",), 0.70, -0.52),
    SyntheticDrug("BRD-K9SYN0003-001-01-1", "syn-mek-inhibitor-3", "mek_inhibitor",
                  ("MAP2K1",), 0.60, -1.30),
    SyntheticDrug("BRD-K9SYN0004-001-01-1", "syn-raf-inhibitor-1", "raf_inhibitor",
                  ("RAF1",), 0.50, -0.70),
    SyntheticDrug("BRD-K9SYN0005-001-01-1", "syn-raf-inhibitor-2", "raf_inhibitor",
                  ("BRAF",), 0.90, -0.30),
    SyntheticDrug("BRD-K9SYN0006-001-01-1", "syn-raf-inhibitor-3", "raf_inhibitor",
                  ("RAF1",), 0.40, -1.60),
)


@dataclass(frozen=True)
class SyntheticSpec:
    """Declared synthetic study recipe (self-authored; deterministic)."""

    n_cells: int = 96
    tissues: tuple[str, ...] = ("lung", "skin", "colon", "pancreas")
    genotype_patterns: int = 3
    doses_uM: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    drugs: tuple[SyntheticDrug, ...] = _DEFAULT_SYNTHETIC_DRUGS
    g_p_true: float = 4.0
    feedback_true: float = 0.5
    noise_sigma: float = 0.08
    outlier_fraction: float = 0.0
    outlier_shift: float = 2.0
    missing_fraction: float = 0.0
    seed: int = 20261212
    validation_fraction: float = 0.25
    potency_reference_uM: float = 0.2

    def __post_init__(self) -> None:
        _integer(self.n_cells, "synthetic/n_cells", minimum=12)
        if len(self.tissues) < 1:
            _wrong("E-NUM-001", "synthetic/tissues", "at least one tissue", ())
        _integer(self.genotype_patterns, "synthetic/genotype_patterns", minimum=1)
        doses = tuple(sorted(set(_positive(dose, "synthetic/doses_uM")
                                 for dose in self.doses_uM)))
        if len(doses) < 4:
            _wrong("E-NUM-001", "synthetic/doses_uM", "at least four doses", doses)
        object.__setattr__(self, "doses_uM", doses)
        if not isinstance(self.drugs, tuple) or len(self.drugs) < 4:
            _wrong("E-NUM-001", "synthetic/drugs",
                   "at least four synthetic drugs", None)
        identifiers = [drug.compound_id for drug in self.drugs]
        if identifiers != sorted(set(identifiers)):
            _wrong("E-MAP-001", "synthetic/drugs", "sorted unique compound ids",
                   identifiers)
        classes = {drug.drug_class for drug in self.drugs}
        if len(classes) < 2:
            _wrong("E-NUM-001", "synthetic/drugs",
                   "both RAF and MEK classes", sorted(classes))
        _positive(self.g_p_true, "synthetic/g_p_true")
        _non_negative(self.feedback_true, "synthetic/feedback_true")
        _positive(self.noise_sigma, "synthetic/noise_sigma")
        _fraction(self.outlier_fraction, "synthetic/outlier_fraction")
        _number(self.outlier_shift, "synthetic/outlier_shift")
        _fraction(self.missing_fraction, "synthetic/missing_fraction")
        _integer(self.seed, "synthetic/seed")
        _fraction(self.validation_fraction, "synthetic/validation_fraction")
        _positive(self.potency_reference_uM, "synthetic/potency_reference_uM")

    @property
    def digest(self) -> str:
        return stable_digest(
            {
                "n_cells": self.n_cells,
                "tissues": list(self.tissues),
                "genotype_patterns": self.genotype_patterns,
                "doses_uM": list(self.doses_uM),
                "drugs": [drug.to_dict() for drug in self.drugs],
                "g_p_true": self.g_p_true,
                "feedback_true": self.feedback_true,
                "noise_sigma": self.noise_sigma,
                "outlier_fraction": self.outlier_fraction,
                "outlier_shift": self.outlier_shift,
                "missing_fraction": self.missing_fraction,
                "seed": self.seed,
                "validation_fraction": self.validation_fraction,
                "potency_reference_uM": self.potency_reference_uM,
            }
        )


DEFAULT_SYNTHETIC_SPEC = SyntheticSpec()


@dataclass(frozen=True)
class SyntheticTruth:
    """The declared generating parameters of a synthetic study."""

    schema: str
    g_p: float
    feedback_gain: float
    log10_potency: Mapping[str, float]
    e_max: Mapping[str, float]
    noise_sigma: float
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != MODEL_SCHEMA:
            _wrong("E-SCHEMA-001", "truth/schema", MODEL_SCHEMA, self.schema)
        _positive(self.g_p, "truth/g_p")
        _non_negative(self.feedback_gain, "truth/feedback_gain")
        if set(self.log10_potency) != set(self.e_max):
            _wrong("E-MAP-001", "truth/drugs", "matching compound maps", None)
        object.__setattr__(self, "log10_potency",
                           MappingProxyType(dict(sorted(self.log10_potency.items()))))
        object.__setattr__(self, "e_max",
                           MappingProxyType(dict(sorted(self.e_max.items()))))
        _positive(self.noise_sigma, "truth/noise_sigma")
        object.__setattr__(self, "digest_value", stable_digest(self.to_dict()))

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "g_p": self.g_p,
            "feedback_gain": self.feedback_gain,
            "log10_potency": dict(self.log10_potency),
            "e_max": dict(self.e_max),
            "noise_sigma": self.noise_sigma,
        }


@dataclass(frozen=True)
class SyntheticStudy:
    """A complete offline synthetic O-3b study (dataset, panel, contract, truth)."""

    schema: str
    synthetic_only: bool
    network_used: bool
    spec: SyntheticSpec
    dataset: stage_o_data.StageODataset
    panel: stage_o_data.ExpressionTable
    contract: contract_module.StageO3bContract
    truth: SyntheticTruth
    anchors: tuple[contract_module.TargetInhibitionAnchor, ...]
    digest_value: str = ""

    def __post_init__(self) -> None:
        if self.schema != SYNTHETIC_SCHEMA:
            _wrong("E-SCHEMA-001", "study/schema", SYNTHETIC_SCHEMA, self.schema)
        if self.synthetic_only is not True:
            _wrong("E-SCHEMA-001", "study/synthetic_only", True, self.synthetic_only)
        if self.network_used is not False:
            _wrong("E-SCHEMA-001", "study/network_used", False, self.network_used)
        if not isinstance(self.spec, SyntheticSpec):
            _wrong("E-SCHEMA-001", "study/spec", "a SyntheticSpec", None)
        if not isinstance(self.dataset, stage_o_data.StageODataset):
            _wrong("E-SCHEMA-001", "study/dataset", "a StageODataset", None)
        if not isinstance(self.panel, stage_o_data.ExpressionTable):
            _wrong("E-SCHEMA-001", "study/panel", "an ExpressionTable", None)
        if not isinstance(self.contract, contract_module.StageO3bContract):
            _wrong("E-SCHEMA-001", "study/contract", "a StageO3bContract", None)
        if not isinstance(self.truth, SyntheticTruth):
            _wrong("E-SCHEMA-001", "study/truth", "a SyntheticTruth", None)
        object.__setattr__(self, "anchors", tuple(self.anchors))
        object.__setattr__(
            self, "digest_value",
            stable_digest(
                {
                    "schema": self.schema,
                    "synthetic_only": self.synthetic_only,
                    "network_used": self.network_used,
                    "spec": self.spec.digest,
                    "dataset": self.dataset.digest,
                    "panel": self.panel.digest,
                    "contract": self.contract.digest,
                    "truth": self.truth.digest,
                    "anchors": [anchor.digest for anchor in self.anchors],
                }
            ),
        )

    @property
    def digest(self) -> str:
        return self.digest_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "synthetic_only": self.synthetic_only,
            "network_used": self.network_used,
            "spec": {
                "n_cells": self.spec.n_cells,
                "doses_uM": list(self.spec.doses_uM),
                "seed": self.spec.seed,
            },
            "contract_id": self.contract.contract_id,
            "contract_digest": self.contract.digest,
            "split_digest": self.contract.split.digest,
            "n_original_train_cells": len(self.contract.split.original_train_cell_ids),
            "n_revision_fit_cells": len(self.contract.split.revision_fit_cell_ids),
            "n_revision_sealed_cells": len(self.contract.split.revision_sealed_cell_ids),
            "truth": self.truth.to_dict(),
            "dataset_digest": self.dataset.digest,
            "digest": self.digest,
        }


_SYNTHETIC_GENES = tuple(sorted(dose_module.EXPRESSION_GENES))


def _synthetic_cell_records(spec: SyntheticSpec) -> tuple[stage_o_data.CellLineRecord, ...]:
    records: list[stage_o_data.CellLineRecord] = []
    patterns = spec.genotype_patterns
    for index in range(spec.n_cells):
        depmap_id = f"ACH-9{index:05d}"
        tissue = spec.tissues[index % len(spec.tissues)]
        pattern = index % patterns
        states = {gene: stage_o_data.NO_RECORD for gene in stage_o_data.STATE_GENES}
        if pattern == 0:
            states["BRAF"] = stage_o_data.HOTSPOT
        elif pattern == 1:
            states["KRAS"] = stage_o_data.HOTSPOT
        generator = _rng(spec.seed, "cell_expression", depmap_id)
        expression = {
            gene: float(generator.normal(3.0, 1.0))
            for gene in stage_o_data.STATE_GENES
        }
        records.append(
            stage_o_data.CellLineRecord(
                depmap_id=depmap_id,
                ccle_name=f"SYNCELL_{index:03d}",
                tissue=tissue,
                sample_lineage=tissue,
                gene_statuses=states,
                expression=expression,
                expression_available=True,
            )
        )
    return tuple(sorted(records, key=lambda record: record.depmap_id))


def _synthetic_expression_panel(
    records: Sequence[stage_o_data.CellLineRecord], spec: SyntheticSpec
) -> stage_o_data.ExpressionTable:
    genes = _SYNTHETIC_GENES
    cell_ids = tuple(sorted(record.depmap_id for record in records))
    values = np.empty((len(cell_ids), len(genes)), dtype=np.float64)
    for row, cell_id in enumerate(cell_ids):
        generator = _rng(spec.seed, "erk_expression", cell_id)
        values[row, :] = generator.normal(3.0, 1.0, size=len(genes))
    return stage_o_data.ExpressionTable(
        schema=stage_o_data.EXPRESSION_SCHEMA,
        genes=genes,
        cell_ids=cell_ids,
        values=values,
        missing_count=0,
        file_columns=len(genes) + 1,
    )


def _synthetic_compound_records(spec: SyntheticSpec) -> tuple[stage_o_data.CompoundRecord, ...]:
    records: list[stage_o_data.CompoundRecord] = []
    for drug in spec.drugs:
        records.append(
            stage_o_data.CompoundRecord(
                compound_id=drug.compound_id,
                name=drug.name,
                names=(drug.name,),
                broad_ids=(drug.compound_id,),
                batches=("SYN_BATCH_1",),
                salts=("free-base",),
                lots=("SYN_LOT_1",),
                screens=("HTS900",),
                moa=drug.drug_class.replace("_", " "),
                moa_class=drug.drug_class.replace("_", " "),
                targets=drug.target_genes,
                condition_count=len(spec.doses_uM),
                is_redo=False,
            )
        )
    return tuple(sorted(records, key=lambda record: record.compound_id))


def _synthetic_conditions(
    compounds: Sequence[stage_o_data.CompoundRecord], spec: SyntheticSpec
) -> tuple[stage_o_data.DrugCondition, ...]:
    conditions: list[stage_o_data.DrugCondition] = []
    for compound in compounds:
        for dose in spec.doses_uM:
            conditions.append(
                stage_o_data.DrugCondition(
                    compound_id=compound.compound_id,
                    screen_id="HTS900",
                    dose_uM=float(dose),
                    broad_ids=compound.broad_ids,
                    compound_plates=("SYN_PLATE_1",),
                    moa=compound.moa,
                    moa_class=compound.moa_class,
                    targets=compound.targets,
                    is_redo=False,
                    column_count=1,
                )
            )
    return tuple(sorted(conditions, key=lambda condition: condition.key))


def _synthetic_provenance(spec: SyntheticSpec) -> stage_o_data.Provenance:
    return stage_o_data.Provenance(
        schema=stage_o_data.PROVENANCE_SCHEMA,
        snapshot_id="synthetic_o3b_self_authored",
        snapshot_date="2026-12-12",
        release="O-3b synthetic (in-memory, no real bytes)",
        reader_version=stage_o_data.READER_VERSION,
        real_data=False,
        network_used=False,
        license_id="CC0-1.0",
        license_uri="https://creativecommons.org/publicdomain/zero/1.0/",
        files=(
            stage_o_data.SourceFile(
                role="synthetic_snapshot",
                path="synthetic/o3b_in_memory",
                bytes=1,
                sha256="0" * 64,
            ),
        ),
        notes=("Self-authored deterministic Stage O-3b synthetic study.",),
    )


def _synthetic_truth(spec: SyntheticSpec) -> SyntheticTruth:
    return SyntheticTruth(
        schema=MODEL_SCHEMA,
        g_p=spec.g_p_true,
        feedback_gain=spec.feedback_true,
        log10_potency={drug.compound_id: drug.log10_k_true for drug in spec.drugs},
        e_max={drug.compound_id: drug.e_true for drug in spec.drugs},
        noise_sigma=spec.noise_sigma,
    )


def _synthetic_anchors(
    spec: SyntheticSpec, train_compounds: Sequence[str]
) -> tuple[contract_module.TargetInhibitionAnchor, ...]:
    anchors: list[contract_module.TargetInhibitionAnchor] = []
    for index, drug in enumerate(spec.drugs):
        if drug.compound_id not in set(train_compounds):
            continue
        node = contract_module.TARGET_NODE_BY_CLASS[drug.drug_class]
        fraction = float(drug.e_true)
        interval = (max(0.01, fraction - 0.05), min(1.0, fraction + 0.05))
        anchors.append(
            contract_module.build_target_inhibition_anchor(
                drug.compound_id,
                node,
                anchor_id=f"syn_anchor_{index:02d}",
                source_kind="independent_target_engagement_assay",
                source_reference=(
                    "self-authored synthetic target-engagement dilution series "
                    f"for {drug.compound_id}"
                ),
                concentration_uM=0.5,
                measured_inhibition_fraction=fraction,
                inhibition_interval=interval,
                target_genes=drug.target_genes,
                background="synthetic isogenic target-engagement background",
                context="synthetic_o3b",
            )
        )
    return tuple(anchors)


def simulate_synthetic_study(
    spec: SyntheticSpec = DEFAULT_SYNTHETIC_SPEC,
    *, fixture_root: str | Path | None = None,
) -> SyntheticStudy:
    """Build a deterministic offline synthetic O-3b study with a known truth."""

    if not isinstance(spec, SyntheticSpec):
        _wrong("E-SCHEMA-001", "synthetic/spec", "a SyntheticSpec", None)
    cells = _synthetic_cell_records(spec)
    compounds = _synthetic_compound_records(spec)
    conditions = _synthetic_conditions(compounds, spec)
    splits = stage_o_data.build_splits(
        cells,
        compounds,
        seed=spec.seed,
        validation_fraction=spec.validation_fraction,
    )
    n_cells = len(cells)
    n_conditions = len(conditions)
    placeholder = np.full((n_cells, n_conditions), np.nan, dtype=np.float64)
    placeholder_table = stage_o_data.ResponseLongTable(
        schema=stage_o_data.LONG_TABLE_SCHEMA,
        cell_ids=tuple(record.depmap_id for record in cells),
        conditions=conditions,
        values=placeholder,
    )
    skeleton = stage_o_data.StageODataset(
        schema=stage_o_data.DATASET_SCHEMA,
        snapshot_id="synthetic_o3b_self_authored",
        provenance=_synthetic_provenance(spec),
        cells=cells,
        compounds=compounds,
        table=placeholder_table,
        splits=splits,
        audit={"synthetic_only": True, "network_used": False},
    )
    panel = _synthetic_expression_panel(cells, spec)
    provisional = contract_module.seal_inner_split_from_dataset(
        skeleton,
        source_snapshot_digest="0" * 64,
        profile=contract_module.PROFILE_SYNTHETIC,
        seed=spec.seed,
        inner_fraction=DEFAULT_CONFIG.inner_fraction,
        development_inner_fraction=DEFAULT_CONFIG.development_inner_fraction,
    )
    features = dose_module.build_cell_features(
        dose_module.cell_inputs_from_dataset(skeleton, panel),
        fit_cell_ids=provisional.revision_fit_cell_ids,
    )
    truth = _synthetic_truth(spec)
    activities = feature_activity_matrix(
        features, [record.depmap_id for record in cells]
    )
    values = np.empty((n_cells, n_conditions), dtype=np.float64)
    vehicle = _vehicle_erk(activities, feedback_gain=spec.feedback_true)
    drug_position = {drug.compound_id: index for index, drug in enumerate(spec.drugs)}
    for position, condition in enumerate(conditions):
        drug = spec.drugs[drug_position[condition.compound_id]]
        index = drug_position[condition.compound_id]
        exposed = _forward_readout(
            activities,
            compound_index=np.full(n_cells, index, dtype=np.int64),
            target_is_raf=np.full(
                n_cells,
                contract_module.TARGET_NODE_BY_CLASS[drug.drug_class] == "RAF",
                dtype=bool,
            ),
            target_is_mek=np.full(
                n_cells,
                contract_module.TARGET_NODE_BY_CLASS[drug.drug_class] == "MEK",
                dtype=bool,
            ),
            doses=np.full(n_cells, condition.dose_uM, dtype=np.float64),
            log10_potency=np.full(n_cells, drug.log10_k_true, dtype=np.float64),
            e_max=np.full(n_cells, drug.e_true, dtype=np.float64),
            feedback_gain=spec.feedback_true,
        )
        values[:, position] = spec.g_p_true * (exposed - vehicle)
    for row, record in enumerate(cells):
        noise = _rng(spec.seed, "noise", record.depmap_id).normal(
            0.0, spec.noise_sigma, size=n_conditions
        )
        values[row, :] += noise
        if spec.outlier_fraction > 0.0:
            flags = _rng(spec.seed, "outlier", record.depmap_id).uniform(
                0.0, 1.0, size=n_conditions
            )
            values[row, flags < spec.outlier_fraction] += spec.outlier_shift
        if spec.missing_fraction > 0.0:
            flags = _rng(spec.seed, "missing", record.depmap_id).uniform(
                0.0, 1.0, size=n_conditions
            )
            values[row, flags < spec.missing_fraction] = np.nan
    table = stage_o_data.ResponseLongTable(
        schema=stage_o_data.LONG_TABLE_SCHEMA,
        cell_ids=tuple(record.depmap_id for record in cells),
        conditions=conditions,
        values=values,
    )
    dataset = stage_o_data.StageODataset(
        schema=stage_o_data.DATASET_SCHEMA,
        snapshot_id=skeleton.snapshot_id,
        provenance=skeleton.provenance,
        cells=cells,
        compounds=compounds,
        table=table,
        splits=splits,
        audit=dict(skeleton.audit),
    )
    snapshot = contract_module.freeze_data_snapshot(
        stage_o_data.FIXTURE_ROOT if fixture_root is None else fixture_root,
        profile=contract_module.PROFILE_SYNTHETIC,
        dataset_digest=dataset.digest,
    )
    train_compounds = tuple(sorted(splits.drug.train_compounds))
    anchors = _synthetic_anchors(spec, train_compounds)
    potency_reference = {
        drug.compound_id: spec.potency_reference_uM
        for drug in spec.drugs
        if drug.compound_id in set(train_compounds)
    }
    contract = contract_module.build_contract_from_dataset(
        dataset,
        profile=contract_module.PROFILE_SYNTHETIC,
        snapshot=snapshot,
        anchors=anchors,
        potency_reference=potency_reference,
        seed=spec.seed,
        inner_fraction=DEFAULT_CONFIG.inner_fraction,
        development_inner_fraction=DEFAULT_CONFIG.development_inner_fraction,
    )
    return SyntheticStudy(
        schema=SYNTHETIC_SCHEMA,
        synthetic_only=True,
        network_used=False,
        spec=spec,
        dataset=dataset,
        panel=panel,
        contract=contract,
        truth=truth,
        anchors=anchors,
    )


__all__ = [
    "MODULE_ID",
    "FIT_SCHEMA",
    "DATASET_SCHEMA",
    "MODEL_SCHEMA",
    "PROFILE_SCHEMA",
    "THRESHOLD_SCHEMA",
    "BOOTSTRAP_SCHEMA",
    "SYNTHETIC_SCHEMA",
    "CREATED_AT",
    "MODEL_ID",
    "LOSS_ID",
    "AGGREGATION_ID",
    "ARM_IDS",
    "STATUS_READY",
    "STATUS_REFUSED",
    "STATUS_NOT_TESTABLE",
    "FIT_STATUSES",
    "PROFILE_IDENTIFIABLE",
    "PROFILE_WEAK",
    "PROFILE_OPEN",
    "PROFILE_BOUNDARY",
    "PROFILE_STATUSES",
    "REFUSAL_CODES",
    "FEATURE_IDS",
    "FEATURE_SPECS",
    "INPUT_ACTIVITY_SCALE",
    "BRAF_EXPRESSION_INPUT_ID",
    "HILL_EXPONENT",
    "RAF_DIMER_BACKGROUND",
    "CELL_STATE_FIELD_BY_INPUT",
    "CONTRACT_PARAMETER_COVERAGE",
    "ESTIMATED_PARAMETER_NAMES",
    "FitConfig",
    "DEFAULT_CONFIG",
    "ModelParameterSpec",
    "build_parameter_specs",
    "verify_contract_algorithm_alignment",
    "ModelParameters",
    "FitDrug",
    "FitDataset",
    "build_fit_dataset",
    "training_potency_references",
    "historical_admission",
    "huber_loss",
    "huber_profile_threshold",
    "HuberThreshold",
    "ProfilePoint",
    "ProfileResult",
    "profile_parameter",
    "FitDiagnostics",
    "BootstrapResult",
    "cell_block_bootstrap",
    "ArmFit",
    "TwoArmFit",
    "fit_arm",
    "fit_two_arms",
    "predict_table",
    "predict_vector",
    "data_information_matrix",
    "feature_activity_matrix",
    "SyntheticDrug",
    "SyntheticSpec",
    "DEFAULT_SYNTHETIC_SPEC",
    "SyntheticTruth",
    "SyntheticStudy",
    "simulate_synthetic_study",
]
