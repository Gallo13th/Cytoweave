"""Stage I-1: the deterministic synthetic hidden-feedback benchmark.

This module is the *generator only* of the Stage I Round-1 benchmark
(``docs/design/stage-i-discovery-and-data-admission.md`` section 2).  It does
not fit, compare or discover mechanisms; the executable candidate models are
exposed as frozen specifications so the Stage I-2 discovery entry point can
reuse exactly the same declared dynamics.

Declared dynamics
-----------------
Three abstract pools ``A``, ``B`` and ``C`` are concentrations in uM evolving in
minutes.  ``C`` inhibits the exogenous production of ``A``::

    v0   = q_A * f(t) / (1 + gamma * C)          (external source, uM/min)
    v_AB = k_AB * A                              (A -> B, uM/min)
    v_BC = q_C * q_drug * k_BC * B               (B -> C, uM/min)
    A'   = v0 - v_AB - d_A * A
    B'   = v_AB - v_BC - d_B * B
    C'   = v_BC - d_C * C

The declared truth is the main generating mechanism ``M1`` with
``k_AB=0.36 min^-1``, ``k_BC=0.24 min^-1``, ``d_A=d_B=0.12 min^-1``,
``d_C=0.10 min^-1``, ``gamma=1.2 uM^-1``, ``A0/B0/C0=0.40/0.50/0.30 uM`` and
base input ``f0=0.60 uM/min``.  The system is positive invariant on the
non-negative orthant: every channel removes a non-negative multiple of a
non-negative state, and the only source term is non-negative.  The external
source and the three first-order clearances enter the total-pool balance
explicitly::

    A' + B' + C' = v0 - d_A*A - d_B*B - d_C*C

and every simulated trajectory carries the numerically evaluated residual.

Unit and scale convention (explicit, not silent)
------------------------------------------------
With ``c_ref = 1 uM`` the scalar solver state is ``z = x / c_ref``: the three
declared dynamic variables have unit ``"1"`` and the compartment is not
rescaled at run time.  Scaled parameters follow from the physical table:

* rate constants and clearances stay in ``1/min``;
* the feedback coefficient becomes ``gamma_scaled = gamma * c_ref`` (``"1"``);
* the input becomes ``f_scaled = f / c_ref`` (``1/min``);
* ``q_A``, ``q_C`` and ``q_drug`` are dimensionless dose/efficiency factors.

Because ``c_ref = 1 uM`` the numerical values are unchanged, but the declared
units are not.  Observations restore the physical scale explicitly,
``X = c_ref * z`` and ``Y = s * X`` with the declared instrument response
``s = 1 uM^-1``, so the median intensity is ``s * h(X)`` with ``h`` in uM.
The benchmark *solver* state is therefore exactly ``z`` and no hidden unit
conversion happens inside the solver.

Candidate mechanisms (M0-M3 candidate set, M4 negative control)
---------------------------------------------------------------
``M0`` is the incomplete baseline (no feedback term at all); ``M1`` is the
truth (``C`` inhibits the ``A`` source); ``M2`` is the same-degree-of-freedom
reverse candidate (``A`` inhibits ``B -> C``, the ``A`` source has no
feedback); ``M3`` is the competing attribution candidate (``B`` inhibits the
``A`` source).  All four differ from one another only in the declared
regulatory edge and its rate-law location.  ``M4`` replaces the feedback with an
unknown per-condition effective input ``f_j`` and is *steady-state only*: it is
never part of the time-course candidate set and is enabled only for the N0
negative control, where ``f_j = q_A f(u_j) / (1 + gamma C*_j)`` gives an exact
equivalence map between M1 and M4 at steady state.

Interventions
-------------
The explicit arm records are :data:`INTERVENTION_ARMS`: ``vehicle`` (matching
control), ``A-KO`` (``q_A=0`` from 0 min, pre-existing ``A0`` retained),
``B-KO`` (``v_BC=0`` through ``q_C=0``, ``k_AB`` unchanged, ``B0`` and ``B``
clearance retained -- a knockout is not concentration zeroing), ``C-KO``
(``v_BC=0`` and ``C0=0``), ``B-drug`` (abstract dose ``d=3`` so
``q_drug=1/(1+d)=0.25``, the whole arm is the intervention holdout) and
``input-step`` (``f=1.2 uM/min`` on ``[4, 12)`` min, base input outside).  The
input step is a declared scheduled event: the backend integrates each segment
separately and the output at an event time is the right-hand limit; the
concentration itself is continuous at the switch.  The combination arm
``a_ko_b_block`` (``q_A=0`` and ``q_C=0`` with ``d_A=d_B``) is used only by the
N1 negative control.

Sampling and observations
-------------------------
The standard grid is ``0, 1, 2, 4, 6, 12, 20, 30`` min, the sparse grid
``0, 4, 12, 30`` min and the dense grid
``0, 0.5, 1, 2, 3.9, 4, 4.1, 6, 8, 12, 20, 30`` min.  A fixed number of
repetitions are *independent destructive sample units*: one sample contributes
all readouts of one panel, the sample group inherits one split, and there is no
hidden technical replication.  Independent technical missingness is a separate
mask with its own seeded stream.  The observation model is::

    log Y | X ~ Normal(log(s * h(X)), sigma^2)

with ``s = 1 uM^-1`` and declared ``sigma``.  A fixed detection limit
``L = 0.01`` left-censors the response: a censored row reports ``Y = L`` with
``censored=True`` (its likelihood contribution is the left-tail probability),
and a strictly zero latent mean is the degenerate limit where the response is
censored with probability one and ``log(0)`` is never evaluated.

Determinism
-----------
The report seed is :data:`ROOT_SEED` (``36101``) and every stream is a PCG64
generator built from a :class:`numpy.random.SeedSequence` whose sub-stream key
is exactly ``(regime_id, truth_id, trial_id, stream_id)``.  Optimization-start,
measurement-noise, missingness and bootstrap streams are declared separately.
The generator fixes the DOP853 method with ``rtol=1e-9`` and ``atol=1e-11``.
Committed fixtures store the minimal fixed-order tables, a schema string and
SHA-256 digests; on-demand trial generation (200 independent trials per main
regime and truth) is not committed.

Negative controls
-----------------
* ``N0`` (no loop breaking, steady state): only the steady-state ``A/B/C`` of
  each fixed input level ``f_j`` are observed and the effective input may be
  unknown.  M1 and M4 have the same steady-state observation distribution, so
  the feedback is ``NOT_TESTABLE``; repeated sampling cannot remove the
  equivalence.  :func:`steady_state_equivalence` records the exact map and the
  numerical residual.
* ``N1`` (lumped ``A+B``): the ``a_ko_b_block`` combination makes
  ``f_effective = v_BC = 0`` and, with ``d_A = d_B``, the pooled trajectory is
  exactly ``(A0+B0) * exp(-d_A t)`` for *any* ``gamma`` and ``k_AB``.  The
  pooled observable is therefore degenerate between M0-M3;
  :func:`lumped_ab_prediction_UM` records the construction.

Only the small main/N0/N1 fixture is committed; :func:`generate_dataset` and
:func:`write_fixture` regenerate or extend it deterministically.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import numbers
import platform
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn

import numpy as np
import scipy

from .backends import (
    SimulationResult,
    compile as compile_backend,
    simulate as simulate_backend,
)
from .constraints import positivity
from .deterministic_npz import save_deterministic_npz
from .errors import ContractError, ValidationReport, contract_error
from .lifecycle import bind_problem
from .rates import (
    RateDAG,
    add,
    constant,
    div,
    mul,
    parameter as rate_parameter,
    state as rate_state,
)
from .reaction import propensities, state_change_matrix
from .specs import (
    DirectiveStage,
    EntitySpec,
    Hardness,
    InterventionDirective,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
    stable_digest,
)

# ---------------------------------------------------------------------------
# Fixed declarations


#: Schema strings for the frozen benchmark records and fixture.
BENCHMARK_SCHEMA = "cytoweave.stage_i.benchmark/v1"
TRAJECTORY_SCHEMA = "cytoweave.stage_i.trajectory/v1"
OBSERVED_PANEL_SCHEMA = "cytoweave.stage_i.observed_panel/v1"
DATASET_SCHEMA = "cytoweave.stage_i.dataset/v1"
FIXTURE_SCHEMA = "cytoweave.stage_i.synthetic_fixture/v1"
FIXTURE_ID = "stage_i_synthetic"

#: Fixed PCG64 root seed from the design document.
ROOT_SEED = 36101

#: Scalar-solver reference concentration.  ``z = x / c_ref``.
C_REFERENCE_UM = 1.0

#: Declared units of the three layers.
TIME_UNIT = "min"
SCALED_STATE_UNIT = "1"
PHYSICAL_STATE_UNIT = "uM"
INTENSITY_UNIT = "1"
RATE_UNIT = "1/min"

#: Fixed DOP853 tolerances (never overridden per call).
SOLVER_METHOD = "DOP853"
SOLVER_RTOL = 1e-9
SOLVER_ATOL = 1e-11
SOLVER_OPTIONS: Mapping[str, Any] = MappingProxyType(
    {"method": SOLVER_METHOD, "rtol": SOLVER_RTOL, "atol": SOLVER_ATOL},
)

#: Declared synthetic truth table (physical units).
TRUTH_KINETIC_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "k_AB": 0.36,  # min^-1
        "k_BC": 0.24,  # min^-1
        "d_A": 0.12,  # min^-1
        "d_B": 0.12,  # min^-1
        "d_C": 0.10,  # min^-1
        "gamma_per_UM": 1.2,  # uM^-1
        "q_A": 1.0,
        "q_C": 1.0,
        "q_drug": 1.0,
        "initial_UM": (0.40, 0.50, 0.30),  # A0, B0, C0 in uM
        "base_input_UM_per_min": 0.60,  # f0 in uM/min
        "reference_concentration_UM": C_REFERENCE_UM,
    }
)

#: Declared observation defaults.
DEFAULT_RESPONSE_SCALE_PER_UM = 1.0  # s = 1 uM^-1
DEFAULT_DETECTION_LIMIT = 0.01
DEFAULT_SIGMA = 0.15
POWER_SIGMAS = (0.05, 0.15, 0.35)
DEFAULT_REPETITIONS = 4
POWER_REPETITIONS = (2, 4, 8)
TRIALS_PER_REGIME = 200

#: Steady-state integration horizon for the N0 negative control.
STEADY_STATE_TIME_MIN = 600.0

#: Fixed state axis order.
STATE_IDS = ("A", "B", "C")
OWNER = "stage_i_benchmark"

#: Regime IDs and their SeedSequence indices.
REGIME_IDS = ("main", "N0", "N1")
_REGIME_INDEX = MappingProxyType({name: index for index, name in enumerate(REGIME_IDS)})

#: Generative truth mechanisms (M4 is a negative-control equivalence family).
TRUTH_MECHANISM_IDS = ("M0", "M1", "M2", "M3")
_TRUTH_INDEX = MappingProxyType(
    {name: index for index, name in enumerate(TRUTH_MECHANISM_IDS + ("M4",))}
)

#: Declared independent random streams.
STREAM_IDS = ("observation", "missing", "optimizer_start", "bootstrap")
_STREAM_INDEX = MappingProxyType({name: index for index, name in enumerate(STREAM_IDS)})

#: Sampling grids in minutes.
SAMPLING_GRIDS: Mapping[str, tuple[float, ...]] = MappingProxyType(
    {
        "standard": (0.0, 1.0, 2.0, 4.0, 6.0, 12.0, 20.0, 30.0),
        "sparse": (0.0, 4.0, 12.0, 30.0),
        "dense": (0.0, 0.5, 1.0, 2.0, 3.9, 4.0, 4.1, 6.0, 8.0, 12.0, 20.0, 30.0),
    }
)

#: Main-regime arms (the N1 combination arm is deliberately not included).
MAIN_ARM_IDS = ("vehicle", "a_ko", "b_ko", "c_ko", "b_drug", "input_step")
N0_ARM_IDS = ("vehicle",)
N1_ARM_IDS = ("a_ko_b_block",)


# ---------------------------------------------------------------------------
# Small validation helpers


def _fail(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: str = "run",
    object_ref: Any = None,
    remedy: str = "",
) -> NoReturn:
    raise contract_error(
        code,
        path,
        expected,
        actual,
        stage=stage,
        object_ref=object_ref,
        blocking_scope="run" if stage == "run" else stage,
        remedy=remedy,
    )


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", value, stage="model")
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite real scalar", value, stage="model")
    if positive and number <= 0.0:
        _fail("E-NUM-001", path, "a strictly positive scalar", value, stage="model")
    if nonnegative and number < 0.0:
        _fail("E-NUM-001", path, "a non-negative scalar", value, stage="model")
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) <= 0:
        _fail("E-NUM-001", path, "a positive integer", value, stage="model")
    return int(value)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        _fail("E-SCHEMA-001", path, "a non-empty string", value, stage="model")
    return value


#: Immutable mapping for mechanics declarations.
def _frozen_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(values))


# ---------------------------------------------------------------------------
# Candidate mechanisms


@dataclass(frozen=True)
class CandidateMechanism:
    """One declared candidate mechanism (or the M4 negative-control family).

    The candidate set M0-M3 is fixed and differs only in the declared regulatory
    edge: its source, inhibition target and rate-law location.  ``M4`` is the
    steady-state equivalence control and is never a time-course candidate.
    """

    mechanism_id: str
    role: str
    feedback_edge: tuple[str, str] | None
    inhibited_channel: str | None
    modulation: str
    source_law: str
    conversion_law: str
    free_parameters: tuple[str, ...]
    coefficient_bounds: tuple[tuple[str, float, float], ...]
    steady_state_only: bool
    description: str
    equivalence_note: str = ""

    def __post_init__(self) -> None:
        if self.mechanism_id not in TRUTH_MECHANISM_IDS + ("M4",):
            _fail("E-REF-001", "/mechanism_id", "M0, M1, M2, M3, or M4", self.mechanism_id, stage="model")
        if self.role not in {"candidate", "steady_state_control"}:
            _fail("E-SCHEMA-001", "/role", "candidate or steady_state_control", self.role, stage="model")
        if (self.role == "steady_state_control") != self.steady_state_only:
            _fail(
                "E-SCHEMA-001", "/steady_state_only",
                "True exactly for the steady-state control", self.steady_state_only, stage="model",
            )

    @property
    def digest(self) -> str:
        return stable_digest(self)


def _candidate(
    mechanism_id: str,
    *,
    feedback_edge: tuple[str, str] | None,
    inhibited_channel: str | None,
    modulation: str,
    source_law: str,
    conversion_law: str,
    free_parameters: tuple[str, ...],
    coefficient_bounds: tuple[tuple[str, float, float], ...],
    description: str,
    steady_state_only: bool = False,
    equivalence_note: str = "",
) -> CandidateMechanism:
    return CandidateMechanism(
        mechanism_id=mechanism_id,
        role="steady_state_control" if steady_state_only else "candidate",
        feedback_edge=feedback_edge,
        inhibited_channel=inhibited_channel,
        modulation=modulation,
        source_law=source_law,
        conversion_law=conversion_law,
        free_parameters=free_parameters,
        coefficient_bounds=coefficient_bounds,
        steady_state_only=steady_state_only,
        description=description,
        equivalence_note=equivalence_note,
    )


#: The frozen candidate mechanisms.  M0-M3 are the main discovery candidate set;
#: M4 exists only for the N0 steady-state negative control.
CANDIDATE_MECHANISMS: Mapping[str, CandidateMechanism] = _frozen_mapping(
    {
        "M0": _candidate(
            "M0",
            feedback_edge=None,
            inhibited_channel=None,
            modulation="none",
            source_law="v0 = q_A * f",
            conversion_law="v_BC = q_C * q_drug * k_BC * B",
            free_parameters=("k_AB", "k_BC"),
            coefficient_bounds=(("k_AB", 0.04, 1.2), ("k_BC", 0.04, 1.2)),
            description="incomplete baseline: feedback coefficient fixed at zero",
        ),
        "M1": _candidate(
            "M1",
            feedback_edge=("C", "A"),
            inhibited_channel="source_A",
            modulation="C inhibits the A source",
            source_law="v0 = q_A * f / (1 + gamma * C)",
            conversion_law="v_BC = q_C * q_drug * k_BC * B",
            free_parameters=("k_AB", "k_BC", "gamma"),
            coefficient_bounds=(("k_AB", 0.04, 1.2), ("k_BC", 0.04, 1.2), ("gamma", 0.0, 4.0)),
            description="main generating mechanism; candidate edge C -> A",
        ),
        "M2": _candidate(
            "M2",
            feedback_edge=("A", "C"),
            inhibited_channel="v_BC",
            modulation="A inhibits the B -> C conversion",
            source_law="v0 = q_A * f",
            conversion_law="v_BC = q_C * q_drug * k_BC * B / (1 + gamma * A)",
            free_parameters=("k_AB", "k_BC", "gamma"),
            coefficient_bounds=(("k_AB", 0.04, 1.2), ("k_BC", 0.04, 1.2), ("gamma", 0.0, 4.0)),
            description="reverse candidate with the same degrees of freedom",
        ),
        "M3": _candidate(
            "M3",
            feedback_edge=("B", "A"),
            inhibited_channel="source_A",
            modulation="B inhibits the A source",
            source_law="v0 = q_A * f / (1 + gamma * B)",
            conversion_law="v_BC = q_C * q_drug * k_BC * B",
            free_parameters=("k_AB", "k_BC", "gamma"),
            coefficient_bounds=(("k_AB", 0.04, 1.2), ("k_BC", 0.04, 1.2), ("gamma", 0.0, 4.0)),
            description="upstream-pool attribution competitor",
        ),
        "M4": _candidate(
            "M4",
            feedback_edge=None,
            inhibited_channel=None,
            modulation="no feedback; unknown per-condition effective input f_j",
            source_law="v0 = f_effective_j (per fixed input condition j)",
            conversion_law="v_BC = q_C * q_drug * k_BC * B",
            free_parameters=("k_AB", "k_BC", "f_effective"),
            coefficient_bounds=(("k_AB", 0.04, 1.2), ("k_BC", 0.04, 1.2)),
            description="steady-state observation-equivalence control family",
            steady_state_only=True,
            equivalence_note=(
                "For each fixed input level u_j, f_j = q_A * f(u_j) / (1 + gamma * C*_j) "
                "maps M1 steady state exactly onto M4; steady-state observations cannot "
                "distinguish them, so the feedback is NOT_TESTABLE."
            ),
        ),
    }
)


def candidate_mechanism(mechanism_id: str) -> CandidateMechanism:
    """Return the declared mechanism record for ``mechanism_id``."""

    try:
        return CANDIDATE_MECHANISMS[mechanism_id]
    except KeyError:
        _fail(
            "E-REF-001", "/mechanism_id", "a declared candidate mechanism ID",
            mechanism_id, stage="model", remedy="Use M0, M1, M2, M3, or M4.",
        )


# ---------------------------------------------------------------------------
# Truth


@dataclass(frozen=True)
class BenchmarkTruth:
    """The declared synthetic truth in physical units (uM, min).

    The record keeps the physical-unit truth table from the design document;
    :meth:`scaled_parameters` performs the explicit ``c_ref`` conversion used by
    the scalar solver.  ``truth_id`` names the mechanism that generated the
    data, so the N3 no-edge and wrong-direction controls generate with M0/M2/M3.
    """

    truth_id: str
    k_AB: float
    k_BC: float
    d_A: float
    d_B: float
    d_C: float
    gamma_per_UM: float
    q_A: float = 1.0
    q_C: float = 1.0
    q_drug: float = 1.0
    initial_UM: tuple[float, float, float] = (0.40, 0.50, 0.30)
    base_input_UM_per_min: float = 0.60
    reference_concentration_UM: float = C_REFERENCE_UM

    def __post_init__(self) -> None:
        if self.truth_id not in TRUTH_MECHANISM_IDS:
            _fail(
                "E-REF-001", "/truth_id", "M0, M1, M2, or M3",
                self.truth_id, stage="model",
                remedy="M4 is a steady-state equivalence control, not a generative truth.",
            )
        for name in ("k_AB", "k_BC", "d_A", "d_B", "d_C"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name, positive=True))
        object.__setattr__(
            self, "gamma_per_UM", _finite(self.gamma_per_UM, "/gamma_per_UM", nonnegative=True),
        )
        for name in ("q_A", "q_C", "q_drug"):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name, nonnegative=True))
        initial = tuple(self.initial_UM)
        if len(initial) != len(STATE_IDS):
            _fail("E-SCHEMA-001", "/initial_UM", "three initial concentrations A, B, C", initial, stage="model")
        initial_values = tuple(
            _finite(value, f"/initial_UM/{state}", nonnegative=True)
            for state, value in zip(STATE_IDS, initial)
        )
        object.__setattr__(self, "initial_UM", initial_values)
        object.__setattr__(
            self, "base_input_UM_per_min",
            _finite(self.base_input_UM_per_min, "/base_input_UM_per_min", positive=True),
        )
        object.__setattr__(
            self, "reference_concentration_UM",
            _finite(self.reference_concentration_UM, "/reference_concentration_UM", positive=True),
        )

    @property
    def mechanism(self) -> CandidateMechanism:
        return CANDIDATE_MECHANISMS[self.truth_id]

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def scaled_parameters(self) -> Mapping[str, float]:
        """Return the ``c_ref``-scaled parameters declared for the solver.

        Physical rate constants and clearances are already ``1/min``; the
        feedback coefficient becomes ``gamma * c_ref`` and the input
        ``f / c_ref``.
        """

        reference = self.reference_concentration_UM
        return MappingProxyType(
            {
                "k_AB": self.k_AB,
                "k_BC": self.k_BC,
                "d_A": self.d_A,
                "d_B": self.d_B,
                "d_C": self.d_C,
                "gamma": self.gamma_per_UM * reference,
                "q_A": self.q_A,
                "q_C": self.q_C,
                "q_drug": self.q_drug,
                "f_in": self.base_input_UM_per_min / reference,
            }
        )

    def initial_scaled(self) -> Mapping[str, float]:
        reference = self.reference_concentration_UM
        return MappingProxyType(
            {state: value / reference for state, value in zip(STATE_IDS, self.initial_UM)}
        )


def truth_for_mechanism(mechanism_id: str, **overrides: Any) -> BenchmarkTruth:
    """Build a truth record for a generating mechanism.

    ``M0`` has ``gamma=0`` by construction (no feedback term), ``M1``/``M2``/
    ``M3`` use the declared ``gamma=1.2 uM^-1``.  Keyword ``overrides`` are the
    same field names as :class:`BenchmarkTruth` and are validated by it.
    """

    values = dict(TRUTH_KINETIC_DEFAULTS)
    values["gamma_per_UM"] = 0.0 if mechanism_id == "M0" else TRUTH_KINETIC_DEFAULTS["gamma_per_UM"]
    values.update(overrides)
    return BenchmarkTruth(truth_id=mechanism_id, **values)


# ---------------------------------------------------------------------------
# Intervention arms


@dataclass(frozen=True)
class InterventionArm:
    """Explicit intervention-arm record.

    A knockout is an abstract operator, never an observed concentration: the
    effect and the application time are recorded, and only the named parameter
    (or the declared initial override) changes.  Input events are declared
    physical ``(time_min, f_uM_per_min)`` pairs and are applied right-continuously.
    """

    arm_id: str
    target: str
    effect: str
    control_arm_id: str | None
    application_time_min: tuple[float, ...]
    parameter_overrides: tuple[tuple[str, float], ...] = ()
    initial_overrides_UM: tuple[tuple[str, float], ...] = ()
    input_schedule_UM_per_min: tuple[tuple[float, float], ...] = ()
    role: str = "intervention"
    holdout_role: str | None = None
    notes: str = ""
    sample_time_role: str = (
        "destructive samples are collected at every declared design sampling time; "
        "the group split role is owned by BenchmarkDesign.sample_split"
    )
    processing_time_role: str = (
        "samples are processed after collection; no processing-time offset is modelled "
        "by the synthetic generator"
    )

    def __post_init__(self) -> None:
        _string(self.arm_id, "/arm_id")
        _string(self.target, "/target")
        _string(self.effect, "/effect")
        _string(self.sample_time_role, "/sample_time_role")
        _string(self.processing_time_role, "/processing_time_role")
        times = tuple(float(value) for value in self.application_time_min)
        if not times or any(not math.isfinite(value) or value < 0.0 for value in times):
            _fail("E-TIME-001", "/application_time_min", "non-empty non-negative event times",
                  self.application_time_min, stage="model")
        object.__setattr__(self, "application_time_min", times)
        overrides = tuple((str(name), _finite(value, f"/parameter_overrides/{name}")) for name, value in self.parameter_overrides)
        initial = tuple(
            (str(name), _finite(value, f"/initial_overrides_UM/{name}", nonnegative=True))
            for name, value in self.initial_overrides_UM
        )
        schedule = tuple(
            (float(time), _finite(value, f"/input_schedule_UM_per_min/{index}", nonnegative=True))
            for index, (time, value) in enumerate(self.input_schedule_UM_per_min)
        )
        if schedule:
            schedule_times = [time for time, _ in schedule]
            if schedule_times != sorted(schedule_times) or len(set(schedule_times)) != len(schedule_times):
                _fail("E-TIME-001", "/input_schedule_UM_per_min", "strictly increasing event times",
                      self.input_schedule_UM_per_min, stage="model")
        object.__setattr__(self, "parameter_overrides", overrides)
        object.__setattr__(self, "initial_overrides_UM", initial)
        object.__setattr__(self, "input_schedule_UM_per_min", schedule)
        if self.role not in {"matching_control", "intervention", "input_event", "negative_control"}:
            _fail("E-SCHEMA-001", "/role", "matching_control, intervention, input_event, or negative_control",
                  self.role, stage="model")

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def parameter_override_map(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.parameter_overrides))

    @property
    def initial_override_map(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.initial_overrides_UM))

    def input_value_UM_per_min(self, time_min: float) -> float | None:
        """Return the right-continuous scheduled input, or ``None`` if none."""

        if not self.input_schedule_UM_per_min:
            return None
        value = None
        for event_time, scheduled in self.input_schedule_UM_per_min:
            if float(time_min) >= event_time:
                value = scheduled
        return value


def _arm(
    arm_id: str,
    target: str,
    effect: str,
    control_arm_id: str | None,
    application_time_min: tuple[float, ...],
    *,
    parameter_overrides: tuple[tuple[str, float], ...] = (),
    initial_overrides_UM: tuple[tuple[str, float], ...] = (),
    input_schedule_UM_per_min: tuple[tuple[float, float], ...] = (),
    role: str = "intervention",
    holdout_role: str | None = None,
    notes: str = "",
    sample_time_role: str = (
        "destructive samples are collected at every declared design sampling time; "
        "the group split role is owned by BenchmarkDesign.sample_split"
    ),
    processing_time_role: str = (
        "samples are processed after collection; no processing-time offset is modelled "
        "by the synthetic generator"
    ),
) -> InterventionArm:
    return InterventionArm(
        arm_id=arm_id,
        target=target,
        effect=effect,
        control_arm_id=control_arm_id,
        application_time_min=application_time_min,
        parameter_overrides=parameter_overrides,
        initial_overrides_UM=initial_overrides_UM,
        input_schedule_UM_per_min=input_schedule_UM_per_min,
        role=role,
        holdout_role=holdout_role,
        notes=notes,
        sample_time_role=sample_time_role,
        processing_time_role=processing_time_role,
    )


#: All declared synthetic intervention arms.
INTERVENTION_ARMS: Mapping[str, InterventionArm] = _frozen_mapping(
    {
        "vehicle": _arm(
            "vehicle",
            target="whole system",
            effect="q_A=q_C=q_drug=1 with the base input f=0.60 uM/min",
            control_arm_id=None,
            application_time_min=(0.0,),
            parameter_overrides=(("q_A", 1.0), ("q_C", 1.0), ("q_drug", 1.0)),
            role="matching_control",
            notes="matched control; the 20/30 min samples are the time holdout",
        ),
        "a_ko": _arm(
            "a_ko",
            target="q_A (exogenous A source)",
            effect="q_A=0 from 0 min; pre-existing A0 is retained and A clearance/forward conversion continue",
            control_arm_id="vehicle",
            application_time_min=(0.0,),
            parameter_overrides=(("q_A", 0.0),),
            notes="cuts the source; it does not zero the A concentration",
        ),
        "b_ko": _arm(
            "b_ko",
            target="v_BC through q_C",
            effect="q_C=0 so v_BC=0 from 0 min; k_AB unchanged; B0 and B clearance retained",
            control_arm_id="vehicle",
            application_time_min=(0.0,),
            parameter_overrides=(("q_C", 0.0),),
            notes="abstract loss of B function; a knockout is not concentration zeroing",
        ),
        "c_ko": _arm(
            "c_ko",
            target="v_BC through q_C and the C initial condition",
            effect="q_C=0 so v_BC=0 from 0 min and C0 is overridden to 0 uM",
            control_arm_id="vehicle",
            application_time_min=(0.0,),
            parameter_overrides=(("q_C", 0.0),),
            initial_overrides_UM=(("C", 0.0),),
            notes="both the production block and the initial-state override are booked",
        ),
        "b_drug": _arm(
            "b_drug",
            target="q_drug (partial B -> C block)",
            effect="abstract dose d=3 from 0 min, q_drug=1/(1+d)=0.25",
            control_arm_id="vehicle",
            application_time_min=(0.0,),
            parameter_overrides=(("q_drug", 0.25),),
            holdout_role="intervention_holdout",
            notes="the whole arm is the held-out intervention",
        ),
        "input_step": _arm(
            "input_step",
            target="f(t) (declared deterministic input event)",
            effect="f=1.2 uM/min on [4,12) min and 0.60 uM/min outside; concentrations are continuous at the switch",
            control_arm_id="vehicle",
            application_time_min=(4.0, 12.0),
            input_schedule_UM_per_min=((4.0, 1.2), (12.0, 0.60)),
            role="input_event",
            notes="scheduled event; outputs at event times use the right-hand limit",
        ),
        "a_ko_b_block": _arm(
            "a_ko_b_block",
            target="q_A and v_BC",
            effect="q_A=0 and q_C=0 from 0 min; with d_A=d_B the pooled A+B decays as (A0+B0)exp(-d_A t)",
            control_arm_id="vehicle",
            application_time_min=(0.0,),
            parameter_overrides=(("q_A", 0.0), ("q_C", 0.0)),
            role="negative_control",
            notes="N1 lumped-observable degeneracy construction; used only by the N1 design",
        ),
    }
)


def intervention_arm(arm_id: str) -> InterventionArm:
    """Return the declared arm record for ``arm_id``."""

    try:
        return INTERVENTION_ARMS[arm_id]
    except KeyError:
        _fail("E-REF-001", "/arm_id", "a declared intervention arm ID", arm_id, stage="model")


# ---------------------------------------------------------------------------
# Observation panels


@dataclass(frozen=True)
class ObservableDefinition:
    """One declared readout: a name and the physical state combination it sums."""

    observable_id: str
    state_refs: tuple[str, ...]
    panel_id: str
    description: str

    def __post_init__(self) -> None:
        _string(self.observable_id, "/observable_id")
        refs = tuple(self.state_refs)
        if not refs or any(ref not in STATE_IDS for ref in refs) or len(set(refs)) != len(refs):
            _fail("E-OBS-001", "/state_refs", "unique declared A/B/C state references", refs, stage="model")
        object.__setattr__(self, "state_refs", refs)
        _string(self.panel_id, "/panel_id")
        _string(self.description, "/description")

    @property
    def digest(self) -> str:
        return stable_digest(self)


#: Declared observation panels (a design selects exactly one).
OBSERVABLE_PANELS: Mapping[str, tuple[ObservableDefinition, ...]] = _frozen_mapping(
    {
        "abc": (
            ObservableDefinition("A", ("A",), "abc", "A concentration; median intensity s*A"),
            ObservableDefinition("B", ("B",), "abc", "B concentration; median intensity s*B"),
            ObservableDefinition("C", ("C",), "abc", "C concentration; median intensity s*C"),
        ),
        "ac": (
            ObservableDefinition("A", ("A",), "ac", "A concentration; median intensity s*A"),
            ObservableDefinition("C", ("C",), "ac", "C concentration; median intensity s*C"),
        ),
        "ab_pooled": (
            ObservableDefinition(
                "A_plus_B", ("A", "B"), "ab_pooled",
                "lumped A+B concentration; median intensity s*(A+B)",
            ),
        ),
    }
)

PANEL_IDS = tuple(OBSERVABLE_PANELS)


# ---------------------------------------------------------------------------
# Design


@dataclass(frozen=True)
class BenchmarkDesign:
    """One frozen sampling / observation design (grid, arms, panel, noise).

    ``split`` is inherited by the whole destructive sample group, never by an
    individual readout: the vehicle samples at 20/30 min are the declared time
    holdout and the whole B-drug arm is the intervention holdout.
    """

    design_id: str
    regime_id: str
    grid_id: str
    time_points_min: tuple[float, ...]
    input_levels_UM_per_min: tuple[float, ...]
    repetitions: int
    panel_id: str
    arm_ids: tuple[str, ...]
    sigma: float = DEFAULT_SIGMA
    response_scale_per_UM: float = DEFAULT_RESPONSE_SCALE_PER_UM
    detection_limit: float = DEFAULT_DETECTION_LIMIT
    missing_rate: float = 0.0
    steady_state: bool = False
    reference_concentration_UM: float = C_REFERENCE_UM

    def __post_init__(self) -> None:
        _string(self.design_id, "/design_id")
        if self.regime_id not in REGIME_IDS:
            _fail("E-REF-001", "/regime_id", "main, N0, or N1", self.regime_id, stage="model")
        _string(self.grid_id, "/grid_id")
        times = tuple(float(value) for value in self.time_points_min)
        if (
            not times
            or any(not math.isfinite(value) or value < 0.0 for value in times)
            or any(right <= left for left, right in zip(times, times[1:]))
        ):
            _fail("E-TIME-001", "/time_points_min", "strictly increasing finite non-negative times",
                  self.time_points_min, stage="model")
        if self.grid_id in SAMPLING_GRIDS and times != tuple(SAMPLING_GRIDS[self.grid_id]):
            _fail(
                "E-TIME-001", "/time_points_min",
                f"the declared {self.grid_id!r} grid {SAMPLING_GRIDS[self.grid_id]}", times, stage="model",
            )
        object.__setattr__(self, "time_points_min", times)
        levels = tuple(float(value) for value in self.input_levels_UM_per_min)
        if not levels:
            _fail("E-SCHEMA-001", "/input_levels_UM_per_min", "at least one input level", levels, stage="model")
        levels = tuple(_finite(value, f"/input_levels_UM_per_min/{index}", positive=True) for index, value in enumerate(levels))
        object.__setattr__(self, "input_levels_UM_per_min", levels)
        object.__setattr__(self, "repetitions", _positive_int(self.repetitions, "/repetitions"))
        if self.panel_id not in OBSERVABLE_PANELS:
            _fail("E-OBS-001", "/panel_id", "a declared observation panel", self.panel_id, stage="model")
        arms = tuple(self.arm_ids)
        if not arms or any(arm not in INTERVENTION_ARMS for arm in arms):
            _fail("E-INT-001", "/arm_ids", "declared intervention arm IDs", arms, stage="model")
        if len(set(arms)) != len(arms):
            _fail("E-INT-001", "/arm_ids", "unique arm IDs", arms, stage="model")
        object.__setattr__(self, "arm_ids", arms)
        object.__setattr__(self, "sigma", _finite(self.sigma, "/sigma", positive=True))
        object.__setattr__(
            self, "response_scale_per_UM",
            _finite(self.response_scale_per_UM, "/response_scale_per_UM", positive=True),
        )
        object.__setattr__(
            self, "detection_limit", _finite(self.detection_limit, "/detection_limit", positive=True),
        )
        object.__setattr__(self, "missing_rate", _finite(self.missing_rate, "/missing_rate", nonnegative=True))
        if self.missing_rate >= 1.0:
            _fail("E-OBS-001", "/missing_rate", "a rate in [0, 1)", self.missing_rate, stage="model")
        object.__setattr__(
            self, "reference_concentration_UM",
            _finite(self.reference_concentration_UM, "/reference_concentration_UM", positive=True),
        )
        if not isinstance(self.steady_state, bool):
            _fail("E-SCHEMA-001", "/steady_state", "a boolean", self.steady_state, stage="model")

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def observables(self) -> tuple[ObservableDefinition, ...]:
        return OBSERVABLE_PANELS[self.panel_id]

    @property
    def sample_count(self) -> int:
        return len(self.arm_ids) * len(self.input_levels_UM_per_min) * len(self.time_points_min) * self.repetitions

    @property
    def row_count(self) -> int:
        return self.sample_count * len(self.observables)

    def sample_split(self, arm_id: str, time_min: float) -> str:
        """Return the split inherited by the whole destructive sample group."""

        if self.regime_id != "main":
            return "diagnostic"
        if arm_id == "b_drug":
            return "intervention_holdout"
        if arm_id == "vehicle" and any(math.isclose(float(time_min), value, abs_tol=1e-12) for value in (20.0, 30.0)):
            return "time_holdout"
        return "train"

    def split_definition(self) -> Mapping[str, Any]:
        """Return the declared split rules as a pure-data record."""

        if self.regime_id != "main":
            return MappingProxyType({"regime": self.regime_id, "role": "diagnostic", "holdouts": ()})
        return MappingProxyType(
            {
                "regime": "main",
                "unit": "destructive sample group",
                "holdouts": (
                    {"kind": "time_holdout", "arm_ids": ("vehicle",), "times_min": (20.0, 30.0)},
                    {"kind": "intervention_holdout", "arm_ids": ("b_drug",), "times_min": None},
                ),
                "rules": (
                    "vehicle samples at 20/30 min are the time holdout",
                    "every B-drug sample is the held-out intervention arm",
                    "all other samples are training samples",
                ),
            }
        )


def _design_id(regime: str, grid_id: str, repetitions: int, sigma: float, panel_id: str, missing_rate: float) -> str:
    sigma_text = f"{sigma:g}"
    missing_text = "" if missing_rate == 0.0 else f"-missing{missing_rate:g}"
    return f"stage_i:{regime}:{grid_id}:r{repetitions}:s{sigma_text}:{panel_id}{missing_text}"


def main_design(
    *,
    grid_id: str = "standard",
    repetitions: int = DEFAULT_REPETITIONS,
    sigma: float = DEFAULT_SIGMA,
    panel_id: str = "abc",
    missing_rate: float = 0.0,
) -> BenchmarkDesign:
    """Build a main-regime design (all six arms on a declared sampling grid)."""

    if grid_id not in SAMPLING_GRIDS:
        _fail("E-REF-001", "/grid_id", "one of the declared sampling grids", grid_id, stage="model")
    return BenchmarkDesign(
        design_id=_design_id("main", grid_id, repetitions, sigma, panel_id, missing_rate),
        regime_id="main",
        grid_id=grid_id,
        time_points_min=SAMPLING_GRIDS[grid_id],
        input_levels_UM_per_min=(TRUTH_KINETIC_DEFAULTS["base_input_UM_per_min"],),
        repetitions=repetitions,
        panel_id=panel_id,
        arm_ids=MAIN_ARM_IDS,
        sigma=sigma,
        missing_rate=missing_rate,
    )


def n0_steady_state_design(
    *,
    repetitions: int = DEFAULT_REPETITIONS,
    sigma: float = DEFAULT_SIGMA,
    panel_id: str = "abc",
    input_levels_UM_per_min: tuple[float, ...] = (0.60, 1.20),
) -> BenchmarkDesign:
    """Build the N0 steady-state negative-control design.

    Each declared input level is a separate condition observed only after the
    system has reached steady state; the effective input may be unknown.
    """

    return BenchmarkDesign(
        design_id=_design_id("N0", "steady_state", repetitions, sigma, panel_id, 0.0),
        regime_id="N0",
        grid_id="steady_state",
        time_points_min=(STEADY_STATE_TIME_MIN,),
        input_levels_UM_per_min=input_levels_UM_per_min,
        repetitions=repetitions,
        panel_id=panel_id,
        arm_ids=N0_ARM_IDS,
        sigma=sigma,
        steady_state=True,
    )


def n1_lumped_observable_design(
    *,
    grid_id: str = "standard",
    repetitions: int = DEFAULT_REPETITIONS,
    sigma: float = DEFAULT_SIGMA,
) -> BenchmarkDesign:
    """Build the N1 pooled A+B negative-control design.

    The only arm is the ``a_ko_b_block`` combination and the only observable is
    the lumped ``A+B`` response, which is exactly degenerate across M0-M3 when
    ``d_A = d_B``.
    """

    if grid_id not in SAMPLING_GRIDS:
        _fail("E-REF-001", "/grid_id", "one of the declared sampling grids", grid_id, stage="model")
    return BenchmarkDesign(
        design_id=_design_id("N1", grid_id, repetitions, sigma, "ab_pooled", 0.0),
        regime_id="N1",
        grid_id=grid_id,
        time_points_min=SAMPLING_GRIDS[grid_id],
        input_levels_UM_per_min=(TRUTH_KINETIC_DEFAULTS["base_input_UM_per_min"],),
        repetitions=repetitions,
        panel_id="ab_pooled",
        arm_ids=N1_ARM_IDS,
        sigma=sigma,
    )


def design_for_regime(
    regime_id: str,
    *,
    grid_id: str = "standard",
    repetitions: int = DEFAULT_REPETITIONS,
    sigma: float = DEFAULT_SIGMA,
    panel_id: str | None = None,
) -> BenchmarkDesign:
    """Return the declared design builder result for ``regime_id``."""

    if regime_id == "main":
        return main_design(grid_id=grid_id, repetitions=repetitions, sigma=sigma, panel_id=panel_id or "abc")
    if regime_id == "N0":
        return n0_steady_state_design(repetitions=repetitions, sigma=sigma, panel_id=panel_id or "abc")
    if regime_id == "N1":
        if panel_id not in (None, "ab_pooled"):
            _fail("E-OBS-001", "/panel_id", "the pooled A+B panel for N1", panel_id, stage="model")
        return n1_lumped_observable_design(grid_id=grid_id, repetitions=repetitions, sigma=sigma)
    _fail("E-REF-001", "/regime_id", "main, N0, or N1", regime_id, stage="model")


# ---------------------------------------------------------------------------
# Seeded streams


def _stream_index(mapping: Mapping[str, int], value: str, path: str) -> int:
    try:
        return mapping[value]
    except KeyError:
        _fail("E-REF-001", path, "a declared key", value, stage="model")


def seed_sequence_for(regime_id: str, truth_id: str, trial_id: int, stream_id: str) -> np.random.SeedSequence:
    """Return the declared SeedSequence keyed by ``(regime, truth, trial, stream)``.

    The root entropy is the fixed report seed :data:`ROOT_SEED`; the spawn key is
    the four declared integer indices.  ``trial_id`` is validated as a
    non-negative integer so no silent coercion enters the key.
    """

    regime = _stream_index(_REGIME_INDEX, regime_id, "/regime_id")
    truth = _stream_index(_TRUTH_INDEX, truth_id, "/truth_id")
    stream = _stream_index(_STREAM_INDEX, stream_id, "/stream_id")
    if isinstance(trial_id, bool) or not isinstance(trial_id, numbers.Integral) or int(trial_id) < 0:
        _fail("E-NUM-001", "/trial_id", "a non-negative integer trial ID", trial_id, stage="model")
    return np.random.SeedSequence(entropy=ROOT_SEED, spawn_key=(regime, truth, int(trial_id), stream))


def generator_for(regime_id: str, truth_id: str, trial_id: int, stream_id: str) -> np.random.Generator:
    """Return the declared deterministic PCG64 generator for one stream."""

    return np.random.Generator(np.random.PCG64(seed_sequence_for(regime_id, truth_id, trial_id, stream_id)))


# ---------------------------------------------------------------------------
# Candidate ModelSpec construction


def _dag(nodes: Sequence[Any], output: str) -> RateDAG:
    return RateDAG(tuple(nodes), output)


def _state(name: str) -> Any:
    return rate_state(name, name=name)


def _parameter(name: str) -> Any:
    return rate_parameter(name, name=name)


def _source_dag(mechanism_id: str) -> RateDAG:
    """Build the declared exogenous-source rate DAG for one mechanism."""

    if mechanism_id == "M4":
        return _dag((rate_parameter("f_effective", name="f_effective", unit=RATE_UNIT),), "f_effective")
    node_q_a = _parameter("q_A")
    node_f_in = _parameter("f_in")
    if mechanism_id in {"M0", "M2"}:
        numerator = mul("source_numerator", "q_A", "f_in", unit=RATE_UNIT)
        return _dag((node_q_a, node_f_in, numerator), "source_numerator")
    feedback_state = "C" if mechanism_id == "M1" else "B"
    nodes: list[Any] = [
        node_q_a,
        node_f_in,
        _parameter("gamma"),
        _state(feedback_state),
        mul("source_numerator", "q_A", "f_in", unit=RATE_UNIT),
        mul("feedback_term", "gamma", feedback_state),
        constant("one", 1.0, unit="1"),
        add("feedback_denominator", "one", "feedback_term", unit="1"),
        div("source_rate", "source_numerator", "feedback_denominator", unit=RATE_UNIT),
    ]
    return _dag(nodes, "source_rate")


def _conversion_dag(mechanism_id: str) -> RateDAG:
    """Build the declared ``B -> C`` rate DAG for one mechanism."""

    nodes: list[Any] = [
        _parameter("q_C"),
        _parameter("q_drug"),
        _parameter("k_BC"),
        _state("B"),
        mul("dose_scaled_rate", "q_C", "q_drug", unit="1"),
        mul("conversion_numerator", "dose_scaled_rate", "k_BC", "B", unit=RATE_UNIT),
    ]
    if mechanism_id == "M2":
        nodes.extend(
            [
                _parameter("gamma"),
                _state("A"),
                mul("feedback_term", "gamma", "A"),
                constant("one", 1.0, unit="1"),
                add("feedback_denominator", "one", "feedback_term", unit="1"),
                div("conversion_rate", "conversion_numerator", "feedback_denominator", unit=RATE_UNIT),
            ]
        )
        return _dag(nodes, "conversion_rate")
    nodes.append(mul("conversion_rate", "q_C", "q_drug", "k_BC", "B", unit=RATE_UNIT))
    return _dag(nodes, "conversion_rate")


def _ab_dag() -> RateDAG:
    return _dag(
        (_parameter("k_AB"), _state("A"), mul("reaction_rate", "k_AB", "A", unit=RATE_UNIT)),
        "reaction_rate",
    )


def _clearance_dag(state_id: str, parameter_id: str) -> RateDAG:
    return _dag(
        (
            _parameter(parameter_id),
            _state(state_id),
            mul("clearance_rate", parameter_id, state_id, unit=RATE_UNIT),
        ),
        "clearance_rate",
    )


def _model_parameter_specs(mechanism_id: str) -> tuple[ParameterSpec, ...]:
    parameters: list[ParameterSpec] = [
        ParameterSpec("k_AB", RATE_UNIT, "positive", True, (0.04, 1.2)),
        ParameterSpec("k_BC", RATE_UNIT, "positive", True, (0.04, 1.2)),
        ParameterSpec("d_A", RATE_UNIT, "positive", False, (0.0, None)),
        ParameterSpec("d_B", RATE_UNIT, "positive", False, (0.0, None)),
        ParameterSpec("d_C", RATE_UNIT, "positive", False, (0.0, None)),
        ParameterSpec("q_C", "1", "nonnegative", False, (0.0, 1.0)),
        ParameterSpec("q_drug", "1", "nonnegative", False, (0.0, 1.0)),
    ]
    if mechanism_id in {"M1", "M2", "M3"}:
        parameters.append(ParameterSpec("gamma", "1", "nonnegative", True, (0.0, 4.0)))
    if mechanism_id == "M4":
        parameters.append(ParameterSpec("f_effective", RATE_UNIT, "nonnegative", True, (0.0, None)))
    else:
        parameters.extend(
            [
                ParameterSpec("q_A", "1", "nonnegative", False, (0.0, 1.0)),
                ParameterSpec("f_in", RATE_UNIT, "nonnegative", False, (0.0, None)),
            ]
        )
    return tuple(parameters)


@lru_cache(maxsize=None)
def _candidate_model(mechanism_id: str) -> ModelSpec:
    candidate_mechanism(mechanism_id)
    entities = tuple(
        EntitySpec(id=state_id, kind="abstract_pool", name=state_id, compartment="cell")
        for state_id in STATE_IDS
    )
    variables = tuple(
        VariableSpec(
            id=state_id,
            entity_id=state_id,
            role="state",
            owner=OWNER,
            axes=(),
            shape=(),
            unit=SCALED_STATE_UNIT,
            domain="nonnegative_real",
        )
        for state_id in STATE_IDS
    )
    channels = (
        ReactionSpec("source_A", {}, {"A": 1}, _source_dag(mechanism_id), compartment="cell"),
        ReactionSpec("v_AB", {"A": 1}, {"B": 1}, _ab_dag(), compartment="cell"),
        ReactionSpec("v_BC", {"B": 1}, {"C": 1}, _conversion_dag(mechanism_id), compartment="cell"),
        ReactionSpec("deg_A", {"A": 1}, {}, _clearance_dag("A", "d_A"), compartment="cell"),
        ReactionSpec("deg_B", {"B": 1}, {}, _clearance_dag("B", "d_B"), compartment="cell"),
        ReactionSpec("deg_C", {"C": 1}, {}, _clearance_dag("C", "d_C"), compartment="cell"),
    )
    constraint = positivity(
        "stage_i_nonnegative_pools",
        hardness=Hardness.HARD,
        variables=STATE_IDS,
        tolerance=0.0,
        provenance=(
            "declared synthetic non-negative pool states; the source is non-negative and every "
            "clearance channel removes a non-negative multiple of a non-negative state, so the "
            "non-negative orthant is positively invariant (checked on the executed trajectory)",
        ),
    )
    return ModelSpec(
        entities=entities,
        variables=variables,
        parameters=_model_parameter_specs(mechanism_id),
        channels=channels,
        constraints=(constraint,),
        state_order=STATE_IDS,
        channel_order=tuple(channel.id for channel in channels),
    )


def candidate_model_specs(
    *, include_steady_state_control: bool = False,
) -> Mapping[str, ModelSpec]:
    """Return the frozen candidate model specifications keyed by mechanism ID.

    The main discovery candidate set is always ``M0``-``M3``.  ``M4`` is a
    steady-state equivalence *control* and is only returned when
    ``include_steady_state_control=True``; it must never enter a time-course
    candidate comparison.
    """

    mechanism_ids = TRUTH_MECHANISM_IDS + (("M4",) if include_steady_state_control else ())
    return _frozen_mapping({mechanism_id: _candidate_model(mechanism_id) for mechanism_id in mechanism_ids})


# ---------------------------------------------------------------------------
# Binding / problem construction helpers


def _scaled_overrides(arm: InterventionArm, reference: float) -> dict[str, float]:
    overrides: dict[str, float] = {}
    for name, value in arm.parameter_overrides:
        if name == "f_in":
            overrides[name] = value / reference
        elif name == "gamma":
            overrides[name] = value * reference
        else:
            overrides[name] = value
    return overrides


def _problem_bindings(
    model: ModelSpec,
    truth: BenchmarkTruth,
    arm: InterventionArm,
    *,
    input_level_UM_per_min: float | None = None,
    extra_bindings: Mapping[str, float] | None = None,
) -> dict[str, float]:
    values = dict(truth.scaled_parameters())
    if input_level_UM_per_min is not None:
        values["f_in"] = (
            _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
            / truth.reference_concentration_UM
        )
    values.update(_scaled_overrides(arm, truth.reference_concentration_UM))
    if extra_bindings is not None:
        for name, value in extra_bindings.items():
            values[name] = _finite(value, "/parameter_bindings/" + str(name))
    bindings: dict[str, float] = {}
    for parameter in model.parameters:
        if parameter.id not in values:
            if parameter.id == "f_effective":
                # M4 is steady-state only; a declared placeholder keeps the
                # ModelSpec compilable.  The effective input is a nuisance
                # parameter and is never read from this placeholder by a fit.
                values["f_effective"] = truth.base_input_UM_per_min / truth.reference_concentration_UM
            else:
                _fail(
                    "E-REF-001", "/parameter_bindings/" + parameter.id,
                    "a bound value for every declared parameter", parameter.id, stage="model",
                )
        bindings[parameter.id] = values[parameter.id]
    return bindings


def _initial_state(
    truth: BenchmarkTruth,
    arm: InterventionArm,
) -> StateInitial:
    scaled = dict(truth.initial_scaled())
    for state, physical in arm.initial_overrides_UM:
        scaled[state] = physical / truth.reference_concentration_UM
    return StateInitial(dict(scaled))


def _scheduled_events(
    model: ModelSpec,
    arm: InterventionArm,
    truth: BenchmarkTruth,
) -> tuple[ScheduledEvent, ...]:
    if not arm.input_schedule_UM_per_min:
        return ()
    declared = {parameter.id for parameter in model.parameters}
    if "f_in" not in declared:
        _fail(
            "E-REF-001", "/arm_id",
            "an arm with a declared input parameter for a scheduled input event",
            {"arm_id": arm.arm_id},
            stage="model",
            remedy="The M4 steady-state control has no time-course input parameter.",
        )
    events: list[ScheduledEvent] = []
    for index, (time_min, physical_value) in enumerate(arm.input_schedule_UM_per_min):
        directive = InterventionDirective(
            stage=DirectiveStage.EVENT,
            spec_ref=arm.arm_id,
            resolved_targets=("f_in",),
            operator="set",
            value=physical_value / truth.reference_concentration_UM,
            unit=None,
            time=float(time_min),
            order=index,
        )
        events.append(ScheduledEvent(directive=directive, time=float(time_min), order=index))
    return tuple(events)


def _build_problem(
    model: ModelSpec,
    bindings: Mapping[str, float],
    initial: StateInitial,
    time_points_min: Sequence[float],
    events: Sequence[ScheduledEvent],
    context: Mapping[str, Any],
) -> ProblemSpec:
    times = tuple(float(value) for value in time_points_min)
    return bind_problem(
        model,
        dict(bindings),
        initial,
        (0.0, float(max(times))),
        {},
        {},
        dict(context),
        tuple(events),
        (),
        times,
    )


def _truth_context(truth: BenchmarkTruth, design: BenchmarkDesign, arm: InterventionArm) -> Mapping[str, Any]:
    return MappingProxyType(
        {
            "benchmark_schema": BENCHMARK_SCHEMA,
            "regime_id": design.regime_id,
            "design_id": design.design_id,
            "truth_id": truth.truth_id,
            "arm_id": arm.arm_id,
            "reference_concentration_uM": truth.reference_concentration_UM,
            "units": {"state": SCALED_STATE_UNIT, "time": TIME_UNIT, "input": RATE_UNIT},
        }
    )


def candidate_problem_spec(
    mechanism_id: str,
    truth: BenchmarkTruth,
    arm_id: str = "vehicle",
    *,
    design: BenchmarkDesign | None = None,
    input_level_UM_per_min: float | None = None,
    parameter_bindings: Mapping[str, float] | None = None,
) -> ProblemSpec:
    """Bind one candidate mechanism (and one arm) into a frozen ``ProblemSpec``.

    Stage I-2 reuses this entry point so the fitted problem is compiled from the
    same declared dynamics as the generator.  ``parameter_bindings`` overrides
    the truth bindings for the free parameters (``k_AB``, ``k_BC`` and the
    declared coefficient); the remaining declared parameters keep their
    intervention/known values.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    model = _candidate_model(mechanism_id)
    mechanism = candidate_mechanism(mechanism_id)
    arm = intervention_arm(arm_id)
    declared_design = design if design is not None else main_design()
    if not isinstance(declared_design, BenchmarkDesign):
        _fail("E-SCHEMA-001", "/design", "a BenchmarkDesign", type(declared_design).__name__, stage="model")
    if mechanism.steady_state_only and declared_design.regime_id != "N0":
        _fail(
            "E-REF-001", "/mechanism_id",
            "the M4 steady-state control only with the N0 design",
            {"mechanism_id": mechanism_id, "regime_id": declared_design.regime_id},
            stage="model",
            remedy="M4 is an observation-equivalence control, not a time-course candidate.",
        )
    resolved_level = (
        declared_design.input_levels_UM_per_min[0]
        if input_level_UM_per_min is None
        else _resolve_input_level(truth, declared_design, input_level_UM_per_min)
    )
    bindings = _problem_bindings(
        model, truth, arm, input_level_UM_per_min=resolved_level, extra_bindings=parameter_bindings,
    )
    initial = _initial_state(truth, arm)
    events = _scheduled_events(model, arm, truth)
    context = MappingProxyType(
        {
            "benchmark_schema": BENCHMARK_SCHEMA,
            "regime_id": declared_design.regime_id,
            "design_id": declared_design.design_id,
            "truth_id": truth.truth_id,
            "mechanism_id": mechanism_id,
            "arm_id": arm.arm_id,
            "reference_concentration_uM": truth.reference_concentration_UM,
            "units": {"state": SCALED_STATE_UNIT, "time": TIME_UNIT},
        }
    )
    return _build_problem(model, bindings, initial, declared_design.time_points_min, events, context)


# ---------------------------------------------------------------------------
# Truth trajectories


@dataclass(frozen=True)
class TruthTrajectory:
    """A deterministic noise-free truth trajectory and its declared balances.

    ``state_scaled`` is the actual scalar-solver state ``z = x / c_ref``;
    ``state_UM`` is the explicitly restored physical concentration.  Channel
    rates are in uM/min and ``mass_balance_residual_UM_per_min`` records the
    numerical residual of ``A'+B'+C' = v0 - d_A A - d_B B - d_C C``.
    """

    schema: str
    truth_id: str
    design_id: str
    regime_id: str
    arm_id: str
    input_level_UM_per_min: float
    reference_concentration_UM: float
    time_min: tuple[float, ...]
    state_scaled: tuple[tuple[float, ...], ...]
    state_UM: tuple[tuple[float, ...], ...]
    channel_ids: tuple[str, ...]
    channel_rates_UM_per_min: tuple[tuple[float, ...], ...]
    input_UM_per_min: tuple[float, ...]
    total_pool_derivative_UM_per_min: tuple[float, ...]
    declared_balance_UM_per_min: tuple[float, ...]
    mass_balance_residual_UM_per_min: tuple[float, ...]
    event_log: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        times = tuple(float(value) for value in self.time_min)
        rows = len(times)
        states = tuple(tuple(float(value) for value in row) for row in self.state_scaled)
        physical = tuple(tuple(float(value) for value in row) for row in self.state_UM)
        rates = tuple(tuple(float(value) for value in row) for row in self.channel_rates_UM_per_min)
        if len(states) != rows or len(physical) != rows or len(rates) != rows:
            _fail("E-SCHEMA-001", "/time_min", "one state/rate row per declared time", rows, stage="run")
        if any(len(row) != len(STATE_IDS) for row in states + physical):
            _fail("E-SCHEMA-001", "/state_scaled", "three A/B/C components per row", None, stage="run")
        width = len(self.channel_ids)
        if any(len(row) != width for row in rates):
            _fail("E-SCHEMA-001", "/channel_rates_UM_per_min", "one rate per declared channel", width, stage="run")
        object.__setattr__(self, "time_min", times)
        object.__setattr__(self, "state_scaled", states)
        object.__setattr__(self, "state_UM", physical)
        object.__setattr__(self, "channel_rates_UM_per_min", rates)
        object.__setattr__(self, "input_UM_per_min", tuple(float(value) for value in self.input_UM_per_min))
        for name in (
            "total_pool_derivative_UM_per_min", "declared_balance_UM_per_min",
            "mass_balance_residual_UM_per_min",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if len(values) != rows:
                _fail("E-SCHEMA-001", "/" + name, "one value per declared time", len(values), stage="run")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "event_log", tuple(self.event_log))

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def max_mass_balance_residual(self) -> float:
        return max(abs(value) for value in self.mass_balance_residual_UM_per_min)

    def state_scaled_array(self) -> np.ndarray:
        return np.asarray(self.state_scaled, dtype=float)

    def state_UM_array(self) -> np.ndarray:
        return np.asarray(self.state_UM, dtype=float)

    def channel_rate_array(self) -> np.ndarray:
        return np.asarray(self.channel_rates_UM_per_min, dtype=float)

    def channel_rate(self, channel_id: str) -> np.ndarray:
        try:
            index = self.channel_ids.index(channel_id)
        except ValueError:
            _fail("E-REF-001", "/channel_ids", "a declared channel ID", channel_id, stage="run")
        return self.channel_rate_array()[:, index]

    def state(self, state_id: str) -> np.ndarray:
        try:
            index = STATE_IDS.index(state_id)
        except ValueError:
            _fail("E-REF-001", "/state_id", "A, B, or C", state_id, stage="run")
        return self.state_UM_array()[:, index]

    def time_index(self, time_min: float) -> int:
        for index, value in enumerate(self.time_min):
            if math.isclose(value, float(time_min), rel_tol=0.0, abs_tol=1e-12):
                return index
        _fail("E-TIME-001", "/time_min", "a declared output time", time_min, stage="run")


def _theta_at(
    truth: BenchmarkTruth,
    model: ModelSpec,
    arm: InterventionArm,
    time_min: float,
    input_level_UM_per_min: float,
) -> dict[str, float]:
    values = dict(truth.scaled_parameters())
    values["f_in"] = input_level_UM_per_min / truth.reference_concentration_UM
    values.update(_scaled_overrides(arm, truth.reference_concentration_UM))
    scheduled = arm.input_value_UM_per_min(time_min)
    if scheduled is not None:
        values["f_in"] = scheduled / truth.reference_concentration_UM
    return {parameter.id: values[parameter.id] for parameter in model.parameters if parameter.id in values}


def _resolve_input_level(truth: BenchmarkTruth, design: BenchmarkDesign, input_level_UM_per_min: float | None) -> float:
    if input_level_UM_per_min is None:
        level = design.input_levels_UM_per_min[0]
    else:
        level = _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
        if not any(math.isclose(level, value, rel_tol=0.0, abs_tol=1e-12) for value in design.input_levels_UM_per_min):
            _fail(
                "E-REF-001", "/input_level_UM_per_min", "a declared input level of the design",
                level, stage="model",
            )
    if not truth.reference_concentration_UM > 0.0:
        _fail("E-NUM-001", "/reference_concentration_UM", "a positive reference concentration", None, stage="model")
    return float(level)


def simulate_truth(
    truth: BenchmarkTruth,
    design: BenchmarkDesign,
    arm_id: str,
    *,
    input_level_UM_per_min: float | None = None,
) -> TruthTrajectory:
    """Simulate the declared truth for one arm and input level.

    The simulation is deterministic: the truth dynamics contain no random
    state.  The backend integrates the declared segmented ODE (one segment per
    scheduled input event) with the fixed DOP853 tolerances, and the returned
    record carries the explicitly restored physical concentrations, channel
    rates and total-pool balance residual.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    if not isinstance(design, BenchmarkDesign):
        _fail("E-SCHEMA-001", "/design", "a BenchmarkDesign", type(design).__name__, stage="model")
    if arm_id not in design.arm_ids:
        _fail("E-REF-001", "/arm_id", "an arm declared by the design", arm_id, stage="model")
    arm = intervention_arm(arm_id)
    level = _resolve_input_level(truth, design, input_level_UM_per_min)
    model = _candidate_model(truth.truth_id)
    bindings = _problem_bindings(model, truth, arm, input_level_UM_per_min=level)
    initial = _initial_state(truth, arm)
    events = _scheduled_events(model, arm, truth)
    context = _truth_context(truth, design, arm)
    problem = _build_problem(model, bindings, initial, design.time_points_min, events, context)
    compiled = compile_backend(problem, "ODE", solver=dict(SOLVER_OPTIONS))
    result = simulate_backend(compiled)
    if not isinstance(result, SimulationResult):
        raise ContractError(ValidationReport(tuple(getattr(result, "diagnostics", ()))))

    times = np.asarray(result.time, dtype=float)
    states_scaled = np.asarray(result.states, dtype=float)
    reference = truth.reference_concentration_UM
    states_physical = reference * states_scaled

    channel_rates = np.empty((len(times), len(model.channel_order)), dtype=float)
    matrix = np.asarray(state_change_matrix(model), dtype=float)
    for index, time_value in enumerate(times):
        theta = _theta_at(truth, model, arm, float(time_value), level)
        rates_scaled = np.asarray(
            propensities(model, states_scaled[index], theta, float(time_value), continuous=True),
            dtype=float,
        )
        channel_rates[index] = reference * rates_scaled

    drift_physical = channel_rates @ matrix.T
    total_derivative = drift_physical.sum(axis=1)
    source = channel_rates[:, model.channel_order.index("source_A")]
    degradation = channel_rates[:, [model.channel_order.index("deg_A"),
                                     model.channel_order.index("deg_B"),
                                     model.channel_order.index("deg_C")]]
    declared_balance = source - degradation.sum(axis=1)
    residual = total_derivative - declared_balance
    input_values = np.asarray(
        [
            (
                arm.input_value_UM_per_min(float(time_value))
                if arm.input_value_UM_per_min(float(time_value)) is not None
                else level
            )
            for time_value in times
        ],
        dtype=float,
    )
    return TruthTrajectory(
        schema=TRAJECTORY_SCHEMA,
        truth_id=truth.truth_id,
        design_id=design.design_id,
        regime_id=design.regime_id,
        arm_id=arm_id,
        input_level_UM_per_min=level,
        reference_concentration_UM=reference,
        time_min=tuple(float(value) for value in times),
        state_scaled=tuple(tuple(float(value) for value in row) for row in states_scaled),
        state_UM=tuple(tuple(float(value) for value in row) for row in states_physical),
        channel_ids=tuple(model.channel_order),
        channel_rates_UM_per_min=tuple(tuple(float(value) for value in row) for row in channel_rates),
        input_UM_per_min=tuple(float(value) for value in input_values),
        total_pool_derivative_UM_per_min=tuple(float(value) for value in total_derivative),
        declared_balance_UM_per_min=tuple(float(value) for value in declared_balance),
        mass_balance_residual_UM_per_min=tuple(float(value) for value in residual),
        event_log=tuple(dict(event) for event in result.event_log),
    )


# ---------------------------------------------------------------------------
# Observations


def _condition_id(input_level_UM_per_min: float) -> str:
    return f"f{input_level_UM_per_min:.2f}".replace(".", "p")


def _sample_id(arm_id: str, condition: str, time_min: float, replicate: int, trial_id: int) -> str:
    return f"trial{trial_id}:{arm_id}:{condition}:t{float(time_min):g}:r{replicate}"


@dataclass(frozen=True)
class ObservedPanel:
    """Read-only observation table for one (regime, truth, trial) panel.

    Rows are grouped by ``sample_id``: one destructive sample contributes every
    readout in its panel exactly once, and the whole group inherits one split.
    ``censored`` marks a response below the detection limit (reported value is
    the limit), ``missing`` marks independent technical missingness (reported
    value is zero and the row is excluded from a likelihood).
    """

    schema: str
    regime_id: str
    design_id: str
    truth_id: str
    trial_id: int
    panel_id: str
    observables: tuple[ObservableDefinition, ...]
    sample_id: tuple[str, ...]
    arm_id: tuple[str, ...]
    condition_id: tuple[str, ...]
    input_level_UM_per_min: tuple[float, ...]
    time_min: tuple[float, ...]
    replicate_index: tuple[int, ...]
    observable_id: tuple[str, ...]
    value_intensity: tuple[float, ...]
    censored: tuple[bool, ...]
    missing: tuple[bool, ...]
    split: tuple[str, ...]
    reference_concentration_UM: float
    response_scale_per_UM: float
    sigma: float
    detection_limit: float
    design_digest: str
    truth_digest: str

    def __post_init__(self) -> None:
        observables = tuple(self.observables)
        if not observables or any(not isinstance(item, ObservableDefinition) for item in observables):
            _fail("E-OBS-001", "/observables", "declared ObservableDefinition records", observables, stage="model")
        observable_ids = tuple(item.observable_id for item in observables)
        if len(set(observable_ids)) != len(observable_ids):
            _fail("E-OBS-001", "/observables", "unique observable IDs", observable_ids, stage="model")
        object.__setattr__(self, "observables", observables)

        columns = {
            "sample_id": tuple(str(value) for value in self.sample_id),
            "arm_id": tuple(str(value) for value in self.arm_id),
            "condition_id": tuple(str(value) for value in self.condition_id),
            "observable_id": tuple(str(value) for value in self.observable_id),
            "split": tuple(str(value) for value in self.split),
            "input_level_UM_per_min": tuple(float(value) for value in self.input_level_UM_per_min),
            "time_min": tuple(float(value) for value in self.time_min),
            "replicate_index": tuple(int(value) for value in self.replicate_index),
            "value_intensity": tuple(float(value) for value in self.value_intensity),
            "censored": tuple(bool(value) for value in self.censored),
            "missing": tuple(bool(value) for value in self.missing),
        }
        for name, values in columns.items():
            object.__setattr__(self, name, values)
        rows = len(columns["sample_id"])
        if rows == 0:
            _fail("E-OBS-001", "/sample_id", "at least one observed row", rows, stage="model")
        if any(len(values) != rows for values in columns.values()):
            _fail("E-OBS-001", "/sample_id", "columns of equal length", {name: len(values) for name, values in columns.items()}, stage="model")
        if any(not math.isfinite(value) or value < 0.0 for value in columns["value_intensity"]):
            _fail("E-NUM-001", "/value_intensity", "finite non-negative intensities", None, stage="model")
        if set(columns["observable_id"]) - set(observable_ids):
            _fail("E-OBS-001", "/observable_id", "declared observable IDs", columns["observable_id"], stage="model")
        for index, (censored, missing) in enumerate(zip(columns["censored"], columns["missing"])):
            if censored and missing:
                _fail("E-OBS-001", "/censored", "censoring and technical missingness are disjoint",
                      index, stage="model")
        for name in ("reference_concentration_UM", "response_scale_per_UM", "sigma", "detection_limit"):
            object.__setattr__(
                self, name, _finite(getattr(self, name), "/" + name, positive=True),
            )
        if isinstance(self.trial_id, bool) or not isinstance(self.trial_id, numbers.Integral) or int(self.trial_id) < 0:
            _fail("E-NUM-001", "/trial_id", "a non-negative integer trial ID", self.trial_id, stage="model")
        object.__setattr__(self, "trial_id", int(self.trial_id))
        _string(self.schema, "/schema")
        _string(self.design_digest, "/design_digest")
        _string(self.truth_digest, "/truth_digest")
        _string(self.design_id, "/design_id")
        _string(self.truth_id, "/truth_id")
        _string(self.panel_id, "/panel_id")
        _string(self.regime_id, "/regime_id")
        if any(len(values) != rows for values in columns.values()):
            _fail("E-OBS-001", "/sample_id", "columns of equal length",
                  {name: len(values) for name, values in columns.items()}, stage="model")
        for index, value in enumerate(columns["value_intensity"]):
            missing = columns["missing"][index]
            censored = columns["censored"][index]
            if missing:
                if value != 0.0:
                    _fail("E-OBS-001", "/value_intensity", "zero on a technically missing row",
                          {"row": index, "value": value}, stage="model")
                continue
            if censored:
                if not math.isclose(value, self.detection_limit, rel_tol=0.0, abs_tol=1e-15):
                    _fail("E-OBS-001", "/value_intensity", "the detection limit on a censored row",
                          {"row": index, "value": value}, stage="model")
                continue
            if value < self.detection_limit:
                _fail("E-OBS-001", "/value_intensity", "an uncensored intensity at or above the detection limit",
                      {"row": index, "value": value}, stage="model")
        self._validate_sample_groups(columns, observable_ids)

    def _validate_sample_groups(self, columns: dict[str, tuple], observable_ids: tuple[str, ...]) -> None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for index, sample_id in enumerate(columns["sample_id"]):
            groups.setdefault(sample_id, []).append(
                {
                    "observable": columns["observable_id"][index],
                    "arm_id": columns["arm_id"][index],
                    "condition_id": columns["condition_id"][index],
                    "input_level": columns["input_level_UM_per_min"][index],
                    "time_min": columns["time_min"][index],
                    "replicate_index": columns["replicate_index"][index],
                    "split": columns["split"][index],
                }
            )
        for sample_id, rows in groups.items():
            if len(rows) != len(observable_ids):
                _fail(
                    "E-OBS-001", "/sample_id",
                    "one row per declared observable in every destructive sample group",
                    {"sample_id": sample_id, "rows": len(rows), "expected": len(observable_ids)},
                    stage="model",
                )
            if sorted(row["observable"] for row in rows) != sorted(observable_ids):
                _fail("E-OBS-001", "/sample_id", "every declared observable exactly once per sample",
                      {"sample_id": sample_id}, stage="model")
            first = rows[0]
            for row in rows[1:]:
                for key in ("arm_id", "condition_id", "input_level", "time_min", "replicate_index", "split"):
                    if row[key] != first[key]:
                        _fail("E-OBS-001", "/split", "one inherited group value per sample",
                              {"sample_id": sample_id, "field": key, "values": (first[key], row[key])},
                              stage="model")

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def sample_count(self) -> int:
        return len(set(self.sample_id))

    @property
    def row_count(self) -> int:
        return len(self.sample_id)

    def values_array(self) -> np.ndarray:
        return np.asarray(self.value_intensity, dtype=float)

    def values_for(self, observable_id: str) -> np.ndarray:
        return np.asarray(
            [value for value, name in zip(self.value_intensity, self.observable_id) if name == observable_id],
            dtype=float,
        )

    def to_arrays(self) -> Mapping[str, np.ndarray]:
        """Return the flat column tables (fixed order, explicit dtypes)."""

        return MappingProxyType(
            {
                "sample_id": np.asarray(self.sample_id, dtype=np.str_),
                "arm_id": np.asarray(self.arm_id, dtype=np.str_),
                "condition_id": np.asarray(self.condition_id, dtype=np.str_),
                "observable_id": np.asarray(self.observable_id, dtype=np.str_),
                "split": np.asarray(self.split, dtype=np.str_),
                "input_level_uM_per_min": np.asarray(self.input_level_UM_per_min, dtype=np.float64),
                "time_min": np.asarray(self.time_min, dtype=np.float64),
                "replicate_index": np.asarray(self.replicate_index, dtype=np.int64),
                "value_intensity": np.asarray(self.value_intensity, dtype=np.float64),
                "censored": np.asarray(self.censored, dtype=bool),
                "missing": np.asarray(self.missing, dtype=bool),
            }
        )


def _observe_from_trajectory(
    truth: BenchmarkTruth,
    design: BenchmarkDesign,
    trajectory: TruthTrajectory,
    trial_id: int,
) -> ObservedPanel:
    if trajectory.design_id != design.design_id or trajectory.regime_id != design.regime_id:
        _fail(
            "E-REF-001", "/design_id", "a trajectory generated from the same design",
            {"trajectory": trajectory.design_id, "design": design.design_id}, stage="model",
        )
    if trajectory.truth_id != truth.truth_id:
        _fail("E-REF-001", "/truth_id", "a trajectory generated from the same truth",
              {"trajectory": trajectory.truth_id, "truth": truth.truth_id}, stage="model")
    if isinstance(trial_id, bool) or not isinstance(trial_id, numbers.Integral) or int(trial_id) < 0:
        _fail("E-NUM-001", "/trial_id", "a non-negative integer trial ID", trial_id, stage="model")
    trial = int(trial_id)
    observables = design.observables
    observation_rng = generator_for(design.regime_id, truth.truth_id, trial, "observation")
    missing_rng = generator_for(design.regime_id, truth.truth_id, trial, "missing")
    reference = truth.reference_concentration_UM
    scale = design.response_scale_per_UM
    limit = design.detection_limit
    sigma = design.sigma
    condition = _condition_id(trajectory.input_level_UM_per_min)
    state_rows = np.asarray(trajectory.state_UM, dtype=float)

    row_sample_id: list[str] = []
    row_arm: list[str] = []
    row_condition: list[str] = []
    row_input: list[float] = []
    row_time: list[float] = []
    row_replicate: list[int] = []
    row_observable: list[str] = []
    row_value: list[float] = []
    row_censored: list[bool] = []
    row_missing: list[bool] = []
    row_split: list[str] = []
    for time_index, time_value in enumerate(trajectory.time_min):
        physical_states = state_rows[time_index]
        for replicate in range(design.repetitions):
            sample_id = _sample_id(trajectory.arm_id, condition, time_value, replicate, trial)
            split = design.sample_split(trajectory.arm_id, time_value)
            for observable in observables:
                concentration = float(sum(physical_states[STATE_IDS.index(ref)] for ref in observable.state_refs))
                mean_intensity = scale * concentration
                standard_normal = float(observation_rng.standard_normal())
                # Always consume one normal draw per declared readout so the
                # stream layout is independent of the zero-mean branch.
                if mean_intensity <= 0.0:
                    value = float(limit)
                    censored = True
                else:
                    sampled = mean_intensity * math.exp(sigma * standard_normal)
                    if sampled < limit:
                        value = float(limit)
                        censored = True
                    else:
                        value = float(sampled)
                        censored = False
                missing = False
                if design.missing_rate > 0.0:
                    missing = bool(float(missing_rng.random()) < design.missing_rate)
                    if missing:
                        value = 0.0
                        censored = False
                row_sample_id.append(sample_id)
                row_arm.append(trajectory.arm_id)
                row_condition.append(condition)
                row_input.append(trajectory.input_level_UM_per_min)
                row_time.append(float(time_value))
                row_replicate.append(replicate)
                row_observable.append(observable.observable_id)
                row_value.append(value)
                row_censored.append(censored)
                row_missing.append(missing)
                row_split.append(split)
    return ObservedPanel(
        schema=OBSERVED_PANEL_SCHEMA,
        regime_id=design.regime_id,
        design_id=design.design_id,
        truth_id=truth.truth_id,
        trial_id=trial,
        panel_id=design.panel_id,
        observables=observables,
        sample_id=tuple(row_sample_id),
        arm_id=tuple(row_arm),
        condition_id=tuple(row_condition),
        input_level_UM_per_min=tuple(row_input),
        time_min=tuple(row_time),
        replicate_index=tuple(row_replicate),
        observable_id=tuple(row_observable),
        value_intensity=tuple(row_value),
        censored=tuple(row_censored),
        missing=tuple(row_missing),
        split=tuple(row_split),
        reference_concentration_UM=reference,
        response_scale_per_UM=scale,
        sigma=sigma,
        detection_limit=limit,
        design_digest=design.digest,
        truth_digest=truth.digest,
    )


def observe_panel(
    truth: BenchmarkTruth,
    design: BenchmarkDesign,
    arm_id: str,
    *,
    trial_id: int = 0,
    input_level_UM_per_min: float | None = None,
    trajectory: TruthTrajectory | None = None,
) -> ObservedPanel:
    """Generate one observed panel for a truth/design/arm/trial combination."""

    if trajectory is None:
        trajectory = simulate_truth(
            truth, design, arm_id, input_level_UM_per_min=input_level_UM_per_min,
        )
    elif input_level_UM_per_min is not None and not math.isclose(
        float(input_level_UM_per_min), trajectory.input_level_UM_per_min, rel_tol=0.0, abs_tol=1e-12,
    ):
        _fail("E-REF-001", "/input_level_UM_per_min", "the trajectory's input level",
              input_level_UM_per_min, stage="model")
    return _observe_from_trajectory(truth, design, trajectory, trial_id)


@dataclass(frozen=True)
class BenchmarkDataset:
    """One deterministic benchmark dataset: ordered panels plus provenance."""

    schema: str
    dataset_id: str
    regime_id: str
    truth_id: str
    truth_digest: str
    design_digest: str
    trial_ids: tuple[int, ...]
    panels: tuple[ObservedPanel, ...]

    def __post_init__(self) -> None:
        _string(self.schema, "/schema")
        _string(self.dataset_id, "/dataset_id")
        _string(self.regime_id, "/regime_id")
        _string(self.truth_id, "/truth_id")
        _string(self.truth_digest, "/truth_digest")
        _string(self.design_digest, "/design_digest")
        trials = tuple(int(value) for value in self.trial_ids)
        if not trials or len(set(trials)) != len(trials) or any(value < 0 for value in trials):
            _fail("E-SCHEMA-001", "/trial_ids", "unique non-negative trial IDs", self.trial_ids, stage="model")
        object.__setattr__(self, "trial_ids", trials)
        panels = tuple(self.panels)
        if not panels or any(not isinstance(panel, ObservedPanel) for panel in panels):
            _fail("E-SCHEMA-001", "/panels", "at least one ObservedPanel", panels, stage="model")
        if any(panel.regime_id != self.regime_id for panel in panels):
            _fail("E-SCHEMA-001", "/panels", "panels from the declared regime", self.regime_id, stage="model")
        if any(panel.truth_id != self.truth_id for panel in panels):
            _fail("E-SCHEMA-001", "/panels", "panels from the declared truth", self.truth_id, stage="model")
        if any(panel.design_digest != self.design_digest for panel in panels):
            _fail("E-SCHEMA-001", "/panels", "panels from the declared design digest", self.design_digest, stage="model")
        object.__setattr__(self, "panels", panels)

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def row_count(self) -> int:
        return sum(panel.row_count for panel in self.panels)

    @property
    def sample_count(self) -> int:
        return sum(panel.sample_count for panel in self.panels)


def _normalise_trial_ids(trial_ids: Sequence[int]) -> tuple[int, ...]:
    trials = tuple(int(value) for value in trial_ids)
    if not trials or len(set(trials)) != len(trials):
        _fail("E-SCHEMA-001", "/trial_ids", "a non-empty sequence of unique trial IDs", trial_ids, stage="model")
    if any(isinstance(value, bool) or value < 0 for value in trial_ids):
        _fail("E-NUM-001", "/trial_ids", "non-negative integer trial IDs", trial_ids, stage="model")
    return trials


def generate_dataset(
    design: BenchmarkDesign,
    truth: BenchmarkTruth,
    trial_ids: Sequence[int] = (0,),
    *,
    dataset_id: str | None = None,
) -> BenchmarkDataset:
    """Generate a deterministic dataset for every declared trial.

    Truth simulation is deterministic and shared across trials of the same
    (arm, input level); every trial receives an independent measurement-noise
    stream keyed by ``(regime, truth, trial, stream)``.  200 trials per main
    regime and truth are generated on demand and are not committed.
    """

    if not isinstance(design, BenchmarkDesign):
        _fail("E-SCHEMA-001", "/design", "a BenchmarkDesign", type(design).__name__, stage="model")
    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    trials = _normalise_trial_ids(trial_ids)
    # The truth is deterministic, so one simulation per (arm, input level) is
    # shared by every independent trial; only the observation streams are
    # replayed per trial key.
    trajectories: dict[tuple[str, float], TruthTrajectory] = {}
    for arm_id in design.arm_ids:
        for level in design.input_levels_UM_per_min:
            trajectories[(arm_id, level)] = simulate_truth(
                truth, design, arm_id, input_level_UM_per_min=level,
            )
    panels: list[ObservedPanel] = []
    for trial in trials:
        for arm_id in design.arm_ids:
            for level in design.input_levels_UM_per_min:
                panels.append(
                    _observe_from_trajectory(truth, design, trajectories[(arm_id, level)], trial)
                )
    identifier = dataset_id if dataset_id is not None else f"{design.regime_id}:{truth.truth_id}"
    _string(identifier, "/dataset_id")
    return BenchmarkDataset(
        schema=DATASET_SCHEMA,
        dataset_id=identifier,
        regime_id=design.regime_id,
        truth_id=truth.truth_id,
        truth_digest=truth.digest,
        design_digest=design.digest,
        trial_ids=trials,
        panels=tuple(panels),
    )


# ---------------------------------------------------------------------------
# Analytic steady state and negative controls


def analytic_steady_state(
    truth: BenchmarkTruth,
    input_level_UM_per_min: float | None = None,
) -> Mapping[str, float]:
    """Return the declared analytic steady state in physical uM.

    This is the closed-form check used by the N0 negative control and by the
    truth-simulation tests; it is never used to generate observations.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    level = (
        truth.base_input_UM_per_min
        if input_level_UM_per_min is None
        else _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
    )
    q_a, q_c, q_drug = truth.q_A, truth.q_C, truth.q_drug
    k_ab, k_bc = truth.k_AB, truth.k_BC
    d_a, d_b, d_c = truth.d_A, truth.d_B, truth.d_C
    gamma = truth.gamma_per_UM
    mechanism = truth.truth_id
    if mechanism == "M2":
        source = q_a * level
        a_star = source / (k_ab + d_a)
        b_denominator = d_b + q_c * q_drug * k_bc / (1.0 + gamma * a_star)
        b_star = k_ab * a_star / b_denominator
        v_bc = q_c * q_drug * k_bc * b_star / (1.0 + gamma * a_star)
        c_star = v_bc / d_c
    else:
        if mechanism == "M3":
            # v0 = q_A f / (1 + gamma B*): solve B* = K / (1 + gamma B*).
            k_chain = k_ab / (k_ab + d_a) * q_a * level / (q_c * q_drug * k_bc + d_b)
            if gamma > 0.0:
                b_star = (-1.0 + math.sqrt(1.0 + 4.0 * gamma * k_chain)) / (2.0 * gamma)
            else:
                b_star = k_chain
            source = q_a * level / (1.0 + gamma * b_star)
        elif mechanism == "M1":
            alpha = (q_c * q_drug * k_bc / d_c) * k_ab / (q_c * q_drug * k_bc + d_b)
            alpha = alpha / (k_ab + d_a)
            forcing = alpha * q_a * level
            if gamma > 0.0:
                c_star = (-1.0 + math.sqrt(1.0 + 4.0 * gamma * forcing)) / (2.0 * gamma)
            else:
                c_star = forcing
            source = q_a * level / (1.0 + gamma * c_star)
        else:  # M0: no feedback at all
            source = q_a * level
        a_star = source / (k_ab + d_a)
        b_star = k_ab * a_star / (q_c * q_drug * k_bc + d_b)
        c_star = q_c * q_drug * k_bc * b_star / d_c
    values = {"A": a_star, "B": b_star, "C": c_star}
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        _fail("E-NUM-001", "/steady_state", "finite non-negative steady-state concentrations", values, stage="run")
    return MappingProxyType(values)


def m4_effective_input_UM_per_min(
    truth: BenchmarkTruth,
    input_level_UM_per_min: float | None = None,
) -> float:
    """Return the declared M4 effective input mapping ``f_j = q_A f / (1+gamma C*)``."""

    steady = analytic_steady_state(truth, input_level_UM_per_min)
    level = (
        truth.base_input_UM_per_min
        if input_level_UM_per_min is None
        else _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
    )
    return truth.q_A * level / (1.0 + truth.gamma_per_UM * steady["C"])


def m4_steady_state_from_effective_input(
    truth: BenchmarkTruth,
    effective_input_UM_per_min: float,
) -> Mapping[str, float]:
    """Return the no-feedback steady state driven by a declared effective input."""

    source = _finite(effective_input_UM_per_min, "/effective_input_UM_per_min", nonnegative=True)
    a_star = source / (truth.k_AB + truth.d_A)
    b_star = truth.k_AB * a_star / (truth.q_C * truth.q_drug * truth.k_BC + truth.d_B)
    c_star = truth.q_C * truth.q_drug * truth.k_BC * b_star / truth.d_C
    return MappingProxyType({"A": a_star, "B": b_star, "C": c_star})


@dataclass(frozen=True)
class SteadyStateEquivalence:
    """The N0 observation-equivalence certificate between M1 and M4."""

    truth_id: str
    input_level_UM_per_min: float
    m1_steady_state_UM: Mapping[str, float]
    m4_steady_state_UM: Mapping[str, float]
    effective_input_UM_per_min: float
    max_abs_difference_UM: float
    tolerance_UM: float
    claim_status: str
    construction: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "m1_steady_state_UM", MappingProxyType(dict(self.m1_steady_state_UM)))
        object.__setattr__(self, "m4_steady_state_UM", MappingProxyType(dict(self.m4_steady_state_UM)))
        object.__setattr__(self, "max_abs_difference_UM", float(self.max_abs_difference_UM))
        object.__setattr__(self, "tolerance_UM", float(self.tolerance_UM))
        if self.claim_status not in {"NOT_TESTABLE", "EQUIVALENT_WITHIN_TOLERANCE", "NOT_EQUIVALENT"}:
            _fail("E-CLAIM-001", "/claim_status", "a declared N0 equivalence status",
                  self.claim_status, stage="model")

    @property
    def digest(self) -> str:
        return stable_digest(self)


def steady_state_equivalence(
    truth: BenchmarkTruth,
    input_level_UM_per_min: float | None = None,
    *,
    tolerance_UM: float = 1e-12,
) -> SteadyStateEquivalence:
    """Compute and certify the declared N0 M1/M4 steady-state equivalence.

    The N0 negative control observes only steady-state ``A/B/C`` for each fixed
    input and allows the effective input to be unknown.  M4 with
    ``f_j = q_A f(u_j)/(1+gamma C*_j)`` reproduces the M1 steady state exactly,
    so the ``C -> A`` feedback is not testable from N0 no matter how many
    replicates are collected.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    if truth.truth_id not in {"M0", "M1"}:
        _fail("E-REF-001", "/truth_id", "M0 or M1 generating truth for the N0 control",
              truth.truth_id, stage="model")
    level = (
        truth.base_input_UM_per_min
        if input_level_UM_per_min is None
        else _finite(input_level_UM_per_min, "/input_level_UM_per_min", positive=True)
    )
    m1 = analytic_steady_state(truth, level)
    effective = m4_effective_input_UM_per_min(truth, level)
    m4 = m4_steady_state_from_effective_input(truth, effective)
    difference = max(abs(m1[state] - m4[state]) for state in STATE_IDS)
    tolerance = _finite(tolerance_UM, "/tolerance_UM", positive=True)
    status = "NOT_TESTABLE" if difference <= tolerance else "NOT_EQUIVALENT"
    return SteadyStateEquivalence(
        truth_id=truth.truth_id,
        input_level_UM_per_min=level,
        m1_steady_state_UM=m1,
        m4_steady_state_UM=m4,
        effective_input_UM_per_min=effective,
        max_abs_difference_UM=difference,
        tolerance_UM=tolerance,
        claim_status=status,
        construction=(
            "N0 observes only steady-state A/B/C per fixed input level and allows the "
            "effective input to be unknown; M4 with f_j = q_A f(u_j) / (1 + gamma C*_j) "
            "reproduces the M1 steady state exactly, so the feedback is NOT_TESTABLE and "
            "additional replicates cannot separate M1 from M4."
        ),
    )


def lumped_ab_prediction_UM(
    truth: BenchmarkTruth,
    time_points_min: Sequence[float],
) -> tuple[float, ...]:
    """Return the declared N1 pooled prediction ``(A0+B0)exp(-d_A t)``.

    Valid under the ``a_ko_b_block`` combination when ``d_A = d_B``: the shared
    clearance makes the pooled ``A+B`` trajectory independent of ``gamma`` and
    ``k_AB``, which is the N1 lumped-observable degeneracy.
    """

    if not isinstance(truth, BenchmarkTruth):
        _fail("E-SCHEMA-001", "/truth", "a BenchmarkTruth", type(truth).__name__, stage="model")
    if not math.isclose(truth.d_A, truth.d_B, rel_tol=0.0, abs_tol=1e-15):
        _fail("E-REF-001", "/truth", "the N1 construction requires d_A = d_B",
              {"d_A": truth.d_A, "d_B": truth.d_B}, stage="model")
    total = truth.initial_UM[0] + truth.initial_UM[1]
    return tuple(total * math.exp(-truth.d_A * float(time)) for time in time_points_min)


# ---------------------------------------------------------------------------
# Fixture writing / loading


#: Committed fixture dataset order and construction metadata.
FIXTURE_DATASET_ORDER = ("main", "n0", "n1")

_NEGATIVE_CONTROL_NOTES: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "n0": MappingProxyType(
            {
                "control_id": "N0",
                "construction": (
                    "Steady state only: each fixed input level is integrated to equilibrium and "
                    "A/B/C are observed; the effective input may be unknown. M1 and M4 have the same "
                    "steady-state observation distribution with f_j = q_A f(u_j)/(1+gamma C*_j)."
                ),
                "expected": "feedback NOT_TESTABLE; extra replicates cannot remove the equivalence",
            }
        ),
        "n1": MappingProxyType(
            {
                "control_id": "N1",
                "construction": (
                    "a_ko_b_block sets q_A=0 and v_BC=0; with d_A=d_B the pooled A+B trajectory is "
                    "exactly (A0+B0)exp(-d_A t) for any gamma and k_AB. Only the pooled observable is "
                    "measured, so M0, M1, M2 and M3 are degenerate."
                ),
                "expected": "lumped A+B is NOT_TESTABLE across the candidate set",
            }
        ),
    }
)


def _fixture_dataset_specs() -> Mapping[str, tuple[BenchmarkDesign, BenchmarkTruth, tuple[int, ...]]]:
    return MappingProxyType(
        {
            "main": (
                main_design(grid_id="standard", repetitions=2, sigma=DEFAULT_SIGMA, panel_id="abc"),
                truth_for_mechanism("M1"),
                (0,),
            ),
            "n0": (
                n0_steady_state_design(repetitions=2, sigma=DEFAULT_SIGMA, panel_id="abc"),
                truth_for_mechanism("M1"),
                (0,),
            ),
            "n1": (
                n1_lumped_observable_design(grid_id="standard", repetitions=2, sigma=DEFAULT_SIGMA),
                truth_for_mechanism("M1"),
                (0,),
            ),
        }
    )


def default_fixture_dir() -> Path:
    """Return the committed Stage I synthetic fixture directory."""

    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stage_i_synthetic"


def _observable_to_record(observable: ObservableDefinition) -> dict[str, Any]:
    return {
        "observable_id": observable.observable_id,
        "state_refs": list(observable.state_refs),
        "panel_id": observable.panel_id,
        "description": observable.description,
    }


def _panel_to_arrays(panel: ObservedPanel, panel_index: int) -> Mapping[str, np.ndarray]:
    arrays = dict(panel.to_arrays())
    arrays["panel_index"] = np.full(panel.row_count, panel_index, dtype=np.int64)
    return arrays


def _panel_metadata(panel: ObservedPanel, panel_index: int) -> dict[str, Any]:
    return {
        "panel_index": panel_index,
        "regime_id": panel.regime_id,
        "design_id": panel.design_id,
        "truth_id": panel.truth_id,
        "trial_id": panel.trial_id,
        "panel_id": panel.panel_id,
        "observables": [_observable_to_record(observable) for observable in panel.observables],
        "reference_concentration_uM": panel.reference_concentration_UM,
        "response_scale_per_uM": panel.response_scale_per_UM,
        "sigma": panel.sigma,
        "detection_limit": panel.detection_limit,
        "design_digest": panel.design_digest,
        "truth_digest": panel.truth_digest,
        "sample_count": panel.sample_count,
        "row_count": panel.row_count,
    }


_ARRAY_NAMES = (
    "panel_index", "sample_id", "arm_id", "condition_id", "observable_id", "split",
    "input_level_uM_per_min", "time_min", "replicate_index", "value_intensity",
    "censored", "missing",
)


def _dataset_to_arrays(dataset: BenchmarkDataset) -> Mapping[str, np.ndarray]:
    columns: dict[str, list[Any]] = {name: [] for name in _ARRAY_NAMES}
    for panel_index, panel in enumerate(dataset.panels):
        for name, array in _panel_to_arrays(panel, panel_index).items():
            columns[name].extend(array.tolist())
    return MappingProxyType(
        {
            "panel_index": np.asarray(columns["panel_index"], dtype=np.int64),
            "sample_id": np.asarray(columns["sample_id"], dtype=np.str_),
            "arm_id": np.asarray(columns["arm_id"], dtype=np.str_),
            "condition_id": np.asarray(columns["condition_id"], dtype=np.str_),
            "observable_id": np.asarray(columns["observable_id"], dtype=np.str_),
            "split": np.asarray(columns["split"], dtype=np.str_),
            "input_level_uM_per_min": np.asarray(columns["input_level_uM_per_min"], dtype=np.float64),
            "time_min": np.asarray(columns["time_min"], dtype=np.float64),
            "replicate_index": np.asarray(columns["replicate_index"], dtype=np.int64),
            "value_intensity": np.asarray(columns["value_intensity"], dtype=np.float64),
            "censored": np.asarray(columns["censored"], dtype=bool),
            "missing": np.asarray(columns["missing"], dtype=bool),
        }
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_manifest_text(manifest: Mapping[str, Any]) -> str:
    return json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ) + "\n"


def _fixture_manifest(datasets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return (
        {
            "schema": FIXTURE_SCHEMA,
            "fixture_id": FIXTURE_ID,
            "description": (
                "Stage I-1 deterministic synthetic hidden-feedback benchmark: main regime plus the "
                "N0 steady-state and N1 pooled-observable negative controls. Generator only; no "
                "fitting or discovery result is stored."
            ),
            "root_seed": ROOT_SEED,
            "reference_concentration_uM": C_REFERENCE_UM,
            "solver": dict(SOLVER_OPTIONS),
            "observation": {
                "model": "log Y | X ~ Normal(log(s * h(X)), sigma^2)",
                "response_scale_per_uM": DEFAULT_RESPONSE_SCALE_PER_UM,
                "detection_limit": DEFAULT_DETECTION_LIMIT,
                "left_censoring": "value reported at the limit with censored=True",
                "technical_missing": "separate mask with its own seeded stream",
                "replications": "independent destructive sample groups; no hidden technical replicate",
            },
            "generated_with": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "cytoweave_benchmark_schema": BENCHMARK_SCHEMA,
            },
            "datasets": dict(datasets),
            "negative_controls": {key: dict(value) for key, value in _NEGATIVE_CONTROL_NOTES.items()},
            "claims": {
                "round": "I-1 generator only",
                "recovered_within_candidate_set": "not evaluated (no fitting in I-1)",
            },
        }
    )


def write_fixture(directory: str | Path | None = None) -> Mapping[str, str]:
    """Write the committed fixture deterministically and return file digests.

    The fixture contains the small main-regime dataset plus the N0 and N1
    negative controls.  Byte content is deterministic for a fixed environment:
    the NPZ archives use a fixed entry timestamp and order, and the manifest is
    canonical JSON with sorted keys.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    base.mkdir(parents=True, exist_ok=True)
    specs = _fixture_dataset_specs()
    datasets_metadata: dict[str, Any] = {}
    for key in FIXTURE_DATASET_ORDER:
        design, truth, trials = specs[key]
        dataset = generate_dataset(design, truth, trials, dataset_id=key)
        arrays = _dataset_to_arrays(dataset)
        path = base / f"{key}.npz"
        save_deterministic_npz(path, dict(arrays))
        metadata = {
            "file": path.name,
            "sha256": _sha256_file(path),
            "dataset_digest": dataset.digest,
            "dataset_id": dataset.dataset_id,
            "regime_id": dataset.regime_id,
            "truth_id": dataset.truth_id,
            "truth_digest": dataset.truth_digest,
            "design_digest": dataset.design_digest,
            "trial_ids": list(dataset.trial_ids),
            "sample_count": dataset.sample_count,
            "row_count": dataset.row_count,
            "panels": [_panel_metadata(panel, index) for index, panel in enumerate(dataset.panels)],
            "negative_control": (
                dict(_NEGATIVE_CONTROL_NOTES[key]) if key in _NEGATIVE_CONTROL_NOTES else None
            ),
        }
        datasets_metadata[key] = metadata
    manifest = _fixture_manifest(datasets_metadata)
    manifest_path = base / "manifest.json"
    manifest_path.write_bytes(_canonical_manifest_text(manifest).encode("utf-8"))
    digests: dict[str, str] = {}
    for name in sorted([f"{key}.npz" for key in FIXTURE_DATASET_ORDER] + ["manifest.json"]):
        digests[name] = _sha256_file(base / name)
    return MappingProxyType(digests)


def fixture_digests(directory: str | Path | None = None) -> Mapping[str, str]:
    """Return the SHA-256 digest of every file in the fixture directory."""

    base = Path(directory) if directory is not None else default_fixture_dir()
    if not base.is_dir():
        _fail("E-REF-001", "/fixture", "a readable fixture directory", str(base), stage="run")
    return MappingProxyType(
        {path.name: _sha256_file(path) for path in sorted(base.iterdir()) if path.is_file()}
    )


def _load_json_strict(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail("E-SCHEMA-001", "/manifest", "unique JSON object keys", key, stage="run")
            result[key] = value
        return result

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        _fail("E-REF-001", "/fixture", "a readable fixture manifest", str(path), stage="run", remedy=str(exc))
    try:
        value = json.loads(text, object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError as exc:
        _fail("E-SCHEMA-001", "/manifest", "valid JSON", str(exc), stage="run")
    if not isinstance(value, dict):
        _fail("E-SCHEMA-001", "/manifest", "a JSON object", type(value).__name__, stage="run")
    return value


def _require_keys(mapping: Mapping[str, Any], required: Sequence[str], allowed: Sequence[str], path: str) -> None:
    missing = [key for key in required if key not in mapping]
    if missing:
        _fail("E-SCHEMA-001", path, "required manifest fields", missing, stage="run")
    unknown = [key for key in mapping if key not in allowed]
    if unknown:
        _fail("E-SCHEMA-001", path, "only declared manifest fields", unknown, stage="run")


@dataclass(frozen=True)
class StageIFixture:
    """A loaded and digest-verified Stage I synthetic fixture."""

    schema: str
    manifest: Mapping[str, Any]
    datasets: Mapping[str, BenchmarkDataset]
    base_dir: Path

    def __post_init__(self) -> None:
        _string(self.schema, "/schema")
        object.__setattr__(self, "manifest", MappingProxyType(dict(self.manifest)))
        object.__setattr__(self, "datasets", MappingProxyType(dict(self.datasets)))

    @property
    def digests(self) -> Mapping[str, str]:
        return fixture_digests(self.base_dir)


_TOP_LEVEL_KEYS = (
    "schema", "fixture_id", "description", "root_seed", "reference_concentration_uM", "solver",
    "observation", "generated_with", "datasets", "negative_controls", "claims",
)
_DATASET_KEYS = (
    "file", "sha256", "dataset_digest", "dataset_id", "regime_id", "truth_id", "truth_digest",
    "design_digest", "trial_ids", "sample_count", "row_count", "panels", "negative_control",
)
_PANEL_KEYS = (
    "panel_index", "regime_id", "design_id", "truth_id", "trial_id", "panel_id", "observables",
    "reference_concentration_uM", "response_scale_per_uM", "sigma", "detection_limit",
    "design_digest", "truth_digest", "sample_count", "row_count",
)
_OBSERVABLE_KEYS = ("observable_id", "state_refs", "panel_id", "description")


def _panel_from_metadata(metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> ObservedPanel:
    _require_keys(metadata, _PANEL_KEYS, _PANEL_KEYS, "/datasets/panels")
    observable_records = metadata["observables"]
    if not isinstance(observable_records, list) or not observable_records:
        _fail("E-SCHEMA-001", "/panels/observables", "a non-empty list of observable records",
              observable_records, stage="run")
    if any(not isinstance(record, Mapping) for record in observable_records):
        _fail("E-SCHEMA-001", "/panels/observables", "observable records", None, stage="run")
    for record in observable_records:
        _require_keys(record, _OBSERVABLE_KEYS, _OBSERVABLE_KEYS, "/panels/observables")
    observables = tuple(
        ObservableDefinition(
            observable_id=record["observable_id"],
            state_refs=tuple(record["state_refs"]),
            panel_id=record["panel_id"],
            description=record["description"],
        )
        for record in observable_records
    )
    panel = ObservedPanel(
        schema=OBSERVED_PANEL_SCHEMA,
        regime_id=str(metadata["regime_id"]),
        design_id=str(metadata["design_id"]),
        truth_id=str(metadata["truth_id"]),
        trial_id=int(metadata["trial_id"]),
        panel_id=str(metadata["panel_id"]),
        observables=observables,
        sample_id=tuple(arrays["sample_id"].tolist()),
        arm_id=tuple(arrays["arm_id"].tolist()),
        condition_id=tuple(arrays["condition_id"].tolist()),
        input_level_UM_per_min=tuple(float(value) for value in arrays["input_level_uM_per_min"].tolist()),
        time_min=tuple(float(value) for value in arrays["time_min"].tolist()),
        replicate_index=tuple(int(value) for value in arrays["replicate_index"].tolist()),
        observable_id=tuple(arrays["observable_id"].tolist()),
        value_intensity=tuple(float(value) for value in arrays["value_intensity"].tolist()),
        censored=tuple(bool(value) for value in arrays["censored"].tolist()),
        missing=tuple(bool(value) for value in arrays["missing"].tolist()),
        split=tuple(arrays["split"].tolist()),
        reference_concentration_UM=float(metadata["reference_concentration_uM"]),
        response_scale_per_UM=float(metadata["response_scale_per_uM"]),
        sigma=float(metadata["sigma"]),
        detection_limit=float(metadata["detection_limit"]),
        design_digest=str(metadata["design_digest"]),
        truth_digest=str(metadata["truth_digest"]),
    )
    if panel.sample_count != int(metadata["sample_count"]) or panel.row_count != int(metadata["row_count"]):
        _fail(
            "E-SERIAL-001", "/panels", "manifest row/sample counts matching the stored table",
            {"manifest": (metadata["sample_count"], metadata["row_count"]),
             "table": (panel.sample_count, panel.row_count)},
            stage="run",
        )
    return panel


def _dataset_from_arrays(metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> BenchmarkDataset:
    _require_keys(metadata, _DATASET_KEYS, _DATASET_KEYS, "/datasets")
    panels_metadata = metadata["panels"]
    if not isinstance(panels_metadata, list) or not panels_metadata:
        _fail("E-SCHEMA-001", "/datasets/panels", "a non-empty list of panel metadata records", None, stage="run")
    if any(not isinstance(item, Mapping) for item in panels_metadata):
        _fail("E-SCHEMA-001", "/datasets/panels", "panel metadata records", None, stage="run")
    panel_indices = np.asarray(arrays["panel_index"], dtype=np.int64)
    declared_indices = [int(item["panel_index"]) for item in panels_metadata]
    if sorted(declared_indices) != list(range(len(declared_indices))):
        _fail("E-SCHEMA-001", "/datasets/panels", "contiguous panel indices from zero", declared_indices, stage="run")
    panel_by_index = {int(item["panel_index"]): item for item in panels_metadata}
    panels: list[ObservedPanel] = []
    for index in range(len(panels_metadata)):
        mask = panel_indices == index
        if not np.any(mask):
            _fail("E-SERIAL-001", "/datasets/panels", "rows for every declared panel", index, stage="run")
        subset = {name: value[mask] for name, value in arrays.items()}
        panels.append(_panel_from_metadata(panel_by_index[index], subset))
    dataset = BenchmarkDataset(
        schema=DATASET_SCHEMA,
        dataset_id=str(metadata["dataset_id"]),
        regime_id=str(metadata["regime_id"]),
        truth_id=str(metadata["truth_id"]),
        truth_digest=str(metadata["truth_digest"]),
        design_digest=str(metadata["design_digest"]),
        trial_ids=tuple(int(value) for value in metadata["trial_ids"]),
        panels=tuple(panels),
    )
    if dataset.digest != metadata["dataset_digest"]:
        _fail(
            "E-SERIAL-001", "/dataset_digest", "the manifest dataset digest",
            {"manifest": metadata["dataset_digest"], "recomputed": dataset.digest}, stage="run",
        )
    return dataset


def load_fixture(directory: str | Path | None = None) -> StageIFixture:
    """Load and verify a Stage I synthetic fixture.

    Every dataset file must match its manifest SHA-256 and every reconstructed
    dataset must match its recorded stable digest; unknown fields, missing files
    and duplicate JSON keys are rejected.
    """

    base = Path(directory) if directory is not None else default_fixture_dir()
    manifest_path = base / "manifest.json"
    manifest = _load_json_strict(manifest_path)
    _require_keys(manifest, _TOP_LEVEL_KEYS, _TOP_LEVEL_KEYS, "/manifest")
    if manifest["schema"] != FIXTURE_SCHEMA:
        _fail("E-SCHEMA-001", "/manifest/schema", FIXTURE_SCHEMA, manifest["schema"], stage="run")
    if manifest["fixture_id"] != FIXTURE_ID:
        _fail("E-SCHEMA-001", "/manifest/fixture_id", FIXTURE_ID, manifest["fixture_id"], stage="run")
    if int(manifest["root_seed"]) != ROOT_SEED:
        _fail("E-SERIAL-001", "/manifest/root_seed", ROOT_SEED, manifest["root_seed"], stage="run")
    datasets_metadata = manifest["datasets"]
    if not isinstance(datasets_metadata, Mapping) or set(datasets_metadata) != set(FIXTURE_DATASET_ORDER):
        _fail("E-SCHEMA-001", "/manifest/datasets", "the declared fixture dataset keys",
              list(datasets_metadata) if isinstance(datasets_metadata, Mapping) else datasets_metadata, stage="run")
    datasets: dict[str, BenchmarkDataset] = {}
    for key in FIXTURE_DATASET_ORDER:
        metadata = datasets_metadata[key]
        if not isinstance(metadata, Mapping):
            _fail("E-SCHEMA-001", f"/manifest/datasets/{key}", "a dataset metadata record", None, stage="run")
        file_name = metadata.get("file")
        if not isinstance(file_name, str) or Path(file_name).name != file_name:
            _fail("E-SCHEMA-001", f"/manifest/datasets/{key}/file", "one relative file name", file_name, stage="run")
        path = base / file_name
        if not path.is_file():
            _fail("E-REF-001", f"/manifest/datasets/{key}/file", "an existing fixture file", str(path), stage="run")
        digest = _sha256_file(path)
        if digest != metadata.get("sha256"):
            _fail("E-SERIAL-001", f"/manifest/datasets/{key}/sha256", metadata.get("sha256"), digest, stage="run")
        try:
            with np.load(path, allow_pickle=False) as archive:
                names = set(archive.files)
                if names != set(_ARRAY_NAMES):
                    _fail("E-SERIAL-001", f"/datasets/{key}", "the declared array columns",
                          {"missing": sorted(set(_ARRAY_NAMES) - names), "unexpected": sorted(names - set(_ARRAY_NAMES))},
                          stage="run")
                arrays = {name: np.asarray(archive[name]) for name in _ARRAY_NAMES}
        except (OSError, ValueError) as exc:
            _fail("E-SERIAL-001", f"/datasets/{key}", "a readable deterministic NPZ archive", str(exc), stage="run")
        datasets[key] = _dataset_from_arrays(metadata, arrays)
    return StageIFixture(schema=FIXTURE_SCHEMA, manifest=manifest, datasets=datasets, base_dir=base)


__all__ = [
    "BENCHMARK_SCHEMA",
    "CANDIDATE_MECHANISMS",
    "C_REFERENCE_UM",
    "DEFAULT_DETECTION_LIMIT",
    "DEFAULT_REPETITIONS",
    "DEFAULT_RESPONSE_SCALE_PER_UM",
    "DEFAULT_SIGMA",
    "DATASET_SCHEMA",
    "FIXTURE_ID",
    "FIXTURE_SCHEMA",
    "FIXTURE_DATASET_ORDER",
    "INTERVENTION_ARMS",
    "INTENSITY_UNIT",
    "MAIN_ARM_IDS",
    "N0_ARM_IDS",
    "N1_ARM_IDS",
    "OBSERVABLE_PANELS",
    "OBSERVED_PANEL_SCHEMA",
    "PANEL_IDS",
    "POWER_REPETITIONS",
    "POWER_SIGMAS",
    "REGIME_IDS",
    "ROOT_SEED",
    "SAMPLING_GRIDS",
    "SCALED_STATE_UNIT",
    "SOLVER_ATOL",
    "SOLVER_METHOD",
    "SOLVER_OPTIONS",
    "SOLVER_RTOL",
    "STATE_IDS",
    "STEADY_STATE_TIME_MIN",
    "STREAM_IDS",
    "TIME_UNIT",
    "TRUTH_KINETIC_DEFAULTS",
    "TRUTH_MECHANISM_IDS",
    "TRAJECTORY_SCHEMA",
    "TRIALS_PER_REGIME",
    "BenchmarkDataset",
    "BenchmarkDesign",
    "BenchmarkTruth",
    "CandidateMechanism",
    "InterventionArm",
    "ObservableDefinition",
    "ObservedPanel",
    "StageIFixture",
    "SteadyStateEquivalence",
    "TruthTrajectory",
    "analytic_steady_state",
    "candidate_mechanism",
    "candidate_model_specs",
    "candidate_problem_spec",
    "default_fixture_dir",
    "design_for_regime",
    "fixture_digests",
    "generate_dataset",
    "generator_for",
    "intervention_arm",
    "load_fixture",
    "lumped_ab_prediction_UM",
    "m4_effective_input_UM_per_min",
    "m4_steady_state_from_effective_input",
    "main_design",
    "n0_steady_state_design",
    "n1_lumped_observable_design",
    "observe_panel",
    "seed_sequence_for",
    "simulate_truth",
    "steady_state_equivalence",
    "truth_for_mechanism",
    "write_fixture",
]
