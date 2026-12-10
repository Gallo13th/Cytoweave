"""Stage J-5: simulation-only active experimental design for the MCF-10A J model.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §5 (active
design, simulation only).  The module answers one planning question and never
an execution question: given the frozen Stage J candidate mechanisms
``J-M0 .. J-M3`` with declared priors and a frozen abstract cost budget, which
synthetic design ``u`` (arm x sampling grid x observed panel x replicate count)
is expected to distinguish the candidates best?

The formal target is

.. code-block:: text

    u* = argmax_{u in U, cost(u) <= B} I(M; Y | u, D)

    p_m(y | u, D) = integral p(y | m, theta, u) p(theta | m, D) dtheta
    p(y | u, D)   = sum_m w_m p_m(y | u, D),  w_m = P(M = m | D)
    I(M; Y | u, D) = sum_m w_m E_{Y ~ p_m}[log p_m(Y | u, D) - log p(Y | u, D)]

Expected information gain (EIG) is in nats and bounded by ``H(M | D)``.  The
estimator is **reused** from :mod:`cytoweave.stage_i_design`: the nested
posterior-predictive Monte Carlo estimator, its per-design PCG64 seed policy,
the bootstrap interval, the convergence rule, the abstract cost filter, the
tie-grouped ranking and the negative-control classification are the tested
Stage I machinery.  This module only supplies the Stage J design axes, the
declared J priors/costs and the frozen J forward surrogate, and it packages the
generic result as a Stage J report with the §5 flags and ledgers.

Declared forward surrogate
--------------------------

There is no admitted Stage J real-data fit yet (the J-4 recovery route is
closed without a fresh G4 GO), so the posterior-predictive distribution used
here is *not* a fitted posterior.  It is a clearly labelled offline surrogate:

* candidate equations are the declared :mod:`cytoweave.stage_j_model` terms
  (J-M0 feed-forward, J-M1 ``1 + gamma*C_eff`` division, J-M2 ``dr + lambda*g``
  adaptation, J-M3 ``dC + delta*C`` self-limitation) applied to the declared
  dimensionless active fractions ``r, A, B, C``;
* the coupled cascade is integrated with a declared piecewise-constant
  exponential (zero-order-hold) step of :data:`DEFAULT_SURROGATE_STEP_S`
  seconds -- an explicit synthetic numerical surrogate, not the DOP853 forward
  map of :mod:`cytoweave.stage_j_model`;
* observations are the declared Stage J anchored log-intensities
  ``log f_j(T_j * x) + b_batch`` with the declared lognormal scale
  :data:`cytoweave.stage_j_model.OBSERVATION_SIGMA`, modelled by the generic
  Gaussian-in-log-intensity observation of :mod:`cytoweave.stage_i_design`;
  detection-limit censoring and saturation are *not* simulated in this planning
  surrogate and are recorded as a limitation;
* every parameter prior is the declared Stage J box/truth rescaled into a
  declared uncertainty interval (rates), a declared non-negative uniform
  interval (the mechanism coefficients ``gamma/lambda/delta``) and a declared
  retained-efficacy interval for the MEK/ERK inhibitor classes.  A caller may
  inject externally reviewed posteriors by building the same parameter priors,
  but this module never fits and never updates a prior.

Design space
------------

The authorized design axes are the declared Stage J pieces:

* arms: the declared vehicle/EGF dose/inhibitor arms of ``stage_j_model``;
* grids: the declared ``seconds_80`` and ``minutes_12`` windows and the
  declared ``baseline_only`` negative-control grid;
* panels: declared r/A/B/C subsets (plus a declared total-protein bridge panel);
* replicates: declared independent-culture counts 1, 2 and 3.

Cost is abstract: ``readout units x unit cost + sample overhead + fixed
plex/calibration charge + instrument-time charge``.  Designs whose abstract
cost exceeds the budget are reported as ``NOT_TESTABLE`` (never silently
dropped).  Designs outside the authorized axes are reported with explicit
reasons and never enter the ranking (§5: unauthorized, unmapped or
uncalibrated designs do not participate).

Hard boundaries
---------------

* No real experiment is executed, scheduled, purchased or sent to a device.
* No network access and no laboratory/device interface exists in this module.
* No Stage J real-data likelihood or admission check is evaluated; no fitted
  posterior is used in the default route.
* A returned design is a synthetic plan, not permission to run an experiment,
  not a mechanism claim and not a claim about any measured system.

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
import numbers
from typing import Any

import numpy as np

from .errors import FrozenMap, contract_fail
from .specs import stable_digest
from . import stage_j_model as _model
from .stage_i_design import (
    CONTROL_ARMS,
    DEFAULT_CONFIDENCE_LEVEL,
    AnalyticMechanismModel,
    DesignCandidate,
    DesignReport,
    DesignScore,
    DesignSearchConfig,
    DesignStatus,
    GaussianObservation,
    MarginalPrior,
    ParameterPrior,
    estimate_expected_information_gain,
    gaussian_location_mutual_information,
    normal_prior,
    search_designs,
)


# ---------------------------------------------------------------------------
# Schema identity and declared constants

DESIGN_SCHEMA = "cytoweave.stage_j.design_report/v1"
"""Schema tag of the frozen Stage J-5 design report."""

SURROGATE_ID = "cytoweave.stage_j.design_surrogate/zoh_exponential_cascade/v1"
"""Identity of the declared simulation-only forward surrogate."""

COST_SCHEMA = "cytoweave.stage_j.design_cost_model/v1"
"""Schema tag of the declared abstract cost model."""

DEFAULT_SEED = _model.ROOT_SEED
"""Root PCG64 seed of the Stage J design search (the J-3 declared seed)."""

DEFAULT_OUTER_SAMPLES = 512
"""Outer Monte Carlo samples per design at the default Stage J setting."""

DEFAULT_INNER_SAMPLES_PER_MECHANISM = 64
"""Inner prior samples per mechanism and outer sample at the default setting."""

DEFAULT_BOOTSTRAP_RESAMPLES = 100
"""Bootstrap resamples of the EIG percentile interval."""

DEFAULT_CONVERGENCE_STDERR_NATS = 0.10
"""Declared convergence tolerance of the Monte Carlo standard error, in nats."""

DEFAULT_ZERO_GAIN_NATS = 0.02
"""EIG at or below this value is a zero-gain negative control, in nats."""

DEFAULT_TIE_NATS = 0.03
"""EIG differences below this value are reported as tied, in nats."""

DEFAULT_COST_BUDGET = 90.0
"""Default abstract Stage J design budget ``B`` in declared cost units."""

DEFAULT_SURROGATE_STEP_S = 30.0
"""Declared zero-order-hold integration step of the forward surrogate, in s."""

DEFAULT_RATE_RELATIVE_UNCERTAINTY = 0.15
"""Declared relative half-width of the shared-rate prior intervals."""

SENSITIVITY_OUTER_SAMPLES = 256
"""Outer samples used by the declared sensitivity ledger."""

SENSITIVITY_INNER_SAMPLES = 64
"""Inner prior samples used by the declared sensitivity ledger."""

SENSITIVITY_PRIOR_SCALES = (0.5, 2.0)
"""Declared prior-width scales probed by the prior sensitivity ledger."""

SENSITIVITY_DESIGN_IDS = (
    "u_min_rABC_rep1",
    "u_sec_rABC_rep1",
    "u_min_mek_rABC",
    "u_min_erk_rABC",
)
"""Curated designs probed by the declared sensitivity ledger."""

RANKING_STABILITY_TOP_K = 3
"""Top-k design-set stability reported by the ranking-stability ledger."""

MAX_DESIGN_CANDIDATES = 256
"""Guard against accidentally fanning out an unbounded Stage J design grid."""

DISABLED_CLAIMS = (
    "real_experiment_execution",
    "device_or_laboratory_control",
    "purchase_or_scheduling_action",
    "real_measured_data_fitting",
    "real_data_admission",
    "fitted_posterior_used_by_default",
    "mechanism_recovery",
    "causal_mechanism_claim",
    "global_identifiability",
    "absolute_concentration_or_flux",
)
"""Claims the simulation-only Stage J design report keeps closed."""

POSTERIOR_SOURCES = frozenset({"declared_synthetic_prior", "fitted_posterior_adapter"})
"""Allowed provenance labels of the parameter prior used by a design report."""

REPORT_FLAG_KEYS = (
    "synthetic_surrogate",
    "declared_synthetic_priors",
    "fitted_posterior_used",
    "real_experiment_executed",
    "real_measured_data_used",
    "real_data_admission_evaluated",
    "network_used",
    "device_connected",
    "execution_interface_available",
    "procurement_interface_available",
    "mechanism_claim",
)
"""Every Stage J design report carries these boolean provenance flags."""

# Abstract cost model constants (deliberately abstract units, never money).
COST_PER_READOUT = 0.5
COST_PER_SAMPLE = 1.0
PLEX_CALIBRATION_COST = 6.0
INSTRUMENT_HOUR_COST = 30.0

COST_MODEL = FrozenMap({
    "schema": COST_SCHEMA,
    "formula": (
        "0.5 * readout_units + 1.0 * samples + 6.0 (plex/calibration) + "
        "30.0 * instrument_hours"
    ),
    "readout_units": "n_samples * n_panel_channels",
    "samples": "n_arms * n_time_points * n_replicates",
    "instrument_hours": "n_arms * max(time_points_s) / 3600",
    "plex_calibration": "fixed declared per-design calibration/bridge charge",
    "control_arm": "the matched vehicle control is part of a non-control design",
    "units": "abstract cost units, not money, bench time or instrument booking",
    "budget": DEFAULT_COST_BUDGET,
})
"""Explicit abstract Stage J design cost model (§5 sampling and cost row)."""

_fail = partial(contract_fail, stage="schema", object_ref=("stage_j_design",))


# ---------------------------------------------------------------------------
# Small validation helpers


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _finite(value: Any, path: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite number", value)
    number = float(value)
    if not math.isfinite(number):
        _fail("E-NUM-001", path, "a finite number", value)
    if positive and number <= 0.0:
        _fail("E-NUM-001", path, "a positive finite number", number)
    if nonnegative and number < 0.0:
        _fail("E-NUM-001", path, "a non-negative finite number", number)
    return number


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _fail("E-NUM-001", path, "a positive integer", value)
    number = int(value)
    if number < 1:
        _fail("E-NUM-001", path, "a positive integer", number)
    return number


def _probability(value: Any, path: str) -> float:
    number = _finite(value, path, nonnegative=True)
    if number > 1.0:
        _fail("E-NUM-001", path, "a probability in [0, 1]", number)
    return number


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "a mapping", type(value).__name__)
    return value


def _sequence(value: Any, path: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _fail("E-SCHEMA-001", path, "a sequence", type(value).__name__)
    return tuple(value)


# ---------------------------------------------------------------------------
# Declared design space


DESIGN_ARMS: tuple[str, ...] = _model.ARM_IDS
"""Declared abstract intervention arms of the Stage J design space."""

DESIGN_GRIDS: Mapping[str, tuple[float, ...]] = FrozenMap({
    "seconds_80": _model.declared_grid("seconds_80").time_points_s,
    "minutes_12": _model.declared_grid("minutes_12").time_points_s,
    "baseline_only": (0.0,),
})
"""Declared sampling grids in seconds; the baseline grid is a negative control."""

DESIGN_GRID_IDS: tuple[str, ...] = tuple(sorted(DESIGN_GRIDS))

DESIGN_PANELS: Mapping[str, tuple[str, ...]] = FrozenMap({
    "r": ("pEGFR_activity",),
    "A": ("pRAF1_S338",),
    "B": ("pMEK_activity",),
    "C": ("pERK_activity",),
    "AB": ("pRAF1_S338", "pMEK_activity"),
    "BC": ("pMEK_activity", "pERK_activity"),
    "ABC": ("pRAF1_S338", "pMEK_activity", "pERK_activity"),
    "rABC": (
        "pEGFR_activity", "pRAF1_S338", "pMEK_activity", "pERK_activity",
    ),
    "rABC_totals": _model.OBSERVABLE_IDS,
})
"""Declared Stage J observation panels (r/A/B/C subsets plus a full bridge panel)."""

DESIGN_PANEL_IDS: tuple[str, ...] = tuple(sorted(DESIGN_PANELS))

DESIGN_REPLICATES: tuple[int, ...] = (1, 2, 3)
"""Declared independent-culture replicate counts of the design space."""


def _require_grid(grid_id: str) -> tuple[float, ...]:
    _text(grid_id, "/grid_id")
    if grid_id not in DESIGN_GRIDS:
        _fail(
            "E-REF-001", "/grid_id",
            f"one of the declared grids {list(DESIGN_GRID_IDS)}", grid_id,
        )
    return tuple(DESIGN_GRIDS[grid_id])


def _require_panel(panel_id: str) -> tuple[str, ...]:
    _text(panel_id, "/panel_id")
    if panel_id not in DESIGN_PANELS:
        _fail(
            "E-REF-001", "/panel_id",
            f"one of the declared panels {list(DESIGN_PANEL_IDS)}", panel_id,
        )
    return tuple(DESIGN_PANELS[panel_id])


def _require_arm(arm_id: str) -> Any:
    _text(arm_id, "/arm")
    if arm_id not in DESIGN_ARMS:
        _fail(
            "E-REF-001", "/arm",
            f"one of the declared arms {list(DESIGN_ARMS)}", arm_id,
        )
    return _model.declared_arm(arm_id)


def _match_grid(times: tuple[float, ...]) -> str | None:
    for grid_id in DESIGN_GRID_IDS:
        if tuple(DESIGN_GRIDS[grid_id]) == tuple(times):
            return grid_id
    return None


def _match_panel(panel: tuple[str, ...]) -> str | None:
    for panel_id in DESIGN_PANEL_IDS:
        if tuple(DESIGN_PANELS[panel_id]) == tuple(panel):
            return panel_id
    return None


# ---------------------------------------------------------------------------
# Abstract cost model


@dataclass(frozen=True)
class JCostBreakdown:
    """Declared abstract cost breakdown of one Stage J design.

    ``units`` are abstract cost units, never money, bench time or an instrument
    booking.  The matched vehicle control is charged as part of a non-control
    design, exactly as §5's sampling-and-cost row requires.
    """

    schema_version: str
    readout_units: int
    readout_cost: float
    sample_count: int
    sample_cost: float
    plex_calibration_cost: float
    instrument_hours: float
    instrument_time_cost: float
    total: float
    budget: float
    feasible: bool

    def __post_init__(self) -> None:
        _text(self.schema_version, "/schema_version")
        for name in ("readout_units", "sample_count"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), "/" + name))
        for name in (
            "readout_cost", "sample_cost", "plex_calibration_cost",
            "instrument_hours", "instrument_time_cost", "total", "budget",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), "/" + name, nonnegative=True))
        if not isinstance(self.feasible, bool):
            _fail("E-SCHEMA-001", "/feasible", "a boolean", self.feasible)
        components = math.fsum([
            float(self.readout_cost), float(self.sample_cost),
            float(self.plex_calibration_cost), float(self.instrument_time_cost),
        ])
        if not math.isclose(float(self.total), components, rel_tol=1e-9, abs_tol=1e-9):
            _fail(
                "E-NUM-001", "/total",
                "the sum of the declared cost components", (self.total, components),
            )
        if bool(self.feasible) != bool(float(self.total) <= float(self.budget) + 1e-12):
            _fail(
                "E-NUM-001", "/feasible",
                "feasibility consistent with total <= budget",
                (self.total, self.budget, self.feasible),
            )

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "readout_units": int(self.readout_units),
            "readout_cost": float(self.readout_cost),
            "sample_count": int(self.sample_count),
            "sample_cost": float(self.sample_cost),
            "plex_calibration_cost": float(self.plex_calibration_cost),
            "instrument_hours": float(self.instrument_hours),
            "instrument_time_cost": float(self.instrument_time_cost),
            "total": float(self.total),
            "budget": float(self.budget),
            "feasible": bool(self.feasible),
        }


def j_design_cost(
    design: DesignCandidate, *, budget: float | None = None,
) -> JCostBreakdown:
    """Return the declared abstract Stage J cost breakdown of one design."""

    if not isinstance(design, DesignCandidate):
        _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
    declared_budget = DEFAULT_COST_BUDGET if budget is None else _finite(
        budget, "/budget", nonnegative=True,
    )
    arms = tuple(design.arms)
    readout_units = int(design.n_samples) * int(design.n_channels)
    sample_count = int(design.n_samples)
    instrument_hours = len(arms) * float(max(design.time_points)) / 3600.0
    readout_cost = COST_PER_READOUT * readout_units
    sample_cost = COST_PER_SAMPLE * sample_count
    instrument_cost = INSTRUMENT_HOUR_COST * instrument_hours
    total = math.fsum([readout_cost, sample_cost, PLEX_CALIBRATION_COST, instrument_cost])
    return JCostBreakdown(
        schema_version=COST_SCHEMA,
        readout_units=readout_units,
        readout_cost=readout_cost,
        sample_count=sample_count,
        sample_cost=sample_cost,
        plex_calibration_cost=PLEX_CALIBRATION_COST,
        instrument_hours=instrument_hours,
        instrument_time_cost=instrument_cost,
        total=total,
        budget=declared_budget,
        feasible=bool(total <= declared_budget + 1e-12),
    )


# ---------------------------------------------------------------------------
# Authorized design construction and rejection


def _candidate(
    design_id: str,
    *,
    arm: str,
    times: Sequence[float],
    panel: Sequence[str],
    replicates: int,
    include_control: bool,
    budget: float,
) -> DesignCandidate:
    """Build one design with its declared Stage J abstract cost filled in."""

    preliminary = DesignCandidate(
        design_id=design_id,
        arm=arm,
        time_points=tuple(times),
        replicates=replicates,
        panel=tuple(panel),
        include_control=include_control,
    )
    breakdown = j_design_cost(preliminary, budget=budget)
    return DesignCandidate(
        design_id=design_id,
        arm=arm,
        time_points=tuple(times),
        replicates=replicates,
        panel=tuple(panel),
        include_control=include_control,
        cost=breakdown.total,
    )


def j_design(
    design_id: str,
    *,
    arm: str,
    grid_id: str,
    panel_id: str,
    replicates: int = 1,
    include_control: bool | None = None,
    budget: float = DEFAULT_COST_BUDGET,
) -> DesignCandidate:
    """Build one authorized Stage J design from declared axes.

    ``include_control`` defaults to ``True`` for a non-control arm (the matched
    vehicle control is required by §5) and to ``False`` for the vehicle arm.
    The declared abstract cost and its feasibility against ``budget`` are
    attached to the returned candidate.
    """

    _text(design_id, "/design_id")
    arm_record = _require_arm(arm)
    times = _require_grid(grid_id)
    panel = _require_panel(panel_id)
    count = _positive_int(replicates, "/replicates")
    if count not in DESIGN_REPLICATES:
        _fail(
            "E-REF-001", "/replicates",
            f"one of the declared replicate counts {list(DESIGN_REPLICATES)}", count,
        )
    is_control = arm_record.role == "matched_vehicle"
    if include_control is None:
        include = not is_control
    else:
        if not isinstance(include_control, bool):
            _fail("E-SCHEMA-001", "/include_control", "a boolean", include_control)
        include = include_control
    if not is_control and not include:
        _fail(
            "E-REF-001", "/include_control",
            "the matched vehicle control for a non-control arm", include,
            remedy="a non-control design always charges and includes its matched control (§5)",
        )
    return _candidate(
        design_id,
        arm=arm_record.arm_id,
        times=times,
        panel=panel,
        replicates=count,
        include_control=include,
        budget=_finite(budget, "/budget", nonnegative=True),
    )


def authorize_design(design: DesignCandidate) -> tuple[str, ...]:
    """Return the declared rejection reasons of one design (empty = authorized).

    §5 requires that only designs with a declared recorded input, a matched
    control, a declared panel/time grid and a declared independent-culture
    replicate count participate in the ranking.  Anything else is reported with
    an explicit reason and never scored.
    """

    if not isinstance(design, DesignCandidate):
        _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
    reasons: list[str] = []
    if design.arm not in DESIGN_ARMS:
        reasons.append(
            f"arm {design.arm!r} is not one of the declared Stage J arms {list(DESIGN_ARMS)}"
        )
    if _match_panel(tuple(design.panel)) is None:
        reasons.append(
            f"panel {list(design.panel)!r} is not one of the declared panels "
            f"{list(DESIGN_PANEL_IDS)}"
        )
    if _match_grid(tuple(design.time_points)) is None:
        reasons.append(
            f"time grid {list(design.time_points)!r} is not one of the declared grids "
            f"{list(DESIGN_GRID_IDS)}"
        )
    if int(design.replicates) not in DESIGN_REPLICATES:
        reasons.append(
            f"replicate count {int(design.replicates)} is not one of the declared "
            f"counts {list(DESIGN_REPLICATES)}"
        )
    if design.arm in DESIGN_ARMS and design.arm not in CONTROL_ARMS:
        if not design.include_control:
            reasons.append(
                "a non-control arm requires its matched vehicle control; "
                "an uncontrolled design is not authorized"
            )
    return tuple(reasons)


@dataclass(frozen=True)
class JDesignRejection:
    """One design excluded from the §5 ranking with its declared reasons."""

    design: DesignCandidate
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.design, DesignCandidate):
            _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(self.design).__name__)
        reasons = tuple(_text(reason, "/reasons") for reason in self.reasons)
        if not reasons:
            _fail("E-SCHEMA-001", "/reasons", "at least one rejection reason", reasons)
        object.__setattr__(self, "reasons", reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "design": self.design.to_dict(),
            "reasons": list(self.reasons),
            "reason_count": len(self.reasons),
        }


def j_design_grid(
    *,
    arms: Sequence[str] | None = None,
    grid_ids: Sequence[str] | None = None,
    panel_ids: Sequence[str] | None = None,
    replicates: Sequence[int] | None = None,
    include_controls: Sequence[bool] = (True,),
    design_prefix: str = "u",
    budget: float = DEFAULT_COST_BUDGET,
) -> tuple[DesignCandidate, ...]:
    """Enumerate a bounded Cartesian Stage J design grid.

    The default axes are the declared ones.  Cost is *not* filtered here: the
    report ranks feasible designs and reports over-budget designs separately.
    """

    arm_values = tuple(DESIGN_ARMS if arms is None else arms)
    grid_values = tuple(DESIGN_GRID_IDS if grid_ids is None else grid_ids)
    panel_values = tuple(DESIGN_PANEL_IDS if panel_ids is None else panel_ids)
    replicate_values = tuple(DESIGN_REPLICATES if replicates is None else replicates)
    control_values = tuple(bool(item) for item in include_controls)
    for grid_id in grid_values:
        _require_grid(grid_id)
    for panel_id in panel_values:
        _require_panel(panel_id)
    for count in replicate_values:
        _positive_int(count, "/replicates")
    count = (
        len(arm_values) * len(grid_values) * len(panel_values)
        * len(replicate_values) * len(control_values)
    )
    if count > MAX_DESIGN_CANDIDATES:
        _fail(
            "E-CAP-001", "/design_grid",
            f"at most {MAX_DESIGN_CANDIDATES} Stage J candidate designs", count,
            remedy="narrow the design axes or split the search into explicit batches",
        )
    declarations: list[tuple[str, str, str, int, bool]] = []
    for arm in arm_values:
        _require_arm(arm)
        for grid_id in grid_values:
            for panel_id in panel_values:
                for replicate in replicate_values:
                    for include in control_values:
                        declarations.append((arm, grid_id, panel_id, int(replicate), include))
    candidates: list[DesignCandidate] = []
    for index, (arm, grid_id, panel_id, replicate, include) in enumerate(declarations):
        is_control = _model.declared_arm(arm).role == "matched_vehicle"
        if not is_control and not include:
            continue
        candidates.append(_candidate(
            f"{design_prefix}_{index:04d}",
            arm=arm,
            times=_require_grid(grid_id),
            panel=_require_panel(panel_id),
            replicates=replicate,
            include_control=include,
            budget=budget,
        ))
    if not candidates:
        _fail("E-SCHEMA-001", "/design_grid", "at least one candidate design", candidates)
    return tuple(candidates)


def curated_design_grid(
    *, budget: float = DEFAULT_COST_BUDGET,
) -> tuple[DesignCandidate, ...]:
    """Return the curated Stage J design grid used by the acceptance checks.

    The grid spans the §5 design axes and deliberately includes:

    * the full r/A/B/C panel on the high-dose EGF arm for both declared windows;
    * reduced panels (C, r, ABC) and the declared total-protein bridge panel;
    * the MEK/ERK inhibitor classes and a lower EGF dose arm;
    * a second replicate (exactly at the default budget) and over-budget designs;
    * declared zero-gain negative controls: the vehicle-only arm and a
      baseline-only schedule;
    * deliberately unauthorized designs (an unregistered arm, a missing matched
      control, an unregistered panel and an unregistered time grid) that the
      report must reject without scoring.
    """

    declared = (
        j_design("u_min_rABC_rep1", arm="egf_20", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_min_rABC_rep2", arm="egf_20", grid_id="minutes_12",
                 panel_id="rABC", replicates=2, budget=budget),
        j_design("u_sec_rABC_rep1", arm="egf_20", grid_id="seconds_80",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_sec_rABC_rep2", arm="egf_20", grid_id="seconds_80",
                 panel_id="rABC", replicates=2, budget=budget),
        j_design("u_min_rABC_rep3", arm="egf_20", grid_id="minutes_12",
                 panel_id="rABC", replicates=3, budget=budget),
        j_design("u_min_ABC", arm="egf_20", grid_id="minutes_12",
                 panel_id="ABC", replicates=1, budget=budget),
        j_design("u_min_C", arm="egf_20", grid_id="minutes_12",
                 panel_id="C", replicates=1, budget=budget),
        j_design("u_min_r", arm="egf_20", grid_id="minutes_12",
                 panel_id="r", replicates=1, budget=budget),
        j_design("u_min_egf2_rABC", arm="egf_2", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_low_dose_rABC", arm="egf_0p4", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_min_mek_rABC", arm="egf_20_mek_inhibitor", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_min_erk_rABC", arm="egf_20_erk_inhibitor", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_vehicle_only", arm="vehicle", grid_id="minutes_12",
                 panel_id="rABC", replicates=1, budget=budget),
        j_design("u_baseline_only", arm="egf_20", grid_id="baseline_only",
                 panel_id="rABC", replicates=2, budget=budget),
    )
    unauthorized = (
        _candidate(
            "u_unregistered_arm",
            arm="egf_100",
            times=DESIGN_GRIDS["minutes_12"],
            panel=DESIGN_PANELS["rABC"],
            replicates=1,
            include_control=True,
            budget=budget,
        ),
        _candidate(
            "u_missing_control",
            arm="egf_20",
            times=DESIGN_GRIDS["minutes_12"],
            panel=DESIGN_PANELS["rABC"],
            replicates=1,
            include_control=False,
            budget=budget,
        ),
        _candidate(
            "u_unregistered_panel",
            arm="egf_20",
            times=DESIGN_GRIDS["minutes_12"],
            panel=("pMEK_activity", "pERK_unvalidated"),
            replicates=1,
            include_control=True,
            budget=budget,
        ),
        _candidate(
            "u_unregistered_grid",
            arm="egf_20",
            times=(0.0, 5.0, 10.0),
            panel=DESIGN_PANELS["rABC"],
            replicates=1,
            include_control=True,
            budget=budget,
        ),
    )
    return tuple(declared) + tuple(unauthorized)


def design_space_payload() -> dict[str, Any]:
    """Return the frozen declaration of the Stage J design space and cost model."""

    return {
        "schema": DESIGN_SCHEMA,
        "surrogate": SURROGATE_ID,
        "authority": "docs/design/stage-j-real-data-recovery.md §5",
        "arms": [
            {
                "arm_id": arm.arm_id,
                "role": arm.role,
                "egf_dose_nM": float(arm.egf_dose_nM),
                "egf_event_time_s": float(arm.egf_event_time_s),
                "mek_inhibitor_efficacy": float(arm.mek_inhibitor_efficacy),
                "erk_inhibitor_efficacy": float(arm.erk_inhibitor_efficacy),
                "abstract_level": True,
                "description": arm.description,
            }
            for arm in (_model.declared_arm(arm_id) for arm_id in DESIGN_ARMS)
        ],
        "grids": [
            {"grid_id": grid_id, "time_points_s": list(DESIGN_GRIDS[grid_id])}
            for grid_id in DESIGN_GRID_IDS
        ],
        "panels": [
            {"panel_id": panel_id, "observable_ids": list(DESIGN_PANELS[panel_id])}
            for panel_id in DESIGN_PANEL_IDS
        ],
        "replicates": list(DESIGN_REPLICATES),
        "intervention_classes": {
            "matched_vehicle": ["vehicle"],
            "egf_dose_levels": ["egf_0p4", "egf_2", "egf_20"],
            "mek_inhibitor": ["egf_20_mek_inhibitor"],
            "erk_inhibitor": ["egf_20_erk_inhibitor"],
        },
        "cost_model": dict(COST_MODEL),
        "budget": DEFAULT_COST_BUDGET,
        "baseline_only_grid_is_negative_control": True,
        "unverified_dose_policy": (
            "only the declared abstract arm levels participate; no dose beyond the "
            "declared Stage J arms and no execution mapping is authorized here"
        ),
    }


# ---------------------------------------------------------------------------
# Declared parameter priors


@dataclass(frozen=True)
class JPriorConfig:
    """The declared Stage J parameter priors used by the design surrogate.

    All priors are declared synthetic input, never a fitted posterior.  Shared
    first-order rates get symmetric uniform intervals around the declared
    :mod:`cytoweave.stage_j_model` truth; the input dose-response constants are
    fixed at their declared truth; the MEK/ERK retained efficacies ``q_mek`` /
    ``q_erk`` get declared uniform intervals; and each candidate's mechanism
    coefficient gets a declared non-negative uniform interval.  Setting
    ``rate_relative_uncertainty`` to zero (or an interval to a point) collapses
    that marginal to the declared truth, which is how the exact zero-gain
    control is constructed.
    """

    rate_relative_uncertainty: float = DEFAULT_RATE_RELATIVE_UNCERTAINTY
    coefficient_upper: Mapping[str, float] = FrozenMap({
        "J-M1": 4.0, "J-M2": 0.9, "J-M3": 1.8,
    })
    efficacy_low: Mapping[str, float] = FrozenMap({"q_mek": 0.06, "q_erk": 0.075})
    efficacy_high: Mapping[str, float] = FrozenMap({"q_mek": 0.10, "q_erk": 0.125})
    fixed_parameters: Mapping[str, float] = FrozenMap({
        "ec50_nM": _model.PARAMETER_DEFINITION_MAP["ec50_nM"].truth,
        "hill": _model.PARAMETER_DEFINITION_MAP["hill"].truth,
    })

    def __post_init__(self) -> None:
        relative = _finite(self.rate_relative_uncertainty, "/rate_relative_uncertainty", nonnegative=True)
        if relative >= 1.0:
            _fail(
                "E-NUM-001", "/rate_relative_uncertainty",
                "a relative uncertainty below 1", relative,
            )
        object.__setattr__(self, "rate_relative_uncertainty", relative)
        coefficient_upper = _mapping(self.coefficient_upper, "/coefficient_upper")
        if set(coefficient_upper) != {"J-M1", "J-M2", "J-M3"}:
            _fail(
                "E-SCHEMA-001", "/coefficient_upper",
                "exactly the mechanism-bearing candidates J-M1, J-M2, J-M3",
                tuple(sorted(coefficient_upper)),
            )
        resolved_upper = {
            candidate_id: _finite(value, f"/coefficient_upper/{candidate_id}", nonnegative=True)
            for candidate_id, value in coefficient_upper.items()
        }
        object.__setattr__(self, "coefficient_upper", FrozenMap(resolved_upper))
        efficacy_low = _mapping(self.efficacy_low, "/efficacy_low")
        efficacy_high = _mapping(self.efficacy_high, "/efficacy_high")
        if set(efficacy_low) != {"q_mek", "q_erk"} or set(efficacy_high) != {"q_mek", "q_erk"}:
            _fail(
                "E-SCHEMA-001", "/efficacy",
                "the declared inhibitor efficacy parameters q_mek and q_erk",
                (tuple(sorted(efficacy_low)), tuple(sorted(efficacy_high))),
            )
        low = {name: _probability(value, f"/efficacy_low/{name}") for name, value in efficacy_low.items()}
        high = {name: _probability(value, f"/efficacy_high/{name}") for name, value in efficacy_high.items()}
        for name in ("q_mek", "q_erk"):
            if not low[name] <= high[name]:
                _fail(
                    "E-NUM-001", f"/efficacy/{name}",
                    "low <= high", (low[name], high[name]),
                )
        object.__setattr__(self, "efficacy_low", FrozenMap(low))
        object.__setattr__(self, "efficacy_high", FrozenMap(high))
        fixed = _mapping(self.fixed_parameters, "/fixed_parameters")
        if set(fixed) != {"ec50_nM", "hill"}:
            _fail(
                "E-SCHEMA-001", "/fixed_parameters",
                "the declared input constants ec50_nM and hill", tuple(sorted(fixed)),
            )
        resolved_fixed = {name: _finite(value, f"/fixed_parameters/{name}", positive=True)
                          for name, value in fixed.items()}
        object.__setattr__(self, "fixed_parameters", FrozenMap(resolved_fixed))

    @property
    def efficacy_parameter_names(self) -> tuple[str, ...]:
        return ("q_mek", "q_erk")

    def marginals(self, mechanism_id: str) -> tuple[MarginalPrior, ...]:
        """Return the declared independent parameter priors of one candidate."""

        if mechanism_id not in _model.CANDIDATE_IDS:
            _fail(
                "E-REF-001", "/mechanism_id",
                f"one of the declared candidates {list(_model.CANDIDATE_IDS)}", mechanism_id,
            )
        relative = float(self.rate_relative_uncertainty)
        marginals: list[MarginalPrior] = []
        for name in _model.SHARED_KINETIC_PARAMETERS:
            definition = _model.PARAMETER_DEFINITION_MAP[name]
            if relative == 0.0:
                marginals.append(MarginalPrior(name=name, kind="fixed", value=definition.truth))
                continue
            low = max(float(definition.lower), definition.truth * (1.0 - relative))
            high = min(float(definition.upper), definition.truth * (1.0 + relative))
            if not low < high:
                _fail(
                    "E-NUM-001", f"/rate_prior/{name}",
                    "a positive-width declared prior interval", (low, high),
                )
            marginals.append(MarginalPrior(name=name, kind="uniform", low=low, high=high))
        for name in ("ec50_nM", "hill"):
            marginals.append(MarginalPrior(
                name=name, kind="fixed", value=float(self.fixed_parameters[name]),
            ))
        for name in self.efficacy_parameter_names:
            low = float(self.efficacy_low[name])
            high = float(self.efficacy_high[name])
            if math.isclose(low, high, rel_tol=0.0, abs_tol=1e-15):
                marginals.append(MarginalPrior(name=name, kind="fixed", value=high))
            else:
                marginals.append(MarginalPrior(name=name, kind="uniform", low=low, high=high))
        for name in _model.MECHANISM_PARAMETER_NAMES[mechanism_id]:
            upper = float(self.coefficient_upper[mechanism_id])
            if upper == 0.0:
                marginals.append(MarginalPrior(name=name, kind="fixed", value=0.0))
            else:
                marginals.append(MarginalPrior(name=name, kind="uniform", low=0.0, high=upper))
        return tuple(marginals)

    def prior_for(self, mechanism_id: str) -> ParameterPrior:
        """Return the joint ``ParameterPrior`` of one candidate."""

        return ParameterPrior(self.marginals(mechanism_id))

    def with_prior_scale(self, scale: float) -> "JPriorConfig":
        """Return a copy with the rate and coefficient prior widths scaled."""

        factor = _finite(scale, "/scale", positive=True)
        return replace(
            self,
            rate_relative_uncertainty=float(self.rate_relative_uncertainty) * factor,
            coefficient_upper=FrozenMap({
                candidate_id: float(value) * factor
                for candidate_id, value in self.coefficient_upper.items()
            }),
        )

    def with_efficacy_bounds(
        self,
        *,
        q_mek: tuple[float, float],
        q_erk: tuple[float, float],
    ) -> "JPriorConfig":
        """Return a copy with declared inhibitor retained-efficacy intervals."""

        bounds = {"q_mek": tuple(q_mek), "q_erk": tuple(q_erk)}
        for name, interval in bounds.items():
            if not isinstance(interval, (tuple, list)) or len(interval) != 2:
                _fail("E-SCHEMA-001", f"/{name}", "a (low, high) interval", interval)
        return replace(
            self,
            efficacy_low=FrozenMap({
                name: _probability(interval[0], f"/{name}/low")
                for name, interval in bounds.items()
            }),
            efficacy_high=FrozenMap({
                name: _probability(interval[1], f"/{name}/high")
                for name, interval in bounds.items()
            }),
        )

    def alternative_efficacy(self) -> "JPriorConfig":
        """Return the declared stronger-inhibition sensitivity probe."""

        return self.with_efficacy_bounds(q_mek=(0.02, 0.06), q_erk=(0.03, 0.08))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "declared_synthetic_prior",
            "rate_relative_uncertainty": float(self.rate_relative_uncertainty),
            "rate_parameters": list(_model.SHARED_KINETIC_PARAMETERS),
            "rate_prior_form": "uniform(truth*(1-r), truth*(1+r)) clipped to the declared box",
            "fixed_parameters": dict(self.fixed_parameters),
            "coefficient_upper": dict(self.coefficient_upper),
            "coefficient_prior_form": "uniform(0, declared non-negative upper)",
            "efficacy_low": dict(self.efficacy_low),
            "efficacy_high": dict(self.efficacy_high),
            "efficacy_prior_form": "uniform(declared retained-efficacy interval)",
            "posterior_updated": False,
            "note": (
                "declared synthetic priors; no Stage J fit, no posterior update and no "
                "real-data likelihood is evaluated"
            ),
        }


# ---------------------------------------------------------------------------
# Declared simulation-only forward surrogate


@dataclass(frozen=True)
class JSurrogateConfig:
    """The declared zero-order-hold forward surrogate used for predictions.

    The surrogate integrates the declared Stage J candidate equations with a
    piecewise-constant exponential step.  It is deliberately *not* the DOP853
    forward map of :mod:`cytoweave.stage_j_model`; it exists so the nested
    Monte Carlo design search stays tractable, and it is labelled as a synthetic
    surrogate in every report.
    """

    step_s: float = DEFAULT_SURROGATE_STEP_S
    observation_sigma: float = _model.OBSERVATION_SIGMA
    include_batch_offsets: bool = True
    surrogate_id: str = SURROGATE_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_s", _finite(self.step_s, "/step_s", positive=True))
        object.__setattr__(
            self, "observation_sigma",
            _finite(self.observation_sigma, "/observation_sigma", positive=True),
        )
        if not isinstance(self.include_batch_offsets, bool):
            _fail("E-SCHEMA-001", "/include_batch_offsets", "a boolean", self.include_batch_offsets)
        if not isinstance(self.surrogate_id, str) or not self.surrogate_id.strip():
            _fail("E-SCHEMA-001", "/surrogate_id", "a non-empty surrogate identifier", self.surrogate_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surrogate_id": self.surrogate_id,
            "integrator": "zero_order_hold_exponential_cascade",
            "step_s": float(self.step_s),
            "observation_model": "gaussian_in_log_intensity",
            "observation_sigma": float(self.observation_sigma),
            "batch_offsets": bool(self.include_batch_offsets),
            "censoring_simulated": False,
            "saturation_simulated": False,
            "synthetic_surrogate": True,
            "note": (
                "declared offline surrogate of the Stage J forward map; censoring and "
                "saturation of the real measurement model are not simulated here"
            ),
        }


def _required_parameter_names(mechanism_id: str) -> tuple[str, ...]:
    return (
        tuple(_model.SHARED_KINETIC_PARAMETERS)
        + ("ec50_nM", "hill", "q_mek", "q_erk")
        + tuple(_model.MECHANISM_PARAMETER_NAMES[mechanism_id])
    )


def _zoh_step(
    value: np.ndarray, activation: np.ndarray, deactivation: np.ndarray, step: float,
) -> np.ndarray:
    """One exact exponential step of ``dx/dt = activation - (activation+d)*x``."""

    total = activation + deactivation
    safe = total > 0.0
    clamped_total = np.where(safe, total, 1.0)
    inverse = np.where(safe, 1.0 / clamped_total, 0.0)
    decay = np.exp(-clamped_total * step)
    equilibrium = activation * inverse
    return equilibrium + (value - equilibrium) * decay


def _surrogate_states(
    parameters: Mapping[str, np.ndarray],
    mechanism_id: str,
    arm: Any,
    times: tuple[float, ...],
    surrogate: JSurrogateConfig,
) -> dict[float, np.ndarray]:
    """Return the declared surrogate active fractions ``(batch, 4)`` per time."""

    names = list(parameters)
    if not names:
        _fail("E-SCHEMA-001", "/parameters", "a non-empty parameter batch", names)
    batch = int(np.asarray(parameters[names[0]], dtype=float).size)
    zeros = np.zeros(batch, dtype=float)
    states = {
        "r": zeros.copy(), "A": zeros.copy(), "B": zeros.copy(), "C": zeros.copy(),
    }
    recorded: dict[float, np.ndarray] = {
        float(times[0]): np.stack([states[state] for state in _model.STATE_IDS], axis=1),
    }
    gamma = parameters.get("gamma")
    lam = parameters.get("lambda")
    delta = parameters.get("delta")
    ec50 = np.asarray(parameters["ec50_nM"], dtype=float)
    hill = np.asarray(parameters["hill"], dtype=float)
    q_mek = np.asarray(parameters["q_mek"], dtype=float)
    q_erk = np.asarray(parameters["q_erk"], dtype=float)
    has_mek_inhibitor = arm.mek_inhibitor_efficacy < 1.0
    has_erk_inhibitor = arm.erk_inhibitor_efficacy < 1.0
    ones = np.ones(batch, dtype=float)
    mek_factor = q_mek if has_mek_inhibitor else ones
    erk_factor = q_erk if has_erk_inhibitor else ones
    current = float(times[0])
    for target in times[1:]:
        remaining = float(target) - current
        while remaining > 1e-12:
            step = min(float(surrogate.step_s), remaining)
            dose = float(arm.egf_dose_nM_at(current))
            if dose <= 0.0:
                response = 0.0
            else:
                scaled = np.power(dose / ec50, hill)
                response = scaled / (1.0 + scaled)
            c_effective = erk_factor * states["C"]
            activation_r = parameters["ku"] * response
            deactivation_r = parameters["dr"]
            if mechanism_id == "J-M2":
                deactivation_r = deactivation_r + lam * response
            states["r"] = _zoh_step(states["r"], activation_r, deactivation_r, step)
            activation_a = parameters["kA"] * states["r"]
            if mechanism_id == "J-M1":
                activation_a = activation_a / (1.0 + gamma * c_effective)
            states["A"] = _zoh_step(states["A"], activation_a, parameters["dA"], step)
            activation_b = parameters["kB"] * states["A"]
            states["B"] = _zoh_step(states["B"], activation_b, parameters["dB"], step)
            activation_c = mek_factor * parameters["kC"] * states["B"]
            deactivation_c = parameters["dC"]
            if mechanism_id == "J-M3":
                deactivation_c = deactivation_c + delta * states["C"]
            states["C"] = _zoh_step(states["C"], activation_c, deactivation_c, step)
            for state in _model.STATE_IDS:
                np.clip(states[state], 0.0, 1.0, out=states[state])
            current += step
            remaining -= step
        recorded[float(target)] = np.stack(
            [states[state] for state in _model.STATE_IDS], axis=1,
        )
    return recorded


def _sample_log_median(
    parameters: Mapping[str, np.ndarray],
    mechanism_id: str,
    arm: Any,
    design: DesignCandidate,
    surrogate: JSurrogateConfig,
    indices: Sequence[int],
) -> np.ndarray:
    """Return the declared log-intensity predictions of the selected samples."""

    samples = [design.samples[index] for index in indices]
    times = tuple(sorted({float(sample.time) for sample in samples}))
    names = list(parameters)
    batch = int(np.asarray(parameters[names[0]], dtype=float).size)
    if arm.role == "matched_vehicle":
        states_by_time = {
            time: np.zeros((batch, len(_model.STATE_IDS)), dtype=float) for time in times
        }
    else:
        states_by_time = _surrogate_states(parameters, mechanism_id, arm, times, surrogate)
    predicted = np.empty((batch, len(samples)), dtype=float)
    for column, sample in enumerate(samples):
        operator = _model.declared_observation_operator(sample.channel)
        anchor = operator.total_anchor()
        curve = operator.response_curve()
        if operator.state_id is None:
            amount = float(anchor.amount)
            median = np.full(batch, curve.offset + curve.gain * amount, dtype=float)
        else:
            position = _model.STATE_IDS.index(operator.state_id)
            active = states_by_time[float(sample.time)][:, position]
            median = curve.offset + curve.gain * float(anchor.amount) * active
        if surrogate.include_batch_offsets:
            block = _model.BLOCKS[int(sample.replicate) % len(_model.BLOCKS)]
            median = median * math.exp(_model.batch_log_offset(block.batch_id))
        predicted[:, column] = np.log(median)
    return predicted


def _prediction_operator(mechanism_id: str, surrogate: JSurrogateConfig):
    """Build the vectorised prediction operator of one surrogate candidate."""

    def operator(parameters: Mapping[str, np.ndarray], design: DesignCandidate) -> np.ndarray:
        if not isinstance(design, DesignCandidate):
            _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
        names = list(parameters)
        if not names:
            _fail("E-SCHEMA-001", "/parameters", "a non-empty parameter batch", names)
        shape = tuple(np.asarray(parameters[names[0]], dtype=float).shape)
        flat = {
            name: np.asarray(values, dtype=float).reshape(-1)
            for name, values in parameters.items()
        }
        batch = int(flat[names[0]].size)
        prediction = np.empty((batch, design.n_observations), dtype=float)
        by_arm: dict[str, list[int]] = {}
        for index, sample in enumerate(design.samples):
            by_arm.setdefault(sample.arm, []).append(index)
        for arm_id, indices in by_arm.items():
            arm = _model.declared_arm(arm_id)
            columns = _sample_log_median(flat, mechanism_id, arm, design, surrogate, indices)
            for offset, index in enumerate(indices):
                prediction[:, index] = columns[:, offset]
        if not np.all(np.isfinite(prediction)):
            _fail(
                "E-NUM-001", f"/mechanism/{mechanism_id}/prediction",
                "finite log-intensity predictions", prediction,
            )
        return prediction.reshape(shape + (design.n_observations,))

    return operator


def j_mechanism_models(
    *,
    prior_config: JPriorConfig | None = None,
    surrogate: JSurrogateConfig | None = None,
    mechanism_ids: Sequence[str] | None = None,
    priors: Mapping[str, ParameterPrior] | None = None,
) -> tuple[AnalyticMechanismModel, ...]:
    """Build the frozen Stage J candidate adapters for the design estimator.

    The default route uses the declared synthetic :class:`JPriorConfig` and the
    declared forward surrogate.  ``priors`` allows an externally reviewed
    posterior to be injected per candidate without changing the forward
    surrogate; the caller is responsible for labelling that provenance in the
    report.  No fitting, posterior update or real-data likelihood is performed.
    """

    configuration = prior_config if prior_config is not None else JPriorConfig()
    if not isinstance(configuration, JPriorConfig):
        _fail("E-SCHEMA-001", "/prior_config", "a JPriorConfig", type(configuration).__name__)
    forward = surrogate if surrogate is not None else JSurrogateConfig()
    if not isinstance(forward, JSurrogateConfig):
        _fail("E-SCHEMA-001", "/surrogate", "a JSurrogateConfig", type(forward).__name__)
    identifiers = tuple(_model.CANDIDATE_IDS if mechanism_ids is None else mechanism_ids)
    if not identifiers:
        _fail("E-SCHEMA-001", "/mechanism_ids", "at least one declared candidate", identifiers)
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SCHEMA-001", "/mechanism_ids", "unique candidate identifiers", identifiers)
    provided = {} if priors is None else {
        name: value for name, value in _mapping(priors, "/priors").items()
    }
    if priors is not None and set(provided) != set(identifiers):
        _fail(
            "E-SCHEMA-001", "/priors",
            f"exactly the priors of the selected candidates {sorted(identifiers)}",
            tuple(sorted(provided)),
        )
    models: list[AnalyticMechanismModel] = []
    for mechanism_id in identifiers:
        if mechanism_id not in _model.CANDIDATE_IDS:
            _fail(
                "E-REF-001", "/mechanism_ids",
                f"one of the declared candidates {list(_model.CANDIDATE_IDS)}", mechanism_id,
            )
        candidate_prior = (
            configuration.prior_for(mechanism_id) if priors is None else provided[mechanism_id]
        )
        if not isinstance(candidate_prior, ParameterPrior):
            _fail(
                "E-SCHEMA-001", f"/priors/{mechanism_id}",
                "a ParameterPrior", type(candidate_prior).__name__,
            )
        required = set(_required_parameter_names(mechanism_id))
        if set(candidate_prior.names) != required:
            _fail(
                "E-SCHEMA-001", f"/priors/{mechanism_id}",
                f"exactly the declared parameters {sorted(required)}",
                tuple(sorted(candidate_prior.names)),
            )
        spec = _model.candidate_mechanism(mechanism_id)
        models.append(AnalyticMechanismModel(
            mechanism_id=mechanism_id,
            parameter_prior=candidate_prior,
            prediction_operator=_prediction_operator(mechanism_id, forward),
            observation_model=GaussianObservation(float(forward.observation_sigma)),
            label=(
                f"Stage J synthetic design surrogate {mechanism_id} "
                f"({spec.stage_i_analogue} analogue; declared priors; no fit)"
            ),
        ))
    if len(models) < 1:
        _fail("E-SCHEMA-001", "/mechanism_ids", "at least one candidate model", len(models))
    return tuple(models)


# ---------------------------------------------------------------------------
# Tractable reference case


def tractable_reference_models(
    *, separation: float = 1.0, prior_std: float = 0.5, sigma: float = _model.OBSERVATION_SIGMA,
) -> tuple[AnalyticMechanismModel, AnalyticMechanismModel]:
    """Two analytic mechanisms with a closed-form EIG reference.

    Each mechanism predicts a log-intensity ``theta + mean_m`` with the shared
    uncertain offset ``theta ~ N(0, prior_std^2)`` and Gaussian observation
    noise ``sigma``.  The predictive distribution of mechanism ``m`` is then
    ``N(mean_m, prior_std^2 + sigma^2)``, so the exact mutual information is the
    equal-variance Gaussian location value returned by
    :func:`cytoweave.stage_i_design.gaussian_location_mutual_information`.
    This is the tractable reference used to qualify the nested estimator; it is
    an abstract analytic check, not a biology claim.
    """

    gap = _finite(separation, "/separation", positive=True)
    spread = _finite(prior_std, "/prior_std", positive=True)
    noise = _finite(sigma, "/sigma", positive=True)
    prior = normal_prior(theta=(0.0, spread))

    def _operator(offset: float):
        def operator(parameters: Mapping[str, np.ndarray], design: DesignCandidate) -> np.ndarray:
            theta = np.asarray(parameters["theta"], dtype=float)
            return theta[..., None] + offset + np.zeros(theta.shape + (design.n_observations,))

        return operator

    return (
        AnalyticMechanismModel(
            mechanism_id="reference_low",
            parameter_prior=prior,
            prediction_operator=_operator(0.0),
            observation_model=GaussianObservation(noise),
            label="tractable Gaussian location reference mechanism 0",
        ),
        AnalyticMechanismModel(
            mechanism_id="reference_high",
            parameter_prior=prior,
            prediction_operator=_operator(gap),
            observation_model=GaussianObservation(noise),
            label="tractable Gaussian location reference mechanism 1",
        ),
    )


def tractable_reference_information_gain(
    *, separation: float = 1.0, prior_std: float = 0.5, sigma: float = _model.OBSERVATION_SIGMA,
) -> float:
    """Return the closed-form EIG of :func:`tractable_reference_models`."""

    gap = _finite(separation, "/separation", positive=True)
    spread = _finite(prior_std, "/prior_std", positive=True)
    noise = _finite(sigma, "/sigma", positive=True)
    return gaussian_location_mutual_information(
        (0.0, gap), sigma=math.hypot(spread, noise),
    )


def tractable_reference_design() -> DesignCandidate:
    """Return the one-observation design used with the tractable reference."""

    preliminary = DesignCandidate(
        "u_tractable_reference",
        arm="vehicle",
        time_points=(0.0,),
        replicates=1,
        panel=("reference",),
        include_control=False,
    )
    return replace(preliminary, cost=0.0)


# ---------------------------------------------------------------------------
# Search configuration and design report


def default_search_config(**overrides: Any) -> DesignSearchConfig:
    """Return the declared default Stage J design-search configuration."""

    configuration = dict(
        seed=DEFAULT_SEED,
        outer_samples=DEFAULT_OUTER_SAMPLES,
        inner_samples_per_mechanism=DEFAULT_INNER_SAMPLES_PER_MECHANISM,
        bootstrap_resamples=DEFAULT_BOOTSTRAP_RESAMPLES,
        confidence_level=DEFAULT_CONFIDENCE_LEVEL,
        cost_budget=DEFAULT_COST_BUDGET,
        convergence_stderr_nats=DEFAULT_CONVERGENCE_STDERR_NATS,
        zero_gain_threshold_nats=DEFAULT_ZERO_GAIN_NATS,
        tie_threshold_nats=DEFAULT_TIE_NATS,
        estimator="nested_monte_carlo",
    )
    configuration.update(overrides)
    return DesignSearchConfig(**configuration)


def smoke_search_config(**overrides: Any) -> DesignSearchConfig:
    """Return the smaller declared configuration used by the offline smoke check."""

    configuration = dict(
        seed=DEFAULT_SEED,
        outer_samples=SENSITIVITY_OUTER_SAMPLES,
        inner_samples_per_mechanism=SENSITIVITY_INNER_SAMPLES,
        bootstrap_resamples=DEFAULT_BOOTSTRAP_RESAMPLES,
        confidence_level=DEFAULT_CONFIDENCE_LEVEL,
        cost_budget=DEFAULT_COST_BUDGET,
        convergence_stderr_nats=DEFAULT_CONVERGENCE_STDERR_NATS,
        zero_gain_threshold_nats=DEFAULT_ZERO_GAIN_NATS,
        tie_threshold_nats=DEFAULT_TIE_NATS,
        estimator="nested_monte_carlo",
    )
    configuration.update(overrides)
    return DesignSearchConfig(**configuration)


def _validate_search_config(config: DesignSearchConfig) -> DesignSearchConfig:
    if not isinstance(config, DesignSearchConfig):
        _fail("E-SCHEMA-001", "/config", "a DesignSearchConfig", type(config).__name__)
    if config.estimator != "nested_monte_carlo":
        _fail(
            "E-CAP-001", "/config/estimator",
            "the nested_monte_carlo estimator for the Gaussian Stage J surrogate",
            config.estimator,
            remedy="the exact_discrete estimator only supports finite Bernoulli outcomes",
        )
    if config.mechanism_weights is not None and len(config.mechanism_weights) != len(
        _model.CANDIDATE_IDS
    ):
        _fail(
            "E-SCHEMA-001", "/config/mechanism_weights",
            f"{len(_model.CANDIDATE_IDS)} declared candidate weights",
            len(config.mechanism_weights),
        )
    return config


def _mechanism_weight_mapping(
    models: Sequence[Any], config: DesignSearchConfig,
) -> dict[str, float]:
    weights = config.mechanism_weights_for(len(models))
    return {model.mechanism_id: float(weight) for model, weight in zip(models, weights)}


def _entropy_upper_bound(weights: Mapping[str, float]) -> float:
    return float(-math.fsum(
        float(weight) * math.log(float(weight)) for weight in weights.values() if float(weight) > 0.0
    ))


def _pareto_frontier(scores: Sequence[DesignScore]) -> tuple[str, ...]:
    """Return the non-dominated feasible designs on (max EIG, min cost)."""

    feasible = [score for score in scores if score.feasible]
    frontier: list[DesignScore] = []
    for candidate in feasible:
        candidate_eig = float(candidate.expected_information_gain)  # type: ignore[arg-type]
        candidate_cost = float(candidate.cost)
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            other_eig = float(other.expected_information_gain)  # type: ignore[arg-type]
            other_cost = float(other.cost)
            if (
                other_eig >= candidate_eig - 1e-12
                and other_cost <= candidate_cost + 1e-12
                and (other_eig > candidate_eig + 1e-12 or other_cost < candidate_cost - 1e-12)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    ordered = sorted(frontier, key=lambda score: (float(score.cost), score.design.design_id))
    return tuple(score.design.design_id for score in ordered)


def _spearman_from_orders(
    order_a: Sequence[str], order_b: Sequence[str],
) -> float:
    """Spearman rank correlation of two ordered design-ID lists."""

    common = [design_id for design_id in order_a if design_id in set(order_b)]
    if len(common) < 2:
        return 1.0
    position_b = {design_id: index for index, design_id in enumerate(order_b)}
    position_a = {design_id: index for index, design_id in enumerate(order_a)}
    first = np.asarray([position_a[design_id] for design_id in common], dtype=float)
    second = np.asarray([position_b[design_id] for design_id in common], dtype=float)
    first = first - first.mean()
    second = second - second.mean()
    denominator = math.sqrt(float(np.dot(first, first)) * float(np.dot(second, second)))
    if denominator <= 0.0:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.dot(first, second) / denominator)


def _ranking_stability(
    models: Sequence[Any],
    candidates: Sequence[DesignCandidate],
    config: DesignSearchConfig,
    base_report: DesignReport,
) -> dict[str, Any]:
    """Re-run the search under an independent seed and compare the rankings.

    The first ordering is the already-computed base report; only the independent
    seed run is evaluated, which keeps the declared stability check bounded.
    """

    second_seed = int(config.seed) + 1
    if second_seed >= 2**32:
        second_seed = int(config.seed) - 1
    second_config = replace(config, seed=second_seed)
    second = search_designs(models, candidates, second_config)
    order_a = base_report.ranked_ids()
    order_b = second.ranked_ids()
    top_k = min(RANKING_STABILITY_TOP_K, len(order_a), len(order_b))
    top_a = set(order_a[:top_k])
    top_b = set(order_b[:top_k])
    overlap = len(top_a & top_b)
    return {
        "enabled": True,
        "seed_a": int(config.seed),
        "seed_b": int(second_seed),
        "outer_samples": int(config.outer_samples),
        "inner_samples_per_mechanism": int(config.inner_samples_per_mechanism),
        "ranked_a": list(order_a),
        "ranked_b": list(order_b),
        "top_k": int(top_k),
        "top_k_overlap": int(overlap),
        "top_k_stable": bool(top_k > 0 and overlap >= min(2, top_k)),
        "best_stable": bool(order_a[:1] == order_b[:1]),
        "spearman": _spearman_from_orders(order_a, order_b),
        "spearman_threshold": 0.8,
        "tie_threshold_nats": float(config.tie_threshold_nats),
        "note": (
            "ranking is a conditional simulation output under frozen declared priors; "
            "top-k set stability and rank correlation are reported instead of pretending "
            "that Monte Carlo order is exact"
        ),
    }


def _sensitivity_config(config: DesignSearchConfig) -> DesignSearchConfig:
    outer = min(int(config.outer_samples), SENSITIVITY_OUTER_SAMPLES)
    inner = min(int(config.inner_samples_per_mechanism), SENSITIVITY_INNER_SAMPLES)
    outer = max(outer, min(int(config.min_outer_samples), SENSITIVITY_OUTER_SAMPLES))
    inner = max(inner, min(int(config.min_inner_samples_per_mechanism), SENSITIVITY_INNER_SAMPLES))
    return replace(
        config,
        outer_samples=outer,
        inner_samples_per_mechanism=inner,
        bootstrap_resamples=min(int(config.bootstrap_resamples), DEFAULT_BOOTSTRAP_RESAMPLES),
        min_outer_samples=min(int(config.min_outer_samples), outer),
        min_inner_samples_per_mechanism=min(int(config.min_inner_samples_per_mechanism), inner),
    )


def _ordered_ids(scores: Mapping[str, DesignScore], tie_threshold: float) -> tuple[str, ...]:
    ordered = sorted(
        scores.values(),
        key=lambda score: (
            -float(score.expected_information_gain),  # type: ignore[arg-type]
            float(score.cost),
            score.design.design_id,
        ),
    )
    return tuple(score.design.design_id for score in ordered)


def _sensitivity_entries(
    models: Sequence[Any],
    designs: Sequence[DesignCandidate],
    config: DesignSearchConfig,
) -> dict[str, DesignScore]:
    return {
        design.design_id: estimate_expected_information_gain(models, design, config)
        for design in designs
    }


def _sensitivity_ledger(
    *,
    prior_config: JPriorConfig,
    surrogate: JSurrogateConfig,
    candidates: Sequence[DesignCandidate],
    config: DesignSearchConfig,
    design_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build the declared efficacy and prior-width sensitivity ledger.

    The ledger re-estimates a small declared design subset under (a) a stronger
    declared inhibitor-efficacy probe and (b) scaled rate/coefficient prior
    widths.  It is a sensitivity record, not a fit and not a ranking claim.
    """

    allowed = {design.design_id: design for design in candidates}
    requested = tuple(SENSITIVITY_DESIGN_IDS if design_ids is None else design_ids)
    selected = tuple(
        allowed[design_id] for design_id in requested
        if design_id in allowed and not authorize_design(allowed[design_id])
    )
    if len(selected) < 2:
        selected = tuple(
            design for design in candidates
            if not authorize_design(design)
            and design.design_id not in {"u_vehicle_only", "u_baseline_only"}
        )
    selected = selected[: max(2, min(len(selected), 5))]
    if len(selected) < 2:
        return {
            "enabled": False,
            "note": "no authorized non-control design pair available for the sensitivity ledger",
        }
    sensitivity_config = _sensitivity_config(config)
    baseline_models = j_mechanism_models(prior_config=prior_config, surrogate=surrogate)
    baseline = _sensitivity_entries(baseline_models, selected, sensitivity_config)
    baseline_order = _ordered_ids(baseline, float(sensitivity_config.tie_threshold_nats))

    alternative = prior_config.alternative_efficacy()
    efficacy_models = j_mechanism_models(
        prior_config=alternative, surrogate=surrogate,
    )
    efficacy = _sensitivity_entries(efficacy_models, selected, sensitivity_config)
    efficacy_order = _ordered_ids(efficacy, float(sensitivity_config.tie_threshold_nats))
    efficacy_entries = []
    for design in selected:
        design_id = design.design_id
        before = baseline[design_id]
        after = efficacy[design_id]
        efficacy_entries.append({
            "design_id": design_id,
            "baseline_eig_nats": float(before.expected_information_gain),  # type: ignore[arg-type]
            "alternative_eig_nats": float(after.expected_information_gain),  # type: ignore[arg-type]
            "delta_nats": float(after.expected_information_gain) - float(before.expected_information_gain),  # type: ignore[arg-type]
            "baseline_status": DesignStatus(before.status).value,
            "alternative_status": DesignStatus(after.status).value,
            "status_changed": bool(before.status is not after.status),
        })
    efficacy_deltas = [abs(entry["delta_nats"]) for entry in efficacy_entries]
    prior_scales = []
    for scale in SENSITIVITY_PRIOR_SCALES:
        scaled_models = j_mechanism_models(
            prior_config=prior_config.with_prior_scale(scale), surrogate=surrogate,
        )
        scaled = _sensitivity_entries(scaled_models, selected, sensitivity_config)
        scaled_order = _ordered_ids(scaled, float(sensitivity_config.tie_threshold_nats))
        entries = []
        for design in selected:
            design_id = design.design_id
            before = baseline[design_id]
            after = scaled[design_id]
            entries.append({
                "design_id": design_id,
                "baseline_eig_nats": float(before.expected_information_gain),  # type: ignore[arg-type]
                "scaled_eig_nats": float(after.expected_information_gain),  # type: ignore[arg-type]
                "delta_nats": float(after.expected_information_gain) - float(before.expected_information_gain),  # type: ignore[arg-type]
                "baseline_status": DesignStatus(before.status).value,
                "scaled_status": DesignStatus(after.status).value,
                "status_changed": bool(before.status is not after.status),
            })
        prior_scales.append({
            "scale": float(scale),
            "rate_relative_uncertainty": float(prior_config.with_prior_scale(scale).rate_relative_uncertainty),
            "entries": entries,
            "max_abs_delta_nats": max(abs(entry["delta_nats"]) for entry in entries),
            "ranking_changed": bool(scaled_order != baseline_order),
            "scaled_order": list(scaled_order),
        })
    return {
        "enabled": True,
        "subset_design_ids": [design.design_id for design in selected],
        "config": sensitivity_config.to_dict(),
        "baseline_order": list(baseline_order),
        "efficacy": {
            "alternative_bounds": {
                name: [
                    float(alternative.efficacy_low[name]),
                    float(alternative.efficacy_high[name]),
                ]
                for name in alternative.efficacy_parameter_names
            },
            "entries": efficacy_entries,
            "max_abs_delta_nats": max(efficacy_deltas),
            "ranking_changed": bool(efficacy_order != baseline_order),
            "alternative_order": list(efficacy_order),
        },
        "prior_scale": {
            "scales": [float(scale) for scale in SENSITIVITY_PRIOR_SCALES],
            "entries": prior_scales,
            "max_abs_delta_nats": max(
                (entry["max_abs_delta_nats"] for entry in prior_scales), default=0.0,
            ),
            "ranking_changed": any(entry["ranking_changed"] for entry in prior_scales),
        },
        "note": (
            "declared sensitivity ledger under synthetic priors and the declared "
            "surrogate; deltas are Monte Carlo planning evidence, not a data result"
        ),
    }


@dataclass(frozen=True)
class JDesignReport:
    """Ranked simulation-only Stage J active-design report (§5).

    The report contains every evaluated candidate (:attr:`scores`), the feasible
    ranking (:attr:`ranked`), the over-budget designs with their reason
    (:attr:`infeasible`), the authorized-set rejections (:attr:`rejected`), the
    zero-gain negative controls (:attr:`negative_controls`), the EIG-vs-cost
    Pareto frontier, the declared efficacy/prior sensitivity ledger, the
    independent-seed ranking-stability ledger, the frozen assumptions and the
    §5 provenance flags.  It is simulation-only and keeps every real-execution,
    mechanism and admission claim closed.
    """

    design_space: Mapping[str, Any]
    prior_config: Mapping[str, Any]
    surrogate: Mapping[str, Any]
    config: DesignSearchConfig
    mechanism_ids: tuple[str, ...]
    mechanism_weights: Mapping[str, float]
    mechanism_digests: Mapping[str, str]
    scores: tuple[DesignScore, ...]
    ranked: tuple[DesignScore, ...]
    infeasible: tuple[DesignScore, ...]
    negative_controls: tuple[DesignScore, ...]
    rejected: tuple[JDesignRejection, ...]
    tie_groups: tuple[tuple[str, ...], ...]
    pareto_frontier: tuple[str, ...]
    best_design: DesignScore | None
    status: DesignStatus | str
    assumptions: Mapping[str, Any]
    sensitivity: Mapping[str, Any]
    ranking_stability: Mapping[str, Any]
    flags: Mapping[str, bool]
    disabled_claims: tuple[str, ...]
    schema_version: str = DESIGN_SCHEMA

    def __post_init__(self) -> None:
        _text(self.schema_version, "/schema_version")
        if self.schema_version != DESIGN_SCHEMA:
            _fail("E-SCHEMA-001", "/schema_version", DESIGN_SCHEMA, self.schema_version)
        if not isinstance(self.config, DesignSearchConfig):
            _fail("E-SCHEMA-001", "/config", "a DesignSearchConfig", type(self.config).__name__)
        try:
            status = DesignStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid JDesignReport status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)
        for name in ("design_space", "prior_config", "surrogate", "assumptions",
                     "sensitivity", "ranking_stability", "mechanism_weights",
                     "mechanism_digests"):
            object.__setattr__(self, name, FrozenMap(dict(getattr(self, name))))
        for name in ("scores", "ranked", "infeasible", "negative_controls", "rejected"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "tie_groups", tuple(tuple(group) for group in self.tie_groups))
        object.__setattr__(self, "pareto_frontier", tuple(self.pareto_frontier))
        object.__setattr__(self, "mechanism_ids", tuple(self.mechanism_ids))
        object.__setattr__(self, "disabled_claims", tuple(self.disabled_claims))
        flags = {key: value for key, value in _mapping(self.flags, "/flags").items()}
        if set(flags) != set(REPORT_FLAG_KEYS):
            _fail(
                "E-SCHEMA-001", "/flags",
                f"exactly the declared report flags {list(REPORT_FLAG_KEYS)}",
                tuple(sorted(flags)),
            )
        for key in REPORT_FLAG_KEYS:
            if not isinstance(flags[key], bool):
                _fail("E-SCHEMA-001", f"/flags/{key}", "a boolean", flags[key])
        # Invariants of the simulation-only boundary: these values are not options.
        if flags["synthetic_surrogate"] is not True:
            _fail("E-CLAIM-001", "/flags/synthetic_surrogate", "True", flags["synthetic_surrogate"])
        for key in (
            "real_experiment_executed", "real_measured_data_used",
            "real_data_admission_evaluated", "network_used", "device_connected",
            "execution_interface_available", "procurement_interface_available",
            "mechanism_claim",
        ):
            if flags[key] is not False:
                _fail("E-CLAIM-001", f"/flags/{key}", "False", flags[key])
        object.__setattr__(self, "flags", FrozenMap(flags))
        evaluated_ids = {score.design.design_id for score in self.scores}
        if any(score.design.design_id not in evaluated_ids for score in self.ranked):
            _fail("E-SCHEMA-001", "/ranked", "scores drawn from the evaluated candidate set", ())
        if any(score.feasible for score in self.infeasible):
            _fail("E-SCHEMA-001", "/infeasible", "only over-budget designs", self.infeasible)
        if any(score.feasible and not score.nondiscriminating for score in self.negative_controls):
            _fail(
                "E-SCHEMA-001", "/negative_controls",
                "zero-gain non-discriminating feasible designs", self.negative_controls,
            )
        if any(design_id not in evaluated_ids for design_id in self.pareto_frontier):
            _fail("E-SCHEMA-001", "/pareto_frontier", "evaluated design IDs", self.pareto_frontier)
        if not set(self.mechanism_ids) <= set(self.mechanism_weights):
            _fail("E-SCHEMA-001", "/mechanism_weights", "a weight per mechanism", ())
        if self.best_design is not None:
            if not self.best_design.is_discriminative:
                _fail("E-SCHEMA-001", "/best_design", "a discriminative design", self.best_design.status)
            if self.best_design.design.design_id not in evaluated_ids:
                _fail(
                    "E-SCHEMA-001", "/best_design", "an evaluated design",
                    self.best_design.design.design_id,
                )

    @property
    def n_candidates(self) -> int:
        return len(self.scores)

    @property
    def n_feasible(self) -> int:
        return sum(1 for score in self.scores if score.feasible)

    @property
    def n_discriminative(self) -> int:
        return sum(1 for score in self.scores if score.is_discriminative)

    @property
    def n_nondiscriminating(self) -> int:
        return sum(1 for score in self.scores if score.nondiscriminating)

    @property
    def n_infeasible(self) -> int:
        return len(self.infeasible)

    @property
    def n_rejected(self) -> int:
        return len(self.rejected)

    @property
    def upper_bound_nats(self) -> float:
        return _entropy_upper_bound(self.mechanism_weights)

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def ranked_ids(self) -> tuple[str, ...]:
        """Design IDs in ranked order."""

        return tuple(score.design.design_id for score in self.ranked)

    def negative_control_ids(self) -> tuple[str, ...]:
        return tuple(score.design.design_id for score in self.negative_controls)

    def infeasible_ids(self) -> tuple[str, ...]:
        return tuple(score.design.design_id for score in self.infeasible)

    def rejected_ids(self) -> tuple[str, ...]:
        return tuple(rejection.design.design_id for rejection in self.rejected)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "schema": DESIGN_SCHEMA,
            "surrogate": SURROGATE_ID,
            "design_space": dict(self.design_space),
            "prior_config": dict(self.prior_config),
            "surrogate_config": dict(self.surrogate),
            "config": self.config.to_dict(),
            "mechanism_ids": list(self.mechanism_ids),
            "mechanism_weights": dict(self.mechanism_weights),
            "mechanism_digests": dict(self.mechanism_digests),
            "upper_bound_nats": float(self.upper_bound_nats),
            "scores": [score.to_dict() for score in self.scores],
            "ranked": [score.design.design_id for score in self.ranked],
            "infeasible": [score.design.design_id for score in self.infeasible],
            "negative_controls": [score.design.design_id for score in self.negative_controls],
            "rejected": [rejection.to_dict() for rejection in self.rejected],
            "tie_groups": [list(group) for group in self.tie_groups],
            "pareto_frontier": list(self.pareto_frontier),
            "best_design": None if self.best_design is None else self.best_design.design.design_id,
            "status": DesignStatus(self.status).value,
            "test_status": DesignStatus(self.status).test_status.value,
            "assumptions": dict(self.assumptions),
            "sensitivity": dict(self.sensitivity),
            "ranking_stability": dict(self.ranking_stability),
            "flags": dict(self.flags),
            "disabled_claims": list(self.disabled_claims),
            "counts": {
                "candidates": self.n_candidates,
                "feasible": self.n_feasible,
                "discriminative": self.n_discriminative,
                "nondiscriminating": self.n_nondiscriminating,
                "infeasible": self.n_infeasible,
                "rejected": self.n_rejected,
                "tie_groups": len(self.tie_groups),
                "pareto_frontier": len(self.pareto_frontier),
            },
        }
        return _plain_data(payload)


def _plain_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _report_flags(posterior_source: str) -> dict[str, bool]:
    if posterior_source not in POSTERIOR_SOURCES:
        _fail(
            "E-REF-001", "/posterior_source",
            f"one of the declared posterior sources {sorted(POSTERIOR_SOURCES)}",
            posterior_source,
        )
    return {
        "synthetic_surrogate": True,
        "declared_synthetic_priors": posterior_source == "declared_synthetic_prior",
        "fitted_posterior_used": posterior_source == "fitted_posterior_adapter",
        "real_experiment_executed": False,
        "real_measured_data_used": False,
        "real_data_admission_evaluated": False,
        "network_used": False,
        "device_connected": False,
        "execution_interface_available": False,
        "procurement_interface_available": False,
        "mechanism_claim": False,
    }


def _report_assumptions(
    *,
    config: DesignSearchConfig,
    prior_payload: Mapping[str, Any],
    surrogate: JSurrogateConfig,
    models: Sequence[Any],
    weights: Mapping[str, float],
    posterior_source: str,
    rejected: Sequence[JDesignRejection],
) -> dict[str, Any]:
    upper_bound = _entropy_upper_bound(weights)
    return {
        "scope": "stage_j_simulation_only_active_design",
        "design_authority": "docs/design/stage-j-real-data-recovery.md §5",
        "target": "u* = argmax_{u in U, cost(u) <= B} I(M; Y | u, D), EIG in nats",
        "eig_definition": (
            "I(M;Y|u,D) = sum_m w_m E_{Y~p_m}[log p_m(Y|u,D) - log p(Y|u,D)]; "
            "p(y|u,D) = sum_m w_m integral p(y|m,theta,u) p(theta|m,D) dtheta"
        ),
        "estimator": config.estimator,
        "estimator_reuse": (
            "cytoweave.stage_i_design.estimate_expected_information_gain and "
            "search_designs (nested posterior-predictive Monte Carlo)"
        ),
        "estimator_settings": {
            "seed": int(config.seed),
            "outer_samples": int(config.outer_samples),
            "inner_samples_per_mechanism": int(config.inner_samples_per_mechanism),
            "bootstrap_resamples": int(config.bootstrap_resamples),
            "confidence_level": float(config.confidence_level),
            "convergence_stderr_nats": float(config.convergence_stderr_nats),
            "zero_gain_threshold_nats": float(config.zero_gain_threshold_nats),
            "tie_threshold_nats": float(config.tie_threshold_nats),
        },
        "posterior_source": posterior_source,
        "prior": dict(prior_payload),
        "surrogate": surrogate.to_dict(),
        "mechanism_ids": [model.mechanism_id for model in models],
        "mechanism_weights": dict(weights),
        "eig_upper_bound_nats": float(upper_bound),
        "cost_model": dict(COST_MODEL),
        "cost_budget": float(config.cost_budget),
        "cost_filter": "designs with abstract cost > budget are reported NOT_TESTABLE",
        "design_space": design_space_payload(),
        "rejection_policy": (
            "designs outside the declared arms/grids/panels/replicate counts or without "
            "their matched control are reported with reasons and never scored (§5)"
        ),
        "rejected_design_ids": [rejection.design.design_id for rejection in rejected],
        "pareto_rule": "non-dominated on (max EIG, min abstract cost) among feasible designs",
        "tie_rule": (
            "feasible designs whose EIG differs by less than the tie threshold are grouped "
            "and ordered by abstract cost, then design ID"
        ),
        "negative_control_rule": (
            "identical/near-identical predictive mechanisms and non-discriminating design "
            "schedules are required to return ~0 EIG (NOT_DISCRIMINATING / NOT_TESTABLE)"
        ),
        "seed_policy": (
            "numpy PCG64; per-design SeedSequence([root_seed, *four_words_of_design_digest]); "
            "spawned outer/inner/bootstrap streams (Stage I-5 policy)"
        ),
        "bias_check": (
            "the tractable Gaussian-location reference qualifies the estimator; independent-seed "
            "ranking stability is reported; DesignSearchConfig.doubling_check probes the "
            "outer/inner sample-count sensitivity"
        ),
        "limitations": [
            "the posterior-predictive distribution is a declared synthetic surrogate, not a fitted Stage J posterior",
            "the forward surrogate is a zero-order-hold exponential cascade, not the DOP853 Stage J forward map",
            "detection-limit censoring and saturation are not simulated in this planning surrogate",
            "inhibition efficacy is treated as an uncertain declared design quantity with nominal retained efficacies from stage_j_model",
            "EIG is a planning quantity: it is not a mechanism claim, an admission result or permission to run an experiment",
            "model weights are the frozen declared weights (uniform by default), not data-updated posteriors",
        ],
        "fitted_posterior_used": posterior_source == "fitted_posterior_adapter",
        "real_experiment_executed": False,
        "real_measured_data_used": False,
        "real_data_admission_evaluated": False,
        "network_used": False,
        "device_connected": False,
        "disabled_claims": list(DISABLED_CLAIMS),
    }


def _empty_sensitivity() -> dict[str, Any]:
    return {
        "enabled": False,
        "note": "sensitivity ledger not requested for this report",
    }


def _empty_stability() -> dict[str, Any]:
    return {
        "enabled": False,
        "note": "ranking-stability ledger not requested for this report",
    }


def run_synthetic_design_report(
    candidates: Sequence[DesignCandidate] | None = None,
    config: DesignSearchConfig | None = None,
    prior_config: JPriorConfig | None = None,
    surrogate: JSurrogateConfig | None = None,
    *,
    include_sensitivity: bool = True,
    include_stability: bool = True,
    sensitivity_design_ids: Sequence[str] | None = None,
    posterior_source: str = "declared_synthetic_prior",
    priors: Mapping[str, ParameterPrior] | None = None,
) -> JDesignReport:
    """Run the simulation-only Stage J active-design report (§5).

    The function builds (or accepts) the frozen candidate adapters, filters the
    candidate designs by the declared authorization rules, ranks the authorized
    designs with the reused Stage I nested Monte Carlo estimator, computes the
    EIG-vs-cost Pareto frontier, the negative controls, the declared sensitivity
    ledger and the independent-seed ranking stability, and packages the result
    as a :class:`JDesignReport`.  Nothing is executed, fetched or scheduled.
    """

    if posterior_source not in POSTERIOR_SOURCES:
        _fail(
            "E-REF-001", "/posterior_source",
            f"one of the declared posterior sources {sorted(POSTERIOR_SOURCES)}",
            posterior_source,
        )
    search_config = _validate_search_config(
        config if config is not None else default_search_config()
    )
    prior = prior_config if prior_config is not None else JPriorConfig()
    if not isinstance(prior, JPriorConfig):
        _fail("E-SCHEMA-001", "/prior_config", "a JPriorConfig", type(prior).__name__)
    forward = surrogate if surrogate is not None else JSurrogateConfig()
    if not isinstance(forward, JSurrogateConfig):
        _fail("E-SCHEMA-001", "/surrogate", "a JSurrogateConfig", type(forward).__name__)
    candidate_tuple = tuple(
        curated_design_grid() if candidates is None else candidates
    )
    if not candidate_tuple:
        _fail("E-SCHEMA-001", "/candidates", "at least one candidate design", candidate_tuple)
    if len(candidate_tuple) > MAX_DESIGN_CANDIDATES:
        _fail(
            "E-CAP-001", "/candidates",
            f"at most {MAX_DESIGN_CANDIDATES} candidate designs", len(candidate_tuple),
        )
    identifiers = [design.design_id for design in candidate_tuple]
    if len(set(identifiers)) != len(identifiers):
        _fail("E-SCHEMA-001", "/candidates", "unique design IDs", identifiers)

    if posterior_source == "fitted_posterior_adapter" and priors is None:
        _fail(
            "E-REF-001", "/priors",
            "the candidate parameter priors of the fitted posterior adapter", None,
            remedy="pass priors={mechanism_id: ParameterPrior} when posterior_source='fitted_posterior_adapter'",
        )
    if posterior_source == "declared_synthetic_prior" and priors is not None:
        _fail(
            "E-REF-001", "/priors",
            "no injected priors for the declared synthetic prior source", tuple(priors),
            remedy="set posterior_source='fitted_posterior_adapter' when injecting priors",
        )
    models = j_mechanism_models(prior_config=prior, surrogate=forward, priors=priors)
    if priors is None:
        prior_payload: Mapping[str, Any] = prior.to_dict()
    else:
        prior_payload = {
            "source": "fitted_posterior_adapter",
            "candidate_priors": {
                mechanism_id: candidate_prior.to_dict()
                for mechanism_id, candidate_prior in priors.items()
            },
            "declared_prior_config": prior.to_dict(),
            "note": (
                "externally supplied candidate priors; this module did not fit them, does "
                "not update them and still evaluates only the declared synthetic surrogate"
            ),
        }
    authorized: list[DesignCandidate] = []
    rejected: list[JDesignRejection] = []
    for design in candidate_tuple:
        reasons = authorize_design(design)
        if reasons:
            rejected.append(JDesignRejection(design=design, reasons=reasons))
        else:
            authorized.append(design)
    if not authorized:
        _fail(
            "E-SCHEMA-001", "/candidates",
            "at least one authorized design", len(authorized),
            remedy="add a declared arm/grid/panel/replicate design with its matched control",
        )
    base: DesignReport = search_designs(models, tuple(authorized), search_config)
    weights = _mechanism_weight_mapping(models, search_config)
    best_design = base.best_design
    pareto = _pareto_frontier(base.scores)
    if not include_sensitivity:
        sensitivity = _empty_sensitivity()
    elif posterior_source == "fitted_posterior_adapter":
        sensitivity = {
            "enabled": False,
            "note": (
                "the declared prior-width sensitivity ledger is defined only for the "
                "declared synthetic priors; an external fitted posterior is not rescaled here"
            ),
        }
    else:
        sensitivity = _sensitivity_ledger(
            prior_config=prior,
            surrogate=forward,
            candidates=tuple(authorized),
            config=search_config,
            design_ids=sensitivity_design_ids,
        )
    stability = (
        _ranking_stability(models, tuple(authorized), search_config, base)
        if include_stability else _empty_stability()
    )
    assumptions = _report_assumptions(
        config=search_config,
        prior_payload=prior_payload,
        surrogate=forward,
        models=models,
        weights=weights,
        posterior_source=posterior_source,
        rejected=tuple(rejected),
    )
    flags = _report_flags(posterior_source)
    return JDesignReport(
        design_space=design_space_payload(),
        prior_config=prior_payload,
        surrogate=forward.to_dict(),
        config=search_config,
        mechanism_ids=tuple(model.mechanism_id for model in models),
        mechanism_weights=weights,
        mechanism_digests={
            model.mechanism_id: model.model_digest() for model in models
        },
        scores=base.scores,
        ranked=base.ranked,
        infeasible=base.infeasible,
        negative_controls=base.negative_controls,
        rejected=tuple(rejected),
        tie_groups=base.tie_groups,
        pareto_frontier=pareto,
        best_design=best_design,
        status=base.status,
        assumptions=assumptions,
        sensitivity=sensitivity,
        ranking_stability=stability,
        flags=flags,
        disabled_claims=DISABLED_CLAIMS,
    )


def evaluate_j_design(
    design: DesignCandidate,
    config: DesignSearchConfig | None = None,
    *,
    prior_config: JPriorConfig | None = None,
    surrogate: JSurrogateConfig | None = None,
) -> DesignScore:
    """Estimate the EIG of one authorized Stage J design (simulation only)."""

    if not isinstance(design, DesignCandidate):
        _fail("E-SCHEMA-001", "/design", "a DesignCandidate", type(design).__name__)
    reasons = authorize_design(design)
    if reasons:
        raise ValueError(
            "design is not authorized for the Stage J design ranking: " + "; ".join(reasons)
        )
    search_config = _validate_search_config(
        config if config is not None else default_search_config()
    )
    models = j_mechanism_models(prior_config=prior_config, surrogate=surrogate)
    return estimate_expected_information_gain(models, design, search_config)


__all__ = [
    "COST_MODEL",
    "COST_PER_READOUT",
    "COST_PER_SAMPLE",
    "COST_SCHEMA",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_CONFIDENCE_LEVEL",
    "DEFAULT_CONVERGENCE_STDERR_NATS",
    "DEFAULT_COST_BUDGET",
    "DEFAULT_INNER_SAMPLES_PER_MECHANISM",
    "DEFAULT_OUTER_SAMPLES",
    "DEFAULT_RATE_RELATIVE_UNCERTAINTY",
    "DEFAULT_SEED",
    "DEFAULT_SURROGATE_STEP_S",
    "DEFAULT_TIE_NATS",
    "DEFAULT_ZERO_GAIN_NATS",
    "DESIGN_ARMS",
    "DESIGN_GRIDS",
    "DESIGN_GRID_IDS",
    "DESIGN_PANELS",
    "DESIGN_PANEL_IDS",
    "DESIGN_REPLICATES",
    "DESIGN_SCHEMA",
    "DISABLED_CLAIMS",
    "INSTRUMENT_HOUR_COST",
    "JCostBreakdown",
    "JDesignRejection",
    "JDesignReport",
    "JPriorConfig",
    "JSurrogateConfig",
    "MAX_DESIGN_CANDIDATES",
    "PLEX_CALIBRATION_COST",
    "POSTERIOR_SOURCES",
    "RANKING_STABILITY_TOP_K",
    "REPORT_FLAG_KEYS",
    "SENSITIVITY_DESIGN_IDS",
    "SENSITIVITY_INNER_SAMPLES",
    "SENSITIVITY_OUTER_SAMPLES",
    "SENSITIVITY_PRIOR_SCALES",
    "SURROGATE_ID",
    "authorize_design",
    "curated_design_grid",
    "default_search_config",
    "design_space_payload",
    "evaluate_j_design",
    "j_design",
    "j_design_cost",
    "j_design_grid",
    "j_mechanism_models",
    "run_synthetic_design_report",
    "smoke_search_config",
    "tractable_reference_design",
    "tractable_reference_information_gain",
    "tractable_reference_models",
]
