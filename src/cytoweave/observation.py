"""Observation-only kernels, sampling, conditional likelihoods and data binding.

No function in this module advances a simulation or changes reaction channels.
Binomial thinning is deliberately restricted to non-negative integer latent
states.  Arrays use explicit, ordered axes and a separate boolean missing mask;
zero and NaN are never interpreted as missingness markers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import hashlib
import math
import numbers
from typing import Any, NoReturn

import numpy as np
from scipy.special import gammaln, log_ndtr

from ._numeric import float_or_none, readonly_array, representable_scalar_or_array, representable_float
from .errors import ContractError, FrozenMap, contract_error, freeze_value
from .specs import (
    ModelSpec,
    ObservationKernel,
    ObservationSpec,
    ProblemSpec,
    canonical_json,
    stable_digest,
    validate_model,
)
from .units import UnitParseError, compatible, parse_unit


_INTENSITY_OPERATOR = "lognormal_intensity_response"
_CENSORING_REASON = "below_detection_limit"
_INTENSITY_FAMILY = "lognormal"
_REAL_DOMAINS = frozenset({"nonnegativereal", "positivereal", "real", "r>=0", "r0", "r0+"})
_INTEGER_DOMAINS = frozenset(
    {
        "nonnegativeinteger",
        "nonnegativeint",
        "moleculecount",
        "z>=0",
        "z0",
        "z0+",
    }
)
_MISSING = object()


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


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _normalized_equal(left: Any, right: Any) -> bool:
    try:
        return canonical_json(_plain(left)) == canonical_json(_plain(right))
    except ContractError:
        return _plain(left) == _plain(right)


def _kernel_digest(kernel: ObservationKernel) -> str:
    return stable_digest(kernel)


def _kernel_summary(kernel: ObservationKernel) -> FrozenMap:
    return FrozenMap(
        {
            "observation_id": kernel.id,
            "kernel_digest": _kernel_digest(kernel),
            "operator": _plain(kernel.operator_ref),
            "likelihood": _plain(kernel.likelihood_ref),
        }
    )


@dataclass(frozen=True)
class ObservationSample:
    """Read-only observed counts and complete replay/alignment metadata."""

    observation_id: str
    values: np.ndarray
    axes: tuple[str, ...]
    unit: str
    missing_mask: np.ndarray
    coordinates: Mapping[str, Any]
    state_refs: tuple[str, ...]
    simulation_summary: Mapping[str, Any]
    kernel_summary: Mapping[str, Any]
    rng_record: Mapping[str, Any]
    observation_context: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", readonly_array(self.values, np.int64))
        object.__setattr__(self, "missing_mask", readonly_array(self.missing_mask, bool))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        for name in (
            "coordinates",
            "simulation_summary",
            "kernel_summary",
            "rng_record",
            "observation_context",
        ):
            object.__setattr__(self, name, FrozenMap(_plain(getattr(self, name))))
        if self.values.shape != self.missing_mask.shape:
            _fail("E-OBS-001", "/missing_mask", "mask shape equal to values shape", self.missing_mask.shape)
        if len(self.axes) != self.values.ndim:
            _fail("E-OBS-001", "/axes", "one ordered axis per array dimension", self.axes)

    @property
    def mask(self) -> np.ndarray:
        """Alias for the missing-value mask; True means excluded/missing."""

        return self.missing_mask

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


@dataclass(frozen=True)
class LogProb:
    """Conditional count log probabilities for independent observation groups."""

    contribution_id: str
    observation_id: str
    group_indices: tuple[Any, ...]
    values: np.ndarray
    n_valid: int
    total: float
    axes: tuple[str, ...]
    unit: str
    missing_mask: np.ndarray
    simulation_summary: Mapping[str, Any]
    kernel_summary: Mapping[str, Any]
    evidence: Mapping[str, Any] = FrozenMap()

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", readonly_array(self.values, float))
        object.__setattr__(self, "missing_mask", readonly_array(self.missing_mask, bool))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "group_indices", tuple(freeze_value(self.group_indices)))
        object.__setattr__(self, "simulation_summary", FrozenMap(_plain(self.simulation_summary)))
        object.__setattr__(self, "kernel_summary", FrozenMap(_plain(self.kernel_summary)))
        object.__setattr__(self, "evidence", FrozenMap(_plain(self.evidence)))
        if len(self.values) != self.n_valid or len(self.group_indices) != self.n_valid:
            _fail("E-OBS-001", "/values", "one value and group index per valid sample", self.values.shape)
        if np.any(np.isnan(self.values)) or np.any(np.isposinf(self.values)) or math.isnan(self.total) or math.isinf(self.total) and self.total > 0:
            _fail("E-NUM-001", "/values", "finite log probabilities or mathematical -inf", self.total)

    @property
    def per_group(self) -> np.ndarray:
        return self.values

    @property
    def effective_sample_count(self) -> int:
        return self.n_valid

    @staticmethod
    def _tagged(value: float) -> float | Mapping[str, str]:
        if math.isinf(value) and value < 0:
            return {"tag": "neg_infinity"}
        if not math.isfinite(value):
            _fail("E-NUM-001", "/total", "finite value or mathematical -inf", value)
        return float(value)

    @property
    def serialized_total(self) -> float | Mapping[str, str]:
        return self._tagged(float(self.total))

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe data, tagging rather than serializing -Infinity."""

        return {
            "contribution_id": self.contribution_id,
            "observation_id": self.observation_id,
            "group_indices": _plain(self.group_indices),
            "values": [self._tagged(float(item)) for item in self.values],
            "n_valid": self.n_valid,
            "total": self.serialized_total,
            "axes": list(self.axes),
            "unit": self.unit,
            "missing_mask": self.missing_mask.tolist(),
            "simulation_summary": _plain(self.simulation_summary),
            "kernel_summary": _plain(self.kernel_summary),
            "evidence": _plain(self.evidence),
            "likelihood": self.contribution_id.rsplit(":", 1)[-1],
        }


@dataclass(frozen=True)
class DataBinding:
    """A validated data attachment which leaves both input specifications intact."""

    problem: ProblemSpec
    observation_spec: ObservationSpec
    kernel: ObservationKernel
    model_digest: str
    dataset_ref: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_ref", FrozenMap(_plain(self.dataset_ref)))

    @property
    def problem_digest(self) -> str:
        return self.problem.problem_digest

    @property
    def observation_id(self) -> str:
        return self.observation_spec.observation_id

    @property
    def observation_spec_digest(self) -> str:
        return stable_digest(self.observation_spec)


def _is_binomial(kernel: ObservationKernel) -> bool:
    operator = kernel.operator_ref
    likelihood = kernel.likelihood_ref
    operator_name = operator.get("operator", operator.get("type")) if isinstance(operator, Mapping) else None
    family = likelihood.get("family") if isinstance(likelihood, Mapping) else None
    return operator_name == "binomial_thinning" or family == "binomial" and operator_name == "binomial_thinning"


def _count_family(kernel: ObservationKernel) -> str:
    if not isinstance(kernel, ObservationKernel):
        _fail("E-SCHEMA-001", "/kernel", "ObservationKernel", type(kernel).__name__)
    if _is_binomial(kernel):
        return "binomial"
    operator = kernel.operator_ref if isinstance(kernel.operator_ref, Mapping) else {}
    likelihood = kernel.likelihood_ref if isinstance(kernel.likelihood_ref, Mapping) else {}
    operator_name = operator.get("operator", operator.get("type"))
    family = likelihood.get("family")
    if operator_name == "poisson_mean" and family == "poisson":
        return "poisson"
    if operator_name == "negative_binomial_mean" and family == "negative_binomial":
        return "negative_binomial"
    _fail(
        "E-CAP-001", "/kernel/operator_ref",
        "registered binomial_thinning, poisson_mean, or negative_binomial_mean",
        kernel.operator_ref,
        remedy="Other observation operators require their own explicitly registered implementation.",
    )


def _require_count_kernel(kernel: ObservationKernel) -> str:
    return _count_family(kernel)


def _is_intensity(kernel: ObservationKernel) -> bool:
    operator = kernel.operator_ref
    likelihood = kernel.likelihood_ref
    operator_name = operator.get("operator", operator.get("type")) if isinstance(operator, Mapping) else None
    family = likelihood.get("family") if isinstance(likelihood, Mapping) else None
    return operator_name == _INTENSITY_OPERATOR and family == _INTENSITY_FAMILY


def _intensity_family(kernel: ObservationKernel) -> str:
    if not isinstance(kernel, ObservationKernel):
        _fail("E-SCHEMA-001", "/kernel", "ObservationKernel", type(kernel).__name__, stage="model")
    if not _is_intensity(kernel):
        _fail(
            "E-CAP-001", "/kernel/operator_ref",
            "a registered lognormal_intensity_response kernel",
            kernel.operator_ref, stage="model",
            remedy="Other continuous observation operators require their own registered implementation.",
        )
    return _INTENSITY_FAMILY


def _registered_family(kernel: ObservationKernel) -> str:
    if isinstance(kernel, ObservationKernel) and _is_intensity(kernel):
        return _INTENSITY_FAMILY
    return _count_family(kernel)


def _domain_is_real(domain: Any) -> bool:
    if not isinstance(domain, str):
        return False
    compact = domain.strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    return compact in _REAL_DOMAINS


def _normalize_positive(value: Any, path: str) -> float | FrozenMap:
    """Accept a finite positive number or an explicit parameter reference."""

    if isinstance(value, Mapping):
        if set(value) != {"parameter_ref"} or not isinstance(value["parameter_ref"], str) or not value["parameter_ref"]:
            _fail("E-REF-001", path, "a positive number or {parameter_ref: name}", value, stage="model")
        return FrozenMap(value)
    if isinstance(value, np.generic):
        value = value.item()
    number = representable_float(value)
    if number is None:
        _fail("E-NUM-001", path, "a finite positive number or parameter reference", value, stage="model")
    if number <= 0.0:
        _fail("E-NUM-001", path, "a strictly positive number", number, stage="model")
    return number


def _domain_is_count(domain: Any) -> bool:
    if not isinstance(domain, str):
        return False
    compact = domain.strip().lower().replace(" ", "").replace("_", "")
    compact = compact.replace("{", "").replace("}", "").replace("\\", "")
    return compact in _INTEGER_DOMAINS


def _validate_kernel_domains(kernel: ObservationKernel, model: ModelSpec) -> None:
    variables = {item.id: item for item in model.variables}
    requirements = kernel.design_requirements
    declared_domains = requirements.get("state_domains", {}) if isinstance(requirements, Mapping) else {}
    for ref in kernel.state_refs:
        variable = variables.get(ref)
        if variable is None:
            _fail("E-REF-001", "/kernel/state_refs", "declared model variable", ref, stage="model")
        if not _is_binomial(kernel):
            continue
        domain = declared_domains.get(ref, variable.domain)
        if not _domain_is_count(domain):
            _fail(
                "E-OBS-001",
                "/kernel/state_refs",
                "non-negative integer latent states for binomial thinning",
                {"state_ref": ref, "domain": domain},
                stage="model",
                remedy="Declare an explicit state-to-count observation mapping before thinning a continuous state.",
            )


def _normalize_q(q: Any) -> float | FrozenMap:
    if isinstance(q, str):
        if not q:
            _fail("E-REF-001", "/q", "a non-empty declared parameter reference", q, stage="model")
        return FrozenMap({"parameter_ref": q})
    if isinstance(q, Mapping):
        if set(q) != {"parameter_ref"} or not isinstance(q["parameter_ref"], str) or not q["parameter_ref"]:
            _fail("E-REF-001", "/q", "a numeric probability or {parameter_ref: name}", q, stage="model")
        return FrozenMap(q)
    if isinstance(q, np.generic):
        q = q.item()
    value = representable_float(q)
    if value is None:
        _fail("E-OBS-002", "/q", "a finite real probability or parameter reference", q, stage="model")
    if not 0.0 < value <= 1.0:
        _fail("E-OBS-002", "/q", "0 < q <= 1", value, stage="model")
    return value


def binomial_thinning_kernel(
    id: str,
    state_refs: Sequence[str],
    q: Any,
    *,
    observed_axes: Sequence[str] = (),
    observed_unit: str = "molecule",
    state_domains: Mapping[str, str] | None = None,
    design_requirements: Mapping[str, Any] | None = None,
) -> ObservationKernel:
    """Construct the pure-data kernel ``Y|X ~ Binomial(X,q)`` elementwise.

    A string ``q`` or ``{"parameter_ref": "..."}`` is an explicit parameter
    reference, resolved from ``observation_context['parameters']`` at runtime.
    ``state_domains`` permits early rejection of continuous declarations; model
    binding and runtime sampling independently repeat the domain/count checks.
    """

    if not isinstance(id, str) or not id:
        _fail("E-SCHEMA-001", "/id", "a non-empty observation ID", id, stage="model")
    if isinstance(state_refs, (str, bytes)) or not isinstance(state_refs, Sequence) or not state_refs:
        _fail("E-SCHEMA-001", "/state_refs", "a non-empty ordered sequence of state IDs", state_refs, stage="model")
    refs = tuple(state_refs)
    if any(not isinstance(ref, str) or not ref for ref in refs) or len(set(refs)) != len(refs):
        _fail("E-SCHEMA-001", "/state_refs", "unique non-empty state IDs", refs, stage="model")
    axes = tuple(observed_axes)
    if any(not isinstance(axis, str) or not axis for axis in axes) or len(set(axes)) != len(axes):
        _fail("E-SCHEMA-001", "/observed_axes", "unique ordered axis names", axes, stage="model")
    try:
        if not compatible(observed_unit, "molecule"):
            _fail("E-UNIT-001", "/observed_unit", "a molecule/count unit", observed_unit, stage="model")
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/observed_unit", "a recognised molecule/count unit", observed_unit, stage="model", remedy=str(exc))

    domains = dict(state_domains or {})
    if set(domains) - set(refs):
        _fail("E-REF-001", "/state_domains", "domains only for declared state_refs", domains, stage="model")
    for ref, domain in domains.items():
        if not _domain_is_count(domain):
            _fail(
                "E-OBS-001",
                f"/state_domains/{ref}",
                "nonnegative_integer; continuous states need an explicit prior mapping",
                domain,
                stage="model",
            )
    probability = _normalize_q(q)
    requirements = dict(_plain(design_requirements or {}))
    requirements.update(
        {
            "latent_state_support": "nonnegative_integer",
            "state_domains": domains,
            "condition": "Y|X ~ Binomial(X,q), independently per molecule and state element",
            "continuous_state_policy": "require_explicit_mapping",
        }
    )
    return ObservationKernel(
        id=id,
        state_refs=refs,
        observed_axes=axes,
        observed_unit=observed_unit,
        support="nonnegative_integer",
        operator_ref={"operator": "binomial_thinning", "version": "1.0", "q": probability},
        likelihood_ref={
            "family": "binomial",
            "support": "nonnegative_integer",
            "form": "conditional",
            "independent_groups": "state_element",
        },
        design_requirements=requirements,
    )


def lognormal_intensity_kernel(
    id: str,
    state_refs: Sequence[str],
    response_scale: Any,
    sigma: Any,
    *,
    observed_axes: Sequence[str] = (),
    observed_unit: str = "1",
    response_unit: str = "1",
    detection_limit: float | None = None,
    state_domains: Mapping[str, str] | None = None,
    design_requirements: Mapping[str, Any] | None = None,
) -> ObservationKernel:
    """Construct the continuous kernel ``I = response_scale * C * exp(eps)``.

    ``eps ~ Normal(0, sigma^2)`` is declared measurement noise on the log scale,
    ``response_scale`` is a declared instrument response factor and
    ``detection_limit`` optionally declares left censoring below an intensity
    threshold.  None of these is identified from the same intensity data: the
    response factor and the latent level only enter through their product.
    """

    if not isinstance(id, str) or not id:
        _fail("E-SCHEMA-001", "/id", "a non-empty observation ID", id, stage="model")
    if isinstance(state_refs, (str, bytes)) or not isinstance(state_refs, Sequence) or not state_refs:
        _fail("E-SCHEMA-001", "/state_refs", "a non-empty ordered sequence of state IDs", state_refs, stage="model")
    refs = tuple(state_refs)
    if any(not isinstance(ref, str) or not ref for ref in refs) or len(set(refs)) != len(refs):
        _fail("E-SCHEMA-001", "/state_refs", "unique non-empty state IDs", refs, stage="model")
    axes = tuple(observed_axes)
    if any(not isinstance(axis, str) or not axis for axis in axes) or len(set(axes)) != len(axes):
        _fail("E-SCHEMA-001", "/observed_axes", "unique ordered axis names", axes, stage="model")
    for name, unit in (("observed_unit", observed_unit), ("response_unit", response_unit)):
        try:
            parse_unit(unit)
        except (UnitParseError, TypeError, ValueError) as exc:
            _fail("E-UNIT-001", f"/{name}", "a recognised explicit unit", unit, stage="model", remedy=str(exc))

    scale = _normalize_positive(response_scale, "/response_scale")
    noise = _normalize_positive(sigma, "/sigma")
    limit = None
    if detection_limit is not None:
        limit = _normalize_positive(detection_limit, "/detection_limit")
        if isinstance(limit, Mapping):
            _fail("E-REF-001", "/detection_limit", "a fixed positive intensity threshold", detection_limit, stage="model")

    domains = dict(state_domains or {})
    if set(domains) - set(refs):
        _fail("E-REF-001", "/state_domains", "domains only for declared state_refs", domains, stage="model")
    for ref, domain in domains.items():
        if not (_domain_is_real(domain) or _domain_is_count(domain)):
            _fail(
                "E-OBS-001", f"/state_domains/{ref}",
                "a non-negative real or non-negative integer latent support", domain, stage="model",
            )

    requirements = dict(_plain(design_requirements or {}))
    requirements.update(
        {
            "latent_state_support": "nonnegative_real",
            "state_domains": domains,
            "condition": "I = response_scale * C * exp(eps), eps ~ Normal(0, sigma^2) per state element",
            "response_policy": "declared instrument response; not identified from the same intensities",
            "censoring_policy": "left_censored_below_detection_limit" if limit is not None else "none",
        }
    )
    return ObservationKernel(
        id=id,
        state_refs=refs,
        observed_axes=axes,
        observed_unit=observed_unit,
        support="positive_real",
        operator_ref={
            "operator": _INTENSITY_OPERATOR,
            "version": "1.0",
            "response_scale": scale,
            "sigma": noise,
            "detection_limit": limit,
            "response_unit": response_unit,
        },
        likelihood_ref={
            "family": _INTENSITY_FAMILY,
            "support": "positive_real",
            "form": "conditional",
            "independent_groups": "state_element",
            "sigma": noise,
        },
        design_requirements=requirements,
    )


def _mean_count_kernel(
    id: str,
    state_refs: Sequence[str],
    observed_axes: Sequence[str],
    observed_unit: str,
    scale: Any,
    dispersion: Any,
    family: str,
) -> ObservationKernel:
    if not isinstance(id, str) or not id:
        _fail("E-SCHEMA-001", "/id", "a non-empty observation ID", id, stage="model")
    if isinstance(state_refs, (str, bytes)) or not isinstance(state_refs, Sequence) or not state_refs:
        _fail("E-SCHEMA-001", "/state_refs", "a non-empty ordered sequence of state IDs", state_refs, stage="model")
    refs = tuple(state_refs)
    if any(not isinstance(ref, str) or not ref for ref in refs) or len(set(refs)) != len(refs):
        _fail("E-SCHEMA-001", "/state_refs", "unique non-empty state IDs", refs, stage="model")
    axes = tuple(observed_axes)
    if any(not isinstance(axis, str) or not axis for axis in axes) or len(set(axes)) != len(axes):
        _fail("E-SCHEMA-001", "/observed_axes", "unique non-empty axis names", axes, stage="model")
    try:
        if not compatible(observed_unit, "molecule"):
            _fail("E-UNIT-001", "/observed_unit", "a molecule/count unit", observed_unit, stage="model")
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/observed_unit", "a recognised molecule/count unit", observed_unit, stage="model", remedy=str(exc))
    try:
        mean_scale = _positive_scale(scale, "/scale")
        dispersion_value = None if dispersion is None else _positive_scale(dispersion, "/dispersion")
    except (TypeError, ValueError) as exc:
        _fail("E-OBS-002", "/mean_mapping", "positive finite scale and dispersion", {"scale": scale, "dispersion": dispersion}, stage="model", remedy=str(exc))
    operator = "poisson_mean" if family == "poisson" else "negative_binomial_mean"
    requirements = {
        "latent_state_support": "nonnegative_real_or_integer",
        "mean_mapping": "mu = scale * state, independently per state element",
        "scale": mean_scale,
        "semantics": "conditional count observation of a supplied latent mean; not an exact CME marginal likelihood",
    }
    if dispersion_value is not None:
        requirements["dispersion"] = dispersion_value
        requirements["variance"] = "mu + dispersion * mu**2"
    return ObservationKernel(
        id=id,
        state_refs=refs,
        observed_axes=axes,
        observed_unit=observed_unit,
        support="nonnegative_integer",
        operator_ref={"operator": operator, "version": "1.0", "scale": mean_scale},
        likelihood_ref={
            "family": family,
            "support": "nonnegative_integer",
            "form": "conditional",
            "independent_groups": "state_element",
            **({} if dispersion_value is None else {"dispersion": dispersion_value}),
        },
        design_requirements=requirements,
    )


def _positive_scale(value: Any, path: str) -> float:
    number = representable_float(value)
    if number is None or number <= 0:
        raise ValueError(f"{path} must be finite and positive")
    return number


def poisson_count_kernel(
    id: str,
    state_refs: Sequence[str],
    *,
    scale: Any = 1.0,
    observed_axes: Sequence[str] = (),
    observed_unit: str = "molecule",
) -> ObservationKernel:
    """Declare ``Y|mu ~ Poisson(mu)`` with ``mu=scale*state``.

    This is an observation-layer conditional model, not the exact marginal CME
    distribution and not a licence to thin a continuous physical molecule count.
    """

    return _mean_count_kernel(id, state_refs, observed_axes, observed_unit, scale, None, "poisson")


def negative_binomial_count_kernel(
    id: str,
    state_refs: Sequence[str],
    dispersion: Any,
    *,
    scale: Any = 1.0,
    observed_axes: Sequence[str] = (),
    observed_unit: str = "molecule",
) -> ObservationKernel:
    """Declare NB counts with ``E[Y]=scale*state`` and ``Var(Y)=mu+dispersion*mu^2``."""

    return _mean_count_kernel(id, state_refs, observed_axes, observed_unit, scale, dispersion, "negative_binomial")


def _normalize_observation_spec(value: ObservationSpec | Mapping[str, Any]) -> ObservationSpec:
    if isinstance(value, ObservationSpec):
        spec = value
    elif isinstance(value, Mapping):
        raw = _plain(value)
        if "id" in raw:
            if "observation_id" in raw and raw["observation_id"] != raw["id"]:
                _fail("E-SCHEMA-001", "/observation_id", "legacy id equal to observation_id", raw["id"], stage="model")
            raw["observation_id"] = raw.pop("id")
        if "state_variables" in raw:
            state = dict(raw.get("state") or {})
            if "variables" in state and not _normalized_equal(state["variables"], raw["state_variables"]):
                _fail(
                    "E-SCHEMA-001",
                    "/state/variables",
                    "legacy state_variables canonically equal to state.variables",
                    raw["state_variables"],
                    stage="model",
                )
            state["variables"] = raw.pop("state_variables")
            raw["state"] = state
        if "model_digest" in raw:
            validation = dict(raw.get("validation") or {})
            if "model_digest" in validation and validation["model_digest"] != raw["model_digest"]:
                _fail("E-REF-001", "/validation/model_digest", "consistent model digest declarations", raw["model_digest"], stage="model")
            validation["model_digest"] = raw.pop("model_digest")
            raw["validation"] = validation
        names = {item.name for item in fields(ObservationSpec)}
        unknown = set(raw) - names
        if unknown:
            _fail("E-SCHEMA-001", "", "only declared ObservationSpec fields", sorted(unknown), stage="model")
        try:
            spec = ObservationSpec(**raw)
        except TypeError as exc:
            _fail("E-SCHEMA-001", "", "all required ObservationSpec fields", str(exc), stage="model")
    else:
        _fail("E-SCHEMA-001", "", "ObservationKernel or ObservationSpec", type(value).__name__, stage="model")

    state = spec.state
    if not isinstance(state, Mapping) or not state.get("dynamic_layers"):
        _fail("E-SCHEMA-001", "/state/dynamic_layers", "an explicit non-empty dynamic_layers sequence", state, stage="model")
    return spec


def _resolved_kernel(model: ModelSpec, spec: ObservationSpec) -> ObservationKernel:
    operator = spec.observation_operator
    kernel_ref = operator.get("kernel_ref") if isinstance(operator, Mapping) else None
    if kernel_ref != spec.observation_id:
        _fail(
            "E-REF-001",
            "/observation_operator/kernel_ref",
            "a resolved kernel with the same ID as observation_id",
            {"observation_id": spec.observation_id, "kernel_ref": kernel_ref},
            stage="model",
        )
    matches = [item for item in model.observations if isinstance(item, ObservationKernel) and item.id == kernel_ref]
    if len(matches) != 1:
        _fail("E-REF-001", "/observation_operator/kernel_ref", "one already registered same-ID kernel", kernel_ref, stage="model")
    return matches[0]


def _validate_dataset_ref(dataset_ref: Any) -> None:
    if not isinstance(dataset_ref, Mapping):
        _fail("E-OBS-001", "/dataset_ref", "a content-addressed dataset reference", dataset_ref, stage="fit")
    for key in ("uri", "sha256", "media_type"):
        if not isinstance(dataset_ref.get(key), str) or not dataset_ref.get(key):
            _fail("E-OBS-001", f"/dataset_ref/{key}", "a non-empty string", dataset_ref.get(key), stage="fit")
    digest = dataset_ref["sha256"]
    if len(digest) != 64 or any(character not in "0123456789abcdefABCDEF" for character in digest):
        _fail("E-REF-001", "/dataset_ref/sha256", "a 64-digit SHA-256 content digest", digest, stage="fit")


def _validate_model_digest_references(spec: ObservationSpec, model: ModelSpec) -> None:
    for owner_name, owner in (("validation", spec.validation), ("state", spec.state)):
        if isinstance(owner, Mapping) and owner.get("model_digest") is not None:
            if owner["model_digest"] != model.model_digest:
                _fail(
                    "E-REF-001",
                    f"/{owner_name}/model_digest",
                    model.model_digest,
                    owner["model_digest"],
                    stage="fit",
                )


def bind_observation(
    model: ModelSpec,
    kernel_or_observation_spec: ObservationKernel | ObservationSpec | Mapping[str, Any],
) -> ModelSpec:
    """Register a kernel or a data record without altering any reaction core."""

    if not isinstance(model, ModelSpec):
        _fail("E-SCHEMA-001", "/model", "ModelSpec", type(model).__name__, stage="model")
    value = kernel_or_observation_spec
    if isinstance(value, ObservationKernel):
        if any(isinstance(item, ObservationKernel) and item.id == value.id for item in model.observations):
            _fail("E-SCHEMA-001", "/observations", "unique observation kernel IDs", value.id, stage="model")
        if _is_binomial(value):
            probability = _normalize_q(value.operator_ref["q"])
            if isinstance(probability, Mapping):
                parameter_ids = {item.id for item in model.parameters}
                if probability["parameter_ref"] not in parameter_ids:
                    _fail("E-REF-001", "/kernel/operator_ref/q", "a declared model parameter reference", probability["parameter_ref"], stage="model")
        _validate_kernel_domains(value, model)
        updated = model.updated(observations=model.observations + (value,))
    else:
        spec = _normalize_observation_spec(value)
        if any(isinstance(item, ObservationSpec) and item.observation_id == spec.observation_id for item in model.observations):
            _fail("E-SCHEMA-001", "/observations", "unique observation data-record IDs", spec.observation_id, stage="model")
        kernel = _resolved_kernel(model, spec)
        _validate_kernel_domains(kernel, model)
        _validate_dataset_ref(spec.dataset_ref)
        _validate_model_digest_references(spec, model)
        updated = model.updated(observations=model.observations + (spec,))
    report = validate_model(updated)
    if not isinstance(value, ObservationKernel):
        # specs.py's first-pass validator predates the required dual identity
        # and flags a same-ID kernel/data pair as a duplicate.  Suppress only
        # that exact diagnostic on the newly appended data record; every other
        # model error remains blocking.
        data_path = f"/observations/{len(updated.observations) - 1}"
        diagnostics = tuple(
            item for item in report.diagnostics
            if not (
                item.path == data_path
                and item.code == "E-SCHEMA-001"
                and item.expected == "unique observation ID"
                and item.actual == spec.observation_id
            )
        )
        report = type(report)(diagnostics)
    report.raise_on_error()
    return updated


@dataclass
class _SimulationView:
    states: dict[str, np.ndarray]
    state_order: tuple[str, ...]
    axes: tuple[str, ...]
    coordinates: Mapping[str, Any]
    units: Mapping[str, str]
    summary: FrozenMap


def _simulation_view(simulation: Any, kernel: ObservationKernel, unit_policy: str = "observed") -> _SimulationView:
    states_value = _get(simulation, "states", _get(simulation, "state_values", _MISSING))
    if states_value is _MISSING:
        _fail("E-SCHEMA-001", "/simulation/states", "already simulated physical states", None)
    axes_value = _get(simulation, "state_axes", _get(simulation, "axes", _MISSING))
    if axes_value is _MISSING:
        _fail("E-OBS-001", "/simulation/axes", "explicit ordered state axes", None)

    if isinstance(states_value, Mapping):
        missing = [ref for ref in kernel.state_refs if ref not in states_value]
        if missing:
            _fail("E-REF-001", "/simulation/states", "all kernel state references", missing)
        states = {ref: np.asarray(states_value[ref]) for ref in kernel.state_refs}
        state_order = tuple(_get(simulation, "state_order", tuple(states_value.keys())))
        axes = tuple(axes_value)
        base_shape = states[kernel.state_refs[0]].shape
        if any(array.shape != base_shape for array in states.values()):
            _fail("E-OBS-001", "/simulation/states", "identical explicit shape for every observed state", {key: value.shape for key, value in states.items()})
    else:
        array = np.asarray(states_value)
        full_axes = tuple(axes_value)
        state_axis = _get(simulation, "state_axis", _MISSING)
        # Backend results store the ordered state IDs in ``state_axis`` and the
        # axis itself is named ``state``.  Generic callers may instead supply a
        # separate state_order plus an integer/name axis locator.  Both forms
        # are explicit; no axis is inferred from array length alone.
        state_order = tuple(_get(simulation, "state_order", ()))
        if not state_order and isinstance(state_axis, Sequence) and not isinstance(state_axis, (str, bytes)):
            state_order = tuple(state_axis)
            state_axis = "state" if "state" in full_axes else _MISSING
        if not state_order:
            _fail("E-OBS-001", "/simulation/state_order", "fixed state order for a packed state array", None)
        if state_axis is _MISSING:
            _fail("E-OBS-001", "/simulation/state_axis", "an explicit state axis for a packed state array", None)
        if isinstance(state_axis, str):
            if state_axis not in full_axes:
                _fail("E-OBS-001", "/simulation/state_axis", "a declared axis name", state_axis)
            state_axis = full_axes.index(state_axis)
        if isinstance(state_axis, bool) or not isinstance(state_axis, numbers.Integral):
            _fail("E-OBS-001", "/simulation/state_axis", "an integer or declared axis name", state_axis)
        state_axis = int(state_axis)
        if state_axis < 0:
            state_axis += array.ndim
        if not 0 <= state_axis < array.ndim or len(full_axes) != array.ndim or array.shape[state_axis] != len(state_order):
            _fail("E-OBS-001", "/simulation/states", "packed array axes and state_order with matching lengths", array.shape)
        states = {}
        for ref in kernel.state_refs:
            if ref not in state_order:
                _fail("E-REF-001", "/simulation/state_order", "kernel state reference", ref)
            states[ref] = np.take(array, state_order.index(ref), axis=state_axis)
        axes = full_axes[:state_axis] + full_axes[state_axis + 1 :]
        base_shape = states[kernel.state_refs[0]].shape

    if axes != tuple(kernel.observed_axes) or any(array.ndim != len(axes) for array in states.values()):
        _fail(
            "E-OBS-001",
            "/simulation/axes",
            {"axes": tuple(kernel.observed_axes), "shape_rank": len(kernel.observed_axes)},
            {"axes": axes, "shapes": {key: value.shape for key, value in states.items()}},
        )
    coordinates = _get(simulation, "coordinates", {})
    if not isinstance(coordinates, Mapping):
        _fail("E-OBS-001", "/simulation/coordinates", "an axis-to-coordinate mapping", coordinates)
    for axis, size in zip(axes, base_shape):
        if axis in coordinates and len(coordinates[axis]) != size:
            _fail("E-OBS-001", f"/simulation/coordinates/{axis}", f"coordinate length {size}", len(coordinates[axis]))

    units_value = _get(simulation, "units", _get(simulation, "state_units", {}))
    if isinstance(units_value, str):
        if len(kernel.state_refs) != 1:
            _fail("E-UNIT-001", "/simulation/units", "one explicit unit per observed state", units_value)
        units = {kernel.state_refs[0]: units_value}
    elif isinstance(units_value, Mapping):
        units = {ref: units_value.get(ref) for ref in kernel.state_refs if ref in units_value}
    elif isinstance(units_value, Sequence) and not isinstance(units_value, (str, bytes)):
        if len(units_value) != len(state_order):
            _fail("E-UNIT-001", "/simulation/units", "one unit per fixed-order state", units_value)
        units = {ref: units_value[state_order.index(ref)] for ref in kernel.state_refs}
    else:
        _fail("E-UNIT-001", "/simulation/units", "a state-to-unit mapping or fixed-order unit sequence", units_value)
    response_unit = kernel.operator_ref.get("response_unit") if isinstance(kernel.operator_ref, Mapping) else None
    for ref, unit in units.items():
        try:
            if unit_policy == "response":
                if not isinstance(response_unit, str):
                    _fail("E-UNIT-001", "/kernel/operator_ref/response_unit", "a declared response unit", response_unit)
                expected = parse_unit(response_unit) * parse_unit(unit)
                if not compatible(expected, kernel.observed_unit):
                    _fail(
                        "E-UNIT-001", f"/simulation/units/{ref}", kernel.observed_unit,
                        {"latent_unit": unit, "response_unit": response_unit, "product": expected.canonical},
                    )
            elif not compatible(unit, kernel.observed_unit):
                _fail("E-UNIT-001", f"/simulation/units/{ref}", kernel.observed_unit, unit)
        except (UnitParseError, TypeError, ValueError) as exc:
            _fail("E-UNIT-001", f"/simulation/units/{ref}", "a recognised compatible unit", unit, remedy=str(exc))

    supplied_digest = _get(simulation, "simulation_digest", _get(simulation, "digest"))
    if supplied_digest is not None and (not isinstance(supplied_digest, str) or not supplied_digest):
        _fail("E-SERIAL-001", "/simulation/simulation_digest", "a non-empty digest string", supplied_digest)
    summary_data = {
        "simulation_digest": supplied_digest,
        "model_digest": _get(simulation, "model_digest"),
        "problem_digest": _get(simulation, "problem_digest"),
        "state_order": state_order,
        "axes": axes,
        "shapes": {ref: states[ref].shape for ref in kernel.state_refs},
        "units": units,
    }
    if supplied_digest is None:
        digest = hashlib.sha256()
        digest.update(canonical_json(summary_data).encode("utf-8"))
        source = _get(simulation, "states")
        for ref in state_order:
            if isinstance(source, Mapping) and ref in source:
                array = np.ascontiguousarray(np.asarray(source[ref]))
                digest.update(ref.encode("utf-8"))
                digest.update(array.dtype.str.encode("ascii"))
                digest.update(canonical_json(array.shape).encode("ascii"))
                digest.update(array.tobytes(order="C"))
        summary_data["simulation_digest"] = digest.hexdigest()
    return _SimulationView(states, state_order, axes, coordinates, units, FrozenMap(summary_data))


def _stacked_counts(view: _SimulationView, kernel: ObservationKernel) -> tuple[np.ndarray, tuple[int, ...]]:
    base_shape = view.states[kernel.state_refs[0]].shape
    arrays = []
    for ref in kernel.state_refs:
        raw = view.states[ref]
        if np.issubdtype(raw.dtype, np.bool_) or not (
            np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
        ):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "finite non-negative integer counts", raw.dtype)
        if np.issubdtype(raw.dtype, np.floating):
            if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
                _fail("E-STATE-001", f"/simulation/states/{ref}", "finite non-negative integer counts", raw)
        if np.any(raw < 0) or np.any(raw > np.iinfo(np.int64).max):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "counts in [0, int64_max]", raw)
        arrays.append(np.asarray(raw, dtype=np.int64))
    return np.stack(arrays, axis=0), base_shape


def _stacked_means(view: _SimulationView, kernel: ObservationKernel) -> tuple[np.ndarray, tuple[int, ...]]:
    """Apply the declared mean map to real or integer non-negative latent states."""

    base_shape = view.states[kernel.state_refs[0]].shape
    arrays = []
    for ref in kernel.state_refs:
        raw = np.asarray(view.states[ref])
        if np.issubdtype(raw.dtype, np.bool_) or not (
            np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
        ):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "a real numeric non-negative state", raw.dtype)
        array = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "finite non-negative latent means", array)
        arrays.append(array)
    scale = _positive_scale(kernel.operator_ref.get("scale"), "/kernel/operator_ref/scale")
    return scale * np.stack(arrays, axis=0), base_shape


def _resolved_positive(declaration: Any, context: Any, path: str, expected_unit: str = "1") -> float:
    if isinstance(declaration, Mapping):
        name = declaration["parameter_ref"]
        parameters = _parameter_context(context)
        if name not in parameters:
            _fail("E-REF-001", f"/observation_context/parameters/{name}", "a bound positive parameter", "missing")
        raw = _parameter_in_unit(parameters, name, expected_unit, f"/observation_context/parameters/{name}")
    else:
        raw = declaration
    value = float_or_none(raw)
    if value is None or value <= 0.0:
        _fail("E-NUM-001", path, "a finite positive scalar", raw)
    return value


def _stacked_response(
    view: _SimulationView, kernel: ObservationKernel, context: Any,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Apply the declared instrument response to non-negative latent states."""

    base_shape = view.states[kernel.state_refs[0]].shape
    arrays = []
    for ref in kernel.state_refs:
        raw = np.asarray(view.states[ref])
        if np.issubdtype(raw.dtype, np.bool_) or not (
            np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
        ):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "a real numeric non-negative state", raw.dtype)
        array = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            _fail("E-STATE-001", f"/simulation/states/{ref}", "finite non-negative latent states", array)
        arrays.append(array)
    states = np.stack(arrays, axis=0)
    response_unit = kernel.operator_ref.get("response_unit")
    if not isinstance(response_unit, str):
        _fail("E-UNIT-001", "/kernel/operator_ref/response_unit", "a declared response unit", response_unit)
    scale = _resolved_positive(
        kernel.operator_ref["response_scale"], context, "/response_scale", response_unit,
    )
    medians = scale * states
    if np.any(medians <= 0.0):
        _fail(
            "E-OBS-001", "/simulation/states", "a strictly positive intensity response",
            {"response_scale": scale, "minimum_latent": float(np.min(states))},
            remedy=(
                "This kernel is defined only on strictly positive latent responses; "
                "a structural zero needs its own explicitly declared delta branch."
            ),
        )
    return medians, base_shape


@dataclass(frozen=True)
class IntensitySample:
    """Read-only observed intensities with censoring metadata."""

    observation_id: str
    values: np.ndarray
    axes: tuple[str, ...]
    unit: str
    missing_mask: np.ndarray
    missing_reasons: tuple[str, ...]
    coordinates: Mapping[str, Any]
    state_refs: tuple[str, ...]
    simulation_summary: Mapping[str, Any]
    kernel_summary: Mapping[str, Any]
    rng_record: Mapping[str, Any]
    observation_context: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", readonly_array(self.values, float))
        object.__setattr__(self, "missing_mask", readonly_array(self.missing_mask, bool))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        object.__setattr__(self, "missing_reasons", tuple(self.missing_reasons))
        for name in (
            "coordinates", "simulation_summary", "kernel_summary", "rng_record", "observation_context",
        ):
            object.__setattr__(self, name, FrozenMap(_plain(getattr(self, name))))
        if self.values.shape != self.missing_mask.shape:
            _fail("E-OBS-001", "/missing_mask", "mask shape equal to values shape", self.missing_mask.shape)
        if len(self.axes) != self.values.ndim:
            _fail("E-OBS-001", "/axes", "one ordered axis per array dimension", self.axes)

    @property
    def mask(self) -> np.ndarray:
        return self.missing_mask

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


def observe_intensity(
    kernel: ObservationKernel,
    simulation: Any,
    observation_context: Mapping[str, Any] | None,
    rng: Any,
) -> IntensitySample:
    """Sample intensities from the registered lognormal response kernel."""

    _intensity_family(kernel)
    view = _simulation_view(simulation, kernel, unit_policy="response")
    generator, rng_record = _observation_rng(rng)
    medians, _base_shape = _stacked_response(view, kernel, observation_context)
    sigma = _resolved_positive(kernel.operator_ref["sigma"], observation_context, "/sigma")
    stacked = medians * np.exp(generator.normal(0.0, sigma, size=medians.shape))

    limit = kernel.operator_ref.get("detection_limit")
    missing = np.zeros(stacked.shape, dtype=bool)
    reasons: tuple[str, ...] = ()
    if limit is not None:
        missing = stacked < float(limit)
        if np.any(missing):
            reasons = ("below_detection_limit",)
            stacked = np.where(missing, float(limit), stacked)

    if len(kernel.state_refs) == 1:
        values = stacked[0]
        axes = kernel.observed_axes
        coordinates = dict(_plain(view.coordinates))
        mask = missing[0]
    else:
        values = stacked
        axes = ("state_ref",) + kernel.observed_axes
        coordinates = dict(_plain(view.coordinates))
        coordinates["state_ref"] = kernel.state_refs
        mask = missing
    return IntensitySample(
        observation_id=kernel.id,
        values=values,
        axes=axes,
        unit=kernel.observed_unit,
        missing_mask=mask,
        missing_reasons=reasons,
        coordinates=coordinates,
        state_refs=kernel.state_refs,
        simulation_summary=view.summary,
        kernel_summary=_kernel_summary(kernel),
        rng_record=rng_record,
        observation_context=observation_context or {},
    )


def validate_intensity_observation(
    values: np.ndarray,
    missing: np.ndarray,
    reasons: Any = None,
    detection_limit: Any = None,
) -> np.ndarray:
    """Validate one intensity observation array and return per-element reasons.

    ``reasons`` may be a per-element Unicode array with the mask shape, a scalar
    reason, or an ordered sequence of unique reasons applying to every masked
    element.  The returned array has the mask shape and carries ``""`` at
    observed elements.

    Placeholder conventions are unique per reason: an ordinary missing element
    must be NaN, and a censored element must be NaN or exactly the declared
    detection limit, which acts as a sentinel and never enters the density.
    """

    # Report float-unrepresentable intensities (e.g. 10**400) instead of leaking
    # ``np.asarray(..., dtype=float)``'s OverflowError.  NaN/Inf at observed
    # elements keep their existing E-OBS-001 finite-intensity diagnostic below.
    if not np.all(representable_scalar_or_array(values, allow_non_finite=True)):
        _fail("E-NUM-001", "/observed_data/values", "intensities representable as finite floats", values)
    values = np.asarray(values, dtype=float)
    missing = np.asarray(missing, dtype=bool)
    if values.shape != missing.shape:
        _fail("E-OBS-001", "/observed_data/missing_mask", "a boolean mask with values shape", missing.shape)

    reason_array = np.full(missing.shape, "", dtype="U64")
    if np.any(missing):
        if reasons is None:
            _fail(
                "E-OBS-001", "/observed_data/missing_reason", "a reason for every masked element", "missing",
            )
        raw = np.asarray(reasons)
        if raw.dtype.kind == "U" and raw.shape == missing.shape:
            reason_array = raw.astype("U64", copy=True)
        else:
            unique = tuple(str(item).strip() for item in (raw.ravel().tolist() if raw.ndim else [raw.item()]))
            unique = tuple(item for item in dict.fromkeys(unique) if item)
            if not unique:
                _fail("E-OBS-001", "/observed_data/missing_reason", "a non-empty reason", reasons)
            if len(unique) > 1:
                _fail(
                    "E-OBS-001", "/observed_data/missing_reason",
                    "a per-element reason array when several reasons are present", unique,
                )
            reason_array[missing] = unique[0]
        empty = missing & (reason_array == "")
        if np.any(empty):
            _fail("E-OBS-001", "/observed_data/missing_reason", "a non-empty reason at every masked element", "empty")

    valid = ~missing
    if np.any(valid):
        observed = values[valid]
        if not np.all(np.isfinite(observed)):
            _fail("E-OBS-001", "/observed_data/values", "finite intensities at every observed element", "NaN or infinity")
        if np.any(observed <= 0.0):
            _fail("E-OBS-001", "/observed_data/values", "strictly positive observed intensities", "non-positive value")
        if detection_limit is not None and np.any(observed < float(detection_limit)):
            _fail(
                "E-OBS-001", "/observed_data/values",
                f"observed intensities at or above the declared detection limit {detection_limit}",
                float(np.min(observed)),
                remedy="A below-limit measurement must be masked with reason below_detection_limit, never observed.",
            )

    if np.any(missing):
        censored = missing & (reason_array == _CENSORING_REASON)
        if np.any(censored) and detection_limit is None:
            _fail(
                "E-REF-001", "/observed_data/missing_reason",
                "a kernel detection limit for below_detection_limit masks", _CENSORING_REASON,
                remedy="Censoring must be declared by the observation kernel, not inferred from the data.",
            )
        ordinary = missing & ~censored
        if np.any(ordinary) and np.any(np.isfinite(values[ordinary]) & (values[ordinary] != 0.0)):
            _fail(
                "E-OBS-001", "/observed_data/values", "NaN at ordinary masked elements",
                "imputed or retained value under a mask",
                remedy="Masked elements must not carry an imputed intensity.",
            )
        if np.any(censored):
            censored_values = values[censored]
            retained = np.isfinite(censored_values)
            if np.any(retained):
                limit = float(detection_limit)
                if not np.all(np.isclose(censored_values[retained], limit, rtol=0.0, atol=0.0)):
                    _fail(
                        "E-OBS-001", "/observed_data/values",
                        f"NaN or exactly the declared detection limit {limit} at censored elements",
                        float(np.max(censored_values[retained])),
                        remedy="The detection limit is a sentinel; a different retained value is an imputation.",
                    )
    return reason_array


def _intensity_log_prob(kernel: ObservationKernel, observed_data: Any, simulation: Any) -> LogProb:
    """Conditional lognormal log density with declared left censoring."""

    _intensity_family(kernel)
    context = _log_context(observed_data, simulation)
    view = _simulation_view(simulation, kernel, unit_policy="response")
    medians, base_shape = _stacked_response(view, kernel, context)
    sigma = _resolved_positive(kernel.operator_ref["sigma"], context, "/sigma")
    limit = kernel.operator_ref.get("detection_limit")

    expected_axes = kernel.observed_axes if len(kernel.state_refs) == 1 else ("state_ref",) + kernel.observed_axes
    expected_shape = base_shape if len(kernel.state_refs) == 1 else medians.shape

    raw_values = _observed_field(observed_data, "values")
    try:
        observed = np.asarray(raw_values)
    except (TypeError, ValueError) as exc:
        _fail("E-OBS-001", "/observed_data/values", "a rectangular intensity array", raw_values, remedy=str(exc))
    axes = tuple(_observed_field(observed_data, "axes"))
    unit = _observed_field(observed_data, "unit")
    if axes != expected_axes or observed.shape != expected_shape:
        _fail("E-OBS-001", "/observed_data", {"axes": expected_axes, "shape": expected_shape}, {"axes": axes, "shape": observed.shape})
    try:
        if not compatible(unit, kernel.observed_unit):
            _fail("E-UNIT-001", "/observed_data/unit", kernel.observed_unit, unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/observed_data/unit", "a recognised compatible unit", unit, remedy=str(exc))

    missing = _get(observed_data, "missing_mask", _get(observed_data, "mask", None))
    if missing is None:
        missing = np.zeros(observed.shape, dtype=bool)
    missing = np.asarray(missing)
    if missing.shape != observed.shape or not np.issubdtype(missing.dtype, np.bool_):
        _fail("E-OBS-001", "/observed_data/missing_mask", "a boolean mask with values shape", missing)
    _check_observed_summaries(observed_data, kernel, view.summary)

    if np.issubdtype(observed.dtype, np.bool_) or not (
        np.issubdtype(observed.dtype, np.integer) or np.issubdtype(observed.dtype, np.floating)
    ):
        _fail("E-OBS-001", "/observed_data/values", "continuous intensities, not categorical values", observed.dtype)
    observed_float = np.asarray(observed, dtype=float)

    declared_reasons = _get(
        observed_data, "missing_reason", _get(observed_data, "missing_reasons", None),
    )
    reason_array = validate_intensity_observation(observed_float, missing, declared_reasons, limit)

    stacked_observed = observed_float if len(kernel.state_refs) > 1 else observed_float[np.newaxis, ...]
    stacked_missing = missing if len(kernel.state_refs) > 1 else missing[np.newaxis, ...]
    stacked_reasons = reason_array if len(kernel.state_refs) > 1 else reason_array[np.newaxis, ...]
    stacked_valid = ~stacked_missing
    censored = stacked_missing & (stacked_reasons == _CENSORING_REASON)

    log_median = np.log(medians)
    density = np.full(medians.shape, np.nan, dtype=float)
    if np.any(stacked_valid):
        values_valid = stacked_observed[stacked_valid]
        density[stacked_valid] = (
            -np.log(values_valid)
            - math.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
            - (np.log(values_valid) - log_median[stacked_valid]) ** 2 / (2.0 * sigma ** 2)
        )
    if np.any(censored):
        density[censored] = log_ndtr((math.log(float(limit)) - log_median[censored]) / sigma)

    included = stacked_valid | censored
    group_values = density[included]
    flat_indices = np.flatnonzero(included.ravel())
    groups = []
    for flat_index in flat_indices:
        index = tuple(int(item) for item in np.unravel_index(int(flat_index), medians.shape))
        if len(kernel.state_refs) == 1:
            groups.append(index[1:])
        else:
            groups.append((kernel.state_refs[index[0]],) + index[1:])
    total = float(np.sum(group_values)) if group_values.size else 0.0
    return LogProb(
        contribution_id=f"{kernel.id}:conditional_{_INTENSITY_FAMILY}",
        observation_id=kernel.id,
        group_indices=tuple(groups),
        values=group_values,
        n_valid=int(group_values.size),
        total=total,
        axes=("observation_group",),
        unit="1",
        missing_mask=missing,
        simulation_summary=view.summary,
        kernel_summary=_kernel_summary(kernel),
        evidence=_likelihood_evidence(observed_data, simulation, view),
    )


def _dispersion(kernel: ObservationKernel) -> float:
    return _positive_scale(kernel.likelihood_ref.get("dispersion"), "/kernel/likelihood_ref/dispersion")


def _parameter_in_unit(parameters: Mapping[str, Any], name: str, expected_unit: str, path: str) -> Any:
    """Read one observation-context parameter, converting to the expected unit."""

    raw = parameters[name]
    if not isinstance(raw, Mapping) or "value" not in raw:
        return raw
    value = raw["value"]
    unit = raw.get("unit")
    if unit is None:
        return value
    try:
        supplied = parse_unit(unit)
        expected = parse_unit(expected_unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", path + "/unit", "a parseable explicit unit", unit, remedy=str(exc))
    if supplied.dimensions != expected.dimensions:
        _fail("E-UNIT-001", path + "/unit", expected_unit, unit)
    number = float_or_none(value)
    if number is None:
        # Preserve the caller's diagnostic: a NaN propagates into its existing
        # finite/range check at the caller's own path and error code instead of
        # leaking ``float(10**400)`` here (this helper has no policy).
        return math.nan
    return number * supplied.conversion_factor_to(expected)


def _parameter_context(context: Any) -> Mapping[str, Any]:
    if context is None:
        return {}
    if not isinstance(context, Mapping):
        _fail("E-SCHEMA-001", "/observation_context", "a mapping", type(context).__name__)
    parameters = context.get("parameters", context.get("parameter_bindings", _MISSING))
    if parameters is _MISSING or not isinstance(parameters, Mapping):
        _fail("E-REF-001", "/observation_context/parameters", "an explicit parameter binding mapping", parameters)
    return parameters


def _resolved_q(kernel: ObservationKernel, context: Any, stacked_shape: tuple[int, ...], base_shape: tuple[int, ...]) -> np.ndarray:
    declaration = _normalize_q(kernel.operator_ref["q"])
    if isinstance(declaration, Mapping):
        name = declaration["parameter_ref"]
        parameters = _parameter_context(context)
        if name not in parameters:
            _fail("E-REF-001", f"/observation_context/parameters/{name}", "a bound thinning probability", "missing")
        raw = _parameter_in_unit(
            parameters, name, "1", f"/observation_context/parameters/{name}",
        )
    else:
        raw = declaration
    # A float-unrepresentable q (e.g. a 10**400 parameter binding) must be
    # reported here; NaN/Inf keep the range diagnostic below.
    if not np.all(representable_scalar_or_array(raw, allow_non_finite=True)):
        _fail("E-OBS-002", "/q", "a numeric scalar or explicitly shaped probability array", raw)
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        _fail("E-OBS-002", "/q", "a numeric scalar or explicitly shaped probability array", raw, remedy=str(exc))
    if not np.all(np.isfinite(array)) or np.any(array <= 0) or np.any(array > 1):
        _fail("E-OBS-002", "/q", "every probability in (0,1]", array)
    if array.ndim == 0:
        return np.full(stacked_shape, float(array), dtype=float)
    if array.shape == base_shape:
        return np.stack([array] * stacked_shape[0], axis=0).astype(float, copy=False)
    if array.shape == stacked_shape:
        return np.asarray(array, dtype=float)
    _fail("E-OBS-001", "/q", f"scalar, state-element shape {base_shape}, or stacked shape {stacked_shape}", array.shape)


def _observation_rng(rng: Any) -> tuple[np.random.Generator, FrozenMap]:
    """Create a separate PCG64 stream without using the simulation generator."""

    derivation = "seed_sequence_spawn"
    if isinstance(rng, np.random.SeedSequence):
        parent = rng
    elif isinstance(rng, np.random.Generator):
        parent = getattr(rng.bit_generator, "seed_seq", None)
        if parent is None:
            # Bit generators without a SeedSequence use a one-time, explicitly
            # recorded seed extraction; observations still use another generator.
            entropy = int(rng.integers(0, 2**63 - 1, dtype=np.int64))
            parent = np.random.SeedSequence(entropy)
            derivation = "generator_seed_extraction"
    elif rng is None or isinstance(rng, (int, list, tuple)):
        parent = np.random.SeedSequence(rng)
    else:
        _fail("E-SCHEMA-001", "/rng", "SeedSequence, Generator, integer seed, seed sequence, or None", type(rng).__name__)
    parent_spawn_key = tuple(parent.spawn_key)
    child = parent.spawn(1)[0]
    generator = np.random.Generator(np.random.PCG64(child))
    record = FrozenMap(
        {
            "algorithm": "PCG64",
            "numpy_version": np.__version__,
            "stream": "observation",
            "derivation": derivation,
            "parent_entropy": str(parent.entropy),
            "parent_spawn_key_before": parent_spawn_key,
            "parent_spawn_key_after": tuple(parent.spawn_key),
            "child_entropy": str(child.entropy),
            "child_spawn_key": tuple(child.spawn_key),
        }
    )
    return generator, record


def observe(
    kernel: ObservationKernel,
    simulation: Any,
    observation_context: Mapping[str, Any] | None,
    rng: Any,
) -> ObservationSample:
    """Apply a registered conditional count kernel on an independent RNG stream."""

    family = _require_count_kernel(kernel)
    view = _simulation_view(simulation, kernel)
    generator, rng_record = _observation_rng(rng)
    if family == "binomial":
        counts, base_shape = _stacked_counts(view, kernel)
        probabilities = _resolved_q(kernel, observation_context, counts.shape, base_shape)
        stacked = generator.binomial(counts, probabilities).astype(np.int64, copy=False)
    else:
        means, _ = _stacked_means(view, kernel)
        if family == "poisson":
            stacked = generator.poisson(means).astype(np.int64, copy=False)
        else:
            dispersion = _dispersion(kernel)
            size = 1.0 / dispersion
            probability = size / (size + means)
            stacked = generator.negative_binomial(size, probability).astype(np.int64, copy=False)
    if len(kernel.state_refs) == 1:
        values = stacked[0]
        axes = kernel.observed_axes
        coordinates = dict(_plain(view.coordinates))
    else:
        values = stacked
        axes = ("state_ref",) + kernel.observed_axes
        coordinates = dict(_plain(view.coordinates))
        coordinates["state_ref"] = kernel.state_refs
    values = readonly_array(values, np.int64)
    missing_mask = readonly_array(np.zeros(values.shape, dtype=bool), bool)
    return ObservationSample(
        observation_id=kernel.id,
        values=values,
        axes=axes,
        unit=kernel.observed_unit,
        missing_mask=missing_mask,
        coordinates=coordinates,
        state_refs=kernel.state_refs,
        simulation_summary=view.summary,
        kernel_summary=_kernel_summary(kernel),
        rng_record=rng_record,
        observation_context=observation_context or {},
    )


def simulation_summary(kernel: ObservationKernel, simulation: Any) -> Mapping[str, Any]:
    """Return the deterministic summary using the kernel's latent-unit policy."""

    unit_policy = "response" if _is_intensity(kernel) else "observed"
    return _simulation_view(simulation, kernel, unit_policy=unit_policy).summary


def _likelihood_evidence(observed_data: Any, simulation: Any, view: Any) -> FrozenMap:
    """Bind the evidence a conditional likelihood was computed from."""

    spec_summary = _get(observed_data, "observation_spec_summary", {}) or {}
    model_summary = _get(observed_data, "model_summary", {}) or {}
    calibration = _get(simulation, "observation_calibration", None)
    return FrozenMap({
        "dataset_sha256": _get(observed_data, "file_sha256", None),
        "observation_spec_digest": (
            spec_summary.get("observation_spec_digest") if isinstance(spec_summary, Mapping) else None
        ),
        "problem_digest": (
            model_summary.get("problem_digest") if isinstance(model_summary, Mapping) else None
        ) or _get(simulation, "problem_digest", None),
        "simulation_digest": view.summary.get("simulation_digest"),
        "calibration_digest": (
            calibration.get("calibration_digest") if isinstance(calibration, Mapping) else None
        ),
    })


def _observed_field(data: Any, name: str, default: Any = _MISSING) -> Any:
    value = _get(data, name, _MISSING)
    if value is not _MISSING:
        return value
    if default is not _MISSING:
        return default
    _fail("E-OBS-001", f"/observed_data/{name}", "an explicit observed-data field", "missing")


def _check_observed_summaries(data: Any, kernel: ObservationKernel, simulation_summary: Mapping[str, Any]) -> None:
    observed_kernel = _get(data, "kernel_summary")
    if observed_kernel is not None:
        digest = observed_kernel.get("kernel_digest") if isinstance(observed_kernel, Mapping) else None
        if digest != _kernel_digest(kernel):
            _fail("E-REF-001", "/observed_data/kernel_summary/kernel_digest", _kernel_digest(kernel), digest)
    observed_simulation = _get(data, "simulation_summary")
    if observed_simulation is not None and not _normalized_equal(observed_simulation, simulation_summary):
        _fail("E-REF-001", "/observed_data/simulation_summary", _plain(simulation_summary), observed_simulation)


def _log_context(data: Any, simulation: Any) -> Mapping[str, Any]:
    context = _get(data, "observation_context")
    if context is not None:
        return context
    context = _get(simulation, "observation_context")
    if context is not None:
        return context
    bindings = _get(simulation, "parameter_bindings", _get(simulation, "parameters"))
    if bindings is not None:
        return {"parameters": bindings}
    return {}


def _binomial_values(counts: np.ndarray, observed: np.ndarray, q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = counts[valid].astype(float, copy=False)
    y = observed[valid].astype(float, copy=False)
    probability = q[valid].astype(float, copy=False)
    result = np.empty(x.shape, dtype=float)
    certain = probability == 1.0
    if np.any(certain):
        result[certain] = np.where(y[certain] == x[certain], 0.0, -np.inf)
    ordinary = ~certain
    if np.any(ordinary):
        xo, yo, qo = x[ordinary], y[ordinary], probability[ordinary]
        result[ordinary] = (
            gammaln(xo + 1.0)
            - gammaln(yo + 1.0)
            - gammaln(xo - yo + 1.0)
            + yo * np.log(qo)
            + (xo - yo) * np.log1p(-qo)
        )
    return result


def _poisson_values(means: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mu = means[valid].astype(float, copy=False)
    y = observed[valid].astype(float, copy=False)
    result = np.empty(mu.shape, dtype=float)
    positive = mu > 0
    result[~positive] = np.where(y[~positive] == 0, 0.0, -np.inf)
    if np.any(positive):
        m, counts = mu[positive], y[positive]
        result[positive] = counts * np.log(m) - m - gammaln(counts + 1.0)
    return result


def _negative_binomial_values(
    means: np.ndarray, observed: np.ndarray, dispersion: float, valid: np.ndarray,
) -> np.ndarray:
    mu = means[valid].astype(float, copy=False)
    y = observed[valid].astype(float, copy=False)
    size = 1.0 / dispersion
    result = np.empty(mu.shape, dtype=float)
    positive = mu > 0
    result[~positive] = np.where(y[~positive] == 0, 0.0, -np.inf)
    if np.any(positive):
        m, counts = mu[positive], y[positive]
        result[positive] = (
            gammaln(counts + size) - gammaln(size) - gammaln(counts + 1.0)
            + size * np.log(size) + counts * np.log(m)
            - (size + counts) * np.log(size + m)
        )
    return result


def log_prob(kernel: ObservationKernel, observed_data: Any, simulation: Any) -> LogProb:
    """Evaluate a registered conditional count log probability by observation group."""

    if isinstance(kernel, ObservationKernel) and _is_intensity(kernel):
        return _intensity_log_prob(kernel, observed_data, simulation)
    family = _require_count_kernel(kernel)
    view = _simulation_view(simulation, kernel)
    if family == "binomial":
        state_values, base_shape = _stacked_counts(view, kernel)
    else:
        state_values, base_shape = _stacked_means(view, kernel)
    expected_axes = kernel.observed_axes if len(kernel.state_refs) == 1 else ("state_ref",) + kernel.observed_axes
    expected_shape = base_shape if len(kernel.state_refs) == 1 else state_values.shape

    raw_values = _observed_field(observed_data, "values")
    try:
        observed = np.asarray(raw_values)
    except (TypeError, ValueError) as exc:
        _fail("E-OBS-001", "/observed_data/values", "a rectangular integer-count array", raw_values, remedy=str(exc))
    axes = tuple(_observed_field(observed_data, "axes"))
    unit = _observed_field(observed_data, "unit")
    if axes != expected_axes or observed.shape != expected_shape:
        _fail("E-OBS-001", "/observed_data", {"axes": expected_axes, "shape": expected_shape}, {"axes": axes, "shape": observed.shape})
    try:
        if not compatible(unit, kernel.observed_unit):
            _fail("E-UNIT-001", "/observed_data/unit", kernel.observed_unit, unit)
    except (UnitParseError, TypeError, ValueError) as exc:
        _fail("E-UNIT-001", "/observed_data/unit", "a recognised compatible unit", unit, remedy=str(exc))

    missing = _get(observed_data, "missing_mask", _get(observed_data, "mask", None))
    if missing is None:
        missing = np.zeros(observed.shape, dtype=bool)
    missing = np.asarray(missing)
    if missing.shape != observed.shape or not np.issubdtype(missing.dtype, np.bool_):
        _fail("E-OBS-001", "/observed_data/missing_mask", "a boolean mask with values shape", missing)
    _check_observed_summaries(observed_data, kernel, view.summary)

    if np.issubdtype(observed.dtype, np.bool_) or not (
        np.issubdtype(observed.dtype, np.integer) or np.issubdtype(observed.dtype, np.floating)
    ):
        _fail("E-OBS-001", "/observed_data/values", "raw integer counts, not corrected or categorical values", observed.dtype)
    if np.issubdtype(observed.dtype, np.floating) and (
        not np.all(np.isfinite(observed)) or not np.all(observed == np.floor(observed))
    ):
        _fail("E-OBS-001", "/observed_data/values", "finite integer counts; NaN is not a missing mask", observed)
    if np.any(observed < 0) or np.any(observed > np.iinfo(np.int64).max):
        _fail("E-OBS-001", "/observed_data/values", "counts in [0, int64_max]", observed)
    observed_int = np.asarray(observed, dtype=np.int64)
    if len(kernel.state_refs) > 1:
        stacked_observed = observed_int
    else:
        stacked_observed = observed_int[np.newaxis, ...]
    if family == "binomial" and np.any(stacked_observed > state_values):
        _fail("E-OBS-001", "/observed_data/values", "0 <= Y <= X for every element", {"Y": observed_int, "X": state_values})

    stacked_missing = missing if len(kernel.state_refs) > 1 else missing[np.newaxis, ...]
    valid = ~stacked_missing
    if family == "binomial":
        probabilities = _resolved_q(kernel, _log_context(observed_data, simulation), state_values.shape, base_shape)
        group_values = _binomial_values(state_values, stacked_observed, probabilities, valid)
    elif family == "poisson":
        group_values = _poisson_values(state_values, stacked_observed, valid)
    else:
        group_values = _negative_binomial_values(state_values, stacked_observed, _dispersion(kernel), valid)
    flat_valid_indices = np.flatnonzero(valid.ravel())
    groups = []
    for flat_index in flat_valid_indices:
        index = tuple(int(item) for item in np.unravel_index(int(flat_index), state_values.shape))
        if len(kernel.state_refs) == 1:
            groups.append(index[1:])
        else:
            groups.append((kernel.state_refs[index[0]],) + index[1:])
    total = float(np.sum(group_values)) if group_values.size else 0.0
    return LogProb(
        contribution_id=f"{kernel.id}:conditional_{family}",
        observation_id=kernel.id,
        group_indices=tuple(groups),
        values=group_values,
        n_valid=int(group_values.size),
        total=total,
        axes=("observation_group",),
        unit="1",
        missing_mask=missing,
        simulation_summary=view.summary,
        kernel_summary=_kernel_summary(kernel),
        evidence=_likelihood_evidence(observed_data, simulation, view),
    )


def attach_observation_data(problem: ProblemSpec, observation_spec: ObservationSpec | Mapping[str, Any]) -> DataBinding:
    """Validate and return data attachment metadata; do not modify ModelSpec."""

    if not isinstance(problem, ProblemSpec):
        _fail("E-SCHEMA-001", "/problem", "ProblemSpec", type(problem).__name__, stage="fit")
    spec = _normalize_observation_spec(observation_spec)
    kernel = _resolved_kernel(problem.model, spec)
    _validate_kernel_domains(kernel, problem.model)
    _validate_dataset_ref(spec.dataset_ref)
    _validate_model_digest_references(spec, problem.model)

    state_variables = spec.state.get("variables")
    if not isinstance(state_variables, Sequence) or isinstance(state_variables, (str, bytes)):
        _fail("E-SCHEMA-001", "/state/variables", "an ordered state metadata sequence", state_variables, stage="fit")
    state_ids = tuple(item.get("state_id") for item in state_variables if isinstance(item, Mapping))
    if len(state_ids) != len(state_variables) or any(ref not in state_ids for ref in kernel.state_refs):
        _fail("E-REF-001", "/state/variables", "metadata covering every kernel state_ref", kernel.state_refs, stage="fit")
    model_variables = {item.id: item for item in problem.model.variables}
    for ref in kernel.state_refs:
        item = state_variables[state_ids.index(ref)]
        support = item.get("support")
        if support is not None:
            if _is_intensity(kernel):
                if not (_domain_is_real(support) or _domain_is_count(support)):
                    _fail("E-OBS-001", "/state/variables", "a non-negative real or integer latent support", support, stage="fit")
            elif not _domain_is_count(support):
                _fail("E-OBS-001", "/state/variables", "nonnegative_integer latent support", support, stage="fit")
        if item.get("unit") is not None and not compatible(item["unit"], model_variables[ref].unit):
            _fail("E-UNIT-001", "/state/variables", model_variables[ref].unit, item["unit"], stage="fit")

    if not spec.observed_variables:
        _fail("E-SCHEMA-001", "/observed_variables", "at least one observed variable", spec.observed_variables, stage="fit")
    for index, variable in enumerate(spec.observed_variables):
        if not isinstance(variable, Mapping):
            _fail("E-SCHEMA-001", f"/observed_variables/{index}", "observed variable metadata", variable, stage="fit")
        for key in ("values_ref", "data_type", "support", "unit", "axes"):
            if key not in variable or variable[key] is None:
                _fail("E-SCHEMA-001", f"/observed_variables/{index}/{key}", "an explicit value", None, stage="fit")
        if _is_binomial(kernel):
            if variable["data_type"] != "integer" or not _domain_is_count(variable["support"]):
                _fail("E-OBS-001", f"/observed_variables/{index}", "raw nonnegative integer counts", variable, stage="fit")
        if _is_intensity(kernel):
            if variable["data_type"] not in {"float", "real"} or not _domain_is_real(variable["support"]):
                _fail(
                    "E-OBS-001", f"/observed_variables/{index}",
                    "continuous positive intensities", variable, stage="fit",
                )
        if tuple(variable["axes"]) != kernel.observed_axes:
            _fail("E-OBS-001", f"/observed_variables/{index}/axes", kernel.observed_axes, variable["axes"], stage="fit")
        try:
            if not compatible(variable["unit"], kernel.observed_unit):
                _fail("E-UNIT-001", f"/observed_variables/{index}/unit", kernel.observed_unit, variable["unit"], stage="fit")
        except (UnitParseError, TypeError, ValueError) as exc:
            _fail("E-UNIT-001", f"/observed_variables/{index}/unit", "a recognised compatible unit", variable["unit"], stage="fit", remedy=str(exc))

    if _is_intensity(kernel):
        likelihood = spec.likelihood
        if (
            not isinstance(likelihood, Mapping)
            or likelihood.get("family") != _INTENSITY_FAMILY
            or not _domain_is_real(likelihood.get("support"))
        ):
            _fail(
                "E-OBS-001", "/likelihood",
                f"conditional {_INTENSITY_FAMILY} with positive_real support", likelihood, stage="fit",
            )
        return DataBinding(problem, spec, kernel, problem.model.model_digest, spec.dataset_ref)
    family = _count_family(kernel)
    likelihood = spec.likelihood
    if not isinstance(likelihood, Mapping) or likelihood.get("family") != family or not _domain_is_count(likelihood.get("support")):
        _fail(
            "E-OBS-001", "/likelihood", f"conditional {family} with nonnegative_integer support",
            likelihood, stage="fit",
        )
    return DataBinding(problem, spec, kernel, problem.model.model_digest, spec.dataset_ref)


__all__ = [
    "DataBinding",
    "IntensitySample",
    "LogProb",
    "ObservationSample",
    "attach_observation_data",
    "bind_observation",
    "binomial_thinning_kernel",
    "log_prob",
    "lognormal_intensity_kernel",
    "simulation_summary",
    "validate_intensity_observation",
    "negative_binomial_count_kernel",
    "observe",
    "observe_intensity",
    "poisson_count_kernel",
]
