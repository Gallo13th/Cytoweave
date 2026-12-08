"""Mechanical checks shared by the count and intensity omics/data routes.

The two modalities keep deliberately separate evidence semantics: count data
uses integer UMI/read counts and a discrete likelihood, intensity data uses
censored continuous values and a lognormal likelihood.  Each owning module keeps
its own statistic set, censoring policy, probability model and public return
types; none of that is unified here.

Only the mechanical layer is shared:

* user-scale validation and conversion (finite positive scalar or array);
* per-statistic selection from an optional mapping;
* reduction-axis resolution and validation;
* missing-reason validation against an explicit missing mask;
* observed-variable type and semantics checks against an explicit policy;
* the descriptive-statistic unit formula;
* cached-likelihood evidence verification;
* construction of the observation-only readiness report.

Every helper takes the caller's diagnostic constructor as an explicit ``fail``
parameter, so the emitted code, path, stage and remedy stay owned by the module
that raised the error.  A helper never invents a diagnostic of its own; it only
calls ``fail`` and returns plain data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NoReturn

import numpy as np

from ._numeric import representable_scalar_or_array
from .observation import simulation_summary
from .specs import stable_digest


#: A diagnostic constructor supplied by the calling module (keyword-callable).
Fail = Callable[..., NoReturn]


def validate_scale(scale: Any, shape: tuple[int, ...], *, fail: Fail) -> Any:
    """Return a finite positive scalar or a finite positive array of ``shape``.

    Report float-unrepresentable scales (e.g. ``10**400``) instead of leaking
    ``np.asarray(..., dtype=float)``'s ``OverflowError``; NaN/Inf keep the
    explicit finite-positive diagnostics in the caller.
    """

    if not np.all(representable_scalar_or_array(scale, allow_non_finite=True)):
        fail(
            path="/scale", expected="a finite positive scalar or array of representable floats",
            actual=scale, code="E-NUM-001",
        )
    array = np.asarray(scale, dtype=float)
    if array.ndim == 0:
        value = float(array)
        if not np.isfinite(value) or value <= 0:
            fail(path="/scale", expected="a finite positive scalar", actual=scale, code="E-NUM-001")
        return value
    if array.shape != shape or not np.all(np.isfinite(array)) or np.any(array <= 0):
        fail(
            path="/scale", expected=f"a finite positive scalar or array with shape {shape}",
            actual=scale, code="E-NUM-001",
        )
    return array


def select_per_statistic(value: Any, statistic: str, name: str, *, fail: Fail) -> Any:
    """Return ``value`` itself or its explicit ``statistic`` entry."""

    if isinstance(value, Mapping):
        if statistic not in value:
            fail(
                path=f"/{name}",
                expected=f"an entry for every requested statistic; missing {statistic!r}",
                actual=value,
            )
        return value[statistic]
    return value


def resolve_reduce_axes(
    available: tuple[str, ...],
    axes: Sequence[str] | None,
    *,
    default: tuple[str, ...] | None = None,
    missing_expected: str = "an explicitly declared reduction axis",
    missing_remedy: str = "",
    fail: Fail,
) -> tuple[str, ...]:
    """Resolve an optional declared reduction to unique data axes.

    ``default`` is the caller's modality-specific inference (for count data, the
    declared cell axis); a modality without such a rule passes ``None`` and its
    own ``missing_expected``/``missing_remedy``.
    """

    if axes is None:
        if default is None:
            fail(path="/reduce_axes", expected=missing_expected, actual=None, remedy=missing_remedy)
        selected = default
    elif isinstance(axes, (str, bytes)):
        fail(path="/reduce_axes", expected="a sequence of declared data axis names", actual=axes)
    else:
        selected = tuple(axes)
    if not selected or len(set(selected)) != len(selected) or any(axis not in available for axis in selected):
        fail(path="/reduce_axes", expected="unique declared data axis names", actual=selected)
    return selected


def validate_missing_reasons(
    arrays: Mapping[str, np.ndarray], missing: np.ndarray, *, fail: Fail,
) -> tuple[str, ...]:
    """Return the ordered unique reasons attached to explicitly masked elements."""

    if "missing_reason" not in arrays:
        if np.any(missing):
            fail(
                code="E-SCHEMA-001", path="/missing_reason",
                expected="a reason for every explicitly masked element", actual="missing",
            )
        return ()
    raw = arrays["missing_reason"]
    if raw.dtype.kind != "U" or not (raw.ndim == 0 or raw.shape == missing.shape):
        fail(
            code="E-SCHEMA-001", path="/missing_reason",
            expected="a scalar Unicode reason or a Unicode array with missing_mask shape",
            actual={"shape": raw.shape, "dtype": raw.dtype.str},
        )
    if raw.ndim == 0:
        reason = str(raw.item()).strip()
        if np.any(missing) and not reason:
            fail(
                code="E-SCHEMA-001", path="/missing_reason",
                expected="a non-empty reason for masked elements", actual=reason,
            )
        return (reason,) if reason and np.any(missing) else ()
    reasons = raw[missing]
    if reasons.size and any(not str(item).strip() for item in reasons.tolist()):
        fail(
            code="E-SCHEMA-001", path="/missing_reason",
            expected="a non-empty reason at every masked element", actual="empty reason",
        )
    return tuple(dict.fromkeys(str(item).strip() for item in reasons.tolist()))


def validate_observed_variables(
    binding: Any,
    semantics: str,
    *,
    allowed_semantics: frozenset[str],
    rejects_variable: Callable[[Mapping[str, Any]], bool],
    variable_expected: str,
    semantics_remedy: str,
    fail: Fail,
) -> None:
    """Check one semantics value and every bound observed-variable declaration.

    ``rejects_variable`` is the caller's modality-specific type/support policy
    (integer support for counts, floating data types for intensities), so this
    helper only orders the checks and owns no data-type opinion.
    """

    if semantics not in allowed_semantics:
        fail(
            code="E-OBS-001", path="/semantics",
            expected=f"one of {sorted(allowed_semantics)}", actual=semantics,
        )
    for index, variable in enumerate(binding.observation_spec.observed_variables):
        if rejects_variable(variable):
            fail(
                code="E-OBS-001", path=f"/observed_variables/{index}",
                expected=variable_expected, actual=variable,
            )
        if variable.get("semantics") != semantics:
            fail(
                code="E-REF-001", path=f"/observed_variables/{index}/semantics",
                expected=semantics, actual=variable.get("semantics"), remedy=semantics_remedy,
            )


def statistic_unit(dataset: Any, statistic: str) -> str:
    """Return the declared unit of one descriptive statistic."""

    if statistic == "mean":
        return dataset.unit
    if statistic == "variance":
        return f"{dataset.unit}^2"
    return "1"


def verify_cached_likelihood(
    binding: Any,
    dataset: Any,
    likelihood: Any,
    simulation: Any,
    allowed_problem_digests: set[str],
    *,
    fail: Fail,
) -> None:
    """Refuse a cached LogProb that is not bound to the current evidence."""

    evidence = dict(likelihood.evidence)
    required = ("dataset_sha256", "observation_spec_digest", "problem_digest", "simulation_digest")
    missing = sorted(key for key in required if not evidence.get(key))
    if missing:
        fail(
            path="/likelihood/evidence", expected=f"a LogProb bound to {list(required)}", actual=missing,
            code="E-REF-001", stage="fit",
            remedy="Recompute the likelihood with log_prob; an unbound cached record cannot be reused.",
        )
    if evidence["dataset_sha256"] != dataset.file_sha256:
        fail(
            path="/likelihood/evidence/dataset_sha256", expected=dataset.file_sha256,
            actual=evidence["dataset_sha256"], code="E-REF-001", stage="fit",
            remedy="A cached likelihood belongs to one dataset only.",
        )
    if evidence["observation_spec_digest"] != binding.observation_spec_digest:
        fail(
            path="/likelihood/evidence/observation_spec_digest", expected=binding.observation_spec_digest,
            actual=evidence["observation_spec_digest"], code="E-REF-001", stage="fit",
            remedy="A cached likelihood belongs to one observation design only.",
        )
    if evidence["problem_digest"] not in allowed_problem_digests:
        fail(
            path="/likelihood/evidence/problem_digest", expected=sorted(allowed_problem_digests),
            actual=evidence["problem_digest"], code="E-REF-001", stage="fit",
            remedy="A cached likelihood belongs to one problem only.",
        )
    current = simulation_summary(binding.kernel, simulation)
    if stable_digest(current) != stable_digest(likelihood.simulation_summary):
        fail(
            path="/likelihood/evidence/simulation_digest", expected=stable_digest(current),
            actual=stable_digest(likelihood.simulation_summary), code="E-REF-001", stage="fit",
            remedy="The cached likelihood was computed from different latent evidence.",
        )


def observation_readiness(
    readiness_cls: type[Any],
    *,
    time_kind: str,
    n_time_slices: int | None,
    disabled_claims: tuple[str, ...],
) -> Any:
    """Build the observation-only readiness report shared by both loaders."""

    return readiness_cls(
        observation_binding_ready=True,
        simulation_ready=False,
        fit_ready=False,
        identify_ready=False,
        time_kind=time_kind,
        n_time_slices=n_time_slices,
        scope="observation_binding_only",
        disabled_claims=disabled_claims,
    )


__all__ = [
    "Fail",
    "observation_readiness",
    "resolve_reduce_axes",
    "select_per_statistic",
    "statistic_unit",
    "validate_missing_reasons",
    "validate_observed_variables",
    "validate_scale",
    "verify_cached_likelihood",
]
