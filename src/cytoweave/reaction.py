"""Reaction-centred mathematics shared by discrete and continuous backends.

The only reaction-level source of truth is ``(S, a)``: columns of ``S`` are
state changes in ``model.channel_order`` and propensities are evaluated from
each channel's :class:`cytoweave.rates.RateDAG`.  Exact count rates and explicitly
selected continuous extensions are never mixed implicitly.

This module does not simulate trajectories, truncate CLE states, renormalise a
truncated CME, or claim whole-model conservation from ``C @ S == 0`` alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import numbers
from typing import Any, Callable, NoReturn

import numpy as np

from . import rates
from .errors import ContractError, contract_error
from .specs import ModelSpec, ReactionSpec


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
        blocking_scope="run" if stage == "run" else "model",
        remedy=remedy,
    )


def _token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _finite_scalar(value: Any, path: str) -> float:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value))
    result = float(value)
    if not math.isfinite(result):
        _fail("E-NUM-001", path, "a finite real scalar", repr(value))
    return result


def _float_array(
    value: Any,
    path: str,
    *,
    ndim: int,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Convert only real numeric arrays, without broadcasting or axis guesses."""

    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise contract_error(
            "E-NUM-001", path, f"a real numeric rank-{ndim} array", repr(value),
            stage="run", blocking_scope="run",
        ) from exc
    if raw.ndim != ndim or (shape is not None and raw.shape != shape):
        expected = f"shape {shape}" if shape is not None else f"rank {ndim}"
        _fail("E-NUM-001", path, expected, raw.shape)
    for item in raw.flat:
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            _fail("E-NUM-001", path, "only real numeric entries (not booleans)", repr(item))
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise contract_error(
            "E-NUM-001", path, "float64-representable real entries", repr(value),
            stage="run", blocking_scope="run",
        ) from exc
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", path, "finite real entries", repr(value))
    return result


def _mapping(value: Any, path: str, *, optional: bool = False) -> Mapping[str, Any] | None:
    if value is None and optional:
        return None
    if not isinstance(value, Mapping):
        _fail("E-SCHEMA-001", path, "an explicit mapping" + (" or None" if optional else ""), type(value).__name__)
    return value


def _continuous_flag(value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        _fail("E-APPROX-001", "/continuous", "an explicit boolean", value)
    return bool(value)


def _state_axis(model: ModelSpec) -> tuple[str, ...]:
    if not isinstance(model, ModelSpec):
        _fail("E-SCHEMA-001", "/model", "a ModelSpec", type(model).__name__, stage="model")
    order = tuple(model.state_order)
    if len(set(order)) != len(order):
        _fail("E-REF-001", "/model/state_order", "unique state IDs", order, stage="model")
    declared = {variable.id for variable in model.variables}
    missing = [name for name in order if name not in declared]
    if missing:
        _fail("E-REF-001", "/model/state_order", "declared variable IDs", missing, stage="model")
    return order


def _reaction_channels(model: ModelSpec) -> tuple[ReactionSpec, ...]:
    _state_axis(model)
    from .mechanism import check_model
    try:
        check_model(model)
    except ValueError as exc:
        _fail("E-CLAIM-001", "/model/provenance/mechanism_policy",
              "explicit mechanism policy v1", str(exc), stage="model")
    by_id: dict[str, ReactionSpec] = {}
    for index, channel in enumerate(model.channels):
        if not isinstance(channel, ReactionSpec):
            _fail(
                "E-CAP-001",
                f"/model/channels/{index}",
                "ReactionSpec channels in the reaction mathematics core",
                type(channel).__name__,
                stage="model",
                object_ref=getattr(channel, "id", None),
                remedy="Compile regulation or unknown-term contributions with their own capability.",
            )
        if channel.id in by_id:
            _fail("E-REF-001", f"/model/channels/{index}/id", "unique channel IDs", channel.id, stage="model")
        by_id[channel.id] = channel
    order = tuple(model.channel_order)
    if len(set(order)) != len(order) or len(order) != len(by_id) or set(order) != set(by_id):
        _fail(
            "E-REF-001",
            "/model/channel_order",
            "every declared ReactionSpec ID exactly once",
            order,
            stage="model",
        )
    return tuple(by_id[channel_id] for channel_id in order)


def state_change_matrix(model: ModelSpec) -> np.ndarray:
    """Return the integer matrix ``S[N, M] = products - reactants``.

    Rows follow ``model.state_order`` and columns follow ``model.channel_order``.
    Non-reaction channels are rejected explicitly rather than silently omitted.
    """

    state_order = _state_axis(model)
    channels = _reaction_channels(model)
    state_index = {name: index for index, name in enumerate(state_order)}
    result = np.zeros((len(state_order), len(channels)), dtype=np.int64)
    for column, channel in enumerate(channels):
        for field_name, stoichiometry, sign in (
            ("reactants", channel.reactants, -1),
            ("products", channel.products, 1),
        ):
            if not isinstance(stoichiometry, Mapping):
                _fail(
                    "E-SCHEMA-001", f"/model/channels/{column}/{field_name}",
                    "a variable-ID to non-negative-integer mapping", type(stoichiometry).__name__,
                    stage="model", object_ref=channel.id,
                )
            for name, coefficient in stoichiometry.items():
                path = f"/model/channels/{column}/{field_name}/{_token(name)}"
                if name not in state_index:
                    _fail("E-REF-001", path, "a variable in model.state_order", name, stage="model")
                if isinstance(coefficient, bool) or not isinstance(coefficient, numbers.Integral) or coefficient < 0:
                    _fail("E-STATE-001", path, "a non-negative integer coefficient", coefficient, stage="model")
                result[state_index[name], column] += sign * int(coefficient)
    return result


def _state_vector(
    model: ModelSpec,
    x: Any,
    *,
    continuous: bool,
    path: str = "/x",
) -> np.ndarray:
    order = _state_axis(model)
    if isinstance(x, Mapping):
        unknown = set(x) - set(order)
        missing = set(order) - set(x)
        if unknown or missing:
            _fail(
                "E-REF-001", path, "exactly the model.state_order keys",
                {"missing": sorted(missing), "unknown": sorted(unknown)},
            )
        values = [_finite_scalar(x[name], f"{path}/{_token(name)}") for name in order]
        vector = np.asarray(values, dtype=float)
    else:
        vector = _float_array(x, path, ndim=1, shape=(len(order),))
    if np.any(vector < 0):
        _fail("E-STATE-001", path, "finite non-negative state entries", vector)
    if not continuous and not np.all(vector == np.floor(vector)):
        _fail("E-STATE-001", path, "integer count states in discrete evaluation", vector)
    return vector


def _state_mapping(model: ModelSpec, vector: np.ndarray) -> dict[str, float]:
    return dict(zip(model.state_order, (float(item) for item in vector)))


def _environment(
    theta: Any,
    t: Any,
    context: Any,
    u: Any,
) -> tuple[Mapping[str, Any], float, Mapping[str, Any] | None, Mapping[str, Any] | None]:
    parameters = _mapping(theta, "/theta")
    time_value = _finite_scalar(t, "/t")
    context_value = _mapping(context, "/context", optional=True)
    inputs = _mapping(u, "/u", optional=True)
    return parameters, time_value, context_value, inputs


def propensities(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = False,
) -> np.ndarray:
    """Return propensities ``a[M]`` in fixed channel order.

    ``x`` is either a rank-one sequence in ``state_order`` or a mapping with
    exactly those keys.  In discrete mode every state must be a non-negative
    integer.  A finite non-negative rate whose event would leave the non-negative
    count domain is masked to zero.  Negative and non-finite rates remain errors;
    they are never hidden by that event mask.
    """

    continuous_value = _continuous_flag(continuous)
    channels = _reaction_channels(model)
    matrix = state_change_matrix(model)
    vector = _state_vector(model, x, continuous=continuous_value)
    state = _state_mapping(model, vector)
    parameters, time_value, context_value, inputs = _environment(theta, t, context, u)
    result = np.zeros(len(channels), dtype=float)
    for index, channel in enumerate(channels):
        value = rates.evaluate(
            channel.rate_dag,
            state,
            parameters,
            time=time_value,
            inputs=inputs,
            context=context_value,
            continuous=continuous_value,
        )
        rate = _finite_scalar(value, f"/a/{index}")
        if rate < 0:
            _fail("E-STATE-001", f"/a/{index}", "a non-negative propensity", rate, object_ref=channel.id)
        if not continuous_value and np.any(vector + matrix[:, index] < 0):
            rate = 0.0
        result[index] = rate
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/a", "finite propensities", result)
    return result


def propensity_jacobian(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = True,
) -> np.ndarray:
    """Return ``∂a/∂x[M, N]`` using only the explicit continuous extension.

    Derivatives are analytic derivatives supplied by :func:`rates.jacobian`;
    discrete event masks and discrete mass action are not finite-differenced.
    """

    if not _continuous_flag(continuous):
        _fail(
            "E-APPROX-001", "/continuous", "continuous=True for propensity differentiation",
            False, remedy="Use exact discrete events or explicitly request the continuous extension.",
        )
    channels = _reaction_channels(model)
    vector = _state_vector(model, x, continuous=True)
    state = _state_mapping(model, vector)
    parameters, time_value, context_value, inputs = _environment(theta, t, context, u)
    result = np.zeros((len(channels), len(model.state_order)), dtype=float)
    for index, channel in enumerate(channels):
        if not isinstance(channel.rate_dag, rates.RateDAG):
            _fail("E-SCHEMA-001", f"/model/channels/{index}/rate_dag", "a RateDAG", type(channel.rate_dag).__name__)
        declared_states = {
            node.params["name"] for node in channel.rate_dag.nodes if node.op == "state"
        }
        # rates.jacobian accepts only variables declared by that particular DAG.
        # Model states absent from it have identically zero partial derivatives.
        columns = tuple(
            position for position, name in enumerate(model.state_order) if name in declared_states
        )
        variable_order = tuple(f"state:{model.state_order[position]}" for position in columns)
        derivatives = rates.jacobian(
            channel.rate_dag,
            state,
            parameters,
            variable_order,
            time=time_value,
            inputs=inputs,
            context=context_value,
            continuous=True,
        )
        if columns:
            result[index, list(columns)] = derivatives
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/propensity_jacobian", "finite derivatives", result)
    return result


def propensity_parameter_jacobian(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    parameter_order: Iterable[str],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    *,
    continuous: bool = True,
) -> np.ndarray:
    """Return ``∂a/∂theta[M, P]`` in an explicit parameter order.

    Derivatives come from the same analytic dual-number rate evaluator as state
    Jacobians.  Parameters absent from a channel have exactly zero columns;
    discrete mass action is never differentiated without its declared continuous
    extension.
    """

    if not _continuous_flag(continuous):
        _fail(
            "E-APPROX-001", "/continuous", "continuous=True for parameter differentiation",
            False, remedy="Use the declared continuous rate extension, not discrete finite differences.",
        )
    order = tuple(parameter_order)
    declared_parameters = {item.id for item in model.parameters}
    if not order or len(set(order)) != len(order) or any(name not in declared_parameters for name in order):
        _fail(
            "E-REF-001", "/parameter_order", "unique declared model parameter IDs", order,
            stage="model",
        )
    channels = _reaction_channels(model)
    vector = _state_vector(model, x, continuous=True)
    state = _state_mapping(model, vector)
    parameters, time_value, context_value, inputs = _environment(theta, t, context, u)
    result = np.zeros((len(channels), len(order)), dtype=float)
    for index, channel in enumerate(channels):
        if not isinstance(channel.rate_dag, rates.RateDAG):
            _fail("E-SCHEMA-001", f"/model/channels/{index}/rate_dag", "a RateDAG", type(channel.rate_dag).__name__)
        channel_parameters = {
            node.params["name"] for node in channel.rate_dag.nodes if node.op == "parameter"
        }
        for node in channel.rate_dag.nodes:
            if node.op in {"hill_activate", "hill_repress"}:
                channel_parameters.update(
                    node.params[key] for key in ("K", "n", "V") if isinstance(node.params[key], str)
                )
            elif node.op == "mass_action":
                channel_parameters.add(node.params["rate_constant"])
        columns = tuple(position for position, name in enumerate(order) if name in channel_parameters)
        if not columns:
            continue
        derivatives = rates.jacobian(
            channel.rate_dag,
            state,
            parameters,
            tuple(f"parameter:{order[position]}" for position in columns),
            time=time_value,
            inputs=inputs,
            context=context_value,
            continuous=True,
        )
        result[index, list(columns)] = derivatives
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/propensity_parameter_jacobian", "finite derivatives", result)
    return result


def drift_jacobian(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = True,
) -> np.ndarray:
    """Return the continuous reaction-drift Jacobian ``S @ ∂a/∂x[N, N]``."""

    matrix = state_change_matrix(model)
    derivatives = propensity_jacobian(model, x, theta, t, context, u, continuous)
    result = matrix @ derivatives
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/drift_jacobian", "a finite N by N matrix", result)
    return result


def _phi_value(phi: Callable[[np.ndarray], Any], state: np.ndarray, path: str) -> float:
    try:
        value = phi(state.copy())
    except ContractError:
        raise
    except Exception as exc:
        raise contract_error(
            "E-CAP-001", path, "a scalar test function defined on every legal state accessed",
            str(exc), stage="run", blocking_scope="run",
        ) from exc
    return _finite_scalar(value, path)


def jump_generator_apply(
    model: ModelSpec,
    phi: Callable[[np.ndarray], Any],
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
) -> float:
    """Apply ``sum_j a_j (phi(x + nu_j) - phi(x))`` to a count state.

    ``phi`` receives a one-dimensional NumPy array in ``state_order``.  Zero-rate
    channels are skipped before evaluating a successor, and illegal successors
    are never passed to ``phi``.
    """

    if not callable(phi):
        _fail("E-CAP-001", "/phi", "a callable scalar test function", type(phi).__name__)
    vector = _state_vector(model, x, continuous=False)
    matrix = state_change_matrix(model)
    intensities = propensities(model, vector, theta, t, context, u, continuous=False)
    base = _phi_value(phi, vector, "/phi(x)")
    terms: list[float] = []
    for index, intensity in enumerate(intensities):
        if intensity == 0:
            continue
        successor = vector + matrix[:, index]
        # propensities has already masked this case.  Keep the guard adjacent to
        # the callback so no future rate implementation can violate the domain.
        if np.any(successor < 0):
            continue
        after = _phi_value(phi, successor, f"/phi(successor)/{index}")
        terms.append(float(intensity) * (after - base))
    result = math.fsum(terms)
    if not math.isfinite(result):
        _fail("E-NUM-001", "/jump_generator", "a finite scalar", result)
    return float(result)


def flow_generator_apply(drift: Any, gradient: Any) -> float:
    """Return ``b · grad(phi)`` for explicit rank-one arrays of equal length."""

    b = _float_array(drift, "/drift", ndim=1)
    grad = _float_array(gradient, "/gradient", ndim=1, shape=b.shape)
    result = float(np.dot(b, grad))
    if not math.isfinite(result):
        _fail("E-NUM-001", "/flow_generator", "a finite scalar", result)
    return result


def diffusion_generator_apply(noise_matrix: Any, hessian: Any) -> float:
    """Return ``1/2 * (G G^T) : Hessian(phi)``.

    ``G`` has explicit axes ``[state, noise]`` and the Hessian has axes
    ``[state_i, state_j]``.  The one-half belongs to this generator, not to the
    separately returned quadratic-variation matrix ``G G^T``.
    """

    noise = _float_array(noise_matrix, "/G", ndim=2)
    second = _float_array(hessian, "/hessian", ndim=2, shape=(noise.shape[0], noise.shape[0]))
    diffusion = noise @ noise.T
    if not np.all(np.isfinite(diffusion)):
        _fail("E-NUM-001", "/diffusion", "finite G @ G.T entries", diffusion)
    result = 0.5 * float(np.sum(diffusion * second))
    if not math.isfinite(result):
        _fail("E-NUM-001", "/diffusion_generator", "a finite scalar", result)
    return result


def reaction_drift(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = True,
) -> np.ndarray:
    """Return ``S @ a`` from the same reaction core used by CLE and CME."""

    matrix = state_change_matrix(model)
    intensities = propensities(model, x, theta, t, context, u, continuous)
    result = matrix @ intensities
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/reaction_drift", "finite drift entries", result)
    return result


def reaction_noise_matrix(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = True,
) -> np.ndarray:
    """Return count-scale CLE noise ``G = S diag(sqrt(a))``, axes ``[N, M]``.

    No volume scaling, clipping, reflecting boundary or integer-preservation
    claim is added here.  Continuous CLE use should select ``continuous=True``.
    """

    matrix = state_change_matrix(model)
    intensities = propensities(model, x, theta, t, context, u, continuous)
    result = matrix * np.sqrt(intensities)[np.newaxis, :]
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/reaction_noise_matrix", "finite noise amplitudes", result)
    return result


def reaction_diffusion(
    model: ModelSpec,
    x: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
    continuous: bool = True,
) -> np.ndarray:
    """Return the unit-time quadratic variation ``G G^T`` without a factor 1/2."""

    noise = reaction_noise_matrix(model, x, theta, t, context, u, continuous)
    result = noise @ noise.T
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/reaction_diffusion", "finite diffusion entries", result)
    return result


def stratonovich_to_ito(drift: Any, G: Any, jacobian_G: Any) -> np.ndarray:
    """Convert Stratonovich drift to Itô drift with explicit tensor axes.

    ``jacobian_G[i, j, k] = ∂_j G[i, k]``.  The implemented correction is
    ``bI_i = bS_i + 1/2 sum_{j,k} G[j,k] * jacobian_G[i,j,k]``.
    """

    b = _float_array(drift, "/drift", ndim=1)
    noise = _float_array(G, "/G", ndim=2)
    derivative = _float_array(
        jacobian_G, "/jacobian_G", ndim=3,
        shape=(noise.shape[0], noise.shape[0], noise.shape[1]),
    )
    if noise.shape[0] != b.shape[0]:
        _fail("E-NUM-001", "/G", f"{b.shape[0]} state rows", noise.shape)
    correction = np.einsum("jk,ijk->i", noise, derivative)
    result = b + 0.5 * correction
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/drift_ito", "finite Ito drift entries", result)
    return result


def box_muller(u1: Any, u2: Any) -> tuple[float, float]:
    """Transform ``u1 in (0,1]``, ``u2 in [0,1)`` to two standard normals."""

    first = _finite_scalar(u1, "/u1")
    second = _finite_scalar(u2, "/u2")
    if not 0 < first <= 1:
        _fail("E-STATE-001", "/u1", "0 < u1 <= 1", first)
    if not 0 <= second < 1:
        _fail("E-STATE-001", "/u2", "0 <= u2 < 1", second)
    radius = math.sqrt(-2.0 * math.log(first))
    angle = 2.0 * math.pi * second
    return radius * math.cos(angle), radius * math.sin(angle)


def brownian_increment(dt: Any, rng: np.random.Generator, K: int = 1) -> np.ndarray:
    """Return a length-``K`` increment with mean zero and covariance ``dt*I``.

    A fresh, identically seeded :class:`numpy.random.Generator` replays the same
    values.  ``dt == 0`` returns zeros without consuming random numbers.
    """

    step = _finite_scalar(dt, "/dt")
    if step < 0:
        _fail("E-STATE-001", "/dt", "dt >= 0", step)
    if isinstance(K, bool) or not isinstance(K, numbers.Integral) or K <= 0:
        _fail("E-NUM-001", "/K", "a positive integer noise-axis length", K)
    if not isinstance(rng, np.random.Generator):
        _fail("E-CAP-001", "/rng", "an explicit numpy.random.Generator", type(rng).__name__)
    size = int(K)
    if step == 0:
        return np.zeros(size, dtype=float)
    result = math.sqrt(step) * rng.standard_normal(size)
    if not np.all(np.isfinite(result)):
        _fail("E-NUM-001", "/dW", "finite Brownian increments", result)
    return result


def _finite_states(
    model: ModelSpec,
    states: Any,
) -> tuple[tuple[np.ndarray, ...], dict[tuple[float, ...], int]]:
    if isinstance(states, Mapping) or isinstance(states, (str, bytes, bytearray)):
        _fail("E-SCHEMA-001", "/states", "an iterable of explicit state vectors or mappings", type(states).__name__)
    try:
        supplied = tuple(states)
    except TypeError as exc:
        raise contract_error(
            "E-SCHEMA-001", "/states", "an iterable of explicit states", repr(states),
            stage="run", blocking_scope="run",
        ) from exc
    vectors: list[np.ndarray] = []
    index: dict[tuple[float, ...], int] = {}
    for position, state in enumerate(supplied):
        vector = _state_vector(model, state, continuous=False, path=f"/states/{position}")
        key = tuple(float(item) for item in vector)
        if key in index:
            _fail("E-STATE-001", f"/states/{position}", "a state unique in the finite support", key)
        index[key] = len(vectors)
        vectors.append(vector)
    return tuple(vectors), index


def _probabilities(probabilities: Any, size: int) -> np.ndarray:
    values = _float_array(probabilities, "/probabilities", ndim=1, shape=(size,))
    if np.any(values < 0):
        _fail("E-STATE-001", "/probabilities", "non-negative probability masses", values)
    return values


def _cme_compute(
    model: ModelSpec,
    states: Any,
    probabilities: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None,
    u: Mapping[str, Any] | None,
) -> tuple[np.ndarray, float]:
    vectors, state_index = _finite_states(model, states)
    masses = _probabilities(probabilities, len(vectors))
    matrix = state_change_matrix(model)
    dp = np.zeros(len(vectors), dtype=float)
    boundary_outflow = 0.0
    for source_index, source in enumerate(vectors):
        intensities = propensities(model, source, theta, t, context, u, continuous=False)
        source_mass = float(masses[source_index])
        if source_mass == 0:
            continue
        dp[source_index] -= source_mass * math.fsum(float(item) for item in intensities)
        for channel_index, intensity in enumerate(intensities):
            flux = source_mass * float(intensity)
            if flux == 0:
                continue
            successor = source + matrix[:, channel_index]
            # A positive intensity implies a legal successor by construction.
            if np.any(successor < 0):
                continue
            target_index = state_index.get(tuple(float(item) for item in successor))
            if target_index is None:
                # This is explicit truncation/absorbing mass loss.  The source
                # outflow remains in dp and no renormalisation is performed.
                boundary_outflow += flux
            else:
                dp[target_index] += flux
    if not np.all(np.isfinite(dp)) or not math.isfinite(boundary_outflow):
        _fail("E-NUM-001", "/cme_residual", "finite probability rates and boundary outflow", dp)
    return dp, float(boundary_outflow)


def cme_residual(
    model: ModelSpec,
    states: Any,
    probabilities: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return CME inflow minus outflow on an explicit finite state sequence.

    States must be unique non-negative integer vectors and ``probabilities`` is
    a separate rank-one axis of the same length.  Illegal predecessors contribute
    no inflow because their source event intensity is zero.  A zero-increment
    event contributes equal self-inflow and self-outflow.

    For a truncated support, outflow to an unlisted legal successor is retained
    as source loss while no outside probability is invented.  Thus ``sum(dp)``
    can be negative; this function never silently renormalises the input or
    residual.  Use :func:`cme_boundary_outflow` to report that truncation term.
    """

    return _cme_compute(model, states, probabilities, theta, t, context, u)[0]


def cme_boundary_outflow(
    model: ModelSpec,
    states: Any,
    probabilities: Any,
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
) -> float:
    """Return probability mass rate from listed states to unlisted legal states."""

    return _cme_compute(model, states, probabilities, theta, t, context, u)[1]


def cme_test_function_pairing(
    model: ModelSpec,
    states: Any,
    probabilities: Any,
    phi: Callable[[np.ndarray], Any],
    theta: Mapping[str, Any],
    t: Any,
    context: Mapping[str, Any] | None = None,
    u: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Return ``(sum p L phi, sum phi dp)`` for adjoint-pairing checks.

    The two values agree on support closed under every positive-rate event.  On
    truncated support their difference includes boundary test-function terms;
    equality must not be forced by renormalisation.  ``phi`` must therefore be
    defined on every legal successor accessed by the jump generator.
    """

    vectors, _ = _finite_states(model, states)
    masses = _probabilities(probabilities, len(vectors))
    generator_terms = []
    for state, mass in zip(vectors, masses):
        if mass == 0:
            continue
        applied = jump_generator_apply(model, phi, state, theta, t, context, u)
        generator_terms.append(float(mass) * applied)
    generator_expectation = math.fsum(generator_terms)
    dp = cme_residual(model, vectors, masses, theta, t, context, u)
    phi_values = np.asarray(
        [_phi_value(phi, state, f"/phi(states)/{index}") for index, state in enumerate(vectors)],
        dtype=float,
    )
    adjoint = float(np.dot(dp, phi_values))
    if not math.isfinite(generator_expectation) or not math.isfinite(adjoint):
        _fail("E-NUM-001", "/cme_test_function_pairing", "finite pairing values", (generator_expectation, adjoint))
    return generator_expectation, adjoint


def mass_action_channels(
    reactions: Iterable[Mapping[str, Any]],
    *,
    form: str = "combinatorial",
) -> tuple[ReactionSpec, ...]:
    """Construct a small ordered tuple of mass-action :class:`ReactionSpec`.

    Each definition is an explicit mapping with exactly ``id``, ``reactants``,
    ``products`` and ``rate_constant``.  Reactant/product maps use variable IDs;
    ``rate_constant`` names the parameter bound later in ``theta``.  Exact
    combinatorial and declared power-law forms are delegated to
    :func:`rates.mass_action`; no model variables or parameters are invented.
    """

    if isinstance(reactions, Mapping) or isinstance(reactions, (str, bytes, bytearray)):
        _fail("E-SCHEMA-001", "/reactions", "an iterable of reaction-definition mappings", type(reactions).__name__, stage="model")
    try:
        definitions = tuple(reactions)
    except TypeError as exc:
        raise contract_error(
            "E-SCHEMA-001", "/reactions", "an iterable of reaction-definition mappings", repr(reactions),
            stage="model", blocking_scope="model",
        ) from exc
    required = {"id", "reactants", "products", "rate_constant"}
    result: list[ReactionSpec] = []
    seen: set[str] = set()
    for index, definition in enumerate(definitions):
        path = f"/reactions/{index}"
        if not isinstance(definition, Mapping) or set(definition) != required:
            _fail("E-SCHEMA-001", path, f"exactly the keys {sorted(required)}", definition, stage="model")
        channel_id = definition["id"]
        if not isinstance(channel_id, str) or not channel_id or channel_id in seen:
            _fail("E-REF-001", path + "/id", "a unique non-empty string channel ID", channel_id, stage="model")
        reactants = definition["reactants"]
        products = definition["products"]
        if not isinstance(reactants, Mapping) or not isinstance(products, Mapping):
            _fail("E-SCHEMA-001", path, "reactant and product mappings", definition, stage="model")
        rate_constant = definition["rate_constant"]
        if not isinstance(rate_constant, str) or not rate_constant:
            _fail("E-REF-001", path + "/rate_constant", "a non-empty parameter name", rate_constant, stage="model")
        dag = rates.mass_action(channel_id + ":rate", reactants, rate_constant, form=form)
        result.append(ReactionSpec(channel_id, reactants, products, dag))
        seen.add(channel_id)
    return tuple(result)


def check_linear_conserved_directions(
    model: ModelSpec,
    C: Any,
    *,
    atol: Any = 1e-12,
) -> np.ndarray:
    """Return one Boolean per row of ``C`` for the reaction check ``C @ S == 0``.

    ``C`` must have explicit axes ``[direction, state]``.  This is only a
    reaction-jump structural check, not a certificate of hard conservation for
    flows, boundaries, events, interventions or other model contributions.
    """

    matrix = state_change_matrix(model)
    directions = _float_array(C, "/C", ndim=2)
    if directions.shape[1] != matrix.shape[0]:
        _fail("E-NUM-001", "/C", f"shape (L, {matrix.shape[0]})", directions.shape)
    tolerance = _finite_scalar(atol, "/atol")
    if tolerance < 0:
        _fail("E-NUM-001", "/atol", "a non-negative absolute tolerance", tolerance)
    residual = directions @ matrix
    if not np.all(np.isfinite(residual)):
        _fail("E-NUM-001", "/CS", "finite conservation residuals", residual)
    return np.all(np.abs(residual) <= tolerance, axis=1)


__all__ = [
    "box_muller",
    "brownian_increment",
    "check_linear_conserved_directions",
    "cme_boundary_outflow",
    "cme_residual",
    "cme_test_function_pairing",
    "diffusion_generator_apply",
    "drift_jacobian",
    "flow_generator_apply",
    "jump_generator_apply",
    "mass_action_channels",
    "propensities",
    "propensity_jacobian",
    "propensity_parameter_jacobian",
    "reaction_diffusion",
    "reaction_drift",
    "reaction_noise_matrix",
    "state_change_matrix",
    "stratonovich_to_ito",
]
