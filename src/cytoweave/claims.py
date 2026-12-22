"""Claim-level evidence gate: which declared claims may enter testing at all.

A :class:`ClaimRequest` names one claim block and the evidence it requires.
:func:`validate_claims` returns a :class:`ClaimGateReport` that decides, per
claim, whether the declared evidence allows the claim to be tested
(``ALLOW``), whether it may only remain a descriptive statement under an
explicit policy (``LIMIT``), or whether the evidence is insufficient
(``NOT_TESTABLE``).  This is a *gate*, not a verdict: an ``ALLOW`` decision
means "the declared prerequisites are present", never "the claim is true".

Explicit non-claims
-------------------

* A report does **not** prove a mechanism, identify a parameter, or validate a
  biological conclusion.  It only records which declared evidence items are
  present for which claim block.
* A report does **not** run a simulation, fit, posterior check, or any
  numerical procedure.  The module is a pure function over declarations and
  an evidence mapping.
* Compile success is **not** evidence: a successfully compiled problem, an
  observation binding, or a validated model is never accepted as a substitute
  for the evidence names listed below.
* Missing evidence **never** becomes ``ALLOW``.  The strict result is
  ``NOT_TESTABLE``; only an explicit :class:`ClaimPolicy` that permits a
  descriptive-only subset may downgrade that to ``LIMIT``.
* The count/intensity binding adapters only project *declared* structure from
  an existing :class:`~cytoweave.observation.DataBinding`.  A ``True`` value
  means the declaration is present, not that data loading, calibration, or
  identifiability were independently verified.  The adapters do not call,
  change, or bypass any existing validation path or readiness flag.

The evidence vocabulary is closed and versioned.  An unknown evidence name is
a gate-configuration error and raises ``ContractError(E-CLAIM-001)``; it is
never silently treated as missing evidence.  ``E-CLAIM-001`` is the registered
error code for claims that exceed their declared boundary
(``docs/design/data-boundaries.md`` §5.2).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .data import _normalized_claim
from .data import _TIME_KINDS as _DECLARED_TIME_ROLES
from .errors import BlockingScope, FrozenMap, contract_error
from .observation import DataBinding, _count_family, _is_intensity

#: Version of the closed evidence vocabulary and of the report envelope.
EVIDENCE_VOCABULARY_VERSION = "1.0.0"
CLAIM_REPORT_VERSION = "1.0.0"

STATUS_ALLOW = "ALLOW"
STATUS_LIMIT = "LIMIT"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"
CLAIM_STATUSES: tuple[str, ...] = (STATUS_ALLOW, STATUS_LIMIT, STATUS_NOT_TESTABLE)

#: Closed registry of evidence names accepted by this gate.  Each description
#: states what a ``True`` value is allowed to mean; nothing here is a promise
#: that the underlying check passed outside the declaring module.
EVIDENCE_VOCABULARY: Mapping[str, str] = MappingProxyType(
    {
        "time_role": "the observation declares a recognised time-role kind (physical, pseudotime, ordered_sample, untimed)",
        "calibration": "the count observation declares its calibration (capture probability or mean scale/dispersion)",
        "boundary": "the latent support, units, observed axes and observed-variable declaration are present",
        "identifiability": "the observation records an explicit nonidentifiable-claims assessment",
        "mapping_version": "the entity/state map declares a non-empty version",
        "dataset_digest": "the dataset is bound to a non-empty content SHA-256 digest",
        "mechanism_mapping": "a versioned mechanism mapping from intervention targets to channels/parameters is declared",
        "replicate_design": "an explicit replicate/batch sampling design is declared",
        "count_likelihood": "the observation declares a supported count likelihood on the integer support",
        "intensity_calibration": "the intensity observation declares a positive response scale and log-scale noise",
        "context_match": "batch and context keys are declared so independent effects can be checked",
    }
)

EVIDENCE_NAMES: tuple[str, ...] = tuple(sorted(EVIDENCE_VOCABULARY))


def _claim_error(path: str, expected: Any, actual: Any, *, remedy: str = "") -> Exception:
    """Build an ``E-CLAIM-001`` error for a claim-boundary violation."""

    return contract_error(
        "E-CLAIM-001",
        path,
        expected,
        actual,
        stage="claim",
        blocking_scope="claim",
        remedy=remedy,
    )


def _schema_error(path: str, expected: Any, actual: Any) -> Exception:
    """Build an ``E-SCHEMA-001`` error for a malformed gate input object."""

    return contract_error(
        "E-SCHEMA-001",
        path,
        expected,
        actual,
        stage="claim",
        blocking_scope="claim",
    )


def _require_claim_name(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, not {type(value).__name__}")
    name = _normalized_claim(value)
    if not name:
        raise ValueError(f"{field} must be a non-empty claim name")
    return name


def _require_evidence_name(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, not {type(value).__name__}")
    name = value.strip().lower()
    if not name:
        raise ValueError(f"{field} must be a non-empty evidence name")
    return name


def _claim_name_set(value: Any, field: str) -> frozenset[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{field} must be an iterable of claim names, not {type(value).__name__}")
    return frozenset(_require_claim_name(item, field) for item in value)


def _evidence_name_tuple(value: Any, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{field} must be an iterable of evidence names, not {type(value).__name__}")
    names = tuple(_require_evidence_name(item, field) for item in value)
    if len(set(names)) != len(names):
        raise ValueError(f"{field} must not repeat an evidence name")
    return names


def _claim_name_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"intended_claims must be an iterable of claim names, not {type(value).__name__}")
    return tuple(_require_claim_name(item, "intended_claims") for item in value)


@dataclass(frozen=True)
class ClaimRequest:
    """One claim block and the evidence it requires before any testing.

    ``intended_claims`` are the concrete claim names the block would assert
    (normalised like the claim sequences in :mod:`cytoweave.data`).  ``scope``
    is optional declared context (for example a modality or observation ID); it
    is frozen and never interpreted numerically.
    """

    claim_id: str
    required_evidence: tuple[str, ...]
    intended_claims: tuple[str, ...] = ()
    scope: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim_id", _require_claim_name(self.claim_id, "claim_id"))
        object.__setattr__(
            self, "required_evidence", _evidence_name_tuple(self.required_evidence, "required_evidence")
        )
        object.__setattr__(self, "intended_claims", _claim_name_tuple(self.intended_claims))
        if self.scope is not None:
            if not isinstance(self.scope, Mapping):
                raise TypeError(f"scope must be a mapping or None, not {type(self.scope).__name__}")
            if not isinstance(self.scope, FrozenMap):
                object.__setattr__(self, "scope", FrozenMap(self.scope))


@dataclass(frozen=True)
class ClaimDecision:
    """Per-claim gate outcome; ``ALLOW`` never means "the claim passed"."""

    claim_id: str
    status: str
    reasons: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    blocking_scope: str = ""
    claim_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.claim_id, str) or not self.claim_id:
            raise ValueError("claim_id must be a non-empty string")
        if self.status not in CLAIM_STATUSES:
            raise ValueError(f"status must be one of {CLAIM_STATUSES}, not {self.status!r}")
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        object.__setattr__(
            self, "missing_evidence", tuple(sorted(str(item) for item in self.missing_evidence))
        )
        object.__setattr__(self, "claim_ids", tuple(sorted(str(item) for item in self.claim_ids)))
        if self.status == STATUS_ALLOW:
            if self.blocking_scope:
                raise ValueError("an ALLOW decision must not declare a blocking scope")
            if self.missing_evidence:
                raise ValueError("an ALLOW decision must not declare missing evidence")
        else:
            scope = self.blocking_scope or BlockingScope.CLAIM.value
            try:
                BlockingScope(scope)
            except ValueError as exc:  # pragma: no cover - defensive, enum names are fixed
                raise ValueError(f"blocking_scope must be a registered scope, not {scope!r}") from exc
            object.__setattr__(self, "blocking_scope", scope)

    @property
    def allowed(self) -> bool:
        return self.status == STATUS_ALLOW

    @property
    def limited(self) -> bool:
        return self.status == STATUS_LIMIT

    @property
    def not_testable(self) -> bool:
        return self.status == STATUS_NOT_TESTABLE

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe decision data."""

        return {
            "claim_id": self.claim_id,
            "status": self.status,
            "reasons": list(self.reasons),
            "missing_evidence": list(self.missing_evidence),
            "blocking_scope": self.blocking_scope,
            "claim_ids": list(self.claim_ids),
        }


@dataclass(frozen=True)
class ClaimPolicy:
    """Explicit policy limits; nothing is inferred from missing evidence.

    ``nonidentifiable_claims`` declares claim names that cannot be allowed by
    construction (for example ``absolute_molecule_number`` from a single
    snapshot).  ``descriptive_claims`` names the claim blocks or concrete claim
    names for which a missing-evidence request may be reported as a
    descriptive-only ``LIMIT`` instead of ``NOT_TESTABLE``.
    """

    descriptive_claims: frozenset[str] = frozenset()
    nonidentifiable_claims: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "descriptive_claims", _claim_name_set(self.descriptive_claims, "descriptive_claims")
        )
        object.__setattr__(
            self,
            "nonidentifiable_claims",
            _claim_name_set(self.nonidentifiable_claims, "nonidentifiable_claims"),
        )

    def allows_descriptive(self, request: ClaimRequest) -> bool:
        """True only when this policy explicitly covers the request."""

        if request.claim_id in self.descriptive_claims:
            return True
        intended = request.intended_claims
        return bool(intended) and all(name in self.descriptive_claims for name in intended)


DEFAULT_CLAIM_POLICY = ClaimPolicy()


@dataclass(frozen=True)
class ClaimGateReport:
    """Deterministic claim-gate report; ``ok`` is true only if every decision is ALLOW."""

    decisions: tuple[ClaimDecision, ...]
    ok: bool
    blocking_claims: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        decisions = tuple(self.decisions)
        if not all(isinstance(item, ClaimDecision) for item in decisions):
            raise TypeError("decisions must contain ClaimDecision instances")
        decisions = tuple(sorted(decisions, key=lambda item: item.claim_id))
        object.__setattr__(self, "decisions", decisions)
        derived_ok = all(item.status == STATUS_ALLOW for item in decisions)
        if self.ok is not derived_ok:
            raise ValueError("ClaimGateReport.ok must equal (all decisions ALLOW)")
        blocking = tuple(item.claim_id for item in decisions if item.status != STATUS_ALLOW)
        if tuple(self.blocking_claims) != blocking:
            raise ValueError("ClaimGateReport.blocking_claims must list every non-ALLOW claim in order")
        object.__setattr__(self, "blocking_claims", blocking)

    def count(self, status: str) -> int:
        """Number of decisions with ``status``."""

        return sum(1 for item in self.decisions if item.status == status)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe report data; no arrays, mappings, or special floats."""

        return {
            "schema_version": CLAIM_REPORT_VERSION,
            "evidence_vocabulary_version": EVIDENCE_VOCABULARY_VERSION,
            "ok": self.ok,
            "blocking_claims": list(self.blocking_claims),
            "counts": {status: self.count(status) for status in CLAIM_STATUSES},
            "decisions": [item.to_dict() for item in self.decisions],
        }


def _normalize_requests(requests: Any) -> tuple[ClaimRequest, ...]:
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise _schema_error("/requests", "an iterable of claims.ClaimRequest", type(requests).__name__)
    items = tuple(requests)
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, ClaimRequest):
            raise _schema_error(f"/requests/{index}", "claims.ClaimRequest", type(item).__name__)
        if item.claim_id in seen:
            raise _claim_error(
                f"/requests/{index}/claim_id",
                "unique claim IDs",
                item.claim_id,
                remedy="Each claim block must have its own stable claim ID.",
            )
        seen.add(item.claim_id)
        for name in item.required_evidence:
            if name not in EVIDENCE_VOCABULARY:
                raise _claim_error(
                    f"/requests/{index}/required_evidence",
                    "a name from the registered evidence vocabulary",
                    name,
                    remedy="Registered evidence: " + ", ".join(EVIDENCE_NAMES) + ".",
                )
    return items


def _normalize_evidence(evidence: Any) -> dict[str, bool]:
    if not isinstance(evidence, Mapping):
        raise _schema_error("/evidence", "a mapping from evidence name to bool", type(evidence).__name__)
    normalized: dict[str, bool] = {}
    for raw_key, value in evidence.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise _claim_error(
                "/evidence", "a non-empty string evidence name", repr(raw_key),
                remedy="Registered evidence: " + ", ".join(EVIDENCE_NAMES) + ".",
            )
        name = raw_key.strip().lower()
        if name not in EVIDENCE_VOCABULARY:
            raise _claim_error(
                f"/evidence/{name}",
                "a name from the registered evidence vocabulary",
                raw_key,
                remedy="Registered evidence: " + ", ".join(EVIDENCE_NAMES) + ".",
            )
        if not isinstance(value, bool):
            raise _claim_error(
                f"/evidence/{name}",
                "a bool evidence value (present and True or False)",
                type(value).__name__,
            )
        if name in normalized:
            raise _claim_error(
                f"/evidence/{name}",
                "one evidence value per canonical name",
                raw_key,
                remedy="Evidence names are case-insensitive and must not be repeated.",
            )
        normalized[name] = value
    return normalized


def _normalize_policy(policy: Any) -> ClaimPolicy:
    if policy is None:
        return DEFAULT_CLAIM_POLICY
    if isinstance(policy, ClaimPolicy):
        return policy
    if isinstance(policy, Mapping):
        unknown = sorted(set(policy) - {"descriptive_claims", "nonidentifiable_claims"})
        if unknown:
            raise _schema_error(
                "/policy",
                "only declared strategy fields: descriptive_claims, nonidentifiable_claims",
                unknown,
            )
        try:
            return ClaimPolicy(**dict(policy))
        except (TypeError, ValueError) as exc:
            raise _schema_error("/policy", "a valid claims.ClaimPolicy", str(exc)) from exc
    raise _schema_error("/policy", "claims.ClaimPolicy, a mapping, or None", type(policy).__name__)


def _decide(request: ClaimRequest, evidence: Mapping[str, bool], policy: ClaimPolicy) -> ClaimDecision:
    satisfied = tuple(name for name in sorted(request.required_evidence) if evidence.get(name) is True)
    missing = tuple(name for name in sorted(request.required_evidence) if evidence.get(name) is not True)
    contradictions = tuple(sorted(set(request.intended_claims) & policy.nonidentifiable_claims))
    if contradictions:
        reasons = [
            "declared nonidentifiable claim(s): " + ", ".join(contradictions),
            "a claim contradicting a declared nonidentifiability limit is limited, not allowed",
        ]
        if missing:
            reasons.append("missing required evidence: " + ", ".join(missing))
        claim_ids = set(contradictions)
        if missing:
            claim_ids.update(request.intended_claims)
        return ClaimDecision(
            claim_id=request.claim_id,
            status=STATUS_LIMIT,
            reasons=tuple(reasons),
            missing_evidence=missing,
            blocking_scope=BlockingScope.CLAIM.value,
            claim_ids=tuple(sorted(claim_ids)),
        )
    if not missing:
        if satisfied:
            reason = "required evidence satisfied: " + ", ".join(satisfied)
        else:
            reason = "no evidence is required by this claim request"
        return ClaimDecision(
            claim_id=request.claim_id,
            status=STATUS_ALLOW,
            reasons=(reason,),
        )
    if policy.allows_descriptive(request):
        return ClaimDecision(
            claim_id=request.claim_id,
            status=STATUS_LIMIT,
            reasons=(
                "missing required evidence: " + ", ".join(missing),
                "descriptive-only policy limits the claim; the missing evidence is not satisfied",
            ),
            missing_evidence=missing,
            blocking_scope=BlockingScope.CLAIM.value,
            claim_ids=request.intended_claims,
        )
    return ClaimDecision(
        claim_id=request.claim_id,
        status=STATUS_NOT_TESTABLE,
        reasons=(
            "missing required evidence: " + ", ".join(missing),
            "missing evidence makes the claim NOT_TESTABLE, never ALLOW",
        ),
        missing_evidence=missing,
        blocking_scope=BlockingScope.CLAIM.value,
        claim_ids=request.intended_claims,
    )


def validate_claims(
    requests: Iterable[ClaimRequest],
    evidence: Mapping[str, bool],
    policy: ClaimPolicy | Mapping[str, Any] | None = None,
) -> ClaimGateReport:
    """Gate claim blocks against declared evidence.

    The result is deterministic: decisions are sorted by ``claim_id``, missing
    evidence is sorted, and repeated calls on equal inputs produce equal
    :meth:`ClaimGateReport.to_dict` data.  Unknown evidence names, duplicate
    claim IDs, and non-boolean evidence raise ``ContractError(E-CLAIM-001)``.
    Missing or ``False`` evidence is never turned into ``ALLOW``.
    """

    return _gate_requests(requests, evidence, policy, problem=None)


def validate_mechanism_claims(
    problem: Any, requests: Iterable[ClaimRequest], evidence: Mapping[str, bool],
    policy: ClaimPolicy | Mapping[str, Any] | None = None,
) -> ClaimGateReport:
    """Check model scope before the ordinary evidence gate. No permissions are inferred."""
    from .mechanism import require_simulation
    require_simulation(problem)
    return _gate_requests(requests, evidence, policy, problem=problem)


def _gate_requests(requests, evidence, policy, *, problem) -> ClaimGateReport:
    normalized_requests = _normalize_requests(requests)
    for request in normalized_requests:
        names = set(request.intended_claims or (request.claim_id,))
        if problem is not None and names != {"synthetic_simulation"}:
            raise _claim_error("/requests", "synthetic_simulation only", sorted(names))
        if problem is None and "synthetic_simulation" in names | {request.claim_id}:
            raise _claim_error("/problem", "a policy-bound ProblemSpec", None)
    normalized_evidence = _normalize_evidence(evidence)
    resolved_policy = _normalize_policy(policy)
    decisions = tuple(
        sorted(
            (_decide(request, normalized_evidence, resolved_policy) for request in normalized_requests),
            key=lambda item: item.claim_id,
        )
    )
    return ClaimGateReport(
        decisions=decisions,
        ok=all(item.status == STATUS_ALLOW for item in decisions),
        blocking_claims=tuple(item.claim_id for item in decisions if item.status != STATUS_ALLOW),
    )


# ---------------------------------------------------------------------------
# Minimal declared-structure adapters for existing DataBinding records.
# ---------------------------------------------------------------------------


def _require_binding(binding: Any) -> DataBinding:
    if not isinstance(binding, DataBinding):
        raise _schema_error("/binding", "observation.DataBinding", type(binding).__name__)
    return binding


def _declares_dataset_digest(dataset_ref: Any) -> bool:
    if not isinstance(dataset_ref, Mapping):
        return False
    for key in ("uri", "sha256", "media_type"):
        value = dataset_ref.get(key)
        if not isinstance(value, str) or not value:
            return False
    digest = dataset_ref["sha256"]
    return len(digest) == 64 and all(character in "0123456789abcdefABCDEF" for character in digest)


def _declares_mapping_version(entity_map: Any) -> bool:
    version: Any = None
    if isinstance(entity_map, Mapping):
        version = entity_map.get("map_version")
    elif entity_map is not None:
        version = getattr(entity_map, "map_version", None)
    return isinstance(version, str) and bool(version.strip())


def _declares_time_role(coordinates: Any) -> bool:
    if not isinstance(coordinates, Mapping):
        return False
    declaration = coordinates.get("time")
    if not isinstance(declaration, Mapping):
        return False
    kind = declaration.get("kind")
    return isinstance(kind, str) and kind in _DECLARED_TIME_ROLES


def _declares_identifiability(identifiability: Any) -> bool:
    if not isinstance(identifiability, Mapping):
        return False
    claims = identifiability.get("nonidentifiable_claims")
    if isinstance(claims, (str, bytes)) or not isinstance(claims, Sequence):
        return False
    return all(isinstance(item, str) for item in claims)


def _declares_design(design: Any) -> bool:
    if not isinstance(design, Mapping):
        return False
    return all(
        isinstance(design.get(key), str) and bool(design[key].strip())
        for key in ("context_key", "batch_key", "sample_manifest_ref")
    )


def _declares_boundary(binding: DataBinding) -> bool:
    spec = binding.observation_spec
    kernel = binding.kernel
    if not kernel.observed_axes or not isinstance(kernel.observed_unit, str) or not kernel.observed_unit.strip():
        return False
    state = spec.state
    variables = state.get("variables") if isinstance(state, Mapping) else None
    if isinstance(variables, (str, bytes)) or not isinstance(variables, Sequence) or not variables:
        return False
    by_ref: dict[Any, Any] = {}
    for item in variables:
        if not isinstance(item, Mapping):
            return False
        by_ref[item.get("state_id")] = item
    for ref in kernel.state_refs:
        item = by_ref.get(ref)
        if not isinstance(item, Mapping):
            return False
        if not isinstance(item.get("support"), str) or not item["support"].strip():
            return False
        if not isinstance(item.get("unit"), str) or not item["unit"].strip():
            return False
    observed = spec.observed_variables
    if isinstance(observed, (str, bytes)) or not isinstance(observed, Sequence) or not observed:
        return False
    expected_axes = tuple(kernel.observed_axes)
    for variable in observed:
        if not isinstance(variable, Mapping):
            return False
        axes = variable.get("axes")
        if isinstance(axes, (str, bytes)) or not isinstance(axes, Sequence):
            return False
        if tuple(axes) != expected_axes:
            return False
        for key in ("support", "unit"):
            if not isinstance(variable.get(key), str) or not variable[key].strip():
                return False
    return True


def _positive_declared(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0


def _declares_count_calibration(kernel: Any, family: str) -> bool:
    operator = kernel.operator_ref if isinstance(kernel.operator_ref, Mapping) else {}
    if family == "binomial":
        probability = operator.get("q")
        if isinstance(probability, Mapping):
            reference = probability.get("parameter_ref")
            return isinstance(reference, str) and bool(reference.strip())
        return _positive_declared(probability) and 0.0 < float(probability) <= 1.0
    if not _positive_declared(operator.get("scale")):
        return False
    if family == "negative_binomial":
        likelihood = kernel.likelihood_ref if isinstance(kernel.likelihood_ref, Mapping) else {}
        return _positive_declared(likelihood.get("dispersion"))
    return True


def _declares_count_likelihood(kernel: Any, family: str) -> bool:
    likelihood = kernel.likelihood_ref
    if not isinstance(likelihood, Mapping):
        return False
    return (
        likelihood.get("family") == family
        and likelihood.get("support") == "nonnegative_integer"
        and likelihood.get("form") == "conditional"
        and kernel.support == "nonnegative_integer"
    )


def _declares_intensity_calibration(kernel: Any) -> bool:
    operator = kernel.operator_ref if isinstance(kernel.operator_ref, Mapping) else {}
    likelihood = kernel.likelihood_ref if isinstance(kernel.likelihood_ref, Mapping) else {}
    return _positive_declared(operator.get("response_scale")) and _positive_declared(
        operator.get("sigma")
    ) and _positive_declared(likelihood.get("sigma"))


def _ordered_evidence(evidence: Mapping[str, bool]) -> dict[str, bool]:
    return {name: evidence[name] for name in sorted(evidence)}


def evidence_from_count_binding(binding: DataBinding) -> dict[str, bool]:
    """Project declared count-observation evidence from an existing binding.

    Only evidence the binding actually declares is returned; absent keys mean
    "not established by this binding" and must be supplied explicitly (or the
    dependent claim becomes ``NOT_TESTABLE``).  ``mechanism_mapping`` and
    ``replicate_design`` are never synthesized here.  No load-time validation
    is repeated and no existing rejection path is touched.
    """

    binding = _require_binding(binding)
    if _is_intensity(binding.kernel):
        raise _claim_error(
            "/binding/kernel",
            "a registered count observation kernel",
            binding.kernel.id,
            remedy="Use evidence_from_intensity_binding for an intensity observation.",
        )
    family = _count_family(binding.kernel)
    evidence: dict[str, bool] = {}
    spec = binding.observation_spec
    if _declares_dataset_digest(spec.dataset_ref):
        evidence["dataset_digest"] = True
    if _declares_mapping_version(spec.entity_map):
        evidence["mapping_version"] = True
    if _declares_time_role(spec.coordinates):
        evidence["time_role"] = True
    if _declares_identifiability(spec.identifiability):
        evidence["identifiability"] = True
    if _declares_design(spec.design):
        evidence["context_match"] = True
    if _declares_boundary(binding):
        evidence["boundary"] = True
    if _declares_count_calibration(binding.kernel, family):
        evidence["calibration"] = True
    if _declares_count_likelihood(binding.kernel, family):
        evidence["count_likelihood"] = True
    return _ordered_evidence(evidence)


def evidence_from_intensity_binding(binding: DataBinding) -> dict[str, bool]:
    """Project declared intensity-observation evidence from an existing binding.

    Like :func:`evidence_from_count_binding`, only declared evidence is
    returned; count-likelihood evidence is intentionally absent for intensity
    data so a count-likelihood claim cannot pass by accident.
    """

    binding = _require_binding(binding)
    if not _is_intensity(binding.kernel):
        raise _claim_error(
            "/binding/kernel",
            "a registered intensity observation kernel",
            binding.kernel.id,
            remedy="Use evidence_from_count_binding for a count observation.",
        )
    evidence: dict[str, bool] = {}
    spec = binding.observation_spec
    if _declares_dataset_digest(spec.dataset_ref):
        evidence["dataset_digest"] = True
    if _declares_mapping_version(spec.entity_map):
        evidence["mapping_version"] = True
    if _declares_time_role(spec.coordinates):
        evidence["time_role"] = True
    if _declares_identifiability(spec.identifiability):
        evidence["identifiability"] = True
    if _declares_design(spec.design):
        evidence["context_match"] = True
    if _declares_boundary(binding):
        evidence["boundary"] = True
    if _declares_intensity_calibration(binding.kernel):
        evidence["intensity_calibration"] = True
    return _ordered_evidence(evidence)


def validate_structural_claim(model, record, predicate, truth, root, timeout=60) -> ClaimGateReport:
    """Replay one structural theorem in a trusted project, outside the boolean vocabulary."""
    from .crn_evidence import admit

    return admit(model, record, predicate, truth, root, timeout)


__all__ = [
    "validate_structural_claim",
    "CLAIM_REPORT_VERSION",
    "CLAIM_STATUSES",
    "ClaimDecision",
    "ClaimGateReport",
    "ClaimPolicy",
    "ClaimRequest",
    "DEFAULT_CLAIM_POLICY",
    "EVIDENCE_NAMES",
    "EVIDENCE_VOCABULARY",
    "EVIDENCE_VOCABULARY_VERSION",
    "STATUS_ALLOW",
    "STATUS_LIMIT",
    "STATUS_NOT_TESTABLE",
    "evidence_from_count_binding",
    "evidence_from_intensity_binding",
    "validate_claims",
]
