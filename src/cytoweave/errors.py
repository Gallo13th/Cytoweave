"""AIVC's versioned, immutable error and validation contract.

Validation functions return :class:`ValidationReport`; value-returning
constructors and compilers may raise :class:`ContractError`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any


class FrozenMap(Mapping[str, Any]):
    """A copied, recursively immutable mapping with deterministic iteration.

    Keys are sorted by their string representation.  Values are frozen with
    :func:`freeze_value`; the original mapping is never retained.
    """

    __slots__ = ("_data", "_hash")

    def __init__(self, values: Mapping[Any, Any] | Iterable[tuple[Any, Any]] = ()) -> None:
        items = values.items() if isinstance(values, Mapping) else values
        data = {key: freeze_value(value) for key, value in items}
        object.__setattr__(self, "_data", MappingProxyType(data))
        object.__setattr__(self, "_hash", None)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._data, key=lambda item: str(item)))

    def __len__(self) -> int:
        return len(self._data)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMap is immutable")

    def __repr__(self) -> str:
        return f"FrozenMap({dict(self)!r})"

    def __hash__(self) -> int:
        cached = self._hash
        if cached is None:
            cached = hash(tuple((key, _hashable(value)) for key, value in self.items()))
            object.__setattr__(self, "_hash", cached)
        return cached

    def updated(self, **changes: Any) -> "FrozenMap":
        """Return a new mapping; never mutate this mapping."""

        values = dict(self)
        values.update(changes)
        return FrozenMap(values)


def _hashable(value: Any) -> Hashable:
    if isinstance(value, FrozenMap):
        return hash(value)
    if isinstance(value, tuple):
        return tuple(_hashable(item) for item in value)
    if isinstance(value, list):
        return tuple(_hashable(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(sorted((key, _hashable(item)) for key, item in value.items()))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_hashable(item) for item in value), key=repr))
    if isinstance(value, Hashable):
        return value
    return repr(value)


def freeze_value(value: Any) -> Any:
    """Recursively copy built-in containers into immutable equivalents.

    Specification dataclasses and user-supplied operator objects are retained
    by reference.  Operator/runtime validation belongs to their owning module.
    """

    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value)
    if isinstance(value, tuple):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, list):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((freeze_value(item) for item in value), key=repr))
    # NumPy arrays are accepted as declaration inputs, but copied to tuples so
    # their writeable buffers cannot violate specification immutability.
    if type(value).__module__.startswith("numpy") and hasattr(value, "tolist"):
        return freeze_value(value.tolist())
    return value


class Severity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


class DiagnosticStage(str, Enum):
    SCHEMA = "schema"
    MODEL = "model"
    PROBLEM = "problem"
    COMPILE = "compile"
    RUN = "run"
    FIT = "fit"
    CLAIM = "claim"


class BlockingScope(str, Enum):
    SCHEMA = "schema"
    MODEL = "model"
    PROBLEM = "problem"
    COMPILE = "compile"
    RUN = "run"
    FIT = "fit"
    CLAIM = "claim"


class CompileStatus(str, Enum):
    COMPILED = "COMPILED"
    COMPILED_WITH_WARNINGS = "COMPILED_WITH_WARNINGS"
    REJECTED = "REJECTED"


class TestStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_TESTABLE = "NOT_TESTABLE"
    NUMERICALLY_UNRESOLVED = "NUMERICALLY_UNRESOLVED"


# Explicit aliases make the two independent state vocabularies discoverable.
CompilationStatus = CompileStatus
CheckStatus = TestStatus


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity | str
    stage: DiagnosticStage | str
    path: str
    object_ref: Any
    expected: Any
    actual: Any
    blocking_scope: BlockingScope | str | None
    claim_ids: tuple[str, ...]
    remedy: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "severity", Severity(self.severity))
        object.__setattr__(self, "stage", DiagnosticStage(self.stage))
        if self.blocking_scope is not None:
            object.__setattr__(self, "blocking_scope", BlockingScope(self.blocking_scope))
        object.__setattr__(self, "object_ref", freeze_value(self.object_ref))
        object.__setattr__(self, "expected", freeze_value(self.expected))
        object.__setattr__(self, "actual", freeze_value(self.actual))
        object.__setattr__(self, "claim_ids", tuple(self.claim_ids))
        if not isinstance(self.path, str) or (self.path and not self.path.startswith("/")):
            raise ValueError("Diagnostic.path must be a JSON Pointer")


_STAGE_ORDER = {stage.value: index for index, stage in enumerate(DiagnosticStage)}


def _diagnostic_key(diagnostic: Diagnostic) -> tuple[Any, ...]:
    return (
        _STAGE_ORDER[diagnostic.stage.value],
        diagnostic.path,
        diagnostic.code,
        repr(diagnostic.object_ref),
        diagnostic.claim_ids,
        repr(diagnostic.actual),
    )


@dataclass(frozen=True)
class ValidationReport:
    """An immutable, stably ordered collection of diagnostics."""

    diagnostics: tuple[Diagnostic, ...] = ()

    def __post_init__(self) -> None:
        diagnostics = tuple(self.diagnostics)
        if not all(isinstance(item, Diagnostic) for item in diagnostics):
            raise TypeError("ValidationReport diagnostics must be Diagnostic instances")
        object.__setattr__(self, "diagnostics", tuple(sorted(diagnostics, key=_diagnostic_key)))

    @property
    def ok(self) -> bool:
        return not any(item.severity is Severity.ERROR for item in self.diagnostics)

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.severity is Severity.WARNING)

    @property
    def compile_status(self) -> CompileStatus:
        if not self.ok:
            return CompileStatus.REJECTED
        if self.warnings:
            return CompileStatus.COMPILED_WITH_WARNINGS
        return CompileStatus.COMPILED

    def merge(self, *others: "ValidationReport") -> "ValidationReport":
        """Return a new report containing this report and all other reports."""

        diagnostics = list(self.diagnostics)
        for other in others:
            if not isinstance(other, ValidationReport):
                raise TypeError("can only merge ValidationReport instances")
            diagnostics.extend(other.diagnostics)
        return ValidationReport(tuple(diagnostics))

    @classmethod
    def combine(cls, reports: Iterable["ValidationReport"]) -> "ValidationReport":
        return cls(tuple(item for report in reports for item in report.diagnostics))

    def raise_on_error(self) -> None:
        if not self.ok:
            raise ContractError(self)

    def __bool__(self) -> bool:
        return self.ok


class ContractError(Exception):
    """A construction/compilation failure carrying its complete report."""

    def __init__(self, report: ValidationReport) -> None:
        if not isinstance(report, ValidationReport):
            raise TypeError("ContractError requires a ValidationReport")
        self.report = report
        summary = "; ".join(
            f"{item.code} at {item.path or '/'}: {item.remedy or item.expected!s}"
            for item in report.errors
        )
        super().__init__(summary or "AIVC contract validation failed")


@dataclass(frozen=True)
class ErrorCatalog:
    version: str
    codes: tuple[str, ...]

    def __post_init__(self) -> None:
        codes = tuple(self.codes)
        if not self.version or not codes or len(set(codes)) != len(codes):
            raise ValueError("ErrorCatalog requires a version and unique codes")
        object.__setattr__(self, "codes", codes)

    def __contains__(self, code: str) -> bool:
        return code in self.codes


BASE_ERROR_CODES = (
    "E-SCHEMA-001",
    "E-STATE-001",
    "E-UNIT-001",
    "E-UNIT-002",
    "E-TIME-001",
    "E-TIME-002",
    "E-CONTEXT-001",
    "E-OBS-001",
    "E-OBS-002",
    "E-MAP-001",
    "E-INT-001",
    "E-INT-002",
    "E-SPACE-001",
    "E-SPACE-002",
    "E-GROWTH-001",
    "E-CONSERV-001",
    "E-LATENT-001",
    "E-CLAIM-001",
    "E-CAP-001",
    "E-EVENT-001",
    "E-REF-001",
    "E-NUM-001",
    "E-NOTATION-001",
    "E-APPROX-001",
    "E-SERIAL-001",
)

BASE_WARNING_CODES = (
    "W-TIME-001",
    "W-CONTEXT-001",
    "W-OBS-001",
    "W-OBS-002",
    "W-MAP-001",
    "W-INT-001",
    "W-SPACE-001",
    "W-GROWTH-001",
    "W-NUM-001",
    "W-STAT-001",
)

DEFAULT_ERROR_CATALOG = ErrorCatalog("1.0.0", BASE_ERROR_CODES + BASE_WARNING_CODES)


def contract_error(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    stage: DiagnosticStage | str = "schema",
    object_ref: Any = None,
    blocking_scope: BlockingScope | str | None = None,
    claim_ids: Iterable[str] = (),
    remedy: str = "",
) -> ContractError:
    """Build a one-diagnostic :class:`ContractError` without raising it."""

    scope = blocking_scope if blocking_scope is not None else stage
    diagnostic = Diagnostic(
        code=code,
        severity=Severity.ERROR,
        stage=stage,
        path=path,
        object_ref=object_ref,
        expected=expected,
        actual=actual,
        blocking_scope=scope,
        claim_ids=tuple(claim_ids),
        remedy=remedy,
    )
    return ContractError(ValidationReport((diagnostic,)))


__all__ = [
    "BASE_ERROR_CODES",
    "BASE_WARNING_CODES",
    "BlockingScope",
    "CheckStatus",
    "CompilationStatus",
    "CompileStatus",
    "ContractError",
    "DEFAULT_ERROR_CATALOG",
    "Diagnostic",
    "DiagnosticStage",
    "ErrorCatalog",
    "FrozenMap",
    "Severity",
    "TestStatus",
    "ValidationReport",
    "contract_error",
    "freeze_value",
]
