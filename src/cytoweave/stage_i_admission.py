"""Stage I-4 G4 real-data admission gate: declaration, checks and report.

Design authority: ``docs/design/stage-i-discovery-and-data-admission.md`` §6 (G4
准入门与 readiness), with the data-semantics boundaries of
``docs/design/data-boundaries.md`` §5-6 and the fixture/license rules of
``docs/data-sources.md``.

This module is a **declaration-only gate**.  It reads one strict, byte-pinned
admission manifest plus its relative evidence files, evaluates the eight G4
checks and returns a frozen :class:`G4AdmissionReport`.  It never compiles a
problem, binds an observation, evaluates a likelihood, fits a parameter, runs a
solver, or imports a numerical backend.  A ``GO`` decision means only that the
*preconditions* for a separately reviewed real-data fitting entrypoint are
declared and internally consistent; it is not a fitting result, a mechanism
claim or an identification proof.

The eight checks, in canonical order, are:

``BYTES_LICENSE``
    Every declared file is readable from the fixture root with the declared
    byte length and SHA-256, carries a fixed version and an effective license,
    and is either ``local_only`` or a redistributable minimal deterministic
    fixture.
``CONTEXT_NO_STITCH``
    Every sample/target/state exact-map entry shares one reviewed taxon and cell
    context, and the declared batch x intervention x time table has no
    decisive confounding.
``TIME``
    Physical time with an explicit unit, origin and collection/intervention/
    processing roles; one monotonic design grid; repeats may share a time value;
    no pseudo-time or cross-section masquerading as a trajectory.
``INTERVENTION``
    Each ``InterventionSpec``-style arm cross-references an executable
    directive, target/parameter, dose, exposure, efficiency and control; a
    ``target_only`` mapping blocks any mechanism request.
``REPLICATES``
    Unique sample IDs, technically nested replicates, inspectable biological
    units and train/holdout grouping; ``>= 3`` independent biological units per
    included condition x time is reported as a guidance adequacy, not a hard
    pass.
``CALIBRATION``
    Calibration objects bind exactly to analyte and batch; curve/spike-in/
    standard response ranges cover the observed readings; units, LOD/LOQ,
    uncertainty and censoring model agree.
``PREREGISTER``
    A SHA-bound registration of parameters, hard constraints, candidate set,
    thresholds and block holdout, with review and registration strictly before
    the target fit and disjoint train/holdout blocks.
``EVIDENCE``
    Three separate structure / kinetics / assay digests, structure-only records
    confined to the structure layer, and per-parameter executable-overlay
    provenance.

Only ``GO`` when **all** checks are ``PASS``.  A missing or unverifiable evidence
item yields ``NO_GO`` with a stably sorted blocker/remedy ledger; it never
silently passes.  Statuses use the shared :class:`cytoweave.errors.TestStatus`
vocabulary (``PASS`` / ``FAIL`` / ``NOT_TESTABLE`` /
``NUMERICALLY_UNRESOLVED``); warnings and ``NOT_TESTABLE`` are not success
evidence.

The report is deterministic and location independent: it binds content digests
only and never carries a local absolute path or a raw payload.  Input digests,
licenses, calibration or split changes require a fresh admission; an old report
cannot be reused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import hashlib
import json
import math
import numbers
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .errors import (
    FrozenMap,
    TestStatus,
    ValidationReport,
    contract_fail,
)
from .specs import FrozenSpec, canonical_json, stable_digest
from .units import UnitParseError, compatible, parse_unit


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Strict manifest schema tag.
ADMISSION_MANIFEST_SCHEMA = "cytoweave.stage_i.g4_admission_manifest/v1"

#: Manifest contract version.
ADMISSION_MANIFEST_VERSION = "1.0.0"

#: Report schema tag.
ADMISSION_REPORT_SCHEMA = "cytoweave.stage_i.g4_admission_report/v1"

#: Canonical G4 check order.  A report always carries exactly these checks in
#: this order; the admission policy must declare the same tuple.
CHECK_IDS: tuple[str, ...] = (
    "BYTES_LICENSE",
    "CONTEXT_NO_STITCH",
    "TIME",
    "INTERVENTION",
    "REPLICATES",
    "CALIBRATION",
    "PREREGISTER",
    "EVIDENCE",
)

#: Decision vocabulary.
DECISION_GO = "GO"
DECISION_NO_GO = "NO_GO"
DECISIONS = frozenset({DECISION_GO, DECISION_NO_GO})

#: Accepted physical-source artifact classes; both require readable pinned bytes.
FILE_DISTRIBUTIONS = frozenset({"local_only", "deterministic_fixture"})

#: License redistribution declarations.
LICENSE_REDISTRIBUTION = frozenset({"allowed", "not_allowed"})

#: License validity states.
LICENSE_TERMS_STATUSES = frozenset({"effective", "pending", "unknown"})

#: Time kinds accepted by the *schema*; only ``physical`` may pass ``TIME``.
TIME_KINDS = frozenset({"physical", "pseudotime", "ordered_sample", "untimed", "cross_section"})

#: Intervention classes.
INTERVENTION_CLASSES = frozenset({"vehicle", "chemical", "genetic", "input_event"})

#: How an intervention maps to an executable directive.
INTERVENTION_MAPPINGS = frozenset({"executable", "target_only"})

#: Intervention efficiency evidence states.
EFFICIENCY_STATUSES = frozenset({"measured", "declared", "unknown"})

#: Evidence layers that must stay independent.
EVIDENCE_LAYERS: tuple[str, ...] = ("structure", "kinetics", "assay")

#: Source classes allowed in each evidence layer.  Structure literature/database
#: records may never enter the kinetics or assay layer.
EVIDENCE_LAYER_SOURCE_CLASSES: Mapping[str, frozenset[str]] = {
    "structure": frozenset({"literature", "database_record"}),
    "kinetics": frozenset({"measured_kinetics", "synthetic_overlay"}),
    "assay": frozenset({"assay_protocol", "calibration"}),
}

#: Required per-parameter executable-overlay provenance roles.
OVERLAY_PROVENANCE_ROLES = frozenset(
    {"known", "fitted", "fixed_assumption", "external_measurement"}
)

#: Calibration object kinds.  ``external_curve`` is the only quantitative anchor.
CALIBRATION_KINDS = frozenset(
    {"external_curve", "response_curve", "spike_in", "internal_standard"}
)
ANCHOR_CALIBRATION_KINDS = frozenset({"external_curve"})

#: Fixed per-curve fit states.
CALIBRATION_FIT_STATUSES = frozenset({"resolved", "unresolved"})

#: Preregistration review states.
REVIEW_STATUSES = frozenset({"reviewed", "pending"})

_EVIDENCE_FILE_SCHEMA = "cytoweave.stage_i.evidence/v1"
_CALIBRATION_FILE_SCHEMA = "cytoweave.stage_i.calibration/v1"
_PREREGISTRATION_FILE_SCHEMA = "cytoweave.stage_i.preregistration/v1"
_OVERLAY_FILE_SCHEMA = "cytoweave.stage_i.overlay/v1"

_SHA256 = re.compile(r"[0-9a-f]{64}")

_fail = partial(contract_fail, stage="schema", object_ref=("stage_i_admission",))


# ---------------------------------------------------------------------------
# Small strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _fail(code, path, expected, actual, remedy=remedy)


def _mapping(value: Any, path: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "a JSON object", type(value).__name__)
    extra = sorted(set(value) - keys)
    missing = sorted(keys - set(value))
    if extra:
        _wrong(
            "E-SCHEMA-001", path, f"only declared keys {sorted(keys)}", extra,
            remedy="Unknown manifest fields are rejected instead of silently ignored.",
        )
    if missing:
        _wrong(
            "E-SCHEMA-001", path, f"all declared keys {sorted(keys)}", missing,
            remedy="A declared key may be null when its evidence is absent, but must be present.",
        )
    return value


def _optional_mapping(
    value: Any, path: str, keys: frozenset[str]
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return _mapping(value, path, keys)


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a UTF-8 string", type(value).__name__)
    return value


def _text_or_none(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _sha256(value: Any, path: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _wrong(
            "E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value,
            remedy="Digest declarations bind exact bytes; empty or symbolic digests are rejected.",
        )
    return value


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    integer = int(value)
    if integer < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", integer)
    return integer


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _wrong("E-SCHEMA-001", path, "a real number", value)
    number = float(value)
    if not math.isfinite(number):
        _wrong("E-SCHEMA-001", path, "a finite real number", value)
    return number


def _number_or_none(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _number(value, path)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", value)
    return value


def _enum(value: Any, path: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {sorted(allowed)}", value)
    return value


def _text_list(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an ordered list of strings", type(value).__name__)
    items = tuple(_text(item, f"{path}/{index}") for index, item in enumerate(value))
    return items


def _mapping_list(
    value: Any, path: str, keys: frozenset[str]
) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an ordered list of objects", type(value).__name__)
    return tuple(
        _mapping(item, f"{path}/{index}", keys) for index, item in enumerate(value)
    )


def _unique_ids(values: Sequence[str], path: str) -> tuple[str, ...]:
    duplicates = sorted({item for item in values if values.count(item) > 1})
    if duplicates:
        _wrong("E-SCHEMA-001", path, "unique IDs", duplicates)
    return tuple(values)


def _relative_path(value: Any, path: str) -> str:
    text = _text(value, path)
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or text.startswith("/") or "\\" in text:
        _wrong(
            "E-SCHEMA-001", path, "a relative POSIX path inside the fixture root", text,
            remedy="Admission evidence is addressed relative to its manifest.",
        )
    if any(part in ("", ".", "..") for part in pure.parts) or str(pure) != text:
        _wrong(
            "E-SCHEMA-001", path, "a normalized relative path without '.' or '..'", text,
            remedy="Path traversal and non-normalized evidence paths are rejected.",
        )
    return text


_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "manifest_id",
        "manifest_version",
        "reviewer",
        "request",
        "policy",
        "source",
        "context",
        "time",
        "interventions",
        "samples",
        "replicates",
        "analytes",
        "calibration",
        "preregistration",
        "evidence",
    }
)
_REQUEST_KEYS = frozenset({"request_id", "question", "claims", "parameters"})
_POLICY_KEYS = frozenset(
    {
        "policy_id",
        "version",
        "required_checks",
        "min_biological_units",
        "allowed_fixture_licenses",
        "allowed_censoring_models",
        "required_thresholds",
        "required_time_roles",
        "require_external_calibration_anchor",
        "require_preregister",
    }
)
_SOURCE_KEYS = frozenset(
    {"dataset_id", "accession", "version", "taxon_id", "cell_context", "files"}
)
_FILE_KEYS = frozenset(
    {"file_id", "path", "bytes", "sha256", "media_type", "version", "license", "distribution"}
)
_LICENSE_KEYS = frozenset({"id", "url", "redistribution", "terms_status"})
_CONTEXT_KEYS = frozenset(
    {"taxon_id", "cell_context", "cell_context_reviewed", "exact_map", "batches"}
)
_EXACT_MAP_KEYS = frozenset({"entity_id", "target_id", "taxon_id", "cell_context"})
_BATCH_KEYS = frozenset({"batch_id", "interventions", "times"})
_TIME_KEYS = frozenset({"kind", "unit", "origin", "roles", "grid"})
_INTERVENTION_KEYS = frozenset(
    {
        "intervention_id",
        "class",
        "target",
        "directive",
        "dose",
        "exposure_start",
        "efficiency",
        "control_id",
        "mapping",
    }
)
_TARGET_KEYS = frozenset({"target_id", "mapped_ref", "exact"})
_DIRECTIVE_KEYS = frozenset({"directive_id", "operator", "target_ref"})
_DOSE_KEYS = frozenset({"value", "unit"})
_EFFICIENCY_KEYS = frozenset({"status", "value"})
_SAMPLE_KEYS = frozenset(
    {
        "sample_id",
        "biological_unit_id",
        "batch_id",
        "intervention_id",
        "technical_replicates",
        "time_roles",
    }
)
_REPLICATES_KEYS = frozenset({"train_units", "holdout_units"})
_ANALYTE_KEYS = frozenset(
    {"analyte_id", "modality", "observed_unit", "concentration_unit", "batch_ids"}
)
_CALIBRATION_BINDING_KEYS = frozenset({"file_id"})
_PREREGISTRATION_BINDING_KEYS = frozenset(
    {"file_id", "registered_at", "target_fit_started_at", "bound_sha256", "review"}
)
_REVIEW_KEYS = frozenset({"reviewer", "reviewed_at", "status"})
_EVIDENCE_KEYS = frozenset({"structure", "kinetics", "assay", "overlay"})
_EVIDENCE_LAYER_KEYS = frozenset({"file_id", "records", "source_classes", "review_status"})
_OVERLAY_BINDING_KEYS = frozenset({"file_id", "parameter_count"})


# ---------------------------------------------------------------------------
# Manifest validation


def _validate_request(value: Any) -> None:
    request = _mapping(value, "/request", _REQUEST_KEYS)
    _text(request["request_id"], "/request/request_id")
    _text(request["question"], "/request/question")
    _text_list(request["claims"], "/request/claims")
    _unique_ids(_text_list(request["parameters"], "/request/parameters"), "/request/parameters")


def _validate_policy(value: Any) -> None:
    policy = _mapping(value, "/policy", _POLICY_KEYS)
    _text(policy["policy_id"], "/policy/policy_id")
    _text(policy["version"], "/policy/version")
    checks = _text_list(policy["required_checks"], "/policy/required_checks")
    if checks != CHECK_IDS:
        _wrong(
            "E-SCHEMA-001", "/policy/required_checks",
            list(CHECK_IDS), list(checks),
            remedy="The G4 policy must require exactly the canonical checks in canonical order.",
        )
    _integer(policy["min_biological_units"], "/policy/min_biological_units", minimum=1)
    licenses = _text_list(policy["allowed_fixture_licenses"], "/policy/allowed_fixture_licenses")
    if not licenses:
        _wrong(
            "E-SCHEMA-001", "/policy/allowed_fixture_licenses",
            "a non-empty license allow-list", [],
        )
    censoring = _text_list(policy["allowed_censoring_models"], "/policy/allowed_censoring_models")
    if not censoring:
        _wrong(
            "E-SCHEMA-001", "/policy/allowed_censoring_models",
            "a non-empty censoring-model list", [],
        )
    _text_list(policy["required_thresholds"], "/policy/required_thresholds")
    _text_list(policy["required_time_roles"], "/policy/required_time_roles")
    _boolean(policy["require_external_calibration_anchor"], "/policy/require_external_calibration_anchor")
    _boolean(policy["require_preregister"], "/policy/require_preregister")


def _validate_source(value: Any) -> None:
    source = _mapping(value, "/source", _SOURCE_KEYS)
    _text(source["dataset_id"], "/source/dataset_id")
    _text(source["accession"], "/source/accession")
    _text(source["version"], "/source/version")
    _integer(source["taxon_id"], "/source/taxon_id", minimum=1)
    _text(source["cell_context"], "/source/cell_context")
    files = _mapping_list(source["files"], "/source/files", _FILE_KEYS)
    _unique_ids(
        tuple(_text(item["file_id"], f"/source/files/{index}/file_id") for index, item in enumerate(files)),
        "/source/files",
    )
    for index, entry in enumerate(files):
        path = f"/source/files/{index}"
        _relative_path(entry["path"], f"{path}/path")
        _integer(entry["bytes"], f"{path}/bytes")
        _sha256(entry["sha256"], f"{path}/sha256")
        _text(entry["media_type"], f"{path}/media_type")
        _text(entry["version"], f"{path}/version")
        _enum(entry["distribution"], f"{path}/distribution", FILE_DISTRIBUTIONS)
        license_record = _optional_mapping(entry["license"], f"{path}/license", _LICENSE_KEYS)
        if license_record is not None:
            _text(license_record["id"], f"{path}/license/id")
            _text(license_record["url"], f"{path}/license/url")
            _enum(
                license_record["redistribution"],
                f"{path}/license/redistribution",
                LICENSE_REDISTRIBUTION,
            )
            _enum(
                license_record["terms_status"],
                f"{path}/license/terms_status",
                LICENSE_TERMS_STATUSES,
            )


def _validate_context(value: Any) -> None:
    context = _mapping(value, "/context", _CONTEXT_KEYS)
    _integer(context["taxon_id"], "/context/taxon_id", minimum=1)
    _text(context["cell_context"], "/context/cell_context")
    _boolean(context["cell_context_reviewed"], "/context/cell_context_reviewed")
    exact_map = _mapping_list(context["exact_map"], "/context/exact_map", _EXACT_MAP_KEYS)
    for index, entry in enumerate(exact_map):
        path = f"/context/exact_map/{index}"
        _text(entry["entity_id"], f"{path}/entity_id")
        _text(entry["target_id"], f"{path}/target_id")
        _integer(entry["taxon_id"], f"{path}/taxon_id", minimum=1)
        _text(entry["cell_context"], f"{path}/cell_context")
    batches = context["batches"]
    if batches is not None:
        batch_items = _mapping_list(batches, "/context/batches", _BATCH_KEYS)
        _unique_ids(
            tuple(_text(item["batch_id"], f"/context/batches/{index}/batch_id") for index, item in enumerate(batch_items)),
            "/context/batches",
        )
        for index, entry in enumerate(batch_items):
            path = f"/context/batches/{index}"
            _text(entry["batch_id"], f"{path}/batch_id")
            _text_list(entry["interventions"], f"{path}/interventions")
            for time_index, time in enumerate(entry["times"]):
                _number(time, f"{path}/times/{time_index}")


def _validate_time(value: Any) -> None:
    time = _mapping(value, "/time", _TIME_KEYS)
    _enum(time["kind"], "/time/kind", TIME_KINDS)
    _text(time["unit"], "/time/unit")
    _text(time["origin"], "/time/origin")
    _text_list(time["roles"], "/time/roles")
    if isinstance(time["grid"], (str, bytes)) or not isinstance(time["grid"], Sequence):
        _wrong("E-SCHEMA-001", "/time/grid", "an ordered list of numbers", type(time["grid"]).__name__)
    for index, item in enumerate(time["grid"]):
        _number(item, f"/time/grid/{index}")


def _validate_interventions(value: Any) -> tuple[str, ...]:
    arms = _mapping_list(value, "/interventions", _INTERVENTION_KEYS)
    ids = _unique_ids(
        tuple(_text(item["intervention_id"], f"/interventions/{index}/intervention_id") for index, item in enumerate(arms)),
        "/interventions",
    )
    for index, arm in enumerate(arms):
        path = f"/interventions/{index}"
        _enum(arm["class"], f"{path}/class", INTERVENTION_CLASSES)
        _enum(arm["mapping"], f"{path}/mapping", INTERVENTION_MAPPINGS)
        _number(arm["exposure_start"], f"{path}/exposure_start")
        control = _text_or_none(arm["control_id"], f"{path}/control_id")
        if control is not None and control not in ids:
            _wrong(
                "E-SCHEMA-001", f"{path}/control_id", f"one of the declared intervention IDs {list(ids)}", control,
                remedy="An intervention control reference must resolve.",
            )
        target = _optional_mapping(arm["target"], f"{path}/target", _TARGET_KEYS)
        if target is not None:
            _text(target["target_id"], f"{path}/target/target_id")
            _text(target["mapped_ref"], f"{path}/target/mapped_ref")
            _boolean(target["exact"], f"{path}/target/exact")
        directive = _optional_mapping(arm["directive"], f"{path}/directive", _DIRECTIVE_KEYS)
        if directive is not None:
            _text(directive["directive_id"], f"{path}/directive/directive_id")
            _text(directive["operator"], f"{path}/directive/operator")
            _text(directive["target_ref"], f"{path}/directive/target_ref")
        dose = _optional_mapping(arm["dose"], f"{path}/dose", _DOSE_KEYS)
        if dose is not None:
            _number_or_none(dose["value"], f"{path}/dose/value")
            _text(dose["unit"], f"{path}/dose/unit")
        efficiency = _mapping(arm["efficiency"], f"{path}/efficiency", _EFFICIENCY_KEYS)
        _enum(efficiency["status"], f"{path}/efficiency/status", EFFICIENCY_STATUSES)
        _number_or_none(efficiency["value"], f"{path}/efficiency/value")
    return ids


def _validate_samples(value: Any) -> None:
    samples = _mapping_list(value, "/samples", _SAMPLE_KEYS)
    # NOTE: sample-ID uniqueness is a REPLICATES gate, not an envelope check, so
    # a duplicate is reported as a failing check instead of a load error.
    for index, sample in enumerate(samples):
        path = f"/samples/{index}"
        _text(sample["biological_unit_id"], f"{path}/biological_unit_id")
        _text(sample["batch_id"], f"{path}/batch_id")
        _text(sample["intervention_id"], f"{path}/intervention_id")
        _text_list(sample["technical_replicates"], f"{path}/technical_replicates")
        roles = sample["time_roles"]
        if not isinstance(roles, Mapping):
            _wrong("E-SCHEMA-001", f"{path}/time_roles", "a role-name to number object", type(roles).__name__)
        for role, role_value in roles.items():
            _text(role, f"{path}/time_roles")
            _number(role_value, f"{path}/time_roles/{role}")


def _validate_replicates(value: Any) -> None:
    replicates = _mapping(value, "/replicates", _REPLICATES_KEYS)
    _text_list(replicates["train_units"], "/replicates/train_units")
    _text_list(replicates["holdout_units"], "/replicates/holdout_units")


def _validate_analytes(value: Any) -> None:
    analytes = _mapping_list(value, "/analytes", _ANALYTE_KEYS)
    _unique_ids(
        tuple(_text(item["analyte_id"], f"/analytes/{index}/analyte_id") for index, item in enumerate(analytes)),
        "/analytes",
    )
    for index, analyte in enumerate(analytes):
        path = f"/analytes/{index}"
        _text(analyte["analyte_id"], f"{path}/analyte_id")
        _text(analyte["modality"], f"{path}/modality")
        _text(analyte["observed_unit"], f"{path}/observed_unit")
        _text(analyte["concentration_unit"], f"{path}/concentration_unit")
        _text_list(analyte["batch_ids"], f"{path}/batch_ids")


def _validate_calibration(value: Any, file_ids: tuple[str, ...]) -> None:
    binding = _optional_mapping(value, "/calibration", _CALIBRATION_BINDING_KEYS)
    if binding is None:
        return
    file_id = _text(binding["file_id"], "/calibration/file_id")
    if file_id not in file_ids:
        _wrong(
            "E-SCHEMA-001", "/calibration/file_id",
            f"one of the declared file IDs {list(file_ids)}", file_id,
            remedy="Every evidence binding must resolve to a byte-pinned source file.",
        )


def _validate_preregistration(value: Any, file_ids: tuple[str, ...]) -> None:
    binding = _optional_mapping(value, "/preregistration", _PREREGISTRATION_BINDING_KEYS)
    if binding is None:
        return
    file_id = _text(binding["file_id"], "/preregistration/file_id")
    if file_id not in file_ids:
        _wrong(
            "E-SCHEMA-001", "/preregistration/file_id",
            f"one of the declared file IDs {list(file_ids)}", file_id,
            remedy="The preregistration must bind a byte-pinned source file.",
        )
    _text(binding["registered_at"], "/preregistration/registered_at")
    _text_or_none(binding["target_fit_started_at"], "/preregistration/target_fit_started_at")
    _sha256(binding["bound_sha256"], "/preregistration/bound_sha256")
    review = _mapping(binding["review"], "/preregistration/review", _REVIEW_KEYS)
    _text(review["reviewer"], "/preregistration/review/reviewer")
    _text(review["reviewed_at"], "/preregistration/review/reviewed_at")
    _enum(review["status"], "/preregistration/review/status", REVIEW_STATUSES)


def _validate_evidence(value: Any, file_ids: tuple[str, ...]) -> None:
    evidence = _mapping(value, "/evidence", _EVIDENCE_KEYS)
    for layer in EVIDENCE_LAYERS:
        entry = _optional_mapping(
            evidence[layer], f"/evidence/{layer}", _EVIDENCE_LAYER_KEYS
        )
        if entry is None:
            continue
        path = f"/evidence/{layer}"
        file_id = _text(entry["file_id"], f"{path}/file_id")
        if file_id not in file_ids:
            _wrong(
                "E-SCHEMA-001", f"{path}/file_id",
                f"one of the declared file IDs {list(file_ids)}", file_id,
                remedy="Every evidence layer must bind a byte-pinned source file.",
            )
        _integer(entry["records"], f"{path}/records")
        _text_list(entry["source_classes"], f"{path}/source_classes")
        _enum(entry["review_status"], f"{path}/review_status", REVIEW_STATUSES)
    overlay = _optional_mapping(evidence["overlay"], "/evidence/overlay", _OVERLAY_BINDING_KEYS)
    if overlay is not None:
        file_id = _text(overlay["file_id"], "/evidence/overlay/file_id")
        if file_id not in file_ids:
            _wrong(
                "E-SCHEMA-001", "/evidence/overlay/file_id",
                f"one of the declared file IDs {list(file_ids)}", file_id,
                remedy="The executable overlay must bind a byte-pinned evidence file.",
            )
        _integer(overlay["parameter_count"], "/evidence/overlay/parameter_count")


def _validate_manifest_payload(payload: Any) -> tuple[str, ...]:
    """Validate the strict manifest envelope and return its ordered file IDs."""

    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", "/", "a JSON object manifest", type(payload).__name__)
    root = _mapping(payload, "/", _TOP_LEVEL_KEYS)
    if root["schema"] != ADMISSION_MANIFEST_SCHEMA:
        _wrong(
            "E-SCHEMA-001", "/schema", ADMISSION_MANIFEST_SCHEMA, root["schema"],
            remedy="A different manifest schema requires a new admission contract.",
        )
    _text(root["manifest_id"], "/manifest_id")
    if root["manifest_version"] != ADMISSION_MANIFEST_VERSION:
        _wrong(
            "E-SCHEMA-001", "/manifest_version",
            ADMISSION_MANIFEST_VERSION, root["manifest_version"],
        )
    _text(root["reviewer"], "/reviewer")
    _validate_request(root["request"])
    _validate_policy(root["policy"])
    _validate_source(root["source"])
    _validate_context(root["context"])
    _validate_time(root["time"])
    intervention_ids = _validate_interventions(root["interventions"])
    _validate_samples(root["samples"])
    _validate_replicates(root["replicates"])
    _validate_analytes(root["analytes"])
    files = root["source"]["files"]
    file_ids = tuple(entry["file_id"] for entry in files)
    _validate_calibration(root["calibration"], file_ids)
    _validate_preregistration(root["preregistration"], file_ids)
    _validate_evidence(root["evidence"], file_ids)

    if root["source"]["taxon_id"] != root["context"]["taxon_id"]:
        _wrong(
            "E-SCHEMA-001", "/context/taxon_id",
            "the source taxon ID (one fixed context)", root["context"]["taxon_id"],
            remedy="A single manifest declares one taxon; cross-taxon stitching is refused, not merged.",
        )
    if root["source"]["cell_context"] != root["context"]["cell_context"]:
        _wrong(
            "E-SCHEMA-001", "/context/cell_context",
            "the source cell context (one fixed context)", root["context"]["cell_context"],
            remedy="A single manifest declares one reviewed cell context.",
        )

    # Cross-reference integrity: declared samples must belong to declared arms and
    # batches.  This is envelope integrity, not a scientific check; the checks
    # below report missing evidence instead of raising.
    declared_batches = root["context"]["batches"]
    batch_ids: tuple[str, ...] = ()
    if declared_batches is not None:
        batch_ids = tuple(entry["batch_id"] for entry in declared_batches)
    for index, sample in enumerate(root["samples"]):
        path = f"/samples/{index}"
        if sample["intervention_id"] not in intervention_ids:
            _wrong(
                "E-SCHEMA-001", f"{path}/intervention_id",
                f"one of the declared intervention IDs {list(intervention_ids)}",
                sample["intervention_id"],
                remedy="A dangling sample arm reference cannot be admitted.",
            )
        if declared_batches is not None and sample["batch_id"] not in batch_ids:
            _wrong(
                "E-SCHEMA-001", f"{path}/batch_id",
                f"one of the declared batch IDs {list(batch_ids)}", sample["batch_id"],
                remedy="A dangling sample batch reference cannot be admitted.",
            )
    for index, analyte in enumerate(root["analytes"]):
        if declared_batches is not None:
            unknown = sorted(set(analyte["batch_ids"]) - set(batch_ids))
            if unknown:
                _wrong(
                    "E-SCHEMA-001", f"/analytes/{index}/batch_ids",
                    f"declared batch IDs {list(batch_ids)}", unknown,
                    remedy="An analyte binding must resolve to a declared batch.",
                )
    return file_ids


# ---------------------------------------------------------------------------
# Frozen public objects


@dataclass(frozen=True)
class G4Check(FrozenSpec):
    """One re-verifiable G4 admission check result.

    ``observed`` and ``required`` carry only IDs, digests and summary numbers --
    never source payload bytes or a local absolute path.  A ``PASS`` must bind a
    content digest; any other status must explain its blocker and remedy.
    """

    check_id: str
    status: TestStatus | str
    observed: Mapping[str, Any] = FrozenMap()
    required: Mapping[str, Any] = FrozenMap()
    evidence_digest: str | None = None
    blocker: str = ""
    remedy: str = ""

    def __post_init__(self) -> None:
        if self.check_id not in CHECK_IDS:
            _wrong(
                "E-SCHEMA-001", "/check_id",
                f"one of the canonical G4 check IDs {list(CHECK_IDS)}", self.check_id,
            )
        try:
            status = TestStatus(self.status)
        except ValueError:
            _wrong(
                "E-SCHEMA-001", "/status",
                [item.value for item in TestStatus], self.status,
            )
        object.__setattr__(self, "status", status)
        if not isinstance(self.observed, Mapping):
            _wrong("E-SCHEMA-001", "/observed", "a summary object", type(self.observed).__name__)
        if not isinstance(self.required, Mapping):
            _wrong("E-SCHEMA-001", "/required", "a requirement object", type(self.required).__name__)
        object.__setattr__(self, "evidence_digest", _sha256(self.evidence_digest, "/evidence_digest", optional=True))
        for name in ("blocker", "remedy"):
            if not isinstance(getattr(self, name), str):
                _wrong("E-SCHEMA-001", f"/{name}", "a string", getattr(self, name))
        if self.status is TestStatus.PASS:
            if self.evidence_digest is None:
                _wrong(
                    "E-REF-001", "/evidence_digest",
                    "a content digest for a PASS check", None,
                    remedy="A PASS must bind the bytes it evaluated.",
                )
            if self.blocker or self.remedy:
                _wrong(
                    "E-SCHEMA-001", "/blocker",
                    "no blocker/remedy on a PASS check", [self.blocker, self.remedy],
                )
        else:
            if not self.blocker.strip() or not self.remedy.strip():
                _wrong(
                    "E-SCHEMA-001", "/blocker",
                    "a blocker and remedy for every non-PASS check", [self.blocker, self.remedy],
                    remedy="Missing evidence must name its gap and the material that unblocks it.",
                )
        super().__post_init__()

    @property
    def passed(self) -> bool:
        return self.status is TestStatus.PASS

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status.value,
            "observed": _jsonable(self.observed),
            "required": _jsonable(self.required),
            "evidence_digest": self.evidence_digest,
            "blocker": self.blocker,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class G4AdmissionReport(FrozenSpec):
    """Frozen G4 admission decision with its reproducible check array.

    ``GO`` is allowed only when every canonical check is ``PASS``.  The report is
    a precondition statement: it does not open ``fit_ready`` / ``identify_ready``
    and does not depend on optimisation results.
    """

    schema: str
    manifest_digest: str
    request_digest: str
    question_digest: str
    data_digest: str
    policy_digest: str
    reviewer: str
    decision: str
    checks: tuple[G4Check, ...]
    blockers: tuple[str, ...]
    remedies: tuple[str, ...]
    validation: ValidationReport = ValidationReport()

    def __post_init__(self) -> None:
        if self.schema != ADMISSION_REPORT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", ADMISSION_REPORT_SCHEMA, self.schema)
        for name in (
            "manifest_digest",
            "request_digest",
            "question_digest",
            "data_digest",
            "policy_digest",
        ):
            _sha256(getattr(self, name), f"/{name}")
        if not isinstance(self.reviewer, str) or not self.reviewer.strip():
            _wrong("E-SCHEMA-001", "/reviewer", "a non-empty reviewer ID", self.reviewer)
        if self.decision not in DECISIONS:
            _wrong("E-SCHEMA-001", "/decision", sorted(DECISIONS), self.decision)
        checks = tuple(self.checks)
        if not all(isinstance(item, G4Check) for item in checks):
            _wrong("E-SCHEMA-001", "/checks", "G4Check entries", checks)
        if tuple(item.check_id for item in checks) != CHECK_IDS:
            _wrong(
                "E-SCHEMA-001", "/checks",
                f"exactly the canonical checks in order {list(CHECK_IDS)}",
                [item.check_id for item in checks],
            )
        if not isinstance(self.validation, ValidationReport):
            _wrong("E-SCHEMA-001", "/validation", "a ValidationReport", type(self.validation).__name__)
        all_passed = all(item.passed for item in checks)
        expected_decision = DECISION_GO if all_passed else DECISION_NO_GO
        if self.decision != expected_decision:
            _wrong(
                "E-SCHEMA-001", "/decision",
                f"{expected_decision} (GO only when every check PASSes)",
                self.decision,
                remedy="Do not narrow a failing gate: fix the evidence or keep NO_GO.",
            )
        if self.decision == DECISION_GO and not self.validation.ok:
            _wrong("E-SCHEMA-001", "/decision", "GO with no schema errors", self.validation.errors)
        blockers = tuple(self.blockers)
        remedies = tuple(self.remedies)
        expected_blockers = tuple(
            sorted(f"{item.check_id}: {item.blocker}" for item in checks if not item.passed)
        )
        expected_remedies = tuple(
            sorted(f"{item.check_id}: {item.remedy}" for item in checks if not item.passed)
        )
        if blockers != expected_blockers:
            _wrong("E-SCHEMA-001", "/blockers", list(expected_blockers), list(blockers))
        if remedies != expected_remedies:
            _wrong("E-SCHEMA-001", "/remedies", list(expected_remedies), list(remedies))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def go(self) -> bool:
        return self.decision == DECISION_GO

    @property
    def ok(self) -> bool:
        return self.go

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(item.check_id for item in self.checks if not item.passed)

    @property
    def disabled_gates(self) -> tuple[str, ...]:
        """Downstream gates that stay closed unless this report is GO."""

        return (
            "real_data_binding_ready",
            "fit_ready",
            "identify_ready",
            "mechanism_claim_ready",
        )

    @property
    def status(self) -> TestStatus:
        if self.go:
            return TestStatus.PASS
        statuses = {item.status for item in self.checks}
        if TestStatus.FAIL in statuses:
            return TestStatus.FAIL
        if TestStatus.NUMERICALLY_UNRESOLVED in statuses:
            return TestStatus.NUMERICALLY_UNRESOLVED
        return TestStatus.NOT_TESTABLE

    def check(self, check_id: str) -> G4Check:
        for item in self.checks:
            if item.check_id == check_id:
                return item
        raise KeyError(check_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "manifest_digest": self.manifest_digest,
            "request_digest": self.request_digest,
            "question_digest": self.question_digest,
            "data_digest": self.data_digest,
            "policy_digest": self.policy_digest,
            "reviewer": self.reviewer,
            "decision": self.decision,
            "status": self.status.value,
            "checks": [item.to_dict() for item in self.checks],
            "blockers": list(self.blockers),
            "remedies": list(self.remedies),
            "disabled_gates": list(self.disabled_gates),
            "validation": _validation_dict(self.validation),
            "report_digest": self.digest,
        }


@dataclass(frozen=True)
class AdmissionManifest(FrozenSpec):
    """One validated strict admission manifest bound to its fixture root.

    ``payload`` is the frozen declaration; ``root`` is the local directory that
    relative evidence paths resolve against.  The manifest ``digest`` covers the
    declaration only, so relocating an identical fixture does not change it.
    """

    payload: Mapping[str, Any]
    root: str
    manifest_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.payload, Mapping):
            _wrong("E-SCHEMA-001", "/", "a manifest object", type(self.payload).__name__)
        if not isinstance(self.root, str) or not self.root:
            _wrong("E-SCHEMA-001", "/root", "a fixture root", self.root)
        if not isinstance(self.manifest_id, str) or not self.manifest_id.strip():
            _wrong("E-SCHEMA-001", "/manifest_id", "a non-empty manifest ID", self.manifest_id)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            canonical_json(dict(self.payload)).encode("utf-8")
        ).hexdigest()

    @property
    def root_path(self) -> Path:
        return Path(self.root)


# ---------------------------------------------------------------------------
# Deterministic serialization helpers


def _jsonable(value: Any) -> Any:
    """Return a JSON-safe plain-data copy of a declaration value."""

    return json.loads(canonical_json(value))


def _validation_dict(validation: ValidationReport) -> dict[str, Any]:
    return {
        "ok": validation.ok,
        "diagnostics": [
            {
                "code": item.code,
                "severity": item.severity.value,
                "stage": item.stage.value,
                "path": item.path,
                "expected": _jsonable(item.expected),
                "actual": _jsonable(item.actual),
                "blocking_scope": (
                    item.blocking_scope.value if item.blocking_scope is not None else None
                ),
                "claim_ids": list(item.claim_ids),
                "remedy": item.remedy,
            }
            for item in validation.diagnostics
        ],
    }


# ---------------------------------------------------------------------------
# Loading


def load_admission_manifest(path: str | Path) -> AdmissionManifest:
    """Load and strictly validate one G4 admission manifest.

    ``path`` may be a manifest JSON file or a fixture directory containing
    ``manifest.json``.  Any strict-schema violation raises
    :class:`cytoweave.errors.ContractError` with a registered ``E-SCHEMA-001`` /
    ``E-REF-001`` diagnostic; a *missing evidence item* inside a schema-valid
    manifest is not a load error and is reported by the G4 checks instead.
    """

    target = Path(path)
    if target.is_dir():
        target = target / "manifest.json"
    root = target.parent.resolve()
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as error:
        _wrong(
            "E-SCHEMA-001", "/",
            "a readable UTF-8 manifest file", type(error).__name__,
            remedy="The admission manifest must be a regular readable file.",
        )
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        _wrong(
            "E-SCHEMA-001", "/",
            "valid UTF-8 JSON text", "unparseable manifest text",
            remedy="A truncated or non-JSON manifest is rejected, never guessed.",
        )
    _validate_manifest_payload(payload)
    return AdmissionManifest(
        payload=payload,
        root=str(root),
        manifest_id=payload["manifest_id"],
    )


# ---------------------------------------------------------------------------
# Shared check plumbing


def _file_index(manifest: AdmissionManifest) -> Mapping[str, Mapping[str, Any]]:
    return {
        entry["file_id"]: entry for entry in manifest.payload["source"]["files"]
    }


def _read_bound_bytes(
    manifest: AdmissionManifest, entry: Mapping[str, Any]
) -> tuple[bytes | None, str]:
    """Read one evidence file from the manifest root; return (bytes, error)."""

    root = manifest.root_path.resolve()
    candidate = root / entry["path"]
    try:
        resolved = candidate.resolve()
    except OSError:
        return None, "unresolvable_path"
    if not resolved.is_relative_to(root):
        return None, "path_escape"
    try:
        return resolved.read_bytes(), ""
    except OSError as error:
        return None, type(error).__name__


def _json_object(data: bytes) -> Mapping[str, Any] | None:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def _status(
    failures: bool, numerically_unresolved: bool, not_testable: bool
) -> TestStatus:
    if failures:
        return TestStatus.FAIL
    if numerically_unresolved:
        return TestStatus.NUMERICALLY_UNRESOLVED
    if not_testable:
        return TestStatus.NOT_TESTABLE
    return TestStatus.PASS


def _make_check(
    check_id: str,
    status: TestStatus,
    observed: Mapping[str, Any],
    required: Mapping[str, Any],
    *,
    evidence_digest: str | None,
    blocker: str = "",
    remedy: str = "",
) -> G4Check:
    if status is TestStatus.PASS:
        return G4Check(
            check_id=check_id,
            status=status,
            observed=observed,
            required=required,
            evidence_digest=evidence_digest,
        )
    return G4Check(
        check_id=check_id,
        status=status,
        observed=observed,
        required=required,
        evidence_digest=evidence_digest,
        blocker=blocker,
        remedy=remedy,
    )


# ---------------------------------------------------------------------------
# BYTES_LICENSE


def _check_bytes_license(
    manifest: AdmissionManifest, files: Mapping[str, Mapping[str, Any]]
) -> G4Check:
    policy = manifest.payload["policy"]
    required = {
        "all_files_readable": True,
        "declared_bytes_and_sha256_match": True,
        "terms_status": "effective",
        "fixture_licenses": list(policy["allowed_fixture_licenses"]),
    }
    failures: list[str] = []
    untestable: list[str] = []
    verified: list[dict[str, Any]] = []
    licenses: set[str] = set()
    distributions: set[str] = set()
    total_bytes = 0
    if not files:
        failures.append("no source files declared")
    for file_id in sorted(files):
        entry = files[file_id]
        distribution = str(entry["distribution"])
        distributions.add(distribution)
        total_bytes += int(entry["bytes"])
        license_record = entry["license"]
        if license_record is None:
            failures.append(f"{file_id}: no license declaration")
        else:
            licenses.add(str(license_record["id"]))
            terms = str(license_record["terms_status"])
            redistribution = str(license_record["redistribution"])
            if terms != "effective":
                untestable.append(f"{file_id}: license terms {terms}")
            if distribution == "deterministic_fixture":
                if redistribution != "allowed":
                    failures.append(f"{file_id}: non-redistributable deterministic fixture")
                elif str(license_record["id"]) not in policy["allowed_fixture_licenses"]:
                    failures.append(f"{file_id}: license outside the fixture allow-list")
        data, error = _read_bound_bytes(manifest, entry)
        if data is None:
            failures.append(f"{file_id}: unreadable ({error})")
            verified.append(
                {"file_id": file_id, "sha256": str(entry["sha256"]), "bytes": int(entry["bytes"]), "verified": False}
            )
            continue
        actual_sha = hashlib.sha256(data).hexdigest()
        matches = len(data) == int(entry["bytes"]) and actual_sha == str(entry["sha256"])
        if not matches:
            failures.append(
                f"{file_id}: declared {int(entry['bytes'])} B / {entry['sha256']} "
                f"but read {len(data)} B / {actual_sha}"
            )
        verified.append(
            {"file_id": file_id, "sha256": actual_sha, "bytes": len(data), "verified": matches}
        )
    status = _status(bool(failures), False, bool(untestable))
    digest = stable_digest(
        {"files": sorted(verified, key=lambda item: item["file_id"]), "licenses": sorted(licenses)}
    )
    reasons = failures + untestable
    return _make_check(
        "BYTES_LICENSE",
        status,
        {
            "file_count": len(files),
            "verified_count": sum(1 for item in verified if item["verified"]),
            "total_declared_bytes": total_bytes,
            "distributions": sorted(distributions),
            "licenses": sorted(licenses),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker=(
            "; ".join(reasons)
            if status is TestStatus.FAIL
            else "; ".join(untestable)
        ),
        remedy=(
            "Provide the fixed, authorized source bytes with matching length and SHA-256, "
            "a fixed version, and an effective license with an explicit redistribution "
            "decision (local_only or a redistributable minimal deterministic fixture)."
        ),
    )


# ---------------------------------------------------------------------------
# CONTEXT_NO_STITCH


def _check_context(manifest: AdmissionManifest) -> G4Check:
    payload = manifest.payload
    source = payload["source"]
    context = payload["context"]
    required = {
        "one_taxon": int(source["taxon_id"]),
        "one_cell_context": str(source["cell_context"]),
        "cell_context_reviewed": True,
        "exact_map_complete": True,
        "no_decisive_batch_confounding": True,
    }
    failures: list[str] = []
    untestable: list[str] = []
    exact_entries: list[dict[str, Any]] = []
    for entry in context["exact_map"]:
        exact_entries.append(
            {
                "entity_id": str(entry["entity_id"]),
                "target_id": str(entry["target_id"]),
                "taxon_id": int(entry["taxon_id"]),
                "cell_context": str(entry["cell_context"]),
            }
        )
    if not exact_entries:
        failures.append("no sample/target/state exact-map entries")
    for entry in exact_entries:
        if entry["taxon_id"] != int(context["taxon_id"]):
            failures.append(
                f"{entry['entity_id']}: taxon {entry['taxon_id']} != {int(context['taxon_id'])}"
            )
        if entry["cell_context"] != str(context["cell_context"]):
            failures.append(
                f"{entry['entity_id']}: cell context {entry['cell_context']!r} "
                f"!= {str(context['cell_context'])!r}"
            )
    if not bool(context["cell_context_reviewed"]):
        untestable.append("cell context is not declared as reviewed")

    samples = payload["samples"]
    batch_profiles: dict[str, dict[str, set[Any]]] = {}
    for sample in samples:
        profile = batch_profiles.setdefault(
            str(sample["batch_id"]), {"interventions": set(), "times": set()}
        )
        profile["interventions"].add(str(sample["intervention_id"]))
        profile["times"].add(float(sample["time_roles"]["collection"]))
    declared_batches = context["batches"]
    batch_count = 0
    if declared_batches is None:
        untestable.append("no batch table declared; confounding cannot be assessed")
    else:
        batch_count = len(declared_batches)
        declared: dict[str, dict[str, set[Any]]] = {}
        for batch in declared_batches:
            batch_id = str(batch["batch_id"])
            declared[batch_id] = {
                "interventions": {str(item) for item in batch["interventions"]},
                "times": {float(item) for item in batch["times"]},
            }
        if set(declared) != set(batch_profiles):
            failures.append(
                f"declared batches {sorted(declared)} do not match sample batches {sorted(batch_profiles)}"
            )
        for batch_id in sorted(set(declared) & set(batch_profiles)):
            if declared[batch_id]["interventions"] != batch_profiles[batch_id]["interventions"]:
                failures.append(f"batch {batch_id}: declared interventions do not match samples")
            if declared[batch_id]["times"] != batch_profiles[batch_id]["times"]:
                failures.append(f"batch {batch_id}: declared times do not match samples")
        if batch_count < 2:
            untestable.append("fewer than two batches; confounding cannot be assessed")

    def _aliased(left_support: set[str], right_support: set[str], factor: str) -> bool:
        if not left_support or not right_support or left_support & right_support:
            return False
        for batch_id in left_support | right_support:
            profile = batch_profiles.get(batch_id)
            if profile is None or len(profile[factor]) != 1:
                return False
        return True

    supports: dict[str, set[str]] = {}
    for sample in samples:
        supports.setdefault(str(sample["intervention_id"]), set()).add(str(sample["batch_id"]))
    interventions = sorted(supports)
    confounded: list[str] = []
    for left_index, left in enumerate(interventions):
        for right in interventions[left_index + 1:]:
            if _aliased(supports[left], supports[right], "interventions"):
                confounded.append(f"batch x intervention: {left} vs {right}")
    time_supports: dict[float, set[str]] = {}
    for sample in samples:
        time_supports.setdefault(float(sample["time_roles"]["collection"]), set()).add(
            str(sample["batch_id"])
        )
    design_times = sorted(time_supports)
    for left_index, left in enumerate(design_times):
        for right in design_times[left_index + 1:]:
            if _aliased(time_supports[left], time_supports[right], "times"):
                confounded.append(f"batch x time: {left:g} vs {right:g}")
    if confounded:
        failures.extend(confounded)
    if declared_batches is not None and batch_count < 2 and not failures:
        untestable.append("a single batch cannot separate batch from intervention/time")
    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest(
        {
            "taxon_id": int(context["taxon_id"]),
            "cell_context": str(context["cell_context"]),
            "exact_map": sorted(exact_entries, key=lambda item: item["entity_id"]),
        }
    )
    return _make_check(
        "CONTEXT_NO_STITCH",
        status,
        {
            "taxon_id": int(context["taxon_id"]),
            "cell_context": str(context["cell_context"]),
            "exact_map_entries": len(exact_entries),
            "batch_count": batch_count,
            "interventions": interventions,
            "design_times": design_times,
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Bind samples, targets and states to one reviewed taxon/cell context, keep one "
            "exact-map entry per entity, and cross batches, arms and physical times so the "
            "batch effect is separable from the intervention and time effects."
        ),
    )


# ---------------------------------------------------------------------------
# TIME


def _check_time(manifest: AdmissionManifest) -> G4Check:
    payload = manifest.payload
    time = payload["time"]
    policy = payload["policy"]
    required_roles = tuple(policy["required_time_roles"])
    required = {
        "kind": "physical",
        "unit": "time dimension",
        "origin": "declared",
        "roles": list(required_roles),
        "monotonic_grid": True,
        "sample_times_on_grid": True,
    }
    failures: list[str] = []
    untestable: list[str] = []
    kind = str(time["kind"])
    unit = str(time["unit"])
    origin = str(time["origin"])
    roles = tuple(str(item) for item in time["roles"])
    grid = [float(item) for item in time["grid"]]
    if kind != "physical":
        failures.append(f"time kind {kind!r} is not physical")
    try:
        parsed_unit = parse_unit(unit) if unit else None
    except UnitParseError:
        parsed_unit = None
    if parsed_unit is None:
        failures.append("missing or unparseable time unit")
    elif not compatible(parsed_unit, "s"):
        failures.append(f"unit {unit!r} is not a time dimension")
    if not origin.strip():
        failures.append("missing time origin")
    missing_roles = sorted(set(required_roles) - set(roles))
    if missing_roles:
        failures.append(f"manifest time roles missing {missing_roles}")
    if not grid:
        failures.append("empty design time grid")
    elif any(right <= left for left, right in zip(grid, grid[1:])):
        failures.append("design time grid is not strictly increasing")

    grid_values = set(grid)
    samples = payload["samples"]
    if not samples:
        failures.append("no samples to place on the time grid")
    sample_issues = 0
    for sample in samples:
        sample_roles = sample["time_roles"]
        for role in roles:
            if role not in sample_roles:
                failures.append(f"{sample['sample_id']}: missing time role {role!r}")
                sample_issues += 1
        if "collection" in sample_roles and float(sample_roles["collection"]) not in grid_values:
            failures.append(
                f"{sample['sample_id']}: collection time {float(sample_roles['collection']):g} "
                "is not a design grid value"
            )
            sample_issues += 1
        for role, role_value in sample_roles.items():
            if float(role_value) < 0.0:
                failures.append(f"{sample['sample_id']}: negative time role {role!r}")
                sample_issues += 1
    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest(
        {"kind": kind, "unit": unit, "origin": origin, "roles": sorted(roles), "grid": grid}
    )
    return _make_check(
        "TIME",
        status,
        {
            "kind": kind,
            "unit": unit,
            "origin": origin,
            "roles": sorted(roles),
            "grid": grid,
            "sample_count": len(samples),
            "issue_count": len(reasons),
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Declare a physical time axis with an explicit unit and origin, bind the "
            "collection/intervention/processing roles per channel, and place every repeated "
            "sample on one strictly monotonic design grid. Pseudo-time and ordered cross-"
            "sections cannot establish a physical trajectory."
        ),
    )


# ---------------------------------------------------------------------------
# INTERVENTION


def _check_intervention(manifest: AdmissionManifest) -> G4Check:
    payload = manifest.payload
    arms = payload["interventions"]
    required = {
        "executable_directive": True,
        "target_mapped_exactly": True,
        "dose": "value and unit",
        "exposure_start": "finite physical time",
        "efficiency": "measured or declared",
        "control_ref": "resolvable matched control",
        "target_only": "must not appear in a mechanism request",
    }
    failures: list[str] = []
    untestable: list[str] = []
    executable = 0
    target_only: list[str] = []
    unknown_efficiency: list[str] = []
    if not arms:
        failures.append("no intervention arms declared")
    vehicle_arms = [arm for arm in arms if str(arm["class"]) == "vehicle"]
    if not vehicle_arms:
        failures.append("no vehicle control arm declared")
    for arm in arms:
        arm_id = str(arm["intervention_id"])
        if str(arm["mapping"]) == "target_only":
            target_only.append(arm_id)
            failures.append(
                f"{arm_id}: target_only mapping cannot support a mechanism request"
            )
        directive = arm["directive"]
        if directive is None or not (
            str(directive["directive_id"]).strip()
            and str(directive["operator"]).strip()
            and str(directive["target_ref"]).strip()
        ):
            failures.append(f"{arm_id}: missing executable directive")
        target = arm["target"]
        if arm["class"] != "vehicle":
            if target is None:
                failures.append(f"{arm_id}: no target mapping")
            elif not bool(target["exact"]) or not str(target["mapped_ref"]).strip():
                failures.append(f"{arm_id}: target mapping is not exact")
            dose = arm["dose"]
            if dose is None:
                failures.append(f"{arm_id}: missing dose")
            else:
                value = dose["value"]
                if value is None or float(value) < 0.0:
                    failures.append(f"{arm_id}: missing or negative dose value")
                dose_unit = str(dose["unit"])
                try:
                    parse_unit(dose_unit) if dose_unit else None
                except UnitParseError:
                    failures.append(f"{arm_id}: unparseable dose unit")
                if not dose_unit.strip():
                    failures.append(f"{arm_id}: missing dose unit")
            if arm["control_id"] is None:
                failures.append(f"{arm_id}: missing matched control")
        if float(arm["exposure_start"]) < 0.0:
            failures.append(f"{arm_id}: negative exposure start")
        efficiency = arm["efficiency"]
        if str(efficiency["status"]) == "unknown":
            unknown_efficiency.append(arm_id)
            untestable.append(f"{arm_id}: intervention efficiency unknown")
        elif efficiency["value"] is None:
            failures.append(f"{arm_id}: declared efficiency has no value")
        else:
            executable += 1
    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest(
        {
            "arms": [
                {
                    "intervention_id": str(arm["intervention_id"]),
                    "class": str(arm["class"]),
                    "mapping": str(arm["mapping"]),
                    "target": None if arm["target"] is None else dict(arm["target"]),
                    "directive": None if arm["directive"] is None else dict(arm["directive"]),
                    "dose": None if arm["dose"] is None else dict(arm["dose"]),
                    "exposure_start": float(arm["exposure_start"]),
                    "efficiency": dict(arm["efficiency"]),
                    "control_id": None if arm["control_id"] is None else str(arm["control_id"]),
                }
                for arm in arms
            ]
        }
    )
    return _make_check(
        "INTERVENTION",
        status,
        {
            "arms": len(arms),
            "vehicle_arms": len(vehicle_arms),
            "executable_arms": executable,
            "target_only_arms": target_only,
            "unknown_efficiency_arms": unknown_efficiency,
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Map every arm to an executable directive and an exact target/parameter, record "
            "dose, exposure and a matched control with traceable efficiency, and replace any "
            "target_only annotation with an executable mechanism mapping (or keep the gate "
            "closed)."
        ),
    )


# ---------------------------------------------------------------------------
# REPLICATES


def _check_replicates(manifest: AdmissionManifest) -> G4Check:
    payload = manifest.payload
    samples = payload["samples"]
    policy = payload["policy"]
    minimum = int(policy["min_biological_units"])
    required = {
        "unique_sample_ids": True,
        "unique_biological_units": True,
        "technically_nested_replicates": True,
        "split_assignment_complete": True,
        "min_biological_units_per_condition_time": minimum,
    }
    failures: list[str] = []
    untestable: list[str] = []
    sample_ids = [str(sample["sample_id"]) for sample in samples]
    biological_ids = [str(sample["biological_unit_id"]) for sample in samples]
    technical_ids: list[str] = []
    for sample in samples:
        technical_ids.extend(str(item) for item in sample["technical_replicates"])
        if not sample["technical_replicates"]:
            failures.append(f"{sample['sample_id']}: no technical replicate ID")
    for name, values in (
        ("sample", sample_ids),
        ("biological unit", biological_ids),
        ("technical replicate", technical_ids),
    ):
        duplicates = sorted({item for item in values if values.count(item) > 1})
        if duplicates:
            failures.append(f"duplicate {name} IDs: {duplicates}")
    if not samples:
        failures.append("no samples declared")

    groups: dict[tuple[str, float], set[str]] = {}
    for sample in samples:
        key = (
            str(sample["intervention_id"]),
            float(sample["time_roles"]["collection"]),
        )
        groups.setdefault(key, set()).add(str(sample["biological_unit_id"]))
    below = [
        f"{intervention}@{time:g}: {len(units)} independent unit(s)"
        for (intervention, time), units in sorted(groups.items())
        if len(units) < minimum
    ]
    if below:
        untestable.append(
            f"{len(below)} condition x time group(s) below the {minimum}-unit guidance: "
            + "; ".join(below)
        )

    replicates = payload["replicates"]
    train = tuple(str(item) for item in replicates["train_units"])
    holdout = tuple(str(item) for item in replicates["holdout_units"])
    train_set = set(train)
    holdout_set = set(holdout)
    known_units = set(biological_ids)
    if not train:
        failures.append("no train biological units declared")
    if not holdout:
        failures.append("no holdout biological units declared")
    overlap = sorted(train_set & holdout_set)
    if overlap:
        failures.append(f"units in both train and holdout: {overlap}")
    unknown = sorted((train_set | holdout_set) - known_units)
    if unknown:
        failures.append(f"split references unknown biological units: {unknown}")
    unassigned = sorted(known_units - (train_set | holdout_set))
    if unassigned:
        failures.append(f"biological units without a split: {unassigned}")

    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest(
        {
            "samples": sorted(sample_ids),
            "biological_units": sorted(biological_ids),
            "technical": sorted(technical_ids),
            "train": sorted(train),
            "holdout": sorted(holdout),
        }
    )
    return _make_check(
        "REPLICATES",
        status,
        {
            "samples": len(samples),
            "biological_units": len(known_units),
            "technical_replicates": len(technical_ids),
            "train_units": len(train_set),
            "holdout_units": len(holdout_set),
            "condition_time_groups": len(groups),
            "groups_below_minimum": len(below),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Give every observation a unique sample ID, nest technical replicates inside one "
            "biological unit, assign each unit to exactly one train/holdout split, and include "
            f"at least {minimum} independent biological units for every condition x time; "
            "record the achieved count as adequacy evidence."
        ),
    )


# ---------------------------------------------------------------------------
# CALIBRATION


_CALIBRATION_CONTENT_KEYS = frozenset({"schema", "curves", "observed"})
_CURVE_KEYS = frozenset(
    {
        "calibration_id",
        "analyte_id",
        "batch_id",
        "kind",
        "concentration_unit",
        "concentration_range",
        "response_unit",
        "response_range",
        "lod",
        "loq",
        "uncertainty",
        "censoring_model",
        "fit_status",
    }
)
_OBSERVED_KEYS = frozenset({"analyte_id", "batch_id", "min", "max"})


def _range(value: Any) -> tuple[float, float] | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        return None
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(low) and math.isfinite(high)):
        return None
    return (low, high)


def _check_calibration(
    manifest: AdmissionManifest, files: Mapping[str, Mapping[str, Any]]
) -> G4Check:
    payload = manifest.payload
    policy = payload["policy"]
    binding = payload["calibration"]
    analytes = payload["analytes"]
    required = {
        "analyte_batch_binding": True,
        "response_range_covers_observations": True,
        "units_consistent": True,
        "lod_loq_uncertainty": True,
        "censoring_model": list(policy["allowed_censoring_models"]),
        "external_anchor": bool(policy["require_external_calibration_anchor"]),
    }
    failures: list[str] = []
    untestable: list[str] = []
    numerically_unresolved: list[str] = []
    curves: list[Mapping[str, Any]] = []
    observed: list[Mapping[str, Any]] = []
    actual_digest: str | None = None
    if binding is None:
        failures.append("no calibration binding declared")
    else:
        entry = files.get(str(binding["file_id"]))
        if entry is None:  # pragma: no cover - loader rejects dangling references
            failures.append("calibration binding does not resolve")
        else:
            data, error = _read_bound_bytes(manifest, entry)
            document = _json_object(data) if data is not None else None
            if data is None:
                failures.append(f"calibration evidence unreadable ({error})")
            elif document is None:
                failures.append("calibration evidence is not a JSON object")
            else:
                actual_digest = hashlib.sha256(data).hexdigest()
                keys = set(document)
                if keys != _CALIBRATION_CONTENT_KEYS:
                    failures.append("calibration evidence violates its content schema")
                else:
                    if document["schema"] != _CALIBRATION_FILE_SCHEMA:
                        failures.append("calibration evidence schema tag is unknown")
                    raw_curves = document["curves"]
                    raw_observed = document["observed"]
                    if not isinstance(raw_curves, Sequence) or isinstance(raw_curves, (str, bytes)):
                        failures.append("calibration curves are not a list")
                    else:
                        for index, curve in enumerate(raw_curves):
                            if not isinstance(curve, Mapping) or set(curve) != _CURVE_KEYS:
                                failures.append(f"calibration curve {index} violates its schema")
                                continue
                            curves.append(curve)
                    if not isinstance(raw_observed, Sequence) or isinstance(raw_observed, (str, bytes)):
                        failures.append("calibration observed ranges are not a list")
                    else:
                        for index, record in enumerate(raw_observed):
                            if not isinstance(record, Mapping) or set(record) != _OBSERVED_KEYS:
                                failures.append(f"calibration observation {index} violates its schema")
                                continue
                            observed.append(record)
    if not analytes:
        failures.append("no analytes declared")

    by_curve: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for curve in curves:
        try:
            curve_kind = str(curve["kind"])
            key = (str(curve["analyte_id"]), str(curve["batch_id"]))
        except KeyError:  # pragma: no cover - schema above guarantees keys
            failures.append("calibration curve is missing bound identifiers")
            continue
        by_curve.setdefault(key, []).append(curve)
        if curve_kind not in CALIBRATION_KINDS:
            failures.append(f"calibration curve {curve.get('calibration_id')}: unknown kind")
        if str(curve["fit_status"]) not in CALIBRATION_FIT_STATUSES:
            failures.append(f"calibration curve {curve.get('calibration_id')}: unknown fit status")
        elif str(curve["fit_status"]) == "unresolved":
            numerically_unresolved.append(str(curve["calibration_id"]))
        low, high = _range(curve["concentration_range"])
        if low is None or high is None or not low < high:
            failures.append(f"calibration curve {curve.get('calibration_id')}: invalid concentration range")
        response = _range(curve["response_range"])
        if response is None or not response[0] < response[1]:
            failures.append(f"calibration curve {curve.get('calibration_id')}: invalid response range")
        lod, loq = curve["lod"], curve["loq"]
        if lod is None or loq is None:
            untestable.append(f"calibration curve {curve.get('calibration_id')}: LOD/LOQ unknown")
        else:
            try:
                lod_value, loq_value = float(lod), float(loq)
            except (TypeError, ValueError):
                failures.append(f"calibration curve {curve.get('calibration_id')}: non-numeric LOD/LOQ")
            else:
                if not (math.isfinite(lod_value) and math.isfinite(loq_value)):
                    failures.append(f"calibration curve {curve.get('calibration_id')}: non-finite LOD/LOQ")
                elif lod_value <= 0.0 or loq_value < lod_value:
                    failures.append(f"calibration curve {curve.get('calibration_id')}: LOD/LOQ inconsistent")
        if curve["uncertainty"] is None:
            untestable.append(f"calibration curve {curve.get('calibration_id')}: uncertainty unknown")
        if str(curve["censoring_model"]) not in policy["allowed_censoring_models"]:
            failures.append(f"calibration curve {curve.get('calibration_id')}: censoring model not allowed")

    by_observed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for record in observed:
        try:
            by_observed[(str(record["analyte_id"]), str(record["batch_id"]))] = record
        except KeyError:  # pragma: no cover
            continue

    anchor_kinds: set[str] = set()
    for analyte in analytes:
        analyte_id = str(analyte["analyte_id"])
        for batch_id in [str(item) for item in analyte["batch_ids"]]:
            key = (analyte_id, batch_id)
            bound = by_curve.get(key, [])
            if not bound:
                failures.append(f"analyte {analyte_id} batch {batch_id}: no calibration object")
                continue
            record = by_observed.get(key)
            if record is None:
                failures.append(f"analyte {analyte_id} batch {batch_id}: no observed response range")
                continue
            observed_range = _range([record["min"], record["max"]])
            if observed_range is None:
                failures.append(f"analyte {analyte_id} batch {batch_id}: invalid observed range")
                continue
            if observed_range[0] <= 0.0:
                numerically_unresolved.append(
                    f"analyte {analyte_id} batch {batch_id}: non-positive observed intensity"
                )
            for curve in bound:
                anchor_kinds.add(str(curve["kind"]))
                if str(curve["analyte_id"]) != analyte_id or str(curve["batch_id"]) != batch_id:
                    failures.append(f"calibration curve binds the wrong analyte/batch for {analyte_id}")
                if str(curve["concentration_unit"]) != str(analyte["concentration_unit"]):
                    failures.append(
                        f"analyte {analyte_id} batch {batch_id}: concentration unit mismatch"
                    )
                if str(curve["response_unit"]) != str(analyte["observed_unit"]):
                    failures.append(f"analyte {analyte_id} batch {batch_id}: response unit mismatch")
                response = _range(curve["response_range"])
                if response is not None and (
                    observed_range[0] < response[0] or observed_range[1] > response[1]
                ):
                    failures.append(
                        f"analyte {analyte_id} batch {batch_id}: calibration response range "
                        f"[{response[0]:g}, {response[1]:g}] does not cover observations "
                        f"[{observed_range[0]:g}, {observed_range[1]:g}]"
                    )
                try:
                    parse_unit(str(curve["concentration_unit"])) if str(curve["concentration_unit"]) else None
                except UnitParseError:
                    failures.append(f"analyte {analyte_id} batch {batch_id}: unparseable concentration unit")
    if bool(policy["require_external_calibration_anchor"]) and not (
        anchor_kinds & ANCHOR_CALIBRATION_KINDS
    ):
        failures.append("no external quantitative calibration anchor")
    status = _status(bool(failures), bool(numerically_unresolved), bool(untestable))
    reasons = failures + numerically_unresolved + untestable
    declared_digest = stable_digest(
        {
            "analytes": [
                {
                    "analyte_id": str(item["analyte_id"]),
                    "observed_unit": str(item["observed_unit"]),
                    "concentration_unit": str(item["concentration_unit"]),
                    "batch_ids": [str(batch) for batch in item["batch_ids"]],
                }
                for item in analytes
            ],
            "calibration_file": None if binding is None else str(binding["file_id"]),
            "content_sha256": actual_digest,
        }
    )
    return _make_check(
        "CALIBRATION",
        status,
        {
            "analytes": len(analytes),
            "curves": len(curves),
            "observed_bindings": len(by_observed),
            "anchor_kinds": sorted(anchor_kinds),
            "unresolved_curves": sorted(numerically_unresolved),
            "issues": reasons,
        },
        required,
        evidence_digest=declared_digest,
        blocker="; ".join(reasons),
        remedy=(
            "Bind every calibration curve/internal standard/spike-in to exactly one analyte and "
            "batch, cover the measured response range, keep units consistent, declare LOD/LOQ, "
            "uncertainty and censoring model, and provide an external quantitative anchor when "
            "absolute claims are requested."
        ),
    )


# ---------------------------------------------------------------------------
# PREREGISTER


_PREREG_CONTENT_KEYS = frozenset(
    {"schema", "registered", "registered_at", "target_fit_started_at", "review"}
)
_REGISTERED_KEYS = frozenset(
    {
        "parameters",
        "candidates",
        "thresholds",
        "hard_constraints",
        "train_blocks",
        "holdout_blocks",
    }
)


def _parse_instant(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _check_preregister(
    manifest: AdmissionManifest, files: Mapping[str, Mapping[str, Any]]
) -> G4Check:
    payload = manifest.payload
    binding = payload["preregistration"]
    request = payload["request"]
    policy = payload["policy"]
    required = {
        "sha_bound_registration": True,
        "parameters_candidates_thresholds": True,
        "blocked_holdout": True,
        "registered_before_target_fit": True,
        "review_record": "reviewed",
    }
    failures: list[str] = []
    untestable: list[str] = []
    actual_digest: str | None = None
    registered: Mapping[str, Any] | None = None
    if binding is None:
        failures.append("no preregistration binding declared")
    else:
        entry = files.get(str(binding["file_id"]))
        data: bytes | None = None
        document: Mapping[str, Any] | None = None
        if entry is None:  # pragma: no cover
            failures.append("preregistration binding does not resolve")
        else:
            data, error = _read_bound_bytes(manifest, entry)
            if data is None:
                failures.append(f"preregistration evidence unreadable ({error})")
            else:
                actual_digest = hashlib.sha256(data).hexdigest()
                document = _json_object(data)
                if document is None:
                    failures.append("preregistration evidence is not a JSON object")
        if document is not None:
            if set(document) != _PREREG_CONTENT_KEYS:
                failures.append("preregistration evidence violates its content schema")
            else:
                if document["schema"] != _PREREGISTRATION_FILE_SCHEMA:
                    failures.append("preregistration evidence schema tag is unknown")
                raw_registered = document["registered"]
                if not isinstance(raw_registered, Mapping) or set(raw_registered) != _REGISTERED_KEYS:
                    failures.append("preregistered block violates its schema")
                else:
                    registered = raw_registered
                if document["registered_at"] != binding["registered_at"]:
                    failures.append("manifest and evidence registration times differ")
                if document["target_fit_started_at"] != binding["target_fit_started_at"]:
                    failures.append("manifest and evidence target-fit times differ")
                if _jsonable(document["review"]) != _jsonable(binding["review"]):
                    failures.append("manifest and evidence review records differ")
                if stable_digest(raw_registered) != str(binding["bound_sha256"]):
                    failures.append("preregistration bound digest does not match its content")
        registered_at = _parse_instant(str(binding["registered_at"]))
        if registered_at is None:
            untestable.append("registration time is not a parseable instant")
        target_started = binding["target_fit_started_at"]
        review = binding["review"]
        if str(review["status"]) == "pending":
            untestable.append("preregistration review is pending")
        reviewed_at = _parse_instant(str(review["reviewed_at"]))
        if reviewed_at is None:
            untestable.append("review time is not a parseable instant")
        if target_started is not None:
            started = _parse_instant(str(target_started))
            if started is None:
                failures.append("target-fit start time is not a parseable instant")
            else:
                if registered_at is not None:
                    try:
                        late = registered_at >= started
                    except TypeError:
                        failures.append("registration and target-fit times have mixed time zones")
                        late = False
                    if late:
                        failures.append(
                            "preregistration was registered after the target fit started"
                        )
                if reviewed_at is not None:
                    try:
                        late_review = reviewed_at > started
                    except TypeError:
                        failures.append("review and target-fit times have mixed time zones")
                        late_review = False
                    if late_review:
                        failures.append("review occurred after the target fit started")

    if registered is None:
        if binding is not None:
            failures.append("preregistered block could not be read")
    else:
        parameters = tuple(str(item) for item in registered["parameters"])
        if not parameters:
            failures.append("no preregistered parameters")
        if set(parameters) != {str(item) for item in request["parameters"]}:
            failures.append("preregistered parameters do not match the request parameters")
        candidates = tuple(str(item) for item in registered["candidates"])
        if not candidates:
            failures.append("no preregistered candidate set")
        thresholds = registered["thresholds"]
        if not isinstance(thresholds, Mapping):
            failures.append("preregistered thresholds are not an object")
        else:
            missing = sorted(set(policy["required_thresholds"]) - set(thresholds))
            if missing:
                failures.append(f"preregistered thresholds missing {missing}")
            for name in sorted(set(policy["required_thresholds"]) & set(thresholds)):
                value = thresholds[name]
                if value is None or isinstance(value, (Mapping, Sequence)) or not isinstance(
                    value, (bool, int, float, str)
                ):
                    failures.append(f"preregistered threshold {name!r} is not a scalar")
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    try:
                        if not math.isfinite(float(value)):
                            failures.append(f"preregistered threshold {name!r} is not finite")
                    except (TypeError, ValueError):
                        failures.append(f"preregistered threshold {name!r} is not numeric")
        train_blocks = {str(item) for item in registered["train_blocks"]}
        holdout_blocks = {str(item) for item in registered["holdout_blocks"]}
        if not train_blocks:
            failures.append("no preregistered train blocks")
        if not holdout_blocks:
            failures.append("no preregistered holdout blocks")
        overlap = sorted(train_blocks & holdout_blocks)
        if overlap:
            failures.append(f"train and holdout blocks overlap: {overlap}")
        if not registered["hard_constraints"]:
            failures.append("no preregistered hard constraints")

    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest(
        {
            "preregistration_file": None if binding is None else str(binding["file_id"]),
            "bound_sha256": None if binding is None else str(binding["bound_sha256"]),
            "content_sha256": actual_digest,
            "registered_at": None if binding is None else str(binding["registered_at"]),
            "target_fit_started_at": (
                None
                if binding is None or binding["target_fit_started_at"] is None
                else str(binding["target_fit_started_at"])
            ),
        }
    )
    return _make_check(
        "PREREGISTER",
        status,
        {
            "binding": None if binding is None else str(binding["file_id"]),
            "registered_at": None if binding is None else str(binding["registered_at"]),
            "target_fit_started_at": (
                None
                if binding is None or binding["target_fit_started_at"] is None
                else str(binding["target_fit_started_at"])
            ),
            "review_status": None if binding is None else str(binding["review"]["status"]),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Register a SHA-bound block of parameters, hard constraints, candidate set, "
            "analysis thresholds and disjoint train/holdout blocks, and record the review "
            "and registration strictly before the target fit starts. Any post-fit change "
            "requires a new preregistration and admission."
        ),
    )


# ---------------------------------------------------------------------------
# EVIDENCE


def _check_evidence(
    manifest: AdmissionManifest, files: Mapping[str, Mapping[str, Any]]
) -> G4Check:
    payload = manifest.payload
    evidence = payload["evidence"]
    request = payload["request"]
    required = {
        "layers": list(EVIDENCE_LAYERS),
        "independent_layer_digests": True,
        "structure_only_in_structure_layer": True,
        "overlay_parameter_provenance": sorted(OVERLAY_PROVENANCE_ROLES),
    }
    failures: list[str] = []
    untestable: list[str] = []
    layer_digests: dict[str, str] = {}
    record_counts: dict[str, int] = {}
    for layer in EVIDENCE_LAYERS:
        entry = evidence[layer]
        if entry is None:
            failures.append(f"{layer}: no evidence layer declared")
            continue
        file_id = str(entry["file_id"])
        source_entry = files.get(file_id)
        if source_entry is None:  # pragma: no cover - loader rejects dangling references
            failures.append(f"{layer}: evidence file does not resolve")
            continue
        data, error = _read_bound_bytes(manifest, source_entry)
        if data is None:
            failures.append(f"{layer}: evidence unreadable ({error})")
            continue
        layer_digests[layer] = hashlib.sha256(data).hexdigest()
        document = _json_object(data)
        if document is None or set(document) != frozenset({"schema", "layer", "records"}):
            failures.append(f"{layer}: evidence violates its content schema")
            continue
        if document["schema"] != _EVIDENCE_FILE_SCHEMA or str(document["layer"]) != layer:
            failures.append(f"{layer}: evidence schema/layer tag mismatch")
            continue
        records = document["records"]
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            failures.append(f"{layer}: evidence records are not a list")
            continue
        record_counts[layer] = len(records)
        seen_classes: set[str] = set()
        malformed = False
        for index, record in enumerate(records):
            if not isinstance(record, Mapping) or set(record) != frozenset({"record_id", "source_class"}):
                failures.append(f"{layer}: record {index} violates its schema")
                malformed = True
                continue
            source_class = str(record["source_class"])
            seen_classes.add(source_class)
            if source_class not in EVIDENCE_LAYER_SOURCE_CLASSES[layer]:
                failures.append(
                    f"{layer}: source class {source_class!r} does not belong to this layer"
                )
        if malformed:
            continue
        if int(entry["records"]) != len(records):
            failures.append(f"{layer}: declared record count does not match the evidence")
        declared_classes = {str(item) for item in entry["source_classes"]}
        if declared_classes != seen_classes:
            failures.append(
                f"{layer}: declared source classes do not match the evidence records"
            )
        if str(entry["review_status"]) != "reviewed":
            untestable.append(f"{layer}: evidence layer review is pending")
    unique_digests = set(layer_digests.values())
    if len(unique_digests) != len(layer_digests):
        failures.append("evidence layers do not carry independent digests")

    overlay = evidence["overlay"]
    overlay_sha: str | None = None
    overlay_parameters: list[dict[str, str]] = []
    if overlay is None:
        failures.append("no executable overlay declared")
    else:
        source_entry = files.get(str(overlay["file_id"]))
        if source_entry is None:  # pragma: no cover
            failures.append("overlay evidence does not resolve")
        else:
            data, error = _read_bound_bytes(manifest, source_entry)
            if data is None:
                failures.append(f"overlay: evidence unreadable ({error})")
            else:
                overlay_sha = hashlib.sha256(data).hexdigest()
                document = _json_object(data)
                if document is None or set(document) != frozenset({"schema", "parameters"}):
                    failures.append("overlay: evidence violates its content schema")
                elif document["schema"] != _OVERLAY_FILE_SCHEMA:
                    failures.append("overlay: evidence schema tag is unknown")
                elif isinstance(document["parameters"], (str, bytes)) or not isinstance(
                    document["parameters"], Sequence
                ):
                    failures.append("overlay: parameters are not a list")
                else:
                    for index, parameter in enumerate(document["parameters"]):
                        if not isinstance(parameter, Mapping) or set(parameter) != frozenset(
                            {"parameter_id", "provenance"}
                        ):
                            failures.append(f"overlay: parameter {index} violates its schema")
                            continue
                        parameter_id = str(parameter["parameter_id"])
                        provenance = str(parameter["provenance"])
                        overlay_parameters.append(
                            {"parameter_id": parameter_id, "provenance": provenance}
                        )
                        if provenance not in OVERLAY_PROVENANCE_ROLES:
                            failures.append(
                                f"overlay: parameter {parameter_id!r} has unknown provenance {provenance!r}"
                            )
                    if int(overlay["parameter_count"]) != len(overlay_parameters):
                        failures.append("overlay: declared parameter count does not match the evidence")
                    covered = {item["parameter_id"] for item in overlay_parameters}
                    missing = sorted({str(item) for item in request["parameters"]} - covered)
                    if missing:
                        failures.append(f"overlay: no provenance for request parameters {missing}")
    status = _status(bool(failures), False, bool(untestable))
    reasons = failures + untestable
    digest = stable_digest({"layers": layer_digests, "overlay": overlay_sha})
    return _make_check(
        "EVIDENCE",
        status,
        {
            "layer_digests": dict(sorted(layer_digests.items())),
            "layer_records": dict(sorted(record_counts.items())),
            "overlay_parameters": len(overlay_parameters),
            "overlay_provenance": sorted(
                {item["provenance"] for item in overlay_parameters}
            ),
            "issues": reasons,
        },
        required,
        evidence_digest=digest,
        blocker="; ".join(reasons),
        remedy=(
            "Provide three independent structure / kinetics / assay evidence layers with "
            "distinct digests, keep literature/database structure records only in the "
            "structure layer, and declare known / fitted / fixed-assumption / external-"
            "measurement provenance for every executable-overlay parameter."
        ),
    )


# ---------------------------------------------------------------------------
# Evaluation and public entry points


def _manifest_digests(manifest: AdmissionManifest) -> tuple[str, str, str, str]:
    payload = manifest.payload
    request = payload["request"]
    request_digest = stable_digest(dict(request))
    question_digest = hashlib.sha256(str(request["question"]).encode("utf-8")).hexdigest()
    return manifest.digest, request_digest, question_digest, stable_digest(dict(payload["policy"]))


def _data_digest(manifest: AdmissionManifest) -> str:
    payload = manifest.payload
    return stable_digest(
        {
            "dataset_id": str(payload["source"]["dataset_id"]),
            "accession": str(payload["source"]["accession"]),
            "version": str(payload["source"]["version"]),
            "files": sorted(
                (
                    {
                        "file_id": str(entry["file_id"]),
                        "sha256": str(entry["sha256"]),
                        "bytes": int(entry["bytes"]),
                    }
                    for entry in payload["source"]["files"]
                ),
                key=lambda item: item["file_id"],
            ),
        }
    )


def evaluate_admission(manifest: AdmissionManifest) -> G4AdmissionReport:
    """Evaluate the eight G4 checks over one validated manifest."""

    if not isinstance(manifest, AdmissionManifest):
        _wrong("E-SCHEMA-001", "/", "an AdmissionManifest", type(manifest).__name__)
    files = _file_index(manifest)
    checks = (
        _check_bytes_license(manifest, files),
        _check_context(manifest),
        _check_time(manifest),
        _check_intervention(manifest),
        _check_replicates(manifest),
        _check_calibration(manifest, files),
        _check_preregister(manifest, files),
        _check_evidence(manifest, files),
    )
    if tuple(item.check_id for item in checks) != CHECK_IDS:  # pragma: no cover
        raise AssertionError("internal G4 check order drift")
    blockers = tuple(
        sorted(f"{item.check_id}: {item.blocker}" for item in checks if not item.passed)
    )
    remedies = tuple(
        sorted(f"{item.check_id}: {item.remedy}" for item in checks if not item.passed)
    )
    decision = DECISION_GO if all(item.passed for item in checks) else DECISION_NO_GO
    manifest_digest, request_digest, question_digest, policy_digest = _manifest_digests(manifest)
    return G4AdmissionReport(
        schema=ADMISSION_REPORT_SCHEMA,
        manifest_digest=manifest_digest,
        request_digest=request_digest,
        question_digest=question_digest,
        data_digest=_data_digest(manifest),
        policy_digest=policy_digest,
        reviewer=str(manifest.payload["reviewer"]),
        decision=decision,
        checks=checks,
        blockers=blockers,
        remedies=remedies,
        validation=ValidationReport(),
    )


def assess_admission(path: str | Path) -> G4AdmissionReport:
    """Convenience: load one manifest path/directory and evaluate it."""

    return evaluate_admission(load_admission_manifest(path))


def default_synthetic_fixture_directory() -> Path:
    """Repository fixture root for the synthetic Stage I-4 checklist."""

    return (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "fixtures"
        / "stage_i_admission_synthetic"
    )


def default_complete_fixture_directory() -> Path:
    return default_synthetic_fixture_directory() / "complete"


__all__ = [
    "ADMISSION_MANIFEST_SCHEMA",
    "ADMISSION_MANIFEST_VERSION",
    "ADMISSION_REPORT_SCHEMA",
    "AdmissionManifest",
    "CALIBRATION_KINDS",
    "CHECK_IDS",
    "DECISIONS",
    "DECISION_GO",
    "DECISION_NO_GO",
    "EVIDENCE_LAYERS",
    "EVIDENCE_LAYER_SOURCE_CLASSES",
    "FILE_DISTRIBUTIONS",
    "G4AdmissionReport",
    "G4Check",
    "INTERVENTION_CLASSES",
    "INTERVENTION_MAPPINGS",
    "OVERLAY_PROVENANCE_ROLES",
    "TIME_KINDS",
    "assess_admission",
    "default_complete_fixture_directory",
    "default_synthetic_fixture_directory",
    "evaluate_admission",
    "load_admission_manifest",
]
