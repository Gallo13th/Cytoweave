#!/usr/bin/env python3
"""Stage L-1 source survey, lock schema v1 and controlled acquisition CLI.

Design authority: ``docs/design/stage-l-pathway-catalog-and-cell-superclasses.md``
§2 (data-source verification and fixing policy), §2.1 (Reactome release 98),
§2.2 (SGD pathways/phenotypes/optional GO and fallbacks), §2.3 (CL/Uberon/CLO
ontology metadata) and §4 (JSON manifest source records, local-only full data).
Supporting repository rules come from ``docs/data-sources.md``.

The module owns three deliberately separated things:

1. **A strict source-lock schema v1** (``cytoweave.stage_l.source_lock/v1``).
   Every declared input records its source URL, the actual URL it is served
   from, bytes, SHA-256, ETag, Last-Modified, release, license, attribution,
   optional row count with explicit row-count semantics, parser version,
   availability/outage state and an optional fallback.  Fields that were *not*
   verified are carried as explicit ``null`` values and are reported as
   ``unverified`` by the checker -- the lock never fabricates a digest, a byte
   count, a release or a license.
2. **A deterministic offline checker** (``--check --offline``) for the committed
   synthetic fixture (``--fixture``) or for the built-in declared template.
   The committed fixture is *metadata plus tiny self-authored synthetic byte
   files*; it contains no real Reactome/SGD/ontology bytes.  Checking is
   byte-deterministic, never touches the network and never writes.
3. **Explicitly opted-in acquisition helpers**: ``--probe`` (bounded metadata
   HEAD/GET; response bodies are size-capped and discarded; nothing is written)
   and ``--download`` (writes only below a caller-provided local directory that
   must lie outside this repository; verifies pinned bytes/SHA-256; writes a
   digest receipt).  ``--build-lock`` then re-pins the locally downloaded bytes
   into a lock file **offline**, with no network access.

No network is ever used by default: the module-level imports are network-free,
``urllib`` is imported lazily only inside the explicit opt-in paths, and the
check/report/build paths are pure local file operations.  Nothing in this tool
opens a fit, identification, execution or evidence-admission gate: Stage L-1
only fixes sources.

Run from the repository root::

    python3 tools/data/stage_l_sources.py --check --offline --fixture

    python3 tools/data/stage_l_sources.py --check --offline            # declared template

    python3 tools/data/stage_l_sources.py --probe --source reactome_release_98_pathways

    python3 tools/data/stage_l_sources.py --download --ack-local-only \\
        --output "$HOME/aivc_data/stage_l_sources"

    python3 tools/data/stage_l_sources.py --build-lock \\
        --template "$HOME/aivc_data/stage_l_sources/template.json" \\
        --download-dir "$HOME/aivc_data/stage_l_sources" \\
        --output "$HOME/aivc_data/stage_l_sources/source_lock.built.json"

Exit codes:

* ``0`` -- deterministic check/report ok, probe ok, download ok or local build ok;
* ``1`` -- byte/digest drift (fixture regeneration mismatch, pinned byte or
  SHA-256 mismatch of a local/downloaded file);
* ``2`` -- strict-schema/tamper/usage failure or a policy refusal (missing
  ``--offline``, output inside the repository, unacknowledged local-only mode);
* ``3`` -- probe transport, policy or size-cap failure;
* ``4`` -- download transport failure.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence, TextIO
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_l_sources"
DESIGN_AUTHORITY = "docs/design/stage-l-pathway-catalog-and-cell-superclasses.md"

#: Verification date of the declared template (all probe/HEAD records below).
DECLARED_RETRIEVED_AT = "2026-12-11"

#: Schema identities.
SOURCE_LOCK_SCHEMA = "cytoweave.stage_l.source_lock/v1"
LOCK_SCHEMA_VERSION = 1
SOURCE_FIXTURE_MANIFEST_SCHEMA = "cytoweave.stage_l.source_fixture_manifest/v1"
CHECK_REPORT_SCHEMA = "cytoweave.stage_l.source_check_report/v1"
PROBE_REPORT_SCHEMA = "cytoweave.stage_l.source_probe_report/v1"
DOWNLOAD_RECEIPT_SCHEMA = "cytoweave.stage_l.source_download_receipt/v1"
CLI_OUTPUT_SCHEMA = "cytoweave.stage_l.sources_cli/v1"

#: Process exit codes.
EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2
EXIT_PROBE_FAILED = 3
EXIT_DOWNLOAD_FAILED = 4

#: Stage L species scope is fixed by the maintainers (design §1): human and
#: budding yeast only.  No other taxon may appear in a lock.
SPECIES_TAXA: tuple[int, ...] = (4932, 9606)
ALLOWED_TAXA = frozenset(SPECIES_TAXA)

#: Source vocabulary.
LAYERS = frozenset({"reactome", "sgd", "ontology"})
SOURCE_KINDS = frozenset({"data_file", "ontology_file", "api_endpoint", "portal"})
BYTED_KINDS = frozenset({"data_file", "ontology_file"})
LOCK_KINDS = frozenset({"declared_template", "synthetic_fixture", "locally_built"})

#: Availability / outage states.  ``available`` means the metadata response was
#: really observed; ``unreachable``/``missing`` are recorded outages, never
#: silently dropped; ``not_attempted`` explicitly means "no claim".
AVAILABILITY_STATUSES = frozenset(
    {"available", "unreachable", "missing", "not_attempted", "synthetic"}
)
AVAILABILITY_METHODS = frozenset(
    {"HEAD", "GET", "GET_CAP", "DESIGN_HEAD", "SYNTHETIC", "NONE"}
)

#: License states.  ``verified`` requires a license id, URI, attribution text
#: and an evidence basis; ``unverified``/``missing`` can never claim
#: redistribution and force the source to be ``local_only``.
LICENSE_STATUSES = frozenset({"verified", "unverified", "missing"})
REDISTRIBUTION_STATES = frozenset({"allowed", "not_allowed", "unknown"})

#: Roles of files inside the committed synthetic fixture.
FIXTURE_FILE_ROLES = frozenset(
    {"documentation", "synthetic_source_bytes", "source_lock"}
)

#: A synthetic fixture is metadata and tiny fabricated bytes only.
MAX_LOCK_BYTES = 2 * 1024 * 1024
MAX_FIXTURE_FILE_BYTES = 16384

#: Anti-network scan: only these modules may appear in a top-level import and
#: only the explicitly opted-in paths may import them lazily.
FORBIDDEN_NETWORK_MODULES = frozenset(
    {
        "socket",
        "ssl",
        "http",
        "urllib",
        "urllib.request",
        "ftplib",
        "requests",
        "aiohttp",
        "asyncio",
    }
)

#: Hosts that a metadata probe or a download may touch (design §2 sources).
PROBE_ALLOWED_HOSTS: tuple[str, ...] = (
    "download.reactome.org",
    "reactome.org",
    "sgd-archive.yeastgenome.org",
    "downloads.yeastgenome.org",
    "www.yeastgenome.org",
    "pathway.yeastgenome.org",
    "www.ebi.ac.uk",
    "obofoundry.org",
    "purl.obolibrary.org",
    "github.com",
    "release-assets.githubusercontent.com",
)

#: HTTP only (not HTTPS) is permitted for the SGD archive host only, because
#: the design records that HTTPS to some SGD hosts fails on some networks.
HTTP_ONLY_HOSTS = frozenset({"sgd-archive.yeastgenome.org"})

DEFAULT_PROBE_TIMEOUT = 5.0
MAX_PROBE_TIMEOUT_SECONDS = 30.0
DEFAULT_PROBE_MAX_BYTES = 64 * 1024
MAX_PROBE_MAX_BYTES = 1024 * 1024
DEFAULT_MAX_FILE_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_FILE_BYTES_CAP = 2 * 1024 * 1024 * 1024


# ---------------------------------------------------------------------------
# Errors and small helpers


class SourceLockError(Exception):
    """A strict-schema, tamper, policy or byte-verification failure.

    ``diagnostics`` is a list of machine-readable ``{"path", "code",
    "message"}`` records; ``exit_code`` is the process exit code the CLI should
    return.  No absolute host paths are ever placed in a diagnostic.
    """

    def __init__(
        self,
        diagnostics: Sequence[Mapping[str, str]],
        *,
        message: str,
        exit_code: int = EXIT_REFUSED,
    ) -> None:
        super().__init__(message)
        self.diagnostics = tuple(dict(item) for item in diagnostics)
        self.exit_code = int(exit_code)
        self.message = str(message)

    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({item["code"] for item in self.diagnostics}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "diagnostics": [dict(item) for item in self.diagnostics],
            "diagnostic_codes": list(self.codes()),
            "exit_code": self.exit_code,
        }


def _fail(errors: list[dict[str, str]], path: str, code: str, message: str) -> None:
    errors.append({"path": path, "code": code, "message": message})


def _raise_if(errors: Sequence[Mapping[str, str]], *, message: str, exit_code: int = EXIT_REFUSED) -> None:
    if errors:
        raise SourceLockError(errors, message=message, exit_code=exit_code)


def sha256_bytes(raw: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 of ``raw``."""

    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic UTF-8 JSON encoding used for locks, manifests and receipts."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,80}$")
_LOCK_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,80}$")
_HEX_ETAG_RE = re.compile(r"^(?:[0-9a-fA-F]{32,}|0x[0-9A-Fa-f]+)-?\d*$")


def _is_valid_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _normalise_last_modified(value: Any) -> str | None:
    """Normalise an HTTP ``Last-Modified`` value to ISO-8601 UTC."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        parsed = None
    if parsed is not None and parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if _DATETIME_UTC_RE.match(text):
        return text
    return None


def _normalise_etag(value: Any) -> str | None:
    """Strip HTTP ETag quoting/weakness so locks and probes compare plainly."""

    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.startswith("W/"):
        text = text[2:].strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text or None


def _is_absolute_url(value: Any, *, schemes: Iterable[str] = ("http", "https")) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    if any(character.isspace() for character in value):
        return False
    parts = urlsplit(value)
    if parts.scheme not in set(schemes):
        return False
    if parts.scheme in {"http", "https"} and not parts.hostname:
        return False
    if parts.scheme == "fixture" and not parts.netloc:
        return False
    return True


def _is_safe_relative_name(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if value != value.strip() or "\\" in value or "\x00" in value:
        return False
    pure = PurePosixPath(value)
    if pure.is_absolute() or len(pure.parts) != 1:
        return False
    return pure.name == value and value not in {".", ".."}


def _require_mapping(value: Any, path: str, errors: list[dict[str, str]]) -> bool:
    if not isinstance(value, Mapping):
        _fail(errors, path, "invalid_value", "must be a JSON object")
        return False
    return True


def _require_list(value: Any, path: str, errors: list[dict[str, str]]) -> bool:
    if not isinstance(value, (list, tuple)):
        _fail(errors, path, "invalid_value", "must be a JSON array")
        return False
    return True


def _check_keys(
    value: Mapping[str, Any],
    expected: frozenset[str],
    path: str,
    errors: list[dict[str, str]],
) -> None:
    for missing in sorted(expected - set(value)):
        _fail(errors, f"{path}.{missing}" if path else missing, "missing_field", "required field is absent")
    for extra in sorted(set(value) - expected):
        _fail(errors, f"{path}.{extra}" if path else extra, "unknown_field", "field is not part of schema v1")


def _require_text(
    value: Any,
    path: str,
    errors: list[dict[str, str]],
    *,
    pattern: re.Pattern[str] | None = None,
    allow_empty: bool = False,
) -> bool:
    if not isinstance(value, str):
        _fail(errors, path, "invalid_value", "must be a string")
        return False
    if not allow_empty and not value.strip():
        _fail(errors, path, "invalid_value", "must be a non-empty string")
        return False
    if pattern is not None and not pattern.match(value):
        _fail(errors, path, "invalid_value", f"must match {pattern.pattern}")
        return False
    return True


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        path.resolve().relative_to(ancestor.resolve())
    except (ValueError, OSError):
        return False
    return True


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Schema v1: fixed vocabularies

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "schema_version",
        "lock_id",
        "lock_kind",
        "design_authority",
        "retrieved_at",
        "template_sha256",
        "species_taxa",
        "policy",
        "counts",
        "unverified",
        "sources",
        "fallbacks",
    }
)

_SOURCE_KEYS = frozenset(
    {
        "source_id",
        "layer",
        "kind",
        "name",
        "url",
        "actual_url",
        "alternate_urls",
        "bytes",
        "sha256",
        "etag",
        "last_modified",
        "release",
        "license",
        "row_count",
        "row_count_semantics",
        "parser_version",
        "availability",
        "fixture_file",
        "optional",
        "local_only",
        "notes",
    }
)

_LICENSE_KEYS = frozenset(
    {"status", "id", "uri", "attribution", "redistribution", "basis", "scope"}
)

_AVAILABILITY_KEYS = frozenset(
    {"status", "method", "checked_at", "http_status", "note"}
)

_FALLBACK_KEYS = frozenset(
    {
        "fallback_id",
        "layer",
        "name",
        "url",
        "status",
        "checked_at",
        "http_status",
        "license_status",
        "claims_evidence",
        "note",
    }
)

_POLICY_KEYS = frozenset(
    {
        "network_default",
        "network_requires_explicit_flag",
        "offline_check_deterministic",
        "full_data_local_only",
        "repository_payload",
        "no_fabricated_bytes",
        "no_fabricated_licenses",
        "unverified_fields_explicit",
        "unknown_license_forces_local_only",
        "redistribution_requires_verified_license",
        "reaction_count_claims",
    }
)

#: Policy invariants a valid lock must assert.  They are the L-1 gate wording in
#: machine-checkable form; flipping any of them is a schema violation.
_POLICY_REQUIRED_TRUE = (
    "network_requires_explicit_flag",
    "offline_check_deterministic",
    "full_data_local_only",
    "no_fabricated_bytes",
    "no_fabricated_licenses",
    "unverified_fields_explicit",
    "unknown_license_forces_local_only",
    "redistribution_requires_verified_license",
)


# ---------------------------------------------------------------------------
# Schema v1: nested object validation


def _validate_license(
    value: Any, path: str, errors: list[dict[str, str]]
) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _LICENSE_KEYS, path, errors)
    status = value.get("status")
    if status not in LICENSE_STATUSES:
        _fail(errors, f"{path}.status", "invalid_value", f"must be one of {sorted(LICENSE_STATUSES)}")
    redistribution = value.get("redistribution")
    if redistribution not in REDISTRIBUTION_STATES:
        _fail(
            errors,
            f"{path}.redistribution",
            "invalid_value",
            f"must be one of {sorted(REDISTRIBUTION_STATES)}",
        )
    license_id = value.get("id")
    uri = value.get("uri")
    attribution = value.get("attribution")
    basis = value.get("basis")
    scope = value.get("scope")
    for field, field_value in (
        ("id", license_id),
        ("uri", uri),
        ("attribution", attribution),
        ("basis", basis),
        ("scope", scope),
    ):
        if field_value is not None and not isinstance(field_value, str):
            _fail(errors, f"{path}.{field}", "invalid_value", "must be a string or null")
    if status == "verified":
        _require_text(license_id, f"{path}.id", errors)
        _require_text(attribution, f"{path}.attribution", errors)
        _require_text(basis, f"{path}.basis", errors)
        _require_text(scope, f"{path}.scope", errors)
        if not _is_absolute_url(uri):
            _fail(errors, f"{path}.uri", "invalid_value", "must be an absolute http(s) license URL")
        if redistribution not in {"allowed", "not_allowed"}:
            _fail(
                errors,
                f"{path}.redistribution",
                "license_required",
                "a verified license must state whether redistribution is allowed or not",
            )
    else:
        for field in ("id", "uri", "attribution", "basis"):
            if value.get(field) is not None:
                _fail(
                    errors,
                    f"{path}.{field}",
                    "license_required",
                    "an unverified/missing license may not claim an id, URI, attribution or basis",
                )
        if redistribution != "unknown":
            _fail(
                errors,
                f"{path}.redistribution",
                "license_required",
                "an unverified/missing license forces redistribution=unknown",
            )


def _validate_availability(
    value: Any, path: str, errors: list[dict[str, str]]
) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _AVAILABILITY_KEYS, path, errors)
    status = value.get("status")
    method = value.get("method")
    checked_at = value.get("checked_at")
    http_status = value.get("http_status")
    note = value.get("note")
    if status not in AVAILABILITY_STATUSES:
        _fail(errors, f"{path}.status", "invalid_value", f"must be one of {sorted(AVAILABILITY_STATUSES)}")
    if method not in AVAILABILITY_METHODS:
        _fail(errors, f"{path}.method", "invalid_value", f"must be one of {sorted(AVAILABILITY_METHODS)}")
    _require_text(note, f"{path}.note", errors)
    if checked_at is not None and not _is_valid_date(checked_at):
        _fail(errors, f"{path}.checked_at", "invalid_value", "must be a YYYY-MM-DD date or null")
    if http_status is not None:
        if not isinstance(http_status, int) or isinstance(http_status, bool) or not 100 <= http_status <= 599:
            _fail(errors, f"{path}.http_status", "invalid_value", "must be an HTTP status code or null")
    if status == "available":
        if method in {"NONE", "SYNTHETIC"}:
            _fail(errors, f"{path}.method", "availability_contradiction", "an available source needs a real HEAD/GET probe method")
        if checked_at is None:
            _fail(errors, f"{path}.checked_at", "availability_contradiction", "an available source needs a verification date")
        if not isinstance(http_status, int) or not 200 <= http_status < 400:
            _fail(errors, f"{path}.http_status", "availability_contradiction", "an available source needs a successful 2xx/3xx status")
    elif status == "synthetic":
        if method != "SYNTHETIC":
            _fail(errors, f"{path}.method", "availability_contradiction", "a synthetic source needs method=SYNTHETIC")
        if checked_at is None:
            _fail(errors, f"{path}.checked_at", "availability_contradiction", "a synthetic source needs a verification date")
        if http_status is not None:
            _fail(errors, f"{path}.http_status", "availability_contradiction", "a synthetic source has no HTTP status")
    elif status in {"unreachable", "missing"}:
        if method == "NONE":
            _fail(errors, f"{path}.method", "availability_contradiction", "an outage record needs a probe method")
        if checked_at is None:
            _fail(errors, f"{path}.checked_at", "availability_contradiction", "an outage record needs a verification date")
    else:  # not_attempted
        if method != "NONE":
            _fail(errors, f"{path}.method", "availability_contradiction", "not_attempted needs method=NONE")
        if checked_at is not None or http_status is not None:
            _fail(
                errors,
                f"{path}.checked_at",
                "availability_contradiction",
                "not_attempted may not claim a verification date or HTTP status",
            )


def _validate_policy(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _POLICY_KEYS, path, errors)
    if value.get("network_default") is not False:
        _fail(errors, f"{path}.network_default", "policy_violation", "Stage L-1 must never use the network by default")
    for flag in _POLICY_REQUIRED_TRUE:
        if value.get(flag) is not True:
            _fail(errors, f"{path}.{flag}", "policy_violation", "Stage L-1 policy requires this invariant to be true")
    payload = value.get("repository_payload")
    if not _require_list(payload, f"{path}.repository_payload", errors):
        return
    if not payload:
        _fail(errors, f"{path}.repository_payload", "invalid_value", "must list the repository payload entries")
    for index, item in enumerate(payload):
        _require_text(item, f"{path}.repository_payload[{index}]", errors)
    _require_text(value.get("reaction_count_claims"), f"{path}.reaction_count_claims", errors)


def _validate_counts(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    if not value:
        _fail(errors, path, "invalid_value", "counts must declare at least one entry")
    for key, item in value.items():
        if not isinstance(key, str) or not re.match(r"^[a-z][a-z0-9_]*$", key):
            _fail(errors, path, "invalid_value", "count keys must be lowercase snake_case")
            continue
        if isinstance(item, bool):
            _fail(errors, f"{path}.{key}", "invalid_value", "a count must be a non-negative integer or the string unverified")
        elif isinstance(item, int):
            if item < 0:
                _fail(errors, f"{path}.{key}", "invalid_value", "a count must be non-negative")
        elif item != "unverified":
            _fail(
                errors,
                f"{path}.{key}",
                "invalid_value",
                "a count must be a non-negative integer or the exact string unverified",
            )


def _validate_source(
    index: int,
    value: Any,
    *,
    lock_kind: str,
    errors: list[dict[str, str]],
) -> dict[str, Any] | None:
    path = f"sources[{index}]"
    if not _require_mapping(value, path, errors):
        return None
    _check_keys(value, _SOURCE_KEYS, path, errors)

    source_id = value.get("source_id")
    _require_text(source_id, f"{path}.source_id", errors, pattern=_SOURCE_ID_RE)
    if value.get("layer") not in LAYERS:
        _fail(errors, f"{path}.layer", "invalid_value", f"must be one of {sorted(LAYERS)}")
    kind = value.get("kind")
    if kind not in SOURCE_KINDS:
        _fail(errors, f"{path}.kind", "invalid_value", f"must be one of {sorted(SOURCE_KINDS)}")
    _require_text(value.get("name"), f"{path}.name", errors)
    _require_text(value.get("parser_version"), f"{path}.parser_version", errors)
    _require_text(value.get("notes"), f"{path}.notes", errors)

    availability = value.get("availability")
    _validate_availability(availability, f"{path}.availability", errors)
    availability_status = availability.get("status") if isinstance(availability, Mapping) else None

    scheme_allowance = ("http", "https", "fixture") if lock_kind == "synthetic_fixture" else ("http", "https")
    if not _is_absolute_url(value.get("url"), schemes=scheme_allowance):
        _fail(
            errors,
            f"{path}.url",
            "invalid_value",
            "must be an absolute URL with an allowed scheme",
        )
    actual_url = value.get("actual_url")
    if actual_url is not None:
        if not _is_absolute_url(actual_url, schemes=("http", "https")):
            _fail(errors, f"{path}.actual_url", "invalid_value", "must be an absolute http(s) URL or null")
        if availability_status in {"synthetic", "not_attempted", "missing"}:
            _fail(
                errors,
                f"{path}.actual_url",
                "availability_contradiction",
                "only a real available/outage probe may record an actual URL",
            )
    if availability_status == "available" and actual_url is None:
        _fail(errors, f"{path}.actual_url", "availability_contradiction", "an available source needs the actual response URL")
    alternate_urls = value.get("alternate_urls")
    if _require_list(alternate_urls, f"{path}.alternate_urls", errors):
        seen: set[str] = set()
        for position, item in enumerate(alternate_urls):
            if not _is_absolute_url(item, schemes=("http", "https")):
                _fail(errors, f"{path}.alternate_urls[{position}]", "invalid_value", "must be an absolute http(s) URL")
            elif item in seen:
                _fail(errors, f"{path}.alternate_urls[{position}]", "duplicate", "alternate URL is duplicated")
            else:
                seen.add(item)

    nbytes = value.get("bytes")
    if nbytes is not None:
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            _fail(errors, f"{path}.bytes", "invalid_value", "must be a positive integer or null")
    if availability_status == "synthetic" and nbytes is None:
        _fail(errors, f"{path}.bytes", "availability_contradiction", "a synthetic fixture byte source must declare bytes")
    if kind in BYTED_KINDS and availability_status == "available" and nbytes is None:
        _fail(errors, f"{path}.bytes", "availability_contradiction", "an available data/ontology file must declare bytes")

    digest = value.get("sha256")
    if digest is not None:
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            _fail(errors, f"{path}.sha256", "invalid_value", "must be a lowercase 64-character hex SHA-256 or null")
        elif availability_status not in {"available", "synthetic"}:
            _fail(errors, f"{path}.sha256", "sha256_unverified", "a SHA-256 may only be pinned for an available/synthetic source")

    etag = value.get("etag")
    if etag is not None and (not isinstance(etag, str) or not etag.strip()):
        _fail(errors, f"{path}.etag", "invalid_value", "must be a non-empty ETag string or null")
    last_modified = value.get("last_modified")
    if last_modified is not None and _normalise_last_modified(last_modified) is None:
        _fail(errors, f"{path}.last_modified", "invalid_value", "must be an HTTP-date or ISO-8601 UTC timestamp or null")
    release = value.get("release")
    if release is not None and (not isinstance(release, str) or not release.strip()):
        _fail(errors, f"{path}.release", "invalid_value", "must be a non-empty release string or null")

    license_value = value.get("license")
    _validate_license(license_value, f"{path}.license", errors)
    license_status = license_value.get("status") if isinstance(license_value, Mapping) else None
    redistribution = license_value.get("redistribution") if isinstance(license_value, Mapping) else None

    row_count = value.get("row_count")
    row_count_semantics = value.get("row_count_semantics")
    if row_count is None:
        if row_count_semantics is not None:
            _fail(
                errors,
                f"{path}.row_count_semantics",
                "row_count_semantics_required",
                "row_count_semantics must be null when row_count is null",
            )
    else:
        if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 0:
            _fail(errors, f"{path}.row_count", "invalid_value", "must be a non-negative integer or null")
        if row_count_semantics is None:
            _fail(
                errors,
                f"{path}.row_count_semantics",
                "row_count_semantics_required",
                "a declared row count needs explicit row-count semantics",
            )
        else:
            _require_text(row_count_semantics, f"{path}.row_count_semantics", errors)

    fixture_file = value.get("fixture_file")
    if fixture_file is not None:
        if not _is_safe_relative_name(fixture_file):
            _fail(errors, f"{path}.fixture_file", "invalid_value", "must be a single safe relative file name or null")
        if lock_kind != "synthetic_fixture":
            _fail(errors, f"{path}.fixture_file", "fixture_file_forbidden", "only a synthetic fixture binds local fixture bytes")
        if availability_status != "synthetic":
            _fail(
                errors,
                f"{path}.fixture_file",
                "availability_contradiction",
                "a fixture-bound source must use availability.status=synthetic",
            )
    elif lock_kind == "synthetic_fixture" and kind in BYTED_KINDS:
        _fail(
            errors,
            f"{path}.fixture_file",
            "fixture_file_required",
            "a synthetic fixture byte source must bind a committed fixture file",
        )

    optional = value.get("optional")
    local_only = value.get("local_only")
    if not isinstance(optional, bool):
        _fail(errors, f"{path}.optional", "invalid_value", "must be a boolean")
    if not isinstance(local_only, bool):
        _fail(errors, f"{path}.local_only", "invalid_value", "must be a boolean")

    if license_status is not None and license_status != "verified":
        if local_only is False:
            _fail(
                errors,
                f"{path}.local_only",
                "policy_violation",
                "an unverified/missing license forces local_only=true",
            )
        if redistribution != "unknown":
            _fail(
                errors,
                f"{path}.license.redistribution",
                "license_required",
                "an unverified/missing license forces redistribution=unknown",
            )
    return value


def _validate_fallback(
    index: int, value: Any, *, errors: list[dict[str, str]]
) -> None:
    path = f"fallbacks[{index}]"
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _FALLBACK_KEYS, path, errors)
    _require_text(value.get("fallback_id"), f"{path}.fallback_id", errors, pattern=_SOURCE_ID_RE)
    if value.get("layer") not in LAYERS:
        _fail(errors, f"{path}.layer", "invalid_value", f"must be one of {sorted(LAYERS)}")
    _require_text(value.get("name"), f"{path}.name", errors)
    if not _is_absolute_url(value.get("url"), schemes=("http", "https")):
        _fail(errors, f"{path}.url", "invalid_value", "must be an absolute http(s) URL")
    if value.get("status") not in AVAILABILITY_STATUSES - {"synthetic"}:
        _fail(errors, f"{path}.status", "invalid_value", "must be an availability status")
    checked_at = value.get("checked_at")
    if checked_at is not None and not _is_valid_date(checked_at):
        _fail(errors, f"{path}.checked_at", "invalid_value", "must be a YYYY-MM-DD date or null")
    http_status = value.get("http_status")
    if http_status is not None:
        if not isinstance(http_status, int) or isinstance(http_status, bool) or not 100 <= http_status <= 599:
            _fail(errors, f"{path}.http_status", "invalid_value", "must be an HTTP status code or null")
    if value.get("license_status") not in LICENSE_STATUSES:
        _fail(errors, f"{path}.license_status", "invalid_value", f"must be one of {sorted(LICENSE_STATUSES)}")
    if value.get("claims_evidence") is not False:
        _fail(
            errors,
            f"{path}.claims_evidence",
            "fallback_claims_evidence",
            "a fallback may never claim experimental evidence; it only keeps the catalog buildable",
        )
    _require_text(value.get("note"), f"{path}.note", errors)


# ---------------------------------------------------------------------------
# Schema v1: lock validation


def validate_source_lock(
    payload: Any,
    *,
    lock_kind: str | None = None,
    fixture_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a parsed source lock against schema v1.

    Raises :class:`SourceLockError` with machine-readable diagnostics.  Never
    reads the network.  When ``fixture_dir`` is given the declared fixture files
    are also verified byte-for-byte against the lock.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(payload, Mapping):
        raise SourceLockError(
            [{"path": "$", "code": "invalid_value", "message": "the lock root must be a JSON object"}],
            message="Stage L-1 source lock is not a JSON object.",
        )
    _check_keys(payload, _TOP_LEVEL_KEYS, "", errors)

    if payload.get("schema") != SOURCE_LOCK_SCHEMA:
        _fail(errors, "schema", "invalid_schema", f"must be exactly {SOURCE_LOCK_SCHEMA!r}")
    if payload.get("schema_version") != LOCK_SCHEMA_VERSION:
        _fail(errors, "schema_version", "invalid_schema", f"must be exactly {LOCK_SCHEMA_VERSION}")
    actual_kind = payload.get("lock_kind")
    if actual_kind not in LOCK_KINDS:
        _fail(errors, "lock_kind", "invalid_value", f"must be one of {sorted(LOCK_KINDS)}")
    if lock_kind is not None and actual_kind != lock_kind:
        _fail(errors, "lock_kind", "invalid_value", f"expected lock_kind={lock_kind!r}")
    _require_text(payload.get("lock_id"), "lock_id", errors, pattern=_LOCK_ID_RE)
    _require_text(payload.get("design_authority"), "design_authority", errors)
    if payload.get("design_authority") != DESIGN_AUTHORITY:
        _fail(errors, "design_authority", "invalid_value", f"must reference {DESIGN_AUTHORITY!r}")
    if not _is_valid_date(payload.get("retrieved_at")):
        _fail(errors, "retrieved_at", "invalid_value", "must be a YYYY-MM-DD date")
    template_sha = payload.get("template_sha256")
    if template_sha is not None and (not isinstance(template_sha, str) or not _SHA256_RE.match(template_sha)):
        _fail(errors, "template_sha256", "invalid_value", "must be a lowercase SHA-256 or null")

    taxa = payload.get("species_taxa")
    if _require_list(taxa, "species_taxa", errors):
        if not taxa:
            _fail(errors, "species_taxa", "invalid_value", "must declare the in-scope taxa")
        seen_taxa: list[int] = []
        for position, taxon in enumerate(taxa):
            if not isinstance(taxon, int) or isinstance(taxon, bool):
                _fail(errors, f"species_taxa[{position}]", "invalid_value", "a taxon id must be an integer")
                continue
            if taxon not in ALLOWED_TAXA:
                _fail(errors, f"species_taxa[{position}]", "taxon_not_allowed", "Stage L permits only taxa 4932 and 9606")
            seen_taxa.append(taxon)
        if seen_taxa != sorted(seen_taxa):
            _fail(errors, "species_taxa", "invalid_value", "taxa must be sorted ascending for determinism")
        if len(set(seen_taxa)) != len(seen_taxa):
            _fail(errors, "species_taxa", "duplicate", "taxa must be unique")

    _validate_policy(payload.get("policy"), "policy", errors)
    _validate_counts(payload.get("counts"), "counts", errors)

    unverified = payload.get("unverified")
    if _require_list(unverified, "unverified", errors):
        seen_unverified: set[str] = set()
        for position, item in enumerate(unverified):
            if not isinstance(item, str) or not item.strip():
                _fail(errors, f"unverified[{position}]", "invalid_value", "must be a non-empty string")
                continue
            if item in seen_unverified:
                _fail(errors, f"unverified[{position}]", "duplicate", "unverified claim is duplicated")
            seen_unverified.add(item)
        if list(unverified) != sorted(unverified):
            _fail(errors, "unverified", "invalid_value", "unverified claims must be sorted for determinism")

    sources = payload.get("sources")
    if _require_list(sources, "sources", errors):
        if not sources:
            _fail(errors, "sources", "invalid_value", "at least one source is required")
        seen_ids: set[str] = set()
        for index, source in enumerate(sources):
            validated = _validate_source(index, source, lock_kind=actual_kind or "", errors=errors)
            if isinstance(validated, Mapping):
                source_id = validated.get("source_id")
                if isinstance(source_id, str):
                    if source_id in seen_ids:
                        _fail(errors, f"sources[{index}].source_id", "duplicate", "source_id must be unique")
                    seen_ids.add(source_id)

    fallbacks = payload.get("fallbacks")
    if _require_list(fallbacks, "fallbacks", errors):
        seen_fallback_ids: set[str] = set()
        for index, fallback in enumerate(fallbacks):
            _validate_fallback(index, fallback, errors=errors)
            if isinstance(fallback, Mapping):
                fallback_id = fallback.get("fallback_id")
                if isinstance(fallback_id, str):
                    if fallback_id in seen_fallback_ids:
                        _fail(errors, f"fallbacks[{index}].fallback_id", "duplicate", "fallback_id must be unique")
                    seen_fallback_ids.add(fallback_id)

    _raise_if(errors, message="Stage L-1 source lock failed strict schema v1 validation.")
    lock = dict(payload)
    if fixture_dir is not None:
        _validate_fixture_bindings(lock, fixture_dir)
    return lock


def _validate_fixture_bindings(lock: Mapping[str, Any], fixture_dir: Path) -> None:
    directory = Path(fixture_dir)
    errors: list[dict[str, str]] = []
    if not directory.is_dir():
        raise SourceLockError(
            [{"path": directory.name or "$", "code": "missing_file", "message": "fixture directory does not exist"}],
            message="The Stage L-1 fixture directory is missing.",
        )
    seen_files: set[str] = set()
    for index, source in enumerate(lock["sources"]):
        fixture_file = source.get("fixture_file")
        if fixture_file is None:
            continue
        path = f"sources[{index}].fixture_file"
        if fixture_file in seen_files:
            _fail(errors, path, "duplicate", "a fixture file may only be bound by one source")
            continue
        seen_files.add(fixture_file)
        candidate = directory / fixture_file
        if not candidate.is_file():
            _fail(errors, path, "missing_file", "declared fixture file is absent")
            continue
        raw = candidate.read_bytes()
        if len(raw) > MAX_FIXTURE_FILE_BYTES:
            _fail(errors, path, "fixture_too_large", "a synthetic fixture byte file must stay tiny")
        if source.get("bytes") != len(raw):
            _fail(errors, f"{path}.bytes", "byte_mismatch", "declared bytes do not match the committed file")
        if source.get("sha256") != sha256_bytes(raw):
            _fail(errors, f"{path}.sha256", "sha256_mismatch", "declared SHA-256 does not match the committed file")
    _raise_if(errors, message="Fixture-bound lock bytes do not match the committed fixture.", exit_code=EXIT_MISMATCH)


# ---------------------------------------------------------------------------
# Derived summaries


def _unverified_fields(source: Mapping[str, Any]) -> list[str]:
    fields: list[str] = []
    if source.get("actual_url") is None and source.get("availability", {}).get("status") != "synthetic":
        fields.append("actual_url")
    if source.get("bytes") is None:
        fields.append("bytes")
    if source.get("sha256") is None:
        fields.append("sha256")
    if source.get("etag") is None:
        fields.append("etag")
    if source.get("last_modified") is None:
        fields.append("last_modified")
    if source.get("release") is None:
        fields.append("release")
    if source.get("row_count") is None:
        fields.append("row_count")
    if source.get("license", {}).get("status") != "verified":
        fields.append("license")
    return fields


def summarize_lock(lock: Mapping[str, Any]) -> dict[str, Any]:
    layer_counts: dict[str, int] = {}
    availability_counts: dict[str, int] = {}
    license_status_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    unverified: dict[str, list[str]] = {}
    pinned_sha = 0
    optional_ids: list[str] = []
    row_count_ids: list[str] = []
    for source in lock["sources"]:
        layer_counts[source["layer"]] = layer_counts.get(source["layer"], 0) + 1
        kind_counts[source["kind"]] = kind_counts.get(source["kind"], 0) + 1
        status = source["availability"]["status"]
        availability_counts[status] = availability_counts.get(status, 0) + 1
        license_status = source["license"]["status"]
        license_status_counts[license_status] = license_status_counts.get(license_status, 0) + 1
        if source.get("sha256") is not None:
            pinned_sha += 1
        if source.get("optional"):
            optional_ids.append(source["source_id"])
        if source.get("row_count") is not None:
            row_count_ids.append(source["source_id"])
        fields = _unverified_fields(source)
        if fields:
            unverified[source["source_id"]] = fields
    return {
        "lock_id": lock["lock_id"],
        "lock_kind": lock["lock_kind"],
        "lock_sha256": sha256_bytes(canonical_json_bytes(lock)),
        "schema_version": lock["schema_version"],
        "retrieved_at": lock["retrieved_at"],
        "source_count": len(lock["sources"]),
        "fallback_count": len(lock["fallbacks"]),
        "layer_counts": dict(sorted(layer_counts.items())),
        "kind_counts": dict(sorted(kind_counts.items())),
        "availability_counts": dict(sorted(availability_counts.items())),
        "license_status_counts": dict(sorted(license_status_counts.items())),
        "pinned_sha256_sources": pinned_sha,
        "row_count_sources": sorted(row_count_ids),
        "optional_sources": sorted(optional_ids),
        "fallback_ids": sorted(fallback["fallback_id"] for fallback in lock["fallbacks"]),
        "fallback_claims_evidence": any(bool(fallback["claims_evidence"]) for fallback in lock["fallbacks"]),
        "unverified": dict(sorted(unverified.items())),
        "unverified_field_count": sum(len(fields) for fields in unverified.values()),
        "declared_unverified_claims": list(lock["unverified"]),
        "policy": dict(lock["policy"]),
        "counts": dict(lock["counts"]),
        "species_taxa": list(lock["species_taxa"]),
    }


def build_check_report(
    lock: Mapping[str, Any],
    *,
    mode: str,
    fixture_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render the deterministic, path-free ``--check`` JSON report."""

    report: dict[str, Any] = {
        "schema": CHECK_REPORT_SCHEMA,
        "ok": True,
        "mode": mode,
        "network_used": False,
        "writes_data": False,
        **summarize_lock(lock),
    }
    if fixture_manifest is not None:
        report["fixture"] = {
            "fixture_id": fixture_manifest["fixture_id"],
            "file_count": len(fixture_manifest["files"]),
            "managed_files_verified": len(fixture_manifest["files"]),
            "synthetic_byte_files": sum(
                1 for item in fixture_manifest["files"] if item["role"] == "synthetic_source_bytes"
            ),
            "manifest_sha256": sha256_bytes(canonical_json_bytes(fixture_manifest)),
            "lock_sha256": fixture_manifest["lock_sha256"],
            "no_real_data": fixture_manifest["no_real_data"],
        }
    return report


# ---------------------------------------------------------------------------
# Committed synthetic fixture: deterministic self-authored bytes only

_FIXTURE_HEADER = (
    "# SYNTHETIC FIXTURE: self-authored by Cytoweave; not derived from Reactome, SGD,\n"
    "# Cell Ontology, Uberon, CLO or any other real release. CC0-1.0. Never use as real data.\n"
)

_FIXTURE_README = """# Stage L-1 synthetic source fixture

This directory is a **metadata-only** Stage L-1 source fixture plus a handful of
tiny **self-authored synthetic byte files**.  It contains **no real Reactome,
SGD or ontology bytes and no slices of real releases** (design §4: a committed
fixture must be self-authored or explicitly redistributable; an official large
file may not be sliced into a fixture).

The fixture exercises the strict `cytoweave.stage_l.source_lock/v1` schema:

- `source_lock.json` — a synthetic lock whose `fixture_file` fields bind the
  committed byte files and whose digests must match exactly;
- `manifest.json` — flat fixture manifest with the byte count and SHA-256 of
  every member (manifest.json cannot hash itself);
- `reactome_pathways_sample.tsv`, `reactome_relations_sample.tsv`,
  `sgd_phenotype_sample.tsv`, `synthetic_ontology_terms.obo` — fabricated,
  clearly labelled rows with synthetic `*-SYN-*` identifiers;
- this `README.md`.

Every source availability is `synthetic`, every URL uses the reserved
`fixture://` scheme, and one metadata-only entry demonstrates how an
explicitly **unverified** license/availability record must be carried (with
`local_only: true` and `redistribution: unknown`).

Regenerate/verify offline:

```bash
python3 tools/data/stage_l_sources.py --check --offline --fixture
python3 tools/data/stage_l_sources.py --write-fixture tests/fixtures/stage_l_sources --force
```

No network is used by either command.
"""


def _tsv_bytes(rows: Sequence[Sequence[str]], comment_lines: Sequence[str]) -> bytes:
    lines = [*comment_lines]
    for row in rows:
        lines.append("\t".join(row))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _synthetic_data_row_count(raw: bytes) -> int:
    """Count synthetic data rows (comment/header lines are excluded)."""

    return sum(1 for line in raw.decode("utf-8").splitlines() if line and not line.startswith("#"))


def _fixture_byte_files() -> dict[str, bytes]:
    return {
        "reactome_pathways_sample.tsv": _tsv_bytes(
            [
                ("R-SYN-9001", "Synthetic pathway alpha", "Homo sapiens"),
                ("R-SYN-9002", "Synthetic pathway beta", "Homo sapiens"),
                ("R-SYN-9003", "Synthetic pathway gamma", "Saccharomyces cerevisiae"),
                ("R-SYN-9004", "Synthetic pathway delta", "Saccharomyces cerevisiae"),
                ("R-SYN-9005", "Synthetic pathway epsilon", "Saccharomyces cerevisiae"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: stable_id<TAB>name<TAB>species",
            ],
        ),
        "reactome_relations_sample.tsv": _tsv_bytes(
            [
                ("R-SYN-9001", "R-SYN-9003"),
                ("R-SYN-9001", "R-SYN-9004"),
                ("R-SYN-9003", "R-SYN-9005"),
                ("R-SYN-9004", "R-SYN-9005"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: parent_stable_id<TAB>child_stable_id",
            ],
        ),
        "sgd_phenotype_sample.tsv": _tsv_bytes(
            [
                ("SYN-STRAIN-1", "SYN-GENE-1", "synthetic phenotype alpha", "SYN-REF-1"),
                ("SYN-STRAIN-1", "SYN-GENE-2", "synthetic phenotype beta", "SYN-REF-2"),
                ("SYN-STRAIN-2", "SYN-GENE-1", "synthetic phenotype gamma", "SYN-REF-3"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: strain<TAB>gene<TAB>phenotype<TAB>citation",
            ],
        ),
        "synthetic_ontology_terms.obo": (
            "format-version: 1.2\n"
            "ontology: synthetic_stage_l_terms\n"
            "data-version: synthetic-v1\n"
            "date: 11:12:2026 00:00\n"
            + _FIXTURE_HEADER
            + "\n"
            "[Term]\nid: SYN:0000001\nname: synthetic cell class\nis_a: SYN:0000000\n\n"
            "[Term]\nid: SYN:0000002\nname: synthetic cell line\nis_a: SYN:0000000\n"
        ).replace("\r\n", "\n").encode("utf-8"),
    }


def _fixture_license(scope: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "id": "CC0-1.0",
        "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "Cytoweave self-authored synthetic fixture; no third-party bytes",
        "redistribution": "allowed",
        "basis": "self-authored fixture; project license CC0-1.0",
        "scope": scope,
    }


def _fixture_source(
    *,
    source_id: str,
    layer: str,
    kind: str,
    name: str,
    fixture_file: str | None,
    raw: bytes | None,
    row_count: int | None,
    row_count_semantics: str | None,
    parser_version: str,
    optional: bool = False,
    license_value: Mapping[str, Any] | None = None,
    availability_status: str = "synthetic",
    local_only: bool = False,
    notes: str,
) -> dict[str, Any]:
    synthetic = availability_status == "synthetic"
    return {
        "source_id": source_id,
        "layer": layer,
        "kind": kind,
        "name": name,
        "url": f"fixture://stage_l_sources/{fixture_file}" if fixture_file else "fixture://stage_l_sources/metadata_only",
        "actual_url": None,
        "alternate_urls": [],
        "bytes": len(raw) if raw is not None else None,
        "sha256": sha256_bytes(raw) if raw is not None else None,
        "etag": None,
        "last_modified": None,
        "release": "synthetic-v1" if synthetic else None,
        "license": dict(license_value) if license_value is not None else _fixture_license("synthetic fixture file"),
        "row_count": row_count,
        "row_count_semantics": row_count_semantics,
        "parser_version": parser_version,
        "availability": {
            "status": availability_status,
            "method": "SYNTHETIC" if synthetic else "NONE",
            "checked_at": DECLARED_RETRIEVED_AT if synthetic else None,
            "http_status": None,
            "note": (
                "self-authored synthetic fixture; no network probe and no real source bytes"
                if synthetic
                else "synthetic metadata-only placeholder; no availability was probed and no license was verified"
            ),
        },
        "fixture_file": fixture_file,
        "optional": optional,
        "local_only": local_only,
        "notes": notes,
    }


def synthetic_fixture_files() -> dict[str, bytes]:
    """Generate the committed fixture entirely in memory (deterministic)."""

    data = _fixture_byte_files()
    pathway_rows = _synthetic_data_row_count(data["reactome_pathways_sample.tsv"])
    relation_rows = _synthetic_data_row_count(data["reactome_relations_sample.tsv"])
    phenotype_rows = _synthetic_data_row_count(data["sgd_phenotype_sample.tsv"])
    ontology_terms = data["synthetic_ontology_terms.obo"].decode("utf-8").count("[Term]")

    sources = [
        _fixture_source(
            source_id="reactome_synthetic_pathways",
            layer="reactome",
            kind="data_file",
            name="synthetic Reactome-like pathway rows",
            fixture_file="reactome_pathways_sample.tsv",
            raw=data["reactome_pathways_sample.tsv"],
            row_count=pathway_rows,
            row_count_semantics="synthetic pathway rows; header/comment lines excluded; not a reaction count",
            parser_version="stage_l_synthetic_pathways/1",
            notes="Fabricated pathway rows; never presented as Reactome release 98 content.",
        ),
        _fixture_source(
            source_id="reactome_synthetic_relations",
            layer="reactome",
            kind="data_file",
            name="synthetic Reactome-like hierarchy rows",
            fixture_file="reactome_relations_sample.tsv",
            raw=data["reactome_relations_sample.tsv"],
            row_count=relation_rows,
            row_count_semantics="synthetic parent-child rows; not part of a real release",
            parser_version="stage_l_synthetic_relations/1",
            notes="Fabricated hierarchy edges; added only to exercise row-count validation.",
        ),
        _fixture_source(
            source_id="sgd_synthetic_phenotype",
            layer="sgd",
            kind="data_file",
            name="synthetic SGD-like phenotype rows",
            fixture_file="sgd_phenotype_sample.tsv",
            raw=data["sgd_phenotype_sample.tsv"],
            row_count=phenotype_rows,
            row_count_semantics="synthetic phenotype rows; header/comment lines excluded; no experimental evidence",
            parser_version="stage_l_synthetic_phenotype/1",
            optional=True,
            notes="Fabricated phenotype rows; must never be cited as SGD evidence or graded E1/E2.",
        ),
        _fixture_source(
            source_id="cl_synthetic_ontology_terms",
            layer="ontology",
            kind="ontology_file",
            name="synthetic ontology term metadata",
            fixture_file="synthetic_ontology_terms.obo",
            raw=data["synthetic_ontology_terms.obo"],
            row_count=ontology_terms,
            row_count_semantics="synthetic [Term] stanzas; no real CL/Uberon/CLO accession is present",
            parser_version="stage_l_synthetic_obo/1",
            notes="Fabricated ontology terms using the SYN: prefix only; no real accession is copied.",
        ),
        _fixture_source(
            source_id="sgd_synthetic_metadata_portal",
            layer="sgd",
            kind="portal",
            name="synthetic metadata-only portal record",
            fixture_file=None,
            raw=None,
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l_synthetic_portal/1",
            license_value={
                "status": "unverified",
                "id": None,
                "uri": None,
                "attribution": None,
                "redistribution": "unknown",
                "basis": None,
                "scope": "synthetic metadata-only record; no real license claim",
            },
            availability_status="not_attempted",
            local_only=True,
            notes=(
                "Deliberate metadata-only entry: availability is not_attempted and the license is unverified, "
                "so the lock must keep it local_only and may never claim redistribution."
            ),
        ),
    ]
    counts = {
        "synthetic_ontology_terms": ontology_terms,
        "synthetic_pathway_relation_rows": relation_rows,
        "synthetic_pathway_rows": pathway_rows,
        "synthetic_phenotype_rows": phenotype_rows,
        "reactome_reaction_counts": "unverified",
    }
    unverified = sorted(
        [
            "fixture.portal.availability",
            "fixture.portal.license",
            "reactome.reaction_counts",
            "synthetic_ontology_terms.real_ontology_accessions",
        ]
    )
    lock = {
        "schema": SOURCE_LOCK_SCHEMA,
        "schema_version": LOCK_SCHEMA_VERSION,
        "lock_id": "stage_l_sources_synthetic_v1",
        "lock_kind": "synthetic_fixture",
        "design_authority": DESIGN_AUTHORITY,
        "retrieved_at": DECLARED_RETRIEVED_AT,
        "template_sha256": None,
        "species_taxa": [4932, 9606],
        "policy": _policy_payload(),
        "counts": counts,
        "unverified": unverified,
        "sources": sources,
        "fallbacks": [
            {
                "fallback_id": "sgd_api_synthetic",
                "layer": "sgd",
                "name": "synthetic SGD API fallback placeholder",
                "url": "https://fixture.invalid/synthetic_sgd_backend",
                "status": "not_attempted",
                "checked_at": None,
                "http_status": None,
                "license_status": "unverified",
                "claims_evidence": False,
                "note": "Fixture placeholder only; a real fallback must be probed and cached before use.",
            },
            {
                "fallback_id": "quickgo_synthetic",
                "layer": "sgd",
                "name": "synthetic QuickGO fallback placeholder",
                "url": "https://fixture.invalid/synthetic_quickgo",
                "status": "not_attempted",
                "checked_at": None,
                "http_status": None,
                "license_status": "unverified",
                "claims_evidence": False,
                "note": "Fixture placeholder only; GO annotation never replaces phenotype evidence.",
            },
            {
                "fallback_id": "reactome_structure_only_synthetic",
                "layer": "reactome",
                "name": "synthetic Reactome-structure-only fallback placeholder",
                "url": "https://fixture.invalid/synthetic_reactome_pathways",
                "status": "not_attempted",
                "checked_at": None,
                "http_status": None,
                "license_status": "unverified",
                "claims_evidence": False,
                "note": "Fixture placeholder only; a structure-only catalog keeps every evidence item at E0.",
            },
        ],
    }
    lock_bytes = canonical_json_bytes(lock)
    files: dict[str, bytes] = dict(data)
    files["README.md"] = _FIXTURE_README.encode("utf-8")
    files["source_lock.json"] = lock_bytes
    manifest = {
        "schema": SOURCE_FIXTURE_MANIFEST_SCHEMA,
        "fixture_id": "stage_l_sources_synthetic_v1",
        "description": (
            "metadata-only Stage L-1 synthetic fixture; self-authored byte files with pinned digests; "
            "no real Reactome/SGD/ontology data"
        ),
        "lock_path": "source_lock.json",
        "lock_sha256": sha256_bytes(lock_bytes),
        "no_real_data": True,
        "network_used": False,
        "files": [
            {
                "path": name,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "role": (
                    "source_lock"
                    if name == "source_lock.json"
                    else "documentation"
                    if name.endswith(".md")
                    else "synthetic_source_bytes"
                ),
            }
            for name, raw in sorted(files.items())
        ],
    }
    files["manifest.json"] = canonical_json_bytes(manifest)
    return dict(sorted(files.items()))


def _policy_payload() -> dict[str, Any]:
    return {
        "network_default": False,
        "network_requires_explicit_flag": True,
        "offline_check_deterministic": True,
        "full_data_local_only": True,
        "repository_payload": [
            "source_lock_template",
            "synthetic_fixture",
            "builder",
        ],
        "no_fabricated_bytes": True,
        "no_fabricated_licenses": True,
        "unverified_fields_explicit": True,
        "unknown_license_forces_local_only": True,
        "redistribution_requires_verified_license": True,
        "reaction_count_claims": "unverified_until_sbml_biopax_build",
    }


# ---------------------------------------------------------------------------
# Committed fixture loading, verification and maintenance


def load_fixture_manifest(fixture_dir: Path) -> dict[str, Any]:
    """Load and strictly verify the flat fixture manifest and member bytes."""

    directory = Path(fixture_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise SourceLockError(
            [{"path": "manifest.json", "code": "missing_file", "message": "fixture manifest is absent"}],
            message="The Stage L-1 fixture manifest is missing.",
        )
    if manifest_path.stat().st_size > MAX_LOCK_BYTES:
        raise SourceLockError(
            [{"path": "manifest.json", "code": "fixture_too_large", "message": "fixture manifest is too large"}],
            message="The Stage L-1 fixture manifest is too large.",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError(
            [{"path": "manifest.json", "code": "invalid_json", "message": f"cannot parse fixture manifest ({type(error).__name__})"}],
            message="The Stage L-1 fixture manifest is not valid JSON.",
        ) from None
    expected_keys = frozenset(
        {"schema", "fixture_id", "description", "lock_path", "lock_sha256", "no_real_data", "network_used", "files"}
    )
    errors: list[dict[str, str]] = []
    if not isinstance(manifest, Mapping):
        _fail(errors, "$", "invalid_value", "manifest root must be a JSON object")
    else:
        _check_keys(manifest, expected_keys, "", errors)
        if manifest.get("schema") != SOURCE_FIXTURE_MANIFEST_SCHEMA:
            _fail(errors, "schema", "invalid_schema", f"must be exactly {SOURCE_FIXTURE_MANIFEST_SCHEMA!r}")
        _require_text(manifest.get("fixture_id"), "fixture_id", errors)
        _require_text(manifest.get("description"), "description", errors)
        if manifest.get("no_real_data") is not True:
            _fail(errors, "no_real_data", "policy_violation", "the fixture must assert no_real_data=true")
        if manifest.get("network_used") is not False:
            _fail(errors, "network_used", "policy_violation", "the fixture must assert network_used=false")
        lock_path = manifest.get("lock_path")
        if not _is_safe_relative_name(lock_path):
            _fail(errors, "lock_path", "invalid_value", "must be a single safe relative file name")
        lock_sha = manifest.get("lock_sha256")
        if not isinstance(lock_sha, str) or not _SHA256_RE.match(lock_sha):
            _fail(errors, "lock_sha256", "invalid_value", "must be a lowercase SHA-256")
        files = manifest.get("files")
        if _require_list(files, "files", errors):
            declared: dict[str, Mapping[str, Any]] = {}
            for index, item in enumerate(files):
                path = f"files[{index}]"
                if not _require_mapping(item, path, errors):
                    continue
                _check_keys(item, frozenset({"path", "bytes", "sha256", "role"}), path, errors)
                name = item.get("path")
                if not _is_safe_relative_name(name):
                    _fail(errors, f"{path}.path", "invalid_value", "must be a single safe relative file name")
                    continue
                if name in declared:
                    _fail(errors, f"{path}.path", "duplicate", "fixture member is declared twice")
                declared[name] = item
                if item.get("role") not in FIXTURE_FILE_ROLES:
                    _fail(errors, f"{path}.role", "invalid_value", f"must be one of {sorted(FIXTURE_FILE_ROLES)}")
                nbytes = item.get("bytes")
                if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes < 0:
                    _fail(errors, f"{path}.bytes", "invalid_value", "must be a non-negative integer")
                sha = item.get("sha256")
                if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                    _fail(errors, f"{path}.sha256", "invalid_value", "must be a lowercase SHA-256")
            if "manifest.json" in declared:
                _fail(errors, "files", "manifest_mismatch", "manifest.json cannot declare its own digest")
            try:
                entries = sorted(entry.name for entry in directory.iterdir())
            except OSError as error:  # pragma: no cover - defensive
                _fail(errors, "$", "missing_file", f"cannot list fixture directory ({type(error).__name__})")
                entries = []
            expected = sorted([*declared, "manifest.json"])
            if entries != expected:
                _fail(
                    errors,
                    "files",
                    "manifest_mismatch",
                    "fixture directory members do not exactly match the manifest",
                )
            for name, item in sorted(declared.items()):
                candidate = directory / name
                if candidate.is_symlink() or not candidate.is_file():
                    _fail(errors, f"files.{name}", "unexpected_file", "fixture member must be a regular file")
                    continue
                raw = candidate.read_bytes()
                if item.get("bytes") != len(raw):
                    _fail(errors, f"files.{name}.bytes", "byte_mismatch", "manifest byte count does not match")
                if item.get("sha256") != sha256_bytes(raw):
                    _fail(errors, f"files.{name}.sha256", "sha256_mismatch", "manifest SHA-256 does not match")
            lock_entry = declared.get(str(lock_path))
            if lock_entry is not None and lock_entry.get("sha256") != lock_sha:
                _fail(errors, "lock_sha256", "sha256_mismatch", "manifest lock digest is inconsistent with its file entry")
    _raise_if(
        errors,
        message="The Stage L-1 fixture manifest failed strict validation or its bytes drifted.",
        exit_code=EXIT_MISMATCH if any(item["code"] in {"byte_mismatch", "sha256_mismatch", "manifest_mismatch"} for item in errors) else EXIT_REFUSED,
    )
    return dict(manifest)


def load_fixture_lock(fixture_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the committed fixture lock after verifying manifest and bindings."""

    directory = Path(fixture_dir)
    manifest = load_fixture_manifest(directory)
    lock_path = directory / manifest["lock_path"]
    raw = lock_path.read_bytes()
    if sha256_bytes(raw) != manifest["lock_sha256"]:
        raise SourceLockError(
            [{"path": manifest["lock_path"], "code": "sha256_mismatch", "message": "lock digest does not match the manifest"}],
            message="The Stage L-1 fixture lock digest does not match the manifest.",
            exit_code=EXIT_MISMATCH,
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError(
            [{"path": manifest["lock_path"], "code": "invalid_json", "message": f"cannot parse lock ({type(error).__name__})"}],
            message="The Stage L-1 fixture lock is not valid JSON.",
        ) from None
    lock = validate_source_lock(payload, lock_kind="synthetic_fixture", fixture_dir=directory)
    return lock, manifest


def check_fixture(fixture_dir: Path | None = None) -> dict[str, Any]:
    """Verify a committed fixture byte-for-byte against code-generated bytes."""

    directory = Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
    lock, manifest = load_fixture_lock(directory)
    generated = synthetic_fixture_files()
    try:
        actual_names = sorted(entry.name for entry in directory.iterdir())
    except OSError as error:  # pragma: no cover - defensive
        raise SourceLockError(
            [{"path": "$", "code": "missing_file", "message": f"cannot list fixture ({type(error).__name__})"}],
            message="The Stage L-1 fixture directory cannot be listed.",
        ) from None
    errors: list[dict[str, str]] = []
    if actual_names != sorted(generated):
        _fail(errors, "fixture", "manifest_mismatch", "committed fixture members drifted from the generator")
    for name, expected in sorted(generated.items()):
        candidate = directory / name
        if not candidate.is_file():
            continue
        if candidate.read_bytes() != expected:
            _fail(errors, name, "byte_mismatch", "committed fixture bytes differ from the deterministic generator")
    _raise_if(
        errors,
        message="The committed Stage L-1 fixture does not match the deterministic generator.",
        exit_code=EXIT_MISMATCH,
    )
    return build_check_report(lock, mode="fixture", fixture_manifest=manifest)


def check_declared() -> dict[str, Any]:
    """Validate the built-in declared template (no network, no bytes pinned)."""

    lock = validate_source_lock(declared_source_lock(), lock_kind="declared_template")
    return build_check_report(lock, mode="declared")


def check_lock_file(lock_path: Path) -> dict[str, Any]:
    """Validate an explicit local lock file (e.g. a locally built one)."""

    path = Path(lock_path)
    if not path.is_file():
        raise SourceLockError(
            [{"path": path.name, "code": "missing_file", "message": "lock file is absent"}],
            message="The Stage L-1 lock file is missing.",
        )
    if path.stat().st_size > MAX_LOCK_BYTES:
        raise SourceLockError(
            [{"path": path.name, "code": "fixture_too_large", "message": "lock file is too large"}],
            message="The Stage L-1 lock file is too large.",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError(
            [{"path": path.name, "code": "invalid_json", "message": f"cannot parse lock ({type(error).__name__})"}],
            message="The Stage L-1 lock file is not valid JSON.",
        ) from None
    lock = validate_source_lock(payload)
    return build_check_report(lock, mode="lock")


# ---------------------------------------------------------------------------
# Declared source template (real source metadata, no data bytes committed)
#
# ``None`` values below are deliberate: they are the explicit "not verified"
# fields the design requires.  Only digests/row counts that were really measured
# by the maintainer on 2026-12-11 are filled in; everything else stays null and
# is reported as unverified.  The template never contains full data bytes.

#: Digests and row counts measured from the 2026-12-11 verification downloads.
#: ``None`` means "not measured/not verified"; it is never guessed.
_MEASURED: dict[str, int | str | None] = {
    "reactome_pathways_sha256": "b8103a50d625ffb6acd18cddffcce0ceb0fdf36b19392d104c32bb1fcc7e2f9f",
    "reactome_pathways_rows": 23652,
    "reactome_pathways_human_rows": 2889,
    "reactome_pathways_yeast_rows": 851,
    "reactome_relations_sha256": "aa3609ee852442899b400bf4817b36311d820883ecd75259ed77531d93d8f1dc",
    "reactome_relations_rows": 23762,
    "sgd_phenotype_sha256": "5c5206c3331db4db86bfe76d6f5f03c94273038f788d3b31057c90e086a62d71",
    "sgd_phenotype_rows": 202998,
    "sgd_go_slim_sha256": "974b9b808541b3a7a514cc49180eb0b56de674509353f6164826a24d77c69721",
    "sgd_go_slim_rows": 57671,
}


def _reactome_license(scope: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "id": "CC0-1.0",
        "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": (
            "Reactome (https://reactome.org), release 98. The knowledgebase data are CC0 1.0; "
            "retain the source citation and release number for traceability."
        ),
        "redistribution": "allowed",
        "basis": (
            "Reactome License Agreement (https://reactome.org/license) states knowledgebase data are "
            "CC0 1.0; per-file release declarations are re-checked at download time (design §2.1, "
            "retrieved 2026-12-11). Dynamic web pages are never a build input."
        ),
        "scope": scope,
    }


def _sgd_license(scope: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "id": "CC-BY-4.0",
        "uri": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": (
            "Saccharomyces Genome Database (SGD), https://www.yeastgenome.org; retain attribution and "
            "the SGD citation for the downloaded snapshot."
        ),
        "redistribution": "allowed",
        "basis": (
            "The SGD downloads page footer declares Creative Commons Attribution 4.0 via a "
            "rel=\"license\" link (https://www.yeastgenome.org/downloads, retrieved 2026-12-11). "
            "The file bodies carry no separate license header, so this is a site-level statement "
            "that must be re-checked on every release (design §2.2)."
        ),
        "scope": scope,
    }


def _ontology_license(
    *, license_id: str, license_uri: str, attribution: str, basis: str, scope: str
) -> dict[str, Any]:
    return {
        "status": "verified",
        "id": license_id,
        "uri": license_uri,
        "attribution": attribution,
        "redistribution": "allowed",
        "basis": basis,
        "scope": scope,
    }


def _unverified_license(scope: str) -> dict[str, Any]:
    return {
        "status": "unverified",
        "id": None,
        "uri": None,
        "attribution": None,
        "redistribution": "unknown",
        "basis": None,
        "scope": scope,
    }


def _available(
    method: str,
    checked_at: str,
    http_status: int,
    note: str,
) -> dict[str, Any]:
    return {
        "status": "available",
        "method": method,
        "checked_at": checked_at,
        "http_status": http_status,
        "note": note,
    }


def _outage(
    status: str,
    method: str,
    checked_at: str,
    http_status: int | None,
    note: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "method": method,
        "checked_at": checked_at,
        "http_status": http_status,
        "note": note,
    }


def _declared_source(
    *,
    source_id: str,
    layer: str,
    kind: str,
    name: str,
    url: str,
    actual_url: str | None,
    alternate_urls: Sequence[str],
    nbytes: int | None,
    sha256: str | None,
    etag: str | None,
    last_modified: str | None,
    release: str | None,
    license_value: Mapping[str, Any],
    row_count: int | None,
    row_count_semantics: str | None,
    parser_version: str,
    availability: Mapping[str, Any],
    optional: bool,
    local_only: bool,
    notes: str,
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "layer": layer,
        "kind": kind,
        "name": name,
        "url": url,
        "actual_url": actual_url,
        "alternate_urls": list(alternate_urls),
        "bytes": nbytes,
        "sha256": sha256,
        "etag": etag,
        "last_modified": last_modified,
        "release": release,
        "license": dict(license_value),
        "row_count": row_count,
        "row_count_semantics": row_count_semantics,
        "parser_version": parser_version,
        "availability": dict(availability),
        "fixture_file": None,
        "optional": optional,
        "local_only": local_only,
        "notes": notes,
    }


def _declared_sources() -> list[dict[str, Any]]:
    reactome_version_note = (
        "HTTP 200 metadata response re-checked 2026-12-11; design §2.1 records the body value 98. "
        "The response body is not read and never used as a build input."
    )
    reactome_sbml_note = (
        "Optional large local-only archive. HEAD metadata re-checked 2026-12-11; reaction/event/entity/"
        "compartment counts remain unverified until the offline SBML build parses the pinned bytes."
    )
    reactome_biopax_note = (
        "Optional large local-only archive kept for parser cross-checks. HEAD metadata re-checked "
        "2026-12-11; no BioPAX counts are claimed."
    )
    sgd_phenotype_note = (
        "HTTP archive host (http://sgd-archive.yeastgenome.org/...) and HTTPS downloads host both "
        "returned HTTP 200 on 2026-12-11; HTTPS to some SGD hosts fails on some networks, so the HTTP "
        "archive URL is the declared alternate. bytes/ETag/Last-Modified are from HEAD; SHA-256 and the "
        "data-row count are from a full archive download. No official SGD release identifier was "
        "published, so ``release`` stays null and Last-Modified is the snapshot anchor."
    )
    sgd_go_note = (
        "Optional GO-Slim functional-annotation aid. HTTP 200 on 2026-12-11; bytes/ETag/Last-Modified "
        "come from HEAD and SHA-256/row count from a full download. GO-Slim mapping is not GO experimental "
        "evidence and can never raise a pathway above E1."
    )
    cl_note = (
        "OBO Foundry registry metadata (license) and the versioned cl.obo release asset were verified on "
        "2026-12-11. The purl URL is recorded as the stable entry point but the mutable 'latest' redirect "
        "is not a build input: use the pinned v2026-11-13 asset. No term projection is loaded from a large "
        "ontology dump; only stable IDs/labels/parents may be projected in L-3."
    )
    uberon_note = (
        "Uberon licence is CC BY 3.0 per its OBO Foundry release metadata (not CC BY 4.0). The pinned "
        "v2026-11-05 obo asset was verified on 2026-12-11. Uberon describes anatomy, not cell types; it "
        "must not be used to infer a cell class."
    )
    clo_note = (
        "The purl redirect target (raw.githubusercontent.com CLO master) failed a TLS connection on "
        "2026-12-11, so this is an explicit outage record. The CLO release is mutable master, so no "
        "version, bytes or SHA-256 can be pinned and CLO term projections stay blocked. The licence field "
        "comes from the separately reachable OBO Foundry registry metadata; no accession or version is "
        "fabricated."
    )
    sources = [
        _declared_source(
            source_id="reactome_release_98_pathways",
            layer="reactome",
            kind="data_file",
            name="Reactome release 98 pathway list (ReactomePathways.txt)",
            url="https://download.reactome.org/98/ReactomePathways.txt",
            actual_url="https://download.reactome.org/98/ReactomePathways.txt",
            alternate_urls=[],
            nbytes=1596703,
            sha256=_MEASURED["reactome_pathways_sha256"],
            etag="587a5eb3582ae3eb4604761e99ca147d",
            last_modified="2026-10-22T03:51:47Z",
            release="98",
            license_value=_reactome_license("Reactome knowledgebase data file; release 98"),
            row_count=23652,
            row_count_semantics=(
                "pathway rows across all species; Homo sapiens 2889 and Saccharomyces cerevisiae 851. "
                "These are pathway rows, not reaction/event counts."
            ),
            parser_version="stage_l/reactome_pathways/1",
            availability=_available(
                "HEAD",
                DECLARED_RETRIEVED_AT,
                200,
                "HTTP 200 with 1,596,703 bytes and ETag 587a5eb3582ae3eb4604761e99ca147d; the same "
                "bytes/ETag are recorded in design §2.1. Versioned /98/ URL only.",
            ),
            optional=False,
            local_only=True,
            notes=(
                "Versioned /98/ URL only; the mutable /version/ alias is forbidden. Pathway row counts "
                "and the full-file SHA-256 were measured on 2026-12-11. Reaction/event/entity/compartment "
                "counts remain unverified until the SBML/BioPAX build."
            ),
        ),
        _declared_source(
            source_id="reactome_release_98_pathways_relation",
            layer="reactome",
            kind="data_file",
            name="Reactome release 98 pathway hierarchy (ReactomePathwaysRelation.txt)",
            url="https://download.reactome.org/98/ReactomePathwaysRelation.txt",
            actual_url="https://download.reactome.org/98/ReactomePathwaysRelation.txt",
            alternate_urls=[],
            nbytes=635604,
            sha256=_MEASURED["reactome_relations_sha256"],
            etag="90fcb137d0fe0da8e55d9e1ae1119bce",
            last_modified="2026-10-22T03:51:47Z",
            release="98",
            license_value=_reactome_license("Reactome knowledgebase data file; release 98"),
            row_count=23762,
            row_count_semantics="parent-child hierarchy rows; not a pathway or reaction count",
            parser_version="stage_l/reactome_relations/1",
            availability=_available(
                "HEAD",
                DECLARED_RETRIEVED_AT,
                200,
                "HTTP 200 with 635,604 bytes and ETag 90fcb137d0fe0da8e55d9e1ae1119bce; the same "
                "bytes/ETag are recorded in design §2.1.",
            ),
            optional=False,
            local_only=True,
            notes=(
                "Hierarchy edges only; the full-file SHA-256 and 23,762 rows were measured on 2026-12-11. "
                "Cycle/self-loop checks belong to the L-2 builder."
            ),
        ),
        _declared_source(
            source_id="reactome_release_98_sbml_all_species",
            layer="reactome",
            kind="data_file",
            name="Reactome release 98 SBML Level 3 multi-species archive",
            url="https://download.reactome.org/98/all_species.3.1.sbml.tgz",
            actual_url="https://download.reactome.org/98/all_species.3.1.sbml.tgz",
            alternate_urls=[],
            nbytes=219663229,
            sha256=None,
            etag="97a03895d97bcd14b846f50b6fd3f42d-27",
            last_modified="2026-10-22T03:51:56Z",
            release="98",
            license_value=_reactome_license("Reactome knowledgebase data file; release 98"),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/reactome_sbml/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, reactome_sbml_note),
            optional=True,
            local_only=True,
            notes=(
                "Full archive stays outside the repository; only 9606/4932 records may be extracted. "
                "The archive hash is computed at download/build time, never guessed."
            ),
        ),
        _declared_source(
            source_id="reactome_release_98_biopax",
            layer="reactome",
            kind="data_file",
            name="Reactome release 98 BioPAX Level 3 archive",
            url="https://download.reactome.org/98/biopax.zip",
            actual_url="https://download.reactome.org/98/biopax.zip",
            alternate_urls=[],
            nbytes=165125074,
            sha256=None,
            etag="f2195ece977ac0f19b66044633a3090d-20",
            last_modified="2026-10-22T03:51:57Z",
            release="98",
            license_value=_reactome_license("Reactome knowledgebase data file; release 98"),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/reactome_biopax/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, reactome_biopax_note),
            optional=True,
            local_only=True,
            notes="Cross-check parser only; never a primary build input.",
        ),
        _declared_source(
            source_id="reactome_content_service_version",
            layer="reactome",
            kind="api_endpoint",
            name="Reactome Content Service database version endpoint",
            url="https://reactome.org/ContentService/data/database/version",
            actual_url="https://reactome.org/ContentService/data/database/version",
            alternate_urls=[],
            nbytes=None,
            sha256=None,
            etag=None,
            last_modified=None,
            release="98",
            license_value=_reactome_license("Reactome API metadata response; not a data file"),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/reactome_version_endpoint/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, reactome_version_note),
            optional=False,
            local_only=True,
            notes="Verification aid only; the versioned /98/ download URLs are the build inputs.",
        ),
        _declared_source(
            source_id="sgd_phenotype_data",
            layer="sgd",
            kind="data_file",
            name="SGD phenotype data table (phenotype_data.tab)",
            url="https://downloads.yeastgenome.org/curation/literature/phenotype_data.tab",
            actual_url="https://downloads.yeastgenome.org/curation/literature/phenotype_data.tab",
            alternate_urls=[
                "http://sgd-archive.yeastgenome.org/curation/literature/phenotype_data.tab"
            ],
            nbytes=39852193,
            sha256=_MEASURED["sgd_phenotype_sha256"],
            etag="e8e0290ab87f160cb4f5ed6d02943ba8-5",
            last_modified="2026-12-04T09:11:48Z",
            release=None,
            license_value=_sgd_license("SGD curated phenotype data file; site-level CC BY 4.0"),
            row_count=_MEASURED["sgd_phenotype_rows"],
            row_count_semantics=(
                "phenotype data rows; the archived table has no header line, so this is the data-row "
                "count. A row count is not evidence admission and never implies E1/E2 on its own"
            )
            if _MEASURED["sgd_phenotype_rows"] is not None
            else None,
            parser_version="stage_l/sgd_phenotype_tab/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, sgd_phenotype_note),
            optional=False,
            local_only=True,
            notes=(
                "HTTP archive host is the declared alternate when HTTPS fails. Full table stays outside "
                "the repository (local_only); rows may only reach E1/E2 after the L-4 evidence normaliser "
                "checks strain, conditions, citation and mapping."
            ),
        ),
        _declared_source(
            source_id="sgd_go_slim_mapping",
            layer="sgd",
            kind="data_file",
            name="SGD GO-Slim mapping table (go_slim_mapping.tab)",
            url="https://downloads.yeastgenome.org/curation/literature/go_slim_mapping.tab",
            actual_url="https://downloads.yeastgenome.org/curation/literature/go_slim_mapping.tab",
            alternate_urls=[
                "http://sgd-archive.yeastgenome.org/curation/literature/go_slim_mapping.tab"
            ],
            nbytes=4197311,
            sha256=_MEASURED["sgd_go_slim_sha256"],
            etag="c52363f1db2ba111dcaaf0ca7731275b",
            last_modified="2026-12-08T04:30:06Z",
            release=None,
            license_value=_sgd_license("SGD curated GO-Slim mapping file; site-level CC BY 4.0"),
            row_count=_MEASURED["sgd_go_slim_rows"],
            row_count_semantics=(
                "GO-Slim mapping rows; the archived table has no header line, so this is the data-row "
                "count. Optional functional-annotation aid only"
            )
            if _MEASURED["sgd_go_slim_rows"] is not None
            else None,
            parser_version="stage_l/sgd_go_slim_tab/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, sgd_go_note),
            optional=True,
            local_only=True,
            notes=(
                "Optional layer: used only after a separate source/bytes/licence/mapping review and never "
                "presented as phenotype evidence."
            ),
        ),
        _declared_source(
            source_id="sgd_pathway_portal",
            layer="sgd",
            kind="portal",
            name="SGD Biochemical Pathways web portal",
            url="https://pathway.yeastgenome.org/",
            actual_url="https://pathway.yeastgenome.org/",
            alternate_urls=[],
            nbytes=None,
            sha256=None,
            etag=None,
            last_modified=None,
            release=None,
            license_value=_sgd_license("SGD web portal metadata listing; not a bulk data file"),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/sgd_pathway_portal/1",
            availability=_available(
                "GET",
                DECLARED_RETRIEVED_AT,
                200,
                "HTTP 200 HTML portal on 2026-12-11. A web portal is a discovery pointer only; it is not "
                "a batch archive and its rendered content is never a build input.",
            ),
            optional=False,
            local_only=True,
            notes=(
                "The exact bulk pathway archive URL/format/licence/version was not verified, so no guessed "
                "path is written into the lock (design §2.2); the source is recorded as a portal pointer."
            ),
        ),
        _declared_source(
            source_id="cl_ontology_release",
            layer="ontology",
            kind="ontology_file",
            name="Cell Ontology (CL) pinned OBO release",
            url="http://purl.obolibrary.org/obo/cl.obo",
            actual_url="https://github.com/obophenotype/cell-ontology/releases/download/v2026-11-13/cl.obo",
            alternate_urls=["http://purl.obolibrary.org/obo/cl.obo"],
            nbytes=19846560,
            sha256=None,
            etag="0x8DF43C446C244DF",
            last_modified="2026-11-16T09:30:38Z",
            release="v2026-11-13",
            license_value=_ontology_license(
                license_id="CC-BY-4.0",
                license_uri="https://creativecommons.org/licenses/by/4.0/",
                attribution=(
                    "Cell Ontology (CL), OBO Foundry, https://obophenotype.github.io/cell-ontology/; "
                    "retain the CL citation."
                ),
                basis=(
                    "OBO Foundry registry ontologies.jsonld CL entry license.url = "
                    "http://creativecommons.org/licenses/by/4.0/ (retrieved 2026-12-11); re-confirm the "
                    "release file licence at download time."
                ),
                scope="CL OBO release file and derived term projections",
            ),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/ontology_obo/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, cl_note),
            optional=False,
            local_only=True,
            notes=(
                "Only stable CL IDs, labels and parent edges may be projected; no large ontology dump is "
                "copied into the repository. CL has no audited fungal/yeast cell term in scope yet, so the "
                "pilot superclass must use an internal non-ontology scope ID."
            ),
        ),
        _declared_source(
            source_id="uberon_ontology_release",
            layer="ontology",
            kind="ontology_file",
            name="Uberon anatomy ontology pinned OBO release",
            url="http://purl.obolibrary.org/obo/uberon.obo",
            actual_url="https://github.com/obophenotype/uberon/releases/download/v2026-11-05/uberon.obo",
            alternate_urls=["http://purl.obolibrary.org/obo/uberon.obo"],
            nbytes=22534892,
            sha256=None,
            etag="0x8DF3B5A4EA51A76",
            last_modified="2026-11-05T16:31:56Z",
            release="v2026-11-05",
            license_value=_ontology_license(
                license_id="CC-BY-3.0",
                license_uri="https://creativecommons.org/licenses/by/3.0/",
                attribution=(
                    "Uberon, OBO Foundry, http://uberon.org; retain the Uberon citation."
                ),
                basis=(
                    "OBO Foundry registry ontologies.jsonld Uberon entry license.url = "
                    "http://creativecommons.org/licenses/by/3.0/ (retrieved 2026-12-11). Note this is "
                    "CC BY 3.0, not CC BY 4.0."
                ),
                scope="Uberon OBO release file and derived anatomy projections",
            ),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/ontology_obo/1",
            availability=_available("HEAD", DECLARED_RETRIEVED_AT, 200, uberon_note),
            optional=False,
            local_only=True,
            notes=(
                "Human anatomy slot only; Uberon tissues/organism parts are not cell types and never "
                "imply a CL cell class."
            ),
        ),
        _declared_source(
            source_id="clo_ontology_release",
            layer="ontology",
            kind="ontology_file",
            name="Cell Line Ontology (CLO) release metadata",
            url="http://purl.obolibrary.org/obo/clo.owl",
            actual_url=None,
            alternate_urls=[],
            nbytes=None,
            sha256=None,
            etag=None,
            last_modified=None,
            release=None,
            license_value=_ontology_license(
                license_id="CC-BY-4.0",
                license_uri="https://creativecommons.org/licenses/by/4.0/",
                attribution=(
                    "Cell Line Ontology (CLO), OBO Foundry, "
                    "https://github.com/CLO-Ontology/CLO; retain the CLO citation."
                ),
                basis=(
                    "OBO Foundry registry ontologies.jsonld CLO entry license.url = "
                    "https://creativecommons.org/licenses/by/4.0/ (retrieved 2026-12-11)."
                ),
                scope="CLO release file metadata only (release file itself unreachable on 2026-12-11)",
            ),
            row_count=None,
            row_count_semantics=None,
            parser_version="stage_l/ontology_owl/1",
            availability=_outage(
                "unreachable",
                "HEAD",
                DECLARED_RETRIEVED_AT,
                None,
                "purl.obolibrary.org/obo/clo.owl redirects to raw.githubusercontent.com CLO master, whose "
                "TLS connection failed from the verification host on 2026-12-11. This is an explicit "
                "outage record, not a reachability claim.",
            ),
            optional=False,
            local_only=True,
            notes=clo_note,
        ),
    ]
    return sources


def _declared_fallbacks() -> list[dict[str, Any]]:
    return [
        {
            "fallback_id": "sgd_api",
            "layer": "sgd",
            "name": "SGD per-record API fallback",
            "url": "https://www.yeastgenome.org/backend/locus/YAL001C",
            "status": "available",
            "checked_at": DECLARED_RETRIEVED_AT,
            "http_status": 200,
            "license_status": "verified",
            "claims_evidence": False,
            "note": (
                "HTTP 200 application/json for a locus record on 2026-12-11. Per-record retrieval only: "
                "responses must be cached and SHA-pinned in the manifest before use, and annotation-level "
                "records never substitute for SGD phenotype (E2) evidence."
            ),
        },
        {
            "fallback_id": "quickgo_annotations",
            "layer": "sgd",
            "name": "QuickGO GO annotation API fallback",
            "url": "https://www.ebi.ac.uk/QuickGO/annotations?taxonId=4932&limit=1",
            "status": "available",
            "checked_at": DECLARED_RETRIEVED_AT,
            "http_status": 200,
            "license_status": "unverified",
            "claims_evidence": False,
            "note": (
                "HTTP 200 on 2026-12-11, but the bare request returned the QuickGO single-page-app HTML "
                "shell rather than JSON, so the API contract/Accept header must be re-verified before use. "
                "When used, preserve evidence code, reference, qualifier and date; GO is never phenotype "
                "evidence."
            ),
        },
        {
            "fallback_id": "reactome_structure_only",
            "layer": "reactome",
            "name": "Reactome-structure-only fallback",
            "url": "https://download.reactome.org/98/ReactomePathways.txt",
            "status": "available",
            "checked_at": DECLARED_RETRIEVED_AT,
            "http_status": 200,
            "license_status": "verified",
            "claims_evidence": False,
            "note": (
                "If SGD bytes are unavailable, the catalog can still be queried from Reactome structure "
                "with every evidence item at E0 and an explicit missing-evidence note; no SGD evidence is "
                "implied."
            ),
        },
    ]


def declared_source_lock() -> dict[str, Any]:
    """Return the built-in declared source-lock template (metadata only)."""

    claims = {
        "clo.bytes",
        "clo.etag",
        "clo.last_modified",
        "clo.release",
        "ontology.cl_sha256",
        "ontology.clo_ontology_accessions",
        "ontology.term_counts",
        "ontology.uberon_sha256",
        "reactome.biopax_sha256",
        "reactome.compartment_counts",
        "reactome.entity_counts",
        "reactome.event_counts",
        "reactome.reaction_counts",
        "reactome.sbml_sha256",
        "sgd.license.file_level_statement",
        "sgd.release",
    }
    if _MEASURED["sgd_phenotype_sha256"] is None:
        claims.add("sgd.go_slim_sha256")
        claims.add("sgd.phenotype_sha256")
    if _MEASURED["sgd_phenotype_rows"] is None:
        claims.add("sgd.go_slim_rows")
        claims.add("sgd.phenotype_rows")
    counts: dict[str, Any] = {
        "pathway_rows_all_species": _MEASURED["reactome_pathways_rows"],
        "pathway_rows_homo_sapiens": _MEASURED["reactome_pathways_human_rows"],
        "pathway_relation_rows": _MEASURED["reactome_relations_rows"],
        "pathway_rows_saccharomyces_cerevisiae": _MEASURED["reactome_pathways_yeast_rows"],
        "reactome_compartment_counts": "unverified",
        "reactome_entity_counts": "unverified",
        "reactome_event_counts": "unverified",
        "reactome_reaction_counts": "unverified",
        "sgd_go_slim_rows": _MEASURED["sgd_go_slim_rows"] if _MEASURED["sgd_go_slim_rows"] is not None else "unverified",
        "sgd_phenotype_rows": _MEASURED["sgd_phenotype_rows"] if _MEASURED["sgd_phenotype_rows"] is not None else "unverified",
    }
    return {
        "schema": SOURCE_LOCK_SCHEMA,
        "schema_version": LOCK_SCHEMA_VERSION,
        "lock_id": "stage_l_sources_declared_v1",
        "lock_kind": "declared_template",
        "design_authority": DESIGN_AUTHORITY,
        "retrieved_at": DECLARED_RETRIEVED_AT,
        "template_sha256": None,
        "species_taxa": [4932, 9606],
        "policy": _policy_payload(),
        "counts": counts,
        "unverified": sorted(claims),
        "sources": _declared_sources(),
        "fallbacks": _declared_fallbacks(),
    }


def declared_lock_bytes() -> bytes:
    return canonical_json_bytes(declared_source_lock())


# ---------------------------------------------------------------------------
# Explicitly opted-in metadata probe (bounded, body-discarded, no writes)


class ProbeRefused(RuntimeError):
    """A probe failed the explicit opt-in / URL / bound policy (exit code 2)."""


class ProbeFailure(RuntimeError):
    """A probe was allowed but the transport or size cap failed (exit code 3)."""


def _probe_request(url: str, method: str) -> Any:
    import urllib.request  # lazy: only inside the explicit opt-in path

    return urllib.request.Request(url, method=method)


def _default_probe_opener(request: Any, timeout: float) -> Any:
    import urllib.request  # lazy: only inside the explicit opt-in path

    return urllib.request.urlopen(request, timeout=timeout)


def _probe_host(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ProbeRefused(f"probes require an absolute http(s) URL, got {url!r}")
    host = parts.hostname.lower()
    allowed = any(host == name or host.endswith("." + name) for name in PROBE_ALLOWED_HOSTS)
    if not allowed:
        raise ProbeRefused(
            f"probes are limited to the reviewed Stage L hosts {list(PROBE_ALLOWED_HOSTS)}, got {host!r}"
        )
    if parts.scheme == "http" and host not in HTTP_ONLY_HOSTS:
        raise ProbeRefused("only the SGD archive host may be probed over plain HTTP; use HTTPS elsewhere")
    return host


def _header_value(headers: Any, name: str) -> Any:
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    try:
        return getter(name)
    except (KeyError, TypeError):  # pragma: no cover - defensive
        return None


def probe_metadata(
    url: str,
    *,
    allow_network: bool,
    method: str = "HEAD",
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    max_bytes: int = DEFAULT_PROBE_MAX_BYTES,
    opener: Callable[[Any, float], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Probe one metadata endpoint; the response body is discarded, never written."""

    if not allow_network:
        raise ProbeRefused("metadata probing requires the explicit --probe opt-in; no connection was attempted")
    _probe_host(url)
    if method not in {"HEAD", "GET"}:
        raise ProbeRefused(f"probe method must be HEAD or GET, got {method!r}")
    if not 0 < float(timeout) <= MAX_PROBE_TIMEOUT_SECONDS:
        raise ProbeRefused(f"probe timeout must be in (0, {MAX_PROBE_TIMEOUT_SECONDS}] seconds")
    if not 0 < int(max_bytes) <= MAX_PROBE_MAX_BYTES:
        raise ProbeRefused(f"probe read cap must be in (0, {MAX_PROBE_MAX_BYTES}] bytes")

    open_connection = opener if opener is not None else _default_probe_opener
    request = _probe_request(url, method)
    try:
        response = open_connection(request, float(timeout))
    except Exception as error:  # noqa: BLE001 - transport failures are reported, not raised raw
        raise ProbeFailure(f"metadata request failed ({type(error).__name__}); no data was written") from error
    try:
        status = getattr(response, "status", None)
        if status is None:
            getcode = getattr(response, "getcode", None)
            status = getcode() if callable(getcode) else None
        headers = getattr(response, "headers", None)
        actual_url = getattr(response, "geturl", None)
        actual_url = actual_url() if callable(actual_url) else None
        content_length = _header_value(headers, "Content-Length")
        try:
            content_length = int(str(content_length).strip()) if content_length is not None else None
        except (TypeError, ValueError):
            content_length = None
        if method == "GET":
            if content_length is not None and content_length > int(max_bytes):
                raise ProbeFailure(
                    f"metadata response declares {content_length} bytes, above the {max_bytes}-byte cap; it was not read"
                )
            read = getattr(response, "read", None)
            if callable(read):
                body = read(int(max_bytes) + 1)
                if len(body) > int(max_bytes):
                    raise ProbeFailure(f"metadata response exceeded the {max_bytes}-byte cap; it was discarded")
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()

    reachable = isinstance(status, int) and 200 <= status < 400
    timestamp = (clock if clock is not None else _utc_now)()
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
        raise ProbeRefused("the probe clock must return a timezone-aware datetime")
    checked_at = timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d")
    etag = _normalise_etag(_header_value(headers, "ETag"))
    last_modified = _normalise_last_modified(_header_value(headers, "Last-Modified"))
    if method == "HEAD":
        note = "HEAD metadata probe only; no response body was read or written."
    else:
        note = (
            f"GET metadata probe; at most {max_bytes} response bytes were read to enforce the cap and were "
            "immediately discarded (never stored or written)."
        )
    if not reachable:
        note = f"metadata status {status!r} is not a successful 2xx/3xx result. {note}"
    return {
        "url": url,
        "actual_url": actual_url if isinstance(actual_url, str) else None,
        "method": method,
        "checked_at": checked_at,
        "http_status": status if isinstance(status, int) else None,
        "reachable": reachable,
        "content_length_bytes": content_length,
        "etag": etag,
        "last_modified": last_modified,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Explicitly opted-in download to a caller-provided local directory only


class DownloadFailure(RuntimeError):
    """A download transport/size failure (exit code 4)."""


def _default_fetch(
    url: str, temp_path: Path, timeout: float, max_bytes: int
) -> dict[str, Any]:
    """Stream ``url`` into ``temp_path`` with a hard byte cap; return metadata."""

    import urllib.request  # lazy: only inside the explicit opt-in path

    _probe_host(url)
    request = urllib.request.Request(url, method="GET")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except Exception as error:  # noqa: BLE001
        raise DownloadFailure(f"download failed ({type(error).__name__}); no data was kept") from error
    total = 0
    try:
        status = getattr(response, "status", None)
        headers = getattr(response, "headers", None)
        actual_url = getattr(response, "geturl", None)
        actual_url = actual_url() if callable(actual_url) else url
        with temp_path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise DownloadFailure(
                        f"download exceeded the {max_bytes}-byte cap; the partial file was discarded"
                    )
                handle.write(chunk)
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    return {
        "status": status if isinstance(status, int) else None,
        "actual_url": actual_url if isinstance(actual_url, str) else url,
        "etag": _normalise_etag(_header_value(headers, "ETag")),
        "last_modified": _normalise_last_modified(_header_value(headers, "Last-Modified")),
    }


def _sanitise_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "download.bin"


def _download_targets(
    lock: Mapping[str, Any],
    source_ids: Sequence[str] | None,
    *,
    include_optional: bool,
) -> list[Mapping[str, Any]]:
    selected: list[Mapping[str, Any]] = []
    wanted = set(source_ids or ())
    known = {source["source_id"] for source in lock["sources"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise SourceLockError(
            [{"path": "sources", "code": "invalid_value", "message": f"unknown source ids: {unknown}"}],
            message="The requested source id is not present in the lock.",
        )
    for source in lock["sources"]:
        if source["kind"] not in BYTED_KINDS:
            continue
        if source["availability"]["status"] != "available":
            continue
        if source.get("optional") and not include_optional and not wanted:
            continue
        if wanted and source["source_id"] not in wanted:
            continue
        selected.append(source)
    if not selected:
        raise SourceLockError(
            [{"path": "sources", "code": "invalid_value", "message": "no downloadable data-file source was selected"}],
            message="No downloadable data-file source matches the request.",
        )
    return selected


def download_sources(
    lock: Mapping[str, Any],
    output_dir: Path,
    *,
    source_ids: Sequence[str] | None = None,
    include_optional: bool = False,
    fetcher: Callable[[str, Path, float, int], Mapping[str, Any]] | None = None,
    timeout: float = 30.0,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Download selected sources below ``output_dir`` and write a digest receipt.

    The output directory must lie outside this repository; the function refuses
    to write anything when it does not.  Downloaded bytes are verified against
    every pin the lock declares (bytes and/or SHA-256) before being kept.
    """

    target = Path(output_dir)
    if _is_within(target, ROOT):
        raise SourceLockError(
            [{"path": "output", "code": "output_inside_repository", "message": "downloads must stay outside the repository"}],
            message="Stage L-1 refuses to download source data inside the repository.",
        )
    if not 0 < int(max_file_bytes) <= MAX_FILE_BYTES_CAP:
        raise SourceLockError(
            [{"path": "max_file_bytes", "code": "invalid_value", "message": "invalid per-file byte cap"}],
            message="The per-file download cap is invalid.",
        )
    if int(max_total_bytes) <= 0 or int(max_total_bytes) > DEFAULT_MAX_TOTAL_BYTES:
        raise SourceLockError(
            [{"path": "max_total_bytes", "code": "invalid_value", "message": "invalid total byte cap"}],
            message="The total download cap is invalid.",
        )
    selected = _download_targets(lock, source_ids, include_optional=include_optional)
    fetch = fetcher if fetcher is not None else _default_fetch
    target.mkdir(parents=True, exist_ok=True)
    stamp = (clock if clock is not None else _utc_now)()
    if not isinstance(stamp, datetime) or stamp.tzinfo is None:
        raise SourceLockError(
            [{"path": "clock", "code": "invalid_value", "message": "the clock must return a timezone-aware datetime"}],
            message="The download clock is invalid.",
        )
    retrieved_at = stamp.astimezone(timezone.utc).strftime("%Y-%m-%d")
    records: list[dict[str, Any]] = []
    used_names: set[str] = set()
    total = 0
    for source in selected:
        source_id = source["source_id"]
        basename = _sanitise_filename(Path(urlsplit(source["url"]).path).name or source_id)
        filename = f"{source_id}__{basename}"
        if filename in used_names:  # pragma: no cover - source ids are unique
            raise SourceLockError(
                [{"path": source_id, "code": "duplicate", "message": "duplicate download filename"}],
                message="Duplicate download filename.",
            )
        used_names.add(filename)
        final_path = target / filename
        temp_path = target / f".{filename}.part"
        try:
            meta = dict(fetch(source["url"], temp_path, float(timeout), int(max_file_bytes)))
        except DownloadFailure:
            temp_path.unlink(missing_ok=True)
            raise
        except Exception as error:  # noqa: BLE001 - injected/test transports
            temp_path.unlink(missing_ok=True)
            raise DownloadFailure(f"download transport failed ({type(error).__name__}); no data was kept") from error
        if not temp_path.is_file():
            raise DownloadFailure("transport produced no file; no data was kept")
        nbytes = temp_path.stat().st_size
        digest = _sha256_file(temp_path)
        declared_bytes = source.get("bytes")
        declared_sha = source.get("sha256")
        if declared_bytes is not None and nbytes != declared_bytes:
            temp_path.unlink(missing_ok=True)
            raise SourceLockError(
                [
                    {
                        "path": source_id,
                        "code": "byte_mismatch",
                        "message": f"declared {declared_bytes} bytes but the source returned {nbytes}; source drift",
                    }
                ],
                message="A source returned bytes that drifted from the pinned lock.",
                exit_code=EXIT_MISMATCH,
            )
        if declared_sha is not None and digest != declared_sha:
            temp_path.unlink(missing_ok=True)
            raise SourceLockError(
                [
                    {
                        "path": source_id,
                        "code": "sha256_mismatch",
                        "message": "the downloaded SHA-256 does not match the pinned lock; source drift",
                    }
                ],
                message="A source returned a SHA-256 that drifted from the pinned lock.",
                exit_code=EXIT_MISMATCH,
            )
        total += nbytes
        if total > int(max_total_bytes):
            temp_path.unlink(missing_ok=True)
            raise SourceLockError(
                [{"path": "output", "code": "download_too_large", "message": "total download cap exceeded"}],
                message="The total download cap was exceeded; no further files were kept.",
            )
        os.replace(temp_path, final_path)
        actual_url = meta.get("actual_url")
        records.append(
            {
                "source_id": source_id,
                "url": source["url"],
                "actual_url": actual_url if isinstance(actual_url, str) else source["url"],
                "path": filename,
                "bytes": nbytes,
                "sha256": digest,
                "etag": meta.get("etag") if isinstance(meta.get("etag"), str) else None,
                "last_modified": _normalise_last_modified(meta.get("last_modified")),
                "declared_bytes_match": declared_bytes is None or nbytes == declared_bytes,
                "declared_sha256_match": declared_sha is None or digest == declared_sha,
                "license_status": source["license"]["status"],
                "license_id": source["license"]["id"],
                "redistribution": source["license"]["redistribution"],
            }
        )
    receipt = {
        "schema": DOWNLOAD_RECEIPT_SCHEMA,
        "lock_sha256": sha256_bytes(canonical_json_bytes(lock)),
        "retrieved_at": retrieved_at,
        "network_used": True,
        "writes_data": True,
        "local_only": True,
        "ack_local_only": True,
        "repository_paths_written": False,
        "files": sorted(records, key=lambda item: item["source_id"]),
    }
    receipt_bytes = canonical_json_bytes(receipt)
    (target / "download_receipt.json").write_bytes(receipt_bytes)
    receipt["receipt_sha256"] = sha256_bytes(receipt_bytes)
    return receipt


def _load_receipt(download_dir: Path) -> dict[str, Any]:
    directory = Path(download_dir)
    path = directory / "download_receipt.json"
    if not path.is_file():
        raise SourceLockError(
            [{"path": "download_receipt.json", "code": "missing_file", "message": "download receipt is absent"}],
            message="The local download directory has no receipt.",
        )
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError(
            [{"path": "download_receipt.json", "code": "invalid_json", "message": f"cannot parse receipt ({type(error).__name__})"}],
            message="The download receipt is not valid JSON.",
        ) from None
    expected = frozenset(
        {
            "schema",
            "lock_sha256",
            "retrieved_at",
            "network_used",
            "writes_data",
            "local_only",
            "ack_local_only",
            "repository_paths_written",
            "files",
        }
    )
    errors: list[dict[str, str]] = []
    if not isinstance(receipt, Mapping):
        _fail(errors, "$", "invalid_value", "receipt root must be an object")
    else:
        _check_keys(receipt, expected, "", errors)
        if receipt.get("schema") != DOWNLOAD_RECEIPT_SCHEMA:
            _fail(errors, "schema", "invalid_schema", f"must be exactly {DOWNLOAD_RECEIPT_SCHEMA!r}")
        if receipt.get("network_used") is not True or receipt.get("local_only") is not True:
            _fail(errors, "network_used", "policy_violation", "a receipt must record a local-only network download")
        if receipt.get("repository_paths_written") is not False:
            _fail(errors, "repository_paths_written", "policy_violation", "a receipt may never record repository writes")
        files = receipt.get("files")
        if _require_list(files, "files", errors):
            for index, item in enumerate(files):
                path_name = f"files[{index}]"
                if not _require_mapping(item, path_name, errors):
                    continue
                name = item.get("path")
                if not _is_safe_relative_name(name):
                    _fail(errors, f"{path_name}.path", "invalid_value", "must be a single safe relative file name")
                    continue
                candidate = directory / name
                if candidate.is_symlink() or not candidate.is_file():
                    _fail(errors, f"{path_name}.path", "missing_file", "downloaded file is absent")
                    continue
                raw_bytes = candidate.stat().st_size
                if item.get("bytes") != raw_bytes:
                    _fail(errors, f"{path_name}.bytes", "byte_mismatch", "receipt byte count does not match")
                if item.get("sha256") != _sha256_file(candidate):
                    _fail(errors, f"{path_name}.sha256", "sha256_mismatch", "receipt SHA-256 does not match")
    _raise_if(
        errors,
        message="The local download receipt failed validation or its bytes drifted.",
        exit_code=EXIT_MISMATCH if any(item["code"] in {"byte_mismatch", "sha256_mismatch"} for item in errors) else EXIT_REFUSED,
    )
    return dict(receipt)


def build_lock(
    template_lock: Mapping[str, Any],
    download_dir: Path,
    *,
    allow_repo_lock: bool = False,
) -> dict[str, Any]:
    """Re-pin locally downloaded bytes into a lock, fully offline."""

    receipt = _load_receipt(download_dir)
    files = {item["source_id"]: item for item in receipt["files"]}
    lock = json.loads(canonical_json_bytes(template_lock))
    seen = set()
    for source in lock["sources"]:
        record = files.get(source["source_id"])
        if record is None:
            continue
        seen.add(source["source_id"])
        source["bytes"] = record["bytes"]
        source["sha256"] = record["sha256"]
        source["actual_url"] = record["actual_url"]
        if record.get("etag") is not None:
            source["etag"] = record["etag"]
        if record.get("last_modified") is not None:
            source["last_modified"] = record["last_modified"]
        source["availability"] = _available(
            "GET",
            receipt["retrieved_at"],
            200,
            "bytes/SHA-256 re-pinned from the local-only download receipt; no network was used by the build.",
        )
    lock["lock_kind"] = "locally_built"
    lock["retrieved_at"] = max([receipt["retrieved_at"], lock["retrieved_at"]])
    lock["template_sha256"] = sha256_bytes(canonical_json_bytes(template_lock))
    lock["counts"] = dict(lock["counts"])
    lock["unverified"] = sorted(
        claim
        for claim in lock["unverified"]
        if claim
        not in {
            "reactome.sbml_sha256",
            "reactome.biopax_sha256",
            "sgd.phenotype_sha256",
            "sgd.go_slim_sha256",
            "sgd.phenotype_rows",
            "sgd.go_slim_rows",
        }
    )
    validate_source_lock(lock)
    return lock


# ---------------------------------------------------------------------------
# Fixture maintenance writers


def write_synthetic_fixture(target: Path, *, force: bool = False) -> dict[str, bytes]:
    directory = Path(target)
    if directory.exists() and any(directory.iterdir()) and not force:
        raise SourceLockError(
            [{"path": directory.name or "$", "code": "overwrite_refused", "message": "fixture directory is non-empty"}],
            message="Refusing to overwrite a non-empty fixture without --force.",
        )
    directory.mkdir(parents=True, exist_ok=True)
    files = synthetic_fixture_files()
    for name, raw in sorted(files.items()):
        (directory / name).write_bytes(raw)
    return dict(files)


def write_declared_template(output: Path, *, allow_repo_write: bool = False) -> bytes:
    path = Path(output)
    if _is_within(path, ROOT) and not allow_repo_write:
        raise SourceLockError(
            [{"path": "output", "code": "output_inside_repository", "message": "pass --allow-repo-lock for a reviewed in-repository template write"}],
            message="Refusing to write the Stage L-1 template inside the repository without an explicit review flag.",
        )
    payload = declared_lock_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def write_built_lock(
    template_lock: Mapping[str, Any],
    download_dir: Path,
    output: Path,
    *,
    allow_repo_write: bool = False,
) -> dict[str, Any]:
    path = Path(output)
    if _is_within(path, ROOT) and not allow_repo_write:
        raise SourceLockError(
            [{"path": "output", "code": "output_inside_repository", "message": "pass --allow-repo-lock for a reviewed in-repository lock write"}],
            message="Refusing to write a built Stage L-1 lock inside the repository without an explicit review flag.",
        )
    lock = build_lock(template_lock, download_dir, allow_repo_lock=allow_repo_write)
    payload = canonical_json_bytes(lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return lock


# ---------------------------------------------------------------------------
# CLI


def _emit(payload: Mapping[str, Any], out: TextIO | None = None) -> None:
    stream = out if out is not None else sys.stdout
    stream.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _error_payload(
    command: str,
    error: str,
    message: str,
    *,
    exit_code: int,
    diagnostics: Sequence[Mapping[str, str]] = (),
    **extra: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CLI_OUTPUT_SCHEMA,
        "command": command,
        "ok": False,
        "error": error,
        "message": message,
        "diagnostics": [dict(item) for item in diagnostics],
        "diagnostic_codes": sorted({item["code"] for item in diagnostics}),
        "network_used": False,
        "writes_data": False,
        "exit_code": exit_code,
    }
    payload.update(extra)
    return payload


def _source_lock_error_payload(command: str, error: SourceLockError) -> dict[str, Any]:
    error_name = "byte_or_digest_mismatch" if error.exit_code == EXIT_MISMATCH else "schema_or_refusal"
    return _error_payload(
        command,
        error_name,
        error.message,
        exit_code=error.exit_code,
        diagnostics=error.diagnostics,
    )


def run_check(
    *,
    offline: bool,
    fixture: bool,
    fixture_dir: Path | None,
    lock_path: Path | None,
    out: TextIO | None = None,
) -> int:
    """``--check``: deterministic offline validation; never reads the network."""

    if not offline:
        _emit(
            _error_payload(
                "check",
                "offline_required",
                "Checking is offline by design: pass --offline explicitly; L-1 never fetches implicitly.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if fixture and lock_path is not None:
        _emit(
            _error_payload(
                "check",
                "mode_conflict",
                "--fixture and --lock are mutually exclusive.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    try:
        if fixture:
            report = check_fixture(fixture_dir)
        elif lock_path is not None:
            report = check_lock_file(lock_path)
        else:
            report = check_declared()
    except SourceLockError as error:
        _emit(_source_lock_error_payload("check", error), out)
        return error.exit_code
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "check",
            "ok": True,
            "network_used": False,
            "writes_data": False,
            "report": report,
            "message": "Offline deterministic Stage L-1 source-lock check; no network was used and nothing was written.",
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def _probe_targets(
    lock: Mapping[str, Any],
    urls: Sequence[str],
    source_ids: Sequence[str],
) -> list[dict[str, str]]:
    if urls:
        return [{"label": "url", "url": url} for url in urls]
    wanted = set(source_ids or ())
    known = {source["source_id"] for source in lock["sources"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise SourceLockError(
            [{"path": "sources", "code": "invalid_value", "message": f"unknown source ids: {unknown}"}],
            message="The requested source id is not present in the lock.",
        )
    targets: list[dict[str, str]] = []
    for source in lock["sources"]:
        if source["availability"]["status"] == "synthetic":
            continue
        if not _is_absolute_url(source["url"], schemes=("http", "https")):
            continue
        if wanted and source["source_id"] not in wanted:
            continue
        if not wanted and source.get("optional"):
            continue
        targets.append({"label": source["source_id"], "url": source["url"]})
    return targets


def run_probe(
    lock_factory: Callable[[], Mapping[str, Any]],
    *,
    urls: Sequence[str],
    source_ids: Sequence[str],
    method: str,
    timeout: float,
    max_bytes: int,
    allow_network: bool,
    opener: Callable[[Any, float], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    out: TextIO | None = None,
) -> int:
    """``--probe``: bounded metadata-only probe; nothing is written."""

    if not allow_network:
        _emit(
            _error_payload(
                "probe",
                "network_opt_in_required",
                "Metadata probing requires the explicit --probe opt-in; no connection was attempted.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    try:
        lock = lock_factory()
        targets = _probe_targets(lock, urls, source_ids)
    except SourceLockError as error:
        _emit(_source_lock_error_payload("probe", error), out)
        return error.exit_code
    if not targets:
        _emit(
            _error_payload(
                "probe",
                "no_probe_targets",
                "No probe targets were selected (synthetic fixture URLs cannot be probed).",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    probes: list[dict[str, Any]] = []
    for target in targets:
        try:
            record = probe_metadata(
                target["url"],
                allow_network=True,
                method=method,
                timeout=timeout,
                max_bytes=max_bytes,
                opener=opener,
                clock=clock,
            )
        except ProbeRefused as error:
            _emit(
                _error_payload("probe", "probe_refused", str(error), exit_code=EXIT_REFUSED),
                out,
            )
            return EXIT_REFUSED
        except ProbeFailure as error:
            _emit(
                _error_payload("probe", "probe_failed", str(error), exit_code=EXIT_PROBE_FAILED),
                out,
            )
            return EXIT_PROBE_FAILED
        probes.append({"source_id": target["label"], **record})
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "probe",
            "ok": True,
            "network_used": True,
            "writes_data": False,
            "probe_count": len(probes),
            "probes": probes,
            "message": (
                "Metadata-only probe; response bodies are bounded and discarded and no file or data artifact "
                "is written. A probe never confirms content, a SHA-256, a license or a release."
            ),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def run_download(
    lock: Mapping[str, Any],
    *,
    output: Path | None,
    source_ids: Sequence[str],
    include_optional: bool,
    ack_local_only: bool,
    timeout: float,
    max_file_bytes: int,
    max_total_bytes: int,
    fetcher: Callable[[str, Path, float, int], Mapping[str, Any]] | None = None,
    clock: Callable[[], datetime] | None = None,
    out: TextIO | None = None,
) -> int:
    """``--download``: explicit opt-in, local directory outside the repository."""

    if not ack_local_only:
        _emit(
            _error_payload(
                "download",
                "local_only_ack_required",
                "Downloading full sources requires --ack-local-only: the bytes are local-only and may never be committed.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if output is None:
        _emit(
            _error_payload(
                "download",
                "output_required",
                "Downloading requires --output DIR pointing outside this repository.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    try:
        receipt = download_sources(
            lock,
            output,
            source_ids=source_ids,
            include_optional=include_optional,
            fetcher=fetcher,
            timeout=timeout,
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
            clock=clock,
        )
    except SourceLockError as error:
        _emit(_source_lock_error_payload("download", error), out)
        return error.exit_code
    except DownloadFailure as error:
        _emit(
            _error_payload(
                "download",
                "download_failed",
                str(error),
                exit_code=EXIT_DOWNLOAD_FAILED,
            ),
            out,
        )
        return EXIT_DOWNLOAD_FAILED
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "download",
            "ok": True,
            "network_used": True,
            "writes_data": True,
            "local_only": True,
            "output_dir_is_repository": False,
            "receipt": receipt,
            "message": (
                "Local-only source bytes were written outside the repository with a digest receipt; "
                "pinned bytes/SHA-256 were verified before any file was kept."
            ),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def run_build_lock(
    *,
    template_path: Path,
    download_dir: Path,
    output: Path,
    allow_repo_lock: bool,
    out: TextIO | None = None,
) -> int:
    """``--build-lock``: re-pin downloaded bytes into a lock, fully offline."""

    try:
        lock = check_lock_file(template_path)
        del lock
        template = json.loads(Path(template_path).read_text(encoding="utf-8"))
        built = write_built_lock(
            template, download_dir, output, allow_repo_write=allow_repo_lock
        )
    except SourceLockError as error:
        _emit(_source_lock_error_payload("build-lock", error), out)
        return error.exit_code
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        _emit(
            _error_payload(
                "build-lock",
                "invalid_template",
                f"The template lock cannot be read ({type(error).__name__}).",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    report = build_check_report(built, mode="lock")
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "build-lock",
            "ok": True,
            "network_used": False,
            "writes_data": True,
            "report": report,
            "message": (
                "Locally downloaded bytes were re-pinned into a lock with no network access; a reviewed "
                "lock update still has to be committed explicitly."
            ),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def run_write_fixture(
    target: Path,
    *,
    force: bool,
    out: TextIO | None = None,
) -> int:
    try:
        files = write_synthetic_fixture(target, force=force)
        report = check_fixture(target)
    except SourceLockError as error:
        _emit(_source_lock_error_payload("write-fixture", error), out)
        return error.exit_code
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "write-fixture",
            "ok": True,
            "network_used": False,
            "writes_data": True,
            "fixture_dir": Path(target).name,
            "files": sorted(files),
            "digests": {name: sha256_bytes(raw) for name, raw in sorted(files.items())},
            "report": report,
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def run_write_template(
    output: Path,
    *,
    allow_repo_lock: bool,
    out: TextIO | None = None,
) -> int:
    try:
        payload = write_declared_template(output, allow_repo_write=allow_repo_lock)
    except SourceLockError as error:
        _emit(_source_lock_error_payload("write-template", error), out)
        return error.exit_code
    _emit(
        {
            "schema": CLI_OUTPUT_SCHEMA,
            "command": "write-template",
            "ok": True,
            "network_used": False,
            "writes_data": True,
            "template_sha256": sha256_bytes(payload),
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def _load_lock_for_mode(fixture: bool, fixture_dir: Path | None, lock_path: Path | None) -> Mapping[str, Any]:
    if fixture:
        lock, _manifest = load_fixture_lock(Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR)
        return lock
    if lock_path is not None:
        payload = json.loads(Path(lock_path).read_text(encoding="utf-8"))
        return validate_source_lock(payload)
    return validate_source_lock(declared_source_lock(), lock_kind="declared_template")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage_l_sources.py",
        description=(
            "Stage L-1 source lock and controlled acquisition: deterministic offline checks, explicitly "
            "opted-in metadata probes, local-only downloads outside the repository and offline lock builds. "
            "No network is used by default."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes: 0 ok, 1 byte/digest mismatch, 2 schema/tamper/usage/policy refusal, "
            "3 probe transport/size failure, 4 download transport failure."
        ),
    )
    parser.add_argument("--check", action="store_true", help="validate a lock offline (default mode)")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="required by --check: assert that no network is used",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="use the committed synthetic fixture (tests/fixtures/stage_l_sources)",
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="explicit fixture directory (default: tests/fixtures/stage_l_sources)",
    )
    parser.add_argument("--lock", type=Path, default=None, help="validate an explicit local lock file")

    parser.add_argument(
        "--probe",
        action="store_true",
        help="explicitly opt in to a bounded metadata HEAD/GET probe (never writes data)",
    )
    parser.add_argument("--url", action="append", default=[], help="metadata URL to probe (repeatable)")
    parser.add_argument("--source", action="append", default=[], help="source_id to probe/download (repeatable)")
    parser.add_argument("--method", choices=["HEAD", "GET"], default="HEAD", help="probe method")
    parser.add_argument("--timeout", type=float, default=DEFAULT_PROBE_TIMEOUT, help="probe/download timeout seconds")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_PROBE_MAX_BYTES,
        help="probe read cap in bytes (bodies are discarded)",
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="explicitly opt in to downloading full sources to a local directory outside the repository",
    )
    parser.add_argument("--output", type=Path, default=None, help="local directory / output path")
    parser.add_argument(
        "--ack-local-only",
        action="store_true",
        help="acknowledge that downloaded full sources are local-only and may never be committed",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="also download optional large sources (SBML/BioPAX/GO-Slim)",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help="per-file download byte cap",
    )
    parser.add_argument(
        "--max-total-bytes",
        type=int,
        default=DEFAULT_MAX_TOTAL_BYTES,
        help="total download byte cap",
    )

    parser.add_argument(
        "--build-lock",
        action="store_true",
        help="re-pin a local download directory into a lock with no network access",
    )
    parser.add_argument("--template", type=Path, default=None, help="template lock for --build-lock")
    parser.add_argument("--download-dir", type=Path, default=None, help="local download directory for --build-lock")
    parser.add_argument(
        "--allow-repo-lock",
        action="store_true",
        help="allow writing a lock/template inside the repository after explicit review",
    )

    parser.add_argument(
        "--write-fixture",
        type=Path,
        default=None,
        help="maintainer: regenerate the committed synthetic fixture directory",
    )
    parser.add_argument(
        "--write-template",
        type=Path,
        default=None,
        help="write the declared lock template JSON for review",
    )
    parser.add_argument("--force", action="store_true", help="allow overwriting a non-empty fixture")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected_modes = sum(
        bool(flag)
        for flag in (
            args.check,
            args.probe,
            args.download,
            args.build_lock,
            args.write_fixture is not None,
            args.write_template is not None,
        )
    )
    if selected_modes != 1:
        _emit(
            _error_payload(
                "cli",
                "mode_required",
                "Choose exactly one of --check, --probe, --download, --build-lock, --write-fixture or --write-template.",
                exit_code=EXIT_REFUSED,
            )
        )
        return EXIT_REFUSED

    if args.check:
        if args.probe or args.download or args.build_lock:
            _emit(
                _error_payload(
                    "check",
                    "mode_conflict",
                    "--check may not be combined with network or build modes.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        return run_check(
            offline=args.offline,
            fixture=args.fixture,
            fixture_dir=args.fixture_dir,
            lock_path=args.lock,
        )

    if args.write_fixture is not None:
        return run_write_fixture(args.write_fixture, force=args.force)

    if args.write_template is not None:
        return run_write_template(args.write_template, allow_repo_lock=args.allow_repo_lock)

    if args.probe:
        if args.offline:
            _emit(
                _error_payload(
                    "probe",
                    "mode_conflict",
                    "--probe is a network mode; it cannot be combined with --offline.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        return run_probe(
            lambda: _load_lock_for_mode(args.fixture, args.fixture_dir, args.lock),
            urls=args.url,
            source_ids=args.source,
            method=args.method,
            timeout=args.timeout,
            max_bytes=args.max_bytes,
            allow_network=True,
        )

    if args.build_lock:
        if args.template is None or args.download_dir is None or args.output is None:
            _emit(
                _error_payload(
                    "build-lock",
                    "missing_argument",
                    "--build-lock requires --template, --download-dir and --output.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        return run_build_lock(
            template_path=args.template,
            download_dir=args.download_dir,
            output=args.output,
            allow_repo_lock=args.allow_repo_lock,
        )

    if args.download:
        if args.offline:
            _emit(
                _error_payload(
                    "download",
                    "mode_conflict",
                    "--download is a network mode; it cannot be combined with --offline.",
                    exit_code=EXIT_REFUSED,
                )
            )
            return EXIT_REFUSED
        if not args.ack_local_only:
            return run_download(
                {},
                output=args.output,
                source_ids=args.source,
                include_optional=args.include_optional,
                ack_local_only=False,
                timeout=args.timeout,
                max_file_bytes=args.max_file_bytes,
                max_total_bytes=args.max_total_bytes,
            )
        try:
            lock = _load_lock_for_mode(args.fixture, args.fixture_dir, args.lock)
        except SourceLockError as error:
            _emit(_source_lock_error_payload("download", error))
            return error.exit_code
        return run_download(
            lock,
            output=args.output,
            source_ids=args.source,
            include_optional=args.include_optional,
            ack_local_only=True,
            timeout=args.timeout,
            max_file_bytes=args.max_file_bytes,
            max_total_bytes=args.max_total_bytes,
        )

    raise AssertionError("unreachable mode")  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())

