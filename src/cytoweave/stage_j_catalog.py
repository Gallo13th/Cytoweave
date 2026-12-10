"""Stage J-1 real-data source catalog review and controlled acquisition contracts.

Design authority: ``docs/design/stage-j-real-data-recovery.md`` §1 (public
sources and traceability), §2.1 (files and adapter interfaces) and §4/§6 (G4,
preregistration and the J-1 acceptance row).  Supporting rules come from
``docs/data-sources.md`` (fixture, license and redistribution rules) and the
canonical G4 check vocabulary of :mod:`cytoweave.stage_i_admission`.

This module is a **desk-review and declaration contract**, not a G4 gate.  For
one priority dataset and the reviewed alternatives it records what was really
inspected -- metadata endpoints, file listings, HEAD responses and literature
methods -- what is still missing, and the eight ordered G4 blocker identifiers
that keep real-data binding, fitting and identification closed.  It never:

* evaluates a G4 check or constructs a ``G4AdmissionReport``;
* fabricates a G4 decision, G4 count, evidence digest or calibration anchor;
* reads, downloads, hashes or stores raw or processed data bytes;
* opens ``real_data_binding_ready`` / ``fit_ready`` / ``identify_ready``.

The review schema is ``cytoweave.stage_j.catalog_review/v1``.  A schema-valid
review always carries ``g4_evaluated=False``, ``g4_report_digest=None``, a
``NO_GO`` decision and exactly the eight canonical G4 blocker IDs in order.  A
``GO`` decision cannot be expressed by this schema: a GO requires a separately
produced, byte-pinned ``G4AdmissionReport`` from
:mod:`cytoweave.stage_i_admission`.

A metadata-only fixture (``tests/fixtures/stage_j_catalog``) is a flat directory
of self-authored JSON/Markdown projections with a SHA-256 manifest.  The loader
rejects undeclared files, nested directories, non-JSON/Markdown suffixes,
oversize fixtures, tampered bytes and any attempt to smuggle a G4 report or
evidence digest into the desk review.

The controlled acquisition CLI (:mod:`tools.data.stage_j_acquire`) reuses these
contracts: ``report --offline`` renders the desk review without network access,
``probe`` may query metadata only behind an explicit opt-in with timeouts and
size caps and never writes data, and ``import-local`` only validates a
user-authorized local directory against a strict lock file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import partial
import hashlib
import json
import numbers
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .errors import contract_fail
from .specs import FrozenSpec, stable_digest
from .stage_i_admission import CHECK_IDS as _G4_CHECK_IDS


# ---------------------------------------------------------------------------
# Schema identity and fixed vocabulary

#: Strict desk-review schema tag.
CATALOG_REVIEW_SCHEMA = "cytoweave.stage_j.catalog_review/v1"

#: Desk-review contract version.
CATALOG_REVIEW_VERSION = "1.0.0"

#: Flat metadata-only fixture manifest schema tag.
CATALOG_FIXTURE_SCHEMA = "cytoweave.stage_j.catalog_fixture/v1"

#: Rendered desk-review report schema tag.
DESK_REPORT_SCHEMA = "cytoweave.stage_j.catalog_review_report/v1"

#: Strict local-import lock schema tag (design §2.1 ``source.lock.json``).
LOCAL_IMPORT_LOCK_SCHEMA = "cytoweave.stage_j.local_import_lock/v1"

#: Machine-readable local-import validation report schema tag.
LOCAL_IMPORT_REPORT_SCHEMA = "cytoweave.stage_j.local_import_report/v1"

#: Decisions.  A J-1 desk review can only be ``NO_GO``; ``GO`` exists as a
#: constant so the refusal message and the CLI stop condition can name it.
DECISION_NO_GO = "NO_GO"
DECISION_GO = "GO"
DESK_DECISIONS = frozenset({DECISION_NO_GO})

#: Canonical G4 blocker order, owned by ``stage_i_admission.CHECK_IDS``.  J-1
#: reuses the gate's vocabulary instead of re-declaring a second order.
G4_BLOCKER_IDS: tuple[str, ...] = tuple(_G4_CHECK_IDS)
if G4_BLOCKER_IDS != (
    "BYTES_LICENSE",
    "CONTEXT_NO_STITCH",
    "TIME",
    "INTERVENTION",
    "REPLICATES",
    "CALIBRATION",
    "PREREGISTER",
    "EVIDENCE",
):  # pragma: no cover - import-time drift guard
    raise RuntimeError(
        "Stage J-1 G4 blocker order drifted from stage_i_admission.CHECK_IDS"
    )

#: Desk-review evidence states.  These are deliberately *not* the G4
#: ``TestStatus`` vocabulary: no G4 check was executed, so a desk review must
#: never look like a PASS/FAIL/NOT_TESTABLE gate result.
DESK_STATUS_UNVERIFIED = "UNVERIFIED"
DESK_STATUS_MISSING = "MISSING"
DESK_STATUS_INADEQUATE = "INADEQUATE"
DESK_STATUSES = frozenset(
    {DESK_STATUS_UNVERIFIED, DESK_STATUS_MISSING, DESK_STATUS_INADEQUATE}
)

#: Metadata availability states of a reviewed archive source.
SOURCE_STATUSES = frozenset(
    {
        "reachable",
        "listed",
        "unreachable",
        "not_found",
        "not_attempted",
        "synthetic",
    }
)

#: Providers reviewed by the Stage J scenario.
PROVIDERS = frozenset(
    {"PRIDE", "MassIVE", "GEO", "Metabolomics Workbench", "BioStudies", "SYNTHETIC"}
)

#: How a metadata probe was performed.  ``NONE`` marks a declared but
#: un-probed item, never a successful reachability claim.
PROBE_METHODS = frozenset({"HEAD", "GET", "API_JSON", "DIRECTORY_LISTING", "NONE"})

#: Effective license-term states (never upgraded to evidence by the desk review).
TERMS_STATUSES = frozenset({"effective", "pending", "unknown"})

#: Redistribution decisions for archive bytes and derived tables.
REDISTRIBUTION_STATES = frozenset({"allowed", "not_allowed", "unknown"})

#: Roles of files *declared* in the remote archive (metadata, not fixture bytes).
FILE_ROLES = frozenset(
    {
        "raw_spectra",
        "search_result",
        "processed_table",
        "generated_result",
        "supplementary_archive",
        "metadata_record",
        "documentation",
    }
)

#: Roles of a file inside the committed catalog fixture.
FIXTURE_FILE_ROLES = frozenset(
    {"primary_review", "synthetic_review", "documentation"}
)

#: A metadata-only fixture may only contain JSON and Markdown projections.
FIXTURE_SUFFIXES = frozenset({".json", ".md"})

#: Hard cap on the declared fixture payload: this is metadata, not data.
MAX_FIXTURE_BYTES = 256 * 1024

#: Roles of a verified local-import file.
LOCAL_IMPORT_FILE_ROLES = frozenset({"data", "metadata", "conversion_output"})

#: Gates that stay closed until a separate ``G4AdmissionReport`` is ``GO``.
DISABLED_GATES: tuple[str, ...] = (
    "real_data_binding_ready",
    "fit_ready",
    "identify_ready",
    "mechanism_claim_ready",
)

#: The current priority candidate of the Stage J desk review (design §0/§1).
CURRENT_PRIORITY_ACCESSION = "PXD003660"

#: Field names that would turn the desk review into a fabricated G4 report or
#: evidence ledger.  They are rejected explicitly, with a dedicated remedy.
FORBIDDEN_G4_KEYS = frozenset(
    {
        "admission_report",
        "g4_admission_report",
        "g4_check_statuses",
        "g4_checks",
        "g4_counts",
        "g4_report",
        "g4_report_digest",  # except the review's required ``null`` field
        "evidence_digest",
        "evidence_digests",
        "report_digest",
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DOI = re.compile(r"10\.\d{4,9}/[^\s]+")
_SOURCE_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_ACCESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,63}")
_REVIEW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{2,127}")

#: Local absolute-path markers that must never appear in a reportable field.
_LOCAL_PATH_MARKERS = ("/Users/", "/home/", "/private/", "file://", "C:\\", "D:\\")

_fail = partial(contract_fail, stage="schema", object_ref=("stage_j_catalog",))


# ---------------------------------------------------------------------------
# Strict-schema helpers


def _wrong(code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    _fail(code, path, expected, actual, remedy=remedy)


def _text(value: Any, path: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str):
        _wrong("E-SCHEMA-001", path, "a UTF-8 string", type(value).__name__)
    if "\x00" in value:
        _wrong("E-SCHEMA-001", path, "a string without NUL bytes", "a NUL byte")
    if nonempty and not value.strip():
        _wrong("E-SCHEMA-001", path, "a non-empty string", value)
    for marker in _LOCAL_PATH_MARKERS:
        if marker in value:
            _wrong(
                "E-REF-001", path,
                f"location-independent text without the local marker {marker!r}", value,
                remedy=(
                    "Catalog reviews and reports carry relative paths, archive URLs and "
                    "content digests only; a local absolute path must never appear."
                ),
            )
    return value


def _text_or_none(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _pattern(value: Any, path: str, regex: re.Pattern[str], description: str) -> str:
    text = _text(value, path, nonempty=True)
    if regex.fullmatch(text) is None:
        _wrong("E-SCHEMA-001", path, description, text)
    return text


def _iso_date(value: Any, path: str) -> str:
    text = _text(value, path, nonempty=True)
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        _wrong("E-SCHEMA-001", path, "an ISO-8601 calendar date (YYYY-MM-DD)", text)
    if str(parsed) != text:
        _wrong("E-SCHEMA-001", path, "a canonical ISO-8601 date (YYYY-MM-DD)", text)
    return text


def _iso_datetime(value: Any, path: str) -> str:
    text = _text(value, path, nonempty=True)
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        _wrong("E-SCHEMA-001", path, "an ISO-8601 timestamp with a timezone", text)
    if parsed.tzinfo is None:
        _wrong("E-SCHEMA-001", path, "an ISO-8601 timestamp with an explicit timezone", text)
    return text


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        _wrong(
            "E-SCHEMA-001", path, "a lowercase hexadecimal SHA-256 digest", value,
            remedy="Digests bind exact bytes; symbolic or truncated digests are rejected.",
        )
    return value


def _https_url(value: Any, path: str) -> str:
    # ``urllib.parse`` is imported lazily so the catalog module stays free of
    # module-level networking imports (the offline report path never needs one).
    from urllib.parse import urlsplit

    text = _text(value, path, nonempty=True)
    parts = urlsplit(text)
    if parts.scheme != "https" or not parts.netloc:
        _wrong("E-SCHEMA-001", path, "an absolute https URL", text)
    if parts.username is not None or parts.password is not None:
        _wrong("E-SCHEMA-001", path, "an https URL without credentials", text)
    return text


def _https_url_or_none(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _https_url(value, path)


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _wrong("E-SCHEMA-001", path, "an integer", value)
    integer = int(value)
    if integer < minimum:
        _wrong("E-SCHEMA-001", path, f"an integer >= {minimum}", integer)
    return integer


def _integer_or_none(value: Any, path: str, *, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return _integer(value, path, minimum=minimum)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _wrong("E-SCHEMA-001", path, "a boolean", value)
    return value


def _enum(value: Any, path: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        _wrong("E-SCHEMA-001", path, f"one of {sorted(allowed)}", value)
    return value


def _flat_file_name(value: Any, path: str) -> str:
    text = _text(value, path, nonempty=True)
    if "/" in text or "\\" in text or text in (".", ".."):
        _wrong(
            "E-SCHEMA-001", path, "a flat file name without path separators", text,
            remedy="Relative fixture and archive member paths are rejected here; only a bare name is declared.",
        )
    return text


def _text_tuple(value: Any, path: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, "an ordered list of strings", type(value).__name__)
    return tuple(_text(item, f"{path}/{index}", nonempty=True) for index, item in enumerate(value))


def _object_tuple(value: Any, path: str, expected: type) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, f"an ordered list of {expected.__name__}", type(value).__name__)
    items = tuple(value)
    for index, item in enumerate(items):
        if not isinstance(item, expected):
            _wrong(
                "E-SCHEMA-001", f"{path}/{index}",
                f"a {expected.__name__}", type(item).__name__,
            )
    return items


# -- payload (JSON) helpers -------------------------------------------------


def _mapping(value: Any, path: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _wrong("E-SCHEMA-001", path, "a JSON object", type(value).__name__)
    extra = sorted(set(value) - keys)
    missing = sorted(keys - set(value))
    forbidden = sorted(set(extra) & FORBIDDEN_G4_KEYS)
    if forbidden:
        _wrong(
            "E-REF-001", path,
            "a desk review without G4-report or evidence-digest fields", forbidden,
            remedy=(
                "J-1 desk reviews never carry a G4AdmissionReport, G4 check status "
                "array, G4 count or evidence digest. A GO requires a byte-pinned "
                "G4AdmissionReport produced by cytoweave.stage_i_admission."
            ),
        )
    if extra:
        _wrong(
            "E-SCHEMA-001", path, f"only declared keys {sorted(keys)}", extra,
            remedy="Unknown catalog fields are rejected instead of silently ignored.",
        )
    if missing:
        _wrong(
            "E-SCHEMA-001", path, f"all declared keys {sorted(keys)}", missing,
            remedy="A declared key may be null when the item is absent, but must be present.",
        )
    if not all(isinstance(key, str) for key in value):
        _wrong("E-SCHEMA-001", path, "string JSON object keys", sorted(map(repr, value)))
    return value


def _sequence(value: Any, path: str, description: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _wrong("E-SCHEMA-001", path, f"an ordered list of {description}", type(value).__name__)
    return tuple(value)


# ---------------------------------------------------------------------------
# Frozen desk-review objects


@dataclass(frozen=True)
class ProbeRecord(FrozenSpec):
    """One re-verifiable metadata probe of an archive endpoint.

    ``reachable`` records a *successful* response (2xx/3xx) at ``probe_at``.
    A failed or unconfirmed attempt is declared with ``reachable=False`` and an
    explanatory ``note``; it is never upgraded to evidence by the desk review.
    No response body is retained anywhere in this object.
    """

    method: str
    url: str
    probe_at: str
    http_status: int | None
    reachable: bool
    content_length_bytes: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", _enum(self.method, "/method", PROBE_METHODS))
        object.__setattr__(self, "url", _https_url(self.url, "/url"))
        object.__setattr__(self, "probe_at", _iso_datetime(self.probe_at, "/probe_at"))
        status = _integer_or_none(self.http_status, "/http_status", minimum=100)
        if status is not None and status > 599:
            _wrong("E-SCHEMA-001", "/http_status", "an integer HTTP status in 100..599", status)
        object.__setattr__(self, "http_status", status)
        object.__setattr__(self, "reachable", _boolean(self.reachable, "/reachable"))
        object.__setattr__(
            self,
            "content_length_bytes",
            _integer_or_none(self.content_length_bytes, "/content_length_bytes", minimum=0),
        )
        object.__setattr__(self, "note", _text(self.note, "/note", nonempty=True))
        if self.reachable:
            if status is None or not 200 <= status < 400:
                _wrong(
                    "E-REF-001", "/reachable",
                    "reachable=False unless the probe returned a 2xx/3xx status",
                    [status, self.reachable],
                    remedy="A failed or unconfirmed probe is never declared reachable.",
                )
        elif status is not None and 200 <= status < 400:
            _wrong(
                "E-SCHEMA-001", "/reachable",
                "reachable=True for a successful status", status,
                remedy="A successful metadata response must be declared reachable.",
            )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "url": self.url,
            "probe_at": self.probe_at,
            "http_status": self.http_status,
            "reachable": self.reachable,
            "content_length_bytes": self.content_length_bytes,
            "note": self.note,
            "probe_digest": self.digest,
        }


@dataclass(frozen=True)
class DeclaredFile(FrozenSpec):
    """One archive member declared by name and nominal size (metadata only)."""

    name: str
    bytes: int
    role: str
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _flat_file_name(self.name, "/name"))
        object.__setattr__(self, "bytes", _integer(self.bytes, "/bytes", minimum=0))
        object.__setattr__(self, "role", _enum(self.role, "/role", FILE_ROLES))
        object.__setattr__(self, "note", _text(self.note, "/note", nonempty=True))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bytes": self.bytes,
            "role": self.role,
            "note": self.note,
        }


@dataclass(frozen=True)
class CatalogTerms(FrozenSpec):
    """Archive access terms, publication license and redistribution decision."""

    license_name: str
    license_uri: str | None
    terms_status: str
    redistribution: str
    notes: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "license_name", _text(self.license_name, "/license_name", nonempty=True)
        )
        object.__setattr__(
            self, "license_uri", _https_url_or_none(self.license_uri, "/license_uri")
        )
        object.__setattr__(
            self, "terms_status", _enum(self.terms_status, "/terms_status", TERMS_STATUSES)
        )
        object.__setattr__(
            self,
            "redistribution",
            _enum(self.redistribution, "/redistribution", REDISTRIBUTION_STATES),
        )
        object.__setattr__(self, "notes", _text(self.notes, "/notes", nonempty=True))
        if self.redistribution == "allowed":
            if self.terms_status != "effective" or self.license_uri is None:
                _wrong(
                    "E-REF-001", "/redistribution",
                    "redistribution=allowed only with effective terms and a license URI",
                    [self.terms_status, self.license_uri],
                    remedy=(
                        "Redistribution of fixture bytes requires an effective, URI-bound "
                        "license; otherwise keep the item local_only or unknown."
                    ),
                )
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "license_name": self.license_name,
            "license_uri": self.license_uri,
            "terms_status": self.terms_status,
            "redistribution": self.redistribution,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CatalogSource(FrozenSpec):
    """One reviewed public source: identity, probes, declared bytes and terms."""

    source_id: str
    provider: str
    accession: str
    data_doi: str | None
    paper_doi: str | None
    version: str
    retrieved_at: str
    source_url: str
    status: str
    probes: tuple[ProbeRecord, ...]
    declared_bytes: tuple[DeclaredFile, ...]
    terms: CatalogTerms
    reviewer: str
    notes: str
    synthetic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_id", _pattern(self.source_id, "/source_id", _SOURCE_ID, "a lowercase source ID")
        )
        object.__setattr__(self, "provider", _enum(self.provider, "/provider", PROVIDERS))
        object.__setattr__(
            self, "accession", _pattern(self.accession, "/accession", _ACCESSION, "an archive accession")
        )
        if self.data_doi is not None:
            object.__setattr__(
                self, "data_doi", _pattern(self.data_doi, "/data_doi", _DOI, "a DOI")
            )
        if self.paper_doi is not None:
            object.__setattr__(
                self, "paper_doi", _pattern(self.paper_doi, "/paper_doi", _DOI, "a DOI")
            )
        object.__setattr__(self, "version", _text(self.version, "/version", nonempty=True))
        object.__setattr__(self, "retrieved_at", _iso_date(self.retrieved_at, "/retrieved_at"))
        object.__setattr__(self, "source_url", _https_url(self.source_url, "/source_url"))
        object.__setattr__(self, "status", _enum(self.status, "/status", SOURCE_STATUSES))
        probes = _object_tuple(self.probes, "/probes", ProbeRecord)
        declared = _object_tuple(self.declared_bytes, "/declared_bytes", DeclaredFile)
        object.__setattr__(self, "probes", probes)
        object.__setattr__(self, "declared_bytes", declared)
        if not isinstance(self.terms, CatalogTerms):
            _wrong("E-SCHEMA-001", "/terms", "a CatalogTerms object", type(self.terms).__name__)
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer", nonempty=True))
        object.__setattr__(self, "notes", _text(self.notes, "/notes", nonempty=True))
        object.__setattr__(self, "synthetic", _boolean(self.synthetic, "/synthetic"))
        if self.synthetic:
            if self.provider != "SYNTHETIC":
                _wrong("E-SCHEMA-001", "/provider", "SYNTHETIC for a synthetic source", self.provider)
            if self.status != "synthetic":
                _wrong("E-SCHEMA-001", "/status", "synthetic for a synthetic source", self.status)
            if self.data_doi is not None or self.paper_doi is not None:
                _wrong(
                    "E-SCHEMA-001", "/data_doi",
                    "no DOI on a synthetic source", [self.data_doi, self.paper_doi],
                )
            if probes:
                _wrong(
                    "E-SCHEMA-001", "/probes",
                    "no network probe on a self-authored synthetic source", len(probes),
                )
            if self.terms.redistribution != "allowed":
                _wrong(
                    "E-SCHEMA-001", "/terms/redistribution",
                    "allowed for a self-authored CC0 fixture", self.terms.redistribution,
                )
        else:
            if self.provider == "SYNTHETIC":
                _wrong("E-SCHEMA-001", "/provider", "a real archive provider", self.provider)
            if self.status == "synthetic":
                _wrong("E-SCHEMA-001", "/status", "a real availability status", self.status)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def declared_total_bytes(self) -> int:
        return sum(item.bytes for item in self.declared_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "provider": self.provider,
            "accession": self.accession,
            "data_doi": self.data_doi,
            "paper_doi": self.paper_doi,
            "version": self.version,
            "retrieved_at": self.retrieved_at,
            "source_url": self.source_url,
            "status": self.status,
            "probes": [item.to_dict() for item in self.probes],
            "declared_bytes": [item.to_dict() for item in self.declared_bytes],
            "terms": self.terms.to_dict(),
            "reviewer": self.reviewer,
            "notes": self.notes,
            "synthetic": self.synthetic,
            "source_digest": self.digest,
        }


@dataclass(frozen=True)
class DeskRequest(FrozenSpec):
    """The real-data request the desk review is scoped to."""

    request_id: str
    scenario: str
    taxon_id: int
    cell_context: str
    question: str
    intended_claims: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "request_id", _pattern(self.request_id, "/request_id", _REVIEW_ID, "a request ID")
        )
        object.__setattr__(self, "scenario", _text(self.scenario, "/scenario", nonempty=True))
        object.__setattr__(self, "taxon_id", _integer(self.taxon_id, "/taxon_id", minimum=1))
        object.__setattr__(
            self, "cell_context", _text(self.cell_context, "/cell_context", nonempty=True)
        )
        object.__setattr__(self, "question", _text(self.question, "/question", nonempty=True))
        claims = _text_tuple(self.intended_claims, "/intended_claims")
        if not claims:
            _wrong("E-SCHEMA-001", "/intended_claims", "at least one intended claim", 0)
        object.__setattr__(self, "intended_claims", claims)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "scenario": self.scenario,
            "taxon_id": self.taxon_id,
            "cell_context": self.cell_context,
            "question": self.question,
            "intended_claims": list(self.intended_claims),
        }


@dataclass(frozen=True)
class DeskBlocker(FrozenSpec):
    """One ordered G4 blocker from the desk review (never a G4 check result)."""

    check_id: str
    status: str
    blocker: str
    remedy: str
    source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.check_id not in G4_BLOCKER_IDS:
            _wrong(
                "E-SCHEMA-001", "/check_id",
                f"one of the canonical G4 blocker IDs {list(G4_BLOCKER_IDS)}", self.check_id,
            )
        object.__setattr__(self, "status", _enum(self.status, "/status", DESK_STATUSES))
        object.__setattr__(self, "blocker", _text(self.blocker, "/blocker", nonempty=True))
        object.__setattr__(self, "remedy", _text(self.remedy, "/remedy", nonempty=True))
        source_ids = _text_tuple(self.source_ids, "/source_ids")
        for index, source_id in enumerate(source_ids):
            _pattern(source_id, f"/source_ids/{index}", _SOURCE_ID, "a lowercase source ID")
        object.__setattr__(self, "source_ids", source_ids)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "blocker": self.blocker,
            "remedy": self.remedy,
            "source_ids": list(self.source_ids),
        }


@dataclass(frozen=True)
class CatalogReview(FrozenSpec):
    """Frozen metadata-only desk review of one priority dataset.

    The schema cannot express a G4 decision: ``g4_evaluated`` is always
    ``False``, ``g4_report_digest`` is always ``None`` and ``decision`` is
    always ``NO_GO``.  The eight blockers are the only machine-readable gate
    state produced here.
    """

    schema: str
    review_id: str
    review_version: str
    reviewer: str
    reviewed_at: str
    catalog_date: str
    priority_accession: str
    request: DeskRequest
    sources: tuple[CatalogSource, ...]
    blockers: tuple[DeskBlocker, ...]
    decision: str
    g4_evaluated: bool
    g4_report_digest: str | None
    notes: tuple[str, ...]
    synthetic: bool = False

    def __post_init__(self) -> None:
        if self.schema != CATALOG_REVIEW_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CATALOG_REVIEW_SCHEMA, self.schema)
        object.__setattr__(
            self, "review_id", _pattern(self.review_id, "/review_id", _REVIEW_ID, "a review ID")
        )
        object.__setattr__(
            self, "review_version", _text(self.review_version, "/review_version", nonempty=True)
        )
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer", nonempty=True))
        reviewed_at = _iso_date(self.reviewed_at, "/reviewed_at")
        catalog_date = _iso_date(self.catalog_date, "/catalog_date")
        object.__setattr__(self, "reviewed_at", reviewed_at)
        object.__setattr__(self, "catalog_date", catalog_date)
        if date.fromisoformat(catalog_date) > date.fromisoformat(reviewed_at):
            _wrong(
                "E-SCHEMA-001", "/catalog_date",
                "a catalog date no later than the review date", catalog_date,
            )
        object.__setattr__(
            self,
            "priority_accession",
            _pattern(self.priority_accession, "/priority_accession", _ACCESSION, "an archive accession"),
        )
        if not isinstance(self.request, DeskRequest):
            _wrong("E-SCHEMA-001", "/request", "a DeskRequest object", type(self.request).__name__)
        sources = _object_tuple(self.sources, "/sources", CatalogSource)
        if not sources:
            _wrong("E-SCHEMA-001", "/sources", "at least one reviewed source", 0)
        ids = tuple(item.source_id for item in sources)
        if len(set(ids)) != len(ids):
            _wrong("E-SCHEMA-001", "/sources", "unique source IDs", sorted(ids))
        pairs = tuple((item.provider, item.accession) for item in sources)
        if len(set(pairs)) != len(pairs):
            _wrong("E-SCHEMA-001", "/sources", "unique provider/accession pairs", sorted(pairs))
        object.__setattr__(self, "sources", sources)
        blockers = _object_tuple(self.blockers, "/blockers", DeskBlocker)
        if tuple(item.check_id for item in blockers) != G4_BLOCKER_IDS:
            _wrong(
                "E-SCHEMA-001", "/blockers",
                f"exactly the canonical G4 blocker IDs in order {list(G4_BLOCKER_IDS)}",
                [item.check_id for item in blockers],
            )
        source_ids = set(ids)
        for index, blocker in enumerate(blockers):
            unknown = sorted(set(blocker.source_ids) - source_ids)
            if unknown:
                _wrong(
                    "E-REF-001", f"/blockers/{index}/source_ids",
                    f"declared source IDs {sorted(source_ids)}", unknown,
                    remedy="A blocker may only reference sources reviewed by this review.",
                )
        object.__setattr__(self, "blockers", blockers)
        object.__setattr__(
            self, "decision", _enum(self.decision, "/decision", DESK_DECISIONS)
        )
        object.__setattr__(self, "g4_evaluated", _boolean(self.g4_evaluated, "/g4_evaluated"))
        if self.g4_evaluated:
            _wrong(
                "E-REF-001", "/g4_evaluated",
                "False: the catalog review schema never evaluates G4", True,
                remedy=(
                    "A G4 evaluation requires a byte-pinned admission manifest and "
                    "G4AdmissionReport from cytoweave.stage_i_admission; a desk review "
                    "must not claim that a G4 gate ran."
                ),
            )
        if self.g4_report_digest is not None:
            _wrong(
                "E-REF-001", "/g4_report_digest",
                "null: a desk review never fabricates a G4 report digest", self.g4_report_digest,
                remedy="Only a real G4AdmissionReport carries a digest; produce it with stage_i_admission.",
            )
        notes = _text_tuple(self.notes, "/notes")
        if not notes:
            _wrong("E-SCHEMA-001", "/notes", "at least one provenance note", 0)
        object.__setattr__(self, "notes", notes)
        object.__setattr__(self, "synthetic", _boolean(self.synthetic, "/synthetic"))
        priority = tuple(item for item in sources if item.accession == self.priority_accession)
        if len(priority) != 1:
            _wrong(
                "E-REF-001", "/priority_accession",
                "exactly one reviewed source with the priority accession", self.priority_accession,
                remedy="The priority dataset must be one of the reviewed sources.",
            )
        if self.synthetic:
            if not all(item.synthetic for item in sources):
                _wrong(
                    "E-SCHEMA-001", "/synthetic",
                    "an all-synthetic review when synthetic=True",
                    [item.source_id for item in sources if not item.synthetic],
                )
            if not priority[0].synthetic:
                _wrong("E-SCHEMA-001", "/priority_accession", "a synthetic priority source", self.priority_accession)
        else:
            if priority[0].synthetic:
                _wrong(
                    "E-REF-001", "/priority_accession",
                    "a real priority source for a real-data review", self.priority_accession,
                    remedy="A synthetic catalog must be marked synthetic=True; it cannot carry a real review.",
                )
            synthetic_sources = [item.source_id for item in sources if item.synthetic]
            if synthetic_sources:
                _wrong(
                    "E-SCHEMA-001", "/sources",
                    "no synthetic source inside a real-data review", synthetic_sources,
                )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    @property
    def priority_source(self) -> CatalogSource:
        for item in self.sources:
            if item.accession == self.priority_accession:
                return item
        raise KeyError(self.priority_accession)  # pragma: no cover - validated above

    def source(self, source_id: str) -> CatalogSource:
        for item in self.sources:
            if item.source_id == source_id:
                return item
        raise KeyError(source_id)

    def blocker(self, check_id: str) -> DeskBlocker:
        for item in self.blockers:
            if item.check_id == check_id:
                return item
        raise KeyError(check_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "review_id": self.review_id,
            "review_version": self.review_version,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "catalog_date": self.catalog_date,
            "priority_accession": self.priority_accession,
            "request": self.request.to_dict(),
            "sources": [item.to_dict() for item in self.sources],
            "blockers": [item.to_dict() for item in self.blockers],
            "decision": self.decision,
            "g4_evaluated": self.g4_evaluated,
            "g4_report_digest": self.g4_report_digest,
            "notes": list(self.notes),
            "synthetic": self.synthetic,
            "review_digest": self.digest,
        }


# ---------------------------------------------------------------------------
# Strict payload loaders


_REVIEW_KEYS = frozenset(
    {
        "schema",
        "review_id",
        "review_version",
        "reviewer",
        "reviewed_at",
        "catalog_date",
        "priority_accession",
        "request",
        "sources",
        "blockers",
        "decision",
        "g4_evaluated",
        "g4_report_digest",
        "notes",
        "synthetic",
    }
)
_REQUEST_KEYS = frozenset(
    {
        "request_id",
        "scenario",
        "taxon_id",
        "cell_context",
        "question",
        "intended_claims",
    }
)
_SOURCE_KEYS = frozenset(
    {
        "source_id",
        "provider",
        "accession",
        "data_doi",
        "paper_doi",
        "version",
        "retrieved_at",
        "source_url",
        "status",
        "probes",
        "declared_bytes",
        "terms",
        "reviewer",
        "notes",
        "synthetic",
    }
)
_PROBE_KEYS = frozenset(
    {"method", "url", "probe_at", "http_status", "reachable", "content_length_bytes", "note"}
)
_DECLARED_FILE_KEYS = frozenset({"name", "bytes", "role", "note"})
_TERMS_KEYS = frozenset({"license_name", "license_uri", "terms_status", "redistribution", "notes"})
_BLOCKER_KEYS = frozenset({"check_id", "status", "blocker", "remedy", "source_ids"})


def _probe_from_dict(value: Any, path: str) -> ProbeRecord:
    item = _mapping(value, path, _PROBE_KEYS)
    return ProbeRecord(
        method=item["method"],
        url=item["url"],
        probe_at=item["probe_at"],
        http_status=item["http_status"],
        reachable=item["reachable"],
        content_length_bytes=item["content_length_bytes"],
        note=item["note"],
    )


def _declared_file_from_dict(value: Any, path: str) -> DeclaredFile:
    item = _mapping(value, path, _DECLARED_FILE_KEYS)
    return DeclaredFile(
        name=item["name"], bytes=item["bytes"], role=item["role"], note=item["note"]
    )


def _terms_from_dict(value: Any, path: str) -> CatalogTerms:
    item = _mapping(value, path, _TERMS_KEYS)
    return CatalogTerms(
        license_name=item["license_name"],
        license_uri=item["license_uri"],
        terms_status=item["terms_status"],
        redistribution=item["redistribution"],
        notes=item["notes"],
    )


def _source_from_dict(value: Any, path: str) -> CatalogSource:
    item = _mapping(value, path, _SOURCE_KEYS)
    probes = _sequence(item["probes"], f"{path}/probes", "metadata probes")
    declared = _sequence(item["declared_bytes"], f"{path}/declared_bytes", "declared archive files")
    return CatalogSource(
        source_id=item["source_id"],
        provider=item["provider"],
        accession=item["accession"],
        data_doi=item["data_doi"],
        paper_doi=item["paper_doi"],
        version=item["version"],
        retrieved_at=item["retrieved_at"],
        source_url=item["source_url"],
        status=item["status"],
        probes=tuple(
            _probe_from_dict(entry, f"{path}/probes/{index}")
            for index, entry in enumerate(probes)
        ),
        declared_bytes=tuple(
            _declared_file_from_dict(entry, f"{path}/declared_bytes/{index}")
            for index, entry in enumerate(declared)
        ),
        terms=_terms_from_dict(item["terms"], f"{path}/terms"),
        reviewer=item["reviewer"],
        notes=item["notes"],
        synthetic=item["synthetic"],
    )


def _request_from_dict(value: Any, path: str) -> DeskRequest:
    item = _mapping(value, path, _REQUEST_KEYS)
    claims = _sequence(item["intended_claims"], f"{path}/intended_claims", "intended claims")
    return DeskRequest(
        request_id=item["request_id"],
        scenario=item["scenario"],
        taxon_id=item["taxon_id"],
        cell_context=item["cell_context"],
        question=item["question"],
        intended_claims=tuple(
            _text(claim, f"{path}/intended_claims/{index}", nonempty=True)
            for index, claim in enumerate(claims)
        ),
    )


def _blocker_from_dict(value: Any, path: str) -> DeskBlocker:
    item = _mapping(value, path, _BLOCKER_KEYS)
    source_ids = _sequence(item["source_ids"], f"{path}/source_ids", "source IDs")
    return DeskBlocker(
        check_id=item["check_id"],
        status=item["status"],
        blocker=item["blocker"],
        remedy=item["remedy"],
        source_ids=tuple(
            _text(entry, f"{path}/source_ids/{index}", nonempty=True)
            for index, entry in enumerate(source_ids)
        ),
    )


def _review_from_dict(payload: Any, path: str = "/") -> CatalogReview:
    item = _mapping(payload, path, _REVIEW_KEYS)
    sources = _sequence(item["sources"], f"{path}/sources", "catalog sources")
    blockers = _sequence(item["blockers"], f"{path}/blockers", "G4 desk blockers")
    notes = _sequence(item["notes"], f"{path}/notes", "provenance notes")
    return CatalogReview(
        schema=item["schema"],
        review_id=item["review_id"],
        review_version=item["review_version"],
        reviewer=item["reviewer"],
        reviewed_at=item["reviewed_at"],
        catalog_date=item["catalog_date"],
        priority_accession=item["priority_accession"],
        request=_request_from_dict(item["request"], f"{path}/request"),
        sources=tuple(
            _source_from_dict(entry, f"{path}/sources/{index}")
            for index, entry in enumerate(sources)
        ),
        blockers=tuple(
            _blocker_from_dict(entry, f"{path}/blockers/{index}")
            for index, entry in enumerate(blockers)
        ),
        decision=item["decision"],
        g4_evaluated=item["g4_evaluated"],
        g4_report_digest=item["g4_report_digest"],
        notes=tuple(
            _text(entry, f"{path}/notes/{index}", nonempty=True)
            for index, entry in enumerate(notes)
        ),
        synthetic=item["synthetic"],
    )


def _read_text(path: Path, pointer: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        _wrong(
            "E-SCHEMA-001", pointer, "a readable UTF-8 JSON file", type(error).__name__,
            remedy="Catalog fixtures and reviews must be regular readable files.",
        )


def _parse_json(value: str | bytes, pointer: str) -> Any:
    try:
        text = value.decode("utf-8") if isinstance(value, bytes) else value
        return json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError):
        _wrong(
            "E-SCHEMA-001", pointer, "valid UTF-8 JSON text", "unparseable JSON",
            remedy="A truncated or non-JSON desk review is rejected, never guessed.",
        )


def load_catalog_review(path: str | Path) -> CatalogReview:
    """Load and strictly validate one catalog review JSON file or directory.

    ``path`` may be the review JSON file or a directory containing
    ``catalog_review.json``.  Any strict-schema violation raises
    :class:`cytoweave.errors.ContractError` with a registered ``E-SCHEMA-001`` /
    ``E-REF-001`` diagnostic; an absent evidence item inside a schema-valid
    review is not a load error and stays a declared desk blocker.
    """

    target = Path(path)
    if target.is_dir():
        target = target / "catalog_review.json"
    payload = _parse_json(_read_text(target, "/"), "/")
    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", "/", "a JSON object catalog review", type(payload).__name__)
    return _review_from_dict(payload)


# ---------------------------------------------------------------------------
# Flat metadata-only fixture


_FIXTURE_KEYS = frozenset(
    {
        "schema",
        "fixture_id",
        "fixture_version",
        "description",
        "created_at",
        "reviewer",
        "attribution",
        "license",
        "files",
    }
)
_FIXTURE_FILE_KEYS = frozenset({"file_id", "path", "bytes", "sha256", "role", "schema"})


@dataclass(frozen=True)
class FixtureFile(FrozenSpec):
    """One declared file of the flat metadata-only fixture manifest."""

    file_id: str
    path: str
    bytes: int
    sha256: str
    role: str
    schema: str | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "file_id", _pattern(self.file_id, "/file_id", _SOURCE_ID, "a lowercase file ID")
        )
        flat = _flat_file_name(self.path, "/path")
        object.__setattr__(self, "path", flat)
        suffix = Path(flat).suffix.lower()
        if suffix not in FIXTURE_SUFFIXES:
            _wrong(
                "E-REF-001", "/path",
                f"a metadata-only fixture suffix in {sorted(FIXTURE_SUFFIXES)}", flat,
                remedy=(
                    "Raw or processed data bytes never enter the catalog fixture; they "
                    "stay under CYTOWEAVE_STAGE_J_DATA and are referenced through a lock file."
                ),
            )
        object.__setattr__(self, "bytes", _integer(self.bytes, "/bytes", minimum=0))
        object.__setattr__(self, "sha256", _sha256(self.sha256, "/sha256"))
        object.__setattr__(self, "role", _enum(self.role, "/role", FIXTURE_FILE_ROLES))
        if self.role in ("primary_review", "synthetic_review"):
            if self.schema != CATALOG_REVIEW_SCHEMA:
                _wrong(
                    "E-SCHEMA-001", "/schema",
                    f"{CATALOG_REVIEW_SCHEMA} for a review file", self.schema,
                )
            if suffix != ".json":
                _wrong("E-SCHEMA-001", "/path", "a .json review file", flat)
        elif self.schema is not None:
            _wrong("E-SCHEMA-001", "/schema", "null for a documentation file", self.schema)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "role": self.role,
            "schema": self.schema,
        }


@dataclass(frozen=True)
class CatalogFixture(FrozenSpec):
    """Loaded flat fixture: verified file digests plus the two desk reviews."""

    schema: str
    fixture_id: str
    fixture_version: str
    description: str
    created_at: str
    reviewer: str
    attribution: str
    license: str
    manifest_digest: str
    files: tuple[FixtureFile, ...]
    primary_review: CatalogReview
    synthetic_review: CatalogReview | None = None

    def __post_init__(self) -> None:
        if self.schema != CATALOG_FIXTURE_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", CATALOG_FIXTURE_SCHEMA, self.schema)
        object.__setattr__(
            self, "fixture_id", _pattern(self.fixture_id, "/fixture_id", _SOURCE_ID, "a fixture ID")
        )
        object.__setattr__(
            self, "fixture_version", _text(self.fixture_version, "/fixture_version", nonempty=True)
        )
        object.__setattr__(
            self, "description", _text(self.description, "/description", nonempty=True)
        )
        object.__setattr__(
            self, "created_at", _iso_date(self.created_at, "/created_at")
        )
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer", nonempty=True))
        object.__setattr__(self, "attribution", _text(self.attribution, "/attribution", nonempty=True))
        object.__setattr__(self, "license", _text(self.license, "/license", nonempty=True))
        object.__setattr__(self, "manifest_digest", _sha256(self.manifest_digest, "/manifest_digest"))
        files = _object_tuple(self.files, "/files", FixtureFile)
        if not files:
            _wrong("E-SCHEMA-001", "/files", "at least one fixture file", 0)
        paths = tuple(item.path for item in files)
        ids = tuple(item.file_id for item in files)
        if len(set(paths)) != len(paths):
            _wrong("E-SCHEMA-001", "/files", "unique file paths", sorted(paths))
        if len(set(ids)) != len(ids):
            _wrong("E-SCHEMA-001", "/files", "unique file IDs", sorted(ids))
        object.__setattr__(self, "files", files)
        if not isinstance(self.primary_review, CatalogReview):
            _wrong(
                "E-SCHEMA-001", "/primary_review",
                "a CatalogReview object", type(self.primary_review).__name__,
            )
        if self.primary_review.synthetic:
            _wrong(
                "E-REF-001", "/primary_review",
                "a non-synthetic primary review", True,
                remedy="A synthetic catalog fixture is a negative/format control, never the primary real-data review.",
            )
        if self.synthetic_review is not None:
            if not isinstance(self.synthetic_review, CatalogReview):
                _wrong(
                    "E-SCHEMA-001", "/synthetic_review",
                    "a CatalogReview object or null", type(self.synthetic_review).__name__,
                )
            if not self.synthetic_review.synthetic:
                _wrong(
                    "E-SCHEMA-001", "/synthetic_review",
                    "a review with synthetic=True", False,
                )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def file(self, role: str) -> FixtureFile:
        for item in self.files:
            if item.role == role:
                return item
        raise KeyError(role)


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 digest of ``data``."""

    return hashlib.sha256(data).hexdigest()


def _fixture_file_from_dict(value: Any, path: str) -> FixtureFile:
    item = _mapping(value, path, _FIXTURE_FILE_KEYS)
    return FixtureFile(
        file_id=item["file_id"],
        path=item["path"],
        bytes=item["bytes"],
        sha256=item["sha256"],
        role=item["role"],
        schema=item["schema"],
    )


def load_catalog_fixture(root: str | Path) -> CatalogFixture:
    """Load one flat metadata-only catalog fixture directory.

    The manifest pins every file by exact byte length and SHA-256.  Undeclared
    files, nested directories, symlinks, non-JSON/Markdown suffixes, oversize
    fixtures and tampered bytes are rejected with a strict diagnostic.  Reviews
    are parsed by the same strict loader as :func:`load_catalog_review`; no
    network access, no data download and no file write happens here.
    """

    fixture_root = Path(root)
    if not fixture_root.is_dir():
        _wrong(
            "E-SCHEMA-001", "/",
            "an existing metadata-only fixture directory", type(fixture_root).__name__,
            remedy="Pass tests/fixtures/stage_j_catalog (or a copied fixture directory).",
        )
    manifest_path = fixture_root / "manifest.json"
    if manifest_path.is_symlink():
        _wrong(
            "E-REF-001", "/", "a regular fixture manifest.json", "a symlink",
            remedy="A symlink could alias arbitrary local bytes into the fixture; only regular files are allowed.",
        )
    payload = _parse_json(_read_text(manifest_path, "/"), "/")
    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", "/", "a JSON object fixture manifest", type(payload).__name__)
    item = _mapping(payload, "/", _FIXTURE_KEYS)

    schema = item["schema"]
    if schema != CATALOG_FIXTURE_SCHEMA:
        _wrong("E-SCHEMA-001", "/schema", CATALOG_FIXTURE_SCHEMA, schema)

    description = _text(item["description"], "/description", nonempty=True)
    fixture_id = _pattern(item["fixture_id"], "/fixture_id", _SOURCE_ID, "a fixture ID")
    fixture_version = _text(item["fixture_version"], "/fixture_version", nonempty=True)
    created_at = _iso_date(item["created_at"], "/created_at")
    reviewer = _text(item["reviewer"], "/reviewer", nonempty=True)
    attribution = _text(item["attribution"], "/attribution", nonempty=True)
    license_name = _text(item["license"], "/license", nonempty=True)

    raw_rows = _sequence(item["files"], "/files", "fixture files")
    rows = tuple(
        _fixture_file_from_dict(entry, f"/files/{index}")
        for index, entry in enumerate(raw_rows)
    )
    if not rows:
        _wrong("E-SCHEMA-001", "/files", "at least one declared fixture file", 0)
    review_roles = tuple(entry for entry in rows if entry.role in ("primary_review", "synthetic_review"))
    if sum(1 for entry in rows if entry.role == "primary_review") != 1:
        _wrong(
            "E-SCHEMA-001", "/files",
            "exactly one primary_review fixture file",
            [entry.file_id for entry in rows if entry.role == "primary_review"],
        )
    if sum(1 for entry in rows if entry.role == "synthetic_review") > 1:
        _wrong("E-SCHEMA-001", "/files", "at most one synthetic_review fixture file", True)

    declared = {entry.path for entry in rows}
    manifest_name = manifest_path.name
    try:
        entries = sorted(fixture_root.iterdir(), key=lambda path: path.name)
    except OSError as error:  # pragma: no cover - unreadable directory
        _wrong("E-SCHEMA-001", "/", "a readable fixture directory", type(error).__name__)
    for entry in entries:
        if entry.is_symlink():
            _wrong(
                "E-REF-001", "/files", "no symlinked fixture member", entry.name,
                remedy="A symlink could alias arbitrary local bytes into the fixture; only regular flat files are allowed.",
            )
        if entry.is_dir():
            _wrong(
                "E-REF-001", "/files", "a flat metadata-only fixture directory", entry.name,
                remedy="Nested directories (potential data payloads) are rejected in a catalog fixture.",
            )
        if entry.name == manifest_name:
            continue
        if entry.name not in declared:
            _wrong(
                "E-REF-001", "/files", "no undeclared fixture file", entry.name,
                remedy=(
                    "Raw or processed data bytes never enter the catalog fixture; declare "
                    "metadata-only JSON/Markdown projections in manifest.json."
                ),
            )

    raw_by_path: dict[str, bytes] = {}
    total_bytes = 0
    for entry in rows:
        member = fixture_root / entry.path
        try:
            raw = member.read_bytes()
        except OSError as error:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}",
                "a readable declared fixture file", type(error).__name__,
            )
        total_bytes += len(raw)
        if len(raw) != entry.bytes:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/bytes",
                f"exactly {entry.bytes} bytes", len(raw),
                remedy="The fixture manifest pins byte lengths; regenerate the manifest after a deliberate edit.",
            )
        digest = sha256_bytes(raw)
        if digest != entry.sha256:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/sha256",
                f"SHA-256 {entry.sha256}", digest,
                remedy="The fixture manifest pins SHA-256 digests; a silent byte change is rejected.",
            )
        raw_by_path[entry.path] = raw
    if total_bytes > MAX_FIXTURE_BYTES:
        _wrong(
            "E-REF-001", "/files",
            f"a metadata-only fixture of at most {MAX_FIXTURE_BYTES} bytes", total_bytes,
            remedy="Catalog fixtures stay tiny metadata projections, never data payloads.",
        )

    reviews: dict[str, CatalogReview] = {}
    for entry in review_roles:
        parsed = _parse_json(raw_by_path[entry.path], f"/files/{entry.file_id}")
        if not isinstance(parsed, Mapping):
            _wrong(
                "E-SCHEMA-001", f"/files/{entry.file_id}",
                "a JSON object catalog review", type(parsed).__name__,
            )
        if parsed.get("schema") != entry.schema:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/schema",
                f"the declared schema {entry.schema}", parsed.get("schema"),
            )
        reviews[entry.file_id] = _review_from_dict(parsed, f"/files/{entry.file_id}")
    review_ids = [review.review_id for review in reviews.values()]
    if len(set(review_ids)) != len(review_ids):
        _wrong("E-REF-001", "/files", "unique review IDs", sorted(review_ids))

    primary_row = next(entry for entry in rows if entry.role == "primary_review")
    synthetic_row = next((entry for entry in rows if entry.role == "synthetic_review"), None)
    primary_review = reviews[primary_row.file_id]
    if primary_review.synthetic:
        _wrong("E-REF-001", "/files", "a non-synthetic primary review", primary_review.review_id)
    synthetic_review = reviews[synthetic_row.file_id] if synthetic_row is not None else None
    if synthetic_review is not None and not synthetic_review.synthetic:
        _wrong(
            "E-REF-001", "/files",
            "a synthetic review in the synthetic_review fixture file", synthetic_review.review_id,
        )

    return CatalogFixture(
        schema=CATALOG_FIXTURE_SCHEMA,
        fixture_id=fixture_id,
        fixture_version=fixture_version,
        description=description,
        created_at=created_at,
        reviewer=reviewer,
        attribution=attribution,
        license=license_name,
        manifest_digest=stable_digest(payload),
        files=rows,
        primary_review=primary_review,
        synthetic_review=synthetic_review,
    )


# ---------------------------------------------------------------------------
# Rendered desk-review report


@dataclass(frozen=True)
class SourceSummary(FrozenSpec):
    """Location-independent summary of one reviewed source."""

    source_id: str
    provider: str
    accession: str
    status: str
    declared_file_count: int
    declared_total_bytes: int
    license_name: str
    terms_status: str
    redistribution: str
    synthetic: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_id", _pattern(self.source_id, "/source_id", _SOURCE_ID, "a lowercase source ID")
        )
        object.__setattr__(self, "provider", _enum(self.provider, "/provider", PROVIDERS))
        object.__setattr__(
            self, "accession", _pattern(self.accession, "/accession", _ACCESSION, "an archive accession")
        )
        object.__setattr__(self, "status", _enum(self.status, "/status", SOURCE_STATUSES))
        object.__setattr__(
            self, "declared_file_count", _integer(self.declared_file_count, "/declared_file_count")
        )
        object.__setattr__(
            self, "declared_total_bytes", _integer(self.declared_total_bytes, "/declared_total_bytes")
        )
        object.__setattr__(
            self, "license_name", _text(self.license_name, "/license_name", nonempty=True)
        )
        object.__setattr__(self, "terms_status", _enum(self.terms_status, "/terms_status", TERMS_STATUSES))
        object.__setattr__(
            self, "redistribution", _enum(self.redistribution, "/redistribution", REDISTRIBUTION_STATES)
        )
        object.__setattr__(self, "synthetic", _boolean(self.synthetic, "/synthetic"))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "provider": self.provider,
            "accession": self.accession,
            "status": self.status,
            "declared_file_count": self.declared_file_count,
            "declared_total_bytes": self.declared_total_bytes,
            "license_name": self.license_name,
            "terms_status": self.terms_status,
            "redistribution": self.redistribution,
            "synthetic": self.synthetic,
        }


@dataclass(frozen=True)
class DeskReviewReport(FrozenSpec):
    """Deterministic, location-independent ``NO_GO`` desk-review report.

    The report is a precondition statement, not a G4 decision: it carries no
    G4 check status, G4 count, evidence digest or calibration value, and it
    keeps every downstream real-data gate closed.
    """

    schema: str
    review_id: str
    review_digest: str
    reviewer: str
    reviewed_at: str
    catalog_date: str
    priority_accession: str
    decision: str
    g4_evaluated: bool
    blocker_ids: tuple[str, ...]
    blocker_statuses: tuple[str, ...]
    blockers: tuple[str, ...]
    remedies: tuple[str, ...]
    sources: tuple[SourceSummary, ...]
    notes: tuple[str, ...]
    disabled_gates: tuple[str, ...] = DISABLED_GATES

    def __post_init__(self) -> None:
        if self.schema != DESK_REPORT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", DESK_REPORT_SCHEMA, self.schema)
        object.__setattr__(
            self, "review_id", _pattern(self.review_id, "/review_id", _REVIEW_ID, "a review ID")
        )
        object.__setattr__(self, "review_digest", _sha256(self.review_digest, "/review_digest"))
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer", nonempty=True))
        object.__setattr__(self, "reviewed_at", _iso_date(self.reviewed_at, "/reviewed_at"))
        object.__setattr__(self, "catalog_date", _iso_date(self.catalog_date, "/catalog_date"))
        object.__setattr__(
            self,
            "priority_accession",
            _pattern(self.priority_accession, "/priority_accession", _ACCESSION, "an archive accession"),
        )
        object.__setattr__(self, "decision", _enum(self.decision, "/decision", DESK_DECISIONS))
        object.__setattr__(self, "g4_evaluated", _boolean(self.g4_evaluated, "/g4_evaluated"))
        if self.g4_evaluated:
            _wrong(
                "E-REF-001", "/g4_evaluated",
                "False: a J-1 desk report never claims a G4 evaluation", True,
                remedy="A G4 decision requires a byte-pinned G4AdmissionReport from stage_i_admission.",
            )
        blocker_ids = tuple(self.blocker_ids)
        if blocker_ids != G4_BLOCKER_IDS:
            _wrong(
                "E-SCHEMA-001", "/blocker_ids",
                f"exactly the canonical G4 blocker IDs in order {list(G4_BLOCKER_IDS)}",
                list(blocker_ids),
            )
        object.__setattr__(self, "blocker_ids", blocker_ids)
        statuses = tuple(self.blocker_statuses)
        for index, status in enumerate(statuses):
            if status not in DESK_STATUSES:
                _wrong(
                    "E-SCHEMA-001", f"/blocker_statuses/{index}",
                    f"one of the desk-review statuses {sorted(DESK_STATUSES)}", status,
                )
        object.__setattr__(self, "blocker_statuses", statuses)
        blockers = tuple(self.blockers)
        remedies = tuple(self.remedies)
        if not (len(blockers) == len(remedies) == len(statuses) == len(blocker_ids)):
            _wrong(
                "E-SCHEMA-001", "/blockers",
                "parallel blocker/status/remedy arrays of length 8",
                [len(blocker_ids), len(statuses), len(blockers), len(remedies)],
            )
        for name, values in (("blockers", blockers), ("remedies", remedies)):
            for index, text in enumerate(values):
                _text(text, f"/{name}/{index}", nonempty=True)
        object.__setattr__(self, "blockers", blockers)
        object.__setattr__(self, "remedies", remedies)
        sources = _object_tuple(self.sources, "/sources", SourceSummary)
        if not sources:
            _wrong("E-SCHEMA-001", "/sources", "at least one source summary", 0)
        object.__setattr__(self, "sources", sources)
        notes = _text_tuple(self.notes, "/notes")
        object.__setattr__(self, "notes", notes)
        gates = tuple(self.disabled_gates)
        if gates != DISABLED_GATES:
            _wrong(
                "E-SCHEMA-001", "/disabled_gates",
                f"the fixed closed-gate tuple {list(DISABLED_GATES)}", list(gates),
                remedy="A desk review never opens a downstream real-data gate.",
            )
        object.__setattr__(self, "disabled_gates", gates)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def blocker_status(self, check_id: str) -> str:
        index = self.blocker_ids.index(check_id)
        return self.blocker_statuses[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "review_id": self.review_id,
            "review_digest": self.review_digest,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "catalog_date": self.catalog_date,
            "priority_accession": self.priority_accession,
            "decision": self.decision,
            "g4_evaluated": self.g4_evaluated,
            "blocker_ids": list(self.blocker_ids),
            "blocker_statuses": list(self.blocker_statuses),
            "blockers": list(self.blockers),
            "remedies": list(self.remedies),
            "sources": [item.to_dict() for item in self.sources],
            "disabled_gates": list(self.disabled_gates),
            "open_blocker_count": len(self.blocker_ids),
            "notes": list(self.notes),
            "report_digest": self.digest,
        }


def build_desk_review_report(review: CatalogReview) -> DeskReviewReport:
    """Render one frozen desk-review report from a validated review."""

    if not isinstance(review, CatalogReview):
        _wrong(
            "E-SCHEMA-001", "/", "a CatalogReview object", type(review).__name__,
            remedy="The desk report is rendered only from a schema-validated review.",
        )
    if review.g4_evaluated or review.g4_report_digest is not None or review.decision != DECISION_NO_GO:
        _wrong(
            "E-REF-001", "/decision",
            "a NO_GO desk review that never evaluated G4", review.decision,
            remedy="A GO or an evaluated G4 belongs to the stage_i_admission gate, not to J-1.",
        )
    sources = tuple(
        SourceSummary(
            source_id=source.source_id,
            provider=source.provider,
            accession=source.accession,
            status=source.status,
            declared_file_count=len(source.declared_bytes),
            declared_total_bytes=source.declared_total_bytes,
            license_name=source.terms.license_name,
            terms_status=source.terms.terms_status,
            redistribution=source.terms.redistribution,
            synthetic=source.synthetic,
        )
        for source in review.sources
    )
    return DeskReviewReport(
        schema=DESK_REPORT_SCHEMA,
        review_id=review.review_id,
        review_digest=review.digest,
        reviewer=review.reviewer,
        reviewed_at=review.reviewed_at,
        catalog_date=review.catalog_date,
        priority_accession=review.priority_accession,
        decision=review.decision,
        g4_evaluated=review.g4_evaluated,
        blocker_ids=tuple(item.check_id for item in review.blockers),
        blocker_statuses=tuple(item.status for item in review.blockers),
        blockers=tuple(item.blocker for item in review.blockers),
        remedies=tuple(item.remedy for item in review.blockers),
        sources=sources,
        notes=review.notes,
    )


def render_report_json(report: DeskReviewReport) -> str:
    """Render deterministic, location-independent JSON for a desk report."""

    if not isinstance(report, DeskReviewReport):
        _wrong("E-SCHEMA-001", "/", "a DeskReviewReport object", type(report).__name__)
    return json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_report_markdown(report: DeskReviewReport) -> str:
    """Render the deterministic Markdown desk review (no data, no local paths)."""

    if not isinstance(report, DeskReviewReport):
        _wrong("E-SCHEMA-001", "/", "a DeskReviewReport object", type(report).__name__)
    lines: list[str] = [
        "# Stage J-1 real-data source catalog desk review",
        "",
        f"**Decision: `{report.decision}`** -- G4 evaluated: "
        f"`{str(report.g4_evaluated).lower()}`; no G4 admission report was produced.",
        "",
        f"- review: `{report.review_id}` (digest `{report.review_digest}`)",
        f"- priority candidate: `{report.priority_accession}`",
        f"- reviewer / reviewed at: `{report.reviewer}` / {report.reviewed_at} "
        f"(catalog date {report.catalog_date})",
        f"- report: `{report.schema}` (digest `{report.digest}`)",
        "- disabled gates: " + ", ".join(f"`{item}`" for item in report.disabled_gates),
        "- evidence policy: metadata-only; no raw or processed data bytes are stored "
        "or distributed by this report or its fixture.",
        "",
        "## 1. Reviewed sources",
        "",
        "| source | provider | accession | status | declared files | declared bytes | license | terms | redistribution |",
        "|---|---|---|---|---:|---:|---|---|---|",
    ]
    for source in report.sources:
        lines.append(
            f"| `{_cell(source.source_id)}` | {_cell(source.provider)} | "
            f"`{_cell(source.accession)}` | {_cell(source.status)} | "
            f"{source.declared_file_count} | {source.declared_total_bytes:,} | "
            f"{_cell(source.license_name)} | {_cell(source.terms_status)} | "
            f"{_cell(source.redistribution)} |"
        )
    lines.extend(
        [
            "",
            "## 2. Ordered G4 blockers (desk review only)",
            "",
            "| # | G4 id | desk status | blocker | remedy |",
            "|---:|---|---|---|---|",
        ]
    )
    for index, check_id in enumerate(report.blocker_ids, start=1):
        lines.append(
            f"| {index} | `{check_id}` | {_cell(report.blocker_statuses[index - 1])} | "
            f"{_cell(report.blockers[index - 1])} | {_cell(report.remedies[index - 1])} |"
        )
    lines.extend(["", "## 3. Decision basis", ""])
    lines.extend(f"- {note}" for note in report.notes)
    lines.extend(
        [
            "",
            "## 4. Provenance",
            "",
            "- schema: `cytoweave.stage_j.catalog_review/v1` (desk review only; never a G4 report)",
            f"- review digest: `{report.review_digest}`",
            f"- report digest: `{report.digest}`",
            "- The eight blocker IDs above are the canonical G4 vocabulary; their desk "
            "statuses are not G4 PASS/FAIL/NOT_TESTABLE results.",
            "- Real-data binding, fitting and identification stay closed until a "
            "separately produced, byte-pinned G4AdmissionReport is GO.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Controlled local import (design §2.1 ``source.lock.json``)


_IMPORT_LOCK_KEYS = frozenset(
    {"schema", "lock_id", "reviewer", "version", "retrieved_at", "source", "conversion", "files"}
)
_IMPORT_SOURCE_KEYS = frozenset(
    {
        "provider",
        "accession",
        "version",
        "retrieved_at",
        "license_uri",
        "license_scope",
        "redistribution",
        "approval",
    }
)
_IMPORT_CONVERSION_KEYS = frozenset({"script", "version", "config_digest"})
_IMPORT_FILE_KEYS = frozenset(
    {"file_id", "path", "bytes", "sha256", "role", "parent_sha256"}
)
_IMPORT_REDISTRIBUTION = frozenset({"local_only"})
_IMPORT_APPROVALS = frozenset({"maintainer_approved"})


@dataclass(frozen=True)
class LocalImportSource(FrozenSpec):
    """Provenance and authorization of a user-provided local dataset."""

    provider: str
    accession: str
    version: str
    retrieved_at: str
    license_uri: str | None
    license_scope: str
    redistribution: str
    approval: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", _enum(self.provider, "/provider", PROVIDERS))
        object.__setattr__(
            self, "accession", _pattern(self.accession, "/accession", _ACCESSION, "an archive accession")
        )
        object.__setattr__(self, "version", _text(self.version, "/version", nonempty=True))
        object.__setattr__(self, "retrieved_at", _iso_date(self.retrieved_at, "/retrieved_at"))
        object.__setattr__(self, "license_uri", _https_url_or_none(self.license_uri, "/license_uri"))
        object.__setattr__(
            self, "license_scope", _text(self.license_scope, "/license_scope", nonempty=True)
        )
        object.__setattr__(
            self, "redistribution", _enum(self.redistribution, "/redistribution", _IMPORT_REDISTRIBUTION)
        )
        object.__setattr__(self, "approval", _enum(self.approval, "/approval", _IMPORT_APPROVALS))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "accession": self.accession,
            "version": self.version,
            "retrieved_at": self.retrieved_at,
            "license_uri": self.license_uri,
            "license_scope": self.license_scope,
            "redistribution": self.redistribution,
            "approval": self.approval,
        }


@dataclass(frozen=True)
class LocalImportConversion(FrozenSpec):
    """Reproducible conversion script and configuration digest."""

    script: str
    version: str
    config_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "script", _text(self.script, "/script", nonempty=True))
        object.__setattr__(self, "version", _text(self.version, "/version", nonempty=True))
        object.__setattr__(self, "config_digest", _sha256(self.config_digest, "/config_digest"))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {"script": self.script, "version": self.version, "config_digest": self.config_digest}


@dataclass(frozen=True)
class LocalImportFile(FrozenSpec):
    """One pinned file of the user-authorized local dataset."""

    file_id: str
    path: str
    bytes: int
    sha256: str
    role: str
    parent_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "file_id", _pattern(self.file_id, "/file_id", _SOURCE_ID, "a lowercase file ID")
        )
        object.__setattr__(self, "path", _relative_import_path(self.path, "/path"))
        object.__setattr__(self, "bytes", _integer(self.bytes, "/bytes", minimum=0))
        object.__setattr__(self, "sha256", _sha256(self.sha256, "/sha256"))
        object.__setattr__(self, "role", _enum(self.role, "/role", LOCAL_IMPORT_FILE_ROLES))
        if self.parent_sha256 is not None:
            object.__setattr__(self, "parent_sha256", _sha256(self.parent_sha256, "/parent_sha256"))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_id": self.file_id,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "role": self.role,
            "parent_sha256": self.parent_sha256,
        }


def _relative_import_path(value: Any, path: str) -> str:
    text = _text(value, path, nonempty=True)
    pure = PurePosixPath(text)
    if pure.is_absolute() or "\\" in text:
        _wrong("E-SCHEMA-001", path, "a relative POSIX path inside the local data root", text)
    if any(part in ("", ".", "..") for part in pure.parts) or str(pure) != text:
        _wrong(
            "E-SCHEMA-001", path,
            "a normalized relative path without '.' or '..'", text,
            remedy="Lock-file paths are resolved inside the authorized local root; traversal is rejected.",
        )
    return text


@dataclass(frozen=True)
class LocalImportLock(FrozenSpec):
    """Strict ``source.lock.json`` for a user-authorized local dataset."""

    schema: str
    lock_id: str
    reviewer: str
    version: str
    retrieved_at: str
    source: LocalImportSource
    conversion: LocalImportConversion
    files: tuple[LocalImportFile, ...]

    def __post_init__(self) -> None:
        if self.schema != LOCAL_IMPORT_LOCK_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", LOCAL_IMPORT_LOCK_SCHEMA, self.schema)
        object.__setattr__(
            self, "lock_id", _pattern(self.lock_id, "/lock_id", _REVIEW_ID, "a lock ID")
        )
        object.__setattr__(self, "reviewer", _text(self.reviewer, "/reviewer", nonempty=True))
        object.__setattr__(self, "version", _text(self.version, "/version", nonempty=True))
        object.__setattr__(self, "retrieved_at", _iso_date(self.retrieved_at, "/retrieved_at"))
        if not isinstance(self.source, LocalImportSource):
            _wrong("E-SCHEMA-001", "/source", "a LocalImportSource object", type(self.source).__name__)
        if not isinstance(self.conversion, LocalImportConversion):
            _wrong(
                "E-SCHEMA-001", "/conversion",
                "a LocalImportConversion object", type(self.conversion).__name__,
            )
        files = _object_tuple(self.files, "/files", LocalImportFile)
        if not files:
            _wrong("E-SCHEMA-001", "/files", "at least one pinned local file", 0)
        ids = tuple(item.file_id for item in files)
        paths = tuple(item.path for item in files)
        if len(set(ids)) != len(ids):
            _wrong("E-SCHEMA-001", "/files", "unique file IDs", sorted(ids))
        if len(set(paths)) != len(paths):
            _wrong("E-SCHEMA-001", "/files", "unique file paths", sorted(paths))
        object.__setattr__(self, "files", files)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "lock_id": self.lock_id,
            "reviewer": self.reviewer,
            "version": self.version,
            "retrieved_at": self.retrieved_at,
            "source": self.source.to_dict(),
            "conversion": self.conversion.to_dict(),
            "files": [item.to_dict() for item in self.files],
            "lock_digest": self.digest,
        }


def _import_source_from_dict(value: Any, path: str) -> LocalImportSource:
    item = _mapping(value, path, _IMPORT_SOURCE_KEYS)
    return LocalImportSource(
        provider=item["provider"],
        accession=item["accession"],
        version=item["version"],
        retrieved_at=item["retrieved_at"],
        license_uri=item["license_uri"],
        license_scope=item["license_scope"],
        redistribution=item["redistribution"],
        approval=item["approval"],
    )


def _import_conversion_from_dict(value: Any, path: str) -> LocalImportConversion:
    item = _mapping(value, path, _IMPORT_CONVERSION_KEYS)
    return LocalImportConversion(
        script=item["script"], version=item["version"], config_digest=item["config_digest"]
    )


def _import_file_from_dict(value: Any, path: str) -> LocalImportFile:
    item = _mapping(value, path, _IMPORT_FILE_KEYS)
    return LocalImportFile(
        file_id=item["file_id"],
        path=item["path"],
        bytes=item["bytes"],
        sha256=item["sha256"],
        role=item["role"],
        parent_sha256=item["parent_sha256"],
    )


def load_local_import_lock(path: str | Path) -> LocalImportLock:
    """Load and strictly validate one local-import lock file."""

    payload = _parse_json(_read_text(Path(path), "/"), "/")
    if not isinstance(payload, Mapping):
        _wrong("E-SCHEMA-001", "/", "a JSON object local-import lock", type(payload).__name__)
    item = _mapping(payload, "/", _IMPORT_LOCK_KEYS)
    files = _sequence(item["files"], "/files", "pinned local files")
    return LocalImportLock(
        schema=item["schema"],
        lock_id=item["lock_id"],
        reviewer=item["reviewer"],
        version=item["version"],
        retrieved_at=item["retrieved_at"],
        source=_import_source_from_dict(item["source"], "/source"),
        conversion=_import_conversion_from_dict(item["conversion"], "/conversion"),
        files=tuple(
            _import_file_from_dict(entry, f"/files/{index}")
            for index, entry in enumerate(files)
        ),
    )


@dataclass(frozen=True)
class LocalImportReport(FrozenSpec):
    """Deterministic result of validating a local dataset against its lock."""

    schema: str
    lock_id: str
    lock_digest: str
    files_verified: int
    bytes_verified: int
    local_only: bool
    network_used: bool
    import_ready: bool
    disabled_gates: tuple[str, ...] = DISABLED_GATES

    def __post_init__(self) -> None:
        if self.schema != LOCAL_IMPORT_REPORT_SCHEMA:
            _wrong("E-SCHEMA-001", "/schema", LOCAL_IMPORT_REPORT_SCHEMA, self.schema)
        object.__setattr__(
            self, "lock_id", _pattern(self.lock_id, "/lock_id", _REVIEW_ID, "a lock ID")
        )
        object.__setattr__(self, "lock_digest", _sha256(self.lock_digest, "/lock_digest"))
        object.__setattr__(
            self, "files_verified", _integer(self.files_verified, "/files_verified", minimum=1)
        )
        object.__setattr__(
            self, "bytes_verified", _integer(self.bytes_verified, "/bytes_verified", minimum=0)
        )
        object.__setattr__(self, "local_only", _boolean(self.local_only, "/local_only"))
        object.__setattr__(self, "network_used", _boolean(self.network_used, "/network_used"))
        object.__setattr__(self, "import_ready", _boolean(self.import_ready, "/import_ready"))
        gates = tuple(self.disabled_gates)
        if gates != DISABLED_GATES:
            _wrong(
                "E-SCHEMA-001", "/disabled_gates",
                f"the fixed closed-gate tuple {list(DISABLED_GATES)}", list(gates),
            )
        object.__setattr__(self, "disabled_gates", gates)
        if not self.local_only:
            _wrong(
                "E-SCHEMA-001", "/local_only",
                "True: a local import is never redistributed by this tool", False,
            )
        if self.network_used:
            _wrong("E-SCHEMA-001", "/network_used", "False for import-local", True)
        if not self.import_ready:
            _wrong("E-SCHEMA-001", "/import_ready", "True for a validated import", False)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "lock_id": self.lock_id,
            "lock_digest": self.lock_digest,
            "files_verified": self.files_verified,
            "bytes_verified": self.bytes_verified,
            "local_only": self.local_only,
            "network_used": self.network_used,
            "import_ready": self.import_ready,
            "disabled_gates": list(self.disabled_gates),
            "report_digest": self.digest,
        }


def validate_local_import(root: str | Path, lock_path: str | Path) -> LocalImportReport:
    """Validate a user-authorized local directory against its lock file.

    This function is read-only: it verifies every declared file's exact bytes
    and SHA-256 inside ``root``, rejects path escape, symlink escape, missing or
    tampered members and undeclared files, and returns a deterministic report.
    It never downloads, copies, hashes new remote content or writes anything.
    """

    data_root = Path(root)
    if not data_root.is_dir():
        _wrong(
            "E-SCHEMA-001", "/root",
            "an existing user-authorized local data directory", type(data_root).__name__,
            remedy="import-local validates an already obtained local dataset; it never fetches.",
        )
    root_resolved = data_root.resolve()
    lock = load_local_import_lock(lock_path)
    lock_resolved = Path(lock_path).resolve()
    try:
        lock_inside = lock_resolved.is_relative_to(root_resolved)
    except OSError:  # pragma: no cover - defensive
        lock_inside = False

    default_data_names: set[str] = set()
    if lock_inside:
        default_data_names.add(lock_resolved.relative_to(root_resolved).as_posix())

    def relative_key(path: Path) -> str:
        try:
            return path.relative_to(root_resolved).as_posix()
        except ValueError:
            return path.as_posix()

    declared = {entry.path for entry in lock.files}
    verified = 0
    total_bytes = 0
    for entry in lock.files:
        candidate = data_root / entry.path
        try:
            resolved = candidate.resolve()
        except OSError:  # pragma: no cover - defensive
            resolved = candidate
        if not resolved.is_relative_to(root_resolved):
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/path",
                "a file inside the authorized local root", entry.path,
                remedy="Lock-file paths never escape the authorized local data root.",
            )
        if not resolved.is_file():
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/path",
                "an existing regular file", entry.path,
                remedy="The lock must pin every raw and processed member that is present locally.",
            )
        raw = resolved.read_bytes()
        if len(raw) != entry.bytes:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/bytes",
                f"exactly {entry.bytes} bytes", len(raw),
            )
        digest = sha256_bytes(raw)
        if digest != entry.sha256:
            _wrong(
                "E-REF-001", f"/files/{entry.file_id}/sha256",
                f"SHA-256 {entry.sha256}", digest,
                remedy="Local bytes are verified against the lock; a silent change is rejected, never replaced.",
            )
        verified += 1
        total_bytes += len(raw)

    for child in sorted(root_resolved.rglob("*"), key=lambda path: path.as_posix()):
        if child.is_dir():
            continue
        relative = relative_key(child)
        if relative in default_data_names:
            continue
        if relative not in declared:
            _wrong(
                "E-REF-001", "/files",
                "no undeclared file in the authorized local root", relative,
                remedy=(
                    "The lock must enumerate every raw and processed member; unknown "
                    "local bytes are rejected instead of being consumed."
                ),
            )

    return LocalImportReport(
        schema=LOCAL_IMPORT_REPORT_SCHEMA,
        lock_id=lock.lock_id,
        lock_digest=lock.digest,
        files_verified=verified,
        bytes_verified=total_bytes,
        local_only=True,
        network_used=False,
        import_ready=True,
    )


# ---------------------------------------------------------------------------
# Repository defaults


def default_fixture_directory() -> Path:
    """Repository fixture root for the committed metadata-only catalog review."""

    return (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "fixtures"
        / "stage_j_catalog"
    )


__all__ = [
    "CATALOG_FIXTURE_SCHEMA",
    "CATALOG_REVIEW_SCHEMA",
    "CATALOG_REVIEW_VERSION",
    "CURRENT_PRIORITY_ACCESSION",
    "DECISION_GO",
    "DECISION_NO_GO",
    "DESK_DECISIONS",
    "DESK_REPORT_SCHEMA",
    "DESK_STATUSES",
    "DESK_STATUS_INADEQUATE",
    "DESK_STATUS_MISSING",
    "DESK_STATUS_UNVERIFIED",
    "DISABLED_GATES",
    "FILE_ROLES",
    "FIXTURE_FILE_ROLES",
    "FIXTURE_SUFFIXES",
    "FORBIDDEN_G4_KEYS",
    "G4_BLOCKER_IDS",
    "LOCAL_IMPORT_FILE_ROLES",
    "LOCAL_IMPORT_LOCK_SCHEMA",
    "LOCAL_IMPORT_REPORT_SCHEMA",
    "MAX_FIXTURE_BYTES",
    "PROBE_METHODS",
    "PROVIDERS",
    "REDISTRIBUTION_STATES",
    "SOURCE_STATUSES",
    "TERMS_STATUSES",
    "CatalogFixture",
    "CatalogReview",
    "CatalogSource",
    "CatalogTerms",
    "DeclaredFile",
    "DeskBlocker",
    "DeskRequest",
    "DeskReviewReport",
    "FixtureFile",
    "LocalImportConversion",
    "LocalImportFile",
    "LocalImportLock",
    "LocalImportReport",
    "LocalImportSource",
    "ProbeRecord",
    "SourceSummary",
    "build_desk_review_report",
    "default_fixture_directory",
    "load_catalog_fixture",
    "load_catalog_review",
    "load_local_import_lock",
    "render_report_json",
    "render_report_markdown",
    "sha256_bytes",
    "validate_local_import",
]
