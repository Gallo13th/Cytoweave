#!/usr/bin/env python3
"""Stage M-1 source lock v1 and preregistered literature-claim table.

Design authority: ``docs/design/stage-m-cell-state-multiomics.md`` §2
(data resources and licenses: DepMap Public 19Q4 v3, PRISM Repurposing 19Q4 v4,
CCLE RPPA not inherited/excluded) and §3 (preregistered literature claims with
``UNADJUDICATED`` when the drug is absent).  Supporting repository rules come
from ``docs/data-sources.md``.

The module owns three deliberately separated things:

1. **A strict source-lock schema v1** (``cytoweave.stage_m.source_lock/v1``).
   Every declared input records its URL, portal URL, figshare DOI, release,
   byte total, SHA-256, file type, row/column counts with explicit semantics,
   license/attribution, ``local_only`` and an explicit ``unverified`` field
   list.  A SHA-256 is *never* fabricated: it stays ``null`` (and is reported
   as unverified) until an opted-in download measures the bytes.  CCLE RPPA is
   carried as ``optional``/``excluded`` with an explicitly unverified license,
   because its license does not inherit from the DepMap Public release.
2. **A strict literature-claim table** (``cytoweave.stage_m.literature_claim_table/v1``).
   Claims are frozen before any fit and carry claim id, biomarker, alteration,
   drug/drug class, direction, PMID(s), citation checks, cancer context,
   required data columns and status.  A claim whose drug is absent from PRISM
   must be marked ``UNADJUDICATED`` -- never replaced by a "similar" drug.
3. **A deterministic offline checker** (``--check --offline``) for the committed
   synthetic fixture (``--fixture``) or the built-in declared template, plus
   explicitly opted-in acquisition helpers: ``--probe`` (bounded metadata-only
   HEAD/GET, writes nothing) and ``--download`` (writes only below a caller
   provided local directory outside this repository, verifies pinned
   bytes/SHA-256 and writes a digest receipt).  ``--build-lock`` re-pins
   downloaded bytes into a lock **offline**.

No network is ever used by default: module-level imports are network-free,
``urllib.request`` is imported lazily only inside the explicit opt-in paths,
and check/report/build paths are pure local file operations.  Nothing in this
tool opens a model/prediction/mechanism gate: Stage M-1 only fixes sources and
citations.

Run from the repository root::

    python3 tools/data/stage_m_sources.py --check --offline --fixture

    python3 tools/data/stage_m_sources.py --check --offline            # declared template

    python3 tools/data/stage_m_sources.py --probe --source depmap_public_19q4_v3

    python3 tools/data/stage_m_sources.py --download --ack-local-only \\
        --output "$HOME/aivc_data/stage_m_sources"

    python3 tools/data/stage_m_sources.py --build-lock \\
        --template "$HOME/aivc_data/stage_m_sources/source_lock.template.json" \\
        --download-dir "$HOME/aivc_data/stage_m_sources" \\
        --output "$HOME/aivc_data/stage_m_sources/source_lock.built.json"

Exit codes:

* ``0`` -- deterministic check/report ok, probe ok, download ok or local build ok;
* ``1`` -- byte/digest drift (fixture regeneration mismatch, pinned byte or
  SHA-256 mismatch of a local/downloaded file, claim-table digest drift);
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
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence, TextIO
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "stage_m_sources"
DESIGN_AUTHORITY = "docs/design/stage-m-cell-state-multiomics.md"

#: Verification date of the declared template (design §2 facts, 2026-12-11).
DECLARED_RETRIEVED_AT = "2026-12-11"

#: Schema identities.
SOURCE_LOCK_SCHEMA = "cytoweave.stage_m.source_lock/v1"
LOCK_SCHEMA_VERSION = 1
CLAIM_TABLE_SCHEMA = "cytoweave.stage_m.literature_claim_table/v1"
CLAIM_TABLE_VERSION = 1
SOURCE_FIXTURE_MANIFEST_SCHEMA = "cytoweave.stage_m.source_fixture_manifest/v1"
CHECK_REPORT_SCHEMA = "cytoweave.stage_m.source_check_report/v1"
PROBE_REPORT_SCHEMA = "cytoweave.stage_m.source_probe_report/v1"
DOWNLOAD_RECEIPT_SCHEMA = "cytoweave.stage_m.source_download_receipt/v1"
CLAIM_ADJUDICATION_SCHEMA = "cytoweave.stage_m.claim_drug_adjudication/v1"
CLI_OUTPUT_SCHEMA = "cytoweave.stage_m.sources_cli/v1"

#: Process exit codes.
EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_REFUSED = 2
EXIT_PROBE_FAILED = 3
EXIT_DOWNLOAD_FAILED = 4

#: Stage M scope: human cancer cell lines only (design §1/§2).
SPECIES_TAXA: tuple[int, ...] = (9606,)
ALLOWED_TAXA = frozenset(SPECIES_TAXA)

#: Source vocabulary.
LAYERS = frozenset({"depmap", "prism", "protein", "fixture"})
SOURCE_KINDS = frozenset({"portal_bundle", "data_file", "portal", "api_endpoint"})
BYTED_KINDS = frozenset({"portal_bundle", "data_file"})
LOCK_KINDS = frozenset({"declared_template", "synthetic_fixture", "locally_built"})
FILE_TYPES = frozenset(
    {
        "figshare_dataset_bundle",
        "csv_matrix",
        "csv_table",
        "tsv_matrix",
        "tsv_table",
        "tsv_annotation",
        "json_table",
    }
)

#: Availability vocabulary.  ``declared`` means the release/bytes/license were
#: fixed from the reviewed design §2 facts without any network probe and the
#: SHA-256 is deliberately unverified; ``synthetic`` marks committed
#: self-authored fixture bytes; ``not_attempted`` is an explicit "no claim".
AVAILABILITY_STATUSES = frozenset(
    {"available", "unreachable", "declared", "not_attempted", "synthetic"}
)
AVAILABILITY_METHODS = frozenset({"HEAD", "GET", "DECLARED", "SYNTHETIC", "NONE"})

LICENSE_STATUSES = frozenset({"verified", "unverified", "missing"})
REDISTRIBUTION_STATES = frozenset({"allowed", "not_allowed", "unknown"})

CLAIM_DIRECTIONS = frozenset({"sensitive", "resistant", "confounded"})
CLAIM_ROLES = frozenset(
    {"primary_positive", "conditional_positive", "negative_resistant", "confounder"}
)
CLAIM_STATUSES = frozenset({"unverified", "verified"})
CITATION_CHECKS = frozenset({"confirmed", "mismatch", "not_checked"})
DRUG_ABSENT_POLICIES = frozenset({"UNADJUDICATED"})
DRUG_SELECTIONS = frozenset({"first_available_listed_compound"})
ADJUDICATIONS = frozenset(
    {"PENDING_CLAIM_REVIEW", "UNADJUDICATED", "NOT_APPLICABLE"}
)

#: Data columns a claim may require from Stage M-2 views.
COLUMN_VOCABULARY = frozenset(
    {
        "depmap_id",
        "cell_line",
        "gene",
        "rna_expression",
        "mutation_hotspot",
        "mutation_any",
        "fusion_annotation",
        "cn_gene_level",
        "drug",
        "prism_compound",
        "prism_response",
        "tissue_or_lineage",
        "lineage",
        "cancer_context",
    }
)

FIXTURE_FILE_ROLES = frozenset(
    {"documentation", "synthetic_source_bytes", "source_lock", "literature_claims"}
)

MAX_LOCK_BYTES = 2 * 1024 * 1024
MAX_CLAIM_TABLE_BYTES = 512 * 1024
MAX_FIXTURE_FILE_BYTES = 128 * 1024

#: Network-capable modules that may never be imported at module top level.
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "http.client", "urllib.request", "ftplib", "requests", "aiohttp"}
)

#: Metadata probing is limited to the reviewed Stage M hosts and HTTPS only.
PROBE_ALLOWED_HOSTS = (
    "figshare.com",
    "ndownloader.figshare.com",
    "api.figshare.com",
    "depmap.org",
    "www.depmap.org",
)
DEFAULT_PROBE_TIMEOUT = 5.0
MAX_PROBE_TIMEOUT_SECONDS = 30.0
DEFAULT_PROBE_MAX_BYTES = 64 * 1024
MAX_PROBE_MAX_BYTES = 1024 * 1024

#: Download caps.  DepMap Public 19Q4 v3 is 6,759,579,658 B in total, so the
#: defaults must exceed that while still bounding a runaway transport.
DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 16 * 1024 * 1024 * 1024
MAX_FILE_BYTES_CAP = 16 * 1024 * 1024 * 1024


class SourceLockError(Exception):
    """Strict schema, byte/digest or policy failure with machine diagnostics."""

    def __init__(
        self,
        diagnostics: Sequence[Mapping[str, str]],
        *,
        message: str,
        exit_code: int = EXIT_REFUSED,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code
        self.diagnostics: list[dict[str, str]] = [
            {"path": str(item.get("path", "$")), "code": str(item.get("code", "invalid")), "message": str(item.get("message", ""))}
            for item in diagnostics
        ]

    def codes(self) -> set[str]:
        return {item["code"] for item in self.diagnostics}


class ClaimTableError(SourceLockError):
    """Strict claim-table schema or preregistration violation."""


def _fail(errors: list[dict[str, str]], path: str, code: str, message: str) -> None:
    errors.append({"path": path, "code": code, "message": message})


def _raise_if(
    errors: Sequence[Mapping[str, str]],
    *,
    message: str,
    exit_code: int = EXIT_REFUSED,
) -> None:
    if errors:
        raise SourceLockError(errors, message=message, exit_code=exit_code)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,80}$")
_CLAIM_ID_RE = re.compile(r"^[a-z][a-z0-9_]{3,80}$")
_PMID_RE = re.compile(r"^\d{7,9}$")
_FIGSHARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[A-Za-z0-9._/()\-]+$")
_COUNT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _is_valid_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _is_valid_pmid(value: Any) -> bool:
    return isinstance(value, str) and bool(_PMID_RE.match(value))


def _is_absolute_url(value: Any, *, schemes: Iterable[str] = ("https",)) -> bool:
    if not isinstance(value, str):
        return False
    parts = urlsplit(value)
    if parts.scheme not in schemes or not parts.netloc:
        return False
    if parts.scheme == "fixture":
        return parts.path.startswith("/") and ".." not in parts.path
    return bool(parts.hostname)


def _is_safe_relative_name(value: Any) -> bool:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        return False
    if "/" in value or "\\" in value:
        return False
    return not value.startswith(".")


def _require_mapping(value: Any, path: str, errors: list[dict[str, str]]) -> bool:
    if not isinstance(value, Mapping):
        _fail(errors, path, "invalid_value", "must be a JSON object")
        return False
    return True


def _require_list(value: Any, path: str, errors: list[dict[str, str]]) -> bool:
    if not isinstance(value, list):
        _fail(errors, path, "invalid_value", "must be a JSON array")
        return False
    return True


def _check_keys(
    value: Mapping[str, Any],
    expected: frozenset[str],
    path: str,
    errors: list[dict[str, str]],
) -> None:
    for key in sorted(set(value) - expected):
        _fail(errors, f"{path}.{key}" if path else key, "unknown_field", "field is not part of the schema")
    for key in sorted(expected - set(value)):
        _fail(errors, f"{path}.{key}" if path else key, "missing_field", "required field is absent")


def _require_text(
    value: Any,
    path: str,
    errors: list[dict[str, str]],
    *,
    pattern: re.Pattern[str] | None = None,
) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(errors, path, "invalid_value", "must be a non-empty string")
        return
    if pattern is not None and not pattern.match(value):
        _fail(errors, path, "invalid_value", f"must match {pattern.pattern!r}")


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(ancestor).resolve())
    except ValueError:
        return False
    return True


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Schema v1: fixed vocabularies, pinned facts and policy

#: Pinned facts from design §2.  These numbers are the machine-checkable form of
#: the reviewed release statement: the checker rejects any edit that silently
#: "upgrades" a release, byte total, matrix shape or license.
PINNED_COUNTS: dict[str, int] = {
    "depmap_public_19q4_v3_bytes": 6759579658,
    "depmap_rna_cell_lines": 1249,
    "depmap_rna_genes": 19144,
    "depmap_copy_number_cell_lines": 1682,
    "depmap_copy_number_genes": 27639,
    "depmap_mutation_cell_lines": 1666,
    "depmap_mutation_genes": 18798,
    "prism_repurposing_19q4_v4_bytes": 1010555140,
    "prism_repurposing_compounds": 1448,
    "prism_repurposing_models_max": 489,
    "ccle_rppa_cell_lines": 899,
    "ccle_rppa_proteins": 214,
    "literature_claims": 7,
}

#: Per-source facts fixed by design §2.  ``counts`` is compared for equality.
REQUIRED_SOURCE_IDS: tuple[str, ...] = (
    "depmap_public_19q4_v3",
    "depmap_rna_expression",
    "depmap_copy_number",
    "depmap_mutation",
    "prism_repurposing_19q4_v4",
    "ccle_rppa_19q4",
)

REQUIRED_SOURCE_FACTS: dict[str, dict[str, Any]] = {
    "depmap_public_19q4_v3": {
        "layer": "depmap",
        "kind": "portal_bundle",
        "release": "DepMap Public 19Q4 v3",
        "file_type": "figshare_dataset_bundle",
        "bytes": 6759579658,
        "figshare_doi": "10.6084/m9.figshare.11384241.v3",
        "portal_url": "https://depmap.org/portal/",
        "counts": {"stage_m_omics_matrices": 3},
        "license_id": "CC-BY-4.0",
        "local_only": True,
        "optional": False,
        "excluded": False,
        "bundle_source_id": None,
    },
    "depmap_rna_expression": {
        "layer": "depmap",
        "kind": "data_file",
        "release": "DepMap Public 19Q4 v3 / CCLE_expression",
        "file_type": "csv_matrix",
        "figshare_doi": "10.6084/m9.figshare.11384241.v3",
        "portal_url": "https://depmap.org/portal/",
        "counts": {"cell_lines": 1249, "genes": 19144},
        "license_id": "CC-BY-4.0",
        "local_only": True,
        "optional": False,
        "excluded": False,
        "bundle_source_id": "depmap_public_19q4_v3",
    },
    "depmap_copy_number": {
        "layer": "depmap",
        "kind": "data_file",
        "release": "DepMap Public 19Q4 v3 / CCLE_gene_cn",
        "file_type": "csv_matrix",
        "figshare_doi": "10.6084/m9.figshare.11384241.v3",
        "portal_url": "https://depmap.org/portal/",
        "counts": {"cell_lines": 1682, "genes": 27639},
        "license_id": "CC-BY-4.0",
        "local_only": True,
        "optional": False,
        "excluded": False,
        "bundle_source_id": "depmap_public_19q4_v3",
    },
    "depmap_mutation": {
        "layer": "depmap",
        "kind": "data_file",
        "release": "DepMap Public 19Q4 v3 / CCLE_mutations",
        "file_type": "csv_matrix",
        "figshare_doi": "10.6084/m9.figshare.11384241.v3",
        "portal_url": "https://depmap.org/portal/",
        "counts": {"cell_lines": 1666, "genes": 18798},
        "license_id": "CC-BY-4.0",
        "local_only": True,
        "optional": False,
        "excluded": False,
        "bundle_source_id": "depmap_public_19q4_v3",
    },
    "prism_repurposing_19q4_v4": {
        "layer": "prism",
        "kind": "portal_bundle",
        "release": "PRISM Repurposing 19Q4 v4",
        "file_type": "figshare_dataset_bundle",
        "bytes": 1010555140,
        "figshare_doi": "10.6084/m9.figshare.9393293.v4",
        "portal_url": "https://depmap.org/portal/prism/",
        "counts": {"compounds": 1448, "models_max": 489},
        "license_id": "CC-BY-4.0",
        "local_only": True,
        "optional": False,
        "excluded": False,
        "bundle_source_id": None,
    },
    "ccle_rppa_19q4": {
        "layer": "protein",
        "kind": "data_file",
        "release": "CCLE RPPA 19Q4 (not part of the 19Q4 Public figshare fileset)",
        "file_type": "csv_matrix",
        "figshare_doi": None,
        "portal_url": "https://depmap.org/portal/",
        "counts": {"cell_lines": 899, "proteins": 214},
        "license_id": None,
        "local_only": True,
        "optional": True,
        "excluded": True,
        "bundle_source_id": None,
    },
}

#: Required preregistered claims (design §3).  A claim table must contain exactly
#: this id set; ``required_supporting_pmids`` pins the citations quoted by the
#: accepted task/design text (including the two that are flagged as mismatches
#: below rather than silently replaced).
REQUIRED_CLAIMS: dict[str, dict[str, Any]] = {
    "m_braf_v600e_braf_inhibitor": {
        "biomarker": "BRAF",
        "alteration": "V600E",
        "direction": "sensitive",
        "role": "primary_positive",
        "pmid": "21639808",
    },
    "m_braf_v600e_mek_inhibitor": {
        "biomarker": "BRAF",
        "alteration": "V600E",
        "direction": "sensitive",
        "role": "primary_positive",
        "pmid": "22663011",
        "required_supporting_pmids": ["21639808"],
    },
    "m_egfr_activating_mutation_egfr_tki": {
        "biomarker": "EGFR",
        "alteration": "activating_mutation",
        "direction": "sensitive",
        "role": "primary_positive",
        "pmid": "15118073",
        "required_supporting_pmids": ["15118113"],
    },
    "m_erbb2_amplification_her2_inhibitor": {
        "biomarker": "ERBB2",
        "alteration": "amplification",
        "direction": "sensitive",
        "role": "conditional_positive",
        "pmid": "11248153",
    },
    "m_kras_mutation_mek_inhibitor_resistance": {
        "biomarker": "KRAS",
        "alteration": "hotspot_mutation",
        "direction": "resistant",
        "role": "negative_resistant",
        "pmid": "23714689",
    },
    "m_alk_fusion_alk_inhibitor": {
        "biomarker": "ALK",
        "alteration": "fusion",
        "direction": "sensitive",
        "role": "conditional_positive",
        "pmid": "20979469",
    },
    "m_tissue_lineage_confounder": {
        "biomarker": "lineage",
        "alteration": "none",
        "direction": "confounded",
        "role": "confounder",
        "pmid": None,
    },
}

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
        "claim_table_sha256",
        "policy",
        "counts",
        "unverified",
        "sources",
    }
)

_SOURCE_KEYS = frozenset(
    {
        "source_id",
        "layer",
        "kind",
        "name",
        "url",
        "download_urls",
        "portal_url",
        "figshare_doi",
        "release",
        "file_type",
        "bytes",
        "sha256",
        "counts",
        "counts_semantics",
        "bundle_source_id",
        "license",
        "availability",
        "optional",
        "excluded",
        "local_only",
        "unverified",
        "notes",
    }
)

_LICENSE_KEYS = frozenset({"status", "id", "uri", "attribution", "redistribution", "basis", "scope"})
_AVAILABILITY_KEYS = frozenset({"status", "method", "checked_at", "http_status", "note"})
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
        "sha_unverified_until_download",
        "unknown_license_forces_local_only",
        "redistribution_requires_verified_license",
        "rppa_license_not_inherited",
        "no_cross_resource_stitching",
        "literature_claims_preregistered",
    }
)
_POLICY_REQUIRED_TRUE = (
    "network_requires_explicit_flag",
    "offline_check_deterministic",
    "full_data_local_only",
    "no_fabricated_bytes",
    "no_fabricated_licenses",
    "unverified_fields_explicit",
    "sha_unverified_until_download",
    "unknown_license_forces_local_only",
    "redistribution_requires_verified_license",
    "rppa_license_not_inherited",
    "no_cross_resource_stitching",
    "literature_claims_preregistered",
)

_CLAIM_TABLE_KEYS = frozenset(
    {
        "schema",
        "schema_version",
        "table_id",
        "design_authority",
        "frozen_at",
        "vocabularies",
        "policy",
        "counts",
        "claims",
    }
)
_CLAIM_TABLE_VOCABULARY_KEYS = frozenset(
    {"direction", "role", "status", "citation_check", "drug_absent_policy", "adjudication"}
)
_CLAIM_POLICY_KEYS = frozenset(
    {
        "preregistered_before_fit",
        "post_hoc_additions_forbidden",
        "literature_claims_are_not_training_labels",
        "unadjudicated_when_drug_absent",
        "no_drug_substitution",
        "tissue_confounder_mandatory",
        "citation_check_before_scoring",
    }
)
_CLAIM_POLICY_REQUIRED_TRUE = tuple(sorted(_CLAIM_POLICY_KEYS))
_CLAIM_KEYS = frozenset(
    {
        "claim_id",
        "biomarker",
        "alteration",
        "drug",
        "drug_class",
        "direction",
        "pmid",
        "supporting_pmids",
        "citation_checks",
        "prism_drug_names",
        "drug_selection",
        "cancer_context",
        "lineage_scope",
        "required_columns",
        "role",
        "status",
        "drug_absent_policy",
        "notes",
    }
)
_CITATION_CHECK_KEYS = frozenset({"pmid", "check", "verified_pmid", "note"})

#: Fields whose ``null`` value must be listed in a source's ``unverified`` list.
_NULLABLE_SOURCE_FIELDS: tuple[str, ...] = (
    "portal_url",
    "figshare_doi",
    "release",
    "bytes",
    "sha256",
)


# ---------------------------------------------------------------------------
# Schema v1: nested object validation


def _validate_license(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _LICENSE_KEYS, path, errors)
    status = value.get("status")
    if status not in LICENSE_STATUSES:
        _fail(errors, f"{path}.status", "invalid_value", f"must be one of {sorted(LICENSE_STATUSES)}")
        return
    redistribution = value.get("redistribution")
    if redistribution not in REDISTRIBUTION_STATES:
        _fail(errors, f"{path}.redistribution", "invalid_value", f"must be one of {sorted(REDISTRIBUTION_STATES)}")
    for field in ("id", "uri", "attribution", "basis", "scope"):
        field_value = value.get(field)
        if field_value is not None and not isinstance(field_value, str):
            _fail(errors, f"{path}.{field}", "invalid_value", "must be a string or null")
    if status == "verified":
        _require_text(value.get("id"), f"{path}.id", errors)
        _require_text(value.get("attribution"), f"{path}.attribution", errors)
        _require_text(value.get("basis"), f"{path}.basis", errors)
        _require_text(value.get("scope"), f"{path}.scope", errors)
        if not _is_absolute_url(value.get("uri"), schemes=("https",)):
            _fail(errors, f"{path}.uri", "invalid_value", "must be an absolute https license URL")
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


def _validate_availability(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _AVAILABILITY_KEYS, path, errors)
    status = value.get("status")
    if status not in AVAILABILITY_STATUSES:
        _fail(errors, f"{path}.status", "invalid_value", f"must be one of {sorted(AVAILABILITY_STATUSES)}")
        return
    method = value.get("method")
    if method not in AVAILABILITY_METHODS:
        _fail(errors, f"{path}.method", "invalid_value", f"must be one of {sorted(AVAILABILITY_METHODS)}")
    checked_at = value.get("checked_at")
    if checked_at is not None and not _is_valid_date(checked_at):
        _fail(errors, f"{path}.checked_at", "invalid_value", "must be a YYYY-MM-DD date or null")
    http_status = value.get("http_status")
    if http_status is not None:
        if not isinstance(http_status, int) or isinstance(http_status, bool) or not 100 <= http_status <= 599:
            _fail(errors, f"{path}.http_status", "invalid_value", "must be an HTTP status code or null")
    _require_text(value.get("note"), f"{path}.note", errors)

    if status == "synthetic":
        if method != "SYNTHETIC":
            _fail(errors, f"{path}.method", "availability_contradiction", "a synthetic source must use method=SYNTHETIC")
        if checked_at is None:
            _fail(
                errors,
                f"{path}.checked_at",
                "availability_contradiction",
                "a synthetic source must record the fixture creation date",
            )
        if http_status is not None:
            _fail(errors, f"{path}.http_status", "availability_contradiction", "a synthetic source has no HTTP status")
    elif status == "declared":
        if method != "DECLARED":
            _fail(errors, f"{path}.method", "availability_contradiction", "a declared source must use method=DECLARED")
        if checked_at is None:
            _fail(
                errors,
                f"{path}.checked_at",
                "availability_contradiction",
                "a declared source must record the declaration/verification date",
            )
        if http_status is not None:
            _fail(
                errors,
                f"{path}.http_status",
                "availability_contradiction",
                "a declared source was not probed and has no HTTP status",
            )
    elif status == "not_attempted":
        if method != "NONE":
            _fail(errors, f"{path}.method", "availability_contradiction", "not_attempted must use method=NONE")
        if checked_at is not None or http_status is not None:
            _fail(
                errors,
                f"{path}.checked_at",
                "availability_contradiction",
                "not_attempted may not claim a verification date or HTTP status",
            )
    elif status == "available":
        if method not in {"HEAD", "GET"}:
            _fail(errors, f"{path}.method", "availability_contradiction", "an available source needs a real HEAD/GET")
        if checked_at is None:
            _fail(errors, f"{path}.checked_at", "availability_contradiction", "an available source needs a check date")
        if not isinstance(http_status, int) or not 200 <= http_status <= 399:
            _fail(
                errors,
                f"{path}.http_status",
                "availability_contradiction",
                "an available source needs a successful 2xx/3xx HTTP status",
            )
    else:  # unreachable
        if method not in {"HEAD", "GET"}:
            _fail(errors, f"{path}.method", "availability_contradiction", "an unreachable source needs a real HEAD/GET")
        if checked_at is None:
            _fail(errors, f"{path}.checked_at", "availability_contradiction", "an outage must record the check date")
        if not isinstance(http_status, int) or 200 <= http_status <= 399:
            _fail(
                errors,
                f"{path}.http_status",
                "availability_contradiction",
                "an unreachable source needs a non-success HTTP status",
            )


def _validate_policy(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _POLICY_KEYS, path, errors)
    if value.get("network_default") is not False:
        _fail(errors, f"{path}.network_default", "policy_violation", "Stage M-1 must never use the network by default")
    for flag in _POLICY_REQUIRED_TRUE:
        if value.get(flag) is not True:
            _fail(errors, f"{path}.{flag}", "policy_violation", "Stage M-1 requires this invariant to be true")
    payload = value.get("repository_payload")
    if _require_list(payload, f"{path}.repository_payload", errors):
        if not payload:
            _fail(errors, f"{path}.repository_payload", "invalid_value", "must list the repository payload entries")
        for index, item in enumerate(payload):
            _require_text(item, f"{path}.repository_payload[{index}]", errors)


def _validate_counts(value: Any, path: str, errors: list[dict[str, str]]) -> None:
    if not _require_mapping(value, path, errors):
        return
    if not value:
        _fail(errors, path, "invalid_value", "counts must declare at least one entry")
    for key, item in value.items():
        if not isinstance(key, str) or not _COUNT_KEY_RE.match(key):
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


def _validate_counts_semantics(
    counts: Any,
    semantics: Any,
    path: str,
    errors: list[dict[str, str]],
) -> None:
    if not _require_mapping(semantics, path, errors):
        return
    if not isinstance(counts, Mapping):
        return
    for key in sorted(set(semantics) - set(counts)):
        _fail(errors, f"{path}.{key}", "invalid_value", "counts_semantics declares a key absent from counts")
    for key in sorted(set(counts) - set(semantics)):
        _fail(errors, f"{path}.{key}", "counts_semantics_required", "every count needs explicit semantics")
    for key, text in semantics.items():
        _require_text(text, f"{path}.{key}", errors)


def _derived_unverified(source: Mapping[str, Any]) -> list[str]:
    fields = [field for field in _NULLABLE_SOURCE_FIELDS if source.get(field) is None]
    license_value = source.get("license")
    if not isinstance(license_value, Mapping) or license_value.get("status") != "verified":
        fields.append("license")
    return sorted(fields)


def _check_source_facts(source: Mapping[str, Any], path: str, errors: list[dict[str, str]]) -> None:
    source_id = source.get("source_id")
    facts = REQUIRED_SOURCE_FACTS.get(source_id) if isinstance(source_id, str) else None
    if facts is None:
        return
    for key, expected in facts.items():
        if key == "license_id":
            license_value = source.get("license")
            actual = license_value.get("id") if isinstance(license_value, Mapping) else None
            if actual != expected:
                _fail(errors, f"{path}.license.id", "pinned_fact_mismatch", f"must stay {expected!r} for {source_id}")
            continue
        actual = source.get(key)
        if actual != expected:
            _fail(
                errors,
                f"{path}.{key}",
                "pinned_fact_mismatch",
                f"{source_id} may not silently change: expected {expected!r}, got {actual!r}",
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
    _require_text(value.get("notes"), f"{path}.notes", errors)
    if value.get("file_type") not in FILE_TYPES:
        _fail(errors, f"{path}.file_type", "invalid_value", f"must be one of {sorted(FILE_TYPES)}")

    availability = value.get("availability")
    _validate_availability(availability, f"{path}.availability", errors)
    availability_status = availability.get("status") if isinstance(availability, Mapping) else None

    url = value.get("url")
    if availability_status == "synthetic":
        if not _is_absolute_url(url, schemes=("fixture",)):
            _fail(errors, f"{path}.url", "invalid_value", "a synthetic source must use a fixture:// URL")
    elif not _is_absolute_url(url, schemes=("https",)):
        _fail(errors, f"{path}.url", "invalid_value", "must be an absolute https URL")

    download_urls = value.get("download_urls")
    if _require_list(download_urls, f"{path}.download_urls", errors):
        seen_urls: set[str] = set()
        for position, item in enumerate(download_urls):
            if not _is_absolute_url(item, schemes=("https",)):
                _fail(errors, f"{path}.download_urls[{position}]", "invalid_value", "must be an absolute https URL")
            elif item in seen_urls:
                _fail(errors, f"{path}.download_urls[{position}]", "duplicate", "download URL is duplicated")
            else:
                seen_urls.add(item)
        if availability_status == "synthetic" and download_urls:
            _fail(
                errors,
                f"{path}.download_urls",
                "availability_contradiction",
                "a synthetic source cannot declare network download URLs",
            )

    portal_url = value.get("portal_url")
    if portal_url is not None and not _is_absolute_url(portal_url, schemes=("https",)):
        _fail(errors, f"{path}.portal_url", "invalid_value", "must be an absolute https URL or null")
    figshare_doi = value.get("figshare_doi")
    if figshare_doi is not None:
        if not isinstance(figshare_doi, str) or not _FIGSHARE_DOI_RE.match(figshare_doi) or "figshare" not in figshare_doi:
            _fail(errors, f"{path}.figshare_doi", "invalid_value", "must be a figshare DOI like 10.6084/m9.figshare.<id>.v<n> or null")
    release = value.get("release")
    if release is not None and (not isinstance(release, str) or not release.strip()):
        _fail(errors, f"{path}.release", "invalid_value", "must be a non-empty release string or null")

    nbytes = value.get("bytes")
    if nbytes is not None and (not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0):
        _fail(errors, f"{path}.bytes", "invalid_value", "must be a positive integer or null")
    digest = value.get("sha256")
    if digest is not None:
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            _fail(errors, f"{path}.sha256", "invalid_value", "must be a lowercase 64-character hex SHA-256 or null")
        elif availability_status not in {"available", "synthetic"}:
            _fail(
                errors,
                f"{path}.sha256",
                "sha256_unverified",
                "a SHA-256 may only be pinned for an available/synthetic source; it stays null until a download",
            )

    if availability_status == "synthetic":
        if lock_kind != "synthetic_fixture":
            _fail(errors, f"{path}.availability.status", "synthetic_source_forbidden", "synthetic sources exist only in the fixture")
        if nbytes is None:
            _fail(errors, f"{path}.bytes", "availability_contradiction", "a synthetic byte source must declare bytes")
        if digest is None:
            _fail(errors, f"{path}.sha256", "availability_contradiction", "a synthetic byte source must pin a SHA-256")
    elif availability_status == "declared":
        if digest is not None:
            _fail(
                errors,
                f"{path}.sha256",
                "sha256_unverified",
                "a declared source keeps SHA-256=null until an opted-in download measures it",
            )
    elif availability_status == "available" and kind in BYTED_KINDS and nbytes is None:
        _fail(errors, f"{path}.bytes", "availability_contradiction", "an available data source must declare bytes")

    counts = value.get("counts")
    _validate_counts(counts, f"{path}.counts", errors)
    _validate_counts_semantics(counts, value.get("counts_semantics"), f"{path}.counts_semantics", errors)

    bundle_source_id = value.get("bundle_source_id")
    if bundle_source_id is not None:
        _require_text(bundle_source_id, f"{path}.bundle_source_id", errors, pattern=_SOURCE_ID_RE)
        if bundle_source_id == source_id:
            _fail(errors, f"{path}.bundle_source_id", "invalid_value", "a source cannot bundle itself")

    license_value = value.get("license")
    _validate_license(license_value, f"{path}.license", errors)
    license_status = license_value.get("status") if isinstance(license_value, Mapping) else None
    redistribution = license_value.get("redistribution") if isinstance(license_value, Mapping) else None

    optional = value.get("optional")
    excluded = value.get("excluded")
    local_only = value.get("local_only")
    for field, flag in (("optional", optional), ("excluded", excluded), ("local_only", local_only)):
        if not isinstance(flag, bool):
            _fail(errors, f"{path}.{field}", "invalid_value", "must be a boolean")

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
    if excluded is True:
        if optional is not True:
            _fail(errors, f"{path}.optional", "policy_violation", "an excluded source must also be optional")
        if local_only is not True:
            _fail(errors, f"{path}.local_only", "policy_violation", "an excluded source must stay local_only")
        if digest is not None:
            _fail(errors, f"{path}.sha256", "policy_violation", "an excluded source may not pin a SHA-256")
        if download_urls:
            _fail(errors, f"{path}.download_urls", "policy_violation", "an excluded source must not be downloadable")
        if availability_status not in {"not_attempted", "declared"}:
            _fail(
                errors,
                f"{path}.availability.status",
                "policy_violation",
                "an excluded source must remain not_attempted/declared (phase-1 exclusion)",
            )

    declared_unverified = value.get("unverified")
    if _require_list(declared_unverified, f"{path}.unverified", errors):
        for position, item in enumerate(declared_unverified):
            if not isinstance(item, str) or not item.strip():
                _fail(errors, f"{path}.unverified[{position}]", "invalid_value", "must be a non-empty string")
        if list(declared_unverified) != sorted(declared_unverified):
            _fail(errors, f"{path}.unverified", "invalid_value", "unverified fields must be sorted for determinism")
        if len(set(declared_unverified)) != len(declared_unverified):
            _fail(errors, f"{path}.unverified", "duplicate", "unverified fields must be unique")
        expected = _derived_unverified(value)
        if sorted(declared_unverified) != expected:
            _fail(
                errors,
                f"{path}.unverified",
                "unverified_mismatch",
                f"declared unverified fields must exactly match the null/unverified fields: {expected}",
            )

    _check_source_facts(value, path, errors)
    return value


# ---------------------------------------------------------------------------
# Schema v1: lock validation


def validate_source_lock(
    payload: Any,
    *,
    lock_kind: str | None = None,
) -> dict[str, Any]:
    """Validate a parsed Stage M-1 source lock against schema v1.

    Raises :class:`SourceLockError` with machine-readable diagnostics.  Never
    reads the network.  Committed fixture bytes are bound by the fixture
    manifest and verified by :func:`load_fixture_lock`.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(payload, Mapping):
        raise SourceLockError(
            [{"path": "$", "code": "invalid_value", "message": "the lock root must be a JSON object"}],
            message="Stage M-1 source lock is not a JSON object.",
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
    _require_text(payload.get("lock_id"), "lock_id", errors, pattern=_SOURCE_ID_RE)
    if payload.get("design_authority") != DESIGN_AUTHORITY:
        _fail(errors, "design_authority", "invalid_value", f"must reference {DESIGN_AUTHORITY!r}")
    if not _is_valid_date(payload.get("retrieved_at")):
        _fail(errors, "retrieved_at", "invalid_value", "must be a YYYY-MM-DD date")
    template_sha = payload.get("template_sha256")
    if template_sha is not None and (not isinstance(template_sha, str) or not _SHA256_RE.match(template_sha)):
        _fail(errors, "template_sha256", "invalid_value", "must be a lowercase SHA-256 or null")

    taxa = payload.get("species_taxa")
    if _require_list(taxa, "species_taxa", errors):
        if taxa != list(SPECIES_TAXA):
            _fail(
                errors,
                "species_taxa",
                "taxon_not_allowed",
                f"Stage M covers human cancer cell lines only; species_taxa must be {list(SPECIES_TAXA)}",
            )

    claim_sha = payload.get("claim_table_sha256")
    if not isinstance(claim_sha, str) or not _SHA256_RE.match(claim_sha):
        _fail(errors, "claim_table_sha256", "invalid_value", "must be a lowercase SHA-256 binding the claim table")

    _validate_policy(payload.get("policy"), "policy", errors)

    counts = payload.get("counts")
    _validate_counts(counts, "counts", errors)
    if isinstance(counts, Mapping) and dict(counts) != PINNED_COUNTS:
        _fail(
            errors,
            "counts",
            "pinned_fact_mismatch",
            "the lock counts must equal the reviewed design §2 numbers; releases may not silently change",
        )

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
    validated_sources: list[Mapping[str, Any]] = []
    if _require_list(sources, "sources", errors):
        if not sources:
            _fail(errors, "sources", "invalid_value", "at least one source is required")
        seen_ids: set[str] = set()
        for index, source in enumerate(sources):
            validated = _validate_source(index, source, lock_kind=actual_kind or "", errors=errors)
            if isinstance(validated, Mapping):
                validated_sources.append(validated)
                source_id = validated.get("source_id")
                if isinstance(source_id, str):
                    if source_id in seen_ids:
                        _fail(errors, f"sources[{index}].source_id", "duplicate", "source_id must be unique")
                    seen_ids.add(source_id)
        by_id = {source.get("source_id"): source for source in validated_sources}
        missing = [source_id for source_id in REQUIRED_SOURCE_IDS if source_id not in seen_ids]
        for source_id in missing:
            _fail(errors, "sources", "missing_source", f"required Stage M-1 source {source_id!r} is absent")
        for source_id in sorted(seen_ids - set(REQUIRED_SOURCE_IDS)):
            if not source_id.startswith("synthetic_"):
                _fail(
                    errors,
                    f"sources.{source_id}",
                    "source_not_declared",
                    "only the six design §2 sources plus synthetic fixture samples are in scope",
                )
            elif actual_kind != "synthetic_fixture":
                _fail(
                    errors,
                    f"sources.{source_id}",
                    "synthetic_source_forbidden",
                    "synthetic sample sources exist only in the committed fixture lock",
                )
        for source in validated_sources:
            bundle_source_id = source.get("bundle_source_id")
            if not isinstance(bundle_source_id, str):
                continue
            bundle = by_id.get(bundle_source_id)
            if bundle is None:
                _fail(
                    errors,
                    f"sources.{source.get('source_id')}.bundle_source_id",
                    "invalid_value",
                    "bundle_source_id does not reference a declared source",
                )
            elif bundle.get("kind") != "portal_bundle":
                _fail(
                    errors,
                    f"sources.{source.get('source_id')}.bundle_source_id",
                    "invalid_value",
                    "bundle_source_id must reference a portal_bundle source",
                )
            elif bundle.get("bundle_source_id") is not None:
                _fail(
                    errors,
                    f"sources.{source.get('source_id')}.bundle_source_id",
                    "invalid_value",
                    "nested bundles are not allowed",
                )
    if actual_kind == "synthetic_fixture" and isinstance(sources, list):
        if not any(
            isinstance(source, Mapping) and source.get("availability", {}).get("status") == "synthetic"
            for source in sources
        ):
            _fail(
                errors,
                "sources",
                "fixture_file_required",
                "a synthetic fixture lock must bind at least one self-authored sample source",
            )

    _raise_if(errors, message="Stage M-1 source lock failed strict schema v1 validation.")
    lock = dict(payload)
    return lock


# ---------------------------------------------------------------------------
# Claim table: validation


def _validate_citation_check(
    value: Any,
    path: str,
    errors: list[dict[str, str]],
) -> None:
    if not _require_mapping(value, path, errors):
        return
    _check_keys(value, _CITATION_CHECK_KEYS, path, errors)
    pmid = value.get("pmid")
    if not _is_valid_pmid(pmid):
        _fail(errors, f"{path}.pmid", "invalid_value", "must be a numeric PMID string")
    check = value.get("check")
    if check not in CITATION_CHECKS:
        _fail(errors, f"{path}.check", "invalid_value", f"must be one of {sorted(CITATION_CHECKS)}")
        return
    verified_pmid = value.get("verified_pmid")
    if check == "confirmed":
        if verified_pmid != pmid:
            _fail(
                errors,
                f"{path}.verified_pmid",
                "citation_mismatch",
                "a confirmed citation must resolve to the same PMID",
            )
    elif check == "mismatch":
        if not _is_valid_pmid(verified_pmid) or verified_pmid == pmid:
            _fail(
                errors,
                f"{path}.verified_pmid",
                "citation_mismatch",
                "a mismatched citation must record the different, verified replacement PMID",
            )
    else:
        if verified_pmid is not None:
            _fail(errors, f"{path}.verified_pmid", "invalid_value", "an unchecked citation has no verified PMID")
    _require_text(value.get("note"), f"{path}.note", errors)


def _validate_claim(claim: Mapping[str, Any], path: str, errors: list[dict[str, str]]) -> None:
    _check_keys(claim, _CLAIM_KEYS, path, errors)
    _require_text(claim.get("claim_id"), f"{path}.claim_id", errors, pattern=_CLAIM_ID_RE)
    _require_text(claim.get("biomarker"), f"{path}.biomarker", errors)
    _require_text(claim.get("alteration"), f"{path}.alteration", errors)
    _require_text(claim.get("cancer_context"), f"{path}.cancer_context", errors)
    _require_text(claim.get("notes"), f"{path}.notes", errors)

    direction = claim.get("direction")
    if direction not in CLAIM_DIRECTIONS:
        _fail(errors, f"{path}.direction", "invalid_value", f"must be one of {sorted(CLAIM_DIRECTIONS)}")
    role = claim.get("role")
    if role not in CLAIM_ROLES:
        _fail(errors, f"{path}.role", "invalid_value", f"must be one of {sorted(CLAIM_ROLES)}")
    status = claim.get("status")
    if status not in CLAIM_STATUSES:
        _fail(errors, f"{path}.status", "invalid_value", f"must be one of {sorted(CLAIM_STATUSES)}")

    if role == "confounder":
        if direction != "confounded":
            _fail(errors, f"{path}.direction", "claim_direction_mismatch", "a confounder claim must use direction=confounded")
        if claim.get("drug") is not None or claim.get("drug_class") is not None:
            _fail(errors, f"{path}.drug", "invalid_value", "a confounder claim has no drug or drug class")
        if claim.get("drug_selection") is not None:
            _fail(errors, f"{path}.drug_selection", "invalid_value", "a confounder claim selects no drug")
        if claim.get("drug_absent_policy") is not None:
            _fail(errors, f"{path}.drug_absent_policy", "invalid_value", "a confounder claim has no drug-absence policy")
        if claim.get("pmid") is not None or claim.get("supporting_pmids"):
            _fail(errors, f"{path}.pmid", "invalid_value", "a design-level confounder cites no PMIDs")
        if claim.get("prism_drug_names"):
            _fail(errors, f"{path}.prism_drug_names", "invalid_value", "a confounder claim names no PRISM drugs")
    elif direction == "confounded":
        _fail(errors, f"{path}.direction", "claim_direction_mismatch", "only the tissue/lineage confounder may use direction=confounded")
    else:
        _require_text(claim.get("drug"), f"{path}.drug", errors)
        _require_text(claim.get("drug_class"), f"{path}.drug_class", errors)
        if direction == "resistant" and role != "negative_resistant":
            _fail(errors, f"{path}.role", "claim_direction_mismatch", "a resistant claim must use role=negative_resistant")
        if role == "negative_resistant" and direction != "resistant":
            _fail(errors, f"{path}.direction", "claim_direction_mismatch", "role=negative_resistant requires direction=resistant")
        if claim.get("drug_selection") not in DRUG_SELECTIONS:
            _fail(
                errors,
                f"{path}.drug_selection",
                "invalid_value",
                f"must be one of {sorted(DRUG_SELECTIONS)} for a drug claim",
            )
        if claim.get("drug_absent_policy") not in DRUG_ABSENT_POLICIES:
            _fail(
                errors,
                f"{path}.drug_absent_policy",
                "unadjudicated_policy_required",
                "a drug claim must declare drug_absent_policy=UNADJUDICATED (no 'similar drug' substitution)",
            )
        names = claim.get("prism_drug_names")
        if _require_list(names, f"{path}.prism_drug_names", errors):
            if not names:
                _fail(errors, f"{path}.prism_drug_names", "invalid_value", "a drug claim must list candidate PRISM compounds")
            seen_names: set[str] = set()
            for position, item in enumerate(names):
                if not isinstance(item, str) or not re.match(r"^[a-z0-9][a-z0-9 _-]{1,80}$", item):
                    _fail(errors, f"{path}.prism_drug_names[{position}]", "invalid_value", "must be a lowercase compound name")
                elif item in seen_names:
                    _fail(errors, f"{path}.prism_drug_names[{position}]", "duplicate", "compound name is duplicated")
                else:
                    seen_names.add(item)

    pmid = claim.get("pmid")
    if pmid is not None and not _is_valid_pmid(pmid):
        _fail(errors, f"{path}.pmid", "invalid_value", "must be a numeric PMID string or null")
    supporting = claim.get("supporting_pmids")
    if _require_list(supporting, f"{path}.supporting_pmids", errors):
        seen_pmids: set[str] = set()
        for position, item in enumerate(supporting):
            if not _is_valid_pmid(item):
                _fail(errors, f"{path}.supporting_pmids[{position}]", "invalid_value", "must be a numeric PMID string")
                continue
            if item in seen_pmids:
                _fail(errors, f"{path}.supporting_pmids[{position}]", "duplicate", "supporting PMID is duplicated")
            seen_pmids.add(item)
        if isinstance(pmid, str) and pmid in seen_pmids:
            _fail(errors, f"{path}.supporting_pmids", "duplicate", "the primary PMID may not also be a supporting PMID")

    checks = claim.get("citation_checks")
    checked_pmids: set[str] = set()
    confirmed_pmids: set[str] = set()
    if _require_list(checks, f"{path}.citation_checks", errors):
        for position, item in enumerate(checks):
            check_path = f"{path}.citation_checks[{position}]"
            _validate_citation_check(item, check_path, errors)
            if isinstance(item, Mapping) and isinstance(item.get("pmid"), str):
                check_pmid = item["pmid"]
                if check_pmid in checked_pmids:
                    _fail(errors, f"{check_path}.pmid", "duplicate", "citation check is duplicated")
                checked_pmids.add(check_pmid)
                if item.get("check") == "confirmed":
                    confirmed_pmids.add(check_pmid)
    supporting_set = {item for item in supporting if isinstance(item, str)} if isinstance(supporting, list) else set()
    cited = ({pmid} if isinstance(pmid, str) else set()) | supporting_set
    for check_pmid in sorted(checked_pmids - cited):
        _fail(errors, f"{path}.citation_checks", "citation_not_cited", "a citation check references an uncited PMID")
    if status == "verified" and cited and cited - confirmed_pmids:
        _fail(
            errors,
            f"{path}.status",
            "citation_check_required",
            "a verified claim must have a confirmed citation check for every cited PMID",
        )

    lineage_scope = claim.get("lineage_scope")
    if _require_list(lineage_scope, f"{path}.lineage_scope", errors):
        seen_scope: set[str] = set()
        for position, item in enumerate(lineage_scope):
            if not isinstance(item, str) or not re.match(r"^[a-z][a-z0-9_]{1,80}$", item):
                _fail(errors, f"{path}.lineage_scope[{position}]", "invalid_value", "must be a lowercase snake_case scope")
            elif item in seen_scope:
                _fail(errors, f"{path}.lineage_scope[{position}]", "duplicate", "lineage scope is duplicated")
            else:
                seen_scope.add(item)

    columns = claim.get("required_columns")
    if _require_list(columns, f"{path}.required_columns", errors):
        if not columns:
            _fail(errors, f"{path}.required_columns", "invalid_value", "a claim must require at least one data column")
        seen_columns: set[str] = set()
        for position, item in enumerate(columns):
            if item not in COLUMN_VOCABULARY:
                _fail(errors, f"{path}.required_columns[{position}]", "invalid_value", "column is not in the Stage M-2 vocabulary")
            elif item in seen_columns:
                _fail(errors, f"{path}.required_columns[{position}]", "duplicate", "required column is duplicated")
            else:
                seen_columns.add(item)


def _claim_counts(claims: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {
        "claims": len(claims),
        "direction_sensitive": 0,
        "direction_resistant": 0,
        "direction_confounded": 0,
        "role_primary_positive": 0,
        "role_conditional_positive": 0,
        "role_negative_resistant": 0,
        "role_confounder": 0,
        "status_unverified": 0,
        "status_verified": 0,
        "citation_mismatches": 0,
    }
    for claim in claims:
        direction = claim.get("direction")
        if f"direction_{direction}" in counts:
            counts[f"direction_{direction}"] += 1
        role = claim.get("role")
        if f"role_{role}" in counts:
            counts[f"role_{role}"] += 1
        status = claim.get("status")
        if f"status_{status}" in counts:
            counts[f"status_{status}"] += 1
        checks = claim.get("citation_checks")
        if isinstance(checks, list):
            for check in checks:
                if isinstance(check, Mapping) and check.get("check") == "mismatch":
                    counts["citation_mismatches"] += 1
    return dict(sorted(counts.items()))


def validate_claim_table(payload: Any) -> dict[str, Any]:
    """Validate a parsed Stage M-1 literature-claim table.

    Never reads the network.  Rejects missing/extra fields, non-preregistered
    claims, direction/role contradictions, fabricated citation checks, missing
    ``UNADJUDICATED`` policy and a claims set that drifts from design §3.
    """

    errors: list[dict[str, str]] = []
    if not isinstance(payload, Mapping):
        raise ClaimTableError(
            [{"path": "$", "code": "invalid_value", "message": "the claim table root must be a JSON object"}],
            message="Stage M-1 literature-claim table is not a JSON object.",
        )
    _check_keys(payload, _CLAIM_TABLE_KEYS, "", errors)
    if payload.get("schema") != CLAIM_TABLE_SCHEMA:
        _fail(errors, "schema", "invalid_schema", f"must be exactly {CLAIM_TABLE_SCHEMA!r}")
    if payload.get("schema_version") != CLAIM_TABLE_VERSION:
        _fail(errors, "schema_version", "invalid_schema", f"must be exactly {CLAIM_TABLE_VERSION}")
    _require_text(payload.get("table_id"), "table_id", errors, pattern=_SOURCE_ID_RE)
    if payload.get("design_authority") != DESIGN_AUTHORITY:
        _fail(errors, "design_authority", "invalid_value", f"must reference {DESIGN_AUTHORITY!r}")
    if not _is_valid_date(payload.get("frozen_at")):
        _fail(errors, "frozen_at", "invalid_value", "must be a YYYY-MM-DD freeze date")

    vocabularies = payload.get("vocabularies")
    if _require_mapping(vocabularies, "vocabularies", errors):
        _check_keys(vocabularies, _CLAIM_TABLE_VOCABULARY_KEYS, "vocabularies", errors)
        expected_vocab = {
            "direction": sorted(CLAIM_DIRECTIONS),
            "role": sorted(CLAIM_ROLES),
            "status": sorted(CLAIM_STATUSES),
            "citation_check": sorted(CITATION_CHECKS),
            "drug_absent_policy": sorted(DRUG_ABSENT_POLICIES),
            "adjudication": sorted(ADJUDICATIONS),
        }
        for key, expected in expected_vocab.items():
            if vocabularies.get(key) != expected:
                _fail(
                    errors,
                    f"vocabularies.{key}",
                    "invalid_value",
                    f"must be exactly the code vocabulary {expected}",
                )

    policy = payload.get("policy")
    if _require_mapping(policy, "policy", errors):
        _check_keys(policy, _CLAIM_POLICY_KEYS, "policy", errors)
        for flag in _CLAIM_POLICY_REQUIRED_TRUE:
            if policy.get(flag) is not True:
                _fail(errors, f"policy.{flag}", "policy_violation", "Stage M-1 requires this claim invariant to be true")

    claims = payload.get("claims")
    if _require_list(claims, "claims", errors):
        seen_ids: set[str] = set()
        parsed: list[Mapping[str, Any]] = []
        for index, claim in enumerate(claims):
            path = f"claims[{index}]"
            if not _require_mapping(claim, path, errors):
                continue
            parsed.append(claim)
            _validate_claim(claim, path, errors)
            claim_id = claim.get("claim_id")
            if isinstance(claim_id, str):
                if claim_id in seen_ids:
                    _fail(errors, f"{path}.claim_id", "duplicate", "claim_id must be unique")
                seen_ids.add(claim_id)
                if claim_id not in REQUIRED_CLAIMS:
                    _fail(
                        errors,
                        f"{path}.claim_id",
                        "claim_not_preregistered",
                        "post-hoc claims are forbidden; only the frozen design §3 claims are allowed",
                    )
        missing = sorted(set(REQUIRED_CLAIMS) - seen_ids)
        for claim_id in missing:
            _fail(errors, "claims", "missing_claim", f"required preregistered claim {claim_id!r} is absent")
        for claim in parsed:
            claim_id = claim.get("claim_id")
            facts = REQUIRED_CLAIMS.get(claim_id) if isinstance(claim_id, str) else None
            if facts is None:
                continue
            for key, expected in facts.items():
                if key == "required_supporting_pmids":
                    supporting = claim.get("supporting_pmids")
                    actual_supporting = (
                        sorted(item for item in supporting if isinstance(item, str))
                        if isinstance(supporting, list)
                        else []
                    )
                    if actual_supporting != sorted(expected):
                        _fail(
                            errors,
                            f"claims.{claim_id}.supporting_pmids",
                            "pinned_fact_mismatch",
                            f"must stay {expected!r} for the frozen claim",
                        )
                    continue
                if claim.get(key) != expected:
                    _fail(
                        errors,
                        f"claims.{claim_id}.{key}",
                        "pinned_fact_mismatch",
                        f"{claim_id} may not silently change: expected {expected!r}, got {claim.get(key)!r}",
                    )
        computed = _claim_counts(parsed)
        declared_counts = payload.get("counts")
        if _require_mapping(declared_counts, "counts", errors):
            _validate_counts(declared_counts, "counts", errors)
            if dict(declared_counts) != computed:
                _fail(
                    errors,
                    "counts",
                    "counts_mismatch",
                    "declared claim counts must equal the counts derived from the frozen claims",
                )

    _raise_if(errors, message="Stage M-1 literature-claim table failed strict schema validation.")
    return dict(payload)


# ---------------------------------------------------------------------------
# Derived summaries and reports


def _source_status(source: Mapping[str, Any]) -> dict[str, Any]:
    license_value = source["license"]
    return {
        "source_id": source["source_id"],
        "layer": source["layer"],
        "kind": source["kind"],
        "name": source["name"],
        "release": source.get("release"),
        "figshare_doi": source.get("figshare_doi"),
        "file_type": source["file_type"],
        "bytes": source.get("bytes"),
        "sha256_pinned": source.get("sha256") is not None,
        "counts": dict(source["counts"]),
        "license_status": license_value["status"],
        "license_id": license_value.get("id"),
        "redistribution": license_value["redistribution"],
        "availability": source["availability"]["status"],
        "availability_method": source["availability"]["method"],
        "local_only": source["local_only"],
        "optional": source["optional"],
        "excluded": source["excluded"],
        "downloadable": bool(source.get("download_urls")),
        "unverified": list(source["unverified"]),
    }


def summarize_lock(lock: Mapping[str, Any]) -> dict[str, Any]:
    layer_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    availability_counts: dict[str, int] = {}
    license_status_counts: dict[str, int] = {}
    unverified: dict[str, list[str]] = {}
    pinned_sha = 0
    bytes_declared: list[str] = []
    for source in lock["sources"]:
        layer_counts[source["layer"]] = layer_counts.get(source["layer"], 0) + 1
        kind_counts[source["kind"]] = kind_counts.get(source["kind"], 0) + 1
        status = source["availability"]["status"]
        availability_counts[status] = availability_counts.get(status, 0) + 1
        license_status = source["license"]["status"]
        license_status_counts[license_status] = license_status_counts.get(license_status, 0) + 1
        if source.get("sha256") is not None:
            pinned_sha += 1
        if source.get("bytes") is not None:
            bytes_declared.append(source["source_id"])
        if source["unverified"]:
            unverified[source["source_id"]] = list(source["unverified"])
    return {
        "lock_id": lock["lock_id"],
        "lock_kind": lock["lock_kind"],
        "lock_sha256": sha256_bytes(canonical_json_bytes(lock)),
        "schema_version": lock["schema_version"],
        "retrieved_at": lock["retrieved_at"],
        "claim_table_sha256": lock["claim_table_sha256"],
        "species_taxa": list(lock["species_taxa"]),
        "source_count": len(lock["sources"]),
        "layer_counts": dict(sorted(layer_counts.items())),
        "kind_counts": dict(sorted(kind_counts.items())),
        "availability_counts": dict(sorted(availability_counts.items())),
        "license_status_counts": dict(sorted(license_status_counts.items())),
        "pinned_sha256_sources": pinned_sha,
        "bytes_declared_sources": sorted(bytes_declared),
        "optional_sources": sorted(
            source["source_id"] for source in lock["sources"] if source["optional"]
        ),
        "excluded_sources": sorted(
            source["source_id"] for source in lock["sources"] if source["excluded"]
        ),
        "unverified": dict(sorted(unverified.items())),
        "unverified_field_count": sum(len(fields) for fields in unverified.values()),
        "declared_unverified_claims": list(lock["unverified"]),
        "policy": dict(lock["policy"]),
        "counts": dict(lock["counts"]),
        "source_status": sorted(
            (_source_status(source) for source in lock["sources"]), key=lambda item: item["source_id"]
        ),
    }


def summarize_claims(table: Mapping[str, Any]) -> dict[str, Any]:
    claims = table["claims"]
    mismatches = [
        {
            "claim_id": claim["claim_id"],
            "pmid": check["pmid"],
            "verified_pmid": check["verified_pmid"],
            "note": check["note"],
        }
        for claim in claims
        for check in claim["citation_checks"]
        if check["check"] == "mismatch"
    ]
    return {
        "table_id": table["table_id"],
        "claim_table_sha256": sha256_bytes(canonical_json_bytes(table)),
        "schema_version": table["schema_version"],
        "frozen_at": table["frozen_at"],
        "claim_count": len(claims),
        "counts": dict(table["counts"]),
        "direction_counts": dict(sorted(_claim_counts(claims).items())),
        "citation_mismatches": sorted(mismatches, key=lambda item: (item["claim_id"], item["pmid"])),
        "required_claim_ids": sorted(REQUIRED_CLAIMS),
        "drug_absent_policy": sorted(DRUG_ABSENT_POLICIES),
        "drug_mapping_status": "unverified_until_prism_compound_list_loads",
        "claim_status": [
            {
                "claim_id": claim["claim_id"],
                "biomarker": claim["biomarker"],
                "alteration": claim["alteration"],
                "drug": claim["drug"],
                "drug_class": claim["drug_class"],
                "direction": claim["direction"],
                "pmid": claim["pmid"],
                "supporting_pmids": list(claim["supporting_pmids"]),
                "cancer_context": claim["cancer_context"],
                "lineage_scope": list(claim["lineage_scope"]),
                "required_columns": list(claim["required_columns"]),
                "role": claim["role"],
                "status": claim["status"],
                "drug_absent_policy": claim["drug_absent_policy"],
                "prism_drug_names": list(claim["prism_drug_names"]),
                "citation_checks": [dict(check) for check in claim["citation_checks"]],
            }
            for claim in claims
        ],
        "policy": dict(table["policy"]),
    }


def build_check_report(
    lock: Mapping[str, Any],
    claims: Mapping[str, Any],
    *,
    mode: str,
    fixture_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render the deterministic, path-free ``--check`` JSON report."""

    claims_summary = summarize_claims(claims)
    report: dict[str, Any] = {
        "schema": CHECK_REPORT_SCHEMA,
        "ok": True,
        "mode": mode,
        "network_used": False,
        "writes_data": False,
        "claim_table_digest_bound": lock["claim_table_sha256"] == claims_summary["claim_table_sha256"],
        **summarize_lock(lock),
        "claims": claims_summary,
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
            "claim_table_sha256": fixture_manifest["claim_table_sha256"],
            "no_real_data": fixture_manifest["no_real_data"],
        }
    return report


# ---------------------------------------------------------------------------
# Declared metadata (real release facts, no real data bytes in the repository)


def _cc_by_license(scope: str, attribution: str, basis: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "id": "CC-BY-4.0",
        "uri": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": attribution,
        "redistribution": "allowed",
        "basis": basis,
        "scope": scope,
    }


_DEPMAP_ATTRIBUTION = (
    "Broad Institute DepMap/CCLE, DepMap Public 19Q4 v3 "
    "(figshare doi:10.6084/m9.figshare.11384241.v3), CC BY 4.0."
)
_PRISM_ATTRIBUTION = (
    "Broad Institute DepMap/PRISM, PRISM Repurposing 19Q4 v4 "
    "(figshare doi:10.6084/m9.figshare.9393293.v4), CC BY 4.0."
)


def _declared(
    *,
    source_id: str,
    layer: str,
    kind: str,
    name: str,
    url: str,
    portal_url: str | None,
    figshare_doi: str | None,
    release: str | None,
    file_type: str,
    nbytes: int | None,
    counts: dict[str, Any],
    counts_semantics: dict[str, str],
    license_value: dict[str, Any],
    availability: dict[str, Any],
    bundle_source_id: str | None = None,
    optional: bool = False,
    excluded: bool = False,
    local_only: bool = True,
    notes: str,
) -> dict[str, Any]:
    source: dict[str, Any] = {
        "source_id": source_id,
        "layer": layer,
        "kind": kind,
        "name": name,
        "url": url,
        "download_urls": [],
        "portal_url": portal_url,
        "figshare_doi": figshare_doi,
        "release": release,
        "file_type": file_type,
        "bytes": nbytes,
        "sha256": None,
        "counts": dict(counts),
        "counts_semantics": dict(counts_semantics),
        "bundle_source_id": bundle_source_id,
        "license": dict(license_value),
        "availability": dict(availability),
        "optional": optional,
        "excluded": excluded,
        "local_only": local_only,
        "unverified": [],
        "notes": notes,
    }
    source["unverified"] = _derived_unverified(source)
    return source


def _declared_availability(status: str, method: str, note: str) -> dict[str, Any]:
    return {
        "status": status,
        "method": method,
        "checked_at": DECLARED_RETRIEVED_AT if status in {"declared", "synthetic"} else None,
        "http_status": None,
        "note": note,
    }


def _declared_sources() -> list[dict[str, Any]]:
    depmap_license = _cc_by_license(
        "DepMap Public 19Q4 v3 release files",
        _DEPMAP_ATTRIBUTION,
        "figshare release is published under CC BY 4.0 (design §2 reviewed fact).",
    )
    prism_license = _cc_by_license(
        "PRISM Repurposing 19Q4 v4 release files",
        _PRISM_ATTRIBUTION,
        "figshare release is published under CC BY 4.0 (design §2 reviewed fact).",
    )
    rppa_license = {
        "status": "unverified",
        "id": None,
        "uri": None,
        "attribution": None,
        "redistribution": "unknown",
        "basis": None,
        "scope": "CCLE RPPA protein matrix; the license does NOT inherit from DepMap Public (design §2)",
    }
    declared_note = (
        "release/bytes/license fixed from the reviewed design §2 facts; no probe was made and SHA-256 "
        "stays null (unverified) until an explicitly opted-in download."
    )
    return [
        _declared(
            source_id="depmap_public_19q4_v3",
            layer="depmap",
            kind="portal_bundle",
            name="DepMap Public 19Q4 v3 (CCLE multi-omics release bundle)",
            url="https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241",
            portal_url="https://depmap.org/portal/",
            figshare_doi="10.6084/m9.figshare.11384241.v3",
            release="DepMap Public 19Q4 v3",
            file_type="figshare_dataset_bundle",
            nbytes=6759579658,
            counts={"stage_m_omics_matrices": 3},
            counts_semantics={
                "stage_m_omics_matrices": (
                    "number of DepMap omics matrices Stage M uses: RNA expression, copy number, mutation "
                    "(the bundle itself contains additional dependency/CRISPR files that Stage M does not use)"
                )
            },
            license_value=depmap_license,
            availability=_declared_availability(
                "declared", "DECLARED", "design §2 release/byte total/license reviewed; no network probe. " + declared_note
            ),
            notes=(
                "Total release size 6,759,579,658 B from design §2. Full bundle stays local-only; the repository "
                "commits only this lock record and synthetic samples."
            ),
        ),
        _declared(
            source_id="depmap_rna_expression",
            layer="depmap",
            kind="data_file",
            name="CCLE RNA expression matrix (19Q4 v3)",
            url="https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241",
            portal_url="https://depmap.org/portal/",
            figshare_doi="10.6084/m9.figshare.11384241.v3",
            release="DepMap Public 19Q4 v3 / CCLE_expression",
            file_type="csv_matrix",
            nbytes=None,
            counts={"cell_lines": 1249, "genes": 19144},
            counts_semantics={
                "cell_lines": "number of cell lines on the expression matrix axis (design §2)",
                "genes": "number of genes on the expression matrix axis (design §2)",
            },
            license_value=dict(depmap_license, scope="CCLE RNA expression matrix within DepMap Public 19Q4 v3"),
            availability=_declared_availability(
                "declared", "DECLARED", "matrix shape fixed by design §2; per-file bytes and SHA unverified. " + declared_note
            ),
            bundle_source_id="depmap_public_19q4_v3",
            notes=(
                "Cell lines x genes = 1,249 x 19,144 per design §2. Matrix orientation must be confirmed when the "
                "local-only file is loaded; the counts name axes, not rows/columns."
            ),
        ),
        _declared(
            source_id="depmap_copy_number",
            layer="depmap",
            kind="data_file",
            name="CCLE gene-level copy-number matrix (19Q4 v3)",
            url="https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241",
            portal_url="https://depmap.org/portal/",
            figshare_doi="10.6084/m9.figshare.11384241.v3",
            release="DepMap Public 19Q4 v3 / CCLE_gene_cn",
            file_type="csv_matrix",
            nbytes=None,
            counts={"cell_lines": 1682, "genes": 27639},
            counts_semantics={
                "cell_lines": "number of cell lines on the gene-level CN matrix axis (design §2)",
                "genes": "number of genes on the gene-level CN matrix axis (design §2)",
            },
            license_value=dict(depmap_license, scope="CCLE gene-level copy-number matrix within DepMap Public 19Q4 v3"),
            availability=_declared_availability(
                "declared", "DECLARED", "matrix shape fixed by design §2; per-file bytes and SHA unverified. " + declared_note
            ),
            bundle_source_id="depmap_public_19q4_v3",
            notes="Cell lines x genes = 1,682 x 27,639 per design §2.",
        ),
        _declared(
            source_id="depmap_mutation",
            layer="depmap",
            kind="data_file",
            name="CCLE mutation matrix (19Q4 v3)",
            url="https://figshare.com/articles/dataset/DepMap_19Q4_Public/11384241",
            portal_url="https://depmap.org/portal/",
            figshare_doi="10.6084/m9.figshare.11384241.v3",
            release="DepMap Public 19Q4 v3 / CCLE_mutations",
            file_type="csv_matrix",
            nbytes=None,
            counts={"cell_lines": 1666, "genes": 18798},
            counts_semantics={
                "cell_lines": "number of cell lines with mutation calls on the mutation matrix axis (design §2)",
                "genes": "number of genes on the mutation matrix axis (design §2)",
            },
            license_value=dict(depmap_license, scope="CCLE mutation matrix within DepMap Public 19Q4 v3"),
            availability=_declared_availability(
                "declared", "DECLARED", "matrix shape fixed by design §2; per-file bytes and SHA unverified. " + declared_note
            ),
            bundle_source_id="depmap_public_19q4_v3",
            notes="Cell lines x genes = 1,666 x 18,798 per design §2.",
        ),
        _declared(
            source_id="prism_repurposing_19q4_v4",
            layer="prism",
            kind="portal_bundle",
            name="PRISM Repurposing secondary screen 19Q4 v4",
            url="https://figshare.com/articles/dataset/PRISM_Repurposing_19Q3_Primary_Screen/9393293",
            portal_url="https://depmap.org/portal/prism/",
            figshare_doi="10.6084/m9.figshare.9393293.v4",
            release="PRISM Repurposing 19Q4 v4",
            file_type="figshare_dataset_bundle",
            nbytes=1010555140,
            counts={"compounds": 1448, "models_max": 489},
            counts_semantics={
                "compounds": "number of compounds in the PRISM Repurposing 19Q4 v4 screen (design §2)",
                "models_max": "maximum number of cell-line models a compound was profiled in (design §2: <=489)",
            },
            license_value=prism_license,
            availability=_declared_availability(
                "declared", "DECLARED", "design §2 byte total/compound count/license reviewed; no network probe. " + declared_note
            ),
            notes=(
                "Total release size 1,010,555,140 B; 1,448 compounds across at most 489 models. Drug response "
                "tables are local-only; PRISM compound names are not yet resolved, so every claim stays "
                "UNADJUDICATED until M-4 loads the local compound list."
            ),
        ),
        _declared(
            source_id="ccle_rppa_19q4",
            layer="protein",
            kind="data_file",
            name="CCLE RPPA protein matrix (19Q4; excluded from phase 1)",
            url="https://depmap.org/portal/",
            portal_url="https://depmap.org/portal/",
            figshare_doi=None,
            release="CCLE RPPA 19Q4 (not part of the 19Q4 Public figshare fileset)",
            file_type="csv_matrix",
            nbytes=None,
            counts={"cell_lines": 899, "proteins": 214},
            counts_semantics={
                "cell_lines": "number of CCLE cell lines in the RPPA matrix (design §2)",
                "proteins": "number of proteins/antibodies in the RPPA matrix (design §2)",
            },
            license_value=rppa_license,
            availability=_declared_availability(
                "not_attempted",
                "NONE",
                "EXCLUDED from Stage M phase 1: the RPPA license does not inherit from DepMap Public; "
                "file-level license/bytes/SHA are unverified and no probe was attempted.",
            ),
            optional=True,
            excluded=True,
            local_only=True,
            notes=(
                "Design §2: 899 cell lines x 214 proteins; license NOT inherited from the main DepMap Public "
                "resource; phase 1 excludes the protein view, and phase 2 needs a separate file-level license/"
                "bytes/SHA verification. No figshare DOI is claimed for the 19Q4 fileset."
            ),
        ),
    ]


def _policy_payload() -> dict[str, Any]:
    return {
        "network_default": False,
        "network_requires_explicit_flag": True,
        "offline_check_deterministic": True,
        "full_data_local_only": True,
        "repository_payload": [
            "source_lock_template",
            "literature_claim_table",
            "synthetic_fixture",
            "builder",
        ],
        "no_fabricated_bytes": True,
        "no_fabricated_licenses": True,
        "unverified_fields_explicit": True,
        "sha_unverified_until_download": True,
        "unknown_license_forces_local_only": True,
        "redistribution_requires_verified_license": True,
        "rppa_license_not_inherited": True,
        "no_cross_resource_stitching": True,
        "literature_claims_preregistered": True,
    }


def _unverified_claims() -> list[str]:
    return sorted(
        [
            "depmap.rna_per_file_bytes",
            "depmap.copy_number_per_file_bytes",
            "depmap.mutation_per_file_bytes",
            "depmap.sha256_until_local_download",
            "prism.sha256_until_local_download",
            "prism.compound_name_mapping",
            "prism.drug_presence_per_claim",
            "ccle_rppa.license",
            "ccle_rppa.bytes_and_sha256",
        ]
    )


def declared_source_lock() -> dict[str, Any]:
    """Build the built-in declared lock template (real metadata, no data bytes)."""

    claims = declared_claim_table()
    return {
        "schema": SOURCE_LOCK_SCHEMA,
        "schema_version": LOCK_SCHEMA_VERSION,
        "lock_id": "stage_m_sources_declared_v1",
        "lock_kind": "declared_template",
        "design_authority": DESIGN_AUTHORITY,
        "retrieved_at": DECLARED_RETRIEVED_AT,
        "template_sha256": None,
        "species_taxa": list(SPECIES_TAXA),
        "claim_table_sha256": sha256_bytes(canonical_json_bytes(claims)),
        "policy": _policy_payload(),
        "counts": dict(PINNED_COUNTS),
        "unverified": _unverified_claims(),
        "sources": _declared_sources(),
    }


def declared_lock_bytes() -> bytes:
    return canonical_json_bytes(declared_source_lock())


def _citation(pmid: str, check: str, verified_pmid: str, note: str) -> dict[str, Any]:
    return {"pmid": pmid, "check": check, "verified_pmid": verified_pmid, "note": note}


def _claim(
    *,
    claim_id: str,
    biomarker: str,
    alteration: str,
    drug: str | None,
    drug_class: str | None,
    direction: str,
    pmid: str | None,
    supporting_pmids: Sequence[str],
    citation_checks: Sequence[dict[str, Any]],
    prism_drug_names: Sequence[str],
    cancer_context: str,
    lineage_scope: Sequence[str],
    required_columns: Sequence[str],
    role: str,
    status: str,
    notes: str,
) -> dict[str, Any]:
    is_confounder = role == "confounder"
    return {
        "claim_id": claim_id,
        "biomarker": biomarker,
        "alteration": alteration,
        "drug": drug,
        "drug_class": drug_class,
        "direction": direction,
        "pmid": pmid,
        "supporting_pmids": list(supporting_pmids),
        "citation_checks": [dict(check) for check in citation_checks],
        "prism_drug_names": list(prism_drug_names),
        "drug_selection": None if is_confounder else "first_available_listed_compound",
        "cancer_context": cancer_context,
        "lineage_scope": list(lineage_scope),
        "required_columns": list(required_columns),
        "role": role,
        "status": status,
        "drug_absent_policy": None if is_confounder else "UNADJUDICATED",
        "notes": notes,
    }


def _declared_claims() -> list[dict[str, Any]]:
    return [
        _claim(
            claim_id="m_braf_v600e_braf_inhibitor",
            biomarker="BRAF",
            alteration="V600E",
            drug="vemurafenib",
            drug_class="BRAF inhibitor",
            direction="sensitive",
            pmid="21639808",
            supporting_pmids=[],
            citation_checks=[
                _citation(
                    "21639808",
                    "confirmed",
                    "21639808",
                    "BRIM-3 (Chapman 2011 NEJM): vemurafenib improves survival in BRAF V600E melanoma.",
                )
            ],
            prism_drug_names=["vemurafenib", "dabrafenib"],
            cancer_context="melanoma",
            lineage_scope=["melanoma"],
            required_columns=["depmap_id", "mutation_hotspot", "prism_compound", "prism_response"],
            role="primary_positive",
            status="unverified",
            notes=(
                "Main positive control. PRISM drug presence is unverified, so the claim is UNADJUDICATED "
                "unless a listed BRAF inhibitor is present; no 'similar drug' substitution is allowed."
            ),
        ),
        _claim(
            claim_id="m_braf_v600e_mek_inhibitor",
            biomarker="BRAF",
            alteration="V600E",
            drug="trametinib",
            drug_class="MEK inhibitor",
            direction="sensitive",
            pmid="22663011",
            supporting_pmids=["21639808"],
            citation_checks=[
                _citation(
                    "22663011",
                    "confirmed",
                    "22663011",
                    "METRIC (Flaherty 2012 NEJM): trametinib improves survival in BRAF-mutated melanoma.",
                ),
                _citation(
                    "21639808",
                    "confirmed",
                    "21639808",
                    "BRIM-3 is the BRAF V600E melanoma class anchor referenced by the task brief for BRAF/MEK.",
                ),
            ],
            prism_drug_names=["trametinib", "selumetinib"],
            cancer_context="melanoma",
            lineage_scope=["melanoma"],
            required_columns=["depmap_id", "mutation_hotspot", "prism_compound", "prism_response"],
            role="primary_positive",
            status="unverified",
            notes=(
                "MEK-inhibitor arm of the BRAF V600E pair. The task brief anchors BRAF/MEK at PMID 21639808; "
                "the MEK-specific citation is 22663011 and 21639808 is kept as context."
            ),
        ),
        _claim(
            claim_id="m_egfr_activating_mutation_egfr_tki",
            biomarker="EGFR",
            alteration="activating_mutation",
            drug="erlotinib",
            drug_class="EGFR tyrosine kinase inhibitor",
            direction="sensitive",
            pmid="15118073",
            supporting_pmids=["15118113"],
            citation_checks=[
                _citation(
                    "15118073",
                    "confirmed",
                    "15118073",
                    "Lynch 2004 NEJM: EGFR mutations predict gefitinib response in non-small-cell lung cancer.",
                ),
                _citation(
                    "15118113",
                    "mismatch",
                    "15118125",
                    "Brief-supplied PMID 15118113 resolves to an unrelated Radiology adrenal-MRI paper; "
                    "the verified companion citation is 15118125 (Paez 2004 Science).",
                ),
            ],
            prism_drug_names=["erlotinib", "gefitinib"],
            cancer_context="non_small_cell_lung_cancer",
            lineage_scope=["non_small_cell_lung_cancer"],
            required_columns=["depmap_id", "mutation_any", "prism_compound", "prism_response"],
            role="primary_positive",
            status="unverified",
            notes=(
                "Claim stays unverified and cannot enter scoring until the flagged citation mismatch is "
                "resolved by the human claim reviewer (design §3/§9)."
            ),
        ),
        _claim(
            claim_id="m_erbb2_amplification_her2_inhibitor",
            biomarker="ERBB2",
            alteration="amplification",
            drug="lapatinib",
            drug_class="HER2 inhibitor",
            direction="sensitive",
            pmid="11248153",
            supporting_pmids=[],
            citation_checks=[
                _citation(
                    "11248153",
                    "confirmed",
                    "11248153",
                    "Slamon 2001 NEJM: trastuzumab plus chemotherapy in HER2-overexpressing metastatic "
                    "breast cancer establishes the ERBB2-amplification/HER2-directed-therapy direction.",
                )
            ],
            prism_drug_names=["lapatinib"],
            cancer_context="breast_cancer",
            lineage_scope=["breast_cancer"],
            required_columns=["depmap_id", "cn_gene_level", "prism_compound", "prism_response"],
            role="conditional_positive",
            status="unverified",
            notes=(
                "Conditional positive: drug is lapatinib per design §3 'if PRISM contains it'. The cited trial "
                "is a trastuzumab/overexpression anchor for the drug class, not a lapatinib trial; the PRISM "
                "compound mapping is unverified until M-4."
            ),
        ),
        _claim(
            claim_id="m_kras_mutation_mek_inhibitor_resistance",
            biomarker="KRAS",
            alteration="hotspot_mutation",
            drug="trametinib",
            drug_class="MEK inhibitor",
            direction="resistant",
            pmid="23714689",
            supporting_pmids=[],
            citation_checks=[
                _citation(
                    "23714689",
                    "mismatch",
                    "23934108",
                    "Brief-supplied PMID 23714689 resolves to a breast-cancer FDG-PET meta-analysis; the "
                    "verified citation is 23934108 (Hatzivassiliou 2013 Nature) plus 19401449 (Wee 2009).",
                )
            ],
            prism_drug_names=["trametinib", "selumetinib"],
            cancer_context="pan_cancer",
            lineage_scope=[],
            required_columns=["depmap_id", "mutation_hotspot", "prism_compound", "prism_response"],
            role="negative_resistant",
            status="unverified",
            notes=(
                "Negative/resistant control: KRAS-mutant lines are expected to respond less to MEK "
                "inhibition. Mismatched PMID blocks scoring until the reviewer resolves it."
            ),
        ),
        _claim(
            claim_id="m_alk_fusion_alk_inhibitor",
            biomarker="ALK",
            alteration="fusion",
            drug="crizotinib",
            drug_class="ALK inhibitor",
            direction="sensitive",
            pmid="20979469",
            supporting_pmids=[],
            citation_checks=[
                _citation(
                    "20979469",
                    "confirmed",
                    "20979469",
                    "Kwak 2010 NEJM: crizotinib produces responses in ALK-rearranged non-small-cell lung cancer.",
                )
            ],
            prism_drug_names=["crizotinib"],
            cancer_context="non_small_cell_lung_cancer",
            lineage_scope=["non_small_cell_lung_cancer"],
            required_columns=["depmap_id", "fusion_annotation", "prism_compound", "prism_response"],
            role="conditional_positive",
            status="unverified",
            notes=(
                "Conditional positive: DepMap 19Q4 fusion annotation availability must be confirmed at load "
                "time; absent annotation makes the claim NOT_TESTABLE rather than UNSUPPORTED."
            ),
        ),
        _claim(
            claim_id="m_tissue_lineage_confounder",
            biomarker="lineage",
            alteration="none",
            drug=None,
            drug_class=None,
            direction="confounded",
            pmid=None,
            supporting_pmids=[],
            citation_checks=[],
            prism_drug_names=[],
            cancer_context="pan_cancer",
            lineage_scope=[],
            required_columns=["depmap_id", "tissue_or_lineage", "prism_compound", "prism_response"],
            role="confounder",
            status="verified",
            notes=(
                "Mandatory confounder: tissue/lineage alone may explain apparent drug-response associations; "
                "any claim explained by this baseline must be downgraded to NOT_TESTABLE (design §5/§6). "
                "It cites no literature and needs no PRISM drug, hence it is already verified."
            ),
        ),
    ]


def _claim_table_policy() -> dict[str, Any]:
    return {
        "preregistered_before_fit": True,
        "post_hoc_additions_forbidden": True,
        "literature_claims_are_not_training_labels": True,
        "unadjudicated_when_drug_absent": True,
        "no_drug_substitution": True,
        "tissue_confounder_mandatory": True,
        "citation_check_before_scoring": True,
    }


def declared_claim_table() -> dict[str, Any]:
    """Build the built-in frozen literature-claim table (design §3)."""

    claims = _declared_claims()
    return {
        "schema": CLAIM_TABLE_SCHEMA,
        "schema_version": CLAIM_TABLE_VERSION,
        "table_id": "stage_m_literature_claims_v1",
        "design_authority": DESIGN_AUTHORITY,
        "frozen_at": DECLARED_RETRIEVED_AT,
        "vocabularies": {
            "direction": sorted(CLAIM_DIRECTIONS),
            "role": sorted(CLAIM_ROLES),
            "status": sorted(CLAIM_STATUSES),
            "citation_check": sorted(CITATION_CHECKS),
            "drug_absent_policy": sorted(DRUG_ABSENT_POLICIES),
            "adjudication": sorted(ADJUDICATIONS),
        },
        "policy": _claim_table_policy(),
        "counts": _claim_counts(claims),
        "claims": claims,
    }


def declared_claim_bytes() -> bytes:
    return canonical_json_bytes(declared_claim_table())


# ---------------------------------------------------------------------------
# Claim/drug adjudication (UNADJUDICATED when PRISM lacks the drug)


def _normalise_compound(value: Any) -> str:
    if not isinstance(value, str):
        raise ClaimTableError(
            [{"path": "prism_compounds", "code": "invalid_value", "message": "compound names must be strings"}],
            message="The PRISM compound list is invalid.",
        )
    return " ".join(value.strip().lower().split())


def adjudicate_claim_drug(claim: Mapping[str, Any], prism_compounds: Sequence[str]) -> dict[str, Any]:
    """Resolve one claim's drug availability against PRISM compound names.

    The only permissible outcomes are ``NOT_APPLICABLE`` (confounder),
    ``UNADJUDICATED`` (no listed compound is present -- never substitute a
    "similar" drug) or ``PENDING_CLAIM_REVIEW`` (a listed compound is present;
    direction/effect validation happens in M-4).
    """

    known = {_normalise_compound(name) for name in prism_compounds}
    claim_id = claim["claim_id"]
    if claim["role"] == "confounder":
        return {
            "claim_id": claim_id,
            "adjudication": "NOT_APPLICABLE",
            "reason": "confounder_claim_has_no_drug",
            "matched_prism_compounds": [],
            "no_drug_substitution": True,
        }
    matched: list[str] = []
    for name in claim["prism_drug_names"]:
        normalised = _normalise_compound(name)
        if normalised in known:
            matched.append(name)
    if not matched:
        return {
            "claim_id": claim_id,
            "adjudication": "UNADJUDICATED",
            "reason": "drug_absent_from_prism",
            "matched_prism_compounds": [],
            "no_drug_substitution": True,
        }
    return {
        "claim_id": claim_id,
        "adjudication": "PENDING_CLAIM_REVIEW",
        "reason": "listed_drug_present_in_prism",
        "matched_prism_compounds": sorted(matched),
        "no_drug_substitution": True,
    }


def adjudicate_claims(
    claim_table: Mapping[str, Any],
    prism_compounds: Sequence[str],
) -> dict[str, Any]:
    """Adjudicate every claim's drug availability; never substitutes drugs."""

    if not isinstance(claim_table, Mapping) or not isinstance(claim_table.get("claims"), list):
        raise ClaimTableError(
            [{"path": "claim_table", "code": "invalid_value", "message": "a validated claim table is required"}],
            message="The claim table is invalid.",
        )
    if not isinstance(prism_compounds, Sequence) or isinstance(prism_compounds, (str, bytes)) or not prism_compounds:
        raise ClaimTableError(
            [{"path": "prism_compounds", "code": "invalid_value", "message": "a non-empty compound list is required"}],
            message="The PRISM compound list must be a non-empty list of names.",
        )
    records = [adjudicate_claim_drug(claim, prism_compounds) for claim in claim_table["claims"]]
    counts = {"claims": len(records), "unadjudicated": 0, "pending": 0, "not_applicable": 0}
    for record in records:
        if record["adjudication"] == "UNADJUDICATED":
            counts["unadjudicated"] += 1
        elif record["adjudication"] == "PENDING_CLAIM_REVIEW":
            counts["pending"] += 1
        else:
            counts["not_applicable"] += 1
    return {
        "schema": CLAIM_ADJUDICATION_SCHEMA,
        "table_id": claim_table["table_id"],
        "claim_table_sha256": sha256_bytes(canonical_json_bytes(claim_table)),
        "network_used": False,
        "no_drug_substitution": True,
        "counts": counts,
        "claims": records,
    }


# ---------------------------------------------------------------------------
# Committed synthetic fixture: deterministic self-authored bytes only

_FIXTURE_HEADER = (
    "# SYNTHETIC FIXTURE: self-authored by Cytoweave; not derived from DepMap, CCLE, PRISM or any\n"
    "# other real release. CC0-1.0. Never use as real data.\n"
)

_FIXTURE_README = """# Stage M-1 synthetic source fixture

This directory is the **offline source-lock fixture** for Stage M-1: public
release metadata plus tiny **self-authored synthetic byte files**.  It contains
**no DepMap, CCLE or PRISM data bytes and no slices of those releases** (design
§2: the full matrices are local-only; the repository commits only the lock, the
preregistered claim table, synthetic samples and the builder).

Contents:

- `source_lock.json` -- strict `cytoweave.stage_m.source_lock/v1` lock.  The six
  design §2 sources (DepMap Public 19Q4 v3 bundle, RNA expression, copy number,
  mutation, PRISM Repurposing 19Q4 v4 and the excluded CCLE RPPA matrix) carry
  their fixed release/byte/counts/license metadata.  SHA-256 values are `null`
  and explicitly listed as `unverified` until an opted-in download measures
  them; the RPPA license stays unverified and NOT inherited.
- `literature_claims.json` -- frozen
  `cytoweave.stage_m.literature_claim_table/v1` with the seven design §3 claims
  (BRAF V600E -> BRAF/MEK, EGFR mutation -> EGFR TKI, ERBB2 amplification ->
  HER2 inhibitor, KRAS mutation -> MEK-inhibitor resistance, ALK fusion ->
  crizotinib, tissue/lineage confounder).  Every claim declares
  `drug_absent_policy = UNADJUDICATED` and no substitution.  Two brief-supplied
  PMIDs (15118113, 23714689) are flagged as mismatches with verified
  replacements instead of being silently accepted.
- `synthetic_depmap_expression_sample.tsv`,
  `synthetic_depmap_mutation_sample.tsv`,
  `synthetic_prism_response_sample.tsv`, `synthetic_lineage_sample.tsv` --
  fabricated, clearly labelled rows with `SYN-*` identifiers bound by the lock
  as synthetic sample sources;
- `manifest.json` -- flat fixture manifest with the byte count and SHA-256 of
  every member (manifest.json cannot hash itself);
- this `README.md`.

Regenerate/verify offline:

```bash
python3 tools/data/stage_m_sources.py --check --offline --fixture
python3 tools/data/stage_m_sources.py --write-fixture tests/fixtures/stage_m_sources --force
```

No network is used by either command.
"""

def _tsv_bytes(rows: Sequence[Sequence[str]], comment_lines: Sequence[str]) -> bytes:
    lines = [*comment_lines]
    for row in rows:
        lines.append("\t".join(row))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _fixture_data_files() -> dict[str, bytes]:
    return {
        "synthetic_depmap_expression_sample.tsv": _tsv_bytes(
            [
                ("SYN-CELL-1", "SYN-GENE-1", "3.10"),
                ("SYN-CELL-1", "SYN-GENE-2", "1.25"),
                ("SYN-CELL-1", "SYN-GENE-3", "0.00"),
                ("SYN-CELL-1", "SYN-GENE-4", "2.75"),
                ("SYN-CELL-2", "SYN-GENE-1", "2.40"),
                ("SYN-CELL-2", "SYN-GENE-2", "4.05"),
                ("SYN-CELL-2", "SYN-GENE-3", "0.50"),
                ("SYN-CELL-2", "SYN-GENE-4", "1.10"),
                ("SYN-CELL-3", "SYN-GENE-1", "0.00"),
                ("SYN-CELL-3", "SYN-GENE-2", "2.20"),
                ("SYN-CELL-3", "SYN-GENE-3", "5.15"),
                ("SYN-CELL-3", "SYN-GENE-4", "3.30"),
                ("SYN-CELL-4", "SYN-GENE-1", "4.60"),
                ("SYN-CELL-4", "SYN-GENE-2", "0.95"),
                ("SYN-CELL-4", "SYN-GENE-3", "1.80"),
                ("SYN-CELL-4", "SYN-GENE-4", "2.05"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: synthetic_cell_line_id<TAB>synthetic_gene_id<TAB>log2_tpm_plus_1",
            ],
        ),
        "synthetic_depmap_mutation_sample.tsv": _tsv_bytes(
            [
                ("SYN-CELL-1", "SYN-GENE-1", "SYN-ALT-1"),
                ("SYN-CELL-1", "SYN-GENE-5", "SYN-ALT-2"),
                ("SYN-CELL-2", "SYN-GENE-2", "SYN-ALT-1"),
                ("SYN-CELL-3", "SYN-GENE-5", "SYN-ALT-3"),
                ("SYN-CELL-3", "SYN-GENE-6", "SYN-ALT-2"),
                ("SYN-CELL-4", "SYN-GENE-1", "SYN-ALT-1"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: synthetic_cell_line_id<TAB>synthetic_gene_id<TAB>synthetic_alteration_id",
            ],
        ),
        "synthetic_prism_response_sample.tsv": _tsv_bytes(
            [
                ("SYN-CELL-1", "SYN-DRUG-1", "-0.85"),
                ("SYN-CELL-1", "SYN-DRUG-2", "0.10"),
                ("SYN-CELL-1", "SYN-DRUG-3", "0.42"),
                ("SYN-CELL-2", "SYN-DRUG-1", "-0.30"),
                ("SYN-CELL-2", "SYN-DRUG-2", "0.55"),
                ("SYN-CELL-2", "SYN-DRUG-3", "-1.10"),
                ("SYN-CELL-3", "SYN-DRUG-1", "0.25"),
                ("SYN-CELL-3", "SYN-DRUG-2", "-0.65"),
                ("SYN-CELL-3", "SYN-DRUG-3", "0.05"),
                ("SYN-CELL-4", "SYN-DRUG-1", "-0.40"),
                ("SYN-CELL-4", "SYN-DRUG-2", "0.80"),
                ("SYN-CELL-4", "SYN-DRUG-3", "-0.20"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: synthetic_model_id<TAB>synthetic_compound_id<TAB>synthetic_relative_response",
            ],
        ),
        "synthetic_lineage_sample.tsv": _tsv_bytes(
            [
                ("SYN-CELL-1", "SYN-LINEAGE-1"),
                ("SYN-CELL-2", "SYN-LINEAGE-1"),
                ("SYN-CELL-3", "SYN-LINEAGE-2"),
                ("SYN-CELL-4", "SYN-LINEAGE-2"),
            ],
            [
                _FIXTURE_HEADER.rstrip("\n"),
                "# columns: synthetic_model_id<TAB>synthetic_lineage_id",
            ],
        ),
    }


_SYNTHETIC_SOURCE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "source_id": "synthetic_depmap_expression_sample",
        "name": "Synthetic DepMap-like expression matrix sample (fabricated)",
        "fixture_file": "synthetic_depmap_expression_sample.tsv",
        "file_type": "tsv_matrix",
        "counts": {"cell_lines": 4, "genes": 4},
        "counts_semantics": {
            "cell_lines": "number of SYN-CELL synthetic cell lines in the fabricated sample",
            "genes": "number of SYN-GENE synthetic genes in the fabricated sample",
        },
        "notes": "Fabricated sample standing in for the local-only CCLE expression matrix shape.",
    },
    {
        "source_id": "synthetic_depmap_mutation_sample",
        "name": "Synthetic DepMap-like mutation table sample (fabricated)",
        "fixture_file": "synthetic_depmap_mutation_sample.tsv",
        "file_type": "tsv_table",
        "counts": {"cell_lines": 4, "alterations": 6},
        "counts_semantics": {
            "cell_lines": "number of SYN-CELL synthetic cell lines in the fabricated sample",
            "alterations": "number of SYN-ALT synthetic alteration rows in the fabricated sample",
        },
        "notes": "Fabricated sample standing in for the local-only CCLE mutation matrix shape.",
    },
    {
        "source_id": "synthetic_prism_response_sample",
        "name": "Synthetic PRISM-like response table sample (fabricated)",
        "fixture_file": "synthetic_prism_response_sample.tsv",
        "file_type": "tsv_table",
        "counts": {"models": 4, "compounds": 3},
        "counts_semantics": {
            "models": "number of SYN-CELL synthetic models in the fabricated sample",
            "compounds": "number of SYN-DRUG synthetic compounds in the fabricated sample",
        },
        "notes": "Fabricated sample standing in for the local-only PRISM response table shape.",
    },
    {
        "source_id": "synthetic_lineage_sample",
        "name": "Synthetic tissue/lineage annotation sample (fabricated)",
        "fixture_file": "synthetic_lineage_sample.tsv",
        "file_type": "tsv_annotation",
        "counts": {"models": 4, "lineages": 2},
        "counts_semantics": {
            "models": "number of SYN-CELL synthetic models in the fabricated sample",
            "lineages": "number of SYN-LINEAGE synthetic lineage labels in the fabricated sample",
        },
        "notes": "Fabricated sample standing in for the tissue/lineage confounder annotation.",
    },
)


def _fixture_synthetic_sources(data_files: Mapping[str, bytes]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for spec in _SYNTHETIC_SOURCE_SPECS:
        raw = data_files[spec["fixture_file"]]
        source = {
            "source_id": spec["source_id"],
            "layer": "fixture",
            "kind": "data_file",
            "name": spec["name"],
            "url": f"fixture://stage_m_sources/{spec['fixture_file']}",
            "download_urls": [],
            "portal_url": None,
            "figshare_doi": None,
            "release": "synthetic-v1",
            "file_type": spec["file_type"],
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "counts": dict(spec["counts"]),
            "counts_semantics": dict(spec["counts_semantics"]),
            "bundle_source_id": None,
            "license": {
                "status": "verified",
                "id": "CC0-1.0",
                "uri": "https://creativecommons.org/publicdomain/zero/1.0/",
                "attribution": "Cytoweave self-authored synthetic fixture; no third-party bytes",
                "redistribution": "allowed",
                "basis": "self-authored fixture; project license CC0-1.0",
                "scope": "self-authored synthetic sample TSV",
            },
            "availability": {
                "status": "synthetic",
                "method": "SYNTHETIC",
                "checked_at": DECLARED_RETRIEVED_AT,
                "http_status": None,
                "note": "self-authored synthetic sample; no network probe and no real source bytes",
            },
            "optional": False,
            "excluded": False,
            "local_only": False,
            "unverified": [],
            "notes": spec["notes"],
        }
        source["unverified"] = _derived_unverified(source)
        sources.append(source)
    return sources


_FIXTURE_SOURCE_FILES = {
    spec["source_id"]: spec["fixture_file"] for spec in _SYNTHETIC_SOURCE_SPECS
}


def _fixture_lock(data_files: Mapping[str, bytes], claims: Mapping[str, Any]) -> dict[str, Any]:
    lock = declared_source_lock()
    lock = json.loads(canonical_json_bytes(lock))
    lock["lock_id"] = "stage_m_sources_fixture_v1"
    lock["lock_kind"] = "synthetic_fixture"
    lock["claim_table_sha256"] = sha256_bytes(canonical_json_bytes(claims))
    lock["sources"] = [*lock["sources"], *_fixture_synthetic_sources(data_files)]
    return lock


def synthetic_fixture_files() -> dict[str, bytes]:
    """Generate the committed fixture entirely in memory (deterministic)."""

    data_files = _fixture_data_files()
    claims = declared_claim_table()
    lock = _fixture_lock(data_files, claims)
    files: dict[str, bytes] = {
        "README.md": _FIXTURE_README.encode("utf-8"),
        "source_lock.json": canonical_json_bytes(lock),
        "literature_claims.json": canonical_json_bytes(claims),
    }
    files.update(data_files)
    roles: dict[str, str] = {
        "README.md": "documentation",
        "source_lock.json": "source_lock",
        "literature_claims.json": "literature_claims",
    }
    for name in data_files:
        roles[name] = "synthetic_source_bytes"
    entries = []
    for name in sorted(files):
        raw = files[name]
        entries.append(
            {
                "path": name,
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "role": roles[name],
            }
        )
    manifest = {
        "schema": SOURCE_FIXTURE_MANIFEST_SCHEMA,
        "fixture_id": "stage_m_sources_fixture_v1",
        "description": (
            "Stage M-1 metadata source lock, preregistered literature claims and self-authored "
            "synthetic sample bytes; no real DepMap/CCLE/PRISM data."
        ),
        "lock_path": "source_lock.json",
        "lock_sha256": sha256_bytes(files["source_lock.json"]),
        "claim_table_path": "literature_claims.json",
        "claim_table_sha256": sha256_bytes(files["literature_claims.json"]),
        "source_files": [{"source_id": source_id, "path": path} for source_id, path in sorted(_FIXTURE_SOURCE_FILES.items())],
        "no_real_data": True,
        "network_used": False,
        "files": entries,
    }
    files["manifest.json"] = canonical_json_bytes(manifest)
    return files


# ---------------------------------------------------------------------------
# Committed fixture loading, verification and maintenance


def _load_json_file(path: Path, *, label: str, max_bytes: int) -> Any:
    if not path.is_file():
        raise SourceLockError(
            [{"path": path.name, "code": "missing_file", "message": f"{label} is absent"}],
            message=f"The Stage M-1 {label} is missing.",
        )
    if path.stat().st_size > max_bytes:
        raise SourceLockError(
            [{"path": path.name, "code": "file_too_large", "message": f"{label} is too large"}],
            message=f"The Stage M-1 {label} is too large.",
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceLockError(
            [{"path": path.name, "code": "invalid_json", "message": f"cannot parse {label} ({type(error).__name__})"}],
            message=f"The Stage M-1 {label} is not valid JSON.",
        ) from None


def load_fixture_manifest(fixture_dir: Path) -> dict[str, Any]:
    """Load and strictly verify the flat fixture manifest and member bytes."""

    directory = Path(fixture_dir)
    manifest_path = directory / "manifest.json"
    manifest = _load_json_file(manifest_path, label="fixture manifest", max_bytes=MAX_LOCK_BYTES)
    expected_keys = frozenset(
        {
            "schema",
            "fixture_id",
            "description",
            "lock_path",
            "lock_sha256",
            "claim_table_path",
            "claim_table_sha256",
            "source_files",
            "no_real_data",
            "network_used",
            "files",
        }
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
        claim_path = manifest.get("claim_table_path")
        if not _is_safe_relative_name(claim_path):
            _fail(errors, "claim_table_path", "invalid_value", "must be a single safe relative file name")
        for field in ("lock_sha256", "claim_table_sha256"):
            if not isinstance(manifest.get(field), str) or not _SHA256_RE.match(manifest[field]):
                _fail(errors, field, "invalid_value", "must be a lowercase SHA-256")
        source_files = manifest.get("source_files")
        if _require_list(source_files, "source_files", errors):
            bound_paths: set[str] = set()
            for index, item in enumerate(source_files):
                path = f"source_files[{index}]"
                if not _require_mapping(item, path, errors):
                    continue
                _check_keys(item, frozenset({"source_id", "path"}), path, errors)
                _require_text(item.get("source_id"), f"{path}.source_id", errors, pattern=_SOURCE_ID_RE)
                name = item.get("path")
                if not _is_safe_relative_name(name):
                    _fail(errors, f"{path}.path", "invalid_value", "must be a single safe relative file name")
                elif name in bound_paths:
                    _fail(errors, f"{path}.path", "duplicate", "a fixture byte file is bound twice")
                else:
                    bound_paths.add(name)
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
                _fail(errors, "files", "manifest_mismatch", "fixture directory members do not exactly match the manifest")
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
            if lock_entry is not None and lock_entry.get("sha256") != manifest.get("lock_sha256"):
                _fail(errors, "lock_sha256", "sha256_mismatch", "manifest lock digest is inconsistent with its file entry")
            claim_entry = declared.get(str(claim_path))
            if claim_entry is not None and claim_entry.get("sha256") != manifest.get("claim_table_sha256"):
                _fail(
                    errors,
                    "claim_table_sha256",
                    "sha256_mismatch",
                    "manifest claim-table digest is inconsistent with its file entry",
                )
    drift_codes = {"byte_mismatch", "sha256_mismatch", "manifest_mismatch"}
    _raise_if(
        errors,
        message="The Stage M-1 fixture manifest failed strict validation or its bytes drifted.",
        exit_code=EXIT_MISMATCH if any(item["code"] in drift_codes for item in errors) else EXIT_REFUSED,
    )
    return dict(manifest)


def load_fixture_claims(fixture_dir: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    directory = Path(fixture_dir)
    manifest = manifest if manifest is not None else load_fixture_manifest(directory)
    path = directory / manifest["claim_table_path"]
    payload = _load_json_file(path, label="literature-claim table", max_bytes=MAX_CLAIM_TABLE_BYTES)
    if sha256_bytes(path.read_bytes()) != manifest["claim_table_sha256"]:
        raise SourceLockError(
            [{"path": manifest["claim_table_path"], "code": "sha256_mismatch", "message": "claim-table digest does not match the manifest"}],
            message="The Stage M-1 fixture claim table digest does not match the manifest.",
            exit_code=EXIT_MISMATCH,
        )
    return validate_claim_table(payload)


def load_fixture_lock(fixture_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the committed fixture lock after verifying manifest, lock and claims."""

    directory = Path(fixture_dir)
    manifest = load_fixture_manifest(directory)
    lock_path = directory / manifest["lock_path"]
    raw = lock_path.read_bytes()
    if sha256_bytes(raw) != manifest["lock_sha256"]:
        raise SourceLockError(
            [{"path": manifest["lock_path"], "code": "sha256_mismatch", "message": "lock digest does not match the manifest"}],
            message="The Stage M-1 fixture lock digest does not match the manifest.",
            exit_code=EXIT_MISMATCH,
        )
    payload = _load_json_file(lock_path, label="source lock", max_bytes=MAX_LOCK_BYTES)
    lock = validate_source_lock(payload, lock_kind="synthetic_fixture")
    claims = load_fixture_claims(directory, manifest)
    if lock["claim_table_sha256"] != manifest["claim_table_sha256"]:
        raise SourceLockError(
            [{"path": "claim_table_sha256", "code": "sha256_mismatch", "message": "lock and manifest bind different claim tables"}],
            message="The Stage M-1 lock does not bind the fixture claim table.",
            exit_code=EXIT_MISMATCH,
        )
    if lock["claim_table_sha256"] != sha256_bytes(canonical_json_bytes(claims)):
        raise SourceLockError(
            [{"path": "claim_table_sha256", "code": "sha256_mismatch", "message": "claim-table digest does not match the lock"}],
            message="The Stage M-1 fixture claim table does not match the lock digest.",
            exit_code=EXIT_MISMATCH,
        )
    _verify_fixture_source_bytes(lock, manifest, directory)
    return lock, claims, manifest


def _verify_fixture_source_bytes(
    lock: Mapping[str, Any],
    manifest: Mapping[str, Any],
    directory: Path,
) -> None:
    manifest_files = {item["path"]: item for item in manifest["files"]}
    errors: list[dict[str, str]] = []
    bound: dict[str, str] = {item["source_id"]: item["path"] for item in manifest["source_files"]}
    synthetic_sources = [
        source for source in lock["sources"] if source["availability"]["status"] == "synthetic"
    ]
    if not synthetic_sources:
        _fail(errors, "sources", "fixture_file_required", "the fixture lock must bind at least one synthetic sample")
    seen_paths: set[str] = set()
    for source in synthetic_sources:
        source_id = source["source_id"]
        path = bound.get(source_id)
        if path is None:
            _fail(errors, f"sources.{source_id}", "fixture_file_required", "synthetic source is not bound in the manifest")
            continue
        if path in seen_paths:
            _fail(errors, f"sources.{source_id}", "duplicate", "a fixture file may only be bound by one source")
            continue
        seen_paths.add(path)
        candidate = directory / path
        if candidate.is_symlink() or not candidate.is_file():
            _fail(errors, f"sources.{source_id}", "missing_file", "declared fixture file is absent")
            continue
        raw = candidate.read_bytes()
        if len(raw) > MAX_FIXTURE_FILE_BYTES:
            _fail(errors, f"sources.{source_id}", "fixture_too_large", "a synthetic fixture byte file must stay tiny")
        if source.get("bytes") != len(raw):
            _fail(errors, f"sources.{source_id}.bytes", "byte_mismatch", "declared bytes do not match the committed file")
        if source.get("sha256") != sha256_bytes(raw):
            _fail(errors, f"sources.{source_id}.sha256", "sha256_mismatch", "declared SHA-256 does not match the committed file")
        entry = manifest_files.get(path)
        if entry is None or entry.get("sha256") != sha256_bytes(raw):
            _fail(errors, f"sources.{source_id}", "sha256_mismatch", "fixture file is not the manifest member")
    _raise_if(
        errors,
        message="Fixture-bound lock bytes do not match the committed fixture.",
        exit_code=EXIT_MISMATCH,
    )


def check_fixture(fixture_dir: Path | None = None) -> dict[str, Any]:
    """Verify a committed fixture byte-for-byte against code-generated bytes."""

    directory = Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
    lock, claims, manifest = load_fixture_lock(directory)
    generated = synthetic_fixture_files()
    try:
        actual_names = sorted(entry.name for entry in directory.iterdir())
    except OSError as error:  # pragma: no cover - defensive
        raise SourceLockError(
            [{"path": "$", "code": "missing_file", "message": f"cannot list fixture ({type(error).__name__})"}],
            message="The Stage M-1 fixture directory cannot be listed.",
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
        message="The committed Stage M-1 fixture does not match the deterministic generator.",
        exit_code=EXIT_MISMATCH,
    )
    return build_check_report(lock, claims, mode="fixture", fixture_manifest=manifest)


def check_declared() -> dict[str, Any]:
    """Validate the built-in declared lock template and claim table (no network)."""

    lock = validate_source_lock(declared_source_lock(), lock_kind="declared_template")
    claims = validate_claim_table(declared_claim_table())
    if lock["claim_table_sha256"] != sha256_bytes(canonical_json_bytes(claims)):
        raise SourceLockError(
            [{"path": "claim_table_sha256", "code": "sha256_mismatch", "message": "declared lock and claim table disagree"}],
            message="The declared Stage M-1 lock does not bind the declared claim table.",
            exit_code=EXIT_MISMATCH,
        )
    return build_check_report(lock, claims, mode="declared")


def check_lock_file(lock_path: Path, claims_path: Path | None = None) -> dict[str, Any]:
    """Validate an explicit local lock file (and optionally its claim table)."""

    path = Path(lock_path)
    payload = _load_json_file(path, label="source lock", max_bytes=MAX_LOCK_BYTES)
    lock = validate_source_lock(payload)
    claims: dict[str, Any] | None = None
    if claims_path is not None:
        claims_payload = _load_json_file(Path(claims_path), label="literature-claim table", max_bytes=MAX_CLAIM_TABLE_BYTES)
        claims = validate_claim_table(claims_payload)
        digest = sha256_bytes(canonical_json_bytes(claims))
        if lock["claim_table_sha256"] != digest:
            raise SourceLockError(
                [{"path": "claim_table_sha256", "code": "sha256_mismatch", "message": "lock does not bind this claim table"}],
                message="The Stage M-1 lock does not bind the given claim table.",
                exit_code=EXIT_MISMATCH,
            )
    else:
        claims = declared_claim_table()
    return build_check_report(lock, claims, mode="lock")


# ---------------------------------------------------------------------------
# Explicitly opted-in metadata probe (bounded, writes nothing)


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
    if parts.scheme != "https" or not parts.hostname:
        raise ProbeRefused(f"probes require an absolute https URL, got {url!r}")
    host = parts.hostname.lower()
    allowed = any(host == name or host.endswith("." + name) for name in PROBE_ALLOWED_HOSTS)
    if not allowed:
        raise ProbeRefused(f"probes are limited to the reviewed Stage M hosts {list(PROBE_ALLOWED_HOSTS)}, got {host!r}")
    return host


def _header_value(headers: Any, name: str) -> Any:
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    try:
        return getter(name)
    except (KeyError, TypeError):  # pragma: no cover - defensive
        return None


def _normalise_last_modified(value: Any) -> str | None:
    if value is None or not isinstance(value, str):
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalise_etag(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"')
    return cleaned or None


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


def _default_fetch(url: str, temp_path: Path, timeout: float, max_bytes: int) -> dict[str, Any]:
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
                    raise DownloadFailure(f"download exceeded the {max_bytes}-byte cap; the partial file was discarded")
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
        if source.get("excluded"):
            continue
        if not source.get("download_urls"):
            continue
        if source["availability"]["status"] not in {"declared", "available"}:
            continue
        if wanted and source["source_id"] not in wanted:
            continue
        selected.append(source)
    if not selected:
        raise SourceLockError(
            [
                {
                    "path": "sources",
                    "code": "no_download_targets",
                    "message": (
                        "no source declares a file-level https download URL; resolve the figshare file URLs "
                        "into a reviewed local lock first (never guessed here)"
                    ),
                }
            ],
            message="No downloadable Stage M-1 source matches the request.",
        )
    return selected


def download_sources(
    lock: Mapping[str, Any],
    output_dir: Path,
    *,
    source_ids: Sequence[str] | None = None,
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
            message="Stage M-1 refuses to download source data inside the repository.",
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
    selected = _download_targets(lock, source_ids)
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
        download_url = source["download_urls"][0]
        basename = _sanitise_filename(Path(urlsplit(download_url).path).name or source_id)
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
            meta = dict(fetch(download_url, temp_path, float(timeout), int(max_file_bytes)))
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
                [{"path": source_id, "code": "sha256_mismatch", "message": "the downloaded SHA-256 does not match the pinned lock; source drift"}],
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
                "url": download_url,
                "actual_url": actual_url if isinstance(actual_url, str) else download_url,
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
    receipt = _load_json_file(path, label="download receipt", max_bytes=MAX_LOCK_BYTES)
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

    del allow_repo_lock  # reserved for callers that write the result
    receipt = _load_receipt(download_dir)
    files = {item["source_id"]: item for item in receipt["files"]}
    lock = json.loads(canonical_json_bytes(template_lock))
    for source in lock["sources"]:
        record = files.get(source["source_id"])
        if record is None:
            continue
        source["bytes"] = record["bytes"]
        source["sha256"] = record["sha256"]
        source["availability"] = {
            "status": "available",
            "method": "GET",
            "checked_at": receipt["retrieved_at"],
            "http_status": 200,
            "note": "bytes/SHA-256 re-pinned from the local-only download receipt; no network was used by the build.",
        }
        source["unverified"] = _derived_unverified(source)
    lock["lock_kind"] = "locally_built"
    lock["retrieved_at"] = max([receipt["retrieved_at"], lock["retrieved_at"]])
    lock["template_sha256"] = sha256_bytes(canonical_json_bytes(template_lock))
    # Re-derive the lock-level unverified claims from the re-pinned sources, so a
    # built lock never keeps claiming "SHA unverified until download" for a file
    # that was just downloaded and hashed.
    lock["unverified"] = sorted(
        {
            f"{source['source_id']}.{field}"
            for source in lock["sources"]
            for field in source["unverified"]
        }
    )
    validate_source_lock(lock)
    return lock


# ---------------------------------------------------------------------------
# Fixture maintenance / template writers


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


def _guard_repo_write(path: Path, *, allow_repo_write: bool, label: str) -> None:
    if _is_within(path, ROOT) and not allow_repo_write:
        raise SourceLockError(
            [
                {
                    "path": "output",
                    "code": "output_inside_repository",
                    "message": "pass --allow-repo-files for a reviewed in-repository template/claim write",
                }
            ],
            message=f"Refusing to write the Stage M-1 {label} inside the repository without an explicit review flag.",
        )


def write_declared_template(output_dir: Path, *, allow_repo_write: bool = False) -> dict[str, Any]:
    directory = Path(output_dir)
    _guard_repo_write(directory, allow_repo_write=allow_repo_write, label="template")
    directory.mkdir(parents=True, exist_ok=True)
    lock_bytes = declared_lock_bytes()
    claim_bytes = declared_claim_bytes()
    (directory / "source_lock.template.json").write_bytes(lock_bytes)
    (directory / "literature_claims.template.json").write_bytes(claim_bytes)
    return {
        "source_lock": len(lock_bytes),
        "literature_claims": len(claim_bytes),
        "source_lock_sha256": sha256_bytes(lock_bytes),
        "claim_table_sha256": sha256_bytes(claim_bytes),
    }


def write_built_lock(
    template_lock: Mapping[str, Any],
    download_dir: Path,
    output: Path,
    *,
    allow_repo_write: bool = False,
) -> dict[str, Any]:
    path = Path(output)
    _guard_repo_write(path, allow_repo_write=allow_repo_write, label="built lock")
    lock = build_lock(template_lock, download_dir)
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
    if isinstance(error, ClaimTableError):
        error_name = "claim_table_error"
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
    claims_path: Path | None,
    out: TextIO | None = None,
) -> int:
    """``--check``: deterministic offline validation; never reads the network."""

    if not offline:
        _emit(
            _error_payload(
                "check",
                "offline_required",
                "Checking is offline by design: pass --offline explicitly; M-1 never fetches implicitly.",
                exit_code=EXIT_REFUSED,
            ),
            out,
        )
        return EXIT_REFUSED
    if fixture and lock_path is not None:
        _emit(
            _error_payload("check", "mode_conflict", "--fixture and --lock are mutually exclusive.", exit_code=EXIT_REFUSED),
            out,
        )
        return EXIT_REFUSED
    if claims_path is not None and fixture:
        _emit(
            _error_payload("check", "mode_conflict", "--fixture already binds its claim table; omit --claims.", exit_code=EXIT_REFUSED),
            out,
        )
        return EXIT_REFUSED
    try:
        if fixture:
            report = check_fixture(fixture_dir)
        elif lock_path is not None:
            report = check_lock_file(lock_path, claims_path)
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
            "message": "Offline deterministic Stage M-1 source-lock/claim-table check; no network was used and nothing was written.",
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
        if source.get("excluded"):
            continue
        if not _is_absolute_url(source["url"], schemes=("https",)):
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
            _emit(_error_payload("probe", "probe_refused", str(error), exit_code=EXIT_REFUSED), out)
            return EXIT_REFUSED
        except ProbeFailure as error:
            _emit(_error_payload("probe", "probe_failed", str(error), exit_code=EXIT_PROBE_FAILED), out)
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
        _emit(_error_payload("download", "download_failed", str(error), exit_code=EXIT_DOWNLOAD_FAILED), out)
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
        payload = _load_json_file(Path(template_path), label="source lock", max_bytes=MAX_LOCK_BYTES)
        validate_source_lock(payload)
        built = write_built_lock(payload, download_dir, output, allow_repo_write=allow_repo_lock)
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
    report = build_check_report(built, declared_claim_table(), mode="lock")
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


def run_write_fixture(target: Path, *, force: bool, out: TextIO | None = None) -> int:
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


def run_write_template(output_dir: Path, *, allow_repo_lock: bool, out: TextIO | None = None) -> int:
    try:
        summary = write_declared_template(output_dir, allow_repo_write=allow_repo_lock)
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
            **summary,
            "exit_code": EXIT_OK,
        },
        out,
    )
    return EXIT_OK


def _load_lock_for_mode(fixture: bool, fixture_dir: Path | None, lock_path: Path | None) -> Mapping[str, Any]:
    if fixture:
        lock, _claims, _manifest = load_fixture_lock(
            Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
        )
        return lock
    if lock_path is not None:
        payload = _load_json_file(Path(lock_path), label="source lock", max_bytes=MAX_LOCK_BYTES)
        return validate_source_lock(payload)
    return validate_source_lock(declared_source_lock(), lock_kind="declared_template")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage_m_sources.py",
        description=(
            "Stage M-1 source lock and literature-claim table: deterministic offline checks, explicitly "
            "opted-in metadata probes, local-only downloads outside the repository and offline lock builds. "
            "No network is used by default."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes: 0 ok, 1 byte/digest mismatch, 2 schema/tamper/usage/policy refusal, "
            "3 probe transport/size failure, 4 download transport failure."
        ),
    )
    parser.add_argument("--check", action="store_true", help="validate a lock and claim table offline (default mode)")
    parser.add_argument("--offline", action="store_true", help="required by --check: assert that no network is used")
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="use the committed synthetic fixture (tests/fixtures/stage_m_sources)",
    )
    parser.add_argument(
        "--fixture-dir",
        type=Path,
        default=None,
        help="explicit fixture directory (default: tests/fixtures/stage_m_sources)",
    )
    parser.add_argument("--lock", type=Path, default=None, help="validate an explicit local lock file")
    parser.add_argument("--claims", type=Path, default=None, help="validate an explicit local claim-table file")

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
    parser.add_argument("--output", type=Path, default=None, help="local output directory / file path")
    parser.add_argument(
        "--ack-local-only",
        action="store_true",
        help="acknowledge that downloaded full sources are local-only and may never be committed",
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
        "--allow-repo-files",
        action="store_true",
        help="allow writing templates/locks inside the repository after explicit review",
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
        help="write the declared lock + claim-table templates into a directory for review",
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
            claims_path=args.claims,
        )

    if args.write_fixture is not None:
        return run_write_fixture(args.write_fixture, force=args.force)

    if args.write_template is not None:
        return run_write_template(args.write_template, allow_repo_lock=args.allow_repo_files)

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
            allow_repo_lock=args.allow_repo_files,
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
            ack_local_only=True,
            timeout=args.timeout,
            max_file_bytes=args.max_file_bytes,
            max_total_bytes=args.max_total_bytes,
        )

    raise AssertionError("unreachable mode")  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
