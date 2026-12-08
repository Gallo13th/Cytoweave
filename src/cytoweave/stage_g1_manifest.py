"""Stage G1 real-pathway structural verification and auditable manifest.

This module is a read-only *verification and provenance* layer over the existing
Stage G1 Rhea slice (:mod:`cytoweave.stage_g_rhea`).  It re-derives the fixed
Rhea source identity, the four-state reaction structure, the five explicit
buffered cofactors, the independent synthetic kinetic overlays, the
preregistered pyrimidine-conservation certificate and the E0/E1/ProblemSpec
digests, then records them in a deterministic JSON manifest whose blocking
checks must all pass.

The manifest stops at the **structure + declared synthetic kinetics + explicit
buffers** boundary.  It deliberately does not import or read any observation
fixture, bind observations, evaluate a likelihood, fit parameters or infer a
rate: a later data-integration stage may attach real observations to the same
structure, but this module never does so.  ``structure`` does expose the
handoff metadata (observed/mapped/unmapped analytes and the exact state/ChEBI
identity) so that the data stage can reuse it without re-deriving chemistry.

Auditability properties
-----------------------
* every blocking check is recorded with an ID, category, requirement, status
  and evidence; a manifest with a failing blocking check cannot be built;
* the exported JSON has a deterministic ``manifest_digest`` computed over its
  canonical payload;
* :func:`verify_stage_g1_manifest` rebuilds the manifest from the pinned bytes
  and reports per-section digest mismatches, missing/extra sections, opened
  fit/rate gates and trainable parameters instead of trusting the input;
* the provenance chain records SHA-256 links from the snapshot bytes through
  every declared artifact to the bound problem.

Non-claims: nothing here validates real kinetics, absolute concentration,
reaction flux, a biological mechanism or parameter identifiability.  Those are
recorded as non-blocking ``NOT_TESTABLE`` checks, never as passes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import partial
import hashlib
import json
import math
import numbers
from pathlib import Path
from typing import Any

import numpy as np

from . import stage_g_rhea as g1
from .backends import SimulationResult, compile as compile_backend, simulate
from .errors import (
    ContractError,
    Diagnostic,
    Severity,
    TestStatus,
    ValidationReport,
    contract_fail,
)
from .reaction import state_change_matrix
from .rhea_source import RheaSnapshot, load_rhea_snapshot
from .specs import FrozenSpec, stable_digest


# ---------------------------------------------------------------------------
# Manifest identity, pinned audit expectations and check vocabulary

#: Schema tag carried by every exported manifest.
MANIFEST_SCHEMA = "cytoweave.stage_g1.real_pathway_manifest/v1"

#: Stable manifest identity.
MANIFEST_ID = "stage-g1-real-pathway-integration-manifest"

#: Manifest contract version.
MANIFEST_VERSION = "1.0.0"

#: Ordered sections of the deterministic payload.
MANIFEST_SECTIONS: tuple[str, ...] = (
    "schema",
    "manifest_id",
    "manifest_version",
    "source",
    "structure",
    "buffers",
    "synthetic_kinetics",
    "conservation",
    "assembly",
    "claims",
    "readiness",
    "checks",
    "provenance",
)

#: Pinned directed Rhea reactions expected in the G1 slice.
EXPECTED_REACTION_IDS: tuple[str, ...] = ("RHEA:19890", "RHEA:24401", "RHEA:25099")

#: Pinned dynamic-state identity, in declared state order.
EXPECTED_STATE_CHEBI: Mapping[str, str] = {
    "UMP": "CHEBI:57865",
    "UDP": "CHEBI:58223",
    "UTP": "CHEBI:46398",
    "UDP_glucose": "CHEBI:58885",
}

#: Pinned buffered-cofactor species identity, in declared order.
EXPECTED_BUFFER_IDS: tuple[str, ...] = tuple(item[1] for item in g1.G1_BUFFER_IDS)

#: Taxonomy of the fixed UniProt enzyme evidence.
EXPECTED_TAXON_ID = 7227
#: Organism name recorded with the enzyme evidence.
EXPECTED_ORGANISM = "Drosophila melanogaster"
#: Declared well-mixed compartment.
EXPECTED_COMPARTMENT = "cytosol"

#: Claims that must stay disabled for the manifest to be acceptable.
REQUIRED_DISABLED_CLAIMS: tuple[str, ...] = (
    "claim.absolute_concentration",
    "claim.absolute_rate",
    "claim.reaction_flux",
    "claim.kcat",
    "claim.km",
    "claim.identified_parameters",
    "claim.unique_dynamics",
    "claim.biological_mechanism",
    "claim.parameter_estimate",
)

#: Readiness gates that must be hard ``False`` in a structure-only manifest.
REQUIRED_FALSE_GATES: tuple[str, ...] = (
    "simulation_ready",
    "fit_ready",
    "identify_ready",
    "real_kinetics_claimed",
    "rate_inference_attempted",
    "absolute_concentration_claimed",
)

#: Readiness gates that must be ``True`` in any built manifest.
REQUIRED_TRUE_GATES: tuple[str, ...] = (
    "source_pinned",
    "structure_ready",
    "entity_map_ready",
    "buffers_explicit",
    "synthetic_kinetics_complete",
    "assembly_ready",
    "problem_bound",
)

#: Every blocking check ID emitted by the default structure-only manifest.
MANIFEST_CHECK_IDS: tuple[str, ...] = (
    "SRC-SNAPSHOT-BYTES",
    "SRC-RAW-DOCUMENTS",
    "SRC-LICENSE",
    "SRC-RELEASE",
    "SRC-ENTITY-MAP",
    "STRUCT-REACTIONS",
    "STRUCT-ENTITY-MAP-EXACT",
    "STRUCT-STOICHIOMETRY",
    "STRUCT-CONSERVATION-CERTIFICATE",
    "STRUCT-CONTEXT",
    "BUF-EXPLICIT-SPECIES",
    "BUF-APPROXIMATIONS",
    "BUF-FIXED-CLOSURES",
    "BUF-NAMED-CONSTANTS",
    "KIN-OVERLAY-COVERAGE",
    "KIN-SYNTHETIC-EVIDENCE",
    "KIN-DECLARED-RATE-VALUES",
    "KIN-REACTANT-FACTORS",
    "ASM-DIGESTS",
    "ASM-DETERMINISTIC-REPLAY",
    "PRB-BINDING-CLOSED",
    "PRB-NO-DATA-SURFACE",
    "GATE-FIT-IDENTIFY-CLOSED",
    "GATE-RATE-INFERENCE-CLOSED",
    "STRUCT-ENZYME-REVIEW",
    "CLAIM-REAL-KINETICS-NOT-VALIDATED",
    "CLAIM-ABSOLUTE-CONCENTRATION-NOT-VALIDATED",
    "EXEC-SYNTHETIC-ODE",
)

_DIGEST_LENGTH = 64


# ---------------------------------------------------------------------------
# Small helpers


_fail = partial(contract_fail, stage="compile")


def _require(condition: bool, code: str, path: str, expected: Any, actual: Any, *, remedy: str = "") -> None:
    if not condition:
        _fail(code, path, expected, actual, remedy=remedy)


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("E-SCHEMA-001", path, "a non-empty string", value)
    return value


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        _fail(
            "E-SOURCE-001", "/source", "a readable pinned source file", str(error),
            remedy="Restore the pinned bytes; the manifest never accepts an unreadable source.",
        )


def _display_path(path: Path) -> str:
    """Return a repository-relative path when possible, else an absolute path."""

    resolved = Path(path).resolve()
    root = Path(__file__).resolve().parents[2]
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _plain(value: Any) -> Any:
    """Recursively convert a manifest value to deterministic JSON-compatible data."""

    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            _fail("E-SERIAL-001", "/manifest", "a finite manifest number", value)
        return number
    if isinstance(value, Mapping):
        return {
            str(key): _plain(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    _fail("E-SERIAL-001", "/manifest", "a JSON-compatible manifest value", type(value).__name__)


def _state_for_canonical(canonical_id: str) -> str:
    for analyte, state_id in g1.G1_STATE_IDS:
        if analyte == canonical_id:
            return state_id
    _fail(
        "E-SOURCE-004", "/structure/mapped_analytes",
        "one of the four declared pyrimidine analyte labels", canonical_id,
        remedy="Never guess a dynamic-state identity from a name.",
    )


def _dynamic_channel_id(reaction: Any, projection: Any) -> str:
    """Independently derive the G1 channel ID from the fixed reaction structure."""

    def single(participants: Any) -> str:
        dynamic = [
            participant for participant in participants
            if participant.chebi_id in projection.canonical_by_chebi
        ]
        _require(
            len(dynamic) == 1, "E-CAP-001",
            f"/structure/reactions/{reaction.reaction_id}",
            "exactly one mapped dynamic participant per reaction side",
            tuple(item.chebi_id for item in dynamic),
        )
        return _state_for_canonical(projection.canonical_by_chebi[dynamic[0].chebi_id])

    return f"{single(reaction.reactants)}_to_{single(reaction.products)}"


def _independent_stoichiometry(
    projection: Any,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[tuple[str, str], float]]:
    """Recompute ``S[state, reaction]`` from the fixed reaction participants.

    This deliberately does not call the G1 private helper: the audit recomputes
    the chemistry from the pinned structure and then compares it against the
    assembled model.
    """

    state_ids = tuple(state_id for _, state_id in g1.G1_STATE_IDS)
    reaction_ids = tuple(item.reaction_id for item in projection.reactions)
    values = {(state_id, reaction_id): 0.0 for state_id in state_ids for reaction_id in reaction_ids}
    for reaction in projection.reactions:
        for sign, participants in ((-1.0, reaction.reactants), (1.0, reaction.products)):
            dynamic = [
                participant for participant in participants
                if participant.chebi_id in projection.canonical_by_chebi
            ]
            _require(
                len(dynamic) == 1, "E-CAP-001",
                f"/structure/reactions/{reaction.reaction_id}",
                "exactly one mapped dynamic participant per reaction side",
                tuple(item.chebi_id for item in dynamic),
            )
            participant = dynamic[0]
            state_id = _state_for_canonical(projection.canonical_by_chebi[participant.chebi_id])
            values[(state_id, reaction.reaction_id)] += sign * participant.coefficient
    return state_ids, reaction_ids, values


class _Checks:
    """Collects immutable :class:`ManifestCheck` records for one build."""

    def __init__(self) -> None:
        self.items: list[ManifestCheck] = []

    def record(
        self,
        check_id: str,
        category: str,
        requirement: str,
        status: TestStatus | str,
        evidence: str,
        *,
        blocking: bool = True,
    ) -> None:
        self.items.append(ManifestCheck(
            check_id=check_id,
            category=category,
            requirement=requirement,
            status=status,
            evidence=evidence,
            blocking=blocking,
        ))

    def passed(self, check_id: str, category: str, requirement: str, evidence: str, *, blocking: bool = True) -> None:
        self.record(check_id, category, requirement, TestStatus.PASS, evidence, blocking=blocking)

    def not_testable(self, check_id: str, category: str, requirement: str, evidence: str) -> None:
        self.record(check_id, category, requirement, TestStatus.NOT_TESTABLE, evidence, blocking=False)

    def failed(self, check_id: str, category: str, requirement: str, evidence: str) -> None:
        self.record(check_id, category, requirement, TestStatus.FAIL, evidence, blocking=True)

    def finish(self) -> tuple[ManifestCheck, ...]:
        return tuple(self.items)


# ---------------------------------------------------------------------------
# Immutable manifest records


@dataclass(frozen=True)
class ManifestCheck(FrozenSpec):
    """One auditable structural verification check with an explicit status."""

    check_id: str
    category: str
    requirement: str
    status: TestStatus | str
    evidence: str
    blocking: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", TestStatus(self.status))
        for name in ("check_id", "category", "requirement", "evidence"):
            _text(getattr(self, name), f"/checks/{self.check_id}/{name}")
        if not isinstance(self.blocking, bool):
            _fail("E-SCHEMA-001", f"/checks/{self.check_id}/blocking", "a boolean", self.blocking)
        super().__post_init__()


@dataclass(frozen=True)
class ProvenanceStep(FrozenSpec):
    """One SHA-256 link in the structure/provenance chain."""

    step: str
    artifact: str
    input_digest: str | None
    output_digest: str
    description: str

    def __post_init__(self) -> None:
        for name in ("step", "artifact", "description"):
            _text(getattr(self, name), f"/provenance/{name}")
        if self.input_digest is not None:
            _text(self.input_digest, f"/provenance/{self.step}/input_digest")
        output = _text(self.output_digest, f"/provenance/{self.step}/output_digest")
        for value in (self.input_digest, output):
            if value is not None and (len(value) != _DIGEST_LENGTH or any(char not in "0123456789abcdef" for char in value)):
                _fail(
                    "E-SCHEMA-001", f"/provenance/{self.step}", "a lowercase SHA-256 digest", value,
                    remedy="Every provenance link must be a real recomputed digest.",
                )
        super().__post_init__()


@dataclass(frozen=True)
class RealPathwayManifest(FrozenSpec):
    """Deterministic, auditable structure + synthetic-kinetics manifest."""

    schema: str
    manifest_id: str
    manifest_version: str
    source: Mapping[str, Any]
    structure: Mapping[str, Any]
    buffers: tuple[Mapping[str, Any], ...]
    synthetic_kinetics: Mapping[str, Any]
    conservation: Mapping[str, Any]
    assembly: Mapping[str, Any]
    claims: Mapping[str, Any]
    readiness: Mapping[str, Any]
    checks: tuple[ManifestCheck, ...]
    provenance: tuple[ProvenanceStep, ...]

    def __post_init__(self) -> None:
        for name in ("schema", "manifest_id", "manifest_version"):
            _text(getattr(self, name), f"/{name}")
        object.__setattr__(self, "buffers", tuple(self.buffers))
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "provenance", tuple(self.provenance))
        if not all(isinstance(item, ManifestCheck) for item in self.checks):
            _fail("E-SCHEMA-001", "/checks", "ManifestCheck entries", tuple(type(item).__name__ for item in self.checks))
        if not all(isinstance(item, ProvenanceStep) for item in self.provenance):
            _fail(
                "E-SCHEMA-001", "/provenance", "ProvenanceStep entries",
                tuple(type(item).__name__ for item in self.provenance),
            )
        check_ids = [item.check_id for item in self.checks]
        if len(set(check_ids)) != len(check_ids):
            _fail("E-SCHEMA-001", "/checks", "unique check IDs", check_ids)
        steps = [item.step for item in self.provenance]
        if len(set(steps)) != len(steps):
            _fail("E-SCHEMA-001", "/provenance", "unique provenance steps", steps)
        super().__post_init__()

    @property
    def blocking_failures(self) -> tuple[ManifestCheck, ...]:
        """Blocking checks that are not an explicit ``PASS``."""

        return tuple(
            item for item in self.checks
            if item.blocking and item.status is not TestStatus.PASS
        )

    @property
    def valid(self) -> bool:
        """``True`` only when every blocking check is an explicit ``PASS``."""

        return not self.blocking_failures

    def assert_valid(self) -> "RealPathwayManifest":
        """Return ``self`` or raise when any blocking structural check failed."""

        failures = self.blocking_failures
        if failures:
            _fail(
                "E-SCHEMA-001", "/checks",
                "all blocking structural checks PASS",
                tuple((item.check_id, item.status.value) for item in failures),
                remedy="A failed structural check is never downgraded to a warning or a penalty.",
            )
        return self

    def to_payload(self) -> dict[str, Any]:
        """Return the deterministic JSON payload **without** its own digest."""

        return {
            "schema": self.schema,
            "manifest_id": self.manifest_id,
            "manifest_version": self.manifest_version,
            "source": _plain(self.source),
            "structure": _plain(self.structure),
            "buffers": [_plain(item) for item in self.buffers],
            "synthetic_kinetics": _plain(self.synthetic_kinetics),
            "conservation": _plain(self.conservation),
            "assembly": _plain(self.assembly),
            "claims": _plain(self.claims),
            "readiness": _plain(self.readiness),
            "checks": [_plain(item) for item in self.checks],
            "provenance": [_plain(item) for item in self.provenance],
        }

    @property
    def digest(self) -> str:
        """SHA-256 over the canonical manifest payload."""

        return stable_digest(self.to_payload())

    def to_dict(self) -> dict[str, Any]:
        """Return the payload plus the integrity ``manifest_digest`` field."""

        payload = self.to_payload()
        payload["manifest_digest"] = self.digest
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return deterministic UTF-8 JSON for export or review."""

        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False,
        )

    def write(self, path: str | Path) -> Path:
        """Atomically export this manifest as JSON and return the written path."""

        self.assert_valid()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(self.to_json() + "\n", encoding="utf-8")
        temporary.replace(target)
        return target


# ---------------------------------------------------------------------------
# Section builders


def _snapshot_path(snapshot_path: str | Path | None) -> Path:
    return g1.default_g1_rhea_snapshot_path() if snapshot_path is None else Path(snapshot_path)


def _load_pinned_snapshot(path: Path) -> RheaSnapshot:
    checksum = _sha256(path)
    _require(
        checksum == g1.G1_SNAPSHOT_DIGEST, "E-SOURCE-001", "/source/snapshot/sha256",
        g1.G1_SNAPSHOT_DIGEST, checksum,
        remedy="Regenerate the manifest only for a newly pinned snapshot; never patch bytes in place.",
    )
    return load_rhea_snapshot(path, expected_release=g1.G1_RELEASE, expected_digest=g1.G1_SNAPSHOT_DIGEST)


def _source_section(snapshot: RheaSnapshot, path: Path, raw_payload: Mapping[str, Any], checks: _Checks) -> dict[str, Any]:
    checksum = _sha256(path)
    _require(
        checksum == snapshot.snapshot_digest == g1.G1_SNAPSHOT_DIGEST, "E-SOURCE-001",
        "/source/snapshot/sha256", g1.G1_SNAPSHOT_DIGEST,
        {"recomputed": checksum, "parsed": snapshot.snapshot_digest},
        remedy="The manifest is only usable while the snapshot bytes equal the pinned digest.",
    )
    checks.passed(
        "SRC-SNAPSHOT-BYTES", "source",
        "the snapshot bytes equal the pinned Rhea release/digest identity",
        f"sha256={snapshot.snapshot_digest}; release={snapshot.release}",
    )
    documents: list[dict[str, Any]] = []
    for name in sorted(snapshot.source_documents):
        declaration = snapshot.source_documents[name]
        if not isinstance(declaration, Mapping):
            _fail("E-SCHEMA-001", f"/source/source_documents/{name}", "a source declaration", declaration)
        expected = declaration.get("sha256")
        url = declaration.get("url")
        actual = _sha256(path.parent / "source" / name)
        _require(
            actual == expected, "E-SOURCE-001", f"/source/source_documents/{name}/sha256",
            expected, actual, remedy="A raw source document is only usable when its bytes match the declaration.",
        )
        _require(
            isinstance(url, str) and url.startswith("https://"), "E-SOURCE-002",
            f"/source/source_documents/{name}/url", "an HTTPS source URL", url,
        )
        documents.append({
            "name": name,
            "url": url,
            "sha256": expected,
            "normalization": declaration.get("normalization"),
        })
    _require(
        len(documents) >= 1, "E-SCHEMA-001", "/source/source_documents",
        "at least one pinned raw source document", len(documents),
    )
    checks.passed(
        "SRC-RAW-DOCUMENTS", "source",
        "every retained raw Rhea/UniProt document is present and byte-identical",
        f"{len(documents)} raw source documents re-hashed in place",
    )

    license_urls = raw_payload.get("license_urls")
    _require(
        isinstance(license_urls, Mapping) and set(license_urls) >= {"Rhea", "UniProt"},
        "E-SOURCE-003", "/source/license_urls", "Rhea and UniProt licence URLs", license_urls,
    )
    for name, url in license_urls.items():
        _require(
            isinstance(url, str) and url.startswith("https://"), "E-SOURCE-003",
            f"/source/license_urls/{name}", "an HTTPS licence URL", url,
        )
    _require(
        snapshot.license == "CC BY 4.0", "E-SOURCE-003", "/source/license", "CC BY 4.0", snapshot.license,
    )
    checks.passed(
        "SRC-LICENSE", "source",
        "the retained source licence and attribution URLs are explicit",
        "CC BY 4.0 with Rhea and UniProt licence URLs recorded",
    )

    for name, value in (
        ("release", snapshot.release),
        ("uniprot_release", snapshot.uniprot_release),
    ):
        _require(
            value == g1.G1_RELEASE, "E-SOURCE-002", f"/source/{name}", g1.G1_RELEASE, value,
        )
    _require(
        snapshot.retrieved_at, "E-SOURCE-002", "/source/retrieved_at",
        "an explicit retrieval date", snapshot.retrieved_at,
    )
    scope = raw_payload.get("scope")
    _require(isinstance(scope, str) and scope.strip(), "E-SCHEMA-001", "/source/scope", "a declared scope statement", scope)
    checks.passed(
        "SRC-RELEASE", "source",
        "Rhea and UniProt releases are pinned and the source scope is explicit",
        f"release {snapshot.release}; retrieval {snapshot.retrieved_at}",
    )

    entity_map = snapshot.entity_map
    entries = [
        {
            "chebi_id": entry.chebi_id,
            "canonical_id": entry.canonical_id,
            "relation": entry.relation,
            "evidence": entry.evidence,
        }
        for entry in entity_map.entries
    ]
    _require(
        entity_map.source == "Rhea", "E-SOURCE-003", "/source/entity_map/source", "Rhea", entity_map.source,
    )
    _require(
        entity_map.source_release == snapshot.release, "E-SOURCE-002", "/source/entity_map/source_release",
        snapshot.release, entity_map.source_release,
    )
    _require(
        bool(entity_map.map_version), "E-SCHEMA-001", "/source/entity_map/map_version",
        "an explicit map version", entity_map.map_version,
    )
    _require(
        all(entry.relation == "exact" and entry.evidence for entry in entity_map.entries),
        "E-SOURCE-004", "/source/entity_map/entries",
        "exact mappings with declared evidence", tuple(item.relation for item in entity_map.entries),
    )
    checks.passed(
        "SRC-ENTITY-MAP", "source",
        "the versioned entity map is exact, evidenced and release-consistent",
        f"{len(entries)} exact ChEBI mappings under {entity_map.map_version}",
    )

    return {
        "rhea": {
            "schema": raw_payload.get("schema"),
            "release": snapshot.release,
            "uniprot_release": snapshot.uniprot_release,
            "retrieved_at": snapshot.retrieved_at,
            "license": snapshot.license,
            "license_urls": dict(license_urls),
            "release_urls": dict(raw_payload.get("release_urls") or {}),
            "scope": scope,
        },
        "snapshot": {
            "file": _display_path(path),
            "sha256": snapshot.snapshot_digest,
            "source_documents": documents,
        },
        "entity_map": {
            "source": entity_map.source,
            "source_release": entity_map.source_release,
            "map_version": entity_map.map_version,
            "map_digest": entity_map.map_digest,
            "entries": entries,
        },
        "provenance_statement": (
            "Rhea and UniProt supply fixed reaction structure, direction, stoichiometry, "
            "ChEBI identities and enzyme evidence only. They supply no kcat, Km, flux or "
            "measured rate, and this manifest never infers one."
        ),
    }


def _reaction_record(reaction: Any) -> dict[str, Any]:
    def participants(items: Any) -> list[dict[str, Any]]:
        return [
            {
                "chebi_id": item.chebi_id,
                "name": item.name,
                "coefficient": int(item.coefficient),
            }
            for item in items
        ]

    enzymes = []
    for enzyme in reaction.enzymes:
        enzymes.append({
            "accession": enzyme.accession,
            "entry_version": int(enzyme.entry_version),
            "gene": enzyme.gene,
            "protein_name": enzyme.protein_name,
            "review_status": enzyme.review_status,
            "taxon_id": int(enzyme.taxon_id),
            "organism": enzyme.organism,
            "catalyzed_reaction_id": enzyme.catalyzed_reaction_id,
            "physiological_reaction_id": enzyme.physiological_reaction_id,
            "evidence_codes": list(enzyme.evidence_codes),
            "source_url": enzyme.source_url,
        })
    return {
        "reaction_id": reaction.reaction_id,
        "master_id": reaction.master_id,
        "direction": reaction.direction,
        "equation": reaction.equation,
        "source_url": reaction.source_url,
        "reactants": participants(reaction.reactants),
        "products": participants(reaction.products),
        "enzymes": enzymes,
    }


def _structure_section(projection: Any, slice_: Any, checks: _Checks) -> dict[str, Any]:
    model = slice_.model
    reactions = tuple(projection.reactions)
    reaction_ids = tuple(item.reaction_id for item in reactions)
    _require(
        reaction_ids == EXPECTED_REACTION_IDS, "E-SOURCE-002", "/structure/reactions",
        EXPECTED_REACTION_IDS, reaction_ids,
    )
    for reaction in reactions:
        _require(
            reaction.direction == "left-to-right", "E-SOURCE-002",
            f"/structure/reactions/{reaction.reaction_id}/direction",
            "left-to-right", reaction.direction,
        )
        _require(
            reaction.equation, "E-SCHEMA-001",
            f"/structure/reactions/{reaction.reaction_id}/equation", "a non-empty equation", reaction.equation,
        )
        _require(
            isinstance(reaction.source_url, str) and reaction.source_url.startswith("https://"),
            "E-SOURCE-002", f"/structure/reactions/{reaction.reaction_id}/source_url",
            "an HTTPS Rhea URL", reaction.source_url,
        )
        _require(
            len(reaction.enzymes) == 1, "E-SOURCE-003",
            f"/structure/reactions/{reaction.reaction_id}/enzymes",
            "exactly one fixed UniProt enzyme annotation", len(reaction.enzymes),
        )
        enzyme = reaction.enzymes[0]
        _require(
            enzyme.taxon_id == EXPECTED_TAXON_ID, "E-CONTEXT-001",
            f"/structure/reactions/{reaction.reaction_id}/enzymes/{enzyme.accession}/taxon_id",
            EXPECTED_TAXON_ID, enzyme.taxon_id,
        )
        _require(
            enzyme.organism == EXPECTED_ORGANISM, "E-CONTEXT-001",
            f"/structure/reactions/{reaction.reaction_id}/enzymes/{enzyme.accession}/organism",
            EXPECTED_ORGANISM, enzyme.organism,
        )
        _require(
            enzyme.catalyzed_reaction_id == reaction.master_id, "E-REF-001",
            f"/structure/reactions/{reaction.reaction_id}/enzymes/{enzyme.accession}/catalyzed_reaction_id",
            reaction.master_id, enzyme.catalyzed_reaction_id,
        )
        _require(
            enzyme.physiological_reaction_id in {None, reaction.reaction_id}, "E-REF-001",
            f"/structure/reactions/{reaction.reaction_id}/enzymes/{enzyme.accession}/physiological_reaction_id",
            (None, reaction.reaction_id), enzyme.physiological_reaction_id,
        )
        _require(
            bool(enzyme.evidence_codes), "E-SOURCE-003",
            f"/structure/reactions/{reaction.reaction_id}/enzymes/{enzyme.accession}/evidence_codes",
            "declared ECO evidence codes", enzyme.evidence_codes,
        )
    checks.passed(
        "STRUCT-REACTIONS", "structure",
        "the three pinned left-to-right Rhea reactions keep exact UniProt enzyme evidence",
        "; ".join(
            f"{reaction.reaction_id} {reaction.enzymes[0].gene}/{reaction.enzymes[0].accession}"
            for reaction in reactions
        ) + f" (taxon {EXPECTED_TAXON_ID})",
    )
    reviews = tuple(
        enzyme.review_status for reaction in reactions for enzyme in reaction.enzymes
    )
    checks.not_testable(
        "STRUCT-ENZYME-REVIEW", "structure",
        "the UniProt annotations are not claimed as reviewed experimental kinetics",
        f"{len(reviews)} annotations retained with their review status: "
        + "; ".join(reviews),
    )

    state_ids, independent_reaction_ids, independent = _independent_stoichiometry(projection)
    _require(
        independent_reaction_ids == reaction_ids, "E-REF-001",
        "/structure/stoichiometry/reactions", reaction_ids, independent_reaction_ids,
    )
    model_state_ids = tuple(item.rsplit(":", 1)[-1] for item in model.state_order)
    _require(
        model_state_ids == state_ids, "E-SOURCE-002", "/structure/state_order", state_ids, model_state_ids,
    )
    expected_channels = tuple(_dynamic_channel_id(item, projection) for item in reactions)
    model_channels = tuple(item.id.rsplit(":", 1)[-1] for item in model.channels)
    _require(
        model_channels == expected_channels, "E-REF-001", "/structure/channel_order",
        expected_channels, model_channels,
    )
    assembled = np.asarray(state_change_matrix(model), dtype=float)
    _require(
        assembled.shape == (len(state_ids), len(reactions)), "E-CONSERV-001",
        "/structure/stoichiometry/S",
        (len(state_ids), len(reactions)), tuple(assembled.shape),
    )
    matrix: list[list[float]] = []
    for row, state_id in enumerate(state_ids):
        record: list[float] = []
        for column, channel in enumerate(model.channels):
            reaction_id = channel.provenance[0]["reaction_id"]
            expected_value = independent[(state_id, reaction_id)]
            _require(
                float(assembled[row, column]) == expected_value, "E-CONSERV-001",
                f"/structure/stoichiometry/S/{state_id}/{reaction_id}",
                expected_value, float(assembled[row, column]),
                remedy="The assembled stoichiometry must equal the fixed Rhea participant chemistry.",
            )
            record.append(expected_value)
        matrix.append(record)
    checks.passed(
        "STRUCT-STOICHIOMETRY", "structure",
        "independently recomputed reaction stoichiometry equals the assembled state-change matrix",
        f"S is {len(state_ids)}x{len(reactions)} over {reaction_ids}; all dynamic coefficients are exact",
    )

    mapped = {chebi: canonical for chebi, canonical in projection.canonical_by_chebi.items()}
    state_by_analyte = {analyte: state_id for analyte, state_id in g1.G1_STATE_IDS}
    _require(
        set(projection.mapped_analytes) == {item[0] for item in g1.G1_STATE_IDS},
        "E-SOURCE-004", "/structure/mapped_analytes",
        tuple(sorted(item[0] for item in g1.G1_STATE_IDS)), projection.mapped_analytes,
    )
    _require(
        set(projection.mapped_analytes) | set(projection.unmapped_analytes) == set(projection.observed_analytes),
        "E-SOURCE-004", "/structure/observed_analytes",
        "every observed analyte is either exact-mapped or explicitly unmapped",
        {"mapped": projection.mapped_analytes, "unmapped": projection.unmapped_analytes},
    )
    _require(
        not (set(projection.mapped_analytes) & set(projection.unmapped_analytes)),
        "E-SOURCE-004", "/structure/unmapped_analytes",
        "disjoint mapped and unmapped panels", projection.unmapped_analytes,
    )
    chebi_by_state: dict[str, str] = {}
    for chebi, canonical in mapped.items():
        state_id = _state_for_canonical(canonical)
        chebi_by_state[state_id] = chebi
    _require(
        chebi_by_state == dict(EXPECTED_STATE_CHEBI), "E-SOURCE-004",
        "/structure/state_chebi", dict(EXPECTED_STATE_CHEBI), chebi_by_state,
    )
    for state_id, chebi in EXPECTED_STATE_CHEBI.items():
        global_id = f"{g1.G1_MODULE_ID}:{state_id}"
        entity = next((item for item in model.entities if item.id == global_id), None)
        _require(entity is not None, "E-REF-001", f"/structure/entities/{state_id}", "a declared dynamic entity", None)
        _require(
            entity.kind == "metabolite", "E-SCHEMA-001", f"/structure/entities/{state_id}/kind",
            "metabolite", entity.kind,
        )
        _require(
            entity.metadata.get("external_ids", {}).get("chebi") == chebi,
            "E-SOURCE-004", f"/structure/entities/{state_id}/chebi", chebi,
            entity.metadata.get("external_ids"),
        )
        _require(
            entity.metadata.get("slice_role") == "dynamic_state", "E-SCHEMA-001",
            f"/structure/entities/{state_id}/slice_role", "dynamic_state", entity.metadata.get("slice_role"),
        )
    checks.passed(
        "STRUCT-ENTITY-MAP-EXACT", "structure",
        "the four dynamic states keep exact ChEBI identity and the unmapped panel is explicit",
        f"mapped={projection.mapped_analytes}; unmapped={projection.unmapped_analytes}",
    )

    certificate = np.asarray(g1.g1_conservation_matrix(projection), dtype=float)
    _require(
        certificate.shape == (1, len(state_ids)), "E-CONSERV-001", "/structure/conservation/C",
        (1, len(state_ids)), tuple(certificate.shape),
    )
    _require(
        np.array_equal(certificate, np.ones((1, len(state_ids)))), "E-CONSERV-001",
        "/structure/conservation/C", "one uracil-moiety row over the four states", certificate.tolist(),
    )
    structural = certificate @ np.asarray(matrix, dtype=float)
    _require(
        np.array_equal(structural, np.zeros((1, len(reactions)))), "E-CONSERV-001",
        "/structure/conservation/C_times_S", "C S = 0 for the fixed stoichiometry", structural.tolist(),
        remedy="A non-conserving structure cannot be rescued by a tolerance or a soft penalty.",
    )
    constraints = [item for item in model.constraints if item.kind == "linear_conservation"]
    _require(
        len(constraints) == 1, "E-REF-001", "/structure/conservation/constraint",
        "exactly one linear_conservation constraint", tuple(item.id for item in constraints),
    )
    constraint = constraints[0]
    constraint_matrix = np.asarray(constraint.semantics["C"], dtype=float)
    _require(
        np.array_equal(constraint_matrix, certificate), "E-CONSERV-001",
        "/structure/conservation/constraint/C", certificate.tolist(), constraint_matrix.tolist(),
    )
    _require(
        constraint.hardness.value == "HARD", "E-CAP-001", "/structure/conservation/constraint/hardness",
        "HARD", constraint.hardness.value,
    )
    _require(
        dict(constraint.tolerance) == dict(g1.G1_CONSERVATION_TOLERANCE), "E-NUM-001",
        "/structure/conservation/constraint/tolerance",
        dict(g1.G1_CONSERVATION_TOLERANCE), dict(constraint.tolerance),
    )
    checks.passed(
        "STRUCT-CONSERVATION-CERTIFICATE", "structure",
        "C S = 0 holds exactly for the declared pyrimidine carrier invariant",
        "C = [1,1,1,1]; HARD linear_conservation tolerance "
        f"atol={g1.G1_CONSERVATION_MAX_DRIFT}, rtol={g1.G1_CONSERVATION_TOLERANCE['rtol']}",
    )

    context = g1.g1_context(projection)
    taxon_ref = context.organism_ref
    _require(
        taxon_ref.get("id") == f"taxon:{EXPECTED_TAXON_ID}", "E-CONTEXT-001", "/structure/context/organism_ref",
        f"taxon:{EXPECTED_TAXON_ID}", taxon_ref,
    )
    _require(
        tuple(context.compartments) == ({"id": EXPECTED_COMPARTMENT},), "E-CONTEXT-001",
        "/structure/context/compartments", ({"id": EXPECTED_COMPARTMENT},), context.compartments,
    )
    unknown_fields = ("cell_type_ref", "tissue_ref", "developmental_stage_ref", "disease_state_ref", "culture_condition_ref")
    unknowns = {}
    for name in unknown_fields:
        reference = getattr(context, name)
        _require(
            reference.get("status") == "unknown", "E-CONTEXT-001",
            f"/structure/context/{name}", "an explicit unknown reference", reference,
        )
        unknowns[name] = {"status": "unknown", "reason": reference.get("reason")}
    checks.passed(
        "STRUCT-CONTEXT", "structure",
        "the structural context is the pinned Drosophila taxon with explicit unknowns",
        f"taxon {EXPECTED_TAXON_ID}; unknown cell type, tissue, stage, disease and culture condition",
    )

    return {
        "state_order": list(state_ids),
        "channel_order": list(expected_channels),
        "observed_analytes": list(projection.observed_analytes),
        "mapped_analytes": list(projection.mapped_analytes),
        "unmapped_analytes": list(projection.unmapped_analytes),
        "dynamic_state_by_analyte": dict(state_by_analyte),
        "chebi_by_state": dict(chebi_by_state),
        "reactions": [_reaction_record(item) for item in reactions],
        "stoichiometry": {
            "states": list(state_ids),
            "reactions": list(reaction_ids),
            "S": matrix,
            "C": certificate.tolist(),
            "C_times_S": structural.tolist(),
            "invariant": "each dynamic state carries exactly one uracil moiety",
        },
        "entities": [
            {
                "id": f"{g1.G1_MODULE_ID}:{state_id}",
                "kind": "metabolite",
                "chebi": chebi,
                "slice_role": "dynamic_state",
            }
            for state_id, chebi in EXPECTED_STATE_CHEBI.items()
        ],
        "context": {
            "context_id": context.context_id,
            "organism_ref": dict(taxon_ref),
            "compartments": [dict(item) for item in context.compartments],
            "unknowns": unknowns,
        },
        "handoff": {
            "observation_panel_expected": list(projection.observed_analytes),
            "mapped_analytes": list(projection.mapped_analytes),
            "unmapped_analytes": list(projection.unmapped_analytes),
            "unmapped_policy": "listed explicitly; excluded from the four-state slice; never silently dropped",
            "observations_bound": False,
            "data_stage": "NOT_INCLUDED_BY_THIS_MANIFEST",
        },
    }


def _buffers_section(projection: Any, slice_: Any, checks: _Checks) -> dict[str, Any]:
    model = slice_.model
    species = g1.g1_buffered_species(projection)
    levels = dict(g1.declared_buffer_levels())
    _require(
        tuple(item.species_id for item in species) == EXPECTED_BUFFER_IDS, "E-SCHEMA-001",
        "/buffers/species", EXPECTED_BUFFER_IDS, tuple(item.species_id for item in species),
    )
    closures = {item.closure_id: item for item in slice_.plan.closures}
    approximations = {item.id: item for item in slice_.plan.approximations}
    variables = {item.id: item for item in slice_.module.model.variables}
    ports = {item.port_id: item for item in slice_.module.ports}
    state_ids = {item.rsplit(":", 1)[-1] for item in model.state_order}
    binding_by_closure = {
        binding["closure_id"]: binding for binding in model.port_bindings
    }
    records: list[dict[str, Any]] = []
    for item in species:
        _require(
            item.species_id not in state_ids, "E-STATE-001", f"/buffers/species/{item.species_id}",
            "a buffered cofactor outside the dynamic state order", item.species_id,
        )
        variable = variables.get(item.species_id)
        _require(variable is not None, "E-REF-001", f"/buffers/species/{item.species_id}/variable",
                 "a declared buffered-species variable", None)
        _require(
            variable.role == "external", "E-STATE-001", f"/buffers/species/{item.species_id}/role",
            "external", variable.role,
        )
        port = ports.get(f"buffer-{item.species_id}")
        _require(port is not None, "E-REF-001", f"/buffers/species/{item.species_id}/port",
                 "a declared buffer port", None)
        _require(
            port.variable_refs == (item.species_id,) and port.closure.value == "required",
            "E-REF-001", f"/buffers/species/{item.species_id}/port",
            "a required port over the buffered variable",
            {"variable_refs": port.variable_refs, "closure": port.closure.value},
        )
        closure = closures.get(f"close-buffer-{item.species_id}")
        _require(closure is not None, "E-REF-001", f"/buffers/species/{item.species_id}/closure",
                 "a fixed-parameter closure", None)
        _require(
            closure.mode.value == "fixed_parameter", "E-APPROX-001",
            f"/buffers/species/{item.species_id}/closure/mode", "fixed_parameter", closure.mode.value,
        )
        _require(
            closure.approximation_ref == item.approximation_id, "E-APPROX-001",
            f"/buffers/species/{item.species_id}/closure/approximation_ref",
            item.approximation_id, closure.approximation_ref,
        )
        level = levels[item.species_id]
        _require(
            closure.value_or_input_ref.get("value") == level, "E-STATE-001",
            f"/buffers/species/{item.species_id}/level", level,
            closure.value_or_input_ref.get("value"),
        )
        _require(
            closure.value_or_input_ref.get("approximation_id") == item.approximation_id,
            "E-APPROX-001", f"/buffers/species/{item.species_id}/level/approximation_id",
            item.approximation_id, closure.value_or_input_ref.get("approximation_id"),
        )
        approximation = approximations.get(item.approximation_id)
        _require(approximation is not None, "E-APPROX-001",
                 f"/buffers/species/{item.species_id}/approximation", "an ApproximationRecord", None)
        _require(
            tuple(approximation.dropped_terms) == (f"d[{item.species_id}]/dt",), "E-APPROX-001",
            f"/buffers/species/{item.species_id}/dropped_terms",
            (f"d[{item.species_id}]/dt",), approximation.dropped_terms,
        )
        _require(
            "synthetic" in str(approximation.validity_domain).lower(), "E-APPROX-001",
            f"/buffers/species/{item.species_id}/validity_domain",
            "a synthetic structural validity domain", approximation.validity_domain,
        )
        binding = binding_by_closure.get(closure.closure_id)
        _require(binding is not None, "E-REF-001", f"/buffers/species/{item.species_id}/binding",
                 "an assembled port binding", None)
        records.append({
            "species_id": item.species_id,
            "name": item.name,
            "chebi_id": item.chebi_id,
            "unit": item.unit,
            "reaction_ids": list(item.reaction_ids),
            "reaction_roles": list(item.reaction_roles),
            "coefficients": dict(item.coefficients),
            "port_id": f"buffer-{item.species_id}",
            "port_closure": port.closure.value,
            "variable_role": variable.role,
            "closure_id": closure.closure_id,
            "closure_mode": closure.mode.value,
            "fixed_level": level,
            "approximation_id": item.approximation_id,
            "dropped_terms": list(approximation.dropped_terms),
            "source_model": approximation.source_model,
            "source_level": approximation.source_level,
            "target_level": approximation.target_level,
            "assumptions": [str(value) for value in approximation.assumptions],
            "validity_domain": str(approximation.validity_domain),
            "tolerance": str(approximation.tolerance),
        })
    checks.passed(
        "BUF-EXPLICIT-SPECIES", "buffers",
        "every non-dynamic Rhea participant is an external declared buffered species",
        f"{len(species)} explicit buffers: {', '.join(EXPECTED_BUFFER_IDS)}",
    )
    _require(
        {item.approximation_id for item in species} == set(approximations), "E-APPROX-001",
        "/buffers/approximations",
        {item.approximation_id for item in species}, set(approximations),
    )
    expected_approximation_ids = {
        f"fixed-buffer-{item.species_id}" for item in species
    }
    _require(
        set(slice_.assembly.report.approximations) == expected_approximation_ids,
        "E-APPROX-001", "/buffers/approximations",
        expected_approximation_ids, slice_.assembly.report.approximations,
    )
    checks.passed(
        "BUF-APPROXIMATIONS", "buffers",
        "each fixed buffered cofactor has its own ApproximationRecord with a dropped derivative term",
        f"{len(approximations)} ApproximationRecord entries; dropped d[buffer]/dt declared",
    )
    _require(
        set(binding_by_closure) == {f"close-buffer-{item.species_id}" for item in species},
        "E-REF-001", "/buffers/closures",
        {f"close-buffer-{item.species_id}" for item in species}, tuple(sorted(binding_by_closure)),
    )
    _require(
        not tuple(slice_.assembly.report.open_ports), "E-REF-001", "/buffers/open_ports",
        "no open ports after explicit buffer closure", tuple(slice_.assembly.report.open_ports),
    )
    checks.passed(
        "BUF-FIXED-CLOSURES", "buffers",
        "each buffered-species port is closed by one fixed-parameter closure bound to its approximation",
        f"{len(closures)} closures; open_ports=()",
    )

    mapped_chebi = set(projection.canonical_by_chebi)
    channel_by_reaction = {item.provenance[0]["reaction_id"]: item for item in model.channels}
    for reaction in projection.reactions:
        channel = channel_by_reaction[reaction.reaction_id]
        expected_constants = {
            g1.G1_BUFFER_IDS and dict(g1.G1_BUFFER_IDS)[participant.chebi_id]
            for participant in reaction.reactants
            if participant.chebi_id not in mapped_chebi
        }
        constants = {
            node.id: node for node in channel.rate_dag.nodes if node.op == "constant"
        }
        _require(
            set(constants) == expected_constants, "E-REF-001",
            f"/buffers/named_constants/{reaction.reaction_id}",
            expected_constants, tuple(sorted(constants)),
            remedy="Every reactant buffer must stay a named fixed constant; none is silently dropped.",
        )
        for node_id, node in constants.items():
            _require(
                node.metadata.get("closure_id") == f"close-buffer-{node_id}", "E-APPROX-001",
                f"/buffers/named_constants/{reaction.reaction_id}/{node_id}/closure_id",
                f"close-buffer-{node_id}", node.metadata.get("closure_id"),
            )
            _require(
                node.params.get("value") == levels[node_id], "E-STATE-001",
                f"/buffers/named_constants/{reaction.reaction_id}/{node_id}/value",
                levels[node_id], node.params.get("value"),
            )
    checks.passed(
        "BUF-NAMED-CONSTANTS", "buffers",
        "assembled rate laws contain every reactant buffer as a named fixed closure constant",
        "ATP/ADP/glucose-1-phosphate/diphosphate/proton appear as explicit constants with closure IDs",
    )
    return {
        "declared_levels": levels,
        "species": records,
        "closure_ids": sorted(closures),
        "approximation_ids": sorted(approximations),
        "open_ports": list(slice_.assembly.report.open_ports),
    }


def _kinetics_section(projection: Any, slice_: Any, checks: _Checks) -> tuple[dict[str, Any], dict[str, Any]]:
    model = slice_.model
    overlays = g1.g1_kinetic_overlays(projection)
    bindings = dict(g1.declared_rate_bindings(slice_))
    parameter_by_local = {item.id.rsplit(":", 1)[-1]: item for item in model.parameters}
    _require(
        len(overlays) == len(projection.reactions), "E-REF-001", "/synthetic_kinetics/overlays",
        "one independent synthetic overlay per selected reaction", len(overlays),
    )
    seen_reactions: set[str] = set()
    seen_parameters: set[str] = set()
    records: list[dict[str, Any]] = []
    for overlay in overlays:
        dag = overlay.rate_dag
        _require(
            overlay.reaction_id in {item.reaction_id for item in projection.reactions}, "E-REF-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/reaction_id",
            "a selected Rhea reaction", overlay.reaction_id,
        )
        _require(
            overlay.reaction_id not in seen_reactions, "E-SOURCE-003",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}",
            "one overlay per reaction", overlay.reaction_id,
        )
        seen_reactions.add(overlay.reaction_id)
        _require(
            len(overlay.parameters) == 1, "E-CAP-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/parameters",
            "exactly one independent rate parameter", len(overlay.parameters),
        )
        parameter = overlay.parameters[0]
        _require(
            parameter.id not in seen_parameters, "E-SOURCE-003",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/parameters",
            "a distinct rate parameter per reaction", parameter.id,
        )
        seen_parameters.add(parameter.id)
        global_parameter = parameter_by_local.get(parameter.id)
        _require(
            global_parameter is not None and global_parameter.id in bindings, "E-REF-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/parameters/{parameter.id}",
            "a bound synthetic rate parameter", parameter.id,
        )
        declared = bindings[global_parameter.id]
        _require(
            math.isfinite(declared) and declared > 0.0, "E-NUM-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/declared_value",
            "a finite positive declared demonstration value", declared,
        )
        _require(
            declared == g1.G1_DECLARED_RATE_VALUES[parameter.id], "E-REF-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/declared_value",
            g1.G1_DECLARED_RATE_VALUES[parameter.id], declared,
            remedy="A database record never supplies a default rate; only the declared placeholder is allowed.",
        )
        _require(
            parameter.trainable is False and parameter.prior is None, "E-CAP-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/parameters/{parameter.id}",
            {"trainable": False, "prior": None},
            {"trainable": parameter.trainable, "prior": parameter.prior},
            remedy="Fitting is outside this manifest; a trainable rate would open a closed gate.",
        )
        _require(
            parameter.unit == "1/s" and parameter.domain == "nonnegative", "E-UNIT-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/parameters/{parameter.id}",
            {"unit": "1/s", "domain": "nonnegative"},
            {"unit": parameter.unit, "domain": parameter.domain},
        )
        allowed_ops = {"state", "parameter", "pow", "mul"}
        _require(
            {node.op for node in dag.nodes} <= allowed_ops, "E-CAP-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/rate_dag",
            allowed_ops,
            tuple(sorted({node.op for node in dag.nodes})),
            remedy="Only declared species, declared parameters and arithmetic may define the overlay.",
        )
        _require(
            not [node for node in dag.nodes if node.op == "constant"], "E-CAP-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/rate_dag",
            "no numeric database rate constant node", "constant node present",
        )
        evidence = overlay.evidence
        _require(
            evidence.evidence_level == "synthetic_kinetic_assumption", "E-CAP-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/evidence/evidence_level",
            "synthetic_kinetic_assumption", evidence.evidence_level,
        )
        _require(
            dag.metadata.get("not_real_kinetics") is True
            and dag.metadata.get("data_role") == "synthetic_kinetic_overlay"
            and tuple(dag.metadata.get("database_kinetic_parameters", ())) == (),
            "E-CAP-001", f"/synthetic_kinetics/overlays/{overlay.overlay_id}/rate_dag/metadata",
            {"not_real_kinetics": True, "data_role": "synthetic_kinetic_overlay",
             "database_kinetic_parameters": ()},
            dict(dag.metadata),
        )
        records.append({
            "overlay_id": overlay.overlay_id,
            "reaction_id": overlay.reaction_id,
            "reaction_version": overlay.reaction_version,
            "rate_law": "declared_power_law_mass_action",
            "rate_dag_digest": dag.digest,
            "output_unit": dag.output_node.unit,
            "parameter": {
                "id": parameter.id,
                "global_id": global_parameter.id,
                "unit": parameter.unit,
                "domain": parameter.domain,
                "trainable": parameter.trainable,
                "prior": parameter.prior,
                "bounds": list(parameter.bounds),
                "declared_value": declared,
            },
            "evidence": {
                "evidence_id": evidence.evidence_id,
                "source": evidence.source,
                "version": evidence.version,
                "evidence_level": evidence.evidence_level,
                "statement": evidence.statement,
                "data_role": "synthetic_kinetic_overlay",
                "not_real_kinetics": True,
                "database_kinetic_parameters": [],
            },
            "assumption": overlay.assumption,
        })
    _require(
        seen_reactions == {item.reaction_id for item in projection.reactions}, "E-REF-001",
        "/synthetic_kinetics/overlays", "an overlay for every selected reaction", tuple(sorted(seen_reactions)),
    )
    checks.passed(
        "KIN-OVERLAY-COVERAGE", "kinetics",
        "every selected Rhea reaction has one independent synthetic kinetic overlay",
        f"{len(records)} overlays over {tuple(item.reaction_id for item in projection.reactions)}",
    )

    _require(
        tuple(slice_.module.validation.get("database_kinetic_parameters", ())) == (), "E-CAP-001",
        "/synthetic_kinetics/database_kinetic_parameters",
        "no database-supplied kinetic parameters", slice_.module.validation.get("database_kinetic_parameters"),
    )
    module_provenance = slice_.module.model.provenance[0] if slice_.module.model.provenance else {}
    _require(
        module_provenance.get("rate_source") == "independent_synthetic_overlays"
        and tuple(module_provenance.get("database_kinetic_parameters", ())) == ()
        and module_provenance.get("real_kinetics_claimed") is False
        and module_provenance.get("calibrated") is False,
        "E-CAP-001", "/synthetic_kinetics/model_provenance",
        "independent synthetic overlays, no database kinetics, no real-kinetics claim, uncalibrated",
        dict(module_provenance),
    )
    checks.passed(
        "KIN-SYNTHETIC-EVIDENCE", "kinetics",
        "every overlay is explicit synthetic evidence that supplies no real kinetic constant",
        "all overlays are synthetic_kinetic_assumption; database_kinetic_parameters=()",
    )
    checks.passed(
        "KIN-DECLARED-RATE-VALUES", "kinetics",
        "every bound rate is an arbitrary declared demonstration value",
        f"declared values {dict(sorted((item['parameter']['id'], item['parameter']['declared_value']) for item in records))}",
    )

    factor_checks: list[str] = []
    for overlay in overlays:
        reaction = next(item for item in projection.reactions if item.reaction_id == overlay.reaction_id)
        states = [
            node.params["name"] for node in overlay.rate_dag.nodes if node.op == "state"
        ]
        expected = []
        for participant in reaction.reactants:
            canonical = projection.canonical_by_chebi.get(participant.chebi_id)
            expected.append(
                _state_for_canonical(canonical) if canonical is not None
                else dict(g1.G1_BUFFER_IDS)[participant.chebi_id]
            )
        _require(
            sorted(states) == sorted(expected), "E-REF-001",
            f"/synthetic_kinetics/overlays/{overlay.overlay_id}/reactant_factors",
            tuple(sorted(expected)), tuple(sorted(states)),
        )
        factor_checks.append(overlay.reaction_id)
    checks.passed(
        "KIN-REACTANT-FACTORS", "kinetics",
        "each synthetic rate law uses exactly the Rhea reactant species and the declared parameter",
        f"reactant-derived factors verified for {tuple(factor_checks)}",
    )

    section = {
        "rate_binding_role": "arbitrary_declared_demonstration",
        "rate_inference_attempted": False,
        "database_kinetic_parameters": [],
        "not_real_kinetics": True,
        "overlays": records,
    }
    return section, bindings


def _assembly_section(projection: Any, slice_: Any, checks: _Checks) -> dict[str, Any]:
    model = slice_.model
    _require(
        slice_.module.module_digest == stable_digest(slice_.module), "E-REF-001",
        "/assembly/module_digest", stable_digest(slice_.module), slice_.module.module_digest,
    )
    _require(
        slice_.plan.plan_digest == stable_digest(slice_.plan), "E-REF-001",
        "/assembly/plan_digest", stable_digest(slice_.plan), slice_.plan.plan_digest,
    )
    _require(
        model.model_digest == stable_digest(model), "E-REF-001",
        "/assembly/model_digest", stable_digest(model), model.model_digest,
    )
    _require(
        slice_.assembly.model.model_digest == model.model_digest, "E-REF-001",
        "/assembly/assembly_model_digest", model.model_digest, slice_.assembly.model.model_digest,
    )
    _require(
        slice_.assembly.report.model_digest == model.model_digest
        and slice_.assembly.report.plan_digest == slice_.plan.plan_digest,
        "E-REF-001", "/assembly/report_digests",
        {"plan": slice_.plan.plan_digest, "model": model.model_digest},
        {
            "plan": slice_.assembly.report.plan_digest,
            "model": slice_.assembly.report.model_digest,
        },
    )
    _require(
        slice_.module.entity_map_ref.get("projection_digest") == projection.projection_digest,
        "E-REF-001", "/assembly/entity_map_ref/projection_digest",
        projection.projection_digest, slice_.module.entity_map_ref.get("projection_digest"),
    )
    _require(
        slice_.module.entity_map_ref.get("snapshot_digest") == g1.G1_SNAPSHOT_DIGEST,
        "E-REF-001", "/assembly/entity_map_ref/snapshot_digest",
        g1.G1_SNAPSHOT_DIGEST, slice_.module.entity_map_ref.get("snapshot_digest"),
    )
    checks.passed(
        "ASM-DIGESTS", "assembly",
        "module, plan, model and entity-map digests recompute consistently",
        "module/plan/model digests re-derived; projection and snapshot digests cross-checked",
    )

    replay = g1.g1_assembly(projection)
    _require(
        replay.module_digest == slice_.module_digest
        and replay.plan_digest == slice_.plan_digest
        and replay.model_digest == slice_.model_digest,
        "E-REF-001", "/assembly/replay",
        {"module": slice_.module_digest, "plan": slice_.plan_digest, "model": slice_.model_digest},
        {"module": replay.module_digest, "plan": replay.plan_digest, "model": replay.model_digest},
        remedy="The same pinned inputs must replay to the same structure digests.",
    )
    checks.passed(
        "ASM-DETERMINISTIC-REPLAY", "assembly",
        "replaying the assembly from the same pinned projection yields identical digests",
        "module/plan/model digests equal on independent replay",
    )

    port_bindings = [
        {
            "closure_id": binding["closure_id"],
            "port": f"{binding['target'].module_id}@{binding['target'].module_version}:{binding['target'].port_id}",
            "mode": binding["mode"],
            "value": binding["value_or_input_ref"].get("value"),
            "approximation_id": binding["value_or_input_ref"].get("approximation_id"),
        }
        for binding in model.port_bindings
    ]
    assembly_checks = [
        {"check_id": item.check_id, "status": item.status.value, "reason": item.reason}
        for item in slice_.assembly.report.checks
    ]
    certificate_statuses = {
        str(key): value.value for key, value in slice_.assembly.report.certificate_statuses.items()
    }
    return {
        "module_id": slice_.module.module_id,
        "module_version": slice_.module.module_version,
        "plan_id": slice_.plan.plan_id,
        "module_digest": slice_.module_digest,
        "plan_digest": slice_.plan.plan_digest,
        "model_digest": slice_.model_digest,
        "model_state_order": list(model.state_order),
        "model_channel_order": list(model.channel_order),
        "port_bindings": port_bindings,
        "closures": dict(slice_.assembly.report.closures),
        "approximations": list(slice_.assembly.report.approximations),
        "open_ports": list(slice_.assembly.report.open_ports),
        "assembly_checks": assembly_checks,
        "certificate_statuses": certificate_statuses,
        "readiness": dict(slice_.assembly.report.readiness),
        "replay": {
            "match": True,
            "module_digest": replay.module_digest,
            "plan_digest": replay.plan_digest,
            "model_digest": replay.model_digest,
        },
        "problem": None,  # filled by the caller after binding
    }


def _problem_section(problem: Any, bindings: Mapping[str, Any], checks: _Checks) -> dict[str, Any]:
    model = problem.model
    _require(
        problem.problem_digest == stable_digest(problem), "E-REF-001",
        "/assembly/problem/problem_digest", stable_digest(problem), problem.problem_digest,
    )
    _require(
        set(problem.parameter_bindings) == {item.id for item in model.parameters}, "E-SCHEMA-001",
        "/assembly/problem/parameter_bindings",
        {item.id for item in model.parameters}, tuple(sorted(problem.parameter_bindings)),
    )
    for parameter in model.parameters:
        value = problem.parameter_bindings[parameter.id]
        _require(
            isinstance(value, numbers.Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) > 0.0,
            "E-NUM-001", f"/assembly/problem/parameter_bindings/{parameter.id}",
            "a finite positive declared value", value,
        )
        _require(
            float(value) == float(bindings[parameter.id]), "E-REF-001",
            f"/assembly/problem/parameter_bindings/{parameter.id}",
            bindings[parameter.id], value,
        )
        _require(
            parameter.trainable is False and parameter.prior is None, "E-CAP-001",
            f"/assembly/problem/parameters/{parameter.id}",
            {"trainable": False, "prior": None},
            {"trainable": parameter.trainable, "prior": parameter.prior},
        )
    x0 = dict(problem.initial.x0)
    _require(
        set(x0) == set(model.state_order), "E-SCHEMA-001", "/assembly/problem/initial",
        tuple(model.state_order), tuple(sorted(x0)),
    )
    local_initial = {key.rsplit(":", 1)[-1]: value for key, value in x0.items()}
    _require(
        local_initial == dict(g1.G1_DEFAULT_INITIAL), "E-STATE-001", "/assembly/problem/initial",
        dict(g1.G1_DEFAULT_INITIAL), local_initial,
    )
    _require(
        tuple(problem.time_span) == g1.G1_DEFAULT_TIME_SPAN, "E-TIME-001",
        "/assembly/problem/time_span", g1.G1_DEFAULT_TIME_SPAN, tuple(problem.time_span),
    )
    _require(
        len(problem.output_grid) == g1.G1_DEFAULT_OUTPUT_SLICES
        and tuple(problem.output_grid) == tuple(sorted(problem.output_grid))
        and problem.output_grid[0] == g1.G1_DEFAULT_TIME_SPAN[0]
        and problem.output_grid[-1] == g1.G1_DEFAULT_TIME_SPAN[1],
        "E-TIME-001", "/assembly/problem/output_grid",
        f"{g1.G1_DEFAULT_OUTPUT_SLICES} increasing declared slices over {g1.G1_DEFAULT_TIME_SPAN}",
        (len(problem.output_grid), tuple(problem.output_grid[:2])),
    )
    context = dict(problem.context)
    _require(
        context.get("data_role") == "synthetic_structural_demonstration"
        and context.get("is_experimental_data") is False
        and context.get("calibrated") is False
        and context.get("real_kinetics_claimed") is False
        and context.get("rate_binding_role") == "arbitrary_declared_demonstration",
        "E-CAP-001", "/assembly/problem/context",
        {
            "data_role": "synthetic_structural_demonstration",
            "is_experimental_data": False,
            "calibrated": False,
            "real_kinetics_claimed": False,
            "rate_binding_role": "arbitrary_declared_demonstration",
        },
        context,
    )
    _require(
        dict(problem.boundary) == {} and dict(problem.inputs) == {}, "E-REF-001",
        "/assembly/problem/boundary_inputs", {"boundary": {}, "inputs": {}},
        {"boundary": dict(problem.boundary), "inputs": dict(problem.inputs)},
    )
    _require(
        tuple(problem.scheduled_events) == (), "E-REF-001", "/assembly/problem/scheduled_events",
        "no scheduled events in the structural demonstration", tuple(problem.scheduled_events),
    )
    _require(
        tuple(model.observations) == () and tuple(model.interventions) == (), "E-CAP-001",
        "/assembly/problem/data_surface",
        "no observation or intervention surface in the structure manifest",
        {"observations": len(model.observations), "interventions": len(model.interventions)},
    )
    _require(
        len(problem.approximations) == len(dict(g1.G1_BUFFER_IDS)), "E-APPROX-001",
        "/assembly/problem/approximations",
        "one declared fixed-buffer approximation per buffered species", len(problem.approximations),
    )
    checks.passed(
        "PRB-BINDING-CLOSED", "assembly",
        "every declared parameter and initial state is explicitly bound in the ProblemSpec",
        f"{len(model.parameters)} synthetic rate parameters; {len(x0)} dynamic initial values; grid "
        f"{g1.G1_DEFAULT_OUTPUT_SLICES} slices",
    )
    checks.passed(
        "PRB-NO-DATA-SURFACE", "assembly",
        "the bound problem exposes no observation, intervention or experimental-data surface",
        "observations=(); interventions=(); boundary={}; inputs={}; scheduled_events=(); "
        "context data_role=synthetic_structural_demonstration",
    )
    return {
        "problem_digest": problem.problem_digest,
        "model_digest": problem.model_digest,
        "parameter_bindings": {
            key: float(problem.parameter_bindings[key]) for key in sorted(problem.parameter_bindings)
        },
        "initial": local_initial,
        "time_span": list(problem.time_span),
        "output_grid_points": len(problem.output_grid),
        "context": context,
        "data_surface": {
            "observations": [],
            "interventions": [],
            "scheduled_events": [],
            "boundary": {},
            "inputs": {},
            "approximations": [item.id for item in problem.approximations],
        },
    }


def _claims_section(slice_: Any, problem: Any, checks: _Checks) -> dict[str, Any]:
    model = slice_.model
    readiness = dict(slice_.readiness)
    for flag in ("structure_ready", "observation_mapping_ready", "kinetic_overlay_complete",
                 "buffered_species_explicit", "conservation_structural", "ode_assembled",
                 "synthetic_ode_executable"):
        _require(readiness.get(flag) is True, "E-SCHEMA-001", f"/readiness/{flag}", True, readiness.get(flag))
    for flag in ("simulation_ready", "fit_ready", "identify_ready", "real_kinetics_claimed"):
        _require(readiness.get(flag) is False, "E-CAP-001", f"/readiness/{flag}", False, readiness.get(flag))
    missing = set(REQUIRED_DISABLED_CLAIMS) - set(g1.G1_DISABLED_CLAIMS)
    _require(not missing, "E-CAP-001", "/claims/disabled", g1.G1_DISABLED_CLAIMS, tuple(sorted(missing)))
    _require(
        not [item for item in model.parameters if item.trainable], "E-CAP-001",
        "/claims/trainable_parameters", "no trainable parameter in the structure manifest",
        tuple(item.id for item in model.parameters if item.trainable),
    )
    _require(
        not [item for item in model.parameters if item.prior is not None], "E-CAP-001",
        "/claims/priors", "no parameter prior in the structure manifest",
        tuple(item.id for item in model.parameters if item.prior is not None),
    )
    checks.passed(
        "GATE-FIT-IDENTIFY-CLOSED", "contract",
        "simulation/fit/identify readiness and real-kinetics claims stay hard False",
        "simulation_ready=False; fit_ready=False; identify_ready=False; real_kinetics_claimed=False",
    )
    checks.passed(
        "GATE-RATE-INFERENCE-CLOSED", "contract",
        "no database rate, trainable parameter, prior or inferred rate is present",
        "arbitrary declared demonstration rates only; no trainable parameters; no priors",
    )
    checks.not_testable(
        "CLAIM-REAL-KINETICS-NOT-VALIDATED", "contract",
        "real kinetic validity is never claimed by a structure manifest",
        "Rhea/UniProt supply structure and enzyme evidence only; synthetic overlays are not measured kinetics",
    )
    checks.not_testable(
        "CLAIM-ABSOLUTE-CONCENTRATION-NOT-VALIDATED", "contract",
        "absolute concentration, flux and mechanism claims are never made",
        "buffer levels and synthetic states are dimensionless declared demonstration values",
    )
    return {
        "declared": list(g1.G1_DECLARED_CLAIMS),
        "disabled": list(g1.G1_DISABLED_CLAIMS),
        "data_stage": "STRUCTURE_ONLY",
        "fit_opened": False,
        "rates_inferred": False,
    }


def _readiness_section(slice_: Any, executed: bool) -> dict[str, Any]:
    readiness = {
        "source_pinned": True,
        "structure_ready": bool(slice_.readiness.get("structure_ready", False)),
        "entity_map_ready": bool(slice_.readiness.get("observation_mapping_ready", False)),
        "buffers_explicit": bool(slice_.readiness.get("buffered_species_explicit", False)),
        "synthetic_kinetics_complete": bool(slice_.readiness.get("kinetic_overlay_complete", False)),
        "assembly_ready": bool(slice_.readiness.get("ode_assembled", False)),
        "problem_bound": True,
        "synthetic_ode_executed": executed,
        "trajectory_conservation_demonstrated": executed,
        "simulation_ready": False,
        "fit_ready": False,
        "identify_ready": False,
        "real_kinetics_claimed": False,
        "rate_inference_attempted": False,
        "absolute_concentration_claimed": False,
    }
    for flag in REQUIRED_TRUE_GATES:
        if readiness.get(flag) is not True:
            _fail("E-SCHEMA-001", f"/readiness/{flag}", True, readiness.get(flag))
    return readiness


# ---------------------------------------------------------------------------
# Public builder


def build_stage_g1_manifest(
    *,
    snapshot_path: str | Path | None = None,
    execute_synthetic_demo: bool = False,
) -> RealPathwayManifest:
    """Build the auditable structure + synthetic-kinetics manifest for Stage G1.

    The default is intentionally structure-only: no observation fixture is
    imported or read and no data stage runs.  ``execute_synthetic_demo=True``
    additionally executes the already-declared synthetic G1 ODE once to record
    its HARD pyrimidine-conservation evidence; it still reads no observations
    and never fits anything.
    """

    if not isinstance(execute_synthetic_demo, bool):
        _fail("E-SCHEMA-001", "/execute_synthetic_demo", "a boolean", execute_synthetic_demo)
    path = _snapshot_path(snapshot_path)
    snapshot = _load_pinned_snapshot(path)
    raw_payload = json.loads(path.read_text(encoding="utf-8"))
    _require(
        isinstance(raw_payload, Mapping), "E-SCHEMA-001", "/source", "a JSON object", type(raw_payload).__name__,
    )
    projection = g1.load_g1_rhea_projection(path)
    _require(
        projection.snapshot_digest == snapshot.snapshot_digest
        and projection.map_digest == snapshot.entity_map.map_digest,
        "E-SOURCE-001", "/source/projection",
        {"snapshot_digest": snapshot.snapshot_digest, "map_digest": snapshot.entity_map.map_digest},
        {"snapshot_digest": projection.snapshot_digest, "map_digest": projection.map_digest},
    )

    checks = _Checks()
    source = _source_section(snapshot, path, raw_payload, checks)

    slice_ = g1.g1_assembly(projection)
    structure = _structure_section(projection, slice_, checks)
    buffers = _buffers_section(projection, slice_, checks)
    synthetic_kinetics, bindings = _kinetics_section(projection, slice_, checks)
    conservation = {
        "certificate_verified": True,
        "structural_max": 0.0,
        "invariant": "pyrimidine carrier sum over the four dynamic states",
        "matrix": structure["stoichiometry"]["C"],
        "C_times_S": structure["stoichiometry"]["C_times_S"],
        "tolerance": dict(g1.G1_CONSERVATION_TOLERANCE),
        "preregistered_max_drift": float(g1.G1_CONSERVATION_MAX_DRIFT),
    }

    assembly = _assembly_section(projection, slice_, checks)
    problem = g1.g1_problem(slice_, rate_bindings=bindings)
    assembly["problem"] = _problem_section(problem, bindings, checks)
    claims = _claims_section(slice_, problem, checks)
    readiness = _readiness_section(slice_, executed=False)

    if execute_synthetic_demo:
        compiled = compile_backend(problem, "ODE")
        result = simulate(compiled)
        _require(
            isinstance(result, SimulationResult), "E-CAP-001", "/execution/result",
            "one synthetic ODE SimulationResult", type(result).__name__,
        )
        times = tuple(float(item) for item in result.time)
        _require(
            len(times) == g1.G1_DEFAULT_OUTPUT_SLICES
            and times[0] == g1.G1_DEFAULT_TIME_SPAN[0]
            and times[-1] == g1.G1_DEFAULT_TIME_SPAN[1]
            and all(left < right for left, right in zip(times, times[1:])),
            "E-TIME-001", "/execution/times",
            f"{g1.G1_DEFAULT_OUTPUT_SLICES} increasing slices over {g1.G1_DEFAULT_TIME_SPAN}",
            (len(times), times[:2]),
        )
        check = g1.g1_conservation_check(compiled, result)
        _require(
            check.passed and check.structural_max == 0.0 and check.hard_report_valid,
            "E-CONSERV-001", "/execution/conservation",
            "HARD pyrimidine conservation and positivity on the declared trajectory",
            {"passed": check.passed, "constraint": check.constraint_status.value,
             "positivity": check.positivity_status.value, "hard_report_valid": check.hard_report_valid},
            remedy="Drift above the preregistered tolerance is a failure, never a penalty.",
        )
        checks.passed(
            "EXEC-SYNTHETIC-ODE", "execution",
            "the declared synthetic four-state ODE executes and conserves total pyrimidine",
            "HARD pyrimidine_sum constraint PASS, positivity PASS, structural C S = 0, "
            "drift within the preregistered tolerance",
        )
        readiness = _readiness_section(slice_, executed=True)
    else:
        checks.not_testable(
            "EXEC-SYNTHETIC-ODE", "execution",
            "synthetic ODE execution is optional evidence for this structural manifest",
            "execution not requested; the structural certificate and declared overlays are still verified",
        )

    provenance = _provenance_steps(
        path=path,
        snapshot=snapshot,
        projection=projection,
        slice_=slice_,
        buffer_records=buffers["species"],
        overlays=synthetic_kinetics["overlays"],
        conservation=conservation,
        problem=problem,
        executed=execute_synthetic_demo,
    )
    _require(
        set(MANIFEST_CHECK_IDS) == {item.check_id for item in checks.items}, "E-SCHEMA-001",
        "/checks", "the declared structural check vocabulary", tuple(sorted(item.check_id for item in checks.items)),
    )
    manifest = RealPathwayManifest(
        schema=MANIFEST_SCHEMA,
        manifest_id=MANIFEST_ID,
        manifest_version=MANIFEST_VERSION,
        source=source,
        structure=structure,
        buffers=tuple(buffers["species"]),
        synthetic_kinetics=synthetic_kinetics,
        conservation=conservation,
        assembly=assembly,
        claims=claims,
        readiness=readiness,
        checks=checks.finish(),
        provenance=provenance,
    )
    return manifest.assert_valid()


def _provenance_steps(
    *,
    path: Path,
    snapshot: RheaSnapshot,
    projection: Any,
    slice_: Any,
    buffer_records: Any,
    overlays: Any,
    conservation: Mapping[str, Any],
    problem: Any,
    executed: bool,
) -> tuple[ProvenanceStep, ...]:
    def step(name: str, artifact: str, input_digest: str | None, output_digest: str, description: str) -> ProvenanceStep:
        return ProvenanceStep(
            step=name,
            artifact=artifact,
            input_digest=input_digest,
            output_digest=output_digest,
            description=description,
        )

    steps = [
        step(
            "pin_rhea_snapshot", "Rhea snapshot JSON", None, snapshot.snapshot_digest,
            f"sha256 of {_display_path(path)} equals the pinned {g1.G1_SNAPSHOT_DIGEST}",
        ),
        step(
            "verify_raw_source_documents", "retained Rhea/UniProt source bytes",
            snapshot.snapshot_digest,
            stable_digest([dict(snapshot.source_documents[name]) for name in sorted(snapshot.source_documents)]),
            "every retained raw document re-hashed against its declared SHA-256",
        ),
        step(
            "adapt_rhea_projection", "RheaPathwayProjection",
            snapshot.snapshot_digest, projection.projection_digest,
            "fixed Drosophila structural evidence projected onto the eight-analyte measured panel",
        ),
        step(
            "declare_entity_map", "RheaEntityMapSpec",
            snapshot.snapshot_digest, projection.map_digest,
            "versioned exact ChEBI entity mapping",
        ),
        step(
            "declare_buffered_species", "explicit fixed buffered cofactors",
            projection.projection_digest, stable_digest(list(buffer_records)),
            "five non-dynamic participants declared as external fixed-level buffers",
        ),
        step(
            "declare_synthetic_overlays", "independent KineticOverlay set",
            projection.projection_digest, stable_digest(list(overlays)),
            "one declared synthetic power-law overlay per selected reaction",
        ),
        step(
            "verify_conservation_certificate", "C S = 0 pyrimidine certificate",
            stable_digest(conservation["matrix"]),
            stable_digest({"C": conservation["matrix"], "C_times_S": conservation["C_times_S"]}),
            "structural pyrimidine invariant verified against the fixed stoichiometry",
        ),
        step(
            "plan_assembly", "AssemblyPlan", stable_digest(list(overlays)),
            slice_.plan_digest, "E0 assembly plan including fixed buffer closures and approximations",
        ),
        step(
            "assemble_model", "ModelSpec", slice_.plan_digest,
            slice_.model_digest, "E1 assembled four-state ODE with named buffer constants",
        ),
        step(
            "bind_problem", "ProblemSpec", slice_.model_digest,
            problem.problem_digest, "declared synthetic demonstration values bound into the problem",
        ),
    ]
    if executed:
        steps.append(step(
            "execute_synthetic_ode", "single synthetic ODE demonstration",
            problem.problem_digest, stable_digest({"executed": True, "conservation": "PASS"}),
            "one declared synthetic run checked against the preregistered conservation tolerance",
        ))
    return tuple(steps)


# ---------------------------------------------------------------------------
# Verification


def _diagnostic(
    code: str,
    path: str,
    expected: Any,
    actual: Any,
    *,
    remedy: str = "",
    diagnostics: list[Diagnostic],
) -> None:
    diagnostics.append(Diagnostic(
        code=code,
        severity=Severity.ERROR,
        stage="compile",
        path=path,
        object_ref=None,
        expected=expected,
        actual=actual,
        blocking_scope="compile",
        claim_ids=(),
        remedy=remedy,
    ))


def _candidate_payload(candidate: Any, diagnostics: list[Diagnostic]) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(candidate, RealPathwayManifest):
        return candidate.to_payload(), candidate.digest
    if not isinstance(candidate, Mapping):
        _diagnostic(
            "E-SCHEMA-001", "/", "a RealPathwayManifest or a manifest JSON mapping",
            type(candidate).__name__, diagnostics=diagnostics,
        )
        return None, None
    data = dict(candidate)
    claimed_digest = data.pop("manifest_digest", None)
    payload: dict[str, Any] = {}
    try:
        for key, value in data.items():
            if not isinstance(key, str):
                _diagnostic("E-SCHEMA-001", "/", "string manifest keys", repr(key), diagnostics=diagnostics)
                return None, None
            payload[key] = _plain(value)
    except ContractError as error:
        diagnostics.extend(error.report.diagnostics)
        return None, None
    if claimed_digest is not None:
        if not isinstance(claimed_digest, str):
            _diagnostic("E-SCHEMA-001", "/manifest_digest", "a SHA-256 string", claimed_digest, diagnostics=diagnostics)
        else:
            recomputed = stable_digest(payload)
            if claimed_digest != recomputed:
                _diagnostic(
                    "E-SOURCE-001", "/manifest_digest",
                    "the digest recomputed over the manifest payload", claimed_digest,
                    remedy="The manifest payload was modified after its digest was recorded.",
                    diagnostics=diagnostics,
                )
    return payload, claimed_digest


def _verify_gate_closure(payload: Mapping[str, Any], diagnostics: list[Diagnostic]) -> None:
    readiness = payload.get("readiness")
    if not isinstance(readiness, Mapping):
        _diagnostic("E-SCHEMA-001", "/readiness", "a readiness mapping", readiness, diagnostics=diagnostics)
    else:
        for flag in REQUIRED_FALSE_GATES:
            if readiness.get(flag) is not False:
                _diagnostic(
                    "E-CAP-001", f"/readiness/{flag}", False, readiness.get(flag),
                    remedy="Fit, identify, real-kinetics and rate-inference gates must stay closed.",
                    diagnostics=diagnostics,
                )
    claims = payload.get("claims")
    disabled = claims.get("disabled") if isinstance(claims, Mapping) else None
    if not isinstance(disabled, (list, tuple)):
        _diagnostic("E-SCHEMA-001", "/claims/disabled", "the disabled claim list", disabled, diagnostics=diagnostics)
    else:
        missing = sorted(set(REQUIRED_DISABLED_CLAIMS) - {str(item) for item in disabled})
        if missing:
            _diagnostic(
                "E-CAP-001", "/claims/disabled", "every required disabled claim", missing,
                remedy="A structural manifest cannot drop a disabled real-kinetics claim.",
                diagnostics=diagnostics,
            )
    checks = payload.get("checks")
    if not isinstance(checks, (list, tuple)):
        _diagnostic("E-SCHEMA-001", "/checks", "a check list", type(checks).__name__, diagnostics=diagnostics)
        return
    seen: set[str] = set()
    for index, item in enumerate(checks):
        base = f"/checks/{index}"
        if not isinstance(item, Mapping):
            _diagnostic("E-SCHEMA-001", base, "a manifest check mapping", type(item).__name__, diagnostics=diagnostics)
            continue
        check_id = item.get("check_id")
        if not isinstance(check_id, str) or not check_id:
            _diagnostic("E-SCHEMA-001", base + "/check_id", "a non-empty check ID", check_id, diagnostics=diagnostics)
            continue
        if check_id in seen:
            _diagnostic("E-SCHEMA-001", base + "/check_id", "unique check IDs", check_id, diagnostics=diagnostics)
        seen.add(check_id)
        if item.get("blocking") is True and item.get("status") != TestStatus.PASS.value:
            _diagnostic(
                "E-CAP-001", base + "/status", TestStatus.PASS.value, item.get("status"),
                remedy="A blocking structural check that is not PASS invalidates the manifest.",
                diagnostics=diagnostics,
            )
    kinetics = payload.get("synthetic_kinetics")
    if not isinstance(kinetics, Mapping):
        _diagnostic("E-SCHEMA-001", "/synthetic_kinetics", "a synthetic-kinetics section", kinetics, diagnostics=diagnostics)
        return
    if kinetics.get("not_real_kinetics") is not True:
        _diagnostic("E-CAP-001", "/synthetic_kinetics/not_real_kinetics", True, kinetics.get("not_real_kinetics"), diagnostics=diagnostics)
    if tuple(kinetics.get("database_kinetic_parameters") or ()) != ():
        _diagnostic(
            "E-CAP-001", "/synthetic_kinetics/database_kinetic_parameters", [],
            kinetics.get("database_kinetic_parameters"), diagnostics=diagnostics,
        )
    overlays = kinetics.get("overlays")
    if not isinstance(overlays, (list, tuple)) or not overlays:
        _diagnostic("E-REF-001", "/synthetic_kinetics/overlays", "one overlay per reaction", overlays, diagnostics=diagnostics)
        return
    for index, overlay in enumerate(overlays):
        base = f"/synthetic_kinetics/overlays/{index}"
        parameter = overlay.get("parameter") if isinstance(overlay, Mapping) else None
        if not isinstance(parameter, Mapping):
            _diagnostic("E-SCHEMA-001", base + "/parameter", "a declared rate parameter", parameter, diagnostics=diagnostics)
            continue
        if parameter.get("trainable") is not False:
            _diagnostic("E-CAP-001", base + "/parameter/trainable", False, parameter.get("trainable"), diagnostics=diagnostics)
        if parameter.get("prior") is not None:
            _diagnostic("E-CAP-001", base + "/parameter/prior", None, parameter.get("prior"), diagnostics=diagnostics)
    source = payload.get("source")
    rhea = source.get("rhea") if isinstance(source, Mapping) else None
    if not isinstance(rhea, Mapping) or rhea.get("license") != "CC BY 4.0":
        _diagnostic(
            "E-SOURCE-003", "/source/rhea/license", "CC BY 4.0",
            rhea.get("license") if isinstance(rhea, Mapping) else rhea, diagnostics=diagnostics,
        )


def verify_stage_g1_manifest(
    candidate: RealPathwayManifest | Mapping[str, Any],
    *,
    snapshot_path: str | Path | None = None,
    execute_synthetic_demo: bool | None = None,
) -> ValidationReport:
    """Verify a manifest against the pinned assets and the closed-gate contract.

    The verifier never trusts the candidate: it rebuilds the manifest from the
    pinned Rhea bytes, compares every section and the payload digest, and
    independently re-checks that fit/identify/real-kinetics gates stay closed and
    that no rate parameter is trainable.  A mismatch is reported as a diagnostic
    instead of raising, so callers can inspect ``report.errors``.
    """

    diagnostics: list[Diagnostic] = []
    payload, _ = _candidate_payload(candidate, diagnostics)
    if payload is None:
        return ValidationReport(tuple(diagnostics))
    for name, constant in (
        ("/schema", MANIFEST_SCHEMA),
        ("/manifest_id", MANIFEST_ID),
        ("/manifest_version", MANIFEST_VERSION),
    ):
        if payload.get(name.lstrip("/")) != constant:
            _diagnostic(
                "E-SCHEMA-001", name, constant, payload.get(name.lstrip("/")), diagnostics=diagnostics,
            )
    if execute_synthetic_demo is None:
        readiness = payload.get("readiness")
        execute_synthetic_demo = bool(
            isinstance(readiness, Mapping) and readiness.get("synthetic_ode_executed") is True
        )
    try:
        expected = build_stage_g1_manifest(
            snapshot_path=snapshot_path,
            execute_synthetic_demo=execute_synthetic_demo,
        )
    except ContractError as error:
        return ValidationReport(tuple(diagnostics) + error.report.diagnostics)

    expected_payload = expected.to_payload()
    recomputed_digest = stable_digest(payload)
    if recomputed_digest != expected.digest:
        _diagnostic(
            "E-SOURCE-001", "/manifest_digest", expected.digest, recomputed_digest,
            remedy="The manifest does not reproduce from the pinned structure; rebuild it.",
            diagnostics=diagnostics,
        )
    for section in MANIFEST_SECTIONS:
        if section not in payload:
            _diagnostic(
                "E-SCHEMA-001", f"/{section}", "a required manifest section", None, diagnostics=diagnostics,
            )
            continue
        actual_value = payload[section]
        expected_value = expected_payload[section]
        if actual_value != expected_value:
            _diagnostic(
                "E-SOURCE-001", f"/{section}", stable_digest(expected_value), stable_digest(actual_value),
                remedy="Compare the section against a freshly built manifest; do not trust an edited copy.",
                diagnostics=diagnostics,
            )
    extra = sorted(set(payload) - set(expected_payload))
    if extra:
        _diagnostic(
            "E-SCHEMA-001", "/", "exactly the declared manifest sections", tuple(extra), diagnostics=diagnostics,
        )
    _verify_gate_closure(payload, diagnostics)
    return ValidationReport(tuple(diagnostics))


def export_stage_g1_manifest(
    path: str | Path,
    *,
    snapshot_path: str | Path | None = None,
    execute_synthetic_demo: bool = False,
) -> RealPathwayManifest:
    """Build, self-verify and atomically write the Stage G1 manifest JSON."""

    manifest = build_stage_g1_manifest(
        snapshot_path=snapshot_path, execute_synthetic_demo=execute_synthetic_demo,
    )
    report = verify_stage_g1_manifest(
        manifest,
        snapshot_path=snapshot_path,
        execute_synthetic_demo=execute_synthetic_demo,
    )
    if not report.ok:
        raise ContractError(report)
    manifest.write(path)
    return manifest


__all__ = [
    "EXPECTED_BUFFER_IDS",
    "EXPECTED_ORGANISM",
    "EXPECTED_REACTION_IDS",
    "EXPECTED_STATE_CHEBI",
    "EXPECTED_TAXON_ID",
    "MANIFEST_CHECK_IDS",
    "MANIFEST_ID",
    "MANIFEST_SCHEMA",
    "MANIFEST_SECTIONS",
    "MANIFEST_VERSION",
    "ManifestCheck",
    "ProvenanceStep",
    "REQUIRED_DISABLED_CLAIMS",
    "REQUIRED_FALSE_GATES",
    "REQUIRED_TRUE_GATES",
    "RealPathwayManifest",
    "build_stage_g1_manifest",
    "export_stage_g1_manifest",
    "verify_stage_g1_manifest",
]
