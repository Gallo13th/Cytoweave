"""Stage M-4 pre-registered literature-claim validation on the Stage M resource.

Design authority: ``docs/design/stage-m-cell-state-multiomics.md`` §3
(pre-registered literature claims and validation sets), §5 (retrospective
validation and adjudication) and §6 (admission/readiness boundaries).  The
claim table itself is frozen by Stage M-1 (``tools/data/stage_m_sources.py``,
``docs/design/stage-m-cell-state-multiomics.md`` §3); the dataset, views and
grouped splits come from Stage M-2 (:mod:`cytoweave.stage_m_data`); the cell
state predictor comes from Stage M-3 (:mod:`cytoweave.stage_m_model`) through
the declared adapter protocol below (:class:`StageM3Predictor`, with a
deterministic regularised-linear :class:`RidgeViewPredictor` fallback when the
M-3 module is unavailable).

What this module does
---------------------
* **Frozen claim evaluation** (:func:`run_validation`).  The claim set is frozen
  *before* any fit: either the pre-registered claims carried by the M-2 dataset
  or a validated M-1 ``literature_claim_table/v1`` document.  There is no claim
  selection, addition or substitution parameter; every run reports the frozen
  claim ids and the evaluated ids, and any post-hoc claim addition is
  structurally impossible.  Claims are never training labels.
* **Pre-registered adjudication**.  For each claim the module maps the
  biomarker/alteration to the M-2 view (pre-registered hotspot matrix, gene-level
  CN focus set, or tissue baseline), resolves the declared drug against the
  dataset drugs without substituting a "similar" compound, and reports sample
  counts and missingness.  Missing/absent drugs are ``UNADJUDICATED``;
  insufficient groups are ``NOT_TESTABLE`` without a point estimate; otherwise
  the claim is ``SUPPORTED`` or ``CONTRADICTED`` only when the bootstrap
  interval of the direction-adjusted effect excludes zero (design §5).
* **Effect and discriminative summaries**.  Direction-adjusted mean difference,
  standardised difference and odds ratio, AUROC/AUPRC against the declared
  binary sensitive/resistant split with the prevalence baseline, and percentile
  bootstrap intervals.  The binary cut is the drug-wide observed median and is
  reported; it is never tuned on the result.
* **Partial-data recovery** (:func:`fit_partial_data`).  Per view (``rna``,
  ``mutation``, ``cn``, ``combined``) and per drug, a predictor is fitted on the
  training cell lines of a cell-line-grouped K-fold split and predicts the
  held-out lines; the global-mean and tissue-only baselines are scored with the
  same observations.  Whether the held-out predictions recover the
  pre-registered claim direction/ranking is reported **separately** from the raw
  association as ``RECOVERED_FROM_PARTIAL_DATA`` / ``NOT_RECOVERED`` /
  ``NOT_TESTABLE`` (design §5).
* **Negative controls**.  Shuffled responses, random gene sets, mutation
  permutation and the tissue-only baseline are run through the same adjudication
  and must not produce false support; the tissue-only baseline is also the
  confounder check.  Tissue/lineage composition is reported per claim; a claim
  whose direction is explained by the tissue baseline is downgraded to
  ``NOT_TESTABLE`` (design §6).
* **Frozen report**.  The report is an immutable dataclass tree with a canonical
  SHA-256 digest; ``report.to_dict()`` is JSON-serialisable and digest-replayable.
  The report declares ``validation_ready`` for the synthetic fixture only,
  ``predict_ready`` for the declared holdout scope, and hard-wires
  ``causal_claim_ready = mechanism_claim_ready = absolute_claim_ready = False``
  with ``network_used = False`` and a closed real-data path (design §6).

Boundaries
----------
The synthetic fixture is self-authored, deterministic and CC0; no DepMap, CCLE
or PRISM byte is included.  The optional local real-data route accepts only a
byte-locked, licence-acknowledged dataset from outside the repository (through
the M-2 loader), produces a report-only result (``validation_ready = False``)
and never opens a network connection, writes a data file or makes a causal,
mechanistic, clinical or absolute claim.

Fixed public API: :func:`run_validation`, :func:`run_synthetic_validation`,
:func:`run_local_validation`, :func:`fit_partial_data`, :func:`claims_from_dataset`,
:func:`load_claim_table`, :func:`validate_literature_claim_table`,
:func:`claims_from_literature_table`, the frozen dataclasses they return, and the
frozen :data:`VALIDATION_CONFIG` thresholds/constants.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, NoReturn, Protocol, runtime_checkable

import numpy as np

from .errors import ContractError, contract_fail, freeze_value
from .specs import FrozenSpec, stable_digest
from .stage_m_data import (
    CN_FOCUS_GENES,
    DEFAULT_MIN_OBSERVED_FRACTION,
    DEFAULT_N_TOP_GENES,
    HOTSPOT_GENES,
    HOTSPOT_REGISTRY,
    MUTATION_ABSENCE_SEMANTICS,
    RESPONSE_DIRECTIONS,
    RESPONSE_UNIT,
    FeatureView,
    MultiOmicsDataset,
    SplitPlan,
    build_views,
    group_splits,
    load_dataset,
)


# ---------------------------------------------------------------------------
# Schema identity, frozen vocabulary and declared constants

VALIDATION_SCHEMA = "cytoweave.stage_m.validation_report/v1"
"""Schema id of the frozen Stage M-4 retrospective validation report."""

CLAIM_SCHEMA = "cytoweave.stage_m.preregistered_claim/v1"
CLAIM_RESULT_SCHEMA = "cytoweave.stage_m.claim_result/v1"
EFFECT_SCHEMA = "cytoweave.stage_m.effect_estimate/v1"
SAMPLE_SCHEMA = "cytoweave.stage_m.sample_counts/v1"
CONFOUNDING_SCHEMA = "cytoweave.stage_m.tissue_confounding/v1"
CONFOUNDER_SCHEMA = "cytoweave.stage_m.confounder_evaluation/v1"
TISSUE_SIGNAL_SCHEMA = "cytoweave.stage_m.tissue_signal/v1"
PARTIAL_SCHEMA = "cytoweave.stage_m.partial_recovery/v1"
FIT_SCHEMA = "cytoweave.stage_m.partial_data_fit/v1"
SKILL_SCHEMA = "cytoweave.stage_m.view_skill/v1"
RECOVERY_SCHEMA = "cytoweave.stage_m.recovery_result/v1"
CONTROL_SCHEMA = "cytoweave.stage_m.negative_control/v1"
READINESS_SCHEMA = "cytoweave.stage_m.validation_readiness/v1"
CLAIM_TABLE_SCHEMA = "cytoweave.stage_m.literature_claim_table/v1"
CONFIG_SCHEMA = "cytoweave.stage_m.validation_config/v1"

VALIDATION_ID = "stage_m_validation"
CODE_VERSION = "0.1.0"
PREDICTOR_INTERFACE_VERSION = "cytoweave.stage_m.partial_data_predictor/v1"
CLAIM_SOURCE_DATASET = "m2_dataset"
CLAIM_SOURCE_LITERATURE = "m1_literature_claim_table"

#: The four frozen adjudication statuses of design §5.
CLAIM_STATUSES: tuple[str, ...] = (
    "SUPPORTED", "CONTRADICTED", "NOT_TESTABLE", "UNADJUDICATED",
)
#: Statuses of the separately-reported partial-data recovery.
RECOVERY_STATUSES: tuple[str, ...] = (
    "RECOVERED_FROM_PARTIAL_DATA", "NOT_RECOVERED", "NOT_TESTABLE",
)
DRUG_ADJUDICATIONS: tuple[str, ...] = (
    "ADJUDICABLE", "UNADJUDICATED", "NOT_APPLICABLE",
)
DIRECTIONS: tuple[str, ...] = ("sensitive", "resistant", "non_specific")
ALTERATION_KINDS: tuple[str, ...] = (
    "hotspot_mutation", "activating_mutation", "amplification", "fusion", "lineage",
)
DATA_VIEWS: tuple[str, ...] = ("mutation", "cn", "tissue_baseline")
CLAIM_ROLES: tuple[str, ...] = (
    "primary_positive", "conditional_positive", "negative_resistance",
    "confounder", "negative_control",
)
#: Direction vocabulary of the frozen M-1 claim table (design §3).
LITERATURE_DIRECTIONS: tuple[str, ...] = ("sensitive", "resistant", "confounded")
LITERATURE_ROLES: tuple[str, ...] = (
    "primary_positive", "conditional_positive", "negative_resistant", "confounder",
)
LITERATURE_REVIEW_STATUSES: tuple[str, ...] = ("unverified", "verified")
CONTROL_KINDS: tuple[str, ...] = (
    "shuffled_response", "random_gene_set", "mutation_permutation",
    "tissue_only_baseline",
)
EVIDENCE_ROLE = "auxiliary_full_resource_non_independent"
PARTIAL_EVIDENCE_LABEL = "RECOVERED_FROM_PARTIAL_DATA"

#: Declared adjudication constants.  They are frozen module constants (recorded
#: in every report), never per-run tuning knobs.
MIN_GROUP_SIZE = 3
MIN_OBSERVED_RESPONSES = 2 * MIN_GROUP_SIZE
CI_LEVEL = 0.95
TISSUE_EXPLANATION_RATIO = 0.9
CONFOUNDER_ETA2_THRESHOLD = 0.25
CN_AMPLIFICATION_THRESHOLD = 2.0
BINARY_SENSITIVITY_QUANTILE = 0.5
NEGATIVE_CONTROL_REPETITIONS = 16
NEGATIVE_CONTROL_SEED = 20261211
#: Declared null false-support probability of one adjudication: a "supports"
#: verdict needs one side of the two-sided bootstrap interval, so under the null
#: it occurs at ``(1 - CI_LEVEL) / 2``.  A negative control passes when its
#: false-support count does not exceed the declared 95% upper binomial quantile
#: of that null rate over its evaluations (``_allowed_false_support``).
NEGATIVE_CONTROL_ALPHA = 0.05
NEGATIVE_CONTROL_NULL_SUPPORT_RATE = (1.0 - CI_LEVEL) / 2.0
NEGATIVE_CONTROL_CONFIDENCE = 0.95
RIDGE_LAMBDA = 1.0
DEFAULT_N_COMPONENTS = 5
DEFAULT_M3_PREDICTOR_ID = "stage_m3_cell_state_pca_ridge"
DEFAULT_FALLBACK_PREDICTOR_ID = "stage_m_ridge_view_predictor"
DEFAULT_N_FOLDS = 5
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_M_DATA_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "stage_m_data"
STAGE_M_SOURCES_CLAIM_TABLE = (
    REPO_ROOT / "tests" / "fixtures" / "stage_m_sources" / "literature_claims.json"
)
MAX_CLAIM_TABLE_BYTES = 4 * 1024 * 1024
FORBIDDEN_NETWORK_MODULES: tuple[str, ...] = (
    "socket", "ssl", "urllib", "http", "requests", "ftplib", "aiohttp",
    "boto3", "httpx",
)

_OBJECT_REF = (VALIDATION_ID,)
_CLAIM_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{1,79}$")
_GENE = re.compile(r"^[A-Z][A-Z0-9-]{0,15}$")
_DRUG_NAME = re.compile(r"^[a-z][a-z0-9_.:-]{1,63}$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .,+/_-]{0,63}$")
_PMID = re.compile(r"^[1-9][0-9]{6,8}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


# ---------------------------------------------------------------------------
# Strict-schema and plain-data helpers


def _claim_wrong(
    code: str, path: str, expected: Any, actual: Any, *, remedy: str = "",
) -> NoReturn:
    contract_fail(
        code, path, expected, actual, stage="claim", object_ref=_OBJECT_REF,
        remedy=remedy,
    )


def _schema_wrong(
    code: str, path: str, expected: Any, actual: Any, *, remedy: str = "",
) -> NoReturn:
    contract_fail(
        code, path, expected, actual, stage="schema", object_ref=_OBJECT_REF,
        remedy=remedy,
    )


def _plain(value: Any) -> Any:
    """Return a JSON/stable-digest compatible plain representation."""

    if isinstance(value, Mapping):
        return {str(key): _plain(value[key]) for key in value}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):  # pragma: no cover - reports carry plain data
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return _round_significant(float(value))
    if isinstance(value, float):
        return _round_significant(value)
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _plain(getattr(value, item.name))
            for item in dataclass_fields(value)
        }
    return value


def _round_significant(value: float, digits: int = 12) -> float:
    if not math.isfinite(value):
        _schema_wrong("E-NUM-001", "/value", "a finite reported value", value)
    if value == 0.0:
        return 0.0
    return float(format(value, f".{digits}g"))


def _finite(value: Any, path: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        _claim_wrong("E-NUM-001", path, "a finite real number", type(value).__name__)
    number = float(value)
    if not math.isfinite(number):
        _claim_wrong("E-NUM-001", path, "a finite real number", number)
    if positive and number <= 0.0:
        _claim_wrong("E-NUM-001", path, "a strictly positive finite number", number)
    return number


def _optional_finite(value: Any, path: str) -> float | None:
    return None if value is None else _finite(value, path)


def _int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        _claim_wrong("E-SCHEMA-001", path, "an integer", type(value).__name__)
    number = int(value)
    if number < minimum:
        _claim_wrong("E-NUM-001", path, f"an integer at least {minimum}", number)
    return number


def _text(value: Any, path: str, *, pattern: Any = None, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        _claim_wrong("E-SCHEMA-001", path, "a non-empty string", value)
    if pattern is not None and not pattern.fullmatch(value):
        _claim_wrong("E-SCHEMA-001", path, f"a value matching {pattern.pattern}", value)
    return value


def _sha256(value: Any, path: str) -> str:
    return _text(value, path, pattern=_SHA256)


def _mapping(value: Any, path: str, keys: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _claim_wrong("E-SCHEMA-001", path, "an object", type(value).__name__)
    unknown = set(value) - set(keys)
    missing = set(keys) - set(value)
    if unknown or missing:
        _claim_wrong(
            "E-SCHEMA-001", path, f"exactly the keys {list(keys)}",
            {"unknown": sorted(unknown), "missing": sorted(missing)},
        )
    return value


def _sequence(value: Any, path: str, *, minimum: int = 0) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _claim_wrong("E-SCHEMA-001", path, "an array", type(value).__name__)
    if len(value) < minimum:
        _claim_wrong("E-SCHEMA-001", path, f"an array of at least {minimum} items",
                     len(value))
    return tuple(value)


def _rng(seed: int, *parts: str) -> np.random.Generator:
    token = ":".join((str(int(seed)), *parts))
    value = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(value)


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


# ---------------------------------------------------------------------------
# Frozen pre-registered claims (M-1 table or M-2 dataset)


@dataclass(frozen=True)
class PreregisteredClaim(FrozenSpec):
    """One frozen, pre-registered literature claim (design §3).

    ``candidate_drugs`` is the claim's declared compound list in preference
    order.  The declared policy is ``first_available_listed_compound``: the first
    listed compound present in the dataset is used, and no other compound is ever
    substituted.  ``reviewed`` is the M-1 human review gate; an unreviewed claim
    is ``UNADJUDICATED`` and never enters scoring.
    """

    schema: str
    claim_id: str
    biomarker_gene: str | None
    alteration_kind: str
    alteration_detail: str | None
    direction: str
    data_view: str
    candidate_drugs: tuple[str, ...]
    tissue_scope: tuple[str, ...]
    pmid: str | None
    role: str
    reviewed: bool
    mapped: bool
    mapping_note: str
    source: str

    def __post_init__(self) -> None:
        if self.schema != CLAIM_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/schema", CLAIM_SCHEMA, self.schema)
        object.__setattr__(
            self, "claim_id", _text(self.claim_id, "/claim_id", pattern=_CLAIM_ID),
        )
        _text(self.alteration_kind, "/alteration_kind")
        if self.alteration_kind not in ALTERATION_KINDS:
            _claim_wrong("E-CLAIM-001", "/alteration_kind", list(ALTERATION_KINDS),
                         self.alteration_kind)
        if self.direction not in DIRECTIONS:
            _claim_wrong("E-CLAIM-001", "/direction", list(DIRECTIONS), self.direction)
        if self.data_view not in DATA_VIEWS:
            _claim_wrong("E-CLAIM-001", "/data_view", list(DATA_VIEWS), self.data_view)
        if self.role not in CLAIM_ROLES:
            _claim_wrong("E-CLAIM-001", "/role", list(CLAIM_ROLES), self.role)
        if self.source not in (CLAIM_SOURCE_DATASET, CLAIM_SOURCE_LITERATURE):
            _claim_wrong("E-SCHEMA-001", "/source",
                         [CLAIM_SOURCE_DATASET, CLAIM_SOURCE_LITERATURE], self.source)
        if not isinstance(self.reviewed, bool):
            _claim_wrong("E-CLAIM-001", "/reviewed", "a boolean", self.reviewed)
        if not isinstance(self.mapped, bool):
            _claim_wrong("E-CLAIM-001", "/mapped", "a boolean", self.mapped)
        if not isinstance(self.mapping_note, str):
            _claim_wrong("E-CLAIM-001", "/mapping_note", "a string", self.mapping_note)
        candidate_drugs = tuple(self.candidate_drugs)
        for index, drug in enumerate(candidate_drugs):
            _text(drug, f"/candidate_drugs[{index}]", pattern=_DRUG_NAME)
        if len(set(candidate_drugs)) != len(candidate_drugs):
            _claim_wrong("E-CLAIM-001", "/candidate_drugs", "unique drug names",
                         candidate_drugs)
        object.__setattr__(self, "candidate_drugs", candidate_drugs)
        scope = tuple(self.tissue_scope)
        if not scope:
            _claim_wrong("E-CLAIM-001", "/tissue_scope", "a non-empty scope", ())
        for index, label in enumerate(scope):
            if label != "*":
                _text(label, f"/tissue_scope[{index}]", pattern=_LABEL)
        object.__setattr__(self, "tissue_scope", scope)
        if self.alteration_detail is not None:
            _text(self.alteration_detail, "/alteration_detail", pattern=_LABEL)
        if self.pmid is not None:
            _text(self.pmid, "/pmid", pattern=_PMID)
        if self.role == "confounder":
            if self.direction != "non_specific":
                _claim_wrong("E-CLAIM-001", "/direction", "non_specific", self.direction)
            if self.biomarker_gene is not None or candidate_drugs:
                _claim_wrong(
                    "E-CLAIM-001", "/claim",
                    "a null biomarker and no candidate drugs for a lineage confounder",
                    {"biomarker_gene": self.biomarker_gene,
                     "candidate_drugs": list(candidate_drugs)},
                )
            if self.data_view != "tissue_baseline":
                _claim_wrong("E-CLAIM-001", "/data_view", "tissue_baseline",
                             self.data_view)
        else:
            _text(self.biomarker_gene, "/biomarker_gene", pattern=_GENE)
            if not candidate_drugs:
                _claim_wrong(
                    "E-CLAIM-001", "/candidate_drugs",
                    "the claim's declared drug candidates", (),
                    remedy="A drug claim always declares its compound list.",
                )
            if self.direction == "non_specific":
                _claim_wrong("E-CLAIM-001", "/direction",
                             "sensitive or resistant for a drug claim", self.direction)
        if not self.mapped and not self.mapping_note:
            _claim_wrong(
                "E-CLAIM-001", "/mapping_note",
                "the reason an unmapped claim is UNADJUDICATED", "",
            )
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


def claims_from_dataset(dataset: MultiOmicsDataset) -> tuple[PreregisteredClaim, ...]:
    """Return the frozen pre-registered claims carried by an M-2 dataset."""

    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset",
                     type(dataset).__name__)
    claims: list[PreregisteredClaim] = []
    for record in sorted(dataset.claims, key=lambda item: item.claim_id):
        if record.role == "confounder":
            direction = "non_specific"
            candidates: tuple[str, ...] = ()
            reviewed = record.evidence_status != "unverified_requires_m1_review"
            view = "tissue_baseline"
            kind = "lineage"
        else:
            direction = record.expected_direction
            candidates = (record.drug,) if record.drug is not None else ()
            reviewed = record.evidence_status != "unverified_requires_m1_review"
            view = record.data_view
            kind = record.alteration_kind
        claims.append(
            PreregisteredClaim(
                schema=CLAIM_SCHEMA,
                claim_id=record.claim_id,
                biomarker_gene=record.biomarker_gene,
                alteration_kind=kind,
                alteration_detail=record.alteration_detail,
                direction=direction,
                data_view=view,
                candidate_drugs=candidates,
                tissue_scope=tuple(record.tissue_scope),
                pmid=record.pmid,
                role=record.role,
                reviewed=reviewed,
                mapped=record.mapped,
                mapping_note=record.mapping_note,
                source=CLAIM_SOURCE_DATASET,
            )
        )
    claim_ids = tuple(claim.claim_id for claim in claims)
    if len(set(claim_ids)) != len(claim_ids):
        _claim_wrong("E-CLAIM-001", "/claims", "unique claim ids", claim_ids)
    if not claims:
        _claim_wrong("E-CLAIM-001", "/claims", "at least one pre-registered claim", 0)
    return tuple(claims)


_CLAIM_TABLE_KEYS: tuple[str, ...] = (
    "schema", "schema_version", "table_id", "design_authority", "frozen_at",
    "vocabularies", "policy", "counts", "claims",
)
_CLAIM_TABLE_POLICY_KEYS: tuple[str, ...] = (
    "citation_check_before_scoring", "literature_claims_are_not_training_labels",
    "no_drug_substitution", "post_hoc_additions_forbidden",
    "preregistered_before_fit", "tissue_confounder_mandatory",
    "unadjudicated_when_drug_absent",
)
_CLAIM_KEYS: tuple[str, ...] = (
    "claim_id", "biomarker", "alteration", "drug", "drug_class", "direction",
    "pmid", "supporting_pmids", "citation_checks", "prism_drug_names",
    "drug_selection", "cancer_context", "lineage_scope", "required_columns",
    "role", "status", "drug_absent_policy", "notes",
)


def validate_literature_claim_table(payload: Any) -> Mapping[str, Any]:
    """Validate a frozen M-1 ``literature_claim_table/v1`` document.

    The document must be pre-registered, must forbid post-hoc additions and drug
    substitution, must state that literature claims are never training labels,
    and must mark the absent-drug policy as ``UNADJUDICATED``.  Only the fields
    M-4 consumes are validated strictly; the complete M-1 tool validation stays
    authoritative upstream.
    """

    document = _mapping(payload, "/claim_table", _CLAIM_TABLE_KEYS)
    if document["schema"] != CLAIM_TABLE_SCHEMA:
        _claim_wrong("E-SCHEMA-001", "/claim_table/schema", CLAIM_TABLE_SCHEMA,
                     document["schema"])
    if document["schema_version"] != 1:
        _claim_wrong("E-SCHEMA-001", "/claim_table/schema_version", 1,
                     document["schema_version"])
    _text(document["table_id"], "/claim_table/table_id", pattern=_LABEL)
    _text(document["design_authority"], "/claim_table/design_authority")
    _text(document["frozen_at"], "/claim_table/frozen_at",
          pattern=_DATE)
    policy = _mapping(document["policy"], "/claim_table/policy", _CLAIM_TABLE_POLICY_KEYS)
    for key in _CLAIM_TABLE_POLICY_KEYS:
        if policy[key] is not True:
            _claim_wrong(
                "E-CLAIM-001", f"/claim_table/policy/{key}", "true", policy[key],
                remedy="A pre-registered claim table must freeze this policy.",
            )
    claims = _sequence(document["claims"], "/claim_table/claims", minimum=1)
    seen: set[str] = set()
    for index, raw in enumerate(claims):
        claim = _mapping(raw, f"/claim_table/claims[{index}]", _CLAIM_KEYS)
        claim_id = _text(claim["claim_id"], f"/claim_table/claims[{index}]/claim_id",
                         pattern=_CLAIM_ID)
        if claim_id in seen:
            _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]/claim_id",
                         "unique claim ids", claim_id)
        seen.add(claim_id)
        if claim["direction"] not in LITERATURE_DIRECTIONS:
            _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]/direction",
                         list(LITERATURE_DIRECTIONS), claim["direction"])
        if claim["role"] not in LITERATURE_ROLES:
            _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]/role",
                         list(LITERATURE_ROLES), claim["role"])
        if claim["status"] not in LITERATURE_REVIEW_STATUSES:
            _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]/status",
                         list(LITERATURE_REVIEW_STATUSES), claim["status"])
        _sequence(claim["supporting_pmids"],
                  f"/claim_table/claims[{index}]/supporting_pmids")
        _sequence(claim["citation_checks"],
                  f"/claim_table/claims[{index}]/citation_checks")
        _sequence(claim["required_columns"],
                  f"/claim_table/claims[{index}]/required_columns", minimum=1)
        _text(claim["cancer_context"],
              f"/claim_table/claims[{index}]/cancer_context")
        _text(claim["notes"], f"/claim_table/claims[{index}]/notes", nonempty=False)
        scope = _sequence(claim["lineage_scope"],
                          f"/claim_table/claims[{index}]/lineage_scope")
        for position, label in enumerate(scope):
            _text(label, f"/claim_table/claims[{index}]/lineage_scope[{position}]",
                  pattern=_LABEL)
        is_confounder = claim["role"] == "confounder"
        if is_confounder:
            if claim["direction"] != "confounded":
                _claim_wrong("E-CLAIM-001",
                             f"/claim_table/claims[{index}]/direction", "confounded",
                             claim["direction"])
            if claim["drug"] is not None or claim["drug_class"] is not None:
                _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]",
                             "a confounder claim without a drug", claim["drug"])
            if claim["drug_absent_policy"] is not None:
                _claim_wrong("E-CLAIM-001",
                             f"/claim_table/claims[{index}]/drug_absent_policy", None,
                             claim["drug_absent_policy"])
            if tuple(claim["prism_drug_names"]):
                _claim_wrong("E-CLAIM-001",
                             f"/claim_table/claims[{index}]/prism_drug_names", [],
                             claim["prism_drug_names"])
            continue
        if claim["direction"] == "confounded":
            _claim_wrong("E-CLAIM-001", f"/claim_table/claims[{index}]/direction",
                         "sensitive or resistant for a drug claim",
                         claim["direction"])
        _text(claim["biomarker"], f"/claim_table/claims[{index}]/biomarker",
              pattern=_GENE)
        _text(claim["alteration"], f"/claim_table/claims[{index}]/alteration",
              pattern=_LABEL)
        if claim["drug_absent_policy"] != "UNADJUDICATED":
            _claim_wrong("E-CLAIM-001",
                         f"/claim_table/claims[{index}]/drug_absent_policy",
                         "UNADJUDICATED", claim["drug_absent_policy"],
                         remedy="An absent drug is UNADJUDICATED; no substitution.")
        if claim["drug_selection"] != "first_available_listed_compound":
            _claim_wrong("E-CLAIM-001",
                         f"/claim_table/claims[{index}]/drug_selection",
                         "first_available_listed_compound", claim["drug_selection"])
        compounds = _sequence(claim["prism_drug_names"],
                              f"/claim_table/claims[{index}]/prism_drug_names",
                              minimum=1)
        for position, name in enumerate(compounds):
            _text(name, f"/claim_table/claims[{index}]/prism_drug_names[{position}]")
        if claim["pmid"] is not None:
            _text(claim["pmid"], f"/claim_table/claims[{index}]/pmid", pattern=_PMID)
        if claim["status"] == "verified" and claim["pmid"] is None:
            _claim_wrong(
                "E-CLAIM-001", f"/claim_table/claims[{index}]/pmid",
                "a verified PMID for a reviewed claim", None,
            )
    return document


def load_claim_table(path: str | Path) -> Mapping[str, Any]:
    """Read and validate an M-1 frozen claim-table document from ``path``."""

    claim_path = Path(path)
    if not claim_path.is_file():
        _claim_wrong("E-REF-001", "/claim_table/path", "an existing claim-table file",
                     str(claim_path))
    if claim_path.stat().st_size > MAX_CLAIM_TABLE_BYTES:
        _claim_wrong("E-SCHEMA-001", "/claim_table/path",
                     f"a file of at most {MAX_CLAIM_TABLE_BYTES} bytes",
                     claim_path.stat().st_size)
    try:
        payload = json.loads(claim_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _claim_wrong("E-SCHEMA-001", "/claim_table/path", "a UTF-8 JSON document",
                     f"{type(exc).__name__}: {exc}")
    return validate_literature_claim_table(payload)


def _map_alteration_kind(alteration: str, biomarker: str) -> tuple[str, str | None]:
    label = alteration.strip()
    if label == "amplification":
        return "amplification", "copy_number_gain"
    if label == "fusion":
        return "fusion", label
    if label == "activating_mutation":
        return "activating_mutation", label
    if label == "hotspot_mutation":
        return "hotspot_mutation", None
    registered = HOTSPOT_REGISTRY.get(biomarker, ())
    if label in registered:
        return "hotspot_mutation", label
    return "activating_mutation", label or None


#: Declared M-1 ``cancer_context`` labels and the lineages they name.  The M-1
#: table uses cancer-context vocabulary; M-2 datasets use tissue/lineage labels.
CONTEXT_LINEAGES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "melanoma": ("melanoma",),
        "non_small_cell_lung_cancer": ("NSCLC",),
        "lung_cancer": ("NSCLC",),
        "breast_cancer": ("TNBC", "ER+"),
        "colorectal_cancer": ("CRC",),
        "pancreatic_cancer": ("PDAC",),
        "ovarian_cancer": ("HGSOC",),
        "pan_cancer": ("*",),
        "pancancer": ("*",),
        "all": ("*",),
    }
)


def _resolve_scope(
    labels: Sequence[str],
    dataset: MultiOmicsDataset,
    *,
    cancer_context: str | None = None,
) -> tuple[str, ...]:
    """Resolve declared lineage/cancer-context labels to dataset tissue labels."""

    if not labels or tuple(labels) == ("*",):
        if cancer_context is None or cancer_context in {"pan_cancer", "pancancer", "all"}:
            return ("*",)
        labels = (cancer_context,)
    tissues = set(dataset.tissues)
    lineages = set(dataset.lineages)
    resolved: set[str] = set()
    for label in labels:
        if label == "*" or label in {"pan_cancer", "pancancer", "all"}:
            return ("*",)
        if label in tissues:
            resolved.add(label)
            continue
        if label in lineages:
            resolved.update(
                profile.tissue for profile in dataset.cell_lines
                if profile.lineage == label
            )
            continue
        alias = CONTEXT_LINEAGES.get(label)
        if alias == ("*",):
            return ("*",)
        if alias is not None:
            for lineage in alias:
                resolved.update(
                    profile.tissue for profile in dataset.cell_lines
                    if profile.lineage == lineage
                )
            continue
        _claim_wrong(
            "E-CLAIM-001", "/claim_table/lineage_scope",
            "a dataset tissue, lineage or declared cancer-context label", label,
            remedy="A claim scope can only name declared tissues, lineages or contexts.",
        )
    if not resolved:
        _claim_wrong("E-CLAIM-001", "/claim_table/lineage_scope",
                     "a resolvable tissue scope", tuple(labels))
    return tuple(sorted(resolved))


def claims_from_literature_table(
    claim_table: Mapping[str, Any],
    dataset: MultiOmicsDataset,
) -> tuple[PreregisteredClaim, ...]:
    """Map a validated M-1 frozen claim table onto the M-2 dataset vocabulary."""

    document = validate_literature_claim_table(claim_table)
    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset",
                     type(dataset).__name__)
    claims: list[PreregisteredClaim] = []
    for raw in document["claims"]:
        role = "confounder" if raw["role"] == "confounder" else str(raw["role"])
        if role == "negative_resistant":
            role = "negative_resistance"
        if role == "confounder":
            claims.append(
                PreregisteredClaim(
                    schema=CLAIM_SCHEMA,
                    claim_id=str(raw["claim_id"]),
                    biomarker_gene=None,
                    alteration_kind="lineage",
                    alteration_detail=None,
                    direction="non_specific",
                    data_view="tissue_baseline",
                    candidate_drugs=(),
                    tissue_scope=_resolve_scope(
                        tuple(raw["lineage_scope"]), dataset,
                        cancer_context=str(raw["cancer_context"]),
                    ),
                    pmid=None if raw["pmid"] is None else str(raw["pmid"]),
                    role="confounder",
                    reviewed=True,
                    mapped=True,
                    mapping_note=str(raw["notes"]),
                    source=CLAIM_SOURCE_LITERATURE,
                )
            )
            continue
        biomarker = str(raw["biomarker"])
        kind, detail = _map_alteration_kind(str(raw["alteration"]), biomarker)
        view = "cn" if kind == "amplification" else "mutation"
        claims.append(
            PreregisteredClaim(
                schema=CLAIM_SCHEMA,
                claim_id=str(raw["claim_id"]),
                biomarker_gene=biomarker,
                alteration_kind=kind,
                alteration_detail=detail,
                direction=str(raw["direction"]),
                data_view=view,
                candidate_drugs=tuple(str(name) for name in raw["prism_drug_names"]),
                tissue_scope=_resolve_scope(
                        tuple(raw["lineage_scope"]), dataset,
                        cancer_context=str(raw["cancer_context"]),
                    ),
                pmid=None if raw["pmid"] is None else str(raw["pmid"]),
                role=role,
                reviewed=raw["status"] == "verified",
                mapped=True,
                mapping_note=str(raw["notes"]),
                source=CLAIM_SOURCE_LITERATURE,
            )
        )
    claim_ids = tuple(claim.claim_id for claim in claims)
    if len(set(claim_ids)) != len(claim_ids):
        _claim_wrong("E-CLAIM-001", "/claims", "unique claim ids", claim_ids)
    return tuple(claims)


def claim_table_digest(claim_table: Mapping[str, Any]) -> str:
    """Return the canonical digest of a validated claim-table document."""

    return stable_digest(_plain(validate_literature_claim_table(claim_table)))


# ---------------------------------------------------------------------------
# Declared numeric budget and the M-3 predictor adapter interface


@dataclass(frozen=True)
class ValidationConfig(FrozenSpec):
    """Declared numerical budget of one Stage M-4 run.

    Adjudication thresholds and the negative-control policy are frozen module
    constants, not per-run options; only the numerical budget is configurable.
    """

    schema: str = CONFIG_SCHEMA
    seed: int = NEGATIVE_CONTROL_SEED
    n_bootstrap: int = 2000
    n_folds: int = DEFAULT_N_FOLDS
    n_top_genes: int = DEFAULT_N_TOP_GENES
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION
    ridge_lambda: float = RIDGE_LAMBDA
    n_components: int = DEFAULT_N_COMPONENTS
    negative_control_repetitions: int = NEGATIVE_CONTROL_REPETITIONS

    def __post_init__(self) -> None:
        if self.schema != CONFIG_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/config/schema", CONFIG_SCHEMA, self.schema)
        object.__setattr__(self, "seed", _int(self.seed, "/config/seed"))
        object.__setattr__(self, "n_bootstrap",
                           _int(self.n_bootstrap, "/config/n_bootstrap", minimum=100))
        object.__setattr__(self, "n_folds", _int(self.n_folds, "/config/n_folds", minimum=2))
        object.__setattr__(self, "n_top_genes",
                           _int(self.n_top_genes, "/config/n_top_genes", minimum=1))
        fraction = _finite(self.min_observed_fraction, "/config/min_observed_fraction")
        if not 0.0 < fraction <= 1.0:
            _claim_wrong("E-NUM-001", "/config/min_observed_fraction",
                         "a value in (0, 1]", fraction)
        object.__setattr__(self, "min_observed_fraction", fraction)
        ridge = _finite(self.ridge_lambda, "/config/ridge_lambda", positive=True)
        object.__setattr__(self, "ridge_lambda", ridge)
        object.__setattr__(self, "n_components",
                           _int(self.n_components, "/config/n_components", minimum=1))
        object.__setattr__(
            self, "negative_control_repetitions",
            _int(self.negative_control_repetitions,
                 "/config/negative_control_repetitions", minimum=1),
        )
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"config_digest": self.digest}


@runtime_checkable
class PartialDataPredictor(Protocol):
    """Adapter interface for the Stage M-3 cell-state predictor.

    The Stage M-4 partial-data recovery asks the predictor for one grouped fold
    and one declared view: fit on the fold's training cell lines and return the
    predicted response of every drug for the fold's held-out cell lines.  A
    Stage M-3 model (:mod:`cytoweave.stage_m_model`) is integrated by
    :class:`StageM3Predictor`; a custom adapter only has to declare
    ``predictor_id``, ``interface_version = PREDICTOR_INTERFACE_VERSION`` and
    implement :meth:`predict_fold`.  No held-out response value may reach the
    fit.
    """

    predictor_id: str
    interface_version: str

    def predict_fold(
        self,
        dataset: MultiOmicsDataset,
        plan: SplitPlan,
        fold_index: int,
        view_name: str,
    ) -> Mapping[str, Mapping[str, float]]:
        """Return ``drug -> held-out cell line -> predicted response``."""


@dataclass(frozen=True)
class RidgeViewPredictor(FrozenSpec):
    """Deterministic regularised-linear fallback predictor (train-fold only).

    Missing feature values are imputed with the training-fold column mean and
    every feature is standardised on the training fold only; the ridge penalty
    has no unpenalised intercept (the response is centred).  This is the declared
    fallback while Stage M-3 is unavailable and the reference adapter.
    """

    predictor_id: str = DEFAULT_FALLBACK_PREDICTOR_ID
    interface_version: str = PREDICTOR_INTERFACE_VERSION
    ridge_lambda: float = RIDGE_LAMBDA
    n_top_genes: int = DEFAULT_N_TOP_GENES
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION

    def __post_init__(self) -> None:
        _text(self.predictor_id, "/predictor/predictor_id")
        if self.interface_version != PREDICTOR_INTERFACE_VERSION:
            _claim_wrong(
                "E-REF-001", "/predictor/interface_version",
                PREDICTOR_INTERFACE_VERSION, self.interface_version,
                remedy="Only the declared M-4 predictor interface is admissible.",
            )
        object.__setattr__(self, "ridge_lambda",
                           _finite(self.ridge_lambda, "/predictor/ridge_lambda",
                                   positive=True))
        object.__setattr__(self, "n_top_genes",
                           _int(self.n_top_genes, "/predictor/n_top_genes", minimum=1))
        fraction = _finite(self.min_observed_fraction,
                           "/predictor/min_observed_fraction")
        if not 0.0 < fraction <= 1.0:
            _claim_wrong("E-NUM-001", "/predictor/min_observed_fraction",
                         "a value in (0, 1]", fraction)
        object.__setattr__(self, "min_observed_fraction", fraction)
        super().__post_init__()

    def _fit_predict(
        self,
        view: FeatureView,
        training_cell_lines: Sequence[str],
        training_response: Sequence[float],
        predict_cell_lines: Sequence[str],
    ) -> Mapping[str, float]:
        train = tuple(training_cell_lines)
        predict = tuple(predict_cell_lines)
        if not train:
            _claim_wrong("E-CLAIM-001", "/predictor/training_cell_lines",
                         "at least one training cell line", 0)
        if len(train) != len(tuple(training_response)):
            _claim_wrong("E-CLAIM-001", "/predictor/training_response",
                         "one response per training cell line",
                         {"training": len(train),
                          "response": len(tuple(training_response))})
        known = set(view.cell_lines)
        unknown = (set(train) | set(predict)) - known
        if unknown:
            _claim_wrong("E-CLAIM-001", "/predictor/cell_lines",
                         "cell lines of the view", sorted(unknown))
        line_index = {model_id: position for position, model_id in enumerate(view.cell_lines)}
        row_index = [line_index[model_id] for model_id in train]
        feature_matrix = np.asarray(view.values, dtype=np.float64)[row_index, :]
        response = np.asarray(tuple(training_response), dtype=np.float64)
        if not np.isfinite(response).all():
            _claim_wrong("E-CLAIM-001", "/predictor/training_response",
                         "finite observed training responses", "non-finite value")
        column_mean = np.nanmean(feature_matrix, axis=0)
        column_mean = np.where(np.isfinite(column_mean), column_mean, 0.0)
        feature_matrix = np.where(np.isnan(feature_matrix), column_mean, feature_matrix)
        scale = feature_matrix.std(axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        feature_mean = feature_matrix.mean(axis=0)
        design = (feature_matrix - feature_mean) / scale
        response_mean = float(response.mean())
        centred = response - response_mean
        penalty = float(self.ridge_lambda) * np.eye(design.shape[1])
        coefficients = np.linalg.solve(
            design.T @ design + penalty, design.T @ centred,
        )
        predict_rows = [line_index[model_id] for model_id in predict]
        held = np.asarray(view.values, dtype=np.float64)[predict_rows, :]
        held = np.where(np.isnan(held), column_mean, held)
        held = (held - feature_mean) / scale
        scores = held @ coefficients + response_mean
        return {
            model_id: float(score) for model_id, score in zip(predict, scores, strict=True)
        }

    def predict_fold(
        self,
        dataset: MultiOmicsDataset,
        plan: SplitPlan,
        fold_index: int,
        view_name: str,
    ) -> Mapping[str, Mapping[str, float]]:
        if not isinstance(dataset, MultiOmicsDataset):
            _claim_wrong("E-SCHEMA-001", "/predictor/dataset", "a MultiOmicsDataset",
                         type(dataset).__name__)
        if not isinstance(plan, SplitPlan):
            _claim_wrong("E-SCHEMA-001", "/predictor/plan", "a SplitPlan",
                         type(plan).__name__)
        fold = plan.fold(_int(fold_index, "/predictor/fold_index"))
        if view_name not in MODEL_VIEWS:
            _claim_wrong("E-CLAIM-001", "/predictor/view_name", list(MODEL_VIEWS),
                         view_name)
        views = build_views(
            dataset, fold.training_cell_lines,
            n_top_genes=self.n_top_genes,
            min_observed_fraction=self.min_observed_fraction,
            views=(view_name,),
        )
        view = views[view_name]
        response = {
            (record.cell_line, record.drug): record.response_value
            for record in dataset.drug_response
        }
        predictions: dict[str, dict[str, float]] = {}
        for drug in dataset.drugs:
            training_lines = sorted(
                model_id for model_id in fold.training_cell_lines
                if response.get((model_id, drug)) is not None
            )
            if len(training_lines) < 2:
                continue
            targets = tuple(float(response[(line, drug)]) for line in training_lines)
            predictions[drug] = dict(
                self._fit_predict(
                    view, training_lines, targets, fold.holdout_cell_lines,
                )
            )
        return predictions

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class StageM3Predictor(FrozenSpec):
    """Adapter of the Stage M-3 cell-state model to the M-4 predictor interface.

    The Stage M-3 pipeline (:mod:`cytoweave.stage_m_model`) fits one PCA +
    ridge cell-state model per fold and view on the training cell lines only and
    predicts the declared holdout lines.  This adapter forwards the M-4 grouped
    fold and view to :func:`cytoweave.stage_m_model.train_model` /
    :func:`cytoweave.stage_m_model.predict_holdout`; the M-3 model digest is
    reported alongside the predictions.  If the M-3 module is unavailable the
    declared :class:`RidgeViewPredictor` fallback is used instead.
    """

    predictor_id: str = DEFAULT_M3_PREDICTOR_ID
    interface_version: str = PREDICTOR_INTERFACE_VERSION
    seed: int = NEGATIVE_CONTROL_SEED
    n_components: int = DEFAULT_N_COMPONENTS
    ridge_alpha: float = RIDGE_LAMBDA
    n_top_genes: int = DEFAULT_N_TOP_GENES
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION

    def __post_init__(self) -> None:
        _text(self.predictor_id, "/predictor/predictor_id")
        if self.interface_version != PREDICTOR_INTERFACE_VERSION:
            _claim_wrong("E-REF-001", "/predictor/interface_version",
                         PREDICTOR_INTERFACE_VERSION, self.interface_version)
        object.__setattr__(self, "seed", _int(self.seed, "/predictor/seed"))
        object.__setattr__(self, "n_components",
                           _int(self.n_components, "/predictor/n_components",
                                minimum=1))
        object.__setattr__(self, "ridge_alpha",
                           _finite(self.ridge_alpha, "/predictor/ridge_alpha",
                                   positive=True))
        object.__setattr__(self, "n_top_genes",
                           _int(self.n_top_genes, "/predictor/n_top_genes", minimum=1))
        fraction = _finite(self.min_observed_fraction,
                           "/predictor/min_observed_fraction")
        if not 0.0 < fraction <= 1.0:
            _claim_wrong("E-NUM-001", "/predictor/min_observed_fraction",
                         "a value in (0, 1]", fraction)
        object.__setattr__(self, "min_observed_fraction", fraction)
        super().__post_init__()

    def predict_fold(
        self,
        dataset: MultiOmicsDataset,
        plan: SplitPlan,
        fold_index: int,
        view_name: str,
    ) -> Mapping[str, Mapping[str, float]]:
        try:
            from . import stage_m_model as model
        except ImportError:  # pragma: no cover - the fallback is used instead
            _claim_wrong(
                "E-REF-001", "/predictor/stage_m_model",
                "the Stage M-3 cell-state model module",
                "cytoweave.stage_m_model is unavailable",
                remedy="Use RidgeViewPredictor when Stage M-3 is absent.",
            )
        fitted = model.train_model(
            dataset, plan, fold_index=_int(fold_index, "/predictor/fold_index"),
            view=view_name, seed=self.seed, n_components=self.n_components,
            ridge_alpha=self.ridge_alpha, n_top_genes=self.n_top_genes,
            min_observed_fraction=self.min_observed_fraction,
        )
        holdout = model.predict_holdout(fitted, dataset)
        predictions: dict[str, dict[str, float]] = {}
        for record in holdout.rows:
            predictions.setdefault(record.drug, {})[record.cell_line] = float(
                record.predicted_response
            )
        return predictions

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


def _validate_predictor(predictor: Any) -> PartialDataPredictor:
    for attribute in ("predictor_id", "interface_version", "predict_fold"):
        if not hasattr(predictor, attribute):
            _claim_wrong(
                "E-CLAIM-001", "/predictor",
                "an object implementing the Stage M-4 partial-data predictor interface",
                {"missing": attribute, "type": type(predictor).__name__},
            )
    if predictor.interface_version != PREDICTOR_INTERFACE_VERSION:
        _claim_wrong(
            "E-REF-001", "/predictor/interface_version",
            PREDICTOR_INTERFACE_VERSION, predictor.interface_version,
        )
    _text(str(predictor.predictor_id), "/predictor/predictor_id")
    return predictor


def default_predictor(config: ValidationConfig) -> PartialDataPredictor:
    """Return the declared Stage M-3 adapter, or its deterministic fallback."""

    from importlib.util import find_spec

    if find_spec("cytoweave.stage_m_model") is None:  # pragma: no cover
        return RidgeViewPredictor(
            ridge_lambda=config.ridge_lambda,
            n_top_genes=config.n_top_genes,
            min_observed_fraction=config.min_observed_fraction,
        )
    return StageM3Predictor(
        seed=config.seed,
        n_components=config.n_components,
        ridge_alpha=config.ridge_lambda,
        n_top_genes=config.n_top_genes,
        min_observed_fraction=config.min_observed_fraction,
    )


# ---------------------------------------------------------------------------
# Frozen report components


def _interval_pair(lower: Any, upper: Any, path: str) -> tuple[float | None, float | None]:
    if lower is None and upper is None:
        return None, None
    if lower is None or upper is None:
        _claim_wrong("E-SCHEMA-001", path, "both interval bounds or both nulls",
                     {"lower": lower, "upper": upper})
    low = _finite(lower, path + "/lower")
    high = _finite(upper, path + "/upper")
    if high < low:
        _claim_wrong("E-NUM-001", path, "an ordered interval", (low, high))
    return low, high


def _count_table(value: Any, path: str) -> tuple[tuple[str, int], ...]:
    items: list[tuple[str, int]] = []
    for entry in _sequence(value, path):
        pair = _sequence(entry, path + "[]", minimum=2)
        if len(pair) != 2:
            _claim_wrong("E-SCHEMA-001", path + "[]", "a (label, count) pair", pair)
        items.append((_text(pair[0], path + "/label"), _int(pair[1], path + "/count")))
    if items != sorted(items):
        _claim_wrong("E-SCHEMA-001", path, "label-sorted count pairs", items)
    return tuple(items)


@dataclass(frozen=True)
class SampleCounts(FrozenSpec):
    """Sample and missingness accounting of one claim evaluation."""

    schema: str
    total_cell_lines: int
    altered_cell_lines: int
    reference_cell_lines: int
    altered_observed: int
    reference_observed: int
    altered_missing: int
    reference_missing: int
    annotation_missing: int
    drug_rows: int
    drug_observed: int
    drug_missing: int
    scope: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != SAMPLE_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/samples/schema", SAMPLE_SCHEMA, self.schema)
        for name in (
            "total_cell_lines", "altered_cell_lines", "reference_cell_lines",
            "altered_observed", "reference_observed", "altered_missing",
            "reference_missing", "annotation_missing", "drug_rows",
            "drug_observed", "drug_missing",
        ):
            object.__setattr__(self, name, _int(getattr(self, name), f"/samples/{name}"))
        if self.altered_observed + self.altered_missing != self.altered_cell_lines:
            _claim_wrong("E-SCHEMA-001", "/samples/altered",
                         "observed + missing == altered cell lines",
                         {"observed": self.altered_observed,
                          "missing": self.altered_missing,
                          "lines": self.altered_cell_lines})
        if self.reference_observed + self.reference_missing != self.reference_cell_lines:
            _claim_wrong("E-SCHEMA-001", "/samples/reference",
                         "observed + missing == reference cell lines",
                         {"observed": self.reference_observed,
                          "missing": self.reference_missing,
                          "lines": self.reference_cell_lines})
        if (
            self.altered_cell_lines + self.reference_cell_lines + self.annotation_missing
            != self.total_cell_lines
        ):
            _claim_wrong(
                "E-SCHEMA-001", "/samples/total_cell_lines",
                "altered + reference + annotation-missing == total cell lines",
                {"altered": self.altered_cell_lines,
                 "reference": self.reference_cell_lines,
                 "annotation_missing": self.annotation_missing,
                 "total": self.total_cell_lines},
            )
        if self.drug_observed + self.drug_missing != self.drug_rows:
            _claim_wrong("E-SCHEMA-001", "/samples/drug_rows",
                         "observed + missing == drug rows",
                         {"observed": self.drug_observed,
                          "missing": self.drug_missing, "rows": self.drug_rows})
        scope = tuple(self.scope)
        if not scope:
            _claim_wrong("E-SCHEMA-001", "/samples/scope", "a non-empty scope", ())
        object.__setattr__(self, "scope", scope)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class EffectEstimate(FrozenSpec):
    """Direction-adjusted effect and discriminative summary of one claim.

    ``signed_effect`` is the primary adjudication statistic: the mean response
    difference (altered minus reference) multiplied by the declared sensitivity
    sign and the claim's expected direction sign, so a positive value supports
    the claim.  ``auroc``/``auprc`` treat the expected binary class (sensitive or
    resistant) as positive; an AUROC above 0.5 supports the claim direction.
    """

    schema: str
    expected_direction: str
    response_unit: str
    response_direction: str
    n_altered_observed: int
    n_reference_observed: int
    binary_cut: float | None
    binary_positive_altered: int | None
    binary_positive_reference: int | None
    mean_difference: float
    mean_difference_lower: float
    mean_difference_upper: float
    standardized_difference: float | None
    standardized_difference_lower: float | None
    standardized_difference_upper: float | None
    odds_ratio: float | None
    odds_ratio_lower: float | None
    odds_ratio_upper: float | None
    auroc: float | None
    auroc_lower: float | None
    auroc_upper: float | None
    auprc: float | None
    auprc_baseline: float | None
    signed_effect: float
    signed_effect_lower: float
    signed_effect_upper: float
    direction: str
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != EFFECT_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/effect/schema", EFFECT_SCHEMA, self.schema)
        if self.expected_direction not in ("sensitive", "resistant"):
            _claim_wrong("E-CLAIM-001", "/effect/expected_direction",
                         ["sensitive", "resistant"], self.expected_direction)
        if self.response_direction not in RESPONSE_DIRECTIONS:
            _claim_wrong("E-UNIT-001", "/effect/response_direction",
                         sorted(RESPONSE_DIRECTIONS), self.response_direction)
        _text(self.response_unit, "/effect/response_unit")
        object.__setattr__(self, "n_altered_observed",
                           _int(self.n_altered_observed, "/effect/n_altered_observed"))
        object.__setattr__(self, "n_reference_observed",
                           _int(self.n_reference_observed,
                                "/effect/n_reference_observed"))
        for name in ("mean_difference", "mean_difference_lower", "mean_difference_upper",
                     "signed_effect", "signed_effect_lower", "signed_effect_upper"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"/effect/{name}"))
        for prefix in ("standardized_difference", "odds_ratio", "auroc"):
            value = getattr(self, prefix)
            setattr_value = _optional_finite(value, f"/effect/{prefix}")
            object.__setattr__(self, prefix, setattr_value)
            low, high = _interval_pair(
                getattr(self, prefix + "_lower"), getattr(self, prefix + "_upper"),
                f"/effect/{prefix}",
            )
            object.__setattr__(self, prefix + "_lower", low)
            object.__setattr__(self, prefix + "_upper", high)
        for name in ("binary_cut", "auprc", "auprc_baseline"):
            object.__setattr__(self, name, _optional_finite(getattr(self, name),
                                                           f"/effect/{name}"))
        for name in ("binary_positive_altered", "binary_positive_reference"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None
                               else _int(value, f"/effect/{name}"))
        if self.mean_difference_upper < self.mean_difference_lower:
            _claim_wrong("E-NUM-001", "/effect/mean_difference",
                         "an ordered interval", self.mean_difference)
        if not self.signed_effect_lower <= self.signed_effect_upper:
            _claim_wrong("E-NUM-001", "/effect/signed_effect",
                         "an ordered interval", self.signed_effect)
        if self.auroc is not None and not 0.0 <= self.auroc <= 1.0:
            _claim_wrong("E-NUM-001", "/effect/auroc", "a value in [0, 1]", self.auroc)
        for name in ("auprc", "auprc_baseline"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                _claim_wrong("E-NUM-001", f"/effect/{name}", "a value in [0, 1]", value)
        if self.direction not in ("supports", "contradicts", "indeterminate"):
            _claim_wrong("E-CLAIM-001", "/effect/direction",
                         ["supports", "contradicts", "indeterminate"], self.direction)
        object.__setattr__(self, "notes", tuple(str(item) for item in self.notes))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class TissueConfounding(FrozenSpec):
    """Explicit tissue/lineage confounding report of one claim (design §6)."""

    schema: str
    stratification_key: str
    scope: tuple[str, ...]
    scope_kind: str
    altered_tissue_counts: tuple[tuple[str, int], ...]
    reference_tissue_counts: tuple[tuple[str, int], ...]
    max_altered_tissue_share: float
    tissue_only_signed_effect: float | None
    tissue_only_signed_lower: float | None
    tissue_only_signed_upper: float | None
    tissue_only_ratio: float | None
    within_tissue_signed_effect: float | None
    strata_testable: int
    within_tissue_supportive: bool
    verdict: str
    confounded: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != CONFOUNDING_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/confounding/schema", CONFOUNDING_SCHEMA,
                         self.schema)
        if self.stratification_key != "tissue":
            _claim_wrong("E-CLAIM-001", "/confounding/stratification_key", "tissue",
                         self.stratification_key)
        scope = tuple(self.scope)
        if not scope:
            _claim_wrong("E-SCHEMA-001", "/confounding/scope", "a non-empty scope", ())
        object.__setattr__(self, "scope", scope)
        if self.scope_kind not in ("pan_cancer", "tissue_restricted"):
            _claim_wrong("E-CLAIM-001", "/confounding/scope_kind",
                         ["pan_cancer", "tissue_restricted"], self.scope_kind)
        object.__setattr__(
            self, "altered_tissue_counts",
            _count_table(self.altered_tissue_counts, "/confounding/altered_tissue_counts"),
        )
        object.__setattr__(
            self, "reference_tissue_counts",
            _count_table(self.reference_tissue_counts,
                         "/confounding/reference_tissue_counts"),
        )
        share = _finite(self.max_altered_tissue_share,
                        "/confounding/max_altered_tissue_share")
        if not 0.0 <= share <= 1.0:
            _claim_wrong("E-NUM-001", "/confounding/max_altered_tissue_share",
                         "a value in [0, 1]", share)
        object.__setattr__(self, "max_altered_tissue_share", share)
        for name in ("tissue_only_signed_effect", "tissue_only_ratio",
                     "within_tissue_signed_effect"):
            object.__setattr__(self, name, _optional_finite(getattr(self, name),
                                                           f"/confounding/{name}"))
        low, high = _interval_pair(self.tissue_only_signed_lower,
                                   self.tissue_only_signed_upper,
                                   "/confounding/tissue_only_signed")
        object.__setattr__(self, "tissue_only_signed_lower", low)
        object.__setattr__(self, "tissue_only_signed_upper", high)
        object.__setattr__(self, "strata_testable",
                           _int(self.strata_testable, "/confounding/strata_testable"))
        if not isinstance(self.within_tissue_supportive, bool):
            _claim_wrong("E-CLAIM-001", "/confounding/within_tissue_supportive",
                         "a boolean", self.within_tissue_supportive)
        if self.verdict not in (
            "not_explained", "explained", "collinear_within_tissue_supported",
            "not_estimable",
        ):
            _claim_wrong("E-CLAIM-001", "/confounding/verdict",
                         ["not_explained", "explained",
                          "collinear_within_tissue_supported", "not_estimable"],
                         self.verdict)
        if not isinstance(self.confounded, bool):
            _claim_wrong("E-CLAIM-001", "/confounding/confounded", "a boolean",
                         self.confounded)
        if self.confounded != (self.verdict == "explained"):
            _claim_wrong("E-CLAIM-001", "/confounding/confounded",
                         "True exactly when the tissue baseline explains the claim",
                         self.confounded)
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class TissueSignal(FrozenSpec):
    """One drug's tissue association (eta squared) of the confounder claim."""

    schema: str
    drug: str
    n_observed: int
    n_tissues: int
    eta_squared: float | None
    eta_squared_lower: float | None
    eta_squared_upper: float | None
    threshold: float
    signal_detected: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != TISSUE_SIGNAL_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/tissue_signal/schema", TISSUE_SIGNAL_SCHEMA,
                         self.schema)
        object.__setattr__(self, "drug", _text(self.drug, "/tissue_signal/drug"))
        object.__setattr__(self, "n_observed",
                           _int(self.n_observed, "/tissue_signal/n_observed"))
        object.__setattr__(self, "n_tissues",
                           _int(self.n_tissues, "/tissue_signal/n_tissues"))
        for name in ("eta_squared", "eta_squared_lower", "eta_squared_upper"):
            value = getattr(self, name)
            if value is not None:
                value = _finite(value, f"/tissue_signal/{name}")
                if not 0.0 <= value <= 1.0:
                    _claim_wrong("E-NUM-001", f"/tissue_signal/{name}",
                                 "a value in [0, 1]", value)
            object.__setattr__(self, name, value)
        _interval_pair(self.eta_squared_lower, self.eta_squared_upper,
                       "/tissue_signal/eta_squared")
        threshold = _finite(self.threshold, "/tissue_signal/threshold")
        if not 0.0 < threshold < 1.0:
            _claim_wrong("E-NUM-001", "/tissue_signal/threshold",
                         "a value in (0, 1)", threshold)
        object.__setattr__(self, "threshold", threshold)
        if not isinstance(self.signal_detected, bool):
            _claim_wrong("E-CLAIM-001", "/tissue_signal/signal_detected", "a boolean",
                         self.signal_detected)
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class ConfounderReport(FrozenSpec):
    """The pre-registered tissue/lineage -> response confounder claim result."""

    schema: str
    claim_id: str
    stratification_key: str
    threshold: float
    drug_signals: tuple[TissueSignal, ...]
    drugs_evaluated: int
    signals_detected: int
    status: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != CONFOUNDER_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/confounder/schema", CONFOUNDER_SCHEMA,
                         self.schema)
        object.__setattr__(self, "claim_id", _text(self.claim_id, "/confounder/claim_id"))
        if self.stratification_key != "tissue":
            _claim_wrong("E-CLAIM-001", "/confounder/stratification_key", "tissue",
                         self.stratification_key)
        object.__setattr__(self, "threshold",
                           _finite(self.threshold, "/confounder/threshold"))
        signals = tuple(self.drug_signals)
        if any(not isinstance(signal, TissueSignal) for signal in signals):
            _claim_wrong("E-SCHEMA-001", "/confounder/drug_signals",
                         "TissueSignal records", None)
        object.__setattr__(self, "drug_signals", signals)
        object.__setattr__(self, "drugs_evaluated",
                           _int(self.drugs_evaluated, "/confounder/drugs_evaluated"))
        object.__setattr__(self, "signals_detected",
                           _int(self.signals_detected, "/confounder/signals_detected"))
        if self.status not in ("SUPPORTED", "CONTRADICTED", "NOT_TESTABLE"):
            _claim_wrong("E-CLAIM-001", "/confounder/status",
                         ["SUPPORTED", "CONTRADICTED", "NOT_TESTABLE"], self.status)
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class ClaimResult(FrozenSpec):
    """One frozen claim's adjudication, effect, scope and confounding evidence."""

    schema: str
    claim: PreregisteredClaim
    resolved_drug: str | None
    drug_adjudication: str
    status: str
    reasons: tuple[str, ...]
    samples: SampleCounts
    effect: EffectEstimate | None
    scope_samples: SampleCounts
    scope_effect: EffectEstimate | None
    scope_testable: bool
    confounding: TissueConfounding | None
    confounder: ConfounderReport | None
    association_role: str = EVIDENCE_ROLE

    def __post_init__(self) -> None:
        if self.schema != CLAIM_RESULT_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/claim_result/schema", CLAIM_RESULT_SCHEMA,
                         self.schema)
        if not isinstance(self.claim, PreregisteredClaim):
            _claim_wrong("E-SCHEMA-001", "/claim_result/claim",
                         "a PreregisteredClaim", None)
        if self.resolved_drug is not None:
            _text(self.resolved_drug, "/claim_result/resolved_drug",
                  pattern=_DRUG_NAME)
        if self.drug_adjudication not in DRUG_ADJUDICATIONS:
            _claim_wrong("E-CLAIM-001", "/claim_result/drug_adjudication",
                         list(DRUG_ADJUDICATIONS), self.drug_adjudication)
        if self.status not in CLAIM_STATUSES:
            _claim_wrong("E-CLAIM-001", "/claim_result/status", list(CLAIM_STATUSES),
                         self.status)
        reasons = tuple(str(item) for item in self.reasons)
        if not reasons:
            _claim_wrong("E-CLAIM-001", "/claim_result/reasons",
                         "at least one adjudication reason", ())
        object.__setattr__(self, "reasons", reasons)
        if not isinstance(self.samples, SampleCounts):
            _claim_wrong("E-SCHEMA-001", "/claim_result/samples", "a SampleCounts",
                         None)
        if not isinstance(self.scope_samples, SampleCounts):
            _claim_wrong("E-SCHEMA-001", "/claim_result/scope_samples",
                         "a SampleCounts", None)
        if self.effect is not None and not isinstance(self.effect, EffectEstimate):
            _claim_wrong("E-SCHEMA-001", "/claim_result/effect", "an EffectEstimate",
                         None)
        if self.scope_effect is not None and not isinstance(self.scope_effect,
                                                            EffectEstimate):
            _claim_wrong("E-SCHEMA-001", "/claim_result/scope_effect",
                         "an EffectEstimate", None)
        if not isinstance(self.scope_testable, bool):
            _claim_wrong("E-CLAIM-001", "/claim_result/scope_testable", "a boolean",
                         self.scope_testable)
        if self.confounding is not None and not isinstance(self.confounding,
                                                           TissueConfounding):
            _claim_wrong("E-SCHEMA-001", "/claim_result/confounding",
                         "a TissueConfounding", None)
        if self.confounder is not None and not isinstance(self.confounder,
                                                          ConfounderReport):
            _claim_wrong("E-SCHEMA-001", "/claim_result/confounder",
                         "a ConfounderReport", None)
        if self.association_role != EVIDENCE_ROLE:
            _claim_wrong("E-CLAIM-001", "/claim_result/association_role", EVIDENCE_ROLE,
                         self.association_role)
        if self.claim.role == "confounder":
            if self.confounder is None or self.confounder.claim_id != self.claim.claim_id:
                _claim_wrong("E-CLAIM-001", "/claim_result/confounder",
                             "the confounder evaluation of this claim", None)
            if self.effect is not None or self.confounding is not None:
                _claim_wrong("E-CLAIM-001", "/claim_result",
                             "no directional effect for a lineage confounder claim",
                             None)
            if self.status != self.confounder.status:
                _claim_wrong("E-CLAIM-001", "/claim_result/status",
                             self.confounder.status, self.status)
        elif self.confounder is not None:
            _claim_wrong("E-CLAIM-001", "/claim_result/confounder",
                         "null for a drug claim", self.confounder.claim_id)
        if self.drug_adjudication == "UNADJUDICATED" and self.status != "UNADJUDICATED":
            _claim_wrong("E-CLAIM-001", "/claim_result/status",
                         "UNADJUDICATED when the drug/claim cannot be adjudicated",
                         self.status)
        if (
            self.claim.role != "confounder"
            and self.status in ("SUPPORTED", "CONTRADICTED")
            and self.effect is None
        ):
            _claim_wrong("E-CLAIM-001", "/claim_result/effect",
                         "a reported effect for a supported/contradicted claim", None)
        if self.confounding is not None and self.confounding.confounded:
            if self.status != "NOT_TESTABLE":
                _claim_wrong(
                    "E-CLAIM-001", "/claim_result/status",
                    "NOT_TESTABLE when the tissue baseline explains the claim",
                    self.status,
                    remedy="Design §6: a tissue-explained claim is downgraded, not scored.",
                )
        if self.scope_testable != (self.scope_effect is not None):
            _claim_wrong("E-CLAIM-001", "/claim_result/scope_testable",
                         "True exactly when a scope effect is reported",
                         self.scope_testable)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


# ---------------------------------------------------------------------------
# Statistical primitives (deterministic, grouped by cell line)


def _direction_factor(response_direction: str, expected_direction: str) -> float:
    """Multiplying the raw mean difference by this factor supports the claim.

    ``response_sign`` maps the declared relative-viability direction onto a
    "more sensitive is larger" scale; ``expected_sign`` maps the claim direction
    onto the same scale.
    """

    if response_direction not in RESPONSE_DIRECTIONS:
        _claim_wrong("E-UNIT-001", "/response_direction",
                     sorted(RESPONSE_DIRECTIONS), response_direction)
    if expected_direction not in ("sensitive", "resistant"):
        _claim_wrong("E-CLAIM-001", "/expected_direction",
                     ["sensitive", "resistant"], expected_direction)
    response_sign = -1.0 if response_direction == "lower_is_more_sensitive" else 1.0
    expected_sign = 1.0 if expected_direction == "sensitive" else -1.0
    return response_sign * expected_sign


def _sensitive_mask(
    values: np.ndarray, cut: float, response_direction: str,
) -> np.ndarray:
    if response_direction == "lower_is_more_sensitive":
        return values < cut
    return values > cut


def _expected_mask(
    values: np.ndarray, cut: float, response_direction: str, expected_direction: str,
) -> np.ndarray:
    sensitive = _sensitive_mask(values, cut, response_direction)
    return sensitive if expected_direction == "sensitive" else ~sensitive


def _percentile_ci(samples: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        _claim_wrong("E-NUM-001", "/bootstrap", "at least one finite resample", 0)
    tail = (1.0 - level) / 2.0 * 100.0
    lower, upper = np.percentile(finite, [tail, 100.0 - tail])
    return float(lower), float(upper)


def _bootstrap_means(
    av: np.ndarray, rv: np.ndarray, config: ValidationConfig, seed_parts: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the resampled (A, R, mean-difference) arrays of one bootstrap."""

    rng = _rng(config.seed, "bootstrap", *seed_parts)
    n_boot = int(config.n_bootstrap)
    index_a = rng.integers(0, av.size, size=(n_boot, av.size))
    index_r = rng.integers(0, rv.size, size=(n_boot, rv.size))
    resampled_a = av[index_a]
    resampled_r = rv[index_r]
    return resampled_a, resampled_r, resampled_a.mean(axis=1) - resampled_r.mean(axis=1)


def _point_mean_difference(av: np.ndarray, rv: np.ndarray) -> float:
    return float(av.mean() - rv.mean())


def _standardized_difference(av: np.ndarray, rv: np.ndarray) -> float | None:
    dof = av.size + rv.size - 2
    if dof <= 0:
        return None
    variance = (
        (av.size - 1) * av.var(ddof=1) + (rv.size - 1) * rv.var(ddof=1)
    ) / dof
    if not math.isfinite(variance) or variance <= 0.0:
        return None
    return float((av.mean() - rv.mean()) / math.sqrt(variance))


def _auroc_directional(av: np.ndarray, rv: np.ndarray) -> float | None:
    if av.size == 0 or rv.size == 0:
        return None
    greater = av[:, None] > rv[None, :]
    ties = av[:, None] == rv[None, :]
    return float((greater.sum() + 0.5 * ties.sum()) / (av.size * rv.size))


def _average_precision_directional(
    av: np.ndarray, rv: np.ndarray, cut: float, response_direction: str,
    expected_direction: str,
) -> tuple[float, float]:
    """Average precision of the alteration indicator for the expected class.

    The declared binary class is the drug-wide observed median split; the
    alteration indicator is the classifier score (altered lines rank first).
    """

    combined = np.concatenate([av, rv])
    expected = _expected_mask(combined, cut, response_direction, expected_direction)
    n_expected = int(expected.sum())
    n_total = int(expected.size)
    if n_expected == 0:
        return 0.0, 0.0
    altered_expected = int(_expected_mask(
        av, cut, response_direction, expected_direction,
    ).sum())
    n_altered = int(av.size)
    precision_altered = altered_expected / n_altered if n_altered else 0.0
    ap = precision_altered * (altered_expected / n_expected) + (
        n_expected / n_total
    ) * (1.0 - altered_expected / n_expected)
    return float(ap), float(n_expected / n_total)


def _odds_ratio_directional(
    av: np.ndarray, rv: np.ndarray, cut: float, response_direction: str,
    expected_direction: str,
) -> tuple[float | None, int | None, int | None]:
    a_expected = int(_expected_mask(
        av, cut, response_direction, expected_direction,
    ).sum())
    r_expected = int(_expected_mask(
        rv, cut, response_direction, expected_direction,
    ).sum())
    a_other = int(av.size - a_expected)
    r_other = int(rv.size - r_expected)
    if av.size == 0 or rv.size == 0:
        return None, None, None
    odds = ((a_expected + 0.5) * (r_other + 0.5)) / (
        (a_other + 0.5) * (r_expected + 0.5)
    )
    return float(odds), a_expected, r_expected


def _estimate_effect(
    av: np.ndarray,
    rv: np.ndarray,
    drug_values: np.ndarray,
    response_direction: str,
    expected_direction: str,
    config: ValidationConfig,
    seed_parts: tuple[str, ...],
) -> EffectEstimate:
    """Estimate the direction-adjusted effect, bootstrap interval and AUROC/PR."""

    if av.size < MIN_GROUP_SIZE or rv.size < MIN_GROUP_SIZE:
        _claim_wrong(
            "E-CLAIM-001", "/effect",
            f"at least {MIN_GROUP_SIZE} observed responses per group",
            {"altered": int(av.size), "reference": int(rv.size)},
        )
    factor = _direction_factor(response_direction, expected_direction)
    cut = float(np.quantile(drug_values, BINARY_SENSITIVITY_QUANTILE))
    mean_difference = _point_mean_difference(av, rv)
    standardized = _standardized_difference(av, rv)
    odds_ratio, binary_a, binary_r = _odds_ratio_directional(
        av, rv, cut, response_direction, expected_direction,
    )
    auprc, auprc_baseline = _average_precision_directional(
        av, rv, cut, response_direction, expected_direction,
    )
    auroc = _auroc_directional(av * factor, rv * factor)
    resampled_a, resampled_r, difference_b = _bootstrap_means(
        av, rv, config, seed_parts,
    )
    lower, upper = _percentile_ci(difference_b)
    signed_b = difference_b * factor
    signed_lower, signed_upper = _percentile_ci(signed_b)
    signed_effect = mean_difference * factor
    # Standardised bootstrap: pooled SD per resample; undefined when SD == 0.
    dof = av.size + rv.size - 2
    variance_b = (
        (av.size - 1) * resampled_a.var(axis=1, ddof=1)
        + (rv.size - 1) * resampled_r.var(axis=1, ddof=1)
    ) / dof
    standardized_b = np.full(difference_b.shape, np.nan, dtype=np.float64)
    defined = variance_b > 0.0
    standardized_b[defined] = (
        difference_b[defined] / np.sqrt(variance_b[defined])
    )
    finite_standardized = standardized_b[np.isfinite(standardized_b)]
    if finite_standardized.size and standardized is not None:
        std_lower, std_upper = _percentile_ci(standardized_b)
    else:
        std_lower = std_upper = None
    # Odds-ratio bootstrap with the declared Haldane correction.
    expected_a_b = _expected_mask(
        resampled_a, cut, response_direction, expected_direction,
    )
    expected_r_b = _expected_mask(
        resampled_r, cut, response_direction, expected_direction,
    )
    a_expected_b = expected_a_b.sum(axis=1)
    r_expected_b = expected_r_b.sum(axis=1)
    a_other_b = av.size - a_expected_b
    r_other_b = rv.size - r_expected_b
    odds_b = ((a_expected_b + 0.5) * (r_other_b + 0.5)) / (
        (a_other_b + 0.5) * (r_expected_b + 0.5)
    )
    odds_lower, odds_upper = _percentile_ci(odds_b)
    # Directional AUROC bootstrap.
    comparisons = (resampled_a[:, :, None] * factor) > (
        resampled_r[:, None, :] * factor
    )
    ties = (resampled_a[:, :, None] * factor) == (resampled_r[:, None, :] * factor)
    auroc_b = (comparisons.sum(axis=(1, 2)) + 0.5 * ties.sum(axis=(1, 2))) / (
        av.size * rv.size
    )
    auroc_lower, auroc_upper = _percentile_ci(auroc_b)
    if signed_lower > 0.0:
        direction = "supports"
    elif signed_upper < 0.0:
        direction = "contradicts"
    else:
        direction = "indeterminate"
    return EffectEstimate(
        schema=EFFECT_SCHEMA,
        expected_direction=expected_direction,
        response_unit=RESPONSE_UNIT,
        response_direction=response_direction,
        n_altered_observed=int(av.size),
        n_reference_observed=int(rv.size),
        binary_cut=_round_significant(cut),
        binary_positive_altered=binary_a,
        binary_positive_reference=binary_r,
        mean_difference=_round_significant(mean_difference),
        mean_difference_lower=_round_significant(lower),
        mean_difference_upper=_round_significant(upper),
        standardized_difference=(
            None if standardized is None else _round_significant(standardized)
        ),
        standardized_difference_lower=(
            None if std_lower is None else _round_significant(std_lower)
        ),
        standardized_difference_upper=(
            None if std_upper is None else _round_significant(std_upper)
        ),
        odds_ratio=(
            None if odds_ratio is None else _round_significant(odds_ratio)
        ),
        odds_ratio_lower=_round_significant(odds_lower),
        odds_ratio_upper=_round_significant(odds_upper),
        auroc=None if auroc is None else _round_significant(auroc),
        auroc_lower=_round_significant(auroc_lower),
        auroc_upper=_round_significant(auroc_upper),
        auprc=_round_significant(auprc),
        auprc_baseline=_round_significant(auprc_baseline),
        signed_effect=_round_significant(signed_effect),
        signed_effect_lower=_round_significant(signed_lower),
        signed_effect_upper=_round_significant(signed_upper),
        direction=direction,
        notes=(
            "binary_class = declared drug-wide observed median split",
            "odds_ratio = Haldane-corrected expected-class odds (altered/reference)",
            f"bootstrap = {int(config.n_bootstrap)} grouped cell-line resamples",
        ),
    )


def _signed_mean_interval(
    altered_values: np.ndarray,
    reference_values: np.ndarray,
    factor: float,
    config: ValidationConfig,
    seed_parts: tuple[str, ...],
) -> tuple[float, float, float]:
    _, _, difference_b = _bootstrap_means(
        altered_values, reference_values, config, seed_parts,
    )
    signed_b = difference_b * factor
    signed = _point_mean_difference(altered_values, reference_values) * factor
    lower, upper = _percentile_ci(signed_b)
    return _round_significant(signed), _round_significant(lower), _round_significant(
        upper
    )


# ---------------------------------------------------------------------------
# Alteration mapping, sample accounting and the tissue confounder


def _response_map(dataset: MultiOmicsDataset, drug: str) -> dict[str, float | None]:
    return {
        record.cell_line: record.response_value
        for record in dataset.drug_response
        if record.drug == drug
    }


def _observed_values(
    lines: Sequence[str], response: Mapping[str, float | None],
) -> tuple[np.ndarray, int]:
    observed = [
        float(response[line]) for line in lines
        if line in response and response[line] is not None
    ]
    missing = sum(
        1 for line in lines
        if line not in response or response[line] is None
    )
    return np.asarray(observed, dtype=np.float64), int(missing)


def _alteration_groups(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    *,
    gene_override: str | None = None,
) -> tuple[Mapping[str, Any] | None, str]:
    """Map a claim alteration to altered/reference cell lines (declared views)."""

    gene = claim.biomarker_gene if gene_override is None else gene_override
    ids = dataset.cell_line_ids
    if claim.alteration_kind == "lineage":
        return None, "lineage_claim_has_no_drug_contrast"
    if claim.data_view == "mutation":
        if gene is None or gene not in HOTSPOT_REGISTRY:
            return None, "alteration_annotation_unavailable"
        hotspots = dataset.hotspots_by_cell_line()
        altered = tuple(model_id for model_id in ids if gene in hotspots[model_id])
        reference = tuple(model_id for model_id in ids if gene not in hotspots[model_id])
        return {
            "altered": altered,
            "reference": reference,
            "annotation_missing": 0,
            "notes": (
                f"mutation view: {gene} pre-registered hotspot matrix",
                f"mutation_absence = {MUTATION_ABSENCE_SEMANTICS}",
            ),
        }, ""
    if claim.data_view == "cn":
        if gene is None or gene not in CN_FOCUS_GENES:
            return None, "alteration_annotation_unavailable"
        genes, matrix = dataset.cn_matrix()
        if gene not in genes:
            return None, "alteration_annotation_unavailable"
        column = matrix[:, genes.index(gene)]
        altered: list[str] = []
        reference: list[str] = []
        annotation_missing = 0
        for row, model_id in enumerate(ids):
            value = column[row]
            if not math.isfinite(float(value)):
                annotation_missing += 1
            elif float(value) >= CN_AMPLIFICATION_THRESHOLD:
                altered.append(model_id)
            else:
                reference.append(model_id)
        return {
            "altered": tuple(altered),
            "reference": tuple(reference),
            "annotation_missing": annotation_missing,
            "notes": (
                f"cn view: {gene} gene-level copy number",
                f"amplification threshold = {CN_AMPLIFICATION_THRESHOLD:g}",
            ),
        }, ""
    return None, "unsupported_alteration_view"


def _empty_samples(
    dataset: MultiOmicsDataset, scope: tuple[str, ...],
) -> SampleCounts:
    return SampleCounts(
        schema=SAMPLE_SCHEMA,
        total_cell_lines=len(dataset.cell_line_ids),
        altered_cell_lines=0,
        reference_cell_lines=0,
        altered_observed=0,
        reference_observed=0,
        altered_missing=0,
        reference_missing=0,
        annotation_missing=len(dataset.cell_line_ids),
        drug_rows=0,
        drug_observed=0,
        drug_missing=0,
        scope=scope,
    )


def _make_samples(
    dataset: MultiOmicsDataset,
    groups: Mapping[str, Any] | None,
    drug: str | None,
    response: Mapping[str, float | None] | None,
    scope: tuple[str, ...],
) -> SampleCounts:
    if groups is None or drug is None or response is None:
        return _empty_samples(dataset, scope)
    altered, _ = _observed_values(groups["altered"], response)
    reference, ref_missing = _observed_values(groups["reference"], response)
    altered_missing = len(groups["altered"]) - int(altered.size)
    drug_rows = sum(1 for record in dataset.drug_response if record.drug == drug)
    drug_observed = sum(
        1 for record in dataset.drug_response
        if record.drug == drug and record.response_value is not None
    )
    return SampleCounts(
        schema=SAMPLE_SCHEMA,
        total_cell_lines=(
            len(groups["altered"]) + len(groups["reference"])
            + int(groups["annotation_missing"])
        ),
        altered_cell_lines=len(groups["altered"]),
        reference_cell_lines=len(groups["reference"]),
        altered_observed=int(altered.size),
        reference_observed=int(reference.size),
        altered_missing=altered_missing,
        reference_missing=ref_missing,
        annotation_missing=int(groups["annotation_missing"]),
        drug_rows=drug_rows,
        drug_observed=drug_observed,
        drug_missing=drug_rows - drug_observed,
        scope=scope,
    )


def _sufficiency_reasons(av: np.ndarray, rv: np.ndarray) -> tuple[str, ...]:
    reasons: list[str] = []
    if av.size < MIN_GROUP_SIZE:
        reasons.append("insufficient_altered_samples")
    if rv.size < MIN_GROUP_SIZE:
        reasons.append("insufficient_reference_samples")
    if av.size + rv.size < MIN_OBSERVED_RESPONSES:
        reasons.append("insufficient_observed_responses")
    return tuple(reasons)


def _tissue_confounding(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    groups: Mapping[str, Any],
    altered_values: np.ndarray,
    reference_values: np.ndarray,
    raw_signed_effect: float,
    drug: str,
    response: Mapping[str, float | None],
    response_direction: str,
    expected_direction: str,
    config: ValidationConfig,
) -> TissueConfounding:
    """Report the tissue composition and the tissue-only baseline of a claim."""

    profiles = dataset.cell_line_map
    altered_tissue: dict[str, int] = {}
    for model_id in groups["altered"]:
        tissue = profiles[model_id].tissue
        altered_tissue[tissue] = altered_tissue.get(tissue, 0) + 1
    reference_tissue: dict[str, int] = {}
    for model_id in groups["reference"]:
        tissue = profiles[model_id].tissue
        reference_tissue[tissue] = reference_tissue.get(tissue, 0) + 1
    total_altered = sum(altered_tissue.values())
    max_share = (
        max(altered_tissue.values()) / total_altered if total_altered else 0.0
    )
    observed_by_tissue: dict[str, list[float]] = {}
    for model_id, value in response.items():
        if value is None:
            continue
        tissue = profiles[model_id].tissue
        observed_by_tissue.setdefault(tissue, []).append(float(value))
    all_values = np.asarray(
        [value for values in observed_by_tissue.values() for value in values],
        dtype=np.float64,
    )
    overall_mean = float(all_values.mean()) if all_values.size else 0.0
    tissue_sum = {tissue: float(np.sum(values))
                  for tissue, values in observed_by_tissue.items()}
    tissue_count = {tissue: len(values) for tissue, values in observed_by_tissue.items()}
    pseudo: dict[str, float] = {}
    for tissue, values in observed_by_tissue.items():
        for value in values:
            if tissue_count[tissue] > 1:
                pseudo_value = (tissue_sum[tissue] - value) / (tissue_count[tissue] - 1)
            else:
                pseudo_value = overall_mean
            pseudo.setdefault(tissue, [])
            pseudo[tissue].append(pseudo_value)
    pseudo_by_line: dict[str, float] = {}
    for model_id, value in response.items():
        if value is None:
            continue
        tissue = profiles[model_id].tissue
        # Leave-one-out pseudo values are grouped per tissue; assign in cell-line
        # order from the deterministic per-tissue list.
        pseudo_by_line[model_id] = pseudo[tissue].pop(0)
    factor = _direction_factor(response_direction, expected_direction)
    altered_pseudo = np.asarray(
        [pseudo_by_line[model_id] for model_id in groups["altered"]
         if model_id in pseudo_by_line], dtype=np.float64,
    )
    reference_pseudo = np.asarray(
        [pseudo_by_line[model_id] for model_id in groups["reference"]
         if model_id in pseudo_by_line], dtype=np.float64,
    )
    tissue_signed: float | None = None
    tissue_lower: float | None = None
    tissue_upper: float | None = None
    tissue_ratio: float | None = None
    if (
        altered_pseudo.size >= MIN_GROUP_SIZE
        and reference_pseudo.size >= MIN_GROUP_SIZE
    ):
        tissue_signed, tissue_lower, tissue_upper = _signed_mean_interval(
            altered_pseudo, reference_pseudo, factor, config,
            ("tissue_only", claim.claim_id, drug),
        )
    # Within-tissue (stratified) effect: only strata with both groups observed.
    within_weight = 0.0
    within_total = 0.0
    strata_testable = 0
    for tissue in sorted(set(altered_tissue) | set(reference_tissue)):
        altered_stratum = np.asarray(
            [float(response[model_id]) for model_id in groups["altered"]
             if profiles[model_id].tissue == tissue
             and model_id in response and response[model_id] is not None],
            dtype=np.float64,
        )
        reference_stratum = np.asarray(
            [float(response[model_id]) for model_id in groups["reference"]
             if profiles[model_id].tissue == tissue
             and model_id in response and response[model_id] is not None],
            dtype=np.float64,
        )
        if altered_stratum.size == 0 or reference_stratum.size == 0:
            continue
        strata_testable += 1
        weight = (altered_stratum.size * reference_stratum.size) / (
            altered_stratum.size + reference_stratum.size
        )
        within_weight += weight
        within_total += weight * factor * _point_mean_difference(
            altered_stratum, reference_stratum,
        )
    within_signed = within_total / within_weight if within_weight > 0.0 else None
    within_supportive = within_signed is not None and within_signed > 0.0
    reasons: list[str] = []
    if tissue_signed is None:
        verdict = "not_estimable"
        reasons.append("tissue_only_baseline_not_estimable")
    else:
        if raw_signed_effect != 0.0:
            tissue_ratio = _round_significant(tissue_signed / raw_signed_effect)
        if tissue_lower is not None and tissue_lower > 0.0:
            reasons.append("tissue_only_signed_effect_supports_claim")
        if tissue_ratio is not None and tissue_ratio >= TISSUE_EXPLANATION_RATIO:
            reasons.append("tissue_only_effect_explains_claim")
        if within_supportive:
            reasons.append("within_tissue_strata_support_claim")
        elif strata_testable:
            reasons.append("within_tissue_strata_do_not_support_claim")
        else:
            reasons.append("no_within_tissue_strata_testable")
        explained = (
            tissue_ratio is not None
            and tissue_ratio >= TISSUE_EXPLANATION_RATIO
            and (tissue_lower is not None and tissue_lower > 0.0)
            and not within_supportive
        )
        if explained:
            verdict = "explained"
        elif (
            tissue_ratio is not None
            and tissue_ratio >= TISSUE_EXPLANATION_RATIO
            and within_supportive
        ):
            verdict = "collinear_within_tissue_supported"
        else:
            verdict = "not_explained"
    if max_share >= 0.8:
        reasons.append("altered_group_tissue_enriched")
    return TissueConfounding(
        schema=CONFOUNDING_SCHEMA,
        stratification_key="tissue",
        scope=tuple(claim.tissue_scope),
        scope_kind="pan_cancer" if tuple(claim.tissue_scope) == ("*",)
        else "tissue_restricted",
        altered_tissue_counts=tuple(sorted(altered_tissue.items())),
        reference_tissue_counts=tuple(sorted(reference_tissue.items())),
        max_altered_tissue_share=_round_significant(max_share),
        tissue_only_signed_effect=tissue_signed,
        tissue_only_signed_lower=tissue_lower,
        tissue_only_signed_upper=tissue_upper,
        tissue_only_ratio=tissue_ratio,
        within_tissue_signed_effect=(
            None if within_signed is None else _round_significant(within_signed)
        ),
        strata_testable=strata_testable,
        within_tissue_supportive=within_supportive,
        verdict=verdict,
        confounded=verdict == "explained",
        reasons=tuple(reasons),
    )


def _eta_squared(values: np.ndarray, labels: np.ndarray) -> float | None:
    total = values.size
    if total < 2:
        return None
    grand = float(values.mean())
    total_ss = float(((values - grand) ** 2).sum())
    if total_ss <= 0.0:
        return None
    between = 0.0
    for label in np.unique(labels):
        group = values[labels == label]
        between += group.size * (float(group.mean()) - grand) ** 2
    return float(between / total_ss)


def _evaluate_tissue_signal(
    dataset: MultiOmicsDataset,
    drug: str,
    config: ValidationConfig,
) -> TissueSignal:
    profiles = dataset.cell_line_map
    by_tissue: dict[str, list[float]] = {}
    for record in dataset.drug_response:
        if record.drug != drug or record.response_value is None:
            continue
        by_tissue.setdefault(profiles[record.cell_line].tissue, []).append(
            float(record.response_value)
        )
    n_observed = sum(len(values) for values in by_tissue.values())
    n_tissues = len(by_tissue)
    reasons: list[str] = []
    eta: float | None = None
    eta_lower: float | None = None
    eta_upper: float | None = None
    if n_observed < MIN_OBSERVED_RESPONSES or n_tissues < 2:
        reasons.append("insufficient_tissue_response_groups")
    else:
        values = np.asarray(
            [value for group in by_tissue.values() for value in group],
            dtype=np.float64,
        )
        labels = np.asarray(
            [tissue for tissue, group in by_tissue.items() for _ in group],
            dtype=object,
        )
        eta = _eta_squared(values, labels)
        if eta is None:
            reasons.append("constant_response_no_tissue_variance")
        else:
            rng = _rng(config.seed, "eta2", drug)
            boot: list[float] = []
            groups = [(tissue, np.asarray(group, dtype=np.float64))
                      for tissue, group in sorted(by_tissue.items())]
            for _ in range(int(config.n_bootstrap)):
                resampled_values: list[np.ndarray] = []
                resampled_labels: list[np.ndarray] = []
                for tissue, group in groups:
                    draw = group[rng.integers(0, group.size, size=group.size)]
                    resampled_values.append(draw)
                    resampled_labels.append(np.full(draw.size, tissue, dtype=object))
                statistic = _eta_squared(
                    np.concatenate(resampled_values),
                    np.concatenate(resampled_labels),
                )
                if statistic is not None:
                    boot.append(statistic)
            if boot:
                eta_lower, eta_upper = _percentile_ci(np.asarray(boot))
            else:  # pragma: no cover - constant resamples cannot occur here
                reasons.append("eta_squared_bootstrap_unavailable")
    signal_detected = (
        eta_lower is not None and eta_lower >= CONFOUNDER_ETA2_THRESHOLD
    )
    if signal_detected:
        reasons.append("tissue_signal_detected")
    return TissueSignal(
        schema=TISSUE_SIGNAL_SCHEMA,
        drug=drug,
        n_observed=n_observed,
        n_tissues=n_tissues,
        eta_squared=None if eta is None else _round_significant(eta),
        eta_squared_lower=eta_lower,
        eta_squared_upper=eta_upper,
        threshold=CONFOUNDER_ETA2_THRESHOLD,
        signal_detected=signal_detected,
        reasons=tuple(reasons),
    )


def _evaluate_confounder_claim(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    config: ValidationConfig,
) -> ConfounderReport:
    signals = tuple(
        _evaluate_tissue_signal(dataset, drug, config) for drug in dataset.drugs
    )
    evaluated = sum(
        1 for signal in signals
        if signal.eta_squared is not None
    )
    detected = sum(1 for signal in signals if signal.signal_detected)
    reasons: list[str] = []
    if detected:
        status = "SUPPORTED"
        reasons.append("tissue_baseline_carries_response_signal")
    elif evaluated < 2:
        status = "NOT_TESTABLE"
        reasons.append("insufficient_drugs_for_tissue_confounder")
    else:
        no_signal = all(
            signal.eta_squared is None
            or signal.eta_squared_upper is None
            or signal.eta_squared_upper < CONFOUNDER_ETA2_THRESHOLD
            for signal in signals
        )
        status = "CONTRADICTED" if no_signal else "NOT_TESTABLE"
        reasons.append(
            "tissue_baseline_does_not_explain_any_drug_response" if no_signal
            else "tissue_signal_indeterminate"
        )
    return ConfounderReport(
        schema=CONFOUNDER_SCHEMA,
        claim_id=claim.claim_id,
        stratification_key="tissue",
        threshold=CONFOUNDER_ETA2_THRESHOLD,
        drug_signals=signals,
        drugs_evaluated=evaluated,
        signals_detected=detected,
        status=status,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Partial-data recovery: per-view held-out response prediction


MODEL_VIEWS: tuple[str, ...] = ("rna", "mutation", "cn", "combined")
BASELINE_VIEWS: tuple[str, ...] = ("global_mean_baseline", "tissue_only_baseline")
PREDICTION_VIEWS: tuple[str, ...] = MODEL_VIEWS + BASELINE_VIEWS
TRAINING_LABEL_SOURCE = "prism_relative_viability"


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    position = 0
    while position < values.size:
        end = position
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[position]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        ranks[order[position:end + 1]] = average
        position = end + 1
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or x.size != y.size:
        return None
    ranked_x = _average_ranks(x)
    ranked_y = _average_ranks(y)
    if ranked_x.std() == 0.0 or ranked_y.std() == 0.0:
        return None
    return float(np.corrcoef(ranked_x, ranked_y)[0, 1])


@dataclass(frozen=True)
class ViewSkill(FrozenSpec):
    """Held-out predictive skill of one view or baseline view."""

    schema: str
    view: str
    role: str
    predictor_id: str
    n_predictions: int
    n_scored: int
    rmse: float | None
    mae: float | None
    mean_spearman: float | None
    rmse_improvement_over_global_baseline: float | None
    beats_global_baseline: bool

    def __post_init__(self) -> None:
        if self.schema != SKILL_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/skill/schema", SKILL_SCHEMA, self.schema)
        object.__setattr__(self, "view", _text(self.view, "/skill/view"))
        if self.role not in ("model_view", "baseline"):
            _claim_wrong("E-CLAIM-001", "/skill/role", ["model_view", "baseline"],
                         self.role)
        object.__setattr__(self, "predictor_id",
                           _text(self.predictor_id, "/skill/predictor_id"))
        object.__setattr__(self, "n_predictions",
                           _int(self.n_predictions, "/skill/n_predictions"))
        object.__setattr__(self, "n_scored",
                           _int(self.n_scored, "/skill/n_scored"))
        for name in ("rmse", "mae", "mean_spearman",
                     "rmse_improvement_over_global_baseline"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None
                               else _finite(value, f"/skill/{name}"))
        if self.mean_spearman is not None and not -1.0 <= self.mean_spearman <= 1.0:
            _claim_wrong("E-NUM-001", "/skill/mean_spearman", "a value in [-1, 1]",
                         self.mean_spearman)
        if not isinstance(self.beats_global_baseline, bool):
            _claim_wrong("E-CLAIM-001", "/skill/beats_global_baseline", "a boolean",
                         self.beats_global_baseline)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class PartialDataFit(FrozenSpec):
    """Held-out predictions of every declared view for one dataset."""

    schema: str
    dataset_digest: str
    split_digest: str
    n_folds: int
    predictor_id: str
    predictor_interface_version: str
    predictor_parameters: Mapping[str, Any]
    model_views: tuple[str, ...]
    baseline_views: tuple[str, ...]
    predictions: Mapping[str, Mapping[str, Mapping[str, float]]]
    skill: tuple[ViewSkill, ...]
    folds: tuple[Mapping[str, Any], ...]
    training_label_source: str
    uses_heldout_predictions: bool

    def __post_init__(self) -> None:
        if self.schema != FIT_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/fit/schema", FIT_SCHEMA, self.schema)
        for name in ("dataset_digest", "split_digest"):
            object.__setattr__(self, name, _sha256(getattr(self, name), f"/fit/{name}"))
        object.__setattr__(self, "n_folds",
                           _int(self.n_folds, "/fit/n_folds", minimum=2))
        object.__setattr__(self, "predictor_id",
                           _text(self.predictor_id, "/fit/predictor_id"))
        if self.predictor_interface_version != PREDICTOR_INTERFACE_VERSION:
            _claim_wrong("E-REF-001", "/fit/predictor_interface_version",
                         PREDICTOR_INTERFACE_VERSION,
                         self.predictor_interface_version)
        object.__setattr__(self, "predictor_parameters",
                           freeze_value(dict(self.predictor_parameters)))
        model_views = tuple(self.model_views)
        baseline_views = tuple(self.baseline_views)
        object.__setattr__(self, "model_views", model_views)
        object.__setattr__(self, "baseline_views", baseline_views)
        predictions = {
            str(view): {
                str(drug): {
                    str(model_id): _round_significant(float(value))
                    for model_id, value in dict(per_line).items()
                }
                for drug, per_line in dict(per_drug).items()
            }
            for view, per_drug in dict(self.predictions).items()
        }
        expected_views = tuple(model_views) + tuple(baseline_views)
        if tuple(predictions) != expected_views:
            _claim_wrong("E-SCHEMA-001", "/fit/predictions",
                         f"one prediction table per view {list(expected_views)}",
                         list(predictions))
        object.__setattr__(self, "predictions", freeze_value(predictions))
        skill = tuple(self.skill)
        if tuple(item.view for item in skill) != expected_views:
            _claim_wrong("E-SCHEMA-001", "/fit/skill",
                         "one skill record per view", [item.view for item in skill])
        object.__setattr__(self, "skill", skill)
        object.__setattr__(self, "folds", tuple(freeze_value(list(self.folds))))
        if self.training_label_source != TRAINING_LABEL_SOURCE:
            _claim_wrong("E-CLAIM-001", "/fit/training_label_source",
                         TRAINING_LABEL_SOURCE, self.training_label_source)
        if not isinstance(self.uses_heldout_predictions, bool) or not (
            self.uses_heldout_predictions
        ):
            _claim_wrong("E-CLAIM-001", "/fit/uses_heldout_predictions",
                         "True: every prediction is a model held-out prediction", False)
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def prediction(self, view: str, drug: str, model_id: str) -> float | None:
        return self.predictions.get(view, {}).get(drug, {}).get(model_id)

    def skill_for(self, view: str) -> ViewSkill:
        for record in self.skill:
            if record.view == view:
                return record
        _claim_wrong("E-REF-001", "/fit/skill", "a declared view", view)

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"fit_digest": self.digest}


def _prediction_pairs(
    predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    view: str,
    drug: str,
    dataset: MultiOmicsDataset,
) -> tuple[np.ndarray, np.ndarray]:
    response = _response_map(dataset, drug)
    predicted: list[float] = []
    observed: list[float] = []
    for model_id in dataset.cell_line_ids:
        value = predictions.get(view, {}).get(drug, {}).get(model_id)
        if value is None:
            continue
        target = response.get(model_id)
        if target is None:
            continue
        predicted.append(float(value))
        observed.append(float(target))
    return np.asarray(predicted, dtype=np.float64), np.asarray(
        observed, dtype=np.float64,
    )


def _view_skill(
    predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    predictor_id: str,
    view: str,
    role: str,
    dataset: MultiOmicsDataset,
    global_rmse: float | None,
) -> ViewSkill:
    residuals: list[float] = []
    absolute: list[float] = []
    correlations: list[float] = []
    n_predictions = 0
    for drug in dataset.drugs:
        predicted, observed = _prediction_pairs(predictions, view, drug, dataset)
        n_predictions += int(predicted.size)
        if predicted.size == 0:
            continue
        residuals.extend((predicted - observed).tolist())
        absolute.extend(np.abs(predicted - observed).tolist())
        correlation = _spearman(predicted, observed)
        if correlation is not None:
            correlations.append(correlation)
    rmse = (
        float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None
    )
    mae = float(np.mean(absolute)) if absolute else None
    mean_spearman = float(np.mean(correlations)) if correlations else None
    improvement = None
    if rmse is not None and global_rmse is not None and global_rmse > 0.0:
        improvement = (global_rmse - rmse) / global_rmse
    beats = improvement is not None and improvement > 0.0
    return ViewSkill(
        schema=SKILL_SCHEMA,
        view=view,
        role=role,
        predictor_id=predictor_id,
        n_predictions=n_predictions,
        n_scored=len(residuals),
        rmse=None if rmse is None else _round_significant(rmse),
        mae=None if mae is None else _round_significant(mae),
        mean_spearman=(
            None if mean_spearman is None else _round_significant(mean_spearman)
        ),
        rmse_improvement_over_global_baseline=(
            None if improvement is None else _round_significant(improvement)
        ),
        beats_global_baseline=beats,
    )


def fit_partial_data(
    dataset: MultiOmicsDataset,
    *,
    config: ValidationConfig | None = None,
    predictor: PartialDataPredictor | None = None,
) -> PartialDataFit:
    """Fit per-view response models on the training folds and predict holdouts.

    The K-fold plan is grouped by cell line (all drugs of one line stay on one
    side) and each fold's feature selection, imputation and standardisation are
    fitted on that fold's training cell lines only through the M-2 view builder or
    the Stage M-3 adapters.  Every prediction returned here is a held-out
    prediction; no response value of the predicted cell line reaches the model.
    """

    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset",
                     type(dataset).__name__)
    active_config = ValidationConfig() if config is None else config
    if not isinstance(active_config, ValidationConfig):
        _claim_wrong("E-SCHEMA-001", "/config", "a ValidationConfig",
                     type(active_config).__name__)
    active_predictor = (
        default_predictor(active_config)
        if predictor is None else _validate_predictor(predictor)
    )
    split = group_splits(
        dataset, scheme="kfold", n_folds=active_config.n_folds,
        seed=active_config.seed, stratify_tissue=True,
    )
    response_by_drug = {
        drug: _response_map(dataset, drug) for drug in dataset.drugs
    }
    predictions: dict[str, dict[str, dict[str, float]]] = {
        view: {drug: {} for drug in dataset.drugs} for view in PREDICTION_VIEWS
    }
    folds: list[dict[str, Any]] = []
    profiles = dataset.cell_line_map
    known_lines = set(dataset.cell_line_ids)
    for fold in split.folds:
        holdout = set(fold.holdout_cell_lines)
        view_fits: list[dict[str, Any]] = []
        for view_name in MODEL_VIEWS:
            try:
                view_predictions = active_predictor.predict_fold(
                    dataset, split, fold.index, view_name,
                )
            except ContractError as exc:
                view_fits.append(
                    {
                        "view": view_name,
                        "status": "SKIPPED",
                        "reason": f"{type(exc).__name__}: {exc}"[:240],
                    }
                )
                continue
            cells = 0
            for drug, per_line in dict(view_predictions).items():
                if drug not in predictions[view_name]:
                    continue
                for model_id, value in dict(per_line).items():
                    if model_id in holdout and model_id in known_lines:
                        predictions[view_name][drug][model_id] = float(value)
                        cells += 1
            view_fits.append(
                {"view": view_name, "status": "PREDICTED", "cells": cells}
            )
        baseline_counts: dict[str, int] = {}
        for drug in dataset.drugs:
            response = response_by_drug[drug]
            training_values = [
                float(response[line]) for line in fold.training_cell_lines
                if response.get(line) is not None
            ]
            if not training_values:
                continue
            global_mean = float(np.mean(np.asarray(training_values, dtype=np.float64)))
            tissue_values: dict[str, list[float]] = {}
            for line in fold.training_cell_lines:
                value = response.get(line)
                if value is None:
                    continue
                tissue_values.setdefault(profiles[line].tissue, []).append(float(value))
            tissue_means = {
                tissue: float(np.mean(np.asarray(values, dtype=np.float64)))
                for tissue, values in tissue_values.items()
            }
            for model_id in fold.holdout_cell_lines:
                predictions["global_mean_baseline"][drug][model_id] = global_mean
                predictions["tissue_only_baseline"][drug][model_id] = tissue_means.get(
                    profiles[model_id].tissue, global_mean,
                )
                baseline_counts[drug] = baseline_counts.get(drug, 0) + 1
        folds.append(
            {
                "fold_index": fold.index,
                "training_cell_lines": len(fold.training_cell_lines),
                "holdout_cell_lines": list(fold.holdout_cell_lines),
                "view_fits": view_fits,
                "baseline_holdout_counts": baseline_counts,
            }
        )
    predictor_id = str(active_predictor.predictor_id)
    global_skill = _view_skill(
        predictions, predictor_id, "global_mean_baseline", "baseline", dataset, None,
    )
    skill: list[ViewSkill] = []
    for view_name in PREDICTION_VIEWS:
        role = "baseline" if view_name in BASELINE_VIEWS else "model_view"
        skill.append(
            _view_skill(
                predictions, predictor_id, view_name, role, dataset,
                global_skill.rmse,
            )
        )
    parameters = {
        key: value for key, value in _plain(active_predictor).items()
        if key not in {"predictor_id", "interface_version"}
    }
    return PartialDataFit(
        schema=FIT_SCHEMA,
        dataset_digest=dataset.content_digest,
        split_digest=split.digest,
        n_folds=active_config.n_folds,
        predictor_id=predictor_id,
        predictor_interface_version=str(active_predictor.interface_version),
        predictor_parameters=parameters,
        model_views=tuple(MODEL_VIEWS),
        baseline_views=tuple(BASELINE_VIEWS),
        predictions=predictions,
        skill=tuple(skill),
        folds=tuple(folds),
        training_label_source=TRAINING_LABEL_SOURCE,
        uses_heldout_predictions=True,
    )


@dataclass(frozen=True)
class RecoveryResult(FrozenSpec):
    """One claim/view partial-data recovery outcome (reported separately)."""

    schema: str
    claim_id: str
    view: str
    drug: str
    raw_status: str
    status: str
    reasons: tuple[str, ...]
    n_altered_predicted: int
    n_reference_predicted: int
    signed_effect: float | None
    signed_effect_lower: float | None
    signed_effect_upper: float | None
    auroc: float | None
    auroc_lower: float | None
    auroc_upper: float | None
    ranking_recovered: bool
    drug_rmse: float | None
    drug_global_baseline_rmse: float | None
    skill_beats_global_baseline: bool

    def __post_init__(self) -> None:
        if self.schema != RECOVERY_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/recovery/schema", RECOVERY_SCHEMA,
                         self.schema)
        object.__setattr__(self, "claim_id",
                           _text(self.claim_id, "/recovery/claim_id"))
        object.__setattr__(self, "view", _text(self.view, "/recovery/view"))
        object.__setattr__(self, "drug",
                           _text(self.drug, "/recovery/drug", pattern=_DRUG_NAME))
        if self.raw_status not in CLAIM_STATUSES:
            _claim_wrong("E-CLAIM-001", "/recovery/raw_status", list(CLAIM_STATUSES),
                         self.raw_status)
        if self.status not in RECOVERY_STATUSES:
            _claim_wrong("E-CLAIM-001", "/recovery/status", list(RECOVERY_STATUSES),
                         self.status)
        reasons = tuple(str(item) for item in self.reasons)
        if not reasons:
            _claim_wrong("E-CLAIM-001", "/recovery/reasons",
                         "at least one recovery reason", ())
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "n_altered_predicted",
                           _int(self.n_altered_predicted,
                                "/recovery/n_altered_predicted"))
        object.__setattr__(self, "n_reference_predicted",
                           _int(self.n_reference_predicted,
                                "/recovery/n_reference_predicted"))
        interval = _interval_pair(self.signed_effect_lower, self.signed_effect_upper,
                                  "/recovery/signed_effect")
        object.__setattr__(self, "signed_effect_lower", interval[0])
        object.__setattr__(self, "signed_effect_upper", interval[1])
        object.__setattr__(self, "signed_effect",
                           _optional_finite(self.signed_effect,
                                            "/recovery/signed_effect"))
        if self.signed_effect is None and self.signed_effect_lower is not None:
            _claim_wrong("E-SCHEMA-001", "/recovery/signed_effect",
                         "a point estimate with its interval", None)
        auroc_interval = _interval_pair(self.auroc_lower, self.auroc_upper,
                                        "/recovery/auroc")
        object.__setattr__(self, "auroc_lower", auroc_interval[0])
        object.__setattr__(self, "auroc_upper", auroc_interval[1])
        object.__setattr__(self, "auroc", _optional_finite(self.auroc,
                                                           "/recovery/auroc"))
        for name in ("auroc", "auroc_lower", "auroc_upper"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                _claim_wrong("E-NUM-001", f"/recovery/{name}", "a value in [0, 1]",
                             value)
        for name in ("ranking_recovered", "skill_beats_global_baseline"):
            if not isinstance(getattr(self, name), bool):
                _claim_wrong("E-CLAIM-001", f"/recovery/{name}", "a boolean",
                             getattr(self, name))
        object.__setattr__(self, "drug_rmse",
                           _optional_finite(self.drug_rmse, "/recovery/drug_rmse"))
        object.__setattr__(
            self, "drug_global_baseline_rmse",
            _optional_finite(self.drug_global_baseline_rmse,
                             "/recovery/drug_global_baseline_rmse"),
        )
        if self.skill_beats_global_baseline and (
            self.drug_rmse is None or self.drug_global_baseline_rmse is None
        ):
            _claim_wrong("E-CLAIM-001", "/recovery/skill_beats_global_baseline",
                         "False without both drug-level errors", True)
        if self.status == "RECOVERED_FROM_PARTIAL_DATA":
            if self.signed_effect_lower is None or self.signed_effect_lower <= 0.0:
                _claim_wrong("E-CLAIM-001", "/recovery/signed_effect",
                             "a direction-supporting interval", self.signed_effect_lower)
            if not self.skill_beats_global_baseline:
                _claim_wrong("E-CLAIM-001", "/recovery/skill_beats_global_baseline",
                             "True when recovery is credited", False)
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class PartialRecoveryReport(FrozenSpec):
    """The separately-reported partial-data recovery evidence (design §5)."""

    schema: str
    label: str
    dataset_digest: str
    split_digest: str
    n_folds: int
    predictor_id: str
    predictor_interface_version: str
    model_views: tuple[str, ...]
    baseline_views: tuple[str, ...]
    skills: tuple[ViewSkill, ...]
    results: tuple[RecoveryResult, ...]
    separate_from_raw_association: bool
    uses_heldout_predictions: bool
    training_label_source: str
    notes: tuple[str, ...]
    fit_digest: str

    def __post_init__(self) -> None:
        if self.schema != PARTIAL_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/partial/schema", PARTIAL_SCHEMA, self.schema)
        if self.label != PARTIAL_EVIDENCE_LABEL:
            _claim_wrong("E-CLAIM-001", "/partial/label", PARTIAL_EVIDENCE_LABEL,
                         self.label)
        for name in ("dataset_digest", "split_digest", "fit_digest"):
            object.__setattr__(self, name, _sha256(getattr(self, name),
                                                   f"/partial/{name}"))
        object.__setattr__(self, "n_folds",
                           _int(self.n_folds, "/partial/n_folds", minimum=2))
        object.__setattr__(self, "predictor_id",
                           _text(self.predictor_id, "/partial/predictor_id"))
        if self.predictor_interface_version != PREDICTOR_INTERFACE_VERSION:
            _claim_wrong("E-REF-001", "/partial/predictor_interface_version",
                         PREDICTOR_INTERFACE_VERSION,
                         self.predictor_interface_version)
        model_views = tuple(self.model_views)
        baseline_views = tuple(self.baseline_views)
        if model_views != MODEL_VIEWS:
            _claim_wrong("E-CLAIM-001", "/partial/model_views", list(MODEL_VIEWS),
                         model_views)
        if baseline_views != BASELINE_VIEWS:
            _claim_wrong("E-CLAIM-001", "/partial/baseline_views",
                         list(BASELINE_VIEWS), baseline_views)
        object.__setattr__(self, "model_views", model_views)
        object.__setattr__(self, "baseline_views", baseline_views)
        skills = tuple(self.skills)
        if tuple(item.view for item in skills) != tuple(model_views) + tuple(
            baseline_views
        ):
            _claim_wrong("E-SCHEMA-001", "/partial/skills",
                         "one skill record per declared view",
                         [item.view for item in skills])
        object.__setattr__(self, "skills", skills)
        results = tuple(self.results)
        keys = [(item.claim_id, item.view) for item in results]
        if len(set(keys)) != len(keys):
            _claim_wrong("E-SCHEMA-001", "/partial/results",
                         "unique (claim_id, view) recovery records", keys)
        object.__setattr__(self, "results", results)
        if self.separate_from_raw_association is not True:
            _claim_wrong("E-CLAIM-001", "/partial/separate_from_raw_association",
                         "True: partial-data recovery is reported separately", False)
        if self.uses_heldout_predictions is not True:
            _claim_wrong("E-CLAIM-001", "/partial/uses_heldout_predictions",
                         "True: only model held-out predictions are scored", False)
        if self.training_label_source != TRAINING_LABEL_SOURCE:
            _claim_wrong("E-CLAIM-001", "/partial/training_label_source",
                         TRAINING_LABEL_SOURCE, self.training_label_source)
        object.__setattr__(self, "notes", tuple(str(item) for item in self.notes))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    def results_for(self, claim_id: str) -> tuple[RecoveryResult, ...]:
        return tuple(item for item in self.results if item.claim_id == claim_id)

    def recovered_claim_ids(self) -> tuple[str, ...]:
        return tuple(sorted({
            item.claim_id for item in self.results
            if item.status == "RECOVERED_FROM_PARTIAL_DATA"
        }))

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"partial_digest": self.digest}


def _drug_rmse(
    dataset: MultiOmicsDataset,
    predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    view: str,
    drug: str,
) -> float | None:
    predicted, observed = _prediction_pairs(predictions, view, drug, dataset)
    if predicted.size == 0:
        return None
    return float(np.sqrt(np.mean(np.square(predicted - observed))))


def _recovery_results(
    dataset: MultiOmicsDataset,
    claims: Sequence[PreregisteredClaim],
    fit: PartialDataFit,
    config: ValidationConfig,
    raw_status: Mapping[str, str],
) -> tuple[RecoveryResult, ...]:
    results: list[RecoveryResult] = []
    for claim in claims:
        if claim.role == "confounder":
            continue
        drug, adjudication, _ = _resolve_claim_drug(claim, dataset)
        groups, _ = _alteration_groups(dataset, claim)
        if adjudication != "ADJUDICABLE" or groups is None or drug is None:
            continue
        for view_name in MODEL_VIEWS:
            altered_predicted = np.asarray(
                [
                    float(fit.prediction(view_name, drug, model_id))
                    for model_id in groups["altered"]
                    if fit.prediction(view_name, drug, model_id) is not None
                ],
                dtype=np.float64,
            )
            reference_predicted = np.asarray(
                [
                    float(fit.prediction(view_name, drug, model_id))
                    for model_id in groups["reference"]
                    if fit.prediction(view_name, drug, model_id) is not None
                ],
                dtype=np.float64,
            )
            seeds = ("recovery", claim.claim_id, view_name, drug)
            reasons: list[str] = []
            drug_rmse = _drug_rmse(dataset, fit.predictions, view_name, drug)
            baseline_rmse = _drug_rmse(
                dataset, fit.predictions, "global_mean_baseline", drug,
            )
            beats = (
                drug_rmse is not None and baseline_rmse is not None
                and drug_rmse < baseline_rmse
            )
            if (
                altered_predicted.size < MIN_GROUP_SIZE
                or reference_predicted.size < MIN_GROUP_SIZE
            ):
                status = "NOT_TESTABLE"
                reasons.extend(_sufficiency_reasons(altered_predicted,
                                                    reference_predicted))
                results.append(
                    RecoveryResult(
                        schema=RECOVERY_SCHEMA,
                        claim_id=claim.claim_id,
                        view=view_name,
                        drug=drug,
                        raw_status=raw_status.get(claim.claim_id, "UNADJUDICATED"),
                        status=status,
                        reasons=tuple(reasons),
                        n_altered_predicted=int(altered_predicted.size),
                        n_reference_predicted=int(reference_predicted.size),
                        signed_effect=None,
                        signed_effect_lower=None,
                        signed_effect_upper=None,
                        auroc=None,
                        auroc_lower=None,
                        auroc_upper=None,
                        ranking_recovered=False,
                        drug_rmse=drug_rmse,
                        drug_global_baseline_rmse=baseline_rmse,
                        skill_beats_global_baseline=beats,
                    )
                )
                continue
            factor = _direction_factor(
                dataset.response_direction, claim.direction,
            )
            signed, signed_lower, signed_upper = _signed_mean_interval(
                altered_predicted, reference_predicted, factor, config, seeds,
            )
            auroc = _auroc_directional(
                altered_predicted * factor, reference_predicted * factor,
            )
            # Rank statistic bootstrap interval over the same grouped resampling.
            auroc_lower, auroc_upper = _auroc_bootstrap_interval(
                altered_predicted, reference_predicted, factor, config, seeds,
            )
            ranking_recovered = auroc_lower > 0.5
            if signed_lower > 0.0 and beats:
                status = "RECOVERED_FROM_PARTIAL_DATA"
                reasons.append("direction_recovered_from_heldout_predictions")
                reasons.append("claim_drug_skill_beats_global_mean_baseline")
            else:
                status = "NOT_RECOVERED"
                if signed_lower <= 0.0:
                    reasons.append("direction_not_recovered")
                if not beats:
                    reasons.append("claim_drug_skill_not_above_global_mean_baseline")
            if ranking_recovered:
                reasons.append("ranking_recovered")
            results.append(
                RecoveryResult(
                    schema=RECOVERY_SCHEMA,
                    claim_id=claim.claim_id,
                    view=view_name,
                    drug=drug,
                    raw_status=raw_status.get(claim.claim_id, "UNADJUDICATED"),
                    status=status,
                    reasons=tuple(reasons),
                    n_altered_predicted=int(altered_predicted.size),
                    n_reference_predicted=int(reference_predicted.size),
                    signed_effect=_round_significant(signed),
                    signed_effect_lower=_round_significant(signed_lower),
                    signed_effect_upper=_round_significant(signed_upper),
                    auroc=None if auroc is None else _round_significant(auroc),
                    auroc_lower=_round_significant(auroc_lower),
                    auroc_upper=_round_significant(auroc_upper),
                    ranking_recovered=ranking_recovered,
                    drug_rmse=(
                        None if drug_rmse is None else _round_significant(drug_rmse)
                    ),
                    drug_global_baseline_rmse=(
                        None if baseline_rmse is None
                        else _round_significant(baseline_rmse)
                    ),
                    skill_beats_global_baseline=beats,
                )
            )
    return tuple(results)


def _auroc_bootstrap_interval(
    av: np.ndarray,
    rv: np.ndarray,
    factor: float,
    config: ValidationConfig,
    seed_parts: tuple[str, ...],
) -> tuple[float, float]:
    rng = _rng(config.seed, "auroc-bootstrap", *seed_parts)
    n_boot = int(config.n_bootstrap)
    resampled_a = av[rng.integers(0, av.size, size=(n_boot, av.size))] * factor
    resampled_r = rv[rng.integers(0, rv.size, size=(n_boot, rv.size))] * factor
    comparison = resampled_a[:, :, None] > resampled_r[:, None, :]
    ties = resampled_a[:, :, None] == resampled_r[:, None, :]
    stats = (comparison.sum(axis=(1, 2)) + 0.5 * ties.sum(axis=(1, 2))) / (
        av.size * rv.size
    )
    return _percentile_ci(stats)


def build_partial_recovery(
    dataset: MultiOmicsDataset,
    claims: Sequence[PreregisteredClaim],
    fit: PartialDataFit,
    config: ValidationConfig,
    raw_status: Mapping[str, str],
) -> PartialRecoveryReport:
    """Build the separately-reported partial-data recovery report."""

    results = _recovery_results(dataset, claims, fit, config, raw_status)
    return PartialRecoveryReport(
        schema=PARTIAL_SCHEMA,
        label=PARTIAL_EVIDENCE_LABEL,
        dataset_digest=dataset.content_digest,
        split_digest=fit.split_digest,
        n_folds=fit.n_folds,
        predictor_id=fit.predictor_id,
        predictor_interface_version=fit.predictor_interface_version,
        model_views=fit.model_views,
        baseline_views=fit.baseline_views,
        skills=fit.skill,
        results=results,
        separate_from_raw_association=True,
        uses_heldout_predictions=True,
        training_label_source=fit.training_label_source,
        notes=(
            "partial-data recovery is reported separately from the raw association",
            "per-view models are fitted on training cell lines only",
            "recovery is credited only when the view beats the global-mean baseline",
            "the tissue-only baseline is a confounder control, not a discovery",
        ),
        fit_digest=fit.digest,
    )


# ---------------------------------------------------------------------------
# Claim adjudication (raw association), negative controls and readiness


def _resolve_claim_drug(
    claim: PreregisteredClaim, dataset: MultiOmicsDataset,
) -> tuple[str | None, str, str]:
    """Resolve a claim's declared drug without substituting a similar compound."""

    if claim.role == "confounder":
        return None, "NOT_APPLICABLE", "confounder_claim_has_no_drug"
    if not claim.mapped:
        return None, "UNADJUDICATED", "claim_unmapped_in_frozen_claim_set"
    if not claim.reviewed:
        return None, "UNADJUDICATED", "claim_unverified_requires_m1_review"
    available = set(dataset.drugs)
    for candidate in claim.candidate_drugs:
        if candidate in available:
            return candidate, "ADJUDICABLE", "listed_drug_present_in_dataset"
    return None, "UNADJUDICATED", "drug_absent_from_dataset"


def _scoped_groups(
    dataset: MultiOmicsDataset,
    groups: Mapping[str, Any],
    scope: tuple[str, ...],
) -> Mapping[str, Any]:
    if tuple(scope) == ("*",):
        return groups
    profiles = dataset.cell_line_map
    altered = tuple(
        model_id for model_id in groups["altered"]
        if profiles[model_id].tissue in scope
    )
    reference = tuple(
        model_id for model_id in groups["reference"]
        if profiles[model_id].tissue in scope
    )
    scoped_total = sum(
        1 for model_id in dataset.cell_line_ids
        if profiles[model_id].tissue in scope
    )
    annotation_missing_in_scope = scoped_total - len(altered) - len(reference)
    return {
        "altered": altered,
        "reference": reference,
        "annotation_missing": annotation_missing_in_scope,
        "notes": tuple(groups.get("notes", ())),
    }


def _evaluate_scope(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    groups: Mapping[str, Any],
    drug: str,
    response: Mapping[str, float | None],
    config: ValidationConfig,
    full_samples: SampleCounts,
    full_effect: EffectEstimate | None,
) -> tuple[SampleCounts, EffectEstimate | None, bool]:
    """Report the claim within its declared tissue scope (transportability)."""

    if tuple(claim.tissue_scope) == ("*",):
        return full_samples, full_effect, full_effect is not None
    scoped = _scoped_groups(dataset, groups, tuple(claim.tissue_scope))
    scope_samples = _make_samples(
        dataset, scoped, drug, response, tuple(claim.tissue_scope),
    )
    altered_values, _ = _observed_values(scoped["altered"], response)
    reference_values, _ = _observed_values(scoped["reference"], response)
    if _sufficiency_reasons(altered_values, reference_values):
        return scope_samples, None, False
    observed = np.asarray(
        [value for value in response.values() if value is not None],
        dtype=np.float64,
    )
    scope_effect = _estimate_effect(
        altered_values,
        reference_values,
        observed,
        dataset.response_direction,
        claim.direction,
        config,
        ("scope", claim.claim_id, drug),
    )
    return scope_samples, scope_effect, True


def _evaluate_claim(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    config: ValidationConfig,
) -> ClaimResult:
    """Adjudicate one frozen claim exactly as pre-registered (design §3/§5)."""

    drug, adjudication, adjudication_reason = _resolve_claim_drug(claim, dataset)
    empty_samples = _empty_samples(dataset, tuple(claim.tissue_scope))
    if claim.role == "confounder":
        confounder = _evaluate_confounder_claim(dataset, claim, config)
        return ClaimResult(
            schema=CLAIM_RESULT_SCHEMA,
            claim=claim,
            resolved_drug=None,
            drug_adjudication="NOT_APPLICABLE",
            status=confounder.status,
            reasons=confounder.reasons,
            samples=empty_samples,
            effect=None,
            scope_samples=empty_samples,
            scope_effect=None,
            scope_testable=False,
            confounding=None,
            confounder=confounder,
        )
    if adjudication != "ADJUDICABLE" or drug is None:
        reasons = [adjudication_reason]
        if claim.mapping_note:
            reasons.append(claim.mapping_note)
        return ClaimResult(
            schema=CLAIM_RESULT_SCHEMA,
            claim=claim,
            resolved_drug=None,
            drug_adjudication=adjudication,
            status="UNADJUDICATED",
            reasons=tuple(reasons),
            samples=empty_samples,
            effect=None,
            scope_samples=empty_samples,
            scope_effect=None,
            scope_testable=False,
            confounding=None,
            confounder=None,
        )
    groups, mapping_reason = _alteration_groups(dataset, claim)
    if groups is None:
        return ClaimResult(
            schema=CLAIM_RESULT_SCHEMA,
            claim=claim,
            resolved_drug=drug,
            drug_adjudication="UNADJUDICATED",
            status="UNADJUDICATED",
            reasons=(mapping_reason,),
            samples=empty_samples,
            effect=None,
            scope_samples=empty_samples,
            scope_effect=None,
            scope_testable=False,
            confounding=None,
            confounder=None,
        )
    response = _response_map(dataset, drug)
    samples = _make_samples(
        dataset, groups, drug, response, tuple(claim.tissue_scope),
    )
    altered_values, _ = _observed_values(groups["altered"], response)
    reference_values, _ = _observed_values(groups["reference"], response)
    insufficiency = _sufficiency_reasons(altered_values, reference_values)
    if insufficiency:
        scope_samples, _, _ = _evaluate_scope(
            dataset, claim, groups, drug, response, config, samples, None,
        )
        return ClaimResult(
            schema=CLAIM_RESULT_SCHEMA,
            claim=claim,
            resolved_drug=drug,
            drug_adjudication="ADJUDICABLE",
            status="NOT_TESTABLE",
            reasons=insufficiency,
            samples=samples,
            effect=None,
            scope_samples=scope_samples,
            scope_effect=None,
            scope_testable=False,
            confounding=None,
            confounder=None,
        )
    observed_drug_values = np.asarray(
        [value for value in response.values() if value is not None],
        dtype=np.float64,
    )
    effect = _estimate_effect(
        altered_values,
        reference_values,
        observed_drug_values,
        dataset.response_direction,
        claim.direction,
        config,
        ("claim", claim.claim_id, drug),
    )
    confounding = _tissue_confounding(
        dataset,
        claim,
        groups,
        altered_values,
        reference_values,
        effect.signed_effect,
        drug,
        response,
        dataset.response_direction,
        claim.direction,
        config,
    )
    scope_samples, scope_effect, scope_testable = _evaluate_scope(
        dataset, claim, groups, drug, response, config, samples, effect,
    )
    reasons: list[str] = []
    if confounding.confounded:
        status = "NOT_TESTABLE"
        reasons.append("tissue_baseline_explains_claim")
    elif effect.direction == "supports":
        status = "SUPPORTED"
        reasons.append("bootstrap_interval_excludes_zero_in_expected_direction")
    elif effect.direction == "contradicts":
        status = "CONTRADICTED"
        reasons.append("bootstrap_interval_excludes_zero_against_expected_direction")
    else:
        status = "NOT_TESTABLE"
        reasons.append("bootstrap_interval_includes_zero")
    if not scope_testable:
        reasons.append("tissue_scope_not_estimable")
    return ClaimResult(
        schema=CLAIM_RESULT_SCHEMA,
        claim=claim,
        resolved_drug=drug,
        drug_adjudication="ADJUDICABLE",
        status=status,
        reasons=tuple(reasons),
        samples=samples,
        effect=effect,
        scope_samples=scope_samples,
        scope_effect=scope_effect,
        scope_testable=scope_testable,
        confounding=confounding,
        confounder=None,
    )


def resolve_claim_drug(
    dataset: MultiOmicsDataset, claim: PreregisteredClaim,
) -> Mapping[str, Any]:
    """Public resolution report of a claim's declared drug (no substitution)."""

    if not isinstance(claim, PreregisteredClaim):
        _claim_wrong("E-SCHEMA-001", "/claim", "a PreregisteredClaim", None)
    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset", None)
    drug, adjudication, reason = _resolve_claim_drug(claim, dataset)
    return MappingProxyType(
        {
            "claim_id": claim.claim_id,
            "adjudication": adjudication,
            "resolved_drug": drug,
            "reason": reason,
            "candidate_drugs": list(claim.candidate_drugs),
            "drug_absent_policy": "UNADJUDICATED",
            "no_drug_substitution": True,
        }
    )


def map_claim_alteration(
    dataset: MultiOmicsDataset, claim: PreregisteredClaim,
) -> Mapping[str, Any]:
    """Public mapping report of a claim's alteration onto the declared M-2 view."""

    if not isinstance(claim, PreregisteredClaim):
        _claim_wrong("E-SCHEMA-001", "/claim", "a PreregisteredClaim", None)
    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset", None)
    groups, reason = _alteration_groups(dataset, claim)
    if groups is None:
        return MappingProxyType(
            {
                "claim_id": claim.claim_id,
                "status": "UNADJUDICATED",
                "reason": reason,
                "altered_cell_lines": [],
                "reference_cell_lines": [],
                "annotation_missing": 0,
            }
        )
    return MappingProxyType(
        {
            "claim_id": claim.claim_id,
            "status": "MAPPED",
            "reason": "",
            "altered_cell_lines": list(groups["altered"]),
            "reference_cell_lines": list(groups["reference"]),
            "annotation_missing": int(groups["annotation_missing"]),
        }
    )


def _scorable_claims(
    dataset: MultiOmicsDataset, claims: Sequence[PreregisteredClaim],
) -> tuple[tuple[PreregisteredClaim, str, Mapping[str, Any]], ...]:
    scorable: list[tuple[PreregisteredClaim, str, Mapping[str, Any]]] = []
    for claim in claims:
        if claim.role == "confounder":
            continue
        drug, adjudication, _ = _resolve_claim_drug(claim, dataset)
        groups, _ = _alteration_groups(dataset, claim)
        if adjudication == "ADJUDICABLE" and drug is not None and groups is not None:
            scorable.append((claim, drug, groups))
    return tuple(scorable)


def _control_effect(
    dataset: MultiOmicsDataset,
    claim: PreregisteredClaim,
    drug: str,
    groups: Mapping[str, Any],
    response: Mapping[str, float | None],
    config: ValidationConfig,
    seed_parts: tuple[str, ...],
) -> EffectEstimate | None:
    altered_values, _ = _observed_values(groups["altered"], response)
    reference_values, _ = _observed_values(groups["reference"], response)
    if _sufficiency_reasons(altered_values, reference_values):
        return None
    drug_response = _response_map(dataset, drug)
    observed = np.asarray(
        [value for value in drug_response.values() if value is not None],
        dtype=np.float64,
    )
    return _estimate_effect(
        altered_values,
        reference_values,
        observed,
        dataset.response_direction,
        claim.direction,
        config,
        seed_parts,
    )


def _leave_one_out_tissue_values(
    dataset: MultiOmicsDataset, drug: str,
) -> dict[str, float]:
    profiles = dataset.cell_line_map
    response = _response_map(dataset, drug)
    by_tissue: dict[str, list[tuple[str, float]]] = {}
    for model_id, value in response.items():
        if value is None:
            continue
        by_tissue.setdefault(profiles[model_id].tissue, []).append(
            (model_id, float(value))
        )
    all_values = np.asarray(
        [value for values in by_tissue.values() for _, value in values],
        dtype=np.float64,
    )
    overall = float(all_values.mean()) if all_values.size else 0.0
    pseudo: dict[str, float] = {}
    for values in by_tissue.values():
        total = sum(value for _, value in values)
        for model_id, value in values:
            if len(values) > 1:
                pseudo[model_id] = (total - value) / (len(values) - 1)
            else:
                pseudo[model_id] = overall
    return pseudo


def _permuted_groups(
    dataset: MultiOmicsDataset,
    groups: Mapping[str, Any],
    rng: np.random.Generator,
) -> Mapping[str, Any]:
    ids = dataset.cell_line_ids
    altered_flags = np.asarray(
        [1.0 if model_id in set(groups["altered"]) else 0.0 for model_id in ids],
        dtype=np.float64,
    )
    permuted = rng.permutation(altered_flags)
    altered = tuple(model_id for model_id, flag in zip(ids, permuted, strict=True)
                    if flag > 0.5)
    reference = tuple(model_id for model_id, flag in zip(ids, permuted, strict=True)
                      if flag <= 0.5)
    return {
        "altered": altered,
        "reference": reference,
        "annotation_missing": 0,
        "notes": ("mutation permutation: hotspot calls permuted across cell lines",),
    }


@dataclass(frozen=True)
class NegativeControlResult(FrozenSpec):
    """One declared negative/confounder control of the claim adjudication."""

    schema: str
    control_id: str
    kind: str
    description: str
    expectation: str
    rounds: int
    evaluations: int
    skipped: int
    supported_rounds: int
    contradicted_rounds: int
    false_support: int
    allowed_false_support: int
    false_support_rate: float
    max_abs_signed_effect: float | None
    passed: bool
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != CONTROL_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/control/schema", CONTROL_SCHEMA,
                         self.schema)
        object.__setattr__(self, "control_id",
                           _text(self.control_id, "/control/control_id"))
        if self.kind not in CONTROL_KINDS:
            _claim_wrong("E-CLAIM-001", "/control/kind", list(CONTROL_KINDS),
                         self.kind)
        object.__setattr__(self, "description",
                           _text(self.description, "/control/description"))
        object.__setattr__(self, "expectation",
                           _text(self.expectation, "/control/expectation"))
        for name in ("rounds", "evaluations", "skipped", "supported_rounds",
                     "contradicted_rounds", "false_support",
                     "allowed_false_support"):
            object.__setattr__(self, name, _int(getattr(self, name),
                                                f"/control/{name}"))
        rate = _finite(self.false_support_rate, "/control/false_support_rate")
        if not 0.0 <= rate <= 1.0:
            _claim_wrong("E-NUM-001", "/control/false_support_rate",
                         "a value in [0, 1]", rate)
        object.__setattr__(self, "false_support_rate", rate)
        if self.supported_rounds + self.contradicted_rounds > self.evaluations:
            _claim_wrong("E-SCHEMA-001", "/control",
                         "supported + contradicted <= evaluations",
                         {"supported": self.supported_rounds,
                          "contradicted": self.contradicted_rounds,
                          "evaluations": self.evaluations})
        object.__setattr__(self, "max_abs_signed_effect",
                           _optional_finite(self.max_abs_signed_effect,
                                            "/control/max_abs_signed_effect"))
        if not isinstance(self.passed, bool):
            _claim_wrong("E-CLAIM-001", "/control/passed", "a boolean", self.passed)
        if self.kind != "tissue_only_baseline":
            if self.passed != (self.false_support <= self.allowed_false_support):
                _claim_wrong(
                    "E-CLAIM-001", "/control/passed",
                    "True exactly when false support stays within the declared rate",
                    self.passed,
                )
        elif self.passed != (self.false_support == 0):
            _claim_wrong("E-CLAIM-001", "/control/passed",
                         "True exactly when no tissue-supported claim stayed supported",
                         self.passed)
        object.__setattr__(self, "notes", tuple(str(item) for item in self.notes))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


def _allowed_false_support(evaluations: int) -> int:
    """Declared false-support allowance of a null control.

    The count of false supports under the declared null rate is Binomial with
    ``NEGATIVE_CONTROL_NULL_SUPPORT_RATE``; the allowance is the smallest count
    whose cumulative probability reaches ``NEGATIVE_CONTROL_CONFIDENCE``.  A
    control that exceeds it is evidence of inflated false support, not noise.
    """

    if evaluations <= 0:
        return 0
    rate = NEGATIVE_CONTROL_NULL_SUPPORT_RATE
    cumulative = 0.0
    for count in range(evaluations + 1):
        cumulative += math.comb(evaluations, count) * (rate ** count) * (
            (1.0 - rate) ** (evaluations - count)
        )
        if cumulative >= NEGATIVE_CONTROL_CONFIDENCE:
            return count
    return evaluations


def _negative_controls(
    dataset: MultiOmicsDataset,
    claims: Sequence[PreregisteredClaim],
    results: Sequence[ClaimResult],
    config: ValidationConfig,
) -> tuple[NegativeControlResult, ...]:
    scorable = _scorable_claims(dataset, claims)
    repetitions = int(config.negative_control_repetitions)
    controls: list[NegativeControlResult] = []
    if scorable:
        # 1. Shuffled drug responses (destroy the phenotype association).
        supported = contradicted = evaluations = skipped = 0
        max_abs = 0.0
        for rep in range(repetitions):
            rng = _rng(config.seed, "shuffled_response", str(rep))
            shuffled: dict[str, Mapping[str, float | None]] = {}
            for drug in sorted({drug for _, drug, _ in scorable}):
                response = _response_map(dataset, drug)
                observed_lines = sorted(
                    model_id for model_id, value in response.items()
                    if value is not None
                )
                values = [float(response[model_id]) for model_id in observed_lines]
                permuted = rng.permutation(np.asarray(values, dtype=np.float64))
                shuffled_map: dict[str, float | None] = {
                    model_id: None for model_id in response
                }
                for model_id, value in zip(observed_lines, permuted, strict=True):
                    shuffled_map[model_id] = float(value)
                shuffled[drug] = shuffled_map
            for claim, drug, groups in scorable:
                effect = _control_effect(
                    dataset, claim, drug, groups, shuffled[drug], config,
                    ("shuffled_response", str(rep), claim.claim_id),
                )
                if effect is None:
                    skipped += 1
                    continue
                evaluations += 1
                max_abs = max(max_abs, abs(effect.signed_effect))
                if effect.direction == "supports":
                    supported += 1
                elif effect.direction == "contradicts":
                    contradicted += 1
        controls.append(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id="shuffled_response",
                kind="shuffled_response",
                description=(
                    "drug responses shuffled across cell lines within each drug"
                ),
                expectation="a phenotype-destroying null must not support a claim",
                rounds=repetitions,
                evaluations=evaluations,
                skipped=skipped,
                supported_rounds=supported,
                contradicted_rounds=contradicted,
                false_support=supported,
                allowed_false_support=_allowed_false_support(evaluations),
                false_support_rate=(
                    supported / evaluations if evaluations else 0.0
                ),
                max_abs_signed_effect=_round_significant(max_abs),
                passed=supported <= _allowed_false_support(evaluations),
                notes=(
                    f"seed = {config.seed}",
                    f"null_support_rate = {NEGATIVE_CONTROL_NULL_SUPPORT_RATE}",
                    f"allowance_confidence = {NEGATIVE_CONTROL_CONFIDENCE}",
                ),
            )
        )
        # 2. Random gene sets of the declared view pools.
        supported = contradicted = evaluations = skipped = 0
        max_abs = 0.0
        for rep in range(repetitions):
            for claim, drug, groups in scorable:
                pool = (
                    tuple(gene for gene in HOTSPOT_GENES
                          if gene != claim.biomarker_gene)
                    if claim.data_view == "mutation"
                    else tuple(gene for gene in CN_FOCUS_GENES
                               if gene != claim.biomarker_gene)
                )
                if not pool:
                    skipped += 1
                    continue
                rng = _rng(
                    config.seed, "random_gene_set", str(rep), claim.claim_id,
                )
                gene = pool[int(rng.integers(0, len(pool)))]
                random_groups, _ = _alteration_groups(dataset, claim,
                                                      gene_override=gene)
                if random_groups is None:
                    skipped += 1
                    continue
                effect = _control_effect(
                    dataset, claim, drug, random_groups,
                    _response_map(dataset, drug), config,
                    ("random_gene_set", str(rep), claim.claim_id, gene),
                )
                if effect is None:
                    skipped += 1
                    continue
                evaluations += 1
                max_abs = max(max_abs, abs(effect.signed_effect))
                if effect.direction == "supports":
                    supported += 1
                elif effect.direction == "contradicts":
                    contradicted += 1
        controls.append(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id="random_gene_set",
                kind="random_gene_set",
                description=(
                    "claim biomarker replaced by a random gene of the same "
                    "pre-registered pool"
                ),
                expectation="a random gene set must not support a claim",
                rounds=repetitions,
                evaluations=evaluations,
                skipped=skipped,
                supported_rounds=supported,
                contradicted_rounds=contradicted,
                false_support=supported,
                allowed_false_support=_allowed_false_support(evaluations),
                false_support_rate=(
                    supported / evaluations if evaluations else 0.0
                ),
                max_abs_signed_effect=_round_significant(max_abs),
                passed=supported <= _allowed_false_support(evaluations),
                notes=(
                    f"seed = {config.seed}",
                    f"null_support_rate = {NEGATIVE_CONTROL_NULL_SUPPORT_RATE}",
                    f"allowance_confidence = {NEGATIVE_CONTROL_CONFIDENCE}",
                ),
            )
        )
        # 3. Mutation permutation of the pre-registered hotspot calls.
        mutation_scorable = tuple(
            (claim, drug, groups) for claim, drug, groups in scorable
            if claim.data_view == "mutation"
        )
        supported = contradicted = evaluations = skipped = 0
        max_abs = 0.0
        for rep in range(repetitions):
            for claim, drug, groups in mutation_scorable:
                rng = _rng(
                    config.seed, "mutation_permutation", str(rep), claim.claim_id,
                )
                permuted_groups = _permuted_groups(dataset, groups, rng)
                effect = _control_effect(
                    dataset, claim, drug, permuted_groups,
                    _response_map(dataset, drug), config,
                    ("mutation_permutation", str(rep), claim.claim_id),
                )
                if effect is None:
                    skipped += 1
                    continue
                evaluations += 1
                max_abs = max(max_abs, abs(effect.signed_effect))
                if effect.direction == "supports":
                    supported += 1
                elif effect.direction == "contradicts":
                    contradicted += 1
        controls.append(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id="mutation_permutation",
                kind="mutation_permutation",
                description=(
                    "pre-registered hotspot calls permuted across cell lines "
                    "with the altered group size held fixed"
                ),
                expectation="permuted mutation labels must not support a claim",
                rounds=repetitions,
                evaluations=evaluations,
                skipped=skipped,
                supported_rounds=supported,
                contradicted_rounds=contradicted,
                false_support=supported,
                allowed_false_support=_allowed_false_support(evaluations),
                false_support_rate=(
                    supported / evaluations if evaluations else 0.0
                ),
                max_abs_signed_effect=_round_significant(max_abs),
                passed=supported <= _allowed_false_support(evaluations),
                notes=(
                    f"seed = {config.seed}",
                    f"null_support_rate = {NEGATIVE_CONTROL_NULL_SUPPORT_RATE}",
                    f"allowance_confidence = {NEGATIVE_CONTROL_CONFIDENCE}",
                ),
            )
        )
        # 4. Tissue-only baseline: a claim supported by tissue must be downgraded.
        result_by_claim = {result.claim.claim_id: result for result in results}
        tissue_supported: list[str] = []
        false_support_claims: list[str] = []
        downgraded: list[str] = []
        evaluations = 0
        max_abs = 0.0
        for claim, drug, groups in scorable:
            pseudo = _leave_one_out_tissue_values(dataset, drug)
            response = {model_id: pseudo.get(model_id) for model_id in dataset.cell_line_ids}
            effect = _control_effect(
                dataset, claim, drug, groups, response, config,
                ("tissue_only_baseline", claim.claim_id),
            )
            if effect is None:
                continue
            evaluations += 1
            max_abs = max(max_abs, abs(effect.signed_effect))
            if effect.direction != "supports":
                continue
            tissue_supported.append(claim.claim_id)
            result = result_by_claim.get(claim.claim_id)
            within_supportive = (
                result is not None and result.confounding is not None
                and result.confounding.within_tissue_supportive
            )
            if result is not None and result.status == "SUPPORTED":
                if not within_supportive:
                    false_support_claims.append(claim.claim_id)
            elif result is not None and result.confounding is not None and (
                result.confounding.confounded
            ):
                downgraded.append(claim.claim_id)
        controls.append(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id="tissue_only_baseline",
                kind="tissue_only_baseline",
                description=(
                    "claim direction evaluated on leave-one-out tissue-mean "
                    "responses (no alteration information)"
                ),
                expectation=(
                    "a tissue-only supported claim is either downgraded as "
                    "confounded or has within-tissue support"
                ),
                rounds=1,
                evaluations=evaluations,
                skipped=len(scorable) - evaluations,
                supported_rounds=len(tissue_supported),
                contradicted_rounds=0,
                false_support=len(false_support_claims),
                allowed_false_support=0,
                false_support_rate=(
                    len(false_support_claims) / evaluations if evaluations else 0.0
                ),
                max_abs_signed_effect=_round_significant(max_abs),
                passed=not false_support_claims,
                notes=(
                    f"tissue_supported_claims = {sorted(tissue_supported)}",
                    f"downgraded_by_tissue = {sorted(downgraded)}",
                    f"seed = {config.seed}",
                ),
            )
        )
    else:
        controls.extend(
            NegativeControlResult(
                schema=CONTROL_SCHEMA,
                control_id=kind,
                kind=kind,
                description=f"no scorable claim was available for the {kind} control",
                expectation="not executed: no scorable claim",
                rounds=0,
                evaluations=0,
                skipped=0,
                supported_rounds=0,
                contradicted_rounds=0,
                false_support=0,
                allowed_false_support=0,
                false_support_rate=0.0,
                max_abs_signed_effect=None,
                passed=True,
                notes=("no scorable claim",),
            )
            for kind in CONTROL_KINDS
        )
    return tuple(controls)


@dataclass(frozen=True)
class ValidationReadiness(FrozenSpec):
    """Declared readiness boundary of one Stage M-4 report (design §6)."""

    schema: str
    synthetic_only: bool
    real_data: bool
    validation_ready: bool
    predict_ready: bool
    causal_claim_ready: bool
    mechanism_claim_ready: bool
    absolute_claim_ready: bool
    network_used: bool
    local_real_data_optional: bool
    claim_review_gate_enforced: bool
    negative_controls_passed: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != READINESS_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/readiness/schema", READINESS_SCHEMA,
                         self.schema)
        for name in (
            "synthetic_only", "real_data", "validation_ready", "predict_ready",
            "causal_claim_ready", "mechanism_claim_ready", "absolute_claim_ready",
            "network_used", "local_real_data_optional",
            "claim_review_gate_enforced", "negative_controls_passed",
        ):
            if not isinstance(getattr(self, name), bool):
                _claim_wrong("E-SCHEMA-001", f"/readiness/{name}", "a boolean",
                             getattr(self, name))
        if self.synthetic_only == self.real_data:
            _claim_wrong("E-SCHEMA-001", "/readiness",
                         "exactly one of synthetic_only/real_data", None)
        if self.causal_claim_ready or self.mechanism_claim_ready or (
            self.absolute_claim_ready
        ):
            _claim_wrong(
                "E-CLAIM-001", "/readiness",
                "causal/mechanism/absolute claim readiness is false",
                {"causal": self.causal_claim_ready,
                 "mechanism": self.mechanism_claim_ready,
                 "absolute": self.absolute_claim_ready},
                remedy="Stage M is retrospective and relative only (design §6).",
            )
        if self.network_used:
            _claim_wrong("E-CLAIM-001", "/readiness/network_used", False, True)
        if self.synthetic_only and not (
            self.validation_ready and self.predict_ready
        ):
            _claim_wrong(
                "E-CLAIM-001", "/readiness",
                "validation_ready and predict_ready on the synthetic fixture",
                {"validation_ready": self.validation_ready,
                 "predict_ready": self.predict_ready},
            )
        if self.real_data and (self.validation_ready or self.predict_ready):
            _claim_wrong(
                "E-CLAIM-001", "/readiness",
                "a report-only local real-data boundary", None,
                remedy="Real local data is optional and never CI-validation-ready.",
            )
        if not self.claim_review_gate_enforced:
            _claim_wrong("E-CLAIM-001", "/readiness/claim_review_gate_enforced",
                         True, False)
        object.__setattr__(self, "reasons", tuple(str(item) for item in self.reasons))
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


_CLAIM_TABLE_REQUIRED_POLICY: Mapping[str, bool] = MappingProxyType(
    {
        "post_hoc_additions_forbidden": True,
        "preregistered_before_fit": True,
        "literature_claims_are_not_training_labels": True,
        "no_drug_substitution": True,
        "unadjudicated_when_drug_absent": True,
        "tissue_confounder_mandatory": True,
    }
)


@dataclass(frozen=True)
class ValidationReport(FrozenSpec):
    """Frozen Stage M-4 retrospective validation report."""

    schema: str
    validation_id: str
    code_version: str
    dataset_digest: str
    dataset_source_kind: str
    claim_source: str
    claim_table_digest: str | None
    claims_digest: str
    preregistered_claim_ids: tuple[str, ...]
    evaluated_claim_ids: tuple[str, ...]
    claim_count: int
    config: Mapping[str, Any]
    split_digest: str
    results: tuple[ClaimResult, ...]
    partial: PartialRecoveryReport
    negative_controls: tuple[NegativeControlResult, ...]
    readiness: ValidationReadiness
    policy: Mapping[str, Any]
    tissue_lineage_summary: tuple[tuple[str, str, int], ...]
    diagnostics: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != VALIDATION_SCHEMA:
            _claim_wrong("E-SCHEMA-001", "/schema", VALIDATION_SCHEMA, self.schema)
        object.__setattr__(self, "validation_id",
                           _text(self.validation_id, "/validation_id"))
        object.__setattr__(self, "code_version",
                           _text(self.code_version, "/code_version"))
        object.__setattr__(self, "dataset_digest",
                           _sha256(self.dataset_digest, "/dataset_digest"))
        if self.dataset_source_kind not in ("synthetic", "local"):
            _claim_wrong("E-SCHEMA-001", "/dataset_source_kind",
                         ["synthetic", "local"], self.dataset_source_kind)
        if self.claim_source not in (CLAIM_SOURCE_DATASET, CLAIM_SOURCE_LITERATURE):
            _claim_wrong("E-SCHEMA-001", "/claim_source",
                         [CLAIM_SOURCE_DATASET, CLAIM_SOURCE_LITERATURE],
                         self.claim_source)
        if self.claim_source == CLAIM_SOURCE_DATASET:
            if self.claim_table_digest is not None:
                _claim_wrong("E-SCHEMA-001", "/claim_table_digest",
                             "null when the dataset claims are used",
                             self.claim_table_digest)
        else:
            object.__setattr__(self, "claim_table_digest",
                               _sha256(self.claim_table_digest,
                                       "/claim_table_digest"))
        object.__setattr__(self, "claims_digest",
                           _sha256(self.claims_digest, "/claims_digest"))
        preregistered = tuple(self.preregistered_claim_ids)
        evaluated = tuple(self.evaluated_claim_ids)
        for index, claim_id in enumerate(preregistered):
            _text(claim_id, f"/preregistered_claim_ids[{index}]",
                  pattern=_CLAIM_ID)
        for index, claim_id in enumerate(evaluated):
            _text(claim_id, f"/evaluated_claim_ids[{index}]", pattern=_CLAIM_ID)
        if preregistered != tuple(sorted(preregistered)):
            _claim_wrong("E-SCHEMA-001", "/preregistered_claim_ids",
                         "ascending claim ids", preregistered)
        if evaluated != preregistered:
            _claim_wrong(
                "E-CLAIM-001", "/evaluated_claim_ids",
                "the frozen pre-registered claim set (no post-hoc additions)",
                {"preregistered": list(preregistered),
                 "evaluated": list(evaluated)},
                remedy="The claim set is frozen before fitting; a run scores all of it.",
            )
        object.__setattr__(self, "preregistered_claim_ids", preregistered)
        object.__setattr__(self, "evaluated_claim_ids", evaluated)
        object.__setattr__(self, "claim_count",
                           _int(self.claim_count, "/claim_count"))
        if self.claim_count != len(preregistered):
            _claim_wrong("E-SCHEMA-001", "/claim_count", len(preregistered),
                         self.claim_count)
        object.__setattr__(self, "config", freeze_value(dict(self.config)))
        object.__setattr__(self, "split_digest",
                           _sha256(self.split_digest, "/split_digest"))
        results = tuple(self.results)
        result_ids = tuple(result.claim.claim_id for result in results)
        if result_ids != preregistered:
            _claim_wrong("E-SCHEMA-001", "/results",
                         "one result per pre-registered claim in claim order",
                         {"results": list(result_ids),
                          "preregistered": list(preregistered)})
        object.__setattr__(self, "results", results)
        if not isinstance(self.partial, PartialRecoveryReport):
            _claim_wrong("E-SCHEMA-001", "/partial", "a PartialRecoveryReport",
                         None)
        if self.partial.dataset_digest != self.dataset_digest:
            _claim_wrong("E-REF-001", "/partial/dataset_digest",
                         self.dataset_digest, self.partial.dataset_digest)
        if self.partial.split_digest != self.split_digest:
            _claim_wrong("E-REF-001", "/partial/split_digest", self.split_digest,
                         self.partial.split_digest)
        controls = tuple(self.negative_controls)
        control_kinds = tuple(control.kind for control in controls)
        if len(set(control_kinds)) != len(control_kinds) or set(control_kinds) != set(
            CONTROL_KINDS
        ):
            _claim_wrong("E-SCHEMA-001", "/negative_controls",
                         f"one control per declared kind {list(CONTROL_KINDS)}",
                         list(control_kinds))
        object.__setattr__(self, "negative_controls", controls)
        if not isinstance(self.readiness, ValidationReadiness):
            _claim_wrong("E-SCHEMA-001", "/readiness", "a ValidationReadiness",
                         None)
        synthetic = self.dataset_source_kind == "synthetic"
        if self.readiness.synthetic_only != synthetic:
            _claim_wrong("E-REF-001", "/readiness/synthetic_only", synthetic,
                         self.readiness.synthetic_only)
        policy = dict(self.policy)
        for key, expected in _CLAIM_TABLE_REQUIRED_POLICY.items():
            if policy.get(key) is not expected:
                _claim_wrong(
                    "E-CLAIM-001", f"/policy/{key}", expected, policy.get(key),
                    remedy="The Stage M-4 evaluation policy is frozen, not configurable.",
                )
        if policy.get("claim_association_role") != EVIDENCE_ROLE:
            _claim_wrong("E-CLAIM-001", "/policy/claim_association_role",
                         EVIDENCE_ROLE, policy.get("claim_association_role"))
        if policy.get("holdout_evidence") != PARTIAL_EVIDENCE_LABEL:
            _claim_wrong("E-CLAIM-001", "/policy/holdout_evidence",
                         PARTIAL_EVIDENCE_LABEL, policy.get("holdout_evidence"))
        object.__setattr__(self, "policy", freeze_value(policy))
        summary: list[tuple[str, str, int]] = []
        for entry in self.tissue_lineage_summary:
            pair = tuple(entry)
            if len(pair) != 3:
                _claim_wrong("E-SCHEMA-001", "/tissue_lineage_summary",
                             "(tissue, lineage, count) triples", entry)
            summary.append(
                (_text(pair[0], "/tissue_lineage_summary/tissue"),
                 _text(pair[1], "/tissue_lineage_summary/lineage"),
                 _int(pair[2], "/tissue_lineage_summary/count"))
            )
        if summary != sorted(summary):
            _claim_wrong("E-SCHEMA-001", "/tissue_lineage_summary",
                         "sorted triples", summary)
        object.__setattr__(self, "tissue_lineage_summary", tuple(summary))
        object.__setattr__(self, "diagnostics",
                           tuple(str(item) for item in self.diagnostics))
        super().__post_init__()

    @property
    def digest(self) -> str:
        return stable_digest(_plain(self))

    @property
    def validation_ready(self) -> bool:
        return self.readiness.validation_ready

    @property
    def negative_controls_passed(self) -> bool:
        return all(control.passed for control in self.negative_controls)

    def claim(self, claim_id: str) -> ClaimResult:
        for result in self.results:
            if result.claim.claim_id == claim_id:
                return result
        _claim_wrong("E-REF-001", "/claim_id", "a pre-registered claim of this report",
                     claim_id)

    def claim_statuses(self) -> Mapping[str, str]:
        return MappingProxyType(
            {result.claim.claim_id: result.status for result in self.results}
        )

    def control(self, control_id: str) -> NegativeControlResult:
        for control in self.negative_controls:
            if control.control_id == control_id:
                return control
        _claim_wrong("E-REF-001", "/control_id", "a declared negative control",
                     control_id)

    @property
    def confounder_claim(self) -> ClaimResult | None:
        for result in self.results:
            if result.claim.role == "confounder":
                return result
        return None

    def to_dict(self) -> dict[str, Any]:
        return _plain(self) | {"report_digest": self.digest}


# ---------------------------------------------------------------------------
# Entry points


def _resolve_claim_source(
    dataset: MultiOmicsDataset,
    claim_table: Mapping[str, Any] | str | Path | None,
) -> tuple[tuple[PreregisteredClaim, ...], str, str | None]:
    if claim_table is None:
        return claims_from_dataset(dataset), CLAIM_SOURCE_DATASET, None
    if isinstance(claim_table, Mapping):
        document = validate_literature_claim_table(claim_table)
    elif isinstance(claim_table, (str, Path)):
        document = load_claim_table(claim_table)
    else:
        _claim_wrong(
            "E-SCHEMA-001", "/claim_table",
            "a validated claim table mapping or a path to one",
            type(claim_table).__name__,
        )
    claims = claims_from_literature_table(document, dataset)
    return claims, CLAIM_SOURCE_LITERATURE, claim_table_digest(document)


def run_validation(
    dataset: MultiOmicsDataset,
    *,
    claim_table: Mapping[str, Any] | str | Path | None = None,
    config: ValidationConfig | None = None,
    predictor: PartialDataPredictor | None = None,
) -> ValidationReport:
    """Run the frozen Stage M-4 retrospective validation on one M-2 dataset.

    The pre-registered claim set comes from the dataset's frozen claims by
    default, or from a validated M-1 ``literature_claim_table/v1`` document.
    There is no claim subset/extension parameter: every frozen claim is scored,
    and a post-hoc claim addition cannot enter the report.
    """

    if not isinstance(dataset, MultiOmicsDataset):
        _claim_wrong("E-SCHEMA-001", "/dataset", "a MultiOmicsDataset",
                     type(dataset).__name__)
    active_config = ValidationConfig() if config is None else config
    if not isinstance(active_config, ValidationConfig):
        _claim_wrong("E-SCHEMA-001", "/config", "a ValidationConfig",
                     type(active_config).__name__)
    claims, claim_source, table_digest = _resolve_claim_source(dataset, claim_table)
    claims = tuple(sorted(claims, key=lambda claim: claim.claim_id))
    fit = fit_partial_data(dataset, config=active_config, predictor=predictor)
    results = tuple(
        _evaluate_claim(dataset, claim, active_config) for claim in claims
    )
    raw_status = {result.claim.claim_id: result.status for result in results}
    partial = build_partial_recovery(
        dataset, claims, fit, active_config, raw_status,
    )
    controls = _negative_controls(dataset, claims, results, active_config)
    tissue_lineage: dict[tuple[str, str], int] = {}
    for profile in dataset.cell_lines:
        key = (profile.tissue, profile.lineage)
        tissue_lineage[key] = tissue_lineage.get(key, 0) + 1
    evidence_roles = sorted({result.association_role for result in results})
    policy = {
        "post_hoc_additions_forbidden": True,
        "preregistered_before_fit": True,
        "literature_claims_are_not_training_labels": True,
        "no_drug_substitution": True,
        "unadjudicated_when_drug_absent": True,
        "tissue_confounder_mandatory": True,
        "claim_association_role": EVIDENCE_ROLE,
        "holdout_evidence": PARTIAL_EVIDENCE_LABEL,
        "claim_association_scope": (
            "full_resource_auxiliary_non_independent"
            if evidence_roles == [EVIDENCE_ROLE]
            else "unexpected"
        ),
        "training_label_source": TRAINING_LABEL_SOURCE,
        "network_used": False,
    }
    synthetic = dataset.source_kind == "synthetic"
    negatives_passed = all(control.passed for control in controls)
    readiness_reasons: list[str] = []
    if synthetic:
        readiness_reasons.append("synthetic_fixture_validation_ready")
    else:
        readiness_reasons.append("local_real_data_report_only")
    if not negatives_passed:
        readiness_reasons.append("negative_controls_failed")
    readiness = ValidationReadiness(
        schema=READINESS_SCHEMA,
        synthetic_only=synthetic,
        real_data=not synthetic,
        validation_ready=synthetic,
        predict_ready=synthetic,
        causal_claim_ready=False,
        mechanism_claim_ready=False,
        absolute_claim_ready=False,
        network_used=False,
        local_real_data_optional=True,
        claim_review_gate_enforced=True,
        negative_controls_passed=negatives_passed,
        reasons=tuple(readiness_reasons),
    )
    status_counts: dict[str, int] = {}
    for result in results:
        status_counts[result.status] = status_counts.get(result.status, 0) + 1
    recovered = partial.recovered_claim_ids()
    diagnostics = (
        "claims_frozen_before_fit",
        "no_post_hoc_claim_additions",
        "literature_claims_are_not_training_labels",
        "no_drug_substitution",
        "tissue_confounder_mandatory",
        f"claims_supported:{status_counts.get('SUPPORTED', 0)}",
        f"claims_contradicted:{status_counts.get('CONTRADICTED', 0)}",
        f"claims_not_testable:{status_counts.get('NOT_TESTABLE', 0)}",
        f"claims_unadjudicated:{status_counts.get('UNADJUDICATED', 0)}",
        f"negative_controls_passed:{negatives_passed}",
        f"partial_recovery_claims:{len(recovered)}",
        "partial_recovery_reported_separately_from_raw_association",
    )
    return ValidationReport(
        schema=VALIDATION_SCHEMA,
        validation_id=VALIDATION_ID,
        code_version=CODE_VERSION,
        dataset_digest=dataset.content_digest,
        dataset_source_kind=dataset.source_kind,
        claim_source=claim_source,
        claim_table_digest=table_digest,
        claims_digest=stable_digest([claim.to_dict() for claim in claims]),
        preregistered_claim_ids=tuple(claim.claim_id for claim in claims),
        evaluated_claim_ids=tuple(claim.claim_id for claim in claims),
        claim_count=len(claims),
        config=active_config.to_dict(),
        split_digest=fit.split_digest,
        results=results,
        partial=partial,
        negative_controls=controls,
        readiness=readiness,
        policy=policy,
        tissue_lineage_summary=tuple(
            (tissue, lineage, count)
            for (tissue, lineage), count in sorted(tissue_lineage.items())
        ),
        diagnostics=diagnostics,
    )


def run_synthetic_validation(
    *,
    claim_table: Mapping[str, Any] | str | Path | None = None,
    config: ValidationConfig | None = None,
    predictor: PartialDataPredictor | None = None,
    dataset_path: str | Path | None = None,
) -> ValidationReport:
    """Run the offline synthetic-fixture validation (the only CI-ready route)."""

    dataset = load_dataset(None if dataset_path is None else Path(dataset_path))
    return run_validation(
        dataset, claim_table=claim_table, config=config, predictor=predictor,
    )


def run_local_validation(
    path: str | Path,
    *,
    lock_path: str | Path | None = None,
    license_acknowledged: bool,
    claim_table: Mapping[str, Any] | str | Path | None = None,
    config: ValidationConfig | None = None,
    predictor: PartialDataPredictor | None = None,
) -> ValidationReport:
    """Optional local real-data report-only validation (never CI-ready).

    The caller must pass a data directory outside the repository, an
    acknowledged license and (directly or via the directory) a byte-locked M-2
    ``source_lock.json``.  The resulting report has ``validation_ready = False``
    and ``predict_ready = False``; no real byte is written and no network
    connection is opened.
    """

    if not license_acknowledged:
        _claim_wrong(
            "E-CLAIM-001", "/license_acknowledged",
            "True: the license must be explicitly acknowledged for local real data",
            license_acknowledged,
            remedy="Real full matrices are local-only and require an acknowledgement.",
        )
    dataset = load_dataset(
        Path(path), source="local",
        lock_path=None if lock_path is None else Path(lock_path),
        license_acknowledged=True,
    )
    return run_validation(
        dataset, claim_table=claim_table, config=config, predictor=predictor,
    )


__all__ = [
    "ALTERATION_KINDS",
    "BASELINE_VIEWS",
    "BINARY_SENSITIVITY_QUANTILE",
    "CI_LEVEL",
    "CLAIM_RESULT_SCHEMA",
    "CLAIM_ROLES",
    "CLAIM_SCHEMA",
    "CLAIM_SOURCE_DATASET",
    "CLAIM_SOURCE_LITERATURE",
    "CLAIM_STATUSES",
    "CLAIM_TABLE_SCHEMA",
    "CODE_VERSION",
    "CONFOUNDER_ETA2_THRESHOLD",
    "CONFOUNDER_SCHEMA",
    "CONTROL_KINDS",
    "CONTROL_SCHEMA",
    "CN_AMPLIFICATION_THRESHOLD",
    "ClaimResult",
    "ConfounderReport",
    "DATA_VIEWS",
    "DIRECTIONS",
    "EFFECT_SCHEMA",
    "EVIDENCE_ROLE",
    "EffectEstimate",
    "FIT_SCHEMA",
    "LITERATURE_DIRECTIONS",
    "LITERATURE_REVIEW_STATUSES",
    "LITERATURE_ROLES",
    "MIN_GROUP_SIZE",
    "MIN_OBSERVED_RESPONSES",
    "MODEL_VIEWS",
    "NEGATIVE_CONTROL_REPETITIONS",
    "NEGATIVE_CONTROL_SEED",
    "NegativeControlResult",
    "PARTIAL_EVIDENCE_LABEL",
    "PARTIAL_SCHEMA",
    "PREDICTION_VIEWS",
    "PREDICTOR_INTERFACE_VERSION",
    "PartialDataFit",
    "PartialDataPredictor",
    "PartialRecoveryReport",
    "PreregisteredClaim",
    "READINESS_SCHEMA",
    "RECOVERY_SCHEMA",
    "RECOVERY_STATUSES",
    "REPO_ROOT",
    "RidgeViewPredictor",
    "StageM3Predictor",
    "SAMPLE_SCHEMA",
    "STAGE_M_DATA_FIXTURE",
    "STAGE_M_SOURCES_CLAIM_TABLE",
    "SampleCounts",
    "TISSUE_EXPLANATION_RATIO",
    "TISSUE_SIGNAL_SCHEMA",
    "TRAINING_LABEL_SOURCE",
    "TissueConfounding",
    "TissueSignal",
    "VALIDATION_ID",
    "VALIDATION_SCHEMA",
    "ValidationConfig",
    "ValidationReadiness",
    "ValidationReport",
    "ViewSkill",
    "build_partial_recovery",
    "claim_table_digest",
    "claims_from_dataset",
    "claims_from_literature_table",
    "fit_partial_data",
    "load_claim_table",
    "run_local_validation",
    "run_synthetic_validation",
    "run_validation",
    "default_predictor",
    "resolve_claim_drug",
    "map_claim_alteration",
    "validate_literature_claim_table",
]
