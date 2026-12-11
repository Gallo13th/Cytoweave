"""Stage M-3 cell-state representation, drug-response prediction and evaluation.

Design authority: ``docs/design/stage-m-cell-state-multiomics.md`` §4 (cell-state
model, train-fold-only fitting, baselines, partial-data ablation and refusal),
§5 (retrospective metrics: held-out error, direction/discrimination, calibration
and bootstrap intervals) and §6 (readiness: ``predict_ready`` is limited to the
declared held-out scope while mechanism/causal/absolute claims stay closed).

The module consumes the frozen Stage M-2 layer
(:mod:`cytoweave.stage_m_data`): one :class:`MultiOmicsDataset`, the design §4
:class:`FeatureViews` and a cell-line-grouped :class:`SplitPlan`.  It adds:

* a **cell-state representation** fitted on the training fold only: per-feature
  train-fold means/scales (missing values are imputed with the train-fold mean,
  never with a global statistic), an optional per-feature exclusion for
  features that are entirely missing in the training fold, and a deterministic
  PCA latent factor (sign-canonicalised, seeded only by the deterministic SVD);
* **per-drug regression heads**: an L2-regularised linear model on the latent
  cell-state scores, fitted on the training response rows of each drug.  If a
  drug has too few training labels the head falls back to its training-fold mean
  (declared in the payload) instead of fitting an unstable slope.  An optional
  binary head (sensitive/resistant) is an L2-regularised logistic model on the
  same latent scores; the sensitivity threshold is the training-fold median of
  that drug's response, so the holdout labels never define the threshold;
* **baselines** fitted on the same training fold: global mean, per-tissue mean,
  a tissue-only ridge model on the frozen ``tissue_baseline`` view and a
  seed-controlled random draw from the training labels.  A per-drug training
  mean is reported as an auxiliary reference because the model uses per-drug
  heads; it is never used as a training label or a model selection signal;
* **held-out evaluation** by cell line: RMSE/MAE, Pearson/Spearman,
  calibration slope/intercept with a grouped (cell-line) bootstrap percentile
  interval, prediction-interval coverage, and AUROC/AUPRC/Brier (plus
  prevalence AUPRC) for the binary task.  Metrics are reported pan-drug (pooled)
  and per drug;
* **partial-data ablation** over ``rna``, ``mutation``, ``cn``, ``combined`` and
  ``tissue_baseline``: each view is trained and scored on the same grouped fold;
  entries report the view shape, held-out metrics, the gain over the global-mean
  baseline and the loss against the ``combined`` reference.  A view is marked
  ``REFUSED`` with the contract error code when the training fold has too few
  cells, response labels or observed features; the ablation never fabricates a
  point estimate;
* **frozen reports and digests**: every report is an immutable dataclass with a
  canonical SHA-256 content digest; the same dataset/split/seed yields the same
  digest (deterministic bootstrap and random-baseline streams);
* **readiness boundaries**: ``predict_ready`` is true only for a successful
  evaluation on the declared cell-line-grouped holdout of a leakage-free split;
  ``mechanism_claim_ready``, ``causal_claim_ready`` and ``absolute_claim_ready``
  are permanently false.  Nothing here is a prospective, clinical, causal or
  absolute-IC50 statement, and no real experimental data is produced.

Splits are consumed, never re-derived: a model stores the split digest, the
fold index and both cell-line sides, and evaluation rejects a plan/model/dataset
whose digests, fold sides or leakage check disagree.  Predictions on any other
cell line are allowed for diagnostics but remain ``predict_ready=False``.

The default input is the deterministic CC0 synthetic fixture loaded through
:func:`cytoweave.stage_m_data.load_dataset`; the optional local real-data path
is passed through to that loader (source lock, license acknowledgement and byte
verification stay M-2 responsibilities).  This module never opens a network
connection.

Fixed public API: :func:`train_model`, :func:`predict`, :func:`predict_holdout`,
:func:`check_model_leakage`, :func:`evaluate_holdout`, :func:`ablate_views`,
:func:`run_stage_m_model` and :func:`digest`, plus the frozen dataclasses they
return.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as dataclass_replace
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from .errors import ContractError, contract_fail
from .specs import stable_digest
from .stage_m_data import (
    DEFAULT_MIN_OBSERVED_FRACTION,
    DEFAULT_N_TOP_GENES,
    MultiOmicsDataset,
    SplitPlan,
    VIEW_NAMES,
    build_views,
    check_split_leakage,
    group_splits,
    load_dataset,
)


# ---------------------------------------------------------------------------
# Schema identity, fixed vocabulary and declared constants

#: Strict cell-state model payload schema tag.
MODEL_SCHEMA = "cytoweave.stage_m.cell_state_model/v1"

#: Strict drug-response prediction payload schema tag.
PREDICTION_SCHEMA = "cytoweave.stage_m.drug_response_prediction/v1"

#: Strict held-out evaluation payload schema tag.
EVALUATION_SCHEMA = "cytoweave.stage_m.holdout_evaluation/v1"

#: Strict partial-data ablation payload schema tag.
ABLATION_SCHEMA = "cytoweave.stage_m.partial_data_ablation/v1"

#: Strict stage-model run payload schema tag.
RUN_SCHEMA = "cytoweave.stage_m.model_run/v1"

#: Declared representation identity recorded in every model payload.
REPRESENTATION_ID = "train_fold_pca_ridge/v1"

#: Declared model kinds (only the train-fold PCA/ridge representation exists).
MODEL_KINDS = ("pca_ridge",)

#: Declared prediction scopes of design §4/§6.
PREDICTION_SCOPES = ("declared_holdout", "training_side", "undeclared")

#: Report status vocabulary.
STATUS_TESTABLE = "TESTABLE"
STATUS_NOT_TESTABLE = "NOT_TESTABLE"
STATUS_REFUSED = "REFUSED"
REPORT_STATUSES = (STATUS_TESTABLE, STATUS_NOT_TESTABLE, STATUS_REFUSED)

#: Required baselines of design §4 (fitted on the training fold only).
BASELINE_NAMES = ("global_mean", "tissue_mean", "tissue_only", "random")

#: Auxiliary baseline: a per-drug training mean (not a selection signal).
AUXILIARY_BASELINE_NAMES = ("drug_mean",)

#: Every baseline reported by an evaluation, in declaration order.
ALL_BASELINE_NAMES = BASELINE_NAMES + AUXILIARY_BASELINE_NAMES

#: Human-readable baseline definitions attached to every report.
BASELINE_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "global_mean": "training-fold mean of every observed drug response",
        "tissue_mean": "training-fold per-tissue mean response (global mean fallback)",
        "tissue_only": "ridge on the tissue one-hot baseline view fitted on training rows",
        "random": "seeded draw from the training-fold response labels",
        "drug_mean": "training-fold per-drug mean response (global mean fallback)",
    }
)

#: Claims that Stage M-3 never supports.  Attached to every evaluation/run.
DISABLED_CLAIMS = (
    "absolute_drug_potency",
    "absolute_ic50",
    "causal_effect",
    "clinical_utility",
    "mechanistic_identification",
    "prospective_validation",
)

#: Default view of the task statements.
DEFAULT_VIEW = "combined"

#: Deterministic root seed used when a caller does not pass one.
DEFAULT_SEED = 20261211

#: Default latent dimension and ridge penalty.
DEFAULT_N_COMPONENTS = 5
DEFAULT_RIDGE_ALPHA = 1.0

#: Default bootstrap/calibration configuration.
DEFAULT_BOOTSTRAP_RESAMPLES = 400
DEFAULT_ABLATION_BOOTSTRAP_RESAMPLES = 150
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_PREDICTION_INTERVAL_LEVEL = 0.95
MAX_BOOTSTRAP_RESAMPLES = 10_000

#: Refusal thresholds.  They are declared constants, not tuned values.
MIN_TRAIN_CELL_LINES = 4
MIN_TRAIN_LABELS = 8
MIN_DRUG_LABELS = 4
MIN_BINARY_CLASS_COUNT = 2
MIN_HOLDOUT_LABELS = 4
MIN_HOLDOUT_CELL_LINES = 2
MIN_METRIC_ROWS = 3
MIN_BOOTSTRAP_VALID = 20

#: Declared network boundary.
NETWORK_ACCESS = False

#: Domain-separation constants of the deterministic random streams.
_DOMAIN_RANDOM_BASELINE = 0x52414E44  # "RAND"
_DOMAIN_BOOTSTRAP = 0x424F4F54  # "BOOT"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DRUG = re.compile(r"^[a-z][a-z0-9_.:-]{1,63}$")
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{1,63}$")

_POINTER_ESCAPE = str.maketrans({"~": "~0", "/": "~1"})


def _json_pointer(path: str) -> str:
    return "".join("/" + str(part).translate(_POINTER_ESCAPE) for part in path.split("/") if part)


def _FAIL(
    code: str, path: str, expected: Any, actual: Any, *, remedy: str = ""
) -> None:
    contract_fail(
        code,
        _json_pointer(path),
        expected,
        actual,
        stage="model",
        object_ref=("stage_m_model",),
        remedy=remedy,
    )


# ---------------------------------------------------------------------------
# Strict validation helpers


def _brief(value: Any, limit: int = 160) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _text(value: Any, path: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value:
        _FAIL("E-SCHEMA-001", path, "a non-empty string", _brief(value))
    if pattern is not None and not pattern.fullmatch(value):
        _FAIL("E-SCHEMA-001", path, f"a string matching {pattern.pattern}", value)
    return value


def _optional_text(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _text(value, path)


def _integer(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _FAIL("E-SCHEMA-001", path, "an integer", _brief(value))
    if value < minimum:
        _FAIL("E-NUM-001", path, f"an integer >= {minimum}", value)
    return value


def _real(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _FAIL("E-SCHEMA-001", path, "a finite real number", _brief(value))
    number = float(value)
    if not math.isfinite(number):
        _FAIL("E-NUM-001", path, "a finite real number", value)
    return number


def _optional_real(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _real(value, path)


def _probability(value: Any, path: str) -> float:
    number = _real(value, path)
    if not 0.0 <= number <= 1.0:
        _FAIL("E-NUM-001", path, "a value in [0, 1]", number)
    return number


def _optional_probability(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _probability(value, path)


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _FAIL("E-SCHEMA-001", path, "a lowercase SHA-256 digest", _brief(value))
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _FAIL("E-SCHEMA-001", path, "a boolean", _brief(value))
    return value


def _items(value: Any, path: str, *, minimum: int = 0) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        _FAIL("E-SCHEMA-001", path, "an ordered sequence", _brief(value))
    items = tuple(value)
    if len(items) < minimum:
        _FAIL("E-NUM-001", path, f"at least {minimum} items", len(items))
    return items


def _frozen_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _FAIL("E-SCHEMA-001", path, "a mapping", _brief(value))
    for key in value:
        if not isinstance(key, str) or not key:
            _FAIL("E-SCHEMA-001", f"{path}/key", "a non-empty string key", _brief(key))
    return MappingProxyType(dict(value))


def _bind_digest(instance: Any, payload: Mapping[str, Any], path: str) -> None:
    computed = stable_digest(payload)
    if instance.digest and instance.digest != computed:
        _FAIL("E-REF-001", path, computed, instance.digest)
    object.__setattr__(instance, "digest", computed)


def _status(value: Any, path: str, *, allowed: tuple[str, ...] = REPORT_STATUSES) -> str:
    _text(value, path)
    if value not in allowed:
        _FAIL("E-SCHEMA-001", path, f"one of {list(allowed)}", value)
    return value


# ---------------------------------------------------------------------------
# Deterministic streams and numeric metrics


def _generator(seed: int, domain: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(domain)]))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -500.0, 500.0)))


def _normal_quantile(probability: float) -> float:
    """Inverse standard-normal CDF by deterministic bisection (no SciPy)."""

    if not 0.0 < probability < 1.0:
        _FAIL("E-NUM-001", "interval_level", "a value in (0, 1)", probability)
    target = 2.0 * probability - 1.0
    low, high = -8.0, 8.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if math.erf(middle / math.sqrt(2.0)) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _pearson(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if observed.size < MIN_METRIC_ROWS:
        return None
    observed_centred = observed - observed.mean()
    predicted_centred = predicted - predicted.mean()
    denominator = math.sqrt(
        float(np.dot(observed_centred, observed_centred))
        * float(np.dot(predicted_centred, predicted_centred))
    )
    if denominator <= 0.0:
        return None
    value = float(np.dot(observed_centred, predicted_centred) / denominator)
    return max(-1.0, min(1.0, value))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    ordered = values[order]
    start = 0
    while start < ordered.size:
        stop = start
        while stop + 1 < ordered.size and ordered[stop + 1] == ordered[start]:
            stop += 1
        rank = 0.5 * (start + stop) + 1.0
        ranks[order[start:stop + 1]] = rank
        start = stop + 1
    return ranks


def _spearman(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if observed.size < MIN_METRIC_ROWS:
        return None
    return _pearson(_average_ranks(observed), _average_ranks(predicted))


def _calibration(
    observed: np.ndarray, predicted: np.ndarray,
) -> tuple[float | None, float | None]:
    if observed.size < MIN_METRIC_ROWS:
        return None, None
    centred = predicted - predicted.mean()
    variance = float(np.mean(centred * centred))
    if variance <= 0.0:
        return None, None
    slope = float(
        np.mean((predicted - predicted.mean()) * (observed - observed.mean())) / variance
    )
    intercept = float(observed.mean() - slope * predicted.mean())
    return slope, intercept


def _regression_stats(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | int | None]:
    count = int(observed.size)
    stats: dict[str, float | int | None] = {
        "n": count,
        "rmse": None,
        "mae": None,
        "pearson": None,
        "spearman": None,
        "calibration_slope": None,
        "calibration_intercept": None,
        "mean_error": None,
    }
    if count == 0:
        return stats
    residual = predicted - observed
    stats["rmse"] = float(math.sqrt(float(np.mean(residual * residual))))
    stats["mae"] = float(np.mean(np.abs(residual)))
    stats["mean_error"] = float(np.mean(residual))
    stats["pearson"] = _pearson(observed, predicted)
    stats["spearman"] = _spearman(observed, predicted)
    slope, intercept = _calibration(observed, predicted)
    stats["calibration_slope"] = slope
    stats["calibration_intercept"] = intercept
    return stats


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positive = int(np.sum(labels == 1))
    negative = int(labels.size - positive)
    if positive == 0 or negative == 0:
        return None
    ranks = _average_ranks(scores)
    statistic = float(np.sum(ranks[labels == 1]))
    value = (statistic - positive * (positive + 1) / 2.0) / (positive * negative)
    return max(0.0, min(1.0, value))


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positive = int(np.sum(labels == 1))
    if positive == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    ordered_labels = labels[order]
    ordered_scores = scores[order]
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < ordered_labels.size:
        stop = start
        while stop + 1 < ordered_labels.size and ordered_scores[stop + 1] == ordered_scores[start]:
            stop += 1
        group = ordered_labels[start:stop + 1]
        group_positive = int(np.sum(group == 1))
        true_positive += group_positive
        false_positive += int(group.size - group_positive)
        recall = true_positive / positive
        precision = true_positive / max(true_positive + false_positive, 1)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = stop + 1
    return max(0.0, min(1.0, average_precision))


def _binary_stats(
    labels: np.ndarray, scores: np.ndarray,
) -> dict[str, float | int | None]:
    count = int(labels.size)
    positive = int(np.sum(labels == 1))
    negative = int(count - positive)
    prevalence = positive / count if count else None
    brier = float(np.mean((scores - labels) ** 2)) if count else None
    return {
        "n": count,
        "n_positive": positive,
        "n_negative": negative,
        "prevalence": prevalence,
        "auroc": _auroc(labels, scores),
        "auprc": _average_precision(labels, scores),
        "prevalence_auprc": prevalence,
        "brier": brier,
    }


def _line_positions(
    cell_lines: Sequence[str],
) -> tuple[tuple[str, ...], Mapping[str, np.ndarray]]:
    by_line: dict[str, list[int]] = {}
    for position, model_id in enumerate(cell_lines):
        by_line.setdefault(model_id, []).append(position)
    unique = tuple(sorted(by_line))
    positions = MappingProxyType(
        {model_id: np.asarray(by_line[model_id], dtype=np.int64) for model_id in unique}
    )
    return unique, positions


def _sample_row_indices(
    unique: Sequence[str], positions: Mapping[str, np.ndarray], generator: np.random.Generator,
) -> np.ndarray:
    draws = generator.integers(0, len(unique), size=len(unique))
    return np.concatenate([positions[unique[index]] for index in draws])


def _interval(
    samples: Sequence[float | None], confidence: float, resamples: int,
) -> BootstrapInterval:
    valid = np.asarray(
        [value for value in samples if value is not None and math.isfinite(value)],
        dtype=np.float64,
    )
    low: float | None = None
    high: float | None = None
    if valid.size >= MIN_BOOTSTRAP_VALID:
        tail = (1.0 - confidence) / 2.0
        low = float(np.quantile(valid, tail))
        high = float(np.quantile(valid, 1.0 - tail))
    return BootstrapInterval(
        confidence=confidence,
        resamples=int(resamples),
        valid_resamples=int(valid.size),
        low=low,
        high=high,
    )


# ---------------------------------------------------------------------------
# Frozen report payloads


@dataclass(frozen=True, eq=False)
class BootstrapInterval:
    """Percentile bootstrap interval of one grouped (cell-line) statistic."""

    confidence: float
    resamples: int
    valid_resamples: int
    low: float | None
    high: float | None

    def __post_init__(self) -> None:
        confidence = _real(self.confidence, "interval/confidence")
        if not 0.0 < confidence < 1.0:
            _FAIL("E-NUM-001", "interval/confidence", "a value in (0, 1)", confidence)
        _integer(self.resamples, "interval/resamples")
        _integer(self.valid_resamples, "interval/valid_resamples")
        low = _optional_real(self.low, "interval/low")
        high = _optional_real(self.high, "interval/high")
        if (low is None) != (high is None):
            _FAIL("E-SCHEMA-001", "interval", "both bounds or neither", (low, high))
        if low is not None and high is not None and low > high:
            _FAIL("E-NUM-001", "interval", "low <= high", (low, high))

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "resamples": self.resamples,
            "valid_resamples": self.valid_resamples,
            "low": self.low,
            "high": self.high,
        }


@dataclass(frozen=True, eq=False)
class MetricSummary:
    """Held-out regression metrics; ``None`` means the metric was undefined."""

    n: int
    n_cell_lines: int
    rmse: float | None
    mae: float | None
    pearson: float | None
    spearman: float | None
    calibration_slope: float | None
    calibration_intercept: float | None
    mean_error: float | None
    intervals: Mapping[str, BootstrapInterval] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _integer(self.n, "metrics/n")
        _integer(self.n_cell_lines, "metrics/n_cell_lines")
        for name in ("rmse", "mae", "mean_error"):
            value = _optional_real(getattr(self, name), f"metrics/{name}")
            if name in {"rmse", "mae"} and value is not None and value < 0.0:
                _FAIL("E-NUM-001", f"metrics/{name}", "a non-negative value", value)
        for name in ("pearson", "spearman"):
            value = _optional_real(getattr(self, name), f"metrics/{name}")
            if value is not None and not -1.0 <= value <= 1.0:
                _FAIL("E-NUM-001", f"metrics/{name}", "a value in [-1, 1]", value)
        _optional_real(self.calibration_slope, "metrics/calibration_slope")
        _optional_real(self.calibration_intercept, "metrics/calibration_intercept")
        intervals = _frozen_mapping(self.intervals, "metrics/intervals")
        for name, interval in intervals.items():
            if not isinstance(interval, BootstrapInterval):
                _FAIL("E-SCHEMA-001", f"metrics/intervals/{name}",
                      "a BootstrapInterval", type(interval).__name__)
        object.__setattr__(self, "intervals", intervals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_cell_lines": self.n_cell_lines,
            "rmse": self.rmse,
            "mae": self.mae,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "calibration_slope": self.calibration_slope,
            "calibration_intercept": self.calibration_intercept,
            "mean_error": self.mean_error,
            "intervals": {name: interval.to_dict() for name, interval in self.intervals.items()},
        }


@dataclass(frozen=True, eq=False)
class BinaryMetrics:
    """Held-out binary sensitive/resistant discrimination and calibration."""

    n: int
    n_positive: int
    n_negative: int
    prevalence: float | None
    auroc: float | None
    auprc: float | None
    prevalence_auprc: float | None
    brier: float | None
    definition: str
    intervals: Mapping[str, BootstrapInterval] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _integer(self.n, "binary/n")
        _integer(self.n_positive, "binary/n_positive")
        _integer(self.n_negative, "binary/n_negative")
        _text(self.definition, "binary/definition")
        for name in ("prevalence",):
            _optional_probability(getattr(self, name), f"binary/{name}")
        for name in ("auroc", "auprc", "prevalence_auprc", "brier"):
            _optional_probability(getattr(self, name), f"binary/{name}")
        intervals = _frozen_mapping(self.intervals, "binary/intervals")
        for name, interval in intervals.items():
            if not isinstance(interval, BootstrapInterval):
                _FAIL("E-SCHEMA-001", f"binary/intervals/{name}",
                      "a BootstrapInterval", type(interval).__name__)
        object.__setattr__(self, "intervals", intervals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "prevalence": self.prevalence,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "prevalence_auprc": self.prevalence_auprc,
            "brier": self.brier,
            "definition": self.definition,
            "intervals": {name: interval.to_dict() for name, interval in self.intervals.items()},
        }


@dataclass(frozen=True, eq=False)
class DrugResponseHead:
    """Per-drug regression head (and optional logistic head) on latent scores."""

    drug: str
    n_training_rows: int
    label_mean: float
    label_std: float
    latent_means: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    residual_sigma: float
    status: str
    binary_definition: str
    binary_threshold: float | None
    binary_latent_means: tuple[float, ...]
    binary_coefficients: tuple[float, ...]
    binary_intercept: float | None
    binary_prevalence: float | None
    binary_n_positive: int
    binary_n_negative: int
    binary_note: str

    def __post_init__(self) -> None:
        _text(self.drug, "head/drug", pattern=_DRUG)
        _integer(self.n_training_rows, "head/n_training_rows", minimum=1)
        _real(self.label_mean, "head/label_mean")
        _real(self.label_std, "head/label_std")
        latent_means = _items(self.latent_means, "head/latent_means")
        coefficients = _items(self.coefficients, "head/coefficients")
        if len(latent_means) != len(coefficients):
            _FAIL("E-SCHEMA-001", "head/coefficients",
                  "one coefficient per latent mean", (len(latent_means), len(coefficients)))
        for index, value in enumerate((*latent_means, *coefficients)):
            _real(value, f"head/coefficient[{index}]")
        _real(self.intercept, "head/intercept")
        sigma = _real(self.residual_sigma, "head/residual_sigma")
        if sigma < 0.0:
            _FAIL("E-NUM-001", "head/residual_sigma", "a non-negative value", sigma)
        if self.status not in {"ridge", "mean_fallback"}:
            _FAIL("E-SCHEMA-001", "head/status", ["ridge", "mean_fallback"], self.status)
        _text(self.binary_definition, "head/binary_definition")
        threshold = _optional_real(self.binary_threshold, "head/binary_threshold")
        binary_means = _items(self.binary_latent_means, "head/binary_latent_means")
        binary_coefficients = _items(
            self.binary_coefficients, "head/binary_coefficients"
        )
        if len(binary_means) != len(binary_coefficients):
            _FAIL("E-SCHEMA-001", "head/binary_coefficients",
                  "one coefficient per latent mean",
                  (len(binary_means), len(binary_coefficients)))
        for index, value in enumerate((*binary_means, *binary_coefficients)):
            _real(value, f"head/binary_coefficient[{index}]")
        binary_intercept = _optional_real(self.binary_intercept, "head/binary_intercept")
        _optional_probability(self.binary_prevalence, "head/binary_prevalence")
        _integer(self.binary_n_positive, "head/binary_n_positive")
        _integer(self.binary_n_negative, "head/binary_n_negative")
        _text(self.binary_note, "head/binary_note")
        available = binary_intercept is not None and threshold is not None
        if available and not binary_coefficients:
            _FAIL("E-SCHEMA-001", "head/binary_coefficients",
                  "a fitted logistic head or an unavailable head", ())
        if not available and threshold is not None:
            _FAIL("E-SCHEMA-001", "head/binary_threshold",
                  "null while the binary head is unavailable", threshold)

    @property
    def binary_available(self) -> bool:
        return self.binary_intercept is not None and bool(self.binary_coefficients)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug": self.drug,
            "n_training_rows": self.n_training_rows,
            "label_mean": self.label_mean,
            "label_std": self.label_std,
            "latent_means": list(self.latent_means),
            "coefficients": list(self.coefficients),
            "intercept": self.intercept,
            "residual_sigma": self.residual_sigma,
            "status": self.status,
            "binary_definition": self.binary_definition,
            "binary_threshold": self.binary_threshold,
            "binary_latent_means": list(self.binary_latent_means),
            "binary_coefficients": list(self.binary_coefficients),
            "binary_intercept": self.binary_intercept,
            "binary_prevalence": self.binary_prevalence,
            "binary_n_positive": self.binary_n_positive,
            "binary_n_negative": self.binary_n_negative,
            "binary_note": self.binary_note,
        }


@dataclass(frozen=True, eq=False)
class CellStateModel:
    """Frozen train-fold-only cell-state representation and per-drug heads."""

    schema: str
    dataset_digest: str
    fixture_id: str
    view: str
    model_kind: str
    representation: str
    seed: int
    split_scheme: str
    split_seed: int
    split_digest: str
    fold_index: int
    training_cell_lines: tuple[str, ...]
    holdout_cell_lines: tuple[str, ...]
    views_digest: str
    fold_safe: bool
    n_top_genes: int
    min_observed_fraction: float
    feature_names: tuple[str, ...]
    excluded_features: tuple[tuple[str, str], ...]
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    training_missing_counts: tuple[int, ...]
    pca_centering: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]
    explained_variance_ratio: tuple[float, ...]
    n_components: int
    ridge_alpha: float
    training_label_count: int
    drug_heads: Mapping[str, DrugResponseHead]
    skipped_drugs: tuple[tuple[str, str], ...]
    notes: tuple[str, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != MODEL_SCHEMA:
            _FAIL("E-SCHEMA-001", "model/schema", MODEL_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "model/dataset_digest")
        _text(self.fixture_id, "model/fixture_id")
        _text(self.view, "model/view")
        if self.view not in VIEW_NAMES:
            _FAIL("E-SCHEMA-001", "model/view", list(VIEW_NAMES), self.view)
        _text(self.model_kind, "model/model_kind")
        if self.model_kind not in MODEL_KINDS:
            _FAIL("E-SCHEMA-001", "model/model_kind", list(MODEL_KINDS), self.model_kind)
        if self.representation != REPRESENTATION_ID:
            _FAIL("E-SCHEMA-001", "model/representation", REPRESENTATION_ID,
                  self.representation)
        _integer(self.seed, "model/seed")
        if self.split_scheme not in {"holdout", "kfold"}:
            _FAIL("E-SCHEMA-001", "model/split_scheme", ["holdout", "kfold"],
                  self.split_scheme)
        _integer(self.split_seed, "model/split_seed")
        _sha256(self.split_digest, "model/split_digest")
        _integer(self.fold_index, "model/fold_index")
        training = tuple(_text(item, "model/training_cell_lines",
                               pattern=_MODEL_ID) for item in self.training_cell_lines)
        holdout = tuple(_text(item, "model/holdout_cell_lines",
                              pattern=_MODEL_ID) for item in self.holdout_cell_lines)
        if not training or not holdout:
            _FAIL("E-SPLIT-001", "model", "non-empty training and holdout sides",
                  (len(training), len(holdout)))
        if training != tuple(sorted(set(training))) or holdout != tuple(sorted(set(holdout))):
            _FAIL("E-SCHEMA-001", "model", "unique ascending model ids",
                  (training, holdout))
        overlap = set(training) & set(holdout)
        if overlap:
            _FAIL("E-SPLIT-001", "model", "disjoint training and holdout cell lines",
                  sorted(overlap),
                  remedy="A cell state model never sees the held-out cell lines.")
        _sha256(self.views_digest, "model/views_digest")
        _boolean(self.fold_safe, "model/fold_safe")
        if not self.fold_safe:
            _FAIL("E-SPLIT-001", "model/fold_safe", True, self.fold_safe,
                  remedy="A model must use a training-fold-only view selection.")
        _integer(self.n_top_genes, "model/n_top_genes", minimum=1)
        fraction = _real(self.min_observed_fraction, "model/min_observed_fraction")
        if not 0.0 < fraction <= 1.0:
            _FAIL("E-NUM-001", "model/min_observed_fraction", "a value in (0, 1]", fraction)
        names = tuple(_text(item, "model/feature_names") for item in self.feature_names)
        if not names or len(set(names)) != len(names):
            _FAIL("E-SCHEMA-001", "model/feature_names",
                  "unique non-empty feature names", len(names))
        excluded = tuple(self.excluded_features)
        for item in excluded:
            if not isinstance(item, tuple) or len(item) != 2:
                _FAIL("E-SCHEMA-001", "model/excluded_features",
                      "pairs of (feature, reason)", item)
            _text(item[0], "model/excluded_features/feature")
            _text(item[1], "model/excluded_features/reason")
        means = tuple(_real(value, "model/feature_means") for value in self.feature_means)
        scales = tuple(_real(value, "model/feature_scales") for value in self.feature_scales)
        missing = tuple(_integer(value, "model/training_missing_counts")
                        for value in self.training_missing_counts)
        centering = tuple(_real(value, "model/pca_centering") for value in self.pca_centering)
        for name, sequence in (
            ("feature_means", means), ("feature_scales", scales),
            ("training_missing_counts", missing), ("pca_centering", centering),
        ):
            if len(sequence) != len(names):
                _FAIL("E-SCHEMA-001", f"model/{name}",
                      f"{len(names)} values (one per kept feature)", len(sequence))
        if any(scale <= 0.0 for scale in scales):
            _FAIL("E-NUM-001", "model/feature_scales", "strictly positive scales", scales)
        components = tuple(
            tuple(_real(value, f"model/components[{index}]") for value in row)
            for index, row in enumerate(self.components)
        )
        _integer(self.n_components, "model/n_components", minimum=1)
        if len(components) != self.n_components:
            _FAIL("E-SCHEMA-001", "model/components",
                  f"{self.n_components} component rows", len(components))
        for index, row in enumerate(components):
            if len(row) != len(names):
                _FAIL("E-SCHEMA-001", f"model/components[{index}]",
                      f"{len(names)} loadings", len(row))
        explained = tuple(_real(value, "model/explained_variance_ratio")
                          for value in self.explained_variance_ratio)
        if len(explained) != self.n_components:
            _FAIL("E-SCHEMA-001", "model/explained_variance_ratio",
                  f"{self.n_components} values", len(explained))
        if any(not 0.0 <= value <= 1.0 for value in explained):
            _FAIL("E-NUM-001", "model/explained_variance_ratio",
                  "values in [0, 1]", explained)
        _real(self.ridge_alpha, "model/ridge_alpha")
        if self.ridge_alpha <= 0.0:
            _FAIL("E-NUM-001", "model/ridge_alpha", "a strictly positive value",
                  self.ridge_alpha)
        _integer(self.training_label_count, "model/training_label_count", minimum=1)
        heads = _frozen_mapping(self.drug_heads, "model/drug_heads")
        if not heads:
            _FAIL("E-NUM-001", "model/drug_heads",
                  "at least one fitted drug head", 0)
        for name, head in heads.items():
            if not isinstance(head, DrugResponseHead):
                _FAIL("E-SCHEMA-001", f"model/drug_heads/{name}",
                      "a DrugResponseHead", type(head).__name__)
            if head.drug != name:
                _FAIL("E-SCHEMA-001", f"model/drug_heads/{name}",
                      "a head keyed by its drug", head.drug)
        skipped = tuple(self.skipped_drugs)
        for item in skipped:
            if not isinstance(item, tuple) or len(item) != 2:
                _FAIL("E-SCHEMA-001", "model/skipped_drugs",
                      "pairs of (drug, reason)", item)
            _text(item[0], "model/skipped_drugs/drug")
            _text(item[1], "model/skipped_drugs/reason")
        object.__setattr__(self, "training_cell_lines", training)
        object.__setattr__(self, "holdout_cell_lines", holdout)
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "excluded_features", excluded)
        object.__setattr__(self, "feature_means", means)
        object.__setattr__(self, "feature_scales", scales)
        object.__setattr__(self, "training_missing_counts", missing)
        object.__setattr__(self, "pca_centering", centering)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "explained_variance_ratio", explained)
        object.__setattr__(self, "drug_heads", heads)
        object.__setattr__(self, "skipped_drugs", skipped)
        object.__setattr__(self, "notes", tuple(_text(item, "model/notes")
                                                for item in self.notes))
        _bind_digest(self, self.to_dict(), "model/digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "fixture_id": self.fixture_id,
            "view": self.view,
            "model_kind": self.model_kind,
            "representation": self.representation,
            "seed": self.seed,
            "split_scheme": self.split_scheme,
            "split_seed": self.split_seed,
            "split_digest": self.split_digest,
            "fold_index": self.fold_index,
            "training_cell_lines": list(self.training_cell_lines),
            "holdout_cell_lines": list(self.holdout_cell_lines),
            "views_digest": self.views_digest,
            "fold_safe": self.fold_safe,
            "n_top_genes": self.n_top_genes,
            "min_observed_fraction": self.min_observed_fraction,
            "feature_names": list(self.feature_names),
            "excluded_features": [[name, reason] for name, reason in self.excluded_features],
            "feature_means": list(self.feature_means),
            "feature_scales": list(self.feature_scales),
            "training_missing_counts": list(self.training_missing_counts),
            "pca_centering": list(self.pca_centering),
            "components": [list(row) for row in self.components],
            "explained_variance_ratio": list(self.explained_variance_ratio),
            "n_components": self.n_components,
            "ridge_alpha": self.ridge_alpha,
            "training_label_count": self.training_label_count,
            "drug_heads": {name: head.to_dict() for name, head in self.drug_heads.items()},
            "skipped_drugs": [[drug, reason] for drug, reason in self.skipped_drugs],
            "notes": list(self.notes),
        }


@dataclass(frozen=True, eq=False)
class PredictionRecord:
    """One predicted drug response for one cell line (regression + interval)."""

    cell_line: str
    drug: str
    predicted_response: float
    interval_lower: float
    interval_upper: float
    interval_level: float
    sensitive_probability: float | None
    sensitive_label: bool | None
    binary_threshold: float | None

    def __post_init__(self) -> None:
        _text(self.cell_line, "prediction/cell_line", pattern=_MODEL_ID)
        _text(self.drug, "prediction/drug", pattern=_DRUG)
        predicted = _real(self.predicted_response, "prediction/predicted_response")
        lower = _real(self.interval_lower, "prediction/interval_lower")
        upper = _real(self.interval_upper, "prediction/interval_upper")
        if lower > predicted or predicted > upper:
            _FAIL("E-NUM-001", "prediction",
                  "interval_lower <= predicted_response <= interval_upper",
                  (lower, predicted, upper))
        level = _real(self.interval_level, "prediction/interval_level")
        if not 0.0 < level < 1.0:
            _FAIL("E-NUM-001", "prediction/interval_level", "a value in (0, 1)", level)
        probability = _optional_probability(
            self.sensitive_probability, "prediction/sensitive_probability"
        )
        if self.sensitive_label is not None:
            _boolean(self.sensitive_label, "prediction/sensitive_label")
            if probability is None:
                _FAIL("E-SCHEMA-001", "prediction/sensitive_label",
                      "null while the probability is unavailable", self.sensitive_label)
        _optional_real(self.binary_threshold, "prediction/binary_threshold")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_line": self.cell_line,
            "drug": self.drug,
            "predicted_response": self.predicted_response,
            "interval_lower": self.interval_lower,
            "interval_upper": self.interval_upper,
            "interval_level": self.interval_level,
            "sensitive_probability": self.sensitive_probability,
            "sensitive_label": self.sensitive_label,
            "binary_threshold": self.binary_threshold,
        }


@dataclass(frozen=True, eq=False)
class PredictionSet:
    """Frozen predictions for declared cell lines and every fitted drug head."""

    schema: str
    dataset_digest: str
    model_digest: str
    view: str
    cell_lines: tuple[str, ...]
    drugs: tuple[str, ...]
    scope: str
    predict_ready: bool
    readiness: Mapping[str, Any]
    rows: tuple[PredictionRecord, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != PREDICTION_SCHEMA:
            _FAIL("E-SCHEMA-001", "prediction/schema", PREDICTION_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "prediction/dataset_digest")
        _sha256(self.model_digest, "prediction/model_digest")
        _text(self.view, "prediction/view")
        cell_lines = tuple(_text(item, "prediction/cell_lines", pattern=_MODEL_ID)
                           for item in self.cell_lines)
        drugs = tuple(_text(item, "prediction/drugs", pattern=_DRUG) for item in self.drugs)
        if not cell_lines or not drugs:
            _FAIL("E-SCHEMA-001", "prediction", "non-empty cell lines and drugs",
                  (len(cell_lines), len(drugs)))
        if cell_lines != tuple(sorted(set(cell_lines))):
            _FAIL("E-SCHEMA-001", "prediction/cell_lines", "unique ascending model ids",
                  cell_lines)
        if drugs != tuple(sorted(set(drugs))):
            _FAIL("E-SCHEMA-001", "prediction/drugs", "unique ascending drug names", drugs)
        if self.scope not in PREDICTION_SCOPES:
            _FAIL("E-SCHEMA-001", "prediction/scope", list(PREDICTION_SCOPES), self.scope)
        _boolean(self.predict_ready, "prediction/predict_ready")
        if self.predict_ready != (self.scope == "declared_holdout"):
            _FAIL("E-STATE-001", "prediction/predict_ready",
                  "true only for the declared held-out scope",
                  {"scope": self.scope, "predict_ready": self.predict_ready})
        readiness = _frozen_mapping(self.readiness, "prediction/readiness")
        for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
            if readiness.get(flag) is not False:
                _FAIL("E-CLAIM-001", f"prediction/readiness/{flag}", False,
                      readiness.get(flag))
        rows = tuple(self.rows)
        if len(rows) != len(cell_lines) * len(drugs):
            _FAIL("E-SCHEMA-001", "prediction/rows",
                  "one row per cell line x drug", len(rows))
        for row in rows:
            if not isinstance(row, PredictionRecord):
                _FAIL("E-SCHEMA-001", "prediction/rows",
                      "PredictionRecord values", type(row).__name__)
        object.__setattr__(self, "cell_lines", cell_lines)
        object.__setattr__(self, "drugs", drugs)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "rows", rows)
        _bind_digest(self, self.to_dict(), "prediction/digest")

    @property
    def mechanism_claim_ready(self) -> bool:
        return self.readiness.get("mechanism_claim_ready") is True

    @property
    def causal_claim_ready(self) -> bool:
        return self.readiness.get("causal_claim_ready") is True

    @property
    def absolute_claim_ready(self) -> bool:
        return self.readiness.get("absolute_claim_ready") is True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "model_digest": self.model_digest,
            "view": self.view,
            "cell_lines": list(self.cell_lines),
            "drugs": list(self.drugs),
            "scope": self.scope,
            "predict_ready": self.predict_ready,
            "readiness": dict(self.readiness),
            "rows": [row.to_dict() for row in self.rows],
        }


@dataclass(frozen=True, eq=False)
class DrugEvaluation:
    """Per-drug held-out metrics (pan-drug metrics live on the evaluation)."""

    drug: str
    n_rows: int
    n_cell_lines: int
    status: str
    metrics: MetricSummary
    binary: BinaryMetrics | None
    binary_threshold: float | None
    binary_definition: str | None

    def __post_init__(self) -> None:
        _text(self.drug, "drug_evaluation/drug", pattern=_DRUG)
        _integer(self.n_rows, "drug_evaluation/n_rows")
        _integer(self.n_cell_lines, "drug_evaluation/n_cell_lines")
        _status(self.status, "drug_evaluation/status",
                allowed=(STATUS_TESTABLE, STATUS_NOT_TESTABLE))
        if not isinstance(self.metrics, MetricSummary):
            _FAIL("E-SCHEMA-001", "drug_evaluation/metrics",
                  "a MetricSummary", type(self.metrics).__name__)
        if self.binary is not None and not isinstance(self.binary, BinaryMetrics):
            _FAIL("E-SCHEMA-001", "drug_evaluation/binary",
                  "a BinaryMetrics or null", type(self.binary).__name__)
        _optional_real(self.binary_threshold, "drug_evaluation/binary_threshold")
        _optional_text(self.binary_definition, "drug_evaluation/binary_definition")

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug": self.drug,
            "n_rows": self.n_rows,
            "n_cell_lines": self.n_cell_lines,
            "status": self.status,
            "metrics": self.metrics.to_dict(),
            "binary": None if self.binary is None else self.binary.to_dict(),
            "binary_threshold": self.binary_threshold,
            "binary_definition": self.binary_definition,
        }


@dataclass(frozen=True, eq=False)
class BaselineEvaluation:
    """One training-fold baseline scored on the same held-out rows."""

    name: str
    description: str
    metrics: MetricSummary
    binary: BinaryMetrics | None
    model_minus_baseline: Mapping[str, float]
    delta_intervals: Mapping[str, BootstrapInterval]

    def __post_init__(self) -> None:
        _text(self.name, "baseline/name")
        if self.name not in ALL_BASELINE_NAMES:
            _FAIL("E-SCHEMA-001", "baseline/name", list(ALL_BASELINE_NAMES), self.name)
        _text(self.description, "baseline/description")
        if not isinstance(self.metrics, MetricSummary):
            _FAIL("E-SCHEMA-001", "baseline/metrics", "a MetricSummary",
                  type(self.metrics).__name__)
        if self.binary is not None and not isinstance(self.binary, BinaryMetrics):
            _FAIL("E-SCHEMA-001", "baseline/binary", "a BinaryMetrics or null",
                  type(self.binary).__name__)
        deltas = _frozen_mapping(self.model_minus_baseline, "baseline/model_minus_baseline")
        for name, value in deltas.items():
            _optional_real(value, f"baseline/model_minus_baseline/{name}")
        intervals = _frozen_mapping(self.delta_intervals, "baseline/delta_intervals")
        for name, interval in intervals.items():
            if not isinstance(interval, BootstrapInterval):
                _FAIL("E-SCHEMA-001", f"baseline/delta_intervals/{name}",
                      "a BootstrapInterval", type(interval).__name__)
        object.__setattr__(self, "model_minus_baseline", deltas)
        object.__setattr__(self, "delta_intervals", intervals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "metrics": self.metrics.to_dict(),
            "binary": None if self.binary is None else self.binary.to_dict(),
            "model_minus_baseline": dict(self.model_minus_baseline),
            "delta_intervals": {
                name: interval.to_dict() for name, interval in self.delta_intervals.items()
            },
        }


@dataclass(frozen=True, eq=False)
class CalibrationSummary:
    """Held-out calibration of the regression point predictions."""

    n: int
    slope: float | None
    intercept: float | None
    slope_interval: BootstrapInterval | None
    interval_coverage: float | None
    interval_level: float
    mean_observed: float | None
    mean_predicted: float | None

    def __post_init__(self) -> None:
        _integer(self.n, "calibration/n")
        _optional_real(self.slope, "calibration/slope")
        _optional_real(self.intercept, "calibration/intercept")
        if self.slope_interval is not None and not isinstance(
            self.slope_interval, BootstrapInterval
        ):
            _FAIL("E-SCHEMA-001", "calibration/slope_interval",
                  "a BootstrapInterval or null", type(self.slope_interval).__name__)
        _optional_probability(self.interval_coverage, "calibration/interval_coverage")
        level = _real(self.interval_level, "calibration/interval_level")
        if not 0.0 < level < 1.0:
            _FAIL("E-NUM-001", "calibration/interval_level", "a value in (0, 1)", level)
        _optional_real(self.mean_observed, "calibration/mean_observed")
        _optional_real(self.mean_predicted, "calibration/mean_predicted")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "slope": self.slope,
            "intercept": self.intercept,
            "slope_interval": (
                None if self.slope_interval is None else self.slope_interval.to_dict()
            ),
            "interval_coverage": self.interval_coverage,
            "interval_level": self.interval_level,
            "mean_observed": self.mean_observed,
            "mean_predicted": self.mean_predicted,
        }


@dataclass(frozen=True, eq=False)
class HoldoutEvaluation:
    """Frozen held-out cell-line evaluation of one cell-state model."""

    schema: str
    dataset_digest: str
    model_digest: str
    view: str
    split_digest: str
    split_scheme: str
    split_seed: int
    fold_index: int
    training_cell_lines: tuple[str, ...]
    holdout_cell_lines: tuple[str, ...]
    n_training_response_rows: int
    n_holdout_response_rows: int
    n_observed_holdout_rows: int
    n_scored_rows: int
    n_unpredicted_rows: int
    n_missing_holdout_rows: int
    status: str
    refusal_reasons: tuple[str, ...]
    metrics: MetricSummary
    binary: BinaryMetrics | None
    per_drug: tuple[DrugEvaluation, ...]
    calibration: CalibrationSummary | None
    baselines: tuple[BaselineEvaluation, ...]
    leakage: tuple[str, ...]
    readiness: Mapping[str, Any]
    bootstrap_resamples: int
    confidence_level: float
    notes: tuple[str, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != EVALUATION_SCHEMA:
            _FAIL("E-SCHEMA-001", "evaluation/schema", EVALUATION_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "evaluation/dataset_digest")
        _sha256(self.model_digest, "evaluation/model_digest")
        _text(self.view, "evaluation/view")
        if self.view not in VIEW_NAMES:
            _FAIL("E-SCHEMA-001", "evaluation/view", list(VIEW_NAMES), self.view)
        _sha256(self.split_digest, "evaluation/split_digest")
        if self.split_scheme not in {"holdout", "kfold"}:
            _FAIL("E-SCHEMA-001", "evaluation/split_scheme",
                  ["holdout", "kfold"], self.split_scheme)
        _integer(self.split_seed, "evaluation/split_seed")
        _integer(self.fold_index, "evaluation/fold_index")
        training = tuple(_text(item, "evaluation/training_cell_lines")
                         for item in self.training_cell_lines)
        holdout = tuple(_text(item, "evaluation/holdout_cell_lines")
                        for item in self.holdout_cell_lines)
        overlap = set(training) & set(holdout)
        if overlap:
            _FAIL("E-SPLIT-001", "evaluation", "disjoint cell lines", sorted(overlap))
        for name in (
            "n_training_response_rows", "n_holdout_response_rows",
            "n_observed_holdout_rows", "n_scored_rows", "n_unpredicted_rows",
            "n_missing_holdout_rows",
        ):
            _integer(getattr(self, name), f"evaluation/{name}")
        status = _status(self.status, "evaluation/status")
        reasons = tuple(_text(item, "evaluation/refusal_reasons")
                        for item in self.refusal_reasons)
        if status == STATUS_TESTABLE and reasons:
            _FAIL("E-STATE-001", "evaluation/refusal_reasons",
                  "no refusal reasons for a TESTABLE evaluation", reasons)
        if not isinstance(self.metrics, MetricSummary):
            _FAIL("E-SCHEMA-001", "evaluation/metrics", "a MetricSummary",
                  type(self.metrics).__name__)
        if status == STATUS_TESTABLE and self.metrics.rmse is None:
            _FAIL("E-STATE-001", "evaluation/metrics/rmse",
                  "a point estimate for a TESTABLE evaluation", None)
        if self.binary is not None and not isinstance(self.binary, BinaryMetrics):
            _FAIL("E-SCHEMA-001", "evaluation/binary", "a BinaryMetrics or null",
                  type(self.binary).__name__)
        per_drug = tuple(self.per_drug)
        for entry in per_drug:
            if not isinstance(entry, DrugEvaluation):
                _FAIL("E-SCHEMA-001", "evaluation/per_drug",
                      "DrugEvaluation values", type(entry).__name__)
        if self.calibration is not None and not isinstance(
            self.calibration, CalibrationSummary
        ):
            _FAIL("E-SCHEMA-001", "evaluation/calibration",
                  "a CalibrationSummary or null", type(self.calibration).__name__)
        baselines = tuple(self.baselines)
        for entry in baselines:
            if not isinstance(entry, BaselineEvaluation):
                _FAIL("E-SCHEMA-001", "evaluation/baselines",
                      "BaselineEvaluation values", type(entry).__name__)
        leakage = tuple(_text(item, "evaluation/leakage") for item in self.leakage)
        readiness = _frozen_mapping(self.readiness, "evaluation/readiness")
        for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
            if readiness.get(flag) is not False:
                _FAIL("E-CLAIM-001", f"evaluation/readiness/{flag}", False,
                      readiness.get(flag))
        _boolean(readiness.get("predict_ready"), "evaluation/readiness/predict_ready")
        if readiness.get("predict_ready") is True and (
            status != STATUS_TESTABLE or leakage
        ):
            _FAIL("E-STATE-001", "evaluation/readiness/predict_ready",
                  "true only for a TESTABLE, leakage-free held-out evaluation",
                  {"status": status, "leakage": list(leakage)})
        _integer(self.bootstrap_resamples, "evaluation/bootstrap_resamples")
        confidence = _real(self.confidence_level, "evaluation/confidence_level")
        if not 0.0 < confidence < 1.0:
            _FAIL("E-NUM-001", "evaluation/confidence_level", "a value in (0, 1)",
                  confidence)
        object.__setattr__(self, "training_cell_lines", training)
        object.__setattr__(self, "holdout_cell_lines", holdout)
        object.__setattr__(self, "refusal_reasons", reasons)
        object.__setattr__(self, "per_drug", per_drug)
        object.__setattr__(self, "baselines", baselines)
        object.__setattr__(self, "leakage", leakage)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "notes", tuple(_text(item, "evaluation/notes")
                                               for item in self.notes))
        _bind_digest(self, self.to_dict(), "evaluation/digest")

    @property
    def pan_drug(self) -> MetricSummary:
        """Pooled pan-drug metrics; identical to the top-level ``metrics``."""

        return self.metrics

    @property
    def predict_ready(self) -> bool:
        """Readiness is limited to the declared held-out scope (design §6)."""

        return self.readiness.get("predict_ready") is True

    @property
    def mechanism_claim_ready(self) -> bool:
        return self.readiness.get("mechanism_claim_ready") is True

    @property
    def causal_claim_ready(self) -> bool:
        return self.readiness.get("causal_claim_ready") is True

    @property
    def absolute_claim_ready(self) -> bool:
        return self.readiness.get("absolute_claim_ready") is True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "model_digest": self.model_digest,
            "view": self.view,
            "split_digest": self.split_digest,
            "split_scheme": self.split_scheme,
            "split_seed": self.split_seed,
            "fold_index": self.fold_index,
            "training_cell_lines": list(self.training_cell_lines),
            "holdout_cell_lines": list(self.holdout_cell_lines),
            "n_training_response_rows": self.n_training_response_rows,
            "n_holdout_response_rows": self.n_holdout_response_rows,
            "n_observed_holdout_rows": self.n_observed_holdout_rows,
            "n_scored_rows": self.n_scored_rows,
            "n_unpredicted_rows": self.n_unpredicted_rows,
            "n_missing_holdout_rows": self.n_missing_holdout_rows,
            "status": self.status,
            "refusal_reasons": list(self.refusal_reasons),
            "metrics": self.metrics.to_dict(),
            "binary": None if self.binary is None else self.binary.to_dict(),
            "per_drug": [entry.to_dict() for entry in self.per_drug],
            "calibration": None if self.calibration is None else self.calibration.to_dict(),
            "baselines": [entry.to_dict() for entry in self.baselines],
            "leakage": list(self.leakage),
            "readiness": dict(self.readiness),
            "bootstrap_resamples": self.bootstrap_resamples,
            "confidence_level": self.confidence_level,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, eq=False)
class AblationEntry:
    """One partial-data ablation row (one view, trained and scored on one fold)."""

    view: str
    status: str
    n_features: int | None
    n_training_cells: int | None
    n_scored_rows: int | None
    model_digest: str | None
    evaluation_digest: str | None
    rmse: float | None
    mae: float | None
    pearson: float | None
    spearman: float | None
    auroc: float | None
    auprc: float | None
    baseline_rmse: float | None
    gain_rmse_vs_baseline: float | None
    gain_spearman_vs_baseline: float | None
    delta_rmse_vs_combined: float | None
    delta_spearman_vs_combined: float | None
    predict_ready: bool
    refusal_code: str | None
    refusal_reason: str | None
    digest: str = ""

    def __post_init__(self) -> None:
        _text(self.view, "ablation_entry/view")
        if self.view not in VIEW_NAMES:
            _FAIL("E-SCHEMA-001", "ablation_entry/view", list(VIEW_NAMES), self.view)
        status = _status(self.status, "ablation_entry/status")
        for name in ("n_features", "n_training_cells", "n_scored_rows"):
            value = getattr(self, name)
            if value is not None:
                _integer(value, f"ablation_entry/{name}")
        for name in ("model_digest", "evaluation_digest"):
            value = getattr(self, name)
            if value is not None:
                _sha256(value, f"ablation_entry/{name}")
        for name in (
            "rmse", "mae", "pearson", "spearman", "auroc", "auprc",
            "baseline_rmse", "gain_rmse_vs_baseline", "gain_spearman_vs_baseline",
            "delta_rmse_vs_combined", "delta_spearman_vs_combined",
        ):
            _optional_real(getattr(self, name), f"ablation_entry/{name}")
        for name in ("rmse", "mae", "baseline_rmse"):
            value = getattr(self, name)
            if value is not None and value < 0.0:
                _FAIL("E-NUM-001", f"ablation_entry/{name}",
                      "a non-negative value", value)
        _boolean(self.predict_ready, "ablation_entry/predict_ready")
        _optional_text(self.refusal_code, "ablation_entry/refusal_code")
        _optional_text(self.refusal_reason, "ablation_entry/refusal_reason")
        if status == STATUS_REFUSED:
            if self.refusal_code is None or self.refusal_reason is None:
                _FAIL("E-STATE-001", "ablation_entry",
                      "a refusal code and reason for a REFUSED view", status)
            if any(
                getattr(self, name) is not None
                for name in ("rmse", "mae", "pearson", "spearman", "auroc", "auprc")
            ):
                _FAIL("E-STATE-001", "ablation_entry",
                      "no point estimate for a REFUSED view", status)
            if self.predict_ready:
                _FAIL("E-STATE-001", "ablation_entry/predict_ready",
                      "false for a REFUSED view", True)
        if status == STATUS_NOT_TESTABLE and self.predict_ready:
            _FAIL("E-STATE-001", "ablation_entry/predict_ready",
                  "false for a NOT_TESTABLE view", True)
        _bind_digest(self, self.to_dict(), "ablation_entry/digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "status": self.status,
            "n_features": self.n_features,
            "n_training_cells": self.n_training_cells,
            "n_scored_rows": self.n_scored_rows,
            "model_digest": self.model_digest,
            "evaluation_digest": self.evaluation_digest,
            "rmse": self.rmse,
            "mae": self.mae,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "baseline_rmse": self.baseline_rmse,
            "gain_rmse_vs_baseline": self.gain_rmse_vs_baseline,
            "gain_spearman_vs_baseline": self.gain_spearman_vs_baseline,
            "delta_rmse_vs_combined": self.delta_rmse_vs_combined,
            "delta_spearman_vs_combined": self.delta_spearman_vs_combined,
            "predict_ready": self.predict_ready,
            "refusal_code": self.refusal_code,
            "refusal_reason": self.refusal_reason,
        }


@dataclass(frozen=True, eq=False)
class AblationReport:
    """Frozen partial-data ablation report over the design §4 views."""

    schema: str
    dataset_digest: str
    split_digest: str
    split_scheme: str
    split_seed: int
    fold_index: int
    seed: int
    view_names: tuple[str, ...]
    entries: tuple[AblationEntry, ...]
    status: str
    combined_view: str
    readiness: Mapping[str, Any]
    notes: tuple[str, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != ABLATION_SCHEMA:
            _FAIL("E-SCHEMA-001", "ablation/schema", ABLATION_SCHEMA, self.schema)
        _sha256(self.dataset_digest, "ablation/dataset_digest")
        _sha256(self.split_digest, "ablation/split_digest")
        if self.split_scheme not in {"holdout", "kfold"}:
            _FAIL("E-SCHEMA-001", "ablation/split_scheme",
                  ["holdout", "kfold"], self.split_scheme)
        _integer(self.split_seed, "ablation/split_seed")
        _integer(self.fold_index, "ablation/fold_index")
        _integer(self.seed, "ablation/seed")
        names = tuple(_text(item, "ablation/view_names") for item in self.view_names)
        if not names or len(set(names)) != len(names):
            _FAIL("E-SCHEMA-001", "ablation/view_names",
                  "unique non-empty view names", names)
        unknown = set(names) - set(VIEW_NAMES)
        if unknown:
            _FAIL("E-SCHEMA-001", "ablation/view_names", list(VIEW_NAMES), sorted(unknown))
        entries = tuple(self.entries)
        if len(entries) != len(names):
            _FAIL("E-SCHEMA-001", "ablation/entries",
                  "one entry per declared view", (len(entries), len(names)))
        if tuple(entry.view for entry in entries) != names:
            _FAIL("E-SCHEMA-001", "ablation/entries",
                  "entries in the declared view order", [entry.view for entry in entries])
        status = _status(self.status, "ablation/status",
                         allowed=(STATUS_TESTABLE, STATUS_NOT_TESTABLE))
        _text(self.combined_view, "ablation/combined_view")
        if self.combined_view not in VIEW_NAMES:
            _FAIL("E-SCHEMA-001", "ablation/combined_view", list(VIEW_NAMES),
                  self.combined_view)
        readiness = _frozen_mapping(self.readiness, "ablation/readiness")
        for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
            if readiness.get(flag) is not False:
                _FAIL("E-CLAIM-001", f"ablation/readiness/{flag}", False,
                      readiness.get(flag))
        _boolean(readiness.get("predict_ready"), "ablation/readiness/predict_ready")
        if readiness.get("predict_ready") is True and status != STATUS_TESTABLE:
            _FAIL("E-STATE-001", "ablation/readiness/predict_ready",
                  "true only for a TESTABLE ablation", status)
        object.__setattr__(self, "view_names", names)
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "notes", tuple(_text(item, "ablation/notes")
                                               for item in self.notes))
        _bind_digest(self, self.to_dict(), "ablation/digest")

    @property
    def predict_ready(self) -> bool:
        return self.readiness.get("predict_ready") is True

    @property
    def mechanism_claim_ready(self) -> bool:
        return self.readiness.get("mechanism_claim_ready") is True

    @property
    def causal_claim_ready(self) -> bool:
        return self.readiness.get("causal_claim_ready") is True

    @property
    def absolute_claim_ready(self) -> bool:
        return self.readiness.get("absolute_claim_ready") is True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_digest": self.dataset_digest,
            "split_digest": self.split_digest,
            "split_scheme": self.split_scheme,
            "split_seed": self.split_seed,
            "fold_index": self.fold_index,
            "seed": self.seed,
            "view_names": list(self.view_names),
            "entries": [entry.to_dict() for entry in self.entries],
            "status": self.status,
            "combined_view": self.combined_view,
            "readiness": dict(self.readiness),
            "notes": list(self.notes),
        }


@dataclass(frozen=True, eq=False)
class StageMRunReport:
    """Frozen end-to-end Stage M-3 run: model, held-out evaluation and ablation."""

    schema: str
    dataset_fixture_id: str
    dataset_source_kind: str
    dataset_digest: str
    split_scheme: str
    split_seed: int
    split_digest: str
    fold_index: int
    view: str
    seed: int
    model_digest: str
    evaluation: HoldoutEvaluation
    ablation: AblationReport
    readiness: Mapping[str, Any]
    disabled_claims: tuple[str, ...]
    network_access: bool
    notes: tuple[str, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        if self.schema != RUN_SCHEMA:
            _FAIL("E-SCHEMA-001", "run/schema", RUN_SCHEMA, self.schema)
        _text(self.dataset_fixture_id, "run/dataset_fixture_id")
        if self.dataset_source_kind not in {"synthetic", "local"}:
            _FAIL("E-SCHEMA-001", "run/dataset_source_kind",
                  ["synthetic", "local"], self.dataset_source_kind)
        _sha256(self.dataset_digest, "run/dataset_digest")
        if self.split_scheme not in {"holdout", "kfold"}:
            _FAIL("E-SCHEMA-001", "run/split_scheme",
                  ["holdout", "kfold"], self.split_scheme)
        _integer(self.split_seed, "run/split_seed")
        _sha256(self.split_digest, "run/split_digest")
        _integer(self.fold_index, "run/fold_index")
        _text(self.view, "run/view")
        if self.view not in VIEW_NAMES:
            _FAIL("E-SCHEMA-001", "run/view", list(VIEW_NAMES), self.view)
        _integer(self.seed, "run/seed")
        _sha256(self.model_digest, "run/model_digest")
        if not isinstance(self.evaluation, HoldoutEvaluation):
            _FAIL("E-SCHEMA-001", "run/evaluation", "a HoldoutEvaluation",
                  type(self.evaluation).__name__)
        if not isinstance(self.ablation, AblationReport):
            _FAIL("E-SCHEMA-001", "run/ablation", "an AblationReport",
                  type(self.ablation).__name__)
        for name, value in (
            ("dataset_digest", self.dataset_digest),
            ("split_digest", self.split_digest),
            ("model_digest", self.model_digest),
            ("evaluation_digest", self.evaluation.digest),
        ):
            expected = {
                "dataset_digest": self.evaluation.dataset_digest,
                "split_digest": self.evaluation.split_digest,
                "model_digest": self.evaluation.model_digest,
                "evaluation_digest": self.evaluation.digest,
            }[name]
            if value != expected:
                _FAIL("E-REF-001", f"run/{name}", expected, value)
        if self.evaluation.view != self.view:
            _FAIL("E-SCHEMA-001", "run/view",
                  "the evaluated view", (self.view, self.evaluation.view))
        if self.evaluation.split_digest != self.ablation.split_digest:
            _FAIL("E-REF-001", "run/ablation/split_digest",
                  self.evaluation.split_digest, self.ablation.split_digest)
        readiness = _frozen_mapping(self.readiness, "run/readiness")
        for flag in ("mechanism_claim_ready", "causal_claim_ready", "absolute_claim_ready"):
            if readiness.get(flag) is not False:
                _FAIL("E-CLAIM-001", f"run/readiness/{flag}", False,
                      readiness.get(flag))
        _boolean(readiness.get("predict_ready"), "run/readiness/predict_ready")
        if readiness.get("predict_ready") is True and (
            self.evaluation.readiness.get("predict_ready") is not True
        ):
            _FAIL("E-STATE-001", "run/readiness/predict_ready",
                  "true only when the held-out evaluation is predict-ready", True)
        _boolean(self.network_access, "run/network_access")
        if self.network_access:
            _FAIL("E-SCHEMA-001", "run/network_access", False, True)
        claims = tuple(_text(item, "run/disabled_claims") for item in self.disabled_claims)
        if claims != DISABLED_CLAIMS:
            _FAIL("E-CLAIM-001", "run/disabled_claims",
                  list(DISABLED_CLAIMS), list(claims))
        object.__setattr__(self, "readiness", readiness)
        object.__setattr__(self, "disabled_claims", claims)
        object.__setattr__(self, "notes", tuple(_text(item, "run/notes")
                                               for item in self.notes))
        _bind_digest(self, self.to_dict(), "run/digest")

    @property
    def predict_ready(self) -> bool:
        return self.readiness.get("predict_ready") is True

    @property
    def mechanism_claim_ready(self) -> bool:
        return self.readiness.get("mechanism_claim_ready") is True

    @property
    def causal_claim_ready(self) -> bool:
        return self.readiness.get("causal_claim_ready") is True

    @property
    def absolute_claim_ready(self) -> bool:
        return self.readiness.get("absolute_claim_ready") is True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_fixture_id": self.dataset_fixture_id,
            "dataset_source_kind": self.dataset_source_kind,
            "dataset_digest": self.dataset_digest,
            "split_scheme": self.split_scheme,
            "split_seed": self.split_seed,
            "split_digest": self.split_digest,
            "fold_index": self.fold_index,
            "view": self.view,
            "seed": self.seed,
            "model_digest": self.model_digest,
            "evaluation": self.evaluation.to_dict(),
            "ablation": self.ablation.to_dict(),
            "readiness": dict(self.readiness),
            "disabled_claims": list(self.disabled_claims),
            "network_access": self.network_access,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Numerical fitting helpers


def _standardise(
    values: np.ndarray, means: np.ndarray, scales: np.ndarray,
) -> np.ndarray:
    scaled = (values - means) / scales
    return np.where(np.isfinite(scaled), scaled, 0.0)


def _fit_pca(
    standardised: np.ndarray, n_components: int,
) -> tuple[np.ndarray, tuple[tuple[float, ...], ...], tuple[float, ...], tuple[str, ...]]:
    centering = standardised.mean(axis=0)
    centred = standardised - centering
    total = float(np.sum(centred * centred))
    notes: list[str] = []
    if total <= 1e-18:
        size = int(min(n_components, centred.shape[1]))
        components = np.eye(centred.shape[1], dtype=np.float64)[:size]
        explained = np.zeros(size, dtype=np.float64)
        notes.append("pca_variance_fallback_identity_components")
        return centering, tuple(tuple(float(v) for v in row) for row in components), (
            tuple(float(v) for v in explained)
        ), tuple(notes)
    _, singular_values, right = np.linalg.svd(centred, full_matrices=False)
    variance = singular_values * singular_values
    size = int(min(n_components, singular_values.size))
    components = np.array(right[:size], dtype=np.float64, copy=True)
    # Canonical sign: the largest-absolute loading of each component is positive.
    for row in components:
        index = int(np.argmax(np.abs(row)))
        if row[index] < 0.0:
            row *= -1.0
    explained = variance[:size] / max(total, 1e-18)
    if total > 0.0 and variance.sum() > 0.0:
        explained = variance[:size] / float(variance.sum())
    return (
        centering,
        tuple(tuple(float(value) for value in row) for row in components),
        tuple(float(value) for value in explained),
        tuple(notes),
    )


def _ridge_fit(
    scores: np.ndarray, labels: np.ndarray, alpha: float,
) -> tuple[tuple[float, ...], float, float]:
    latent_means = scores.mean(axis=0)
    centred = scores - latent_means
    label_mean = float(labels.mean())
    dimension = centred.shape[1]
    gram = centred.T @ centred + alpha * np.eye(dimension)
    rhs = centred.T @ (labels - label_mean)
    try:
        coefficients = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:  # pragma: no cover - alpha > 0 keeps it regular
        coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    predicted = label_mean + centred @ coefficients
    residual = labels - predicted
    sigma = float(math.sqrt(float(np.sum(residual * residual)) / max(labels.size - 2, 1)))
    return tuple(float(value) for value in coefficients), label_mean, sigma


def _logistic_fit(
    scores: np.ndarray, labels: np.ndarray, alpha: float,
) -> tuple[tuple[float, ...], float]:
    latent_means = scores.mean(axis=0)
    centred = scores - latent_means
    dimension = centred.shape[1]
    weights = np.zeros(dimension, dtype=np.float64)
    prevalence = float(np.mean(labels))
    prevalence = min(max(prevalence, 1e-6), 1.0 - 1e-6)
    intercept = float(math.log(prevalence / (1.0 - prevalence)))
    for _ in range(200):
        probabilities = _sigmoid(centred @ weights + intercept)
        curvature = np.clip(probabilities * (1.0 - probabilities), 1e-6, None)
        gradient_weights = centred.T @ (probabilities - labels) + alpha * weights
        gradient_intercept = float(np.sum(probabilities - labels))
        hessian = centred.T @ (centred * curvature[:, None]) + alpha * np.eye(dimension)
        try:
            weight_step = np.linalg.solve(hessian, gradient_weights)
        except np.linalg.LinAlgError:  # pragma: no cover - alpha > 0 keeps it regular
            weight_step = np.linalg.lstsq(hessian, gradient_weights, rcond=None)[0]
        intercept_step = gradient_intercept / max(float(np.sum(curvature)), 1e-9)
        weights -= weight_step
        intercept -= intercept_step
        largest = float(np.max(np.abs(weight_step))) if dimension else 0.0
        if max(largest, abs(intercept_step)) < 1e-9:
            break
    return tuple(float(value) for value in weights), float(intercept)


# ---------------------------------------------------------------------------
# Public training, prediction and leakage APIs


def _validate_dataset(dataset: Any) -> MultiOmicsDataset:
    if not isinstance(dataset, MultiOmicsDataset):
        _FAIL("E-SCHEMA-001", "dataset", "a MultiOmicsDataset", type(dataset).__name__)
    return dataset


def _validate_plan(plan: Any) -> SplitPlan:
    if not isinstance(plan, SplitPlan):
        _FAIL("E-SCHEMA-001", "plan", "a SplitPlan", type(plan).__name__)
    return plan


def _validate_model(model: Any) -> CellStateModel:
    if not isinstance(model, CellStateModel):
        _FAIL("E-SCHEMA-001", "model", "a CellStateModel", type(model).__name__)
    return model


def _validate_training_parameters(
    seed: Any, n_components: Any, ridge_alpha: Any, n_top_genes: Any,
    min_observed_fraction: Any, model_kind: Any,
) -> tuple[int, int, float, int, float, str]:
    seed = _integer(seed, "fit/seed")
    n_components = _integer(n_components, "fit/n_components", minimum=1)
    alpha = _real(ridge_alpha, "fit/ridge_alpha")
    if alpha <= 0.0:
        _FAIL("E-NUM-001", "fit/ridge_alpha", "a strictly positive value", alpha)
    n_top_genes = _integer(n_top_genes, "fit/n_top_genes", minimum=1)
    fraction = _real(min_observed_fraction, "fit/min_observed_fraction")
    if not 0.0 < fraction <= 1.0:
        _FAIL("E-NUM-001", "fit/min_observed_fraction", "a value in (0, 1]", fraction)
    _text(model_kind, "fit/model_kind")
    if model_kind not in MODEL_KINDS:
        _FAIL("E-SCHEMA-001", "fit/model_kind", list(MODEL_KINDS), model_kind)
    return seed, n_components, alpha, n_top_genes, fraction, model_kind


def train_model(
    dataset: MultiOmicsDataset,
    plan: SplitPlan,
    *,
    fold_index: int = 0,
    view: str = DEFAULT_VIEW,
    seed: int = DEFAULT_SEED,
    n_components: int = DEFAULT_N_COMPONENTS,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    n_top_genes: int = DEFAULT_N_TOP_GENES,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    model_kind: str = "pca_ridge",
) -> CellStateModel:
    """Fit the train-fold-only cell-state model for one view and one fold.

    All feature selection, standardisation, missing-value handling and the PCA
    basis are computed from the fold's training cell lines only.  A model is
    refused when the fold cannot support a fit (too few training cell lines or
    response labels, no observed feature, degenerate labels), when the plan and
    dataset digests do not bind, or when the grouped split leaks.
    """

    dataset = _validate_dataset(dataset)
    plan = _validate_plan(plan)
    seed, n_components, alpha, n_top_genes, fraction, model_kind = (
        _validate_training_parameters(
            seed, n_components, ridge_alpha, n_top_genes, min_observed_fraction, model_kind,
        )
    )
    _text(view, "fit/view")
    if view not in VIEW_NAMES:
        _FAIL("E-SCHEMA-001", "fit/view", list(VIEW_NAMES), view)
    fold_index = _integer(fold_index, "fit/fold_index")
    if fold_index >= len(plan.folds):
        _FAIL("E-NUM-001", "fit/fold_index", f"a declared fold index < {len(plan.folds)}",
              fold_index)
    if plan.dataset_digest != dataset.digest:
        _FAIL("E-REF-001", "fit/plan/dataset_digest", dataset.digest, plan.dataset_digest,
              remedy="Rebuild the split plan for the current dataset digest.")
    issues = check_split_leakage(dataset, plan)
    if issues:
        _FAIL("E-SPLIT-001", "fit/plan", "a leakage-free grouped split plan", list(issues),
              remedy="Grouped splits keep every drug of one cell line on one side.")
    fold = plan.fold(fold_index)
    training = fold.training_cell_lines
    holdout = fold.holdout_cell_lines
    if len(training) < MIN_TRAIN_CELL_LINES:
        _FAIL("E-NUM-001", "fit/training_cell_lines",
              f"at least {MIN_TRAIN_CELL_LINES} training cell lines", len(training),
              remedy="Increase the training side or reduce the held-out fraction.")
    training_rows = tuple(
        index for index in fold.training_response_rows
        if dataset.drug_response[index].response_value is not None
    )
    if len(training_rows) < MIN_TRAIN_LABELS:
        _FAIL("E-NUM-001", "fit/training_response_rows",
              f"at least {MIN_TRAIN_LABELS} observed training response labels",
              len(training_rows),
              remedy="The training fold has too few observed response labels to fit.")
    views = build_views(
        dataset,
        training,
        n_top_genes=n_top_genes,
        min_observed_fraction=fraction,
        views=(view,),
    )
    feature_view = views[view]
    if not views.fold_safe or views.training_cell_lines != training:
        _FAIL("E-SPLIT-001", "fit/views", "a fold-safe view selection on the training side",
              {"fold_safe": views.fold_safe, "training": views.training_cell_lines})
    feature_names = tuple(feature_view.features)
    line_index = {model_id: position for position, model_id in enumerate(feature_view.cell_lines)}
    training_positions = np.asarray([line_index[model_id] for model_id in training],
                                    dtype=np.int64)
    matrix = np.asarray(feature_view.values, dtype=np.float64)
    train_matrix = matrix[training_positions]
    observed_counts = np.isfinite(train_matrix).sum(axis=0)
    keep = observed_counts > 0
    excluded = tuple(
        (name, "all_missing_in_training_fold")
        for name, keep_flag in zip(feature_names, keep, strict=True)
        if not keep_flag
    )
    if int(keep.sum()) < 1:
        _FAIL("E-NUM-001", "fit/features",
              "at least one feature observed in the training fold", 0,
              remedy="Partial-data ablation refuses a view with no train-fold signal.")
    kept_names = tuple(name for name, keep_flag in zip(feature_names, keep, strict=True)
                       if keep_flag)
    observed = train_matrix[:, keep]
    means = np.nanmean(observed, axis=0)
    scales = np.nanstd(observed, axis=0)
    scales = np.where(scales > 0.0, scales, 1.0)
    missing_counts = tuple(int(value) for value in (observed.size - np.isfinite(observed).sum(0)))
    standardised = _standardise(observed, means, scales)
    pca_centering, component_rows, explained, pca_notes = _fit_pca(
        standardised, n_components
    )
    components = np.asarray(component_rows, dtype=np.float64)
    scores = (standardised - pca_centering) @ components.T
    response_rows = tuple(dataset.drug_response[index] for index in training_rows)
    training_position = {model_id: position for position, model_id in enumerate(training)}
    drug_labels: dict[str, list[tuple[int, float]]] = {}
    for record in response_rows:
        if record.response_value is None:  # pragma: no cover - filtered above
            continue
        cell_position = training_position[record.cell_line]
        drug_labels.setdefault(record.drug, []).append(
            (cell_position, float(record.response_value))
        )
    all_drugs = tuple(sorted({record.drug for record in dataset.drug_response}))
    skipped: list[tuple[str, str]] = []
    heads: dict[str, DrugResponseHead] = {}
    lower_is_more_sensitive = dataset.response_direction == "lower_is_more_sensitive"
    binary_definition = (
        "sensitive_if_response_at_or_below_training_fold_drug_median"
        if lower_is_more_sensitive
        else "sensitive_if_response_at_or_above_training_fold_drug_median"
    )
    for drug in all_drugs:
        entries = drug_labels.get(drug, [])
        if not entries:
            skipped.append((drug, "no_observed_training_label_in_fold"))
            continue
        positions = np.asarray([entry[0] for entry in entries], dtype=np.int64)
        labels = np.asarray([entry[1] for entry in entries], dtype=np.float64)
        drug_scores = scores[positions]
        label_mean = float(labels.mean())
        label_std = float(labels.std(ddof=0)) if labels.size > 1 else 0.0
        if labels.size < MIN_DRUG_LABELS:
            head = DrugResponseHead(
                drug=drug,
                n_training_rows=int(labels.size),
                label_mean=label_mean,
                label_std=label_std,
                latent_means=tuple(0.0 for _ in range(components.shape[0])),
                coefficients=tuple(0.0 for _ in range(components.shape[0])),
                intercept=label_mean,
                residual_sigma=label_std,
                status="mean_fallback",
                binary_definition="unavailable_insufficient_training_labels",
                binary_threshold=None,
                binary_latent_means=(),
                binary_coefficients=(),
                binary_intercept=None,
                binary_prevalence=None,
                binary_n_positive=0,
                binary_n_negative=0,
                binary_note="fewer than the declared minimum per-drug training labels",
            )
            heads[drug] = head
            continue
        coefficients, intercept, sigma = _ridge_fit(drug_scores, labels, alpha)
        threshold = float(np.median(labels))
        if lower_is_more_sensitive:
            sensitive = (labels <= threshold).astype(np.int64)
        else:
            sensitive = (labels >= threshold).astype(np.int64)
        positive = int(sensitive.sum())
        negative = int(sensitive.size - positive)
        binary_threshold: float | None
        binary_coefficients: tuple[float, ...] = ()
        binary_intercept: float | None = None
        binary_prevalence: float | None = None
        binary_note = "l2_logistic_on_train_fold_pca_scores"
        if min(positive, negative) < MIN_BINARY_CLASS_COUNT:
            binary_threshold = None
            binary_note = "unavailable_single_class_in_training_fold"
        else:
            binary_threshold = threshold
            binary_coefficients, binary_intercept = _logistic_fit(
                drug_scores, sensitive.astype(np.float64), alpha
            )
            binary_prevalence = positive / int(sensitive.size)
        heads[drug] = DrugResponseHead(
            drug=drug,
            n_training_rows=int(labels.size),
            label_mean=label_mean,
            label_std=label_std,
            latent_means=tuple(float(value) for value in drug_scores.mean(axis=0)),
            coefficients=coefficients,
            intercept=intercept,
            residual_sigma=sigma,
            status="ridge",
            binary_definition=binary_definition,
            binary_threshold=binary_threshold,
            binary_latent_means=tuple(float(value) for value in drug_scores.mean(axis=0)),
            binary_coefficients=binary_coefficients,
            binary_intercept=binary_intercept,
            binary_prevalence=binary_prevalence,
            binary_n_positive=positive,
            binary_n_negative=negative,
            binary_note=binary_note,
        )
    if not heads:
        _FAIL("E-NUM-001", "fit/drug_heads",
              "at least one drug with observed training response labels", 0,
              remedy="No drug can be predicted from this training fold.")
    notes = [
        "train-fold-only feature selection, mean imputation and standardisation",
        "pca latent factor fitted on the training cell lines only",
        "per-drug ridge heads on the latent scores",
        "binary head threshold is the training-fold per-drug median",
    ]
    notes.extend(pca_notes)
    if excluded:
        notes.append(f"excluded {len(excluded)} feature(s) entirely missing in the fold")
    if skipped:
        notes.append(f"skipped {len(skipped)} drug(s) without training labels")
    return CellStateModel(
        schema=MODEL_SCHEMA,
        dataset_digest=dataset.digest,
        fixture_id=dataset.fixture_id,
        view=view,
        model_kind=model_kind,
        representation=REPRESENTATION_ID,
        seed=seed,
        split_scheme=plan.scheme,
        split_seed=plan.seed,
        split_digest=plan.digest,
        fold_index=fold_index,
        training_cell_lines=training,
        holdout_cell_lines=holdout,
        views_digest=feature_view.digest,
        fold_safe=True,
        n_top_genes=n_top_genes,
        min_observed_fraction=fraction,
        feature_names=kept_names,
        excluded_features=excluded,
        feature_means=tuple(float(value) for value in means),
        feature_scales=tuple(float(value) for value in scales),
        training_missing_counts=missing_counts,
        pca_centering=tuple(float(value) for value in pca_centering),
        components=component_rows,
        explained_variance_ratio=explained,
        n_components=int(components.shape[0]),
        ridge_alpha=alpha,
        training_label_count=len(training_rows),
        drug_heads=heads,
        skipped_drugs=tuple(skipped),
        notes=tuple(notes),
    )


def _transform(
    model: CellStateModel, dataset: MultiOmicsDataset, cell_lines: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return latent scores and the rows' regression predictions in view order."""

    if isinstance(cell_lines, (str, bytes)) or not isinstance(cell_lines, Sequence):
        _FAIL("E-SCHEMA-001", "predict/cell_lines", "an ordered sequence of model ids",
              _brief(cell_lines))
    requested = tuple(cell_lines)
    if not requested:
        _FAIL("E-NUM-001", "predict/cell_lines", "at least one cell line", 0)
    for model_id in requested:
        _text(model_id, "predict/cell_lines", pattern=_MODEL_ID)
    if requested != tuple(sorted(set(requested))):
        _FAIL("E-SCHEMA-001", "predict/cell_lines", "unique ascending model ids", requested)
    unknown = set(requested) - set(dataset.cell_line_ids)
    if unknown:
        _FAIL("E-MAP-001", "predict/cell_lines", "declared cell lines", sorted(unknown))
    views = build_views(
        dataset,
        model.training_cell_lines,
        n_top_genes=model.n_top_genes,
        min_observed_fraction=model.min_observed_fraction,
        views=(model.view,),
    )
    feature_view = views[model.view]
    if not views.fold_safe or views.training_cell_lines != model.training_cell_lines:
        _FAIL("E-SPLIT-001", "predict/views", "a fold-safe view selection on the training side",
              {"fold_safe": views.fold_safe, "training": views.training_cell_lines})
    if feature_view.digest != model.views_digest:
        _FAIL("E-REF-001", "predict/views_digest", model.views_digest, feature_view.digest,
              remedy="The dataset or feature selection drifted from the fitted model.")
    feature_index = {name: position for position, name in enumerate(feature_view.features)}
    missing = [name for name in model.feature_names if name not in feature_index]
    if missing:  # pragma: no cover - guarded by the view digest above
        _FAIL("E-REF-001", "predict/feature_names", "features of the fitted view", missing)
    kept = np.asarray([feature_index[name] for name in model.feature_names], dtype=np.int64)
    line_index = {model_id: position for position, model_id in enumerate(feature_view.cell_lines)}
    positions = np.asarray([line_index[model_id] for model_id in requested], dtype=np.int64)
    raw = np.asarray(feature_view.values, dtype=np.float64)[np.ix_(positions, kept)]
    means = np.asarray(model.feature_means, dtype=np.float64)
    scales = np.asarray(model.feature_scales, dtype=np.float64)
    standardised = _standardise(raw, means, scales)
    centering = np.asarray(model.pca_centering, dtype=np.float64)
    components = np.asarray(model.components, dtype=np.float64)
    return (standardised - centering) @ components.T


def predict(
    model: CellStateModel,
    dataset: MultiOmicsDataset,
    cell_lines: Sequence[str] | None = None,
    *,
    interval_level: float = DEFAULT_PREDICTION_INTERVAL_LEVEL,
) -> PredictionSet:
    """Predict every fitted drug for ``cell_lines`` (default: declared holdout).

    ``predict_ready`` is true only when the requested cell lines are a subset of
    the model's declared held-out cell lines; training-side or undeclared cell
    lines are diagnostics and never readiness evidence.
    """

    model = _validate_model(model)
    dataset = _validate_dataset(dataset)
    if model.dataset_digest != dataset.digest:
        _FAIL("E-REF-001", "predict/dataset_digest", model.dataset_digest, dataset.digest,
              remedy="Predictions bind to the dataset digest the model was fitted on.")
    level = _real(interval_level, "predict/interval_level")
    if not 0.0 < level < 1.0:
        _FAIL("E-NUM-001", "predict/interval_level", "a value in (0, 1)", level)
    requested = model.holdout_cell_lines if cell_lines is None else tuple(cell_lines)
    scores = _transform(model, dataset, requested)
    z_value = _normal_quantile(0.5 + level / 2.0)
    training_set = set(model.training_cell_lines)
    holdout_set = set(model.holdout_cell_lines)
    if set(requested) <= holdout_set:
        scope = "declared_holdout"
    elif set(requested) <= training_set:
        scope = "training_side"
    else:
        scope = "undeclared"
    drugs = tuple(sorted(model.drug_heads))
    rows: list[PredictionRecord] = []
    for row, model_id in enumerate(requested):
        latent = scores[row]
        for drug in drugs:
            head = model.drug_heads[drug]
            coefficients = np.asarray(head.coefficients, dtype=np.float64)
            prediction = float(
                head.intercept + (latent - np.asarray(head.latent_means)) @ coefficients
            )
            sigma = head.residual_sigma
            probability: float | None = None
            label: bool | None = None
            if head.binary_available:
                binary_coefficients = np.asarray(head.binary_coefficients, dtype=np.float64)
                binary_latent = latent - np.asarray(head.binary_latent_means)
                logit = float(binary_latent @ binary_coefficients + head.binary_intercept)
                probability = float(_sigmoid(np.asarray(logit)))
                label = bool(probability >= 0.5)
            rows.append(
                PredictionRecord(
                    cell_line=model_id,
                    drug=drug,
                    predicted_response=prediction,
                    interval_lower=prediction - z_value * sigma,
                    interval_upper=prediction + z_value * sigma,
                    interval_level=level,
                    sensitive_probability=probability,
                    sensitive_label=label,
                    binary_threshold=head.binary_threshold,
                )
            )
    readiness = MappingProxyType(
        {
            "predict_ready": scope == "declared_holdout",
            "predict_scope": scope,
            "scope_cell_lines": list(requested),
            "mechanism_claim_ready": False,
            "causal_claim_ready": False,
            "absolute_claim_ready": False,
            "disabled_claims": list(DISABLED_CLAIMS),
        }
    )
    return PredictionSet(
        schema=PREDICTION_SCHEMA,
        dataset_digest=dataset.digest,
        model_digest=model.digest,
        view=model.view,
        cell_lines=requested,
        drugs=drugs,
        scope=scope,
        predict_ready=scope == "declared_holdout",
        readiness=readiness,
        rows=tuple(rows),
    )


def predict_holdout(
    model: CellStateModel,
    dataset: MultiOmicsDataset,
    *,
    interval_level: float = DEFAULT_PREDICTION_INTERVAL_LEVEL,
) -> PredictionSet:
    """Predict only the declared held-out cell lines of a fitted model."""

    model = _validate_model(model)
    return predict(model, dataset, model.holdout_cell_lines,
                   interval_level=interval_level)


def check_model_leakage(
    model: CellStateModel,
    dataset: MultiOmicsDataset,
    plan: SplitPlan,
    *,
    fold_index: int | None = None,
) -> tuple[str, ...]:
    """Return stable leakage/binding issue strings; an empty tuple means clean."""

    model = _validate_model(model)
    dataset = _validate_dataset(dataset)
    plan = _validate_plan(plan)
    index = model.fold_index if fold_index is None else _integer(
        fold_index, "leakage/fold_index"
    )
    issues: list[str] = []
    if model.dataset_digest != dataset.digest:
        issues.append("dataset_digest_mismatch")
    if model.fixture_id != dataset.fixture_id:
        issues.append("dataset_fixture_mismatch")
    if plan.digest != model.split_digest:
        issues.append("split_plan_digest_mismatch")
    if plan.dataset_digest != dataset.digest:
        issues.append("split_plan_dataset_digest_mismatch")
    if plan.cell_lines != dataset.cell_line_ids:
        issues.append("split_plan_cell_lines_mismatch")
    if index < 0 or index >= len(plan.folds):
        issues.append("fold_index_out_of_range")
        return tuple(issues)
    fold = plan.fold(index)
    if fold.training_cell_lines != model.training_cell_lines:
        issues.append("fold_training_cell_lines_mismatch")
    if fold.holdout_cell_lines != model.holdout_cell_lines:
        issues.append("fold_holdout_cell_lines_mismatch")
    if set(model.training_cell_lines) & set(model.holdout_cell_lines):
        issues.append("training_holdout_cell_line_overlap")
    issues.extend(f"split_leakage:{issue}" for issue in check_split_leakage(dataset, plan))
    try:
        views = build_views(
            dataset,
            model.training_cell_lines,
            n_top_genes=model.n_top_genes,
            min_observed_fraction=model.min_observed_fraction,
            views=(model.view,),
        )
    except ContractError as error:  # pragma: no cover - defensive
        issues.append(f"view_rebuild_refused:{error.report.errors[0].code}")
    else:
        if views[model.view].digest != model.views_digest:
            issues.append("view_digest_mismatch")
    return tuple(issues)


# ---------------------------------------------------------------------------
# Held-out evaluation


def _training_baselines(
    model: CellStateModel,
    dataset: MultiOmicsDataset,
    fold: Any,
    scored_rows: Sequence[int],
    seed: int,
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """Fit the declared training-fold baselines for the scored held-out rows.

    The returned arrays are aligned with ``scored_rows`` (one prediction per
    scored held-out response row); every statistic is a training-fold statistic.
    """

    training_rows = [
        index for index in fold.training_response_rows
        if dataset.drug_response[index].response_value is not None
    ]
    if not training_rows:  # pragma: no cover - guarded by train_model
        _FAIL("E-NUM-001", "evaluation/training_response_rows",
              "at least one observed training response label", 0)
    labels = np.asarray(
        [dataset.drug_response[index].response_value for index in training_rows],
        dtype=np.float64,
    )
    training_drugs = np.asarray(
        [dataset.drug_response[index].drug for index in training_rows]
    )
    profiles = dataset.cell_line_map
    training_tissues = np.asarray(
        [profiles[dataset.drug_response[index].cell_line].tissue
         for index in training_rows]
    )
    global_mean = float(labels.mean())
    drug_means: dict[str, float] = {}
    for drug in sorted(set(training_drugs.tolist())):
        drug_means[str(drug)] = float(labels[training_drugs == drug].mean())
    tissue_means: dict[str, float] = {}
    for tissue in sorted(set(training_tissues.tolist())):
        tissue_means[str(tissue)] = float(labels[training_tissues == tissue].mean())
    tissue_view = build_views(
        dataset, model.training_cell_lines, views=("tissue_baseline",)
    )["tissue_baseline"]
    tissue_line_index = {
        model_id: position for position, model_id in enumerate(tissue_view.cell_lines)
    }
    tissue_features = np.asarray(tissue_view.values, dtype=np.float64)
    training_positions = np.asarray(
        [tissue_line_index[dataset.drug_response[index].cell_line]
         for index in training_rows],
        dtype=np.int64,
    )
    tissue_matrix = tissue_features[training_positions]
    tissue_coefficients, tissue_intercept, _ = _ridge_fit(
        tissue_matrix, labels, model.ridge_alpha
    )
    tissue_latent_means = tissue_matrix.mean(axis=0)
    tissue_coefficient_array = np.asarray(tissue_coefficients, dtype=np.float64)
    scored = tuple(int(row) for row in scored_rows)
    scored_offline = np.asarray(
        [dataset.drug_response[row].drug for row in scored], dtype=object
    )
    scored_cell_lines = tuple(dataset.drug_response[row].cell_line for row in scored)
    scored_tissues = tuple(profiles[model_id].tissue for model_id in scored_cell_lines)
    notes: list[str] = []
    fallback = int(sum(tissue not in tissue_means for tissue in scored_tissues))
    if fallback:
        notes.append(f"tissue_mean fallback to global mean for {fallback} scored row(s)")
    predictions: dict[str, np.ndarray] = {}
    predictions["global_mean"] = np.full(len(scored), global_mean, dtype=np.float64)
    predictions["drug_mean"] = np.asarray(
        [drug_means.get(str(drug), global_mean) for drug in scored_offline],
        dtype=np.float64,
    )
    predictions["tissue_mean"] = np.asarray(
        [tissue_means.get(tissue, global_mean) for tissue in scored_tissues],
        dtype=np.float64,
    )
    scored_positions = np.asarray(
        [tissue_line_index[model_id] for model_id in scored_cell_lines], dtype=np.int64
    )
    predictions["tissue_only"] = (
        tissue_intercept
        + (tissue_features[scored_positions] - tissue_latent_means)
        @ tissue_coefficient_array
    )
    generator = _generator(seed, _DOMAIN_RANDOM_BASELINE)
    draws = generator.integers(0, labels.size, size=len(scored))
    predictions["random"] = labels[draws]
    return predictions, tuple(notes)


def _readiness_mapping(predict_ready: bool, scope_cell_lines: Sequence[str]) -> Mapping[str, Any]:
    return MappingProxyType(
        {
            "predict_ready": bool(predict_ready),
            "predict_scope": "declared_cell_line_grouped_holdout",
            "scope_cell_lines": list(scope_cell_lines),
            "mechanism_claim_ready": False,
            "causal_claim_ready": False,
            "absolute_claim_ready": False,
            "disabled_claims": list(DISABLED_CLAIMS),
        }
    )


def _bootstrap_metric_intervals(
    observed: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
    sensitive: np.ndarray,
    cell_lines: Sequence[str],
    generator: np.random.Generator,
    resamples: int,
    confidence: float,
) -> tuple[dict[str, BootstrapInterval], dict[str, BootstrapInterval]]:
    if resamples <= 0 or observed.size == 0:
        empty = {
            name: BootstrapInterval(confidence, 0, 0, None, None)
            for name in (
                "rmse", "mae", "pearson", "spearman", "calibration_slope",
                "auroc", "auprc",
            )
        }
        return empty, empty
    unique, positions = _line_positions(cell_lines)
    samples: dict[str, list[float | None]] = {
        name: [] for name in (
            "rmse", "mae", "pearson", "spearman", "calibration_slope",
            "auroc", "auprc",
        )
    }
    binary_available = np.isfinite(probabilities)
    for _ in range(resamples):
        index = _sample_row_indices(unique, positions, generator)
        stats = _regression_stats(observed[index], predicted[index])
        for name in ("rmse", "mae", "pearson", "spearman", "calibration_slope"):
            samples[name].append(stats[name])  # type: ignore[arg-type]
        binary_index = index[binary_available[index]]
        if binary_index.size >= 2:
            binary = _binary_stats(
                sensitive[binary_index], probabilities[binary_index]
            )
            if binary["auroc"] is not None:
                samples["auroc"].append(binary["auroc"])  # type: ignore[arg-type]
            if binary["auprc"] is not None:
                samples["auprc"].append(binary["auprc"])  # type: ignore[arg-type]
    regression = {
        name: _interval(samples[name], confidence, resamples)
        for name in ("rmse", "mae", "pearson", "spearman", "calibration_slope")
    }
    binary_intervals = {
        name: _interval(samples[name], confidence, resamples)
        for name in ("auroc", "auprc")
    }
    return regression, binary_intervals


def _bootstrap_baseline_deltas(
    observed: np.ndarray,
    predicted: np.ndarray,
    baselines: Mapping[str, np.ndarray],
    cell_lines: Sequence[str],
    generator: np.random.Generator,
    resamples: int,
    confidence: float,
) -> dict[str, dict[str, BootstrapInterval]]:
    names = ("rmse", "spearman")
    if resamples <= 0 or observed.size == 0:
        return {
            baseline: {
                name: BootstrapInterval(confidence, 0, 0, None, None) for name in names
            }
            for baseline in baselines
        }
    unique, positions = _line_positions(cell_lines)
    samples: dict[str, dict[str, list[float | None]]] = {
        baseline: {name: [] for name in names} for baseline in baselines
    }
    for _ in range(resamples):
        index = _sample_row_indices(unique, positions, generator)
        model_stats = _regression_stats(observed[index], predicted[index])
        for baseline, baseline_predictions in baselines.items():
            baseline_stats = _regression_stats(observed[index], baseline_predictions[index])
            for name in names:
                model_value = model_stats[name]
                baseline_value = baseline_stats[name]
                if model_value is None or baseline_value is None:
                    samples[baseline][name].append(None)
                else:
                    samples[baseline][name].append(
                        float(model_value) - float(baseline_value)
                    )
    return {
        baseline: {
            name: _interval(samples[baseline][name], confidence, resamples)
            for name in names
        }
        for baseline in baselines
    }


def _metric_summary(
    stats: Mapping[str, float | int | None],
    n_cell_lines: int,
    intervals: Mapping[str, BootstrapInterval] | None = None,
) -> MetricSummary:
    return MetricSummary(
        n=int(stats["n"]),
        n_cell_lines=int(n_cell_lines),
        rmse=stats["rmse"],  # type: ignore[arg-type]
        mae=stats["mae"],  # type: ignore[arg-type]
        pearson=stats["pearson"],  # type: ignore[arg-type]
        spearman=stats["spearman"],  # type: ignore[arg-type]
        calibration_slope=stats["calibration_slope"],  # type: ignore[arg-type]
        calibration_intercept=stats["calibration_intercept"],  # type: ignore[arg-type]
        mean_error=stats["mean_error"],  # type: ignore[arg-type]
        intervals={} if intervals is None else intervals,
    )


def _binary_summary(
    stats: Mapping[str, float | int | None],
    definition: str,
    intervals: Mapping[str, BootstrapInterval] | None = None,
) -> BinaryMetrics:
    return BinaryMetrics(
        n=int(stats["n"]),
        n_positive=int(stats["n_positive"]),
        n_negative=int(stats["n_negative"]),
        prevalence=stats["prevalence"],  # type: ignore[arg-type]
        auroc=stats["auroc"],  # type: ignore[arg-type]
        auprc=stats["auprc"],  # type: ignore[arg-type]
        prevalence_auprc=stats["prevalence_auprc"],  # type: ignore[arg-type]
        brier=stats["brier"],  # type: ignore[arg-type]
        definition=definition,
        intervals={} if intervals is None else intervals,
    )


def _empty_metric_summary(n: int, n_cell_lines: int) -> MetricSummary:
    return MetricSummary(
        n=n,
        n_cell_lines=n_cell_lines,
        rmse=None,
        mae=None,
        pearson=None,
        spearman=None,
        calibration_slope=None,
        calibration_intercept=None,
        mean_error=None,
        intervals={},
    )


def evaluate_holdout(
    model: CellStateModel,
    dataset: MultiOmicsDataset,
    plan: SplitPlan,
    *,
    fold_index: int | None = None,
    seed: int | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    binary: bool = True,
    per_drug: bool = True,
) -> HoldoutEvaluation:
    """Evaluate a fitted model on its declared cell-line-grouped holdout fold.

    Dataset/plan/model binding and grouped-split leakage are hard errors
    (``E-REF-001``/``E-SPLIT-001``).  A bound but too-small holdout is an
    explicit ``NOT_TESTABLE`` result with no point estimate, never an exception.
    Bootstrap intervals resample cell lines (not rows) so the grouped design is
    preserved.
    """

    model = _validate_model(model)
    dataset = _validate_dataset(dataset)
    plan = _validate_plan(plan)
    if fold_index is None:
        index = model.fold_index
    else:
        index = _integer(fold_index, "evaluation/fold_index")
    seed = model.seed if seed is None else _integer(seed, "evaluation/seed")
    resamples = _integer(bootstrap_resamples, "evaluation/bootstrap_resamples")
    if resamples > MAX_BOOTSTRAP_RESAMPLES:
        _FAIL("E-NUM-001", "evaluation/bootstrap_resamples",
              f"at most {MAX_BOOTSTRAP_RESAMPLES}", resamples)
    confidence = _real(confidence_level, "evaluation/confidence_level")
    if not 0.0 < confidence < 1.0:
        _FAIL("E-NUM-001", "evaluation/confidence_level", "a value in (0, 1)", confidence)
    _boolean(binary, "evaluation/binary")
    _boolean(per_drug, "evaluation/per_drug")
    leakage = check_model_leakage(model, dataset, plan, fold_index=index)
    if leakage:
        digest_issues = tuple(
            issue for issue in leakage
            if issue in {
                "dataset_digest_mismatch",
                "split_plan_digest_mismatch",
                "split_plan_dataset_digest_mismatch",
                "view_digest_mismatch",
            }
        )
        code = "E-REF-001" if digest_issues else "E-SPLIT-001"
        _FAIL(code, "evaluation/leakage",
              "a model/dataset/split binding without grouped leakage", list(leakage),
              remedy="Refit the model for this dataset/split; never evaluate on training rows.")
    fold = plan.fold(index)
    holdout_rows = fold.holdout_response_rows
    observed_rows = tuple(
        row for row in holdout_rows if dataset.drug_response[row].response_value is not None
    )
    missing_rows = len(holdout_rows) - len(observed_rows)
    scores = _transform(model, dataset, model.holdout_cell_lines)
    drugs = tuple(sorted(model.drug_heads))
    prediction_index = {
        (model_id, drug): (line, drug_position)
        for line, model_id in enumerate(model.holdout_cell_lines)
        for drug_position, drug in enumerate(drugs)
    }
    unpredicted = 0
    scored_cell_lines: list[str] = []
    scored_drugs: list[str] = []
    observed_values: list[float] = []
    predicted_values: list[float] = []
    lower_values: list[float] = []
    upper_values: list[float] = []
    probabilities: list[float] = []
    sensitive: list[int] = []
    scored_row_indices: list[int] = []
    z_value = _normal_quantile(0.5 + DEFAULT_PREDICTION_INTERVAL_LEVEL / 2.0)
    for row in observed_rows:
        record = dataset.drug_response[row]
        key = (record.cell_line, record.drug)
        if key not in prediction_index:
            unpredicted += 1
            continue
        line, _drug_position = prediction_index[key]
        latent = scores[line]
        head = model.drug_heads[record.drug]
        coefficients = np.asarray(head.coefficients, dtype=np.float64)
        prediction = float(
            head.intercept + (latent - np.asarray(head.latent_means)) @ coefficients
        )
        probability: float | None = None
        label: int | None = None
        if binary and head.binary_available:
            binary_coefficients = np.asarray(head.binary_coefficients, dtype=np.float64)
            logit = float(
                (latent - np.asarray(head.binary_latent_means)) @ binary_coefficients
                + head.binary_intercept
            )
            probability = float(_sigmoid(np.asarray(logit)))
            threshold = head.binary_threshold
            if threshold is not None:
                sensitive_flag = (
                    record.response_value <= threshold
                    if dataset.response_direction == "lower_is_more_sensitive"
                    else record.response_value >= threshold
                )
                label = int(bool(sensitive_flag))
        scored_row_indices.append(row)
        scored_cell_lines.append(record.cell_line)
        scored_drugs.append(record.drug)
        observed_values.append(float(record.response_value))
        predicted_values.append(prediction)
        lower_values.append(prediction - z_value * head.residual_sigma)
        upper_values.append(prediction + z_value * head.residual_sigma)
        probabilities.append(math.nan if probability is None else probability)
        sensitive.append(-1 if label is None else label)
    n_scored = len(observed_values)
    n_scored_cell_lines = len(set(scored_cell_lines))
    refusal_reasons: list[str] = []
    if n_scored < MIN_HOLDOUT_LABELS:
        refusal_reasons.append(
            f"fewer than {MIN_HOLDOUT_LABELS} scored held-out response rows"
        )
    if n_scored_cell_lines < MIN_HOLDOUT_CELL_LINES:
        refusal_reasons.append(
            f"fewer than {MIN_HOLDOUT_CELL_LINES} held-out cell lines with observed labels"
        )
    status = STATUS_TESTABLE if not refusal_reasons else STATUS_NOT_TESTABLE
    observed_array = np.asarray(observed_values, dtype=np.float64)
    predicted_array = np.asarray(predicted_values, dtype=np.float64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    sensitive_array = np.asarray(sensitive, dtype=np.int64)
    notes: list[str] = [
        "cell lines are grouped: every drug of a line stays on one split side",
        "bootstrap intervals resample held-out cell lines, not individual rows",
        "calibration slope is an OLS fit of observed on predicted held-out response",
        "prediction intervals use the training-fold residual sigma; coverage is descriptive, not an absolute calibration claim",
    ]
    if missing_rows:
        notes.append(f"{missing_rows} held-out response label(s) were missing and excluded")
    if unpredicted:
        notes.append(
            f"{unpredicted} held-out row(s) referenced a drug without a fitted head"
        )
    expected_baselines: dict[str, np.ndarray] = {}
    if status == STATUS_TESTABLE:
        expected_baselines, baseline_notes = _training_baselines(
            model, dataset, fold, scored_row_indices, seed
        )
        notes.extend(baseline_notes)
    if status != STATUS_TESTABLE:
        metrics = _empty_metric_summary(n_scored, n_scored_cell_lines)
        readiness = _readiness_mapping(False, model.holdout_cell_lines)
        return HoldoutEvaluation(
            schema=EVALUATION_SCHEMA,
            dataset_digest=dataset.digest,
            model_digest=model.digest,
            view=model.view,
            split_digest=plan.digest,
            split_scheme=plan.scheme,
            split_seed=plan.seed,
            fold_index=index,
            training_cell_lines=model.training_cell_lines,
            holdout_cell_lines=model.holdout_cell_lines,
            n_training_response_rows=len(fold.training_response_rows),
            n_holdout_response_rows=len(holdout_rows),
            n_observed_holdout_rows=len(observed_rows),
            n_scored_rows=n_scored,
            n_unpredicted_rows=unpredicted,
            n_missing_holdout_rows=missing_rows,
            status=status,
            refusal_reasons=tuple(refusal_reasons),
            metrics=metrics,
            binary=None,
            per_drug=(),
            calibration=None,
            baselines=(),
            leakage=leakage,
            readiness=readiness,
            bootstrap_resamples=resamples,
            confidence_level=confidence,
            notes=tuple(notes),
        )
    generator = _generator(seed, _DOMAIN_BOOTSTRAP)
    regression_intervals, binary_intervals = _bootstrap_metric_intervals(
        observed_array, predicted_array, probability_array, sensitive_array,
        scored_cell_lines, generator, resamples, confidence,
    )
    delta_intervals = _bootstrap_baseline_deltas(
        observed_array, predicted_array, expected_baselines, scored_cell_lines,
        generator, resamples, confidence,
    )
    stats = _regression_stats(observed_array, predicted_array)
    metrics = _metric_summary(stats, n_scored_cell_lines, regression_intervals)
    binary_available_mask = np.isfinite(probability_array) & (sensitive_array >= 0)
    binary_metrics: BinaryMetrics | None = None
    if binary and int(np.sum(binary_available_mask)) >= 2:
        binary_stats = _binary_stats(
            sensitive_array[binary_available_mask],
            probability_array[binary_available_mask],
        )
        definition = (
            "sensitive_if_response_at_or_below_training_fold_drug_median"
            if dataset.response_direction == "lower_is_more_sensitive"
            else "sensitive_if_response_at_or_above_training_fold_drug_median"
        )
        binary_metrics = _binary_summary(binary_stats, definition, binary_intervals)
    coverage: float | None = None
    lower_array = np.asarray(lower_values, dtype=np.float64)
    upper_array = np.asarray(upper_values, dtype=np.float64)
    if observed_array.size:
        inside = (observed_array >= lower_array) & (observed_array <= upper_array)
        coverage = float(np.mean(inside))
    slope, intercept = stats["calibration_slope"], stats["calibration_intercept"]
    calibration = CalibrationSummary(
        n=n_scored,
        slope=slope,  # type: ignore[arg-type]
        intercept=intercept,  # type: ignore[arg-type]
        slope_interval=regression_intervals.get("calibration_slope"),
        interval_coverage=coverage,
        interval_level=DEFAULT_PREDICTION_INTERVAL_LEVEL,
        mean_observed=float(observed_array.mean()) if observed_array.size else None,
        mean_predicted=float(predicted_array.mean()) if predicted_array.size else None,
    )
    per_drug_entries: list[DrugEvaluation] = []
    if per_drug:
        for drug in drugs:
            drug_rows = np.asarray(
                [position for position, value in enumerate(scored_drugs) if value == drug],
                dtype=np.int64,
            )
            head = model.drug_heads[drug]
            if drug_rows.size == 0:
                per_drug_entries.append(
                    DrugEvaluation(
                        drug=drug,
                        n_rows=0,
                        n_cell_lines=0,
                        status=STATUS_NOT_TESTABLE,
                        metrics=_empty_metric_summary(0, 0),
                        binary=None,
                        binary_threshold=head.binary_threshold,
                        binary_definition=head.binary_definition,
                    )
                )
                continue
            drug_cell_lines = tuple(scored_cell_lines[position] for position in drug_rows)
            drug_observed = observed_array[drug_rows]
            drug_predicted = predicted_array[drug_rows]
            drug_probability = probability_array[drug_rows]
            drug_sensitive = sensitive_array[drug_rows]
            drug_generator = _generator(seed, _DOMAIN_BOOTSTRAP)
            drug_regression, drug_binary_intervals = _bootstrap_metric_intervals(
                drug_observed, drug_predicted, drug_probability, drug_sensitive,
                drug_cell_lines, drug_generator, resamples, confidence,
            )
            drug_stats = _regression_stats(drug_observed, drug_predicted)
            drug_status = (
                STATUS_TESTABLE if drug_rows.size >= 2 else STATUS_NOT_TESTABLE
            )
            drug_binary: BinaryMetrics | None = None
            if binary and head.binary_available:
                drug_mask = np.isfinite(drug_probability) & (drug_sensitive >= 0)
                if int(drug_mask.sum()) >= 2:
                    drug_binary = _binary_summary(
                        _binary_stats(drug_sensitive[drug_mask],
                                      drug_probability[drug_mask]),
                        head.binary_definition,
                        drug_binary_intervals,
                    )
            per_drug_entries.append(
                DrugEvaluation(
                    drug=drug,
                    n_rows=int(drug_rows.size),
                    n_cell_lines=len(set(drug_cell_lines)),
                    status=drug_status,
                    metrics=_metric_summary(
                        drug_stats, len(set(drug_cell_lines)), drug_regression
                    ),
                    binary=drug_binary,
                    binary_threshold=head.binary_threshold,
                    binary_definition=head.binary_definition,
                )
            )
    baseline_entries: list[BaselineEvaluation] = []
    for baseline_name in ALL_BASELINE_NAMES:
        baseline_predictions = expected_baselines[baseline_name]
        baseline_stats = _regression_stats(observed_array, baseline_predictions)
        baseline_metrics = _metric_summary(baseline_stats, n_scored_cell_lines)
        baseline_binary: BinaryMetrics | None = None
        if binary and int(np.sum(binary_available_mask)) >= 2:
            baseline_labels = sensitive_array[binary_available_mask]
            lower_is_more_sensitive = (
                dataset.response_direction == "lower_is_more_sensitive"
            )
            direction_sign = -1.0 if lower_is_more_sensitive else 1.0
            baseline_scores = direction_sign * baseline_predictions[binary_available_mask]
            positive = int(np.sum(baseline_labels == 1))
            baseline_binary = BinaryMetrics(
                n=int(baseline_labels.size),
                n_positive=positive,
                n_negative=int(baseline_labels.size - positive),
                prevalence=positive / int(baseline_labels.size),
                auroc=_auroc(baseline_labels, baseline_scores),
                auprc=_average_precision(baseline_labels, baseline_scores),
                prevalence_auprc=positive / int(baseline_labels.size),
                brier=None,
                definition=(
                    "sensitivity_score_is_negative_predicted_response"
                    if lower_is_more_sensitive
                    else "sensitivity_score_is_predicted_response"
                ),
                intervals={},
            )
        deltas = {
            "rmse": (
                None if stats["rmse"] is None or baseline_stats["rmse"] is None
                else float(stats["rmse"]) - float(baseline_stats["rmse"])
            ),
            "mae": (
                None if stats["mae"] is None or baseline_stats["mae"] is None
                else float(stats["mae"]) - float(baseline_stats["mae"])
            ),
            "spearman": (
                None if stats["spearman"] is None or baseline_stats["spearman"] is None
                else float(stats["spearman"]) - float(baseline_stats["spearman"])
            ),
        }
        baseline_entries.append(
            BaselineEvaluation(
                name=baseline_name,
                description=BASELINE_DESCRIPTIONS[baseline_name],
                metrics=baseline_metrics,
                binary=baseline_binary,
                model_minus_baseline=deltas,  # type: ignore[arg-type]
                delta_intervals=delta_intervals[baseline_name],
            )
        )
    readiness = _readiness_mapping(True, model.holdout_cell_lines)
    return HoldoutEvaluation(
        schema=EVALUATION_SCHEMA,
        dataset_digest=dataset.digest,
        model_digest=model.digest,
        view=model.view,
        split_digest=plan.digest,
        split_scheme=plan.scheme,
        split_seed=plan.seed,
        fold_index=index,
        training_cell_lines=model.training_cell_lines,
        holdout_cell_lines=model.holdout_cell_lines,
        n_training_response_rows=len(fold.training_response_rows),
        n_holdout_response_rows=len(holdout_rows),
        n_observed_holdout_rows=len(observed_rows),
        n_scored_rows=n_scored,
        n_unpredicted_rows=unpredicted,
        n_missing_holdout_rows=missing_rows,
        status=status,
        refusal_reasons=(),
        metrics=metrics,
        binary=binary_metrics,
        per_drug=tuple(per_drug_entries),
        calibration=calibration,
        baselines=tuple(baseline_entries),
        leakage=leakage,
        readiness=readiness,
        bootstrap_resamples=resamples,
        confidence_level=confidence,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Partial-data ablation


def ablate_views(
    dataset: MultiOmicsDataset,
    plan: SplitPlan,
    *,
    fold_index: int = 0,
    views: Sequence[str] = VIEW_NAMES,
    seed: int = DEFAULT_SEED,
    n_components: int = DEFAULT_N_COMPONENTS,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    n_top_genes: int = DEFAULT_N_TOP_GENES,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    bootstrap_resamples: int = DEFAULT_ABLATION_BOOTSTRAP_RESAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    binary: bool = True,
) -> AblationReport:
    """Train and score every requested view on the same grouped held-out fold.

    The ``combined`` view (when requested) is the reference for the reported
    losses.  A view that cannot be fitted on the fold is recorded as ``REFUSED``
    with its contract error code; the remaining views still run.
    """

    dataset = _validate_dataset(dataset)
    plan = _validate_plan(plan)
    _boolean(binary, "ablation/binary")
    fold_index = _integer(fold_index, "ablation/fold_index")
    seed = _integer(seed, "ablation/seed")
    requested = tuple(views)
    if not requested:
        _FAIL("E-SCHEMA-001", "ablation/views", "at least one view name", 0)
    if len(set(requested)) != len(requested):
        _FAIL("E-SCHEMA-001", "ablation/views", "unique view names", requested)
    unknown = set(requested) - set(VIEW_NAMES)
    if unknown:
        _FAIL("E-SCHEMA-001", "ablation/views", list(VIEW_NAMES), sorted(unknown))
    if fold_index >= len(plan.folds):
        _FAIL("E-NUM-001", "ablation/fold_index",
              f"a declared fold index < {len(plan.folds)}", fold_index)
    ordered = tuple(name for name in VIEW_NAMES if name in set(requested))
    combined_name = "combined" if "combined" in ordered else None
    notes: list[str] = [
        "every view is fitted and scored on the same grouped held-out fold",
        "gain_rmse_vs_baseline = global_mean_rmse - view_rmse (positive is better)",
        "delta_rmse_vs_combined = view_rmse - combined_rmse (positive is worse)",
        "delta_spearman_vs_combined = combined_spearman - view_spearman (positive is worse)",
    ]
    results: dict[str, AblationEntry] = {}
    combined_metrics: dict[str, float | None] | None = None
    evaluation_views: list[str] = list(ordered)
    if combined_name is not None:
        evaluation_views.remove(combined_name)
        evaluation_views.insert(0, combined_name)
    for view in evaluation_views:
        try:
            model = train_model(
                dataset, plan, fold_index=fold_index, view=view, seed=seed,
                n_components=n_components, ridge_alpha=ridge_alpha,
                n_top_genes=n_top_genes, min_observed_fraction=min_observed_fraction,
            )
        except ContractError as error:
            first = error.report.errors[0]
            results[view] = AblationEntry(
                view=view,
                status=STATUS_REFUSED,
                n_features=None,
                n_training_cells=None,
                n_scored_rows=None,
                model_digest=None,
                evaluation_digest=None,
                rmse=None,
                mae=None,
                pearson=None,
                spearman=None,
                auroc=None,
                auprc=None,
                baseline_rmse=None,
                gain_rmse_vs_baseline=None,
                gain_spearman_vs_baseline=None,
                delta_rmse_vs_combined=None,
                delta_spearman_vs_combined=None,
                predict_ready=False,
                refusal_code=first.code,
                refusal_reason=first.remedy or first.expected,
            )
            continue
        try:
            evaluation = evaluate_holdout(
                model, dataset, plan, fold_index=fold_index, seed=seed,
                bootstrap_resamples=bootstrap_resamples,
                confidence_level=confidence_level, binary=binary, per_drug=False,
            )
        except ContractError as error:  # pragma: no cover - defensive
            first = error.report.errors[0]
            results[view] = AblationEntry(
                view=view,
                status=STATUS_REFUSED,
                n_features=len(model.feature_names),
                n_training_cells=len(model.training_cell_lines),
                n_scored_rows=None,
                model_digest=model.digest,
                evaluation_digest=None,
                rmse=None,
                mae=None,
                pearson=None,
                spearman=None,
                auroc=None,
                auprc=None,
                baseline_rmse=None,
                gain_rmse_vs_baseline=None,
                gain_spearman_vs_baseline=None,
                delta_rmse_vs_combined=None,
                delta_spearman_vs_combined=None,
                predict_ready=False,
                refusal_code=first.code,
                refusal_reason=first.remedy or first.expected,
            )
            continue
        global_baseline = next(
            entry for entry in evaluation.baselines if entry.name == "global_mean"
        )
        baseline_rmse = global_baseline.metrics.rmse
        gain_rmse: float | None = None
        gain_spearman: float | None = None
        if evaluation.metrics.rmse is not None and baseline_rmse is not None:
            gain_rmse = float(baseline_rmse) - float(evaluation.metrics.rmse)
        if evaluation.metrics.spearman is not None and global_baseline.metrics.spearman is not None:
            gain_spearman = (
                float(evaluation.metrics.spearman)
                - float(global_baseline.metrics.spearman)
            )
        entry = AblationEntry(
            view=view,
            status=evaluation.status,
            n_features=len(model.feature_names),
            n_training_cells=len(model.training_cell_lines),
            n_scored_rows=evaluation.n_scored_rows,
            model_digest=model.digest,
            evaluation_digest=evaluation.digest,
            rmse=evaluation.metrics.rmse,
            mae=evaluation.metrics.mae,
            pearson=evaluation.metrics.pearson,
            spearman=evaluation.metrics.spearman,
            auroc=None if evaluation.binary is None else evaluation.binary.auroc,
            auprc=None if evaluation.binary is None else evaluation.binary.auprc,
            baseline_rmse=baseline_rmse,
            gain_rmse_vs_baseline=gain_rmse,
            gain_spearman_vs_baseline=gain_spearman,
            delta_rmse_vs_combined=None,
            delta_spearman_vs_combined=None,
            predict_ready=evaluation.readiness.get("predict_ready") is True,
            refusal_code=None,
            refusal_reason=None,
        )
        results[view] = entry
        if view == combined_name:
            combined_metrics = {
                "rmse": evaluation.metrics.rmse,
                "spearman": evaluation.metrics.spearman,
            }
    if combined_metrics is not None:
        for view, entry in results.items():
            if view == combined_name:
                continue
            delta_rmse = None
            if entry.rmse is not None and combined_metrics["rmse"] is not None:
                delta_rmse = float(entry.rmse) - float(combined_metrics["rmse"])
            delta_spearman = None
            if entry.spearman is not None and combined_metrics["spearman"] is not None:
                delta_spearman = (
                    float(combined_metrics["spearman"]) - float(entry.spearman)
                )
            results[view] = dataclass_replace(
                entry,
                delta_rmse_vs_combined=delta_rmse,
                delta_spearman_vs_combined=delta_spearman,
                digest="",
            )
    entries = tuple(results[view] for view in ordered)
    combined_status = (
        results[combined_name].status if combined_name is not None else STATUS_NOT_TESTABLE
    )
    status = combined_status if combined_status in {
        STATUS_TESTABLE, STATUS_NOT_TESTABLE
    } else STATUS_NOT_TESTABLE
    if combined_name is None:
        notes.append("combined view was not requested; delta_vs_combined is null")
    readiness = _readiness_mapping(
        status == STATUS_TESTABLE
        and combined_name is not None
        and results[combined_name].predict_ready,
        plan.fold(fold_index).holdout_cell_lines,
    )
    return AblationReport(
        schema=ABLATION_SCHEMA,
        dataset_digest=dataset.digest,
        split_digest=plan.digest,
        split_scheme=plan.scheme,
        split_seed=plan.seed,
        fold_index=fold_index,
        seed=seed,
        view_names=ordered,
        entries=entries,
        status=status,
        combined_view="combined",
        readiness=readiness,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# End-to-end run


def run_stage_m_model(
    dataset: MultiOmicsDataset | None = None,
    *,
    path: str | Path | None = None,
    source: str = "synthetic",
    lock_path: str | Path | None = None,
    license_acknowledged: bool = False,
    view: str = DEFAULT_VIEW,
    seed: int = DEFAULT_SEED,
    scheme: str = "holdout",
    n_folds: int = 5,
    holdout_fraction: float = 0.2,
    stratify_tissue: bool = True,
    fold_index: int = 0,
    n_components: int = DEFAULT_N_COMPONENTS,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    n_top_genes: int = DEFAULT_N_TOP_GENES,
    min_observed_fraction: float = DEFAULT_MIN_OBSERVED_FRACTION,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    binary: bool = True,
) -> StageMRunReport:
    """Run one frozen Stage M-3 pipeline end to end.

    The dataset is the committed synthetic fixture by default; a locked local
    real-data directory may be passed through the M-2 loader (``source="local"``
    with ``lock_path`` and ``license_acknowledged=True``).  No network access is
    performed or admitted.
    """

    if dataset is not None:
        dataset = _validate_dataset(dataset)
        if path is not None or source != "synthetic" or lock_path is not None or (
            license_acknowledged
        ):
            _FAIL("E-SCHEMA-001", "run/dataset",
                  "no path/source overrides when a dataset is supplied",
                  {"source": source, "path": path})
    else:
        if source not in {"synthetic", "local"}:
            _FAIL("E-SCHEMA-001", "run/source", ["synthetic", "local"], source)
        dataset = load_dataset(
            path, source=source, lock_path=lock_path,
            license_acknowledged=license_acknowledged,
        )
    if source not in {"synthetic", "local"}:
        _FAIL("E-SCHEMA-001", "run/source", ["synthetic", "local"], source)
    _boolean(binary, "run/binary")
    seed = _integer(seed, "run/seed")
    plan = group_splits(
        dataset,
        scheme=scheme,
        n_folds=n_folds,
        holdout_fraction=holdout_fraction,
        seed=seed,
        stratify_tissue=stratify_tissue,
    )
    model = train_model(
        dataset, plan, fold_index=fold_index, view=view, seed=seed,
        n_components=n_components, ridge_alpha=ridge_alpha,
        n_top_genes=n_top_genes, min_observed_fraction=min_observed_fraction,
    )
    evaluation = evaluate_holdout(
        model, dataset, plan, fold_index=fold_index, seed=seed,
        bootstrap_resamples=bootstrap_resamples, confidence_level=confidence_level,
        binary=binary,
    )
    ablation = ablate_views(
        dataset, plan, fold_index=fold_index, seed=seed,
        n_components=n_components, ridge_alpha=ridge_alpha,
        n_top_genes=n_top_genes, min_observed_fraction=min_observed_fraction,
        bootstrap_resamples=min(bootstrap_resamples, DEFAULT_ABLATION_BOOTSTRAP_RESAMPLES),
        confidence_level=confidence_level, binary=binary,
    )
    readiness = _readiness_mapping(
        evaluation.readiness.get("predict_ready") is True,
        evaluation.holdout_cell_lines,
    )
    notes = [
        "synthetic/offline Stage M-3 run; no network access",
        "readiness is limited to the declared held-out cell lines",
        "no mechanism, causal, clinical or absolute-potency claim is supported",
    ]
    return StageMRunReport(
        schema=RUN_SCHEMA,
        dataset_fixture_id=dataset.fixture_id,
        dataset_source_kind=dataset.source_kind,
        dataset_digest=dataset.digest,
        split_scheme=plan.scheme,
        split_seed=plan.seed,
        split_digest=plan.digest,
        fold_index=fold_index,
        view=model.view,
        seed=model.seed,
        model_digest=model.digest,
        evaluation=evaluation,
        ablation=ablation,
        readiness=readiness,
        disabled_claims=DISABLED_CLAIMS,
        network_access=NETWORK_ACCESS,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Digest API


def digest(
    value: CellStateModel
    | PredictionSet
    | HoldoutEvaluation
    | AblationReport
    | StageMRunReport
    | bytes
    | bytearray
    | Path
    | str,
) -> str:
    """Return the canonical SHA-256 digest of a frozen report or raw content."""

    if isinstance(
        value,
        (CellStateModel, PredictionSet, HoldoutEvaluation, AblationReport, StageMRunReport),
    ):
        return value.digest
    if isinstance(value, Path):
        if not value.is_file():
            _FAIL("E-REF-001", "digest/path", "an existing regular file", str(value))
        return hashlib.sha256(value.read_bytes()).hexdigest()
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(bytes(value)).hexdigest()
    if isinstance(value, str):
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    raise TypeError(f"digest() does not support {type(value).__name__}")


__all__ = [
    "ABLATION_SCHEMA",
    "ALL_BASELINE_NAMES",
    "AUXILIARY_BASELINE_NAMES",
    "AblationEntry",
    "AblationReport",
    "BASELINE_DESCRIPTIONS",
    "BASELINE_NAMES",
    "BootstrapInterval",
    "BaselineEvaluation",
    "BinaryMetrics",
    "CalibrationSummary",
    "CellStateModel",
    "DEFAULT_ABLATION_BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_CONFIDENCE_LEVEL",
    "DEFAULT_N_COMPONENTS",
    "DEFAULT_PREDICTION_INTERVAL_LEVEL",
    "DEFAULT_RIDGE_ALPHA",
    "DEFAULT_SEED",
    "DEFAULT_VIEW",
    "DISABLED_CLAIMS",
    "DrugEvaluation",
    "DrugResponseHead",
    "EVALUATION_SCHEMA",
    "HoldoutEvaluation",
    "MIN_BINARY_CLASS_COUNT",
    "MIN_DRUG_LABELS",
    "MIN_HOLDOUT_CELL_LINES",
    "MIN_HOLDOUT_LABELS",
    "MIN_TRAIN_CELL_LINES",
    "MIN_TRAIN_LABELS",
    "MODEL_KINDS",
    "MODEL_SCHEMA",
    "MetricSummary",
    "NETWORK_ACCESS",
    "PREDICTION_SCHEMA",
    "PREDICTION_SCOPES",
    "PredictionRecord",
    "PredictionSet",
    "REPRESENTATION_ID",
    "REPORT_STATUSES",
    "RUN_SCHEMA",
    "STATUS_NOT_TESTABLE",
    "STATUS_REFUSED",
    "STATUS_TESTABLE",
    "StageMRunReport",
    "ablate_views",
    "check_model_leakage",
    "digest",
    "evaluate_holdout",
    "predict",
    "predict_holdout",
    "run_stage_m_model",
    "train_model",
]
