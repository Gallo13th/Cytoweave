"""Stage F1 real proteomics and metabolomics intensity source adapter.

Only fixed, byte-verified intensity tables are adapted here.  The adapter keeps
source values verbatim: no normalization, no imputation, no batch correction and
no transformation into absolute concentrations.

Two source conventions are declared explicitly rather than inferred:

* ``missing_tokens`` mark values the source does not report;
* ``below_limit_tokens`` mark values the source reports as not quantified, which
  are only accepted when the snapshot declares a detection limit and an MNAR
  missing mechanism.

Analyte identity is never merged by name: protein groups must declare their
member accessions, and every panel analyte needs a versioned entity mapping.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from .deterministic_npz import save_deterministic_npz
from .errors import FrozenMap, contract_error
from .intensity_data import INTENSITY_SEMANTICS
from .specs import FrozenSpec, canonical_json, stable_digest


_TABLE_FILE = "intensities.tsv"
_NOT_REPORTED = "not_reported"
_BELOW_LIMIT = "below_detection_limit"
_PROTEIN_SEMANTICS = "protein_intensity"
_METABOLITE_SEMANTICS = "metabolite_relative_intensity"


def _fail(
    path: str,
    expected: Any,
    actual: Any,
    *,
    code: str = "E-SCHEMA-001",
    stage: str = "schema",
    remedy: str = "",
) -> NoReturn:
    raise contract_error(code, path, expected, actual, stage=stage, blocking_scope=stage, remedy=remedy)


class IntensitySpec(FrozenSpec):
    """Deterministic, JSON-compatible serialization for Stage F1 declarations."""

    def to_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self))

    def to_json(self) -> str:
        return canonical_json(self)


@dataclass(frozen=True)
class IntensityTableSnapshot(IntensitySpec):
    """Fixed source provenance, quantification convention and byte digests."""

    snapshot_id: str
    provider: str
    dataset_name: str
    dataset_url: str
    license: str
    assay: str
    instrument: str
    quantification: str
    calibration_refs: Mapping[str, Any]
    detection_limit: Mapping[str, Any] | None
    missing_mechanism: str
    file_digests: Mapping[str, str]
    dimensions: Mapping[str, int]
    subset_rule: Mapping[str, Any]
    source_files: Mapping[str, Any]
    panel: tuple[Mapping[str, Any], ...] = ()

    @property
    def snapshot_digest(self) -> str:
        return stable_digest(self)

    @property
    def declared_detection_limit(self) -> float | None:
        if self.detection_limit is None:
            return None
        value = self.detection_limit.get("value")
        return float(value) if isinstance(value, (int, float)) else None


@dataclass(frozen=True)
class IntensityTable:
    """Parsed intensity table with explicit per-element missing reasons."""

    snapshot: IntensityTableSnapshot
    analyte_ids: tuple[str, ...]
    analyte_names: tuple[str, ...]
    sample_ids: tuple[str, ...]
    values: np.ndarray
    missing_mask: np.ndarray
    reasons: np.ndarray

    def __post_init__(self) -> None:
        for name in ("values", "missing_mask", "reasons"):
            array = np.array(getattr(self, name), copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.analyte_ids), len(self.sample_ids))

    def analyte_index(self, analyte_id: str) -> int | None:
        try:
            return self.analyte_ids.index(analyte_id)
        except ValueError:
            return None


@dataclass(frozen=True)
class AnalyteEntityMapEntry(IntensitySpec):
    analyte_id: str
    analyte_name: str
    entity_id: str
    entity_type: str
    compartment: str | None = "cytosol"
    group_members: tuple[str, ...] = ()
    gene_refs: tuple[str, ...] = ()
    modification_state: str = "unmodified"


@dataclass(frozen=True)
class AnalyteEntityMapSpec(IntensitySpec):
    """Versioned exact mapping from source analytes to model entities."""

    map_version: str
    entries: tuple[AnalyteEntityMapEntry, ...]
    gene_mapping_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        super().__post_init__()
        if not isinstance(self.map_version, str) or not self.map_version.strip():
            _fail("/map_version", "a non-empty versioned entity map", self.map_version)
        if not self.entries:
            _fail("/entries", "at least one analyte entity entry", self.entries)
        seen_analytes: set[str] = set()
        seen_entities: set[str] = set()
        needs_gene_map = False
        for index, entry in enumerate(self.entries):
            base = f"/entries/{index}"
            if not isinstance(entry, AnalyteEntityMapEntry):
                _fail(base, "AnalyteEntityMapEntry", type(entry).__name__)
            for name in ("analyte_id", "analyte_name", "entity_id", "entity_type"):
                value = getattr(entry, name)
                if not isinstance(value, str) or not value.strip():
                    _fail(f"{base}/{name}", "a non-empty string", value)
            if entry.entity_type not in {"protein", "metabolite"}:
                _fail(f"{base}/entity_type", "protein or metabolite", entry.entity_type)
            if entry.analyte_id in seen_analytes:
                _fail(
                    f"{base}/analyte_id", "one exact mapping per source analyte", entry.analyte_id,
                    code="E-REF-001", remedy="Analyte identity is never merged by name or position.",
                )
            if entry.entity_id in seen_entities:
                _fail(f"{base}/entity_id", "one entity per mapped analyte", entry.entity_id, code="E-REF-001")
            if entry.entity_type == "protein":
                needs_gene_map = True
                if not entry.group_members:
                    _fail(
                        f"{base}/group_members", "declared protein-group member accessions", entry.group_members,
                        code="E-REF-001", remedy="A protein group is not silently collapsed to one accession.",
                    )
            seen_analytes.add(entry.analyte_id)
            seen_entities.add(entry.entity_id)
        if needs_gene_map and not (isinstance(self.gene_mapping_version, str) and self.gene_mapping_version.strip()):
            _fail(
                "/gene_mapping_version", "a versioned gene-to-protein mapping for protein analytes",
                self.gene_mapping_version, code="E-REF-001",
                remedy="Protein identity requires an explicit gene mapping version.",
            )

    @property
    def map_digest(self) -> str:
        return stable_digest(self)

    def entry(self, analyte_id: str) -> AnalyteEntityMapEntry | None:
        matches = [item for item in self.entries if item.analyte_id == analyte_id]
        return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class RealIntensityPanel:
    """Immutable intensity panel over declared analytes and selected samples."""

    panel_id: str
    snapshot: IntensityTableSnapshot
    entity_map: AnalyteEntityMapSpec
    state_refs: tuple[str, ...]
    analyte_names: tuple[str, ...]
    sample_ids: tuple[str, ...]
    values: np.ndarray
    missing_mask: np.ndarray
    reasons: np.ndarray
    unit: str
    semantics: str
    sample_selection_rule: str
    detection_limit: float | None

    def __post_init__(self) -> None:
        for name in ("state_refs", "analyte_names", "sample_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("values", "missing_mask", "reasons"):
            array = np.array(getattr(self, name), copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.values.shape != (len(self.state_refs), len(self.sample_ids)):
            _fail(
                "/values", (len(self.state_refs), len(self.sample_ids)), self.values.shape, code="E-OBS-001",
            )
        if self.missing_mask.shape != self.values.shape or self.reasons.shape != self.values.shape:
            _fail("/missing_mask", "mask and reason arrays with values shape", self.values.shape, code="E-OBS-001")

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.state_refs), len(self.sample_ids))

    @property
    def panel_digest(self) -> str:
        return stable_digest(
            {
                "panel_id": self.panel_id,
                "snapshot_digest": self.snapshot.snapshot_digest,
                "entity_map_digest": self.entity_map.map_digest,
                "state_refs": self.state_refs,
                "sample_ids": self.sample_ids,
                "values": np.where(self.missing_mask, None, self.values).tolist(),
                "reasons": self.reasons.tolist(),
                "unit": self.unit,
                "semantics": self.semantics,
                "sample_selection_rule": self.sample_selection_rule,
                "detection_limit": self.detection_limit,
            }
        )


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        _fail("/snapshot", "readable snapshot files", str(path), code="E-REF-001", remedy=str(exc))


def _require_text(mapping: Mapping[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        _fail(f"{path}/{key}", "a non-empty provenance string", value)
    return value


def load_intensity_table_snapshot(
    directory: str | Path,
    *,
    expected_digests: Mapping[str, str] | None = None,
) -> IntensityTableSnapshot:
    """Verify the intensity table bytes and mandatory provenance manifest."""

    root = Path(directory)
    if not root.is_dir():
        _fail("/snapshot", "an existing snapshot directory", str(root), code="E-REF-001")
    table_path = root / _TABLE_FILE
    digest = _sha256(table_path)
    if expected_digests is not None:
        if set(expected_digests) != {_TABLE_FILE}:
            _fail("/expected_digests", f"exactly {_TABLE_FILE}", sorted(expected_digests), code="E-REF-001")
        if digest != str(expected_digests[_TABLE_FILE]).lower():
            _fail(
                "/expected_digests/intensities.tsv", str(expected_digests[_TABLE_FILE]).lower(), digest,
                code="E-REF-001", remedy="Real intensities are only ingested from a fixed, byte-verified table.",
            )

    manifest_path = root / "snapshot.json"
    if not manifest_path.is_file():
        _fail(
            "/snapshot.json", "an explicit source provenance manifest", str(manifest_path), code="E-REF-001",
            remedy="Provider, licence, assay, quantification, calibration and missing mechanism must be declared.",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail("/snapshot.json", "a readable JSON manifest", str(exc))
    if not isinstance(manifest, Mapping):
        _fail("/snapshot.json", "a JSON object", type(manifest).__name__)

    subset_files = manifest.get("subset_files")
    if not isinstance(subset_files, Mapping):
        _fail("/snapshot.json/subset_files", "recorded digests of the ingested table", subset_files)
    recorded = subset_files.get(_TABLE_FILE, {})
    recorded_digest = recorded.get("sha256") if isinstance(recorded, Mapping) else None
    if not isinstance(recorded_digest, str) or recorded_digest.lower() != digest:
        _fail(
            f"/snapshot.json/subset_files/{_TABLE_FILE}", recorded_digest, digest, code="E-REF-001",
            remedy="The manifest and the ingested bytes must describe the same snapshot.",
        )

    calibration_refs = manifest.get("calibration_refs")
    if not isinstance(calibration_refs, Mapping) or not calibration_refs:
        _fail(
            "/snapshot.json/calibration_refs",
            "declared internal-standard or calibration-curve references", calibration_refs,
        )
    detection_limit = manifest.get("detection_limit")
    if detection_limit is not None:
        if not isinstance(detection_limit, Mapping) or not isinstance(detection_limit.get("value"), (int, float)):
            _fail("/snapshot.json/detection_limit", "a declared numeric detection limit or null", detection_limit)
        if detection_limit.get("identified_from_model") is not False:
            _fail(
                "/snapshot.json/detection_limit/identified_from_model", False,
                detection_limit.get("identified_from_model"),
                code="E-CLAIM-001", stage="claim",
                remedy="A detection limit is declared processing metadata, never a model-identified parameter.",
            )
    subset_rule = manifest.get("subset_rule")
    if not isinstance(subset_rule, Mapping) or not subset_rule:
        _fail("/snapshot.json/subset_rule", "an explicit subset rule", subset_rule)
    source_files = manifest.get("source_files")
    if not isinstance(source_files, Mapping) or not source_files:
        _fail("/snapshot.json/source_files", "digests of the full source files", source_files)

    panel = manifest.get("panel")
    if not isinstance(panel, list) or not panel or any(not isinstance(item, Mapping) for item in panel):
        _fail(
            "/snapshot.json/panel", "declared panel metadata for every analyte", panel, code="E-REF-001",
            remedy="Analyte identity, protein-group members and gene names must be declared by the snapshot.",
        )

    with table_path.open(encoding="utf-8", newline="") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
    if len(header) < 3:
        _fail(f"/{_TABLE_FILE}", "analyte columns plus at least one sample column", header)
    dimensions = {"analytes": len(rows), "samples": len(header) - 2}

    return IntensityTableSnapshot(
        snapshot_id=_require_text(manifest, "snapshot_id", "/snapshot.json"),
        provider=_require_text(manifest, "provider", "/snapshot.json"),
        dataset_name=_require_text(manifest, "dataset_name", "/snapshot.json"),
        dataset_url=_require_text(manifest, "dataset_url", "/snapshot.json"),
        license=_require_text(manifest, "license", "/snapshot.json"),
        assay=_require_text(manifest, "assay", "/snapshot.json"),
        instrument=_require_text(manifest, "instrument", "/snapshot.json"),
        quantification=_require_text(manifest, "quantification", "/snapshot.json"),
        calibration_refs=dict(calibration_refs),
        detection_limit=dict(detection_limit) if isinstance(detection_limit, Mapping) else None,
        missing_mechanism=_require_text(manifest, "missing_mechanism", "/snapshot.json"),
        file_digests={_TABLE_FILE: digest},
        dimensions=dimensions,
        subset_rule=dict(subset_rule),
        source_files=dict(source_files),
        panel=tuple(dict(item) for item in panel),
    )


def read_intensity_table(
    directory: str | Path,
    snapshot: IntensityTableSnapshot,
    *,
    delimiter: str = "\t",
    analyte_column: str = "analyte_id",
    name_column: str = "analyte_name",
    missing_tokens: Sequence[str] = ("", "NA", "NaN", "nd"),
    below_limit_tokens: Sequence[str] | None = None,
) -> IntensityTable:
    """Parse the verified table, keeping every source value and reason explicit.

    ``below_limit_tokens`` defaults to ``("0", "0.0")`` only when the snapshot
    declares a detection limit; a source without one never censors silently.
    """

    root = Path(directory)
    table_path = root / _TABLE_FILE
    if _sha256(table_path) != snapshot.file_digests[_TABLE_FILE]:
        _fail(
            f"/file_digests/{_TABLE_FILE}", snapshot.file_digests[_TABLE_FILE], _sha256(table_path),
            code="E-REF-001", remedy="The parsed bytes must be the verified snapshot bytes.",
        )

    with table_path.open(encoding="utf-8", newline="") as handle:
        header = handle.readline().rstrip("\n").split(delimiter)
        rows = [line.rstrip("\n").split(delimiter) for line in handle if line.strip()]
    if header[:2] != [analyte_column, name_column]:
        _fail(f"/{_TABLE_FILE}", [analyte_column, name_column], header[:2])
    sample_ids = tuple(header[2:])
    if len(set(sample_ids)) != len(sample_ids) or any(not item.strip() for item in sample_ids):
        _fail(f"/{_TABLE_FILE}", "unique non-empty sample IDs", sample_ids, code="E-REF-001")
    if len(rows) != snapshot.dimensions["analytes"] or len(sample_ids) != snapshot.dimensions["samples"]:
        _fail(
            f"/{_TABLE_FILE}", dict(snapshot.dimensions),
            {"analytes": len(rows), "samples": len(sample_ids)}, code="E-OBS-001",
        )

    missing_set = {str(item).strip() for item in missing_tokens}
    limit = snapshot.declared_detection_limit
    if below_limit_tokens is None:
        below_limit_tokens = ("0", "0.0") if limit is not None else ()
    below_set = {str(item).strip() for item in below_limit_tokens}
    if below_set and limit is None:
        _fail(
            "/below_limit_tokens", "no below-limit tokens without a declared detection limit",
            sorted(below_set), code="E-REF-001",
            remedy="A zero intensity is only censored when the snapshot declares a detection limit.",
        )

    analyte_ids: list[str] = []
    analyte_names: list[str] = []
    values = np.zeros((len(rows), len(sample_ids)), dtype=float)
    mask = np.zeros((len(rows), len(sample_ids)), dtype=bool)
    reasons = np.full((len(rows), len(sample_ids)), "", dtype=object)

    for row_index, row in enumerate(rows):
        if len(row) != len(header):
            _fail(f"/{_TABLE_FILE}/{row_index}", f"{len(header)} columns", len(row))
        analyte_id = row[0].strip()
        if not analyte_id:
            _fail(f"/{_TABLE_FILE}/{row_index}/analyte_id", "a non-empty analyte ID", analyte_id)
        if analyte_id in analyte_ids:
            _fail(f"/{_TABLE_FILE}/{row_index}/analyte_id", "unique analyte IDs", analyte_id, code="E-REF-001")
        analyte_ids.append(analyte_id)
        analyte_names.append(row[1].strip())
        for column_index, token in enumerate(row[2:]):
            text = token.strip()
            if text in missing_set:
                mask[row_index, column_index] = True
                reasons[row_index, column_index] = _NOT_REPORTED
                values[row_index, column_index] = np.nan
                continue
            if text in below_set:
                mask[row_index, column_index] = True
                reasons[row_index, column_index] = _BELOW_LIMIT
                values[row_index, column_index] = float(limit)
                continue
            try:
                value = float(text)
            except ValueError:
                _fail(
                    f"/{_TABLE_FILE}/{row_index}/{column_index}", "a numeric intensity", token,
                    code="E-OBS-001", remedy="Normalized, corrected or non-numeric values are not raw intensities.",
                )
            if not np.isfinite(value):
                _fail(f"/{_TABLE_FILE}/{row_index}/{column_index}", "a finite intensity", token, code="E-NUM-001")
            if value <= 0.0:
                _fail(
                    f"/{_TABLE_FILE}/{row_index}/{column_index}", "a strictly positive intensity", value,
                    code="E-OBS-001",
                    remedy="Non-positive intensities must be declared as missing or below the detection limit.",
                )
            values[row_index, column_index] = value

    return IntensityTable(
        snapshot=snapshot,
        analyte_ids=tuple(analyte_ids),
        analyte_names=tuple(analyte_names),
        sample_ids=sample_ids,
        values=values,
        missing_mask=mask,
        reasons=reasons,
    )


def adapt_intensity_table(
    table: IntensityTable,
    entity_map: AnalyteEntityMapSpec,
    analytes: Sequence[str],
    *,
    sample_selection: Sequence[str] | None = None,
    panel_id: str = "real-intensity-panel",
    unit: str = "1",
    semantics: str,
) -> RealIntensityPanel:
    """Select declared analytes and samples without altering any value."""

    if not isinstance(table, IntensityTable):
        _fail("/table", "IntensityTable", type(table).__name__)
    if not isinstance(entity_map, AnalyteEntityMapSpec):
        _fail("/entity_map", "AnalyteEntityMapSpec", type(entity_map).__name__)
    if semantics not in INTENSITY_SEMANTICS:
        _fail("/semantics", f"one of {sorted(INTENSITY_SEMANTICS)}", semantics)
    expected_type = "protein" if semantics == _PROTEIN_SEMANTICS else "metabolite"

    requested = tuple(analytes)
    if not requested:
        _fail("/analytes", "at least one declared analyte", requested)
    if len(set(requested)) != len(requested):
        _fail("/analytes", "unique declared analytes", requested, code="E-REF-001")

    state_refs: list[str] = []
    names: list[str] = []
    row_indices: list[int] = []
    for index, analyte in enumerate(requested):
        row_index = table.analyte_index(analyte)
        if row_index is None:
            _fail(
                f"/analytes/{index}", "an analyte present in the verified table", analyte, code="E-REF-001",
            )
        entry = entity_map.entry(analyte)
        if entry is None:
            _fail(
                f"/analytes/{index}", "a versioned entity mapping for every panel analyte", analyte,
                code="E-REF-001", remedy="Unmapped analytes are never merged by name or position.",
            )
        if entry.entity_type != expected_type:
            _fail(
                f"/analytes/{index}/entity_type", expected_type, entry.entity_type, code="E-REF-001",
                remedy="Protein intensities and metabolite intensities are different observation semantics.",
            )
        if entry.analyte_name != table.analyte_names[row_index]:
            _fail(
                f"/analytes/{index}/analyte_name", table.analyte_names[row_index], entry.analyte_name,
                code="E-REF-001", remedy="The entity map and the source table must agree on the analyte name.",
            )
        source_members = tuple(item.strip() for item in analyte.split(";") if item.strip())
        if entry.group_members and tuple(entry.group_members) != source_members:
            _fail(
                f"/analytes/{index}/group_members", source_members, tuple(entry.group_members),
                code="E-REF-001", remedy="Declared protein-group members must match the source accessions.",
            )
        state_refs.append(entry.entity_id)
        names.append(entry.analyte_name)
        row_indices.append(row_index)

    if len(set(state_refs)) != len(state_refs):
        _fail("/state_refs", "unique entity IDs in the panel", state_refs, code="E-REF-001")

    if sample_selection is None:
        samples = table.sample_ids
        rule = "all samples in table order"
    else:
        samples = tuple(sample_selection)
        if not samples:
            _fail("/sample_selection", "at least one selected sample", samples)
        if len(set(samples)) != len(samples):
            _fail("/sample_selection", "unique selected samples", samples, code="E-REF-001")
        unknown = [item for item in samples if item not in set(table.sample_ids)]
        if unknown:
            _fail("/sample_selection", "samples present in the verified table", unknown, code="E-REF-001")
        rule = "explicitly declared sample selection"

    column_index = {sample: index for index, sample in enumerate(table.sample_ids)}
    columns = [column_index[sample] for sample in samples]
    values = table.values[np.ix_(row_indices, columns)]
    mask = table.missing_mask[np.ix_(row_indices, columns)]
    reasons = table.reasons[np.ix_(row_indices, columns)]

    return RealIntensityPanel(
        panel_id=panel_id,
        snapshot=table.snapshot,
        entity_map=entity_map,
        state_refs=tuple(state_refs),
        analyte_names=tuple(names),
        sample_ids=samples,
        values=values,
        missing_mask=mask,
        reasons=reasons,
        unit=unit,
        semantics=semantics,
        sample_selection_rule=rule,
        detection_limit=table.snapshot.declared_detection_limit,
    )


def write_intensity_npz(
    panel: RealIntensityPanel,
    path: str | Path,
    *,
    entity_label: str = "analyte_panel",
    physical_times: Sequence[float] | None = None,
) -> Mapping[str, Any]:
    """Write an intensity NPZ with an untimed sample or explicit physical-time axis.

    The default layout is ``("state_ref", "sample", "analyte")``.  When
    ``physical_times`` is supplied, the sample axis becomes a strictly increasing
    numeric ``time`` axis with one declared cross-sectional sample per slice.
    Masked elements keep their declared reason; nothing is imputed.
    """

    if not isinstance(panel, RealIntensityPanel):
        _fail("/panel", "RealIntensityPanel", type(panel).__name__)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    single_state = len(panel.state_refs) == 1
    values = panel.values[0][:, None] if single_state else panel.values[:, :, None]
    mask = panel.missing_mask[0][:, None] if single_state else panel.missing_mask[:, :, None]
    reasons = np.asarray(panel.reasons, dtype="U32")
    reasons = reasons[0][:, None] if single_state else reasons[:, :, None]
    sample_axis = "sample"
    sample_coordinates: np.ndarray = np.asarray(panel.sample_ids)
    if physical_times is not None:
        try:
            sample_coordinates = np.asarray(tuple(physical_times), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            _fail("/physical_times", "a numeric physical-time coordinate per selected sample", physical_times, code="E-TIME-001", remedy=str(exc))
        if sample_coordinates.ndim != 1 or len(sample_coordinates) != len(panel.sample_ids):
            _fail(
                "/physical_times", "one numeric time per selected sample", sample_coordinates,
                code="E-TIME-001",
            )
        if not np.all(np.isfinite(sample_coordinates)) or np.any(np.diff(sample_coordinates) <= 0.0):
            _fail(
                "/physical_times", "finite, unique, strictly increasing physical times", sample_coordinates,
                code="E-TIME-001", remedy="Replicate samples cannot be collapsed into one implicit time axis.",
            )
        sample_axis = "time"
    axes = (sample_axis, "analyte") if single_state else ("state_ref", sample_axis, "analyte")
    arrays: dict[str, Any] = {
        "values": np.asarray(values, dtype=np.float64),
        "axes": np.asarray(axes),
        "missing_mask": np.asarray(mask, dtype=bool),
        "missing_reason": reasons,
        "unit": np.asarray(panel.unit),
        "semantics": np.asarray(panel.semantics),
        f"coordinate__{sample_axis}": sample_coordinates,
        "coordinate__analyte": np.asarray((entity_label,)),
    }
    if not single_state:
        arrays["coordinate__state_ref"] = np.asarray(panel.state_refs)
    save_deterministic_npz(target, arrays)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return FrozenMap({
        "uri": target.resolve().as_uri(),
        "sha256": digest,
        "media_type": "application/x-npz",
    })


__all__ = [
    "AnalyteEntityMapEntry",
    "AnalyteEntityMapSpec",
    "IntensitySpec",
    "IntensityTable",
    "IntensityTableSnapshot",
    "RealIntensityPanel",
    "adapt_intensity_table",
    "load_intensity_table_snapshot",
    "read_intensity_table",
    "write_intensity_npz",
]
