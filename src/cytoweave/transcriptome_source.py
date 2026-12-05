"""Stage F0 real transcriptome source adapter.

Only fixed 10x Genomics snapshots with raw integer UMI counts are adapted here.
The adapter verifies source bytes, parses the MatrixMarket/TSV triple, requires a
versioned exact gene-to-entity map and produces an immutable raw-count panel.

Nothing is normalized, filtered, transposed or imputed.  Zeros stay observed
zeros: a raw 10x matrix carries no missing mask, and a zero count is never
reinterpreted as dropout or as a missing value.  The panel is an observation
layer artefact only; it does not license absolute molecule numbers, rates or
any physical-time claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from .deterministic_npz import save_deterministic_npz
from .errors import FrozenMap, contract_error
from .specs import FrozenSpec, canonical_json, stable_digest


_MATRIX_HEADER = "%%MatrixMarket matrix coordinate integer general"
_MATRIX_FILES = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")
_GENE_EXPRESSION = "Gene Expression"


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


class TranscriptomeSpec(FrozenSpec):
    """Deterministic, JSON-compatible serialization for Stage F declarations."""

    def to_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self))

    def to_json(self) -> str:
        return canonical_json(self)


@dataclass(frozen=True)
class TranscriptomeSnapshot(TranscriptomeSpec):
    """Fixed source provenance and byte digests of one 10x snapshot."""

    snapshot_id: str
    provider: str
    dataset_name: str
    dataset_url: str
    license: str
    chemistry: str
    cellranger_version: str
    assembly: str
    feature_reference: str
    file_digests: Mapping[str, str]
    dimensions: Mapping[str, int]
    subset_rule: Mapping[str, Any]
    source_files: Mapping[str, Any]
    matrix_format: str = "matrix_market_coordinate_integer"
    feature_type: str = _GENE_EXPRESSION

    @property
    def snapshot_digest(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class TranscriptomeMatrix:
    """Parsed raw-count triple; arrays are read-only and never normalized."""

    snapshot: TranscriptomeSnapshot
    feature_ids: tuple[str, ...]
    feature_symbols: tuple[str, ...]
    feature_types: tuple[str, ...]
    barcodes: tuple[str, ...]
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        for name in ("rows", "cols", "values"):
            array = np.asarray(getattr(self, name), dtype=np.int64)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.feature_ids), len(self.barcodes))

    def feature_index(self, feature_id: str) -> int | None:
        try:
            return self.feature_ids.index(feature_id)
        except ValueError:
            return None


@dataclass(frozen=True)
class GeneEntityMapEntry(TranscriptomeSpec):
    ensembl_id: str
    symbol: str
    entity_id: str
    entity_type: str = "mRNA"
    compartment: str | None = "cytosol"


@dataclass(frozen=True)
class GeneEntityMapSpec(TranscriptomeSpec):
    """Versioned exact mapping from Ensembl gene IDs to model entities."""

    map_version: str
    entries: tuple[GeneEntityMapEntry, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        super().__post_init__()
        if not isinstance(self.map_version, str) or not self.map_version.strip():
            _fail("/map_version", "a non-empty versioned entity map", self.map_version)
        if not self.entries:
            _fail("/entries", "at least one gene entity entry", self.entries)
        seen_genes: set[str] = set()
        seen_entities: set[str] = set()
        for index, entry in enumerate(self.entries):
            base = f"/entries/{index}"
            if not isinstance(entry, GeneEntityMapEntry):
                _fail(base, "GeneEntityMapEntry", type(entry).__name__)
            for name in ("ensembl_id", "symbol", "entity_id", "entity_type"):
                value = getattr(entry, name)
                if not isinstance(value, str) or not value.strip():
                    _fail(f"{base}/{name}", "a non-empty string", value)
            if entry.ensembl_id in seen_genes:
                _fail(
                    f"{base}/ensembl_id", "one exact mapping per Ensembl gene ID", entry.ensembl_id,
                    code="E-REF-001", remedy="Ambiguous or duplicated gene identity is never merged silently.",
                )
            if entry.entity_id in seen_entities:
                _fail(
                    f"{base}/entity_id", "one entity per mapped gene", entry.entity_id,
                    code="E-REF-001",
                )
            seen_genes.add(entry.ensembl_id)
            seen_entities.add(entry.entity_id)

    @property
    def map_digest(self) -> str:
        return stable_digest(self)

    def entry(self, ensembl_id: str) -> GeneEntityMapEntry | None:
        matches = [item for item in self.entries if item.ensembl_id == ensembl_id]
        return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class RealTranscriptomePanel:
    """Immutable raw-count panel over declared genes and selected barcodes.

    This declaration carries a NumPy array and therefore stays a plain frozen
    dataclass; its deterministic identity is :attr:`panel_digest`.
    """

    panel_id: str
    snapshot: TranscriptomeSnapshot
    entity_map: GeneEntityMapSpec
    state_refs: tuple[str, ...]
    symbols: tuple[str, ...]
    barcodes: tuple[str, ...]
    values: np.ndarray
    cell_selection_rule: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_refs", tuple(self.state_refs))
        object.__setattr__(self, "symbols", tuple(self.symbols))
        object.__setattr__(self, "barcodes", tuple(self.barcodes))
        array = np.asarray(self.values, dtype=np.int64)
        array.setflags(write=False)
        object.__setattr__(self, "values", array)
        if array.shape != (len(self.state_refs), len(self.barcodes)):
            _fail(
                "/values", (len(self.state_refs), len(self.barcodes)), array.shape, code="E-OBS-001",
            )
        if np.any(array < 0):
            _fail("/values", "non-negative raw counts", "negative count", code="E-OBS-001")

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.state_refs), len(self.barcodes))

    @property
    def panel_digest(self) -> str:
        return stable_digest(
            {
                "panel_id": self.panel_id,
                "snapshot_digest": self.snapshot.snapshot_digest,
                "entity_map_digest": self.entity_map.map_digest,
                "state_refs": self.state_refs,
                "barcodes": self.barcodes,
                "values": self.values.tolist(),
                "cell_selection_rule": self.cell_selection_rule,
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


def _open_text(path: Path):
    try:
        return gzip.open(path, "rt", encoding="utf-8")
    except OSError as exc:
        _fail("/snapshot", "a readable gzip text file", str(path), code="E-REF-001", remedy=str(exc))


def load_10x_snapshot(
    directory: str | Path,
    *,
    expected_digests: Mapping[str, str] | None = None,
) -> TranscriptomeSnapshot:
    """Verify source bytes and provenance, returning an immutable snapshot.

    ``expected_digests`` maps each of ``matrix.mtx.gz``, ``features.tsv.gz`` and
    ``barcodes.tsv.gz`` to its required SHA-256.  A ``snapshot.json`` manifest in
    the same directory supplies the mandatory provenance fields.
    """

    root = Path(directory)
    if not root.is_dir():
        _fail("/snapshot", "an existing snapshot directory", str(root), code="E-REF-001")

    digests = {name: _sha256(root / name) for name in _MATRIX_FILES}
    if expected_digests is not None:
        if set(expected_digests) != set(_MATRIX_FILES):
            _fail(
                "/expected_digests", f"exactly {sorted(_MATRIX_FILES)}", sorted(expected_digests),
                code="E-REF-001",
            )
        for name, expected in expected_digests.items():
            if digests[name] != str(expected).lower():
                _fail(
                    f"/expected_digests/{name}", str(expected).lower(), digests[name], code="E-REF-001",
                    remedy="Real data is only ingested from a fixed, byte-verified snapshot.",
                )

    manifest_path = root / "snapshot.json"
    if not manifest_path.is_file():
        _fail(
            "/snapshot.json", "an explicit source provenance manifest", str(manifest_path), code="E-REF-001",
            remedy="Provider, licence, chemistry, reference and subset rule must be declared, not inferred.",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail("/snapshot.json", "a readable JSON manifest", str(exc), code="E-SCHEMA-001")
    if not isinstance(manifest, Mapping):
        _fail("/snapshot.json", "a JSON object", type(manifest).__name__)

    subset_files = manifest.get("subset_files")
    if not isinstance(subset_files, Mapping):
        _fail("/snapshot.json/subset_files", "recorded digests of the ingested files", subset_files)
    for name in _MATRIX_FILES:
        recorded = subset_files.get(name, {})
        recorded_digest = recorded.get("sha256") if isinstance(recorded, Mapping) else None
        if not isinstance(recorded_digest, str) or recorded_digest.lower() != digests[name]:
            _fail(
                f"/snapshot.json/subset_files/{name}", recorded_digest, digests[name], code="E-REF-001",
                remedy="The manifest and the ingested bytes must describe the same snapshot.",
            )

    feature_type = manifest.get("feature_type", _GENE_EXPRESSION)
    if not isinstance(feature_type, str) or not feature_type.strip():
        _fail("/snapshot.json/feature_type", "a declared feature type", feature_type)
    subset_rule = manifest.get("subset_rule")
    if not isinstance(subset_rule, Mapping) or not subset_rule:
        _fail("/snapshot.json/subset_rule", "an explicit subset or full-snapshot rule", subset_rule)
    source_files = manifest.get("source_files")
    if not isinstance(source_files, Mapping) or not source_files:
        _fail("/snapshot.json/source_files", "digests of the full source files", source_files)
    source_dimensions = manifest.get("source_dimensions")
    if not isinstance(source_dimensions, Mapping):
        _fail("/snapshot.json/source_dimensions", "declared source dimensions", source_dimensions)

    dimensions = _matrix_dimensions(root / "matrix.mtx.gz")
    return TranscriptomeSnapshot(
        snapshot_id=_require_text(manifest, "snapshot_id", "/snapshot.json"),
        provider=_require_text(manifest, "provider", "/snapshot.json"),
        dataset_name=_require_text(manifest, "dataset_name", "/snapshot.json"),
        dataset_url=_require_text(manifest, "dataset_url", "/snapshot.json"),
        license=_require_text(manifest, "license", "/snapshot.json"),
        chemistry=_require_text(manifest, "chemistry", "/snapshot.json"),
        cellranger_version=_require_text(manifest, "cellranger_version", "/snapshot.json"),
        assembly=_require_text(manifest, "assembly", "/snapshot.json"),
        feature_reference=_require_text(manifest, "feature_reference", "/snapshot.json"),
        file_digests=digests,
        dimensions=dimensions,
        subset_rule=dict(subset_rule),
        source_files=dict(source_files),
        feature_type=feature_type,
    )


def _matrix_dimensions(path: Path) -> dict[str, int]:
    with _open_text(path) as handle:
        header = handle.readline().strip()
        if header != _MATRIX_HEADER:
            _fail(
                "/matrix.mtx.gz", _MATRIX_HEADER, header, code="E-OBS-001",
                remedy="Only raw integer MatrixMarket counts are ingested; normalized or real matrices are rejected.",
            )
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        parts = line.split()
        if len(parts) != 3:
            _fail("/matrix.mtx.gz", "declared rows columns nonzeros", line.strip())
        try:
            rows, cols, nnz = (int(item) for item in parts)
        except ValueError:
            _fail("/matrix.mtx.gz", "integer dimensions", line.strip())
    if rows <= 0 or cols <= 0 or nnz < 0:
        _fail("/matrix.mtx.gz", "positive dimensions and non-negative nonzeros", (rows, cols, nnz))
    return {"features": rows, "barcodes": cols, "nnz": nnz}


def read_10x_matrix(directory: str | Path, snapshot: TranscriptomeSnapshot) -> TranscriptomeMatrix:
    """Parse the verified triple into read-only raw-count arrays."""

    root = Path(directory)
    for name, digest in snapshot.file_digests.items():
        if _sha256(root / name) != digest:
            _fail(
                f"/file_digests/{name}", digest, _sha256(root / name), code="E-REF-001",
                remedy="The parsed bytes must be the verified snapshot bytes.",
            )

    features: list[tuple[str, str, str]] = []
    with _open_text(root / "features.tsv.gz") as handle:
        for index, line in enumerate(handle):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                _fail(f"/features.tsv.gz/{index}", "three tab-separated feature columns", parts)
            features.append((parts[0], parts[1], parts[2]))
    if len(features) != snapshot.dimensions["features"]:
        _fail(
            "/features.tsv.gz", snapshot.dimensions["features"], len(features), code="E-OBS-001",
        )
    feature_ids = tuple(item[0] for item in features)
    if len(set(feature_ids)) != len(feature_ids):
        _fail("/features.tsv.gz", "unique feature IDs", "duplicated feature ID", code="E-REF-001")
    feature_types = tuple(item[2] for item in features)
    unsupported = sorted({item for item in feature_types if item != snapshot.feature_type})
    if unsupported:
        _fail(
            "/features.tsv.gz", f"only {snapshot.feature_type} features in this snapshot", unsupported,
            code="E-CAP-001",
            remedy="Each feature modality requires its own declared snapshot and semantics.",
        )

    barcodes: list[str] = []
    with _open_text(root / "barcodes.tsv.gz") as handle:
        for index, line in enumerate(handle):
            barcode = line.rstrip("\n")
            if not barcode or barcode.strip() != barcode:
                _fail(f"/barcodes.tsv.gz/{index}", "a non-empty trimmed barcode", barcode)
            barcodes.append(barcode)
    if len(barcodes) != snapshot.dimensions["barcodes"]:
        _fail("/barcodes.tsv.gz", snapshot.dimensions["barcodes"], len(barcodes), code="E-OBS-001")
    if len(set(barcodes)) != len(barcodes):
        _fail("/barcodes.tsv.gz", "unique cell barcodes", "duplicated barcode", code="E-REF-001")

    rows: list[int] = []
    cols: list[int] = []
    values: list[int] = []
    with _open_text(root / "matrix.mtx.gz") as handle:
        header = handle.readline().strip()
        if header != _MATRIX_HEADER:
            _fail("/matrix.mtx.gz", _MATRIX_HEADER, header, code="E-OBS-001")
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        declared = line.split()
        if len(declared) != 3:
            _fail("/matrix.mtx.gz", "declared rows columns nonzeros", line.strip())
        n_rows, n_cols, nnz = (int(item) for item in declared)
        if (n_rows, n_cols) != (len(features), len(barcodes)):
            _fail(
                "/matrix.mtx.gz", {"features": len(features), "barcodes": len(barcodes)},
                {"features": n_rows, "barcodes": n_cols}, code="E-OBS-001",
            )
        for index, line in enumerate(handle):
            parts = line.split()
            if len(parts) != 3:
                _fail(f"/matrix.mtx.gz/{index}", "row column value triples", parts)
            try:
                row, col, value = (int(item) for item in parts)
            except ValueError:
                _fail(
                    f"/matrix.mtx.gz/{index}", "integer counts", parts, code="E-OBS-001",
                    remedy="Normalized, corrected or fractional values are not raw counts.",
                )
            if not (1 <= row <= n_rows and 1 <= col <= n_cols):
                _fail(f"/matrix.mtx.gz/{index}", "indices inside the declared dimensions", (row, col))
            if value < 0:
                _fail(f"/matrix.mtx.gz/{index}", "non-negative counts", value, code="E-OBS-001")
            rows.append(row - 1)
            cols.append(col - 1)
            values.append(value)
    if len(values) != nnz:
        _fail("/matrix.mtx.gz", nnz, len(values), code="E-OBS-001")

    row_array = np.asarray(rows, dtype=np.int64)
    col_array = np.asarray(cols, dtype=np.int64)
    value_array = np.asarray(values, dtype=np.int64)
    if len(values):
        keys = row_array * (n_cols + 1) + col_array
        if len(np.unique(keys)) != len(keys):
            _fail(
                "/matrix.mtx.gz", "one entry per (feature, barcode)", "duplicated coordinate",
                code="E-OBS-001",
            )
    return TranscriptomeMatrix(
        snapshot=snapshot,
        feature_ids=feature_ids,
        feature_symbols=tuple(item[1] for item in features),
        feature_types=feature_types,
        barcodes=tuple(barcodes),
        rows=row_array,
        cols=col_array,
        values=value_array,
    )


def adapt_10x_snapshot(
    matrix: TranscriptomeMatrix,
    entity_map: GeneEntityMapSpec,
    panel_genes: Sequence[str],
    *,
    cell_selection: Sequence[str] | None = None,
    panel_id: str = "real-transcriptome-panel",
) -> RealTranscriptomePanel:
    """Select declared genes and barcodes without altering a single count."""

    if not isinstance(matrix, TranscriptomeMatrix):
        _fail("/matrix", "TranscriptomeMatrix", type(matrix).__name__)
    if not isinstance(entity_map, GeneEntityMapSpec):
        _fail("/entity_map", "GeneEntityMapSpec", type(entity_map).__name__)
    genes = tuple(panel_genes)
    if not genes:
        _fail("/panel_genes", "at least one declared panel gene", genes)
    if len(set(genes)) != len(genes):
        _fail("/panel_genes", "unique panel genes", genes, code="E-REF-001")

    state_refs: list[str] = []
    symbols: list[str] = []
    row_indices: list[int] = []
    for index, gene in enumerate(genes):
        feature_index = matrix.feature_index(gene)
        if feature_index is None:
            _fail(
                f"/panel_genes/{index}", "a feature present in the verified snapshot", gene, code="E-REF-001",
            )
        entry = entity_map.entry(gene)
        if entry is None:
            _fail(
                f"/panel_genes/{index}", "a versioned entity mapping for every panel gene", gene,
                code="E-REF-001",
                remedy="Unmapped genes are never merged by symbol or position.",
            )
        if matrix.feature_symbols[feature_index] != entry.symbol:
            _fail(
                f"/panel_genes/{index}/symbol", entry.symbol, matrix.feature_symbols[feature_index],
                code="E-REF-001", remedy="The entity map and the snapshot must agree on the gene symbol.",
            )
        state_refs.append(entry.entity_id)
        symbols.append(entry.symbol)
        row_indices.append(feature_index)

    if cell_selection is None:
        barcodes = matrix.barcodes
        rule = "all barcodes in snapshot order"
    else:
        barcodes = tuple(cell_selection)
        if not barcodes:
            _fail("/cell_selection", "at least one selected barcode", barcodes)
        if len(set(barcodes)) != len(barcodes):
            _fail("/cell_selection", "unique selected barcodes", barcodes, code="E-REF-001")
        unknown = [item for item in barcodes if item not in set(matrix.barcodes)]
        if unknown:
            _fail("/cell_selection", "barcodes present in the verified snapshot", unknown, code="E-REF-001")
        rule = "explicitly declared barcode selection"

    column_index = {barcode: index for index, barcode in enumerate(matrix.barcodes)}
    row_lookup = {feature_index: position for position, feature_index in enumerate(row_indices)}
    values = np.zeros((len(row_indices), len(barcodes)), dtype=np.int64)
    selected_columns = {column_index[barcode]: position for position, barcode in enumerate(barcodes)}
    for row, col, value in zip(matrix.rows.tolist(), matrix.cols.tolist(), matrix.values.tolist()):
        position = row_lookup.get(row)
        if position is None:
            continue
        target = selected_columns.get(col)
        if target is None:
            continue
        values[position, target] = value
    if np.any(values < 0):
        _fail("/values", "non-negative raw counts", "negative count", code="E-OBS-001")

    return RealTranscriptomePanel(
        panel_id=panel_id,
        snapshot=matrix.snapshot,
        entity_map=entity_map,
        state_refs=tuple(state_refs),
        symbols=tuple(symbols),
        barcodes=barcodes,
        values=values,
        cell_selection_rule=rule,
    )


def write_panel_npz(
    panel: RealTranscriptomePanel,
    path: str | Path,
    *,
    entity_label: str = "gene_panel",
    semantics: str = "UMI_count",
    entity_axis: str = "gene",
) -> Mapping[str, Any]:
    """Write the panel as a raw-count NPZ and return its dataset reference.

    The array layout is ``("state_ref", "cell", "gene")`` with a single gene-axis
    label, matching :func:`cytoweave.data.load_count_data`.  No value is scaled,
    shifted or masked; ``missing_mask`` is all ``False`` because a raw 10x matrix
    has no missing entries.
    """

    if not isinstance(panel, RealTranscriptomePanel):
        _fail("/panel", "RealTranscriptomePanel", type(panel).__name__)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    single_state = len(panel.state_refs) == 1
    values = panel.values[0][:, None] if single_state else panel.values[:, :, None]
    axes = ("cell", entity_axis) if single_state else ("state_ref", "cell", entity_axis)
    arrays: dict[str, Any] = {
        "values": np.asarray(values, dtype=np.int64),
        "axes": np.asarray(axes),
        "missing_mask": np.zeros(values.shape, dtype=bool),
        "unit": np.asarray("molecule"),
        "semantics": np.asarray(semantics),
        "coordinate__cell": np.asarray(panel.barcodes),
        f"coordinate__{entity_axis}": np.asarray((entity_label,)),
    }
    if not single_state:
        arrays["coordinate__state_ref"] = np.asarray(panel.state_refs)
    if np.any(arrays["missing_mask"]):
        _fail("/missing_mask", "an all-false mask for a raw 10x matrix", "masked element", code="E-OBS-001")
    save_deterministic_npz(target, arrays)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return FrozenMap({
        "uri": target.resolve().as_uri(),
        "sha256": digest,
        "media_type": "application/x-npz",
    })


__all__ = [
    "GeneEntityMapEntry",
    "GeneEntityMapSpec",
    "RealTranscriptomePanel",
    "TranscriptomeMatrix",
    "TranscriptomeSnapshot",
    "TranscriptomeSpec",
    "adapt_10x_snapshot",
    "load_10x_snapshot",
    "read_10x_matrix",
    "write_panel_npz",
]
