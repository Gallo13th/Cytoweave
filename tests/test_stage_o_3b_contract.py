"""Tests for the Stage O-3b-1 frozen two-arm amplitude-revision contract.

The tests pin the properties ``docs/design/stage-o-3b-amplitude-revision.md``
§1, §2 and §4 require from O-3b-1:

* the data snapshot, EMA/claim identity, drug candidate window, independent
  target-inhibition anchor table and both arm hashes are frozen and
  cross-referenced before a sealed-side response is read;
* the candidate window is built from the O-1 drug training side only, the
  window never reads a holdout observation, and alias identity covers every
  declared name (not only the representative name);
* the prospective-to-revision inner split is carved from the historical
  297-cell development fit side, discloses that the old 72-cell inner holdout
  and the 297 side were already seen, keeps the 111 outer cells sealed, and
  never claims to be virgin;
* arm A (``e_j = 1``) and arm B (anchored ``e_j``) share one observation mask
  and one pre-registered G2b decision rule and are unsealed once;
* training-only admission uses at least 10 cells and 4 doses crossing the
  pre-registered ``K_ref``; changing holdout values/masks can never change the
  training admission, and a change on the fit side does;
* no independent anchor stops arm B with ``E-EVIDENCE-001`` (the NOT_TESTABLE
  design outcome) instead of an invented complete-inhibition assumption;
* the lock freezes every section digest, drift is detected, and no report
  payload leaks a local absolute path or uses the network.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import shutil
import socket
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import cytoweave.stage_o_3b_contract as module
from cytoweave import stage_o_data as data
from cytoweave.errors import ContractError


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_o_3b_contract.py"
FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "stage_o_data"
REAL_DATA_ROOT = Path("/Users/letiangao/aivc_data/stage_n")
FORBIDDEN_NETWORK_MODULES = frozenset(
    {"aiohttp", "ftplib", "http", "httpx", "requests", "socket", "smtplib", "ssl", "urllib"}
)

POTENCY_REFERENCE = {
    "BRD-K90000002": 0.1,
    "BRD-K90000006": 0.1,
    "BRD-K90000007": 0.1,
}
#: Fixture-sized thresholds: the committed fixture has 19 cells, so the real
#: 10-cell/100-observation holdout floors cannot be exercised there.
FIXTURE_THRESHOLDS = module.AdmissionThresholds(
    min_training_cells_per_drug=5,
    min_holdout_cells=2,
    min_holdout_drugs=1,
    min_holdout_observations=1,
    require_complete_holdout_coverage=False,
)


@pytest.fixture(scope="module")
def fixture_dataset() -> data.StageODataset:
    return data.load_fixture_dataset()


@pytest.fixture(scope="module")
def fixture_snapshot(fixture_dataset: data.StageODataset) -> module.DataSnapshot:
    return module.freeze_data_snapshot(
        FIXTURE_ROOT,
        profile=module.PROFILE_SYNTHETIC,
        dataset_digest=fixture_dataset.digest,
    )


def _anchor(compound_id: str, target_node: str, suffix: str, fraction: float) -> module.TargetInhibitionAnchor:
    return module.build_target_inhibition_anchor(
        compound_id,
        target_node,
        anchor_id=f"anchor_{suffix}",
        source_reference=f"independent target-engagement study {suffix}",
        concentration_uM=0.5,
        measured_inhibition_fraction=fraction,
    )


@pytest.fixture(scope="module")
def fixture_anchors() -> tuple[module.TargetInhibitionAnchor, ...]:
    return (
        _anchor("BRD-K90000002", "RAF", "raf_1", 0.85),
        _anchor("BRD-K90000006", "MEK", "mek_2", 0.90),
        _anchor("BRD-K90000007", "MEK", "mek_3", 0.60),
    )


def _build_contract(
    dataset: data.StageODataset,
    snapshot: module.DataSnapshot,
    anchors: tuple[module.TargetInhibitionAnchor, ...],
    *,
    thresholds: module.AdmissionThresholds = FIXTURE_THRESHOLDS,
    potency_reference: dict[str, float] | None = None,
    stratified: bool = False,
    inner_fraction: float = 0.5,
    created_at: str = module.CREATED_AT,
) -> module.StageO3bContract:
    window = module.build_candidate_window(
        dataset,
        snapshot_digest=snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        potency_reference=POTENCY_REFERENCE if potency_reference is None else potency_reference,
        anchors={anchor.compound_id: anchor.anchor_id for anchor in anchors},
    )
    anchor_table = module.build_anchor_table(anchors, snapshot_digest=snapshot.digest)
    development = module.development_cell_split(dataset)
    if stratified:
        split = module.seal_inner_split_from_dataset(
            dataset,
            source_snapshot_digest=snapshot.digest,
            profile=module.PROFILE_SYNTHETIC,
            inner_fraction=inner_fraction,
        )
    else:
        split = module.build_sealed_inner_split(
            development.train_ids,
            dataset.splits.cell.validation_ids,
            source_snapshot_digest=snapshot.digest,
            profile=module.PROFILE_SYNTHETIC,
            inner_fraction=inner_fraction,
            strata=None,
            prior_inner_holdout_cell_ids=development.validation_ids,
        )
    return module.build_contract(
        data=snapshot,
        candidates=window,
        anchors=anchor_table,
        split=split,
        profile=module.PROFILE_SYNTHETIC,
        thresholds=thresholds,
        created_at=created_at,
    )


@pytest.fixture(scope="module")
def fixture_contract(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> module.StageO3bContract:
    return _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        thresholds=FIXTURE_THRESHOLDS,
    )


def _compound(
    compound_id: str,
    name: str,
    *,
    names: tuple[str, ...] | None = None,
    moa: str = "MEK inhibitor",
    moa_class: str = "mek inhibitor",
    targets: tuple[str, ...] = ("MAP2K1",),
) -> data.CompoundRecord:
    return data.CompoundRecord(
        compound_id=compound_id,
        name=name,
        names=tuple(sorted(set(names or (name,)))),
        broad_ids=(compound_id,),
        batches=("batch-1",),
        salts=("free-base",),
        lots=("lot-1",),
        screens=("HTS900",),
        moa=moa,
        moa_class=moa_class,
        targets=targets,
        condition_count=1,
        is_redo=False,
    )


def _masked_values(values: np.ndarray, cell_ids: tuple[str, ...], masked: set[str]) -> np.ndarray:
    result = values.copy()
    for row, cell_id in enumerate(cell_ids):
        if cell_id in masked:
            result[row, :] = np.nan
    return result


def _table_with_values(dataset: data.StageODataset, values: np.ndarray) -> data.ResponseLongTable:
    table = dataset.table
    return data.ResponseLongTable(
        schema=table.schema,
        cell_ids=table.cell_ids,
        conditions=table.conditions,
        values=values,
    )


# ---------------------------------------------------------------------------
# Data snapshot


def test_source_files_are_declared_relative_members() -> None:
    paths = [spec.path for spec in module.SOURCE_FILES]
    assert len(paths) == len(set(paths))
    assert all(not path.startswith("/") and ".." not in path for path in paths)
    roles = {spec.role for spec in module.SOURCE_FILES}
    assert roles == set(module.SOURCE_FILE_ROLES)
    data_roles = {role for role in roles if not role.endswith("readme")}
    assert data_roles == {
        "prism_logfold_change",
        "prism_treatment_info",
        "prism_cell_line_info",
        "depmap_sample_info",
        "depmap_expression",
        "depmap_mutations",
    }


def test_freeze_snapshot_hashes_the_committed_fixture(fixture_snapshot: module.DataSnapshot) -> None:
    assert fixture_snapshot.profile == module.PROFILE_SYNTHETIC
    assert len(fixture_snapshot.files) == len(module.SOURCE_FILES)
    for member in fixture_snapshot.files:
        assert len(member.sha256) == 64
        assert member.bytes > 0
        assert module._SOURCE_FILE_BY_PATH[member.path].role == member.role
    payload = fixture_snapshot.to_dict()
    assert payload["digest"] == fixture_snapshot.digest
    assert payload["snapshot_id"] == data.SNAPSHOT_ID
    assert payload["reader_version"] == data.READER_VERSION
    assert module.verify_data_snapshot(fixture_snapshot, FIXTURE_ROOT) == ()


def test_snapshot_is_deterministic(fixture_dataset: data.StageODataset) -> None:
    first = module.freeze_data_snapshot(
        FIXTURE_ROOT, profile=module.PROFILE_SYNTHETIC, dataset_digest=fixture_dataset.digest
    )
    second = module.freeze_data_snapshot(
        FIXTURE_ROOT, profile=module.PROFILE_SYNTHETIC, dataset_digest=fixture_dataset.digest
    )
    assert first.digest == second.digest
    assert first.to_dict() == second.to_dict()


def test_snapshot_refuses_a_missing_declared_member(tmp_path: Path) -> None:
    partial = tmp_path / "partial"
    shutil.copytree(FIXTURE_ROOT, partial)
    (partial / "prism" / data.PRISM_README_FILENAME).unlink()
    with pytest.raises(ContractError) as info:
        module.freeze_data_snapshot(
            partial, profile=module.PROFILE_SYNTHETIC, dataset_digest="0" * 64
        )
    assert info.value.report.errors[0].code == "E-REF-001"


def test_snapshot_refuses_a_network_url() -> None:
    with pytest.raises(ContractError) as info:
        module.freeze_data_snapshot(
            "https://example.invalid/data",
            profile=module.PROFILE_REAL,
            dataset_digest="0" * 64,
        )
    assert info.value.report.errors[0].code == "E-REF-001"


def test_snapshot_detects_byte_drift(tmp_path: Path, fixture_snapshot: module.DataSnapshot) -> None:
    copied = tmp_path / "copy"
    shutil.copytree(FIXTURE_ROOT, copied)
    target = copied / "prism" / data.PRISM_README_FILENAME
    target.write_bytes(target.read_bytes() + b"drift")
    violations = module.verify_data_snapshot(fixture_snapshot, copied)
    assert f"source_file_drift:prism/{data.PRISM_README_FILENAME}" in violations
    target.unlink()
    violations = module.verify_data_snapshot(fixture_snapshot, copied)
    assert f"source_file_missing:prism/{data.PRISM_README_FILENAME}" in violations


# ---------------------------------------------------------------------------
# EMA / claim identity


def test_ema_claim_identity_is_frozen(fixture_snapshot: module.DataSnapshot) -> None:
    claim = module.build_ema_claim(fixture_snapshot)
    assert claim.claim_id == module.DEFAULT_CLAIM_ID
    assert claim.effect_measure == "log2_fold_change"
    assert claim.endpoint == "relative_viability"
    assert claim.direction_policy == "retain_all_observed_signs"
    assert claim.positive_lfc_policy == "scored_without_sign_exclusion"
    assert claim.data_snapshot_digest == fixture_snapshot.digest
    assert claim.structure_digest == module.erk_structure_digest()
    assert claim.frozen_before_unseal is True
    assert claim.digest == module.build_ema_claim(fixture_snapshot).digest
    identity = claim.claim_identity()
    assert identity["claim_id"] == module.DEFAULT_CLAIM_ID
    assert identity["data_snapshot_digest"] == fixture_snapshot.digest
    assert set(claim.forbidden_claims) == set(module.FORBIDDEN_CLAIMS)


def test_ema_claim_refuses_an_unfrozen_identity(fixture_snapshot: module.DataSnapshot) -> None:
    claim = module.build_ema_claim(fixture_snapshot)
    with pytest.raises(ContractError) as info:
        replace(claim, frozen_before_unseal=False)
    assert info.value.report.errors[0].code == "E-CLAIM-001"
    with pytest.raises(ContractError):
        replace(claim, effect_measure="relative_risk")


# ---------------------------------------------------------------------------
# Identity / aliases across every declared name


def test_alias_groups_use_every_declared_name() -> None:
    left = _compound("BRD-K91000001", "rep-a", names=("rep-a", "alias-x"))
    right = _compound("BRD-K91000002", "rep-b", names=("rep-b", "alias-x"))
    groups = module.alias_groups((left, right))
    assert groups == (("BRD-K91000001", "BRD-K91000002"),)
    # The representative names differ, so a representative-only rule would
    # have split the group (the wave-1 audit finding).
    assert left.name != right.name


def test_alias_groups_follow_the_fixture_alias_pair(fixture_dataset: data.StageODataset) -> None:
    audit = module.audit_dataset_identity(fixture_dataset)
    assert ("BRD-K90000008", "BRD-K90000009") in audit.alias_groups
    assert audit.ok is True
    assert audit.violations() == ()
    assert audit.digest == module.audit_dataset_identity(fixture_dataset).digest
    payload = audit.to_dict()
    assert payload["ok"] is True
    assert json.dumps(payload, sort_keys=True)


def test_identity_audit_reports_same_cell_and_drug_cross_fold() -> None:
    audit = module.IdentityAudit(
        schema="cytoweave.stage_o.3b_identity/v1",
        alias_groups=(("BRD-K90000008", "BRD-K90000009"),),
        missing_identity=("BRD-K90000001",),
        alias_collisions=("BRD-K90000002",),
        same_drug_cross_fold=(("BRD-K90000008", "BRD-K90000009"),),
        same_cell_cross_fold=("ACH-900001",),
    )
    assert audit.ok is False
    violations = audit.violations()
    assert "same_drug_cross_fold:BRD-K90000008|BRD-K90000009" in violations
    assert "same_cell_cross_fold:ACH-900001" in violations
    assert "alias_collision:BRD-K90000002" in violations
    assert "missing_identity:BRD-K90000001" in violations


def test_resolve_compound_is_exact_then_alias_and_refuses_ambiguity() -> None:
    left = _compound("BRD-K91000001", "rep-a", names=("rep-a", "alias-x"))
    right = _compound("BRD-K91000002", "rep-b", names=("rep-b", "alias-x"))
    compounds = (left, right)
    assert module.resolve_compound("BRD-K91000001", compounds) is left
    assert module.resolve_compound("REP-B", compounds) is right
    with pytest.raises(ContractError) as info:
        module.resolve_compound("ALIAS-X", compounds)
    assert info.value.report.errors[0].code == "E-MAP-001"
    with pytest.raises(ContractError):
        module.resolve_compound("unknown-drug", compounds)


def test_normalise_drug_name_keeps_salt_tokens_apart() -> None:
    assert module.normalise_drug_name("  Trametinib  ") == "trametinib"
    assert module.normalise_drug_name("TRAMETINIB") != module.normalise_drug_name(
        "trametinib (dmso solvate)"
    )


# ---------------------------------------------------------------------------
# Candidate window


def test_candidate_window_freezes_raf_mek_training_drugs(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    window = module.build_candidate_window(
        fixture_dataset,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        potency_reference=POTENCY_REFERENCE,
    )
    assert window.compound_ids == (
        "BRD-K90000002",
        "BRD-K90000006",
        "BRD-K90000007",
    )
    assert window.holdout_used is False
    assert window.fold_scope == "o1_drug_train_side_known"
    assert window.digest == module.build_candidate_window(
        fixture_dataset,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        potency_reference=POTENCY_REFERENCE,
    ).digest
    excluded = {item.compound_id: item.reasons for item in window.exclusions}
    # The MEK drug on the O-1 drug validation fold is excluded; the window is
    # frozen before any holdout observation is read.
    assert excluded["BRD-K90000001"] == ("drug_fold_validation_side",)
    assert "moa_token_not_erk_class" in excluded["BRD-K90000003"]
    assert "drug_fold_validation_side" in excluded["BRD-K90000005"]
    assert set(excluded) | set(window.compound_ids) == {
        compound.compound_id for compound in fixture_dataset.compounds
    }
    assert all(candidate.anchor_id is None for candidate in window.candidates)
    assert set(window.unanchored_compound_ids) == set(window.compound_ids)
    for candidate in window.candidates:
        lower, upper = candidate.admissible_dose_interval_uM
        assert 0.0 <= lower < upper <= 100.0


def test_candidate_window_refuses_conflicting_aliases(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    window = module.build_candidate_window(
        fixture_dataset,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        potency_reference=POTENCY_REFERENCE,
    )
    first, second = window.candidates[0], window.candidates[1]
    conflicting_first = replace(first, name="shared-alias", aliases=("shared-alias",))
    conflicting_second = replace(second, name="shared-alias", aliases=("shared-alias",))
    with pytest.raises(ContractError) as info:
        replace(
            window,
            candidates=(conflicting_first, conflicting_second),
        )
    assert info.value.report.errors[0].code == "E-MAP-001"


def test_candidate_window_refuses_holdout_use(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    window = module.build_candidate_window(
        fixture_dataset,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
    )
    with pytest.raises(ContractError) as info:
        replace(window, holdout_used=True)
    assert info.value.report.errors[0].code == "E-SPLIT-001"


def test_candidate_refuses_inconsistent_potency_reference(
    fixture_dataset: data.StageODataset,
) -> None:
    compound = fixture_dataset.compound_map()["BRD-K90000002"]
    with pytest.raises(ContractError):
        module.build_drug_candidate(
            compound,
            drug_class="raf_inhibitor",
            training_potency_reference_uM=None,
            potency_reference_source="training_profile_logistic_fit",
        )
    with pytest.raises(ContractError):
        module.build_drug_candidate(
            compound,
            drug_class="raf_inhibitor",
            training_potency_reference_uM=0.1,
            potency_reference_source="unavailable",
        )


def test_candidate_window_refuses_a_validation_side_train_list(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    with pytest.raises(ContractError) as info:
        module.build_candidate_window(
            fixture_dataset,
            snapshot_digest=fixture_snapshot.digest,
            profile=module.PROFILE_SYNTHETIC,
            train_compound_ids=("BRD-K90000001",),
        )
    assert info.value.report.errors[0].code == "E-SPLIT-001"


def test_candidate_window_exposes_class_slices(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    window = module.build_candidate_window(
        fixture_dataset,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        potency_reference=POTENCY_REFERENCE,
    )
    assert window.by_class("raf_inhibitor")[0].compound_id == "BRD-K90000002"
    assert {item.compound_id for item in window.by_class("mek_inhibitor")} == {
        "BRD-K90000006",
        "BRD-K90000007",
    }
    with pytest.raises(ContractError):
        window.by_class("cdk4_6_inhibitor")
    assert window.candidate("BRD-K90000002").drug_class == "raf_inhibitor"
    with pytest.raises(ContractError):
        window.candidate("BRD-K90000001")


def test_classify_compound_reports_the_o2_reasons(fixture_dataset: data.StageODataset) -> None:
    compounds = fixture_dataset.compound_map()
    drug_class, reasons = module.classify_compound(
        fixture_dataset, compounds["BRD-K90000003"]
    )
    assert drug_class is None
    assert reasons == ("moa_token_not_erk_class",)
    drug_class, reasons = module.classify_compound(
        fixture_dataset, compounds["BRD-K90000010"]
    )
    assert drug_class is None
    assert set(reasons) == {"moa_not_declared", "target_annotation_missing"}
    drug_class, reasons = module.classify_compound(
        fixture_dataset, compounds["BRD-K90000002"]
    )
    assert drug_class == "raf_inhibitor"
    assert reasons == ()


# ---------------------------------------------------------------------------
# Independent target-inhibition anchors


def test_anchor_table_pins_e_max_per_compound(
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    table = module.build_anchor_table(fixture_anchors, snapshot_digest=fixture_snapshot.digest)
    assert table.compound_ids == (
        "BRD-K90000002",
        "BRD-K90000006",
        "BRD-K90000007",
    )
    assert table.e_max("BRD-K90000002") == pytest.approx(0.85)
    assert table.e_max("BRD-K90000006") == pytest.approx(0.90)
    assert table.digest == module.build_anchor_table(
        fixture_anchors, snapshot_digest=fixture_snapshot.digest
    ).digest
    with pytest.raises(ContractError) as info:
        table.anchor_for("BRD-K90000001")
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"


def test_anchor_requires_independent_verified_evidence() -> None:
    base = _anchor("BRD-K90000002", "RAF", "raf_1", 0.85)
    with pytest.raises(ContractError) as info:
        replace(base, independent_of_viability_readout=False)
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"
    with pytest.raises(ContractError) as info:
        replace(base, verified=False)
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"
    with pytest.raises(ContractError):
        replace(base, measured_inhibition_fraction=0.0)
    with pytest.raises(ContractError):
        replace(base, measured_inhibition_fraction=1.5)
    with pytest.raises(ContractError):
        replace(base, concentration_uM=0.0)
    with pytest.raises(ContractError):
        replace(base, inhibition_interval=(0.9, 1.0))


def test_anchor_target_genes_must_match_the_target_node() -> None:
    with pytest.raises(ContractError) as info:
        module.build_target_inhibition_anchor(
            "BRD-K90000006",
            "MEK",
            anchor_id="anchor_mek_x",
            source_reference="independent assay",
            concentration_uM=0.5,
            measured_inhibition_fraction=0.8,
            target_genes=("BRAF",),
        )
    assert info.value.report.errors[0].code == "E-MAP-001"


def test_anchor_table_refuses_two_anchors_for_one_compound() -> None:
    with pytest.raises(ContractError) as info:
        module.build_anchor_table(
            (
                _anchor("BRD-K90000002", "RAF", "raf_1", 0.85),
                _anchor("BRD-K90000002", "RAF", "raf_2", 0.70),
            ),
            snapshot_digest="0" * 64,
        )
    assert info.value.report.errors[0].code == "E-MAP-001"


# ---------------------------------------------------------------------------
# Sealed 297/111 split


def _synthetic_cell_ids(prefix: int, count: int) -> tuple[str, ...]:
    return tuple(f"ACH-{prefix + index:06d}" for index in range(count))


def test_real_profile_split_freezes_297_and_111_and_20_percent_seal() -> None:
    train = _synthetic_cell_ids(900000, module.ORIGINAL_TRAIN_CELL_COUNT)
    outer = _synthetic_cell_ids(800000, module.OUTER_SEALED_CELL_COUNT)
    prior = _synthetic_cell_ids(700000, 72)
    split = module.build_sealed_inner_split(
        train,
        outer,
        source_snapshot_digest="a" * 64,
        profile=module.PROFILE_REAL,
        prior_inner_holdout_cell_ids=prior,
    )
    assert len(split.original_train_cell_ids) == module.ORIGINAL_TRAIN_CELL_COUNT == 297
    assert len(split.outer_sealed_cell_ids) == module.OUTER_SEALED_CELL_COUNT == 111
    assert set(split.revision_fit_cell_ids) | set(split.revision_sealed_cell_ids) == set(train)
    assert not set(split.revision_fit_cell_ids) & set(split.revision_sealed_cell_ids)
    assert 0 < len(split.revision_sealed_cell_ids) < len(train)
    assert split.outer_sealed_used is False
    assert split.historical_exposure.prior_inner_holdout_exposed is True
    assert split.historical_exposure.virgin_claim_allowed is False
    assert split.digest == module.build_sealed_inner_split(
        train,
        outer,
        source_snapshot_digest="a" * 64,
        profile=module.PROFILE_REAL,
        prior_inner_holdout_cell_ids=prior,
    ).digest
    payload = split.to_dict()
    assert payload["n_original_train_cells"] == 297
    assert payload["n_outer_sealed_cells"] == 111
    assert payload["historical_exposure"]["exposure_state"] == module.EXPOSURE_STATE


def test_real_profile_split_refuses_wrong_cell_counts() -> None:
    train = _synthetic_cell_ids(900000, module.ORIGINAL_TRAIN_CELL_COUNT - 1)
    outer = _synthetic_cell_ids(800000, module.OUTER_SEALED_CELL_COUNT)
    with pytest.raises(ContractError) as info:
        module.build_sealed_inner_split(
            train, outer, source_snapshot_digest="a" * 64, profile=module.PROFILE_REAL
        )
    assert info.value.report.errors[0].code == "E-NUM-001"


def test_split_is_deterministic_and_stratified() -> None:
    train = _synthetic_cell_ids(900000, 120)
    outer = _synthetic_cell_ids(800000, 40)
    strata = {
        cell_id: ("left" if index % 2 == 0 else "right")
        for index, cell_id in enumerate(train)
    }
    first = module.build_sealed_inner_split(
        train,
        outer,
        source_snapshot_digest="b" * 64,
        profile=module.PROFILE_SYNTHETIC,
        inner_fraction=0.25,
        strata=strata,
    )
    second = module.build_sealed_inner_split(
        train,
        outer,
        source_snapshot_digest="b" * 64,
        profile=module.PROFILE_SYNTHETIC,
        inner_fraction=0.25,
        strata=strata,
    )
    assert first.digest == second.digest
    assert set(first.revision_sealed_set) == set(second.revision_sealed_set)
    assert {first.strata[cell_id] for cell_id in first.revision_sealed_cell_ids} == {
        "left",
        "right",
    }
    other_seed = module.build_sealed_inner_split(
        train,
        outer,
        source_snapshot_digest="b" * 64,
        profile=module.PROFILE_SYNTHETIC,
        seed=module.DEFAULT_SEED + 1,
        inner_fraction=0.25,
        strata=strata,
    )
    assert other_seed.revision_sealed_cell_ids != first.revision_sealed_cell_ids


def test_split_refuses_outer_training_overlap() -> None:
    train = _synthetic_cell_ids(900000, 12)
    outer = train[:3] + _synthetic_cell_ids(800000, 5)
    with pytest.raises(ContractError) as info:
        module.build_sealed_inner_split(
            train, outer, source_snapshot_digest="c" * 64, profile=module.PROFILE_SYNTHETIC
        )
    assert info.value.report.errors[0].code == "E-SPLIT-001"


def test_split_from_fixture_uses_the_historical_development_side(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    development = module.development_cell_split(fixture_dataset)
    split = module.seal_inner_split_from_dataset(
        fixture_dataset,
        source_snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
    )
    assert set(split.original_train_cell_ids) == set(development.train_ids)
    assert set(split.historical_exposure.prior_inner_holdout_cell_ids) == set(
        development.validation_ids
    )
    assert set(split.outer_sealed_cell_ids) == set(fixture_dataset.splits.cell.validation_ids)
    assert split.historical_exposure.prior_inner_holdout_exposed is True


def test_historical_exposure_refuses_a_virgin_claim() -> None:
    exposure = module.build_historical_exposure(("ACH-900001",))
    with pytest.raises(ContractError) as info:
        replace(exposure, virgin_claim_allowed=True)
    assert info.value.report.errors[0].code == "E-SPLIT-001"


def test_split_refuses_a_prior_inner_overlap() -> None:
    train = _synthetic_cell_ids(900000, 12)
    outer = _synthetic_cell_ids(800000, 5)
    with pytest.raises(ContractError):
        module.build_sealed_inner_split(
            train,
            outer,
            source_snapshot_digest="d" * 64,
            profile=module.PROFILE_SYNTHETIC,
            prior_inner_holdout_cell_ids=train[:2],
        )


# ---------------------------------------------------------------------------
# Arm A/B hashes and the pre-registered rule


def test_arms_share_mask_and_rule_but_differ_in_e_rule(fixture_contract: module.StageO3bContract) -> None:
    arms = fixture_contract.arms
    assert tuple(arm.arm_id for arm in arms.arms) == ("A", "B")
    assert arms.arms[0].mask.digest == arms.arms[1].mask.digest
    assert arms.arms[0].decision_rule.digest == arms.arms[1].decision_rule.digest
    assert arms.arms[0].algorithm.digest != arms.arms[1].algorithm.digest
    assert arms.arms[0].algorithm.e_rule == "fixed_complete_inhibition"
    assert arms.arms[1].algorithm.e_rule == "anchored_maximum_inhibition"
    assert arms.single_unseal is True
    assert arms.arm("A").e_source == "historical_complete_inhibition"
    assert arms.arm("B").e_source == "independent_target_inhibition_anchor"
    assert arms.digest == module.build_arms(fixture_contract.split.digest).digest


def test_g2b_rule_margins_are_pre_registered(fixture_contract: module.StageO3bContract) -> None:
    rule = fixture_contract.arms.arm("A").decision_rule
    criteria = {criterion.metric_id: criterion for criterion in rule.criteria}
    assert set(criteria) == {"R", "D", "T"}
    assert criteria["R"].min_improvement_vs_b0 == 0.02
    assert criteria["R"].min_improvement_vs_a == 0.02
    assert criteria["D"].min_improvement_vs_b0 == 0.05
    assert criteria["D"].min_improvement_vs_a == 0.0
    assert criteria["T"].min_improvement_vs_b0 == 0.05
    assert criteria["T"].min_improvement_vs_a == 0.0
    assert rule.all_and is True
    assert rule.bootstrap_unit == "cell_line_block"
    assert rule.bootstrap_replicates == 2000
    assert rule.bootstrap_seed == module.DEFAULT_SEED
    assert rule.rounding == "unrounded"


def test_arm_mask_keeps_positive_and_negative_observations(fixture_contract: module.StageO3bContract) -> None:
    mask = fixture_contract.arms.arm("A").mask
    assert mask.sign_policy == (
        "retain_positive_and_negative_observations_without_sign_exclusion"
    )
    assert mask.missing_policy.startswith("drop_missing")
    assert "MTS010" in mask.curve_selection
    assert "weight_1_over_n_curves" in mask.weighting


def test_arm_pair_refuses_different_masks(fixture_contract: module.StageO3bContract) -> None:
    arms = fixture_contract.arms
    alternative_mask = replace(arms.arms[1].mask, missing_policy="impute_with_zero")
    altered = replace(arms.arms[1], mask=alternative_mask)
    with pytest.raises(ContractError) as info:
        replace(arms, arms=(arms.arms[0], altered))
    assert info.value.report.errors[0].code == "E-SPLIT-001"


def test_arm_spec_refuses_wrong_e_source(fixture_contract: module.StageO3bContract) -> None:
    with pytest.raises(ContractError) as info:
        replace(fixture_contract.arms.arms[0], e_source="independent_target_inhibition_anchor")
    assert info.value.report.errors[0].code == "E-MAP-001"


# ---------------------------------------------------------------------------
# Frozen contract, lock and verification


def test_contract_cross_references_are_consistent(fixture_contract: module.StageO3bContract) -> None:
    contract = fixture_contract
    assert contract.profile == module.PROFILE_SYNTHETIC
    assert contract.data.profile == contract.profile
    assert contract.ema.data_snapshot_digest == contract.data.digest
    assert contract.candidates.snapshot_digest == contract.data.digest
    assert contract.anchors.snapshot_digest == contract.data.digest
    assert contract.split.source_snapshot_digest == contract.data.digest
    assert contract.arms.split_digest == contract.split.digest
    assert set(contract.anchors.compound_ids) == set(contract.candidates.compound_ids)
    for candidate in contract.candidates.candidates:
        assert contract.e_max(candidate.compound_id) == pytest.approx(
            contract.anchors.anchor_for(candidate.compound_id).e_max
        )
    assert contract.digest == module._contract_identity(contract)


def test_contract_without_independent_anchors_is_refused(
    fixture_dataset: data.StageODataset, fixture_snapshot: module.DataSnapshot
) -> None:
    with pytest.raises(ContractError) as info:
        module.build_contract_from_dataset(
            fixture_dataset,
            profile=module.PROFILE_SYNTHETIC,
            snapshot=fixture_snapshot,
            anchors=(),
            potency_reference=POTENCY_REFERENCE,
        )
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"
    # The design's outcome is NOT_TESTABLE for arm B: G * e_j is not separable.
    assert "anchor" in str(info.value).lower()


def test_contract_from_fixture_dataset_is_deterministic(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    first = _build_contract(fixture_dataset, fixture_snapshot, fixture_anchors)
    second = _build_contract(fixture_dataset, fixture_snapshot, fixture_anchors)
    assert first.digest == second.digest
    assert first.to_dict() == second.to_dict()


def test_contract_refuses_an_anchor_for_a_non_candidate(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    extra = _anchor("BRD-K90000001", "MEK", "mek_extra", 0.4)
    with pytest.raises(ContractError) as info:
        _build_contract(
            fixture_dataset, fixture_snapshot, tuple(fixture_anchors) + (extra,)
        )
    assert info.value.report.errors[0].code == "E-REF-001"


def test_contract_refuses_an_anchor_target_mismatch(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    wrong = replace(
        module.build_target_inhibition_anchor(
            "BRD-K90000002",
            "MEK",
            anchor_id="anchor_raf_1",
            source_reference="independent assay",
            concentration_uM=0.5,
            measured_inhibition_fraction=0.8,
        ),
    )
    replaced = (wrong,) + tuple(
        anchor for anchor in fixture_anchors if anchor.compound_id != "BRD-K90000002"
    )
    with pytest.raises(ContractError) as info:
        _build_contract(fixture_dataset, fixture_snapshot, replaced)
    assert info.value.report.errors[0].code == "E-MAP-001"


def test_lock_and_verify_roundtrip(fixture_contract: module.StageO3bContract) -> None:
    lock = module.lock_contract(fixture_contract)
    assert lock.contract_digest == fixture_contract.digest
    assert dict(lock.section_digests) == dict(module.contract_sections(fixture_contract))
    assert lock.digest == module.lock_contract(fixture_contract).digest
    report = module.verify_contract(fixture_contract, lock=lock)
    assert report.ok is True
    assert report.violations == ()
    assert report.contract_digest == fixture_contract.digest
    assert module.verify_contract(fixture_contract).ok is True


def test_lock_detects_identity_and_section_drift(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
    fixture_contract: module.StageO3bContract,
) -> None:
    lock = module.lock_contract(fixture_contract)
    later = _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        thresholds=FIXTURE_THRESHOLDS,
        created_at="2026-12-13",
    )
    report = module.verify_contract(later, lock=lock)
    assert "contract_digest_drift" in report.violations
    changed_thresholds = _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        thresholds=replace(FIXTURE_THRESHOLDS, min_training_cells_per_drug=6),
    )
    report = module.verify_contract(changed_thresholds, lock=lock)
    assert "section_digest_drift:thresholds" in report.violations
    assert "contract_digest_drift" in report.violations


def test_verify_contract_detects_source_byte_drift(
    tmp_path: Path, fixture_contract: module.StageO3bContract
) -> None:
    copied = tmp_path / "root"
    shutil.copytree(FIXTURE_ROOT, copied)
    target = copied / "depmap" / data.EXPRESSION_FILENAME
    target.write_bytes(target.read_bytes() + b"x")
    report = module.verify_contract(fixture_contract, root=copied)
    assert report.ok is False
    assert f"source_file_drift:depmap/{data.EXPRESSION_FILENAME}" in report.violations


def test_contract_serialization_has_no_local_path(fixture_contract: module.StageO3bContract) -> None:
    payload = fixture_contract.to_dict()
    text = json.dumps(payload, sort_keys=True)
    assert str(ROOT) not in text
    assert "/Users/" not in text
    assert payload["synthetic_only"] is True
    assert payload["arms"]["same_mask"] is True
    assert payload["arms"]["same_decision_rule"] is True
    assert payload["split"]["historical_exposure"]["virgin_claim_allowed"] is False
    assert fixture_contract.digest == payload["digest"]
    # No per-cell parameter or per-drug intercept declaration exists.
    serialized = text.lower()
    assert "per_cell_parameter" in serialized  # only the forbidden-claim record
    assert "estimated_parameters" in serialized


# ---------------------------------------------------------------------------
# Training-only admission


def test_default_admission_refuses_fixture_floors(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    contract = _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        thresholds=module.DEFAULT_THRESHOLDS,
        stratified=True,
    )
    report = module.admit_candidates(
        contract, fixture_dataset, thresholds=module.DEFAULT_THRESHOLDS
    )
    assert report.training_only is True
    assert report.holdout_role == "report_only"
    assert report.candidates_independent_of_holdout is True
    admissions = {item.compound_id: item for item in report.drug_admissions}
    assert admissions["BRD-K90000002"].admitted is True
    assert admissions["BRD-K90000006"].admitted is True
    refused = admissions["BRD-K90000007"]
    assert refused.admitted is False
    assert set(refused.reasons) == {
        "insufficient_training_doses",
        "no_training_dose_below_k",
        "no_training_dose_above_k",
    }
    assert report.status == module.STATUS_NOT_TESTABLE
    assert "holdout_below_floor" in report.reasons
    assert report.admitted_compound_ids == ("BRD-K90000002", "BRD-K90000006")
    assert report.refused_compound_ids == ("BRD-K90000007",)


def test_tolerant_fixture_thresholds_reach_ready(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    report = module.admit_candidates(fixture_contract, fixture_dataset)
    assert report.status == module.STATUS_READY
    assert report.reasons == ()
    coverage = report.holdout_coverage
    assert coverage.coverage_complete is True
    assert coverage.min_cells_pass is True
    assert coverage.n_cells == len(fixture_contract.split.revision_sealed_cell_ids)
    assert report.exact_keys.ok is True
    assert report.exact_keys.n_missing_curves == 0
    assert report.exact_keys.n_zero_width_curves == 0
    payload = report.to_dict()
    assert payload["training_admission_digest"] == report.training_admission_digest
    assert payload["ready"] is True


def test_training_admission_ignores_holdout_values_and_mask(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    split = fixture_contract.split
    sealed = set(split.revision_sealed_cell_ids)
    masked_values = _masked_values(fixture_dataset.table.values, fixture_dataset.table.cell_ids, sealed)
    masked = replace(
        fixture_dataset, table=_table_with_values(fixture_dataset, masked_values)
    )
    original = module.training_admission(
        fixture_dataset,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    changed = module.training_admission(
        masked,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    assert original == changed
    assert [item.digest for item in original] == [item.digest for item in changed]
    original_keys = module.training_exact_keys(
        fixture_dataset, split=split, admitted=tuple(item for item in original if item.admitted)
    )
    changed_keys = module.training_exact_keys(
        masked, split=split, admitted=tuple(item for item in changed if item.admitted)
    )
    assert original_keys.digest == changed_keys.digest
    # The report-only holdout coverage does change, which proves the mask was applied.
    coverage_original = module.holdout_coverage(
        fixture_dataset,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    coverage_masked = module.holdout_coverage(
        masked,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    assert coverage_masked.observed_keys == 0
    assert coverage_masked.coverage_fraction == 0.0
    assert coverage_original.observed_keys > 0


def test_training_admission_reacts_to_a_fit_side_change(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    split = fixture_contract.split
    fit = set(split.revision_fit_cell_ids)
    masked_values = _masked_values(fixture_dataset.table.values, fixture_dataset.table.cell_ids, fit)
    masked = replace(
        fixture_dataset, table=_table_with_values(fixture_dataset, masked_values)
    )
    changed = module.training_admission(
        masked,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    assert all(item.admitted is False for item in changed)
    assert all("insufficient_training_cells" in item.reasons for item in changed)


def test_exact_keys_report_missing_curves(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    split = fixture_contract.split
    table = fixture_dataset.table
    values = table.values.copy()
    columns = [
        index
        for index, condition in enumerate(table.conditions)
        if condition.compound_id == "BRD-K90000002"
    ]
    cell = split.revision_fit_cell_ids[0]
    row = table.cell_index(cell)
    values[row, columns] = np.nan
    masked = replace(fixture_dataset, table=_table_with_values(fixture_dataset, values))
    admissions = module.training_admission(
        masked,
        split=split,
        candidates=fixture_contract.candidates,
        thresholds=FIXTURE_THRESHOLDS,
    )
    admitted = tuple(item for item in admissions if item.admitted)
    keys = module.training_exact_keys(masked, split=split, admitted=admitted)
    assert keys.n_missing_curves >= 1
    assert keys.ok is False


def test_admission_refuses_a_missing_potency_reference(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
) -> None:
    contract = _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        potency_reference={},
    )
    report = module.admit_candidates(contract, fixture_dataset)
    admissions = {item.compound_id: item for item in report.drug_admissions}
    for admission in admissions.values():
        assert "missing_potency_reference" in admission.reasons
        assert admission.status == "REFUSED"
    assert report.status == module.STATUS_NOT_TESTABLE


def test_admission_marks_a_dataset_digest_drift_not_testable(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    drifted = replace(fixture_dataset, audit={**dict(fixture_dataset.audit), "drift": True})
    assert drifted.digest != fixture_dataset.digest
    report = module.admit_candidates(fixture_contract, drifted)
    assert report.dataset_digest_matches is False
    assert report.status == module.STATUS_NOT_TESTABLE
    assert "dataset_digest_drift" in report.reasons
    # The training-only gating is still computed (and unchanged) so an auditor
    # can see what a byte drift would have done; only the overall status falls.
    baseline = module.admit_candidates(
        fixture_contract, fixture_dataset, thresholds=FIXTURE_THRESHOLDS
    )
    assert report.training_admission_digest == baseline.training_admission_digest


def test_admission_ignores_holdout_mask_through_the_frozen_api(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    split = fixture_contract.split
    sealed = set(split.revision_sealed_cell_ids)
    masked_values = _masked_values(
        fixture_dataset.table.values, fixture_dataset.table.cell_ids, sealed
    )
    masked = replace(
        fixture_dataset, table=_table_with_values(fixture_dataset, masked_values)
    )
    baseline = module.admit_candidates(
        fixture_contract, fixture_dataset, thresholds=FIXTURE_THRESHOLDS
    )
    changed = module.admit_candidates(
        fixture_contract, masked, thresholds=FIXTURE_THRESHOLDS
    )
    assert baseline.ready is True
    assert changed.drug_admissions == baseline.drug_admissions
    assert changed.training_admission_digest == baseline.training_admission_digest
    # Only the report-only holdout fields and the dataset identity change.
    assert changed.holdout_coverage.observed_keys == 0
    assert changed.dataset_digest_matches is False
    assert changed.status == module.STATUS_NOT_TESTABLE
    assert "dataset_digest_drift" in changed.reasons


def test_select_published_curve_prefers_mts010_whole_curve(
    fixture_dataset: data.StageODataset,
) -> None:
    conditions = [
        condition
        for condition in fixture_dataset.table.conditions
        if condition.compound_id == "BRD-K90000006"
    ]
    selected = module.select_published_curve(conditions)
    assert selected
    assert all(condition.is_redo for condition in selected)
    assert len({condition.dose_uM for condition in selected}) == 4
    original = module.select_published_curve(
        [
            condition
            for condition in fixture_dataset.table.conditions
            if condition.compound_id == "BRD-K90000002"
        ]
    )
    assert not any(condition.is_redo for condition in original)
    assert len({condition.dose_uM for condition in original}) == 4


# ---------------------------------------------------------------------------
# Dataset verification and offline boundary


def test_verify_against_dataset_passes_for_the_tolerant_contract(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    lock = module.lock_contract(fixture_contract)
    result = module.verify_against_dataset(fixture_contract, fixture_dataset, lock=lock)
    assert result.ok is True
    assert result.violations == ()
    assert result.identity.ok is True
    assert result.admission.ready is True
    assert result.digest == module.verify_against_dataset(
        fixture_contract, fixture_dataset, lock=lock
    ).digest


def test_verify_against_dataset_reports_default_floor_failure(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    result = module.verify_against_dataset(
        fixture_contract,
        fixture_dataset,
        thresholds=module.DEFAULT_THRESHOLDS,
    )
    assert result.ok is False
    assert "admission_not_testable" in result.violations
    assert "admission_reason:holdout_below_floor" in result.violations


def test_verify_against_dataset_detects_lock_drift(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
    fixture_contract: module.StageO3bContract,
) -> None:
    other = _build_contract(
        fixture_dataset,
        fixture_snapshot,
        fixture_anchors,
        created_at="2026-12-13",
    )
    report = module.verify_contract(other, lock=module.lock_contract(fixture_contract))
    assert "contract_digest_drift" in report.violations
    result = module.verify_against_dataset(
        fixture_contract,
        fixture_dataset,
        lock=module.lock_contract(other),
    )
    assert result.ok is False
    assert "contract_digest_drift" in result.violations


def test_verify_against_dataset_detects_split_and_digest_drift(
    fixture_dataset: data.StageODataset, fixture_contract: module.StageO3bContract
) -> None:
    alternative = data.build_splits(
        fixture_dataset.cells, fixture_dataset.compounds, seed=module.DEFAULT_SEED + 1
    )
    drifted = replace(fixture_dataset, splits=alternative)
    result = module.verify_against_dataset(fixture_contract, drifted)
    assert result.ok is False
    assert "dataset_digest_drift" in result.violations
    assert "cell_split_drift" in result.violations
    assert "outer_split_drift" in result.violations


def test_verify_against_dataset_detects_a_validation_side_candidate(
    fixture_dataset: data.StageODataset,
    fixture_snapshot: module.DataSnapshot,
    fixture_anchors: tuple[module.TargetInhibitionAnchor, ...],
    fixture_contract: module.StageO3bContract,
) -> None:
    compound = fixture_dataset.compound_map()["BRD-K90000001"]
    candidate = module.build_drug_candidate(
        compound,
        drug_class="mek_inhibitor",
        training_potency_reference_uM=0.1,
        potency_reference_source="training_profile_logistic_fit",
        anchor_id="anchor_mek_extra",
    )
    window = module.DrugCandidateWindow(
        schema=module.CANDIDATE_WINDOW_SCHEMA,
        snapshot_digest=fixture_snapshot.digest,
        profile=module.PROFILE_SYNTHETIC,
        fold_scope="o1_drug_train_side_known",
        candidates=(candidate,),
        exclusions=(),
        holdout_used=False,
    )
    anchors = module.build_anchor_table(
        (_anchor("BRD-K90000001", "MEK", "mek_extra", 0.5),),
        snapshot_digest=fixture_snapshot.digest,
    )
    contract = module.build_contract(
        data=fixture_snapshot,
        candidates=window,
        anchors=anchors,
        split=fixture_contract.split,
        profile=module.PROFILE_SYNTHETIC,
        thresholds=FIXTURE_THRESHOLDS,
    )
    result = module.verify_against_dataset(contract, fixture_dataset)
    assert result.ok is False
    assert "candidate_on_validation_drug_fold:BRD-K90000001" in result.violations


def test_module_imports_no_network_package() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & FORBIDDEN_NETWORK_MODULES


def test_contract_locking_works_with_sockets_disabled(
    fixture_contract: module.StageO3bContract,
) -> None:
    with mock.patch.object(socket, "socket", side_effect=AssertionError("network used")):
        lock = module.lock_contract(fixture_contract)
        report = module.verify_contract(fixture_contract, lock=lock)
    assert report.ok is True


# ---------------------------------------------------------------------------
# Real local-only snapshot (skipped when the local snapshot is absent)


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "prism").is_dir() or not (REAL_DATA_ROOT / "depmap").is_dir(),
    reason="local PRISM/DepMap snapshot is not present",
)
def test_real_snapshot_freezes_the_historical_297_111_split_and_stops_without_anchors() -> None:
    dataset = data.load_real_dataset(REAL_DATA_ROOT)
    assert len(dataset.splits.cell.train_ids) == (
        module.ORIGINAL_TRAIN_CELL_COUNT + 72
    )
    assert len(dataset.splits.cell.validation_ids) == module.OUTER_SEALED_CELL_COUNT
    snapshot = module.freeze_data_snapshot(
        REAL_DATA_ROOT,
        profile=module.PROFILE_REAL,
        dataset_digest=dataset.digest,
    )
    assert snapshot.profile == module.PROFILE_REAL
    split = module.seal_inner_split_from_dataset(
        dataset,
        source_snapshot_digest=snapshot.digest,
        profile=module.PROFILE_REAL,
    )
    assert len(split.original_train_cell_ids) == module.ORIGINAL_TRAIN_CELL_COUNT == 297
    assert len(split.outer_sealed_cell_ids) == module.OUTER_SEALED_CELL_COUNT == 111
    assert len(split.historical_exposure.prior_inner_holdout_cell_ids) == 72
    assert split.historical_exposure.virgin_claim_allowed is False
    # The revision sealed side is large enough for the default holdout floor.
    assert len(split.revision_sealed_cell_ids) >= module.DEFAULT_THRESHOLDS.min_holdout_cells
    assert not set(split.revision_sealed_cell_ids) & set(
        split.historical_exposure.prior_inner_holdout_cell_ids
    )
    window = module.build_candidate_window(
        dataset, snapshot_digest=snapshot.digest, profile=module.PROFILE_REAL
    )
    assert len(window.candidates) >= 2
    assert {candidate.drug_class for candidate in window.candidates} == {
        "raf_inhibitor",
        "mek_inhibitor",
    }
    assert window.unanchored_compound_ids == window.compound_ids
    # No independent anchor exists in the repository: arm B (and the whole
    # revision) stops with the design's NOT_TESTABLE outcome.
    with pytest.raises(ContractError) as info:
        module.build_contract_from_dataset(
            dataset, profile=module.PROFILE_REAL, snapshot=snapshot
        )
    assert info.value.report.errors[0].code == "E-EVIDENCE-001"
