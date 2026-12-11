"""Stage M-4 pre-registered literature-claim validation tests.

The tests pin the properties Stage M-4 must guarantee from
``docs/design/stage-m-cell-state-multiomics.md`` §3/§5/§6:

* the pre-registered claim set is frozen before fitting: either the M-2
  dataset's embedded claims or a validated M-1 ``literature_claim_table/v1``
  document; there is no claim-selection or claim-addition parameter and the
  reported evaluated ids always equal the frozen preregistered ids;
* the frozen claim table enforces its pre-registration policy (no post-hoc
  additions, no drug substitution, literature claims are not training labels)
  and an absent drug or an unreviewed claim is ``UNADJUDICATED``;
* the alteration mapping uses only the declared M-2 views (pre-registered
  hotspot matrix, CN focus genes, tissue baseline) and reports the declared
  sample counts and missingness; insufficient groups are ``NOT_TESTABLE``
  without a point estimate;
* ``SUPPORTED``/``CONTRADICTED`` need the direction-adjusted bootstrap interval
  to exclude zero; the mean difference, standardised difference and odds ratio
  are reported with the AUROC/AUPRC pair and its prevalence baseline;
* the tissue/lineage confounding report is explicit, and a claim whose
  direction is explained by the tissue baseline is downgraded to
  ``NOT_TESTABLE`` (design §6);
* shuffled responses, random gene sets, mutation permutation and the
  tissue-only baseline never produce false support beyond the declared
  binomial null allowance;
* the partial-data recovery trains only on training cell lines, predicts
  held-out responses per view and reports ``RECOVERED_FROM_PARTIAL_DATA``
  separately from the raw association;
* the report is frozen with a replayable digest, declares
  ``validation_ready`` for the synthetic fixture only and hard-wires the
  causal/mechanism/absolute claim readiness false with no network use;
* the optional local real-data path refuses without a licence acknowledgement
  and never becomes CI-validation-ready.

Committed fixtures are never modified; custom datasets are self-authored in
memory with the public M-2 dataclasses.
"""

from __future__ import annotations

import ast
import contextlib
from dataclasses import FrozenInstanceError
import importlib.util
import inspect
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.specs import stable_digest
import cytoweave.stage_m_data as stage_m
import cytoweave.stage_m_validation as validation


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "cytoweave" / "stage_m_validation.py"
DATA_FIXTURE = ROOT / "tests" / "fixtures" / "stage_m_data"
CLAIM_TABLE_FIXTURE = ROOT / "tests" / "fixtures" / "stage_m_sources" / "literature_claims.json"
VERIFIER_PATH = ROOT / "tools" / "verify" / "verify_stage_m_validation.py"

#: Reduced deterministic budget of the fixture-level test battery.
CONFIG = validation.ValidationConfig(n_bootstrap=300, negative_control_repetitions=16)
FAST_CONFIG = validation.ValidationConfig(
    n_bootstrap=200, negative_control_repetitions=8, n_folds=4,
)
RIDGE = validation.RidgeViewPredictor()
_BATTERY: dict[str, object] = {}

EXPECTED_STATUSES = {
    "M-C01": "SUPPORTED",
    "M-C02": "UNADJUDICATED",
    "M-C03": "NOT_TESTABLE",
    "M-C04": "SUPPORTED",
    "M-C05": "SUPPORTED",
    "M-C06": "UNADJUDICATED",
    "M-C07": "SUPPORTED",
}


def _fixture_report() -> validation.ValidationReport:
    cached = _BATTERY.get("report")
    if cached is None:
        cached = validation.run_synthetic_validation(
            config=CONFIG, predictor=RIDGE,
        )
        _BATTERY["report"] = cached
    return cached  # type: ignore[return-value]


def _dataset() -> stage_m.MultiOmicsDataset:
    cached = _BATTERY.get("dataset")
    if cached is None:
        cached = stage_m.load_dataset()
        _BATTERY["dataset"] = cached
    return cached  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Self-authored in-memory datasets (never written to the repository)


TEST_GENES: tuple[str, ...] = (
    "ACTB", "AKT1", "ALK", "APC", "BRAF", "EGFR", "ERBB2", "KRAS", "MET",
    "MYC", "PTEN", "TP53",
)


def make_dataset(
    *,
    lines: list[tuple[str, str, str]],
    responses: dict[tuple[str, str], float | None],
    claims: list[stage_m.ClaimRecord],
    mutations: list[tuple[str, str, str, bool]] | None = None,
    cn: list[tuple[str, float]] | None = None,
) -> stage_m.MultiOmicsDataset:
    """Build one self-authored Stage M-2 dataset with the public dataclasses."""

    profiles = tuple(
        sorted(
            (
                stage_m.CellLineProfile(
                    model_id=model_id, name=f"SYN-{model_id}", tissue=tissue,
                    lineage=lineage, ach=f"ACH-{model_id}",
                )
                for model_id, tissue, lineage in lines
            ),
            key=lambda profile: profile.model_id,
        )
    )
    ids = tuple(profile.model_id for profile in profiles)
    rng = np.random.default_rng(20261211)
    values = 5.0 + rng.normal(0.0, 0.4, size=(len(TEST_GENES), len(ids)))
    rna = stage_m.ExpressionMatrix(
        genes=TEST_GENES, model_ids=ids, values=values,
    )
    mutation_records = tuple(
        sorted(
            (
                stage_m.MutationRecord(
                    cell_line=cell_line, gene=gene, variant=variant,
                    hotspot=hotspot,
                )
                for cell_line, gene, variant, hotspot in (mutations or [])
            ),
            key=lambda record: (record.cell_line, record.gene, record.variant),
        )
    )
    cn_source = cn if cn is not None else [
        (model_id, 0.0) for model_id in ids
    ]
    cn_records = tuple(
        sorted(
            (
                stage_m.CopyNumberRecord(
                    cell_line=model_id, gene="BRAF", copy_number=value,
                )
                for model_id, value in cn_source
            ),
            key=lambda record: (record.cell_line, record.gene),
        )
    )
    drugs = sorted({drug for _, drug in responses})
    drug_records = tuple(
        sorted(
            (
                stage_m.DrugResponseRecord(
                    cell_line=model_id, drug=drug,
                    response_value=responses.get((model_id, drug)),
                    unit=stage_m.RESPONSE_UNIT,
                )
                for model_id in ids
                for drug in drugs
            ),
            key=lambda record: (record.cell_line, record.drug),
        )
    )
    return stage_m.MultiOmicsDataset(
        schema=stage_m.DATASET_SCHEMA,
        fixture_id="stage_m_test_custom",
        version="0.0.0-test",
        source_kind="synthetic",
        cell_lines=profiles,
        rna=rna,
        mutations=mutation_records,
        cn=cn_records,
        drug_response=drug_records,
        claims=tuple(claims),
        response_unit=stage_m.RESPONSE_UNIT,
        response_direction=stage_m.RESPONSE_DIRECTION,
        license_id=stage_m.FIXTURE_LICENSE_ID,
        license_uri=stage_m.FIXTURE_LICENSE_URI,
        attribution="Self-authored in-memory Stage M-4 test dataset (CC0-1.0).",
        network_access=False,
        rppa_included=False,
    )


def hotspot_claim(
    claim_id: str, drug: str, direction: str, *, scope: tuple[str, ...] = ("*",),
) -> stage_m.ClaimRecord:
    return stage_m.ClaimRecord(
        claim_id=claim_id,
        biomarker_gene="BRAF",
        alteration_kind="hotspot_mutation",
        alteration_detail="V600E",
        drug=drug,
        drug_class="BRAF_inhibitor",
        expected_direction=direction,
        data_view="mutation",
        tissue_scope=scope,
        pmid="12345678",
        evidence_status="cited",
        role="primary_positive" if direction == "sensitive" else "negative_resistance",
        mapped=True,
        mapping_note="",
    )


def spread_lines() -> list[tuple[str, str, str]]:
    return [
        ("MODEL-T01", "lung", "NSCLC"),
        ("MODEL-T02", "lung", "NSCLC"),
        ("MODEL-T03", "lung", "NSCLC"),
        ("MODEL-T04", "lung", "NSCLC"),
        ("MODEL-T05", "skin", "melanoma"),
        ("MODEL-T06", "skin", "melanoma"),
        ("MODEL-T07", "skin", "melanoma"),
        ("MODEL-T08", "skin", "melanoma"),
        ("MODEL-T09", "breast", "TNBC"),
        ("MODEL-T10", "breast", "TNBC"),
        ("MODEL-T11", "breast", "TNBC"),
        ("MODEL-T12", "breast", "TNBC"),
    ]


def spread_dataset(*, sensitive: bool = True) -> stage_m.MultiOmicsDataset:
    """BRAF V600E spread across tissues with a clear dabrafenib effect."""

    lines = spread_lines()
    mutated = {"MODEL-T01", "MODEL-T03", "MODEL-T06", "MODEL-T08"}
    responses: dict[tuple[str, str], float | None] = {}
    for model_id, _, _ in lines:
        if sensitive:
            responses[(model_id, "dabrafenib")] = (
                -1.45 + (0.05 if model_id in mutated else 0.0)
            ) if model_id in mutated else float(0.05 * (len(model_id) % 3) - 0.05)
        else:
            responses[(model_id, "dabrafenib")] = (
                1.45 + (0.05 if model_id in mutated else 0.0)
            ) if model_id in mutated else float(0.05 * (len(model_id) % 3) - 0.05)
    mutations = [(model_id, "BRAF", "V600E", True) for model_id in sorted(mutated)]
    return make_dataset(
        lines=lines,
        responses=responses,
        claims=[hotspot_claim("M-C91", "dabrafenib", "sensitive")],
        mutations=mutations,
    )


def confounded_dataset() -> stage_m.MultiOmicsDataset:
    """BRAF V600E nested in one tissue; only tissue explains the response."""

    lines = [
        ("MODEL-T01", "lung", "NSCLC"), ("MODEL-T02", "lung", "NSCLC"),
        ("MODEL-T03", "lung", "NSCLC"), ("MODEL-T04", "lung", "NSCLC"),
        ("MODEL-T05", "lung", "NSCLC"), ("MODEL-T06", "lung", "NSCLC"),
        ("MODEL-T07", "skin", "melanoma"), ("MODEL-T08", "skin", "melanoma"),
        ("MODEL-T09", "skin", "melanoma"), ("MODEL-T10", "skin", "melanoma"),
        ("MODEL-T11", "skin", "melanoma"), ("MODEL-T12", "skin", "melanoma"),
    ]
    mutated = {"MODEL-T01", "MODEL-T02", "MODEL-T03"}
    responses: dict[tuple[str, str], float | None] = {}
    for model_id, tissue, _ in lines:
        responses[(model_id, "dabrafenib")] = (
            -1.40 if tissue == "lung" else 0.0
        )
    return make_dataset(
        lines=lines,
        responses=responses,
        claims=[hotspot_claim("M-C92", "dabrafenib", "sensitive")],
        mutations=[(model_id, "BRAF", "V600E", True) for model_id in sorted(mutated)],
    )


def insufficient_dataset() -> stage_m.MultiOmicsDataset:
    lines = spread_lines()
    mutated = {"MODEL-T01", "MODEL-T06"}
    responses = {
        (model_id, "dabrafenib"): (-1.40 if model_id in mutated else 0.0)
        for model_id, _, _ in lines
    }
    return make_dataset(
        lines=lines,
        responses=responses,
        claims=[hotspot_claim("M-C93", "dabrafenib", "sensitive")],
        mutations=[(model_id, "BRAF", "V600E", True) for model_id in sorted(mutated)],
    )


def no_tissue_signal_dataset() -> stage_m.MultiOmicsDataset:
    lines = spread_lines()
    responses = {(model_id, "dabrafenib"): 0.0 for model_id, _, _ in lines}
    confounder = stage_m.ClaimRecord(
        claim_id="M-C94",
        biomarker_gene=None,
        alteration_kind="lineage",
        alteration_detail=None,
        drug=None,
        drug_class=None,
        expected_direction="non_specific",
        data_view="tissue_baseline",
        tissue_scope=("*",),
        pmid=None,
        evidence_status="pre_registered_negative_control",
        role="confounder",
        mapped=True,
        mapping_note="",
    )
    return make_dataset(lines=lines, responses=responses, claims=[confounder])


#: M-1 claim-table helpers (the frozen document shape of design §3).

_LITERATURE_POLICY = {
    "citation_check_before_scoring": True,
    "literature_claims_are_not_training_labels": True,
    "no_drug_substitution": True,
    "post_hoc_additions_forbidden": True,
    "preregistered_before_fit": True,
    "tissue_confounder_mandatory": True,
    "unadjudicated_when_drug_absent": True,
}


def literature_claim(
    claim_id: str,
    *,
    biomarker: str = "ERBB2",
    alteration: str = "amplification",
    direction: str = "sensitive",
    compounds: tuple[str, ...] = ("lapatinib",),
    status: str = "verified",
    role: str = "conditional_positive",
    pmid: str | None = "11248153",
    lineage_scope: tuple[str, ...] = ("pan_cancer",),
) -> dict[str, object]:
    return {
        "claim_id": claim_id,
        "biomarker": biomarker,
        "alteration": alteration,
        "drug": compounds[0] if compounds else None,
        "drug_class": "HER2 inhibitor",
        "direction": direction,
        "pmid": pmid,
        "supporting_pmids": [],
        "citation_checks": [
            {"pmid": pmid, "check": "confirmed", "verified_pmid": pmid,
             "note": "self-authored test citation record"},
        ] if pmid is not None else [],
        "prism_drug_names": list(compounds),
        "drug_selection": "first_available_listed_compound",
        "cancer_context": "pan_cancer",
        "lineage_scope": list(lineage_scope),
        "required_columns": ["depmap_id", "cn_gene_level", "prism_response"],
        "role": role,
        "status": status,
        "drug_absent_policy": "UNADJUDICATED",
        "notes": "self-authored test claim record",
    }


def claim_table(claims: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema": validation.CLAIM_TABLE_SCHEMA,
        "schema_version": 1,
        "table_id": "stage_m_test_claim_table",
        "design_authority": "docs/design/stage-m-cell-state-multiomics.md",
        "frozen_at": "2026-12-11",
        "vocabularies": {
            "direction": sorted(validation.LITERATURE_DIRECTIONS),
            "role": sorted(validation.LITERATURE_ROLES),
            "status": sorted(validation.LITERATURE_REVIEW_STATUSES),
            "citation_check": ["confirmed", "mismatch", "not_checked"],
            "drug_absent_policy": ["UNADJUDICATED"],
            "adjudication": ["NOT_APPLICABLE", "PENDING_CLAIM_REVIEW", "UNADJUDICATED"],
        },
        "policy": dict(_LITERATURE_POLICY),
        "counts": {"claims": len(claims)},
        "claims": claims,
    }


def verifier_module():
    cached = _BATTERY.get("verifier")
    if cached is None:
        spec = importlib.util.spec_from_file_location(
            "verify_stage_m_validation", VERIFIER_PATH,
        )
        if spec is None or spec.loader is None:  # pragma: no cover - committed file
            raise AssertionError("the verifier script could not be imported")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BATTERY["verifier"] = module
        cached = module
    return cached  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Frozen claim table and claim mapping


class ClaimTableTests(unittest.TestCase):
    def test_committed_claim_table_validates_deterministically(self) -> None:
        first = validation.load_claim_table(CLAIM_TABLE_FIXTURE)
        second = validation.load_claim_table(CLAIM_TABLE_FIXTURE)
        self.assertEqual(len(first["claims"]), 7)
        self.assertEqual(
            validation.claim_table_digest(first),
            validation.claim_table_digest(second),
        )
        self.assertEqual(
            validation.claim_table_digest(first),
            stable_digest(validation._plain(first)),
        )

    def test_claim_table_requires_the_frozen_policy(self) -> None:
        table = claim_table([literature_claim("m_test_claim")])
        for key in (
            "post_hoc_additions_forbidden",
            "preregistered_before_fit",
            "literature_claims_are_not_training_labels",
            "no_drug_substitution",
            "unadjudicated_when_drug_absent",
        ):
            tampered = json.loads(json.dumps(table))
            tampered["policy"][key] = False
            with self.assertRaises(ContractError):
                validation.validate_literature_claim_table(tampered)

    def test_claim_table_rejects_duplicate_schema_and_policy_drift(self) -> None:
        table = claim_table([literature_claim("m_test_claim")])
        broken_schema = json.loads(json.dumps(table))
        broken_schema["schema"] = "wrong"
        with self.assertRaises(ContractError):
            validation.validate_literature_claim_table(broken_schema)
        duplicate = json.loads(json.dumps(table))
        duplicate["claims"].append(json.loads(json.dumps(duplicate["claims"][0])))
        with self.assertRaises(ContractError):
            validation.validate_literature_claim_table(duplicate)
        confounded_drug = json.loads(json.dumps(table))
        confounded_drug["claims"][0]["drug_absent_policy"] = None
        with self.assertRaises(ContractError):
            validation.validate_literature_claim_table(confounded_drug)

    def test_reviewed_claim_requires_a_verified_pmid(self) -> None:
        table = claim_table([literature_claim("m_test_claim", pmid=None)])
        with self.assertRaises(ContractError):
            validation.validate_literature_claim_table(table)

    def test_missing_claim_table_path_is_refused(self) -> None:
        with self.assertRaises(ContractError):
            validation.load_claim_table(ROOT / "tests" / "fixtures" / "nope.json")

    def test_committed_claims_map_to_dataset_vocabulary(self) -> None:
        table = validation.load_claim_table(CLAIM_TABLE_FIXTURE)
        claims = validation.claims_from_literature_table(table, _dataset())
        self.assertEqual(len(claims), len(table["claims"]))
        by_id = {claim.claim_id: claim for claim in claims}
        self.assertFalse(by_id["m_braf_v600e_braf_inhibitor"].reviewed)
        self.assertEqual(
            by_id["m_braf_v600e_braf_inhibitor"].tissue_scope, ("skin",),
        )
        self.assertEqual(by_id["m_kras_mutation_mek_inhibitor_resistance"].tissue_scope,
                         ("*",))
        confounder = by_id["m_tissue_lineage_confounder"]
        self.assertEqual(confounder.role, "confounder")
        self.assertTrue(confounder.reviewed)
        self.assertEqual(confounder.direction, "non_specific")

    def test_first_available_compound_and_no_substitution(self) -> None:
        dataset = _dataset()
        approved = claim_table([
            literature_claim(
                "m_test_braf", biomarker="BRAF", alteration="V600E",
                compounds=("vemurafenib", "dabrafenib"),
            ),
            literature_claim(
                "m_test_absent", biomarker="ERBB2",
                compounds=("selumetinib",),
            ),
        ])
        claims = validation.claims_from_literature_table(approved, dataset)
        braf = next(claim for claim in claims if claim.biomarker_gene == "BRAF")
        resolved = dict(validation.resolve_claim_drug(dataset, braf))
        self.assertEqual(resolved["adjudication"], "ADJUDICABLE")
        self.assertEqual(resolved["resolved_drug"], "vemurafenib")
        self.assertTrue(resolved["no_drug_substitution"])
        absent = next(claim for claim in claims if claim.claim_id == "m_test_absent")
        absent_resolution = dict(validation.resolve_claim_drug(dataset, absent))
        self.assertEqual(absent_resolution["adjudication"], "UNADJUDICATED")
        self.assertIsNone(absent_resolution["resolved_drug"])
        self.assertEqual(absent_resolution["reason"], "drug_absent_from_dataset")

    def test_unrepresentable_alteration_is_unadjudicated(self) -> None:
        dataset = _dataset()
        table = claim_table([
            literature_claim(
                "m_test_alk", biomarker="ALK", alteration="fusion",
                compounds=("crizotinib",), pmid="20979469",
            ),
        ])
        claim = validation.claims_from_literature_table(table, dataset)[0]
        self.assertEqual(
            dict(validation.resolve_claim_drug(dataset, claim))["adjudication"],
            "ADJUDICABLE",
        )
        mapping = dict(validation.map_claim_alteration(dataset, claim))
        self.assertEqual(mapping["status"], "UNADJUDICATED")
        self.assertEqual(mapping["reason"], "alteration_annotation_unavailable")
        self.assertEqual(mapping["altered_cell_lines"], [])


# ---------------------------------------------------------------------------
# Pre-registered adjudication on the committed synthetic fixture


class AdjudicationTests(unittest.TestCase):
    def test_expected_statuses(self) -> None:
        report = _fixture_report()
        self.assertEqual(dict(report.claim_statuses()), EXPECTED_STATUSES)
        self.assertEqual(report.claim_count, len(EXPECTED_STATUSES))
        self.assertTrue(report.negative_controls_passed)

    def test_unadjudicated_reasons(self) -> None:
        report = _fixture_report()
        unreviewed = report.claim("M-C02")
        self.assertEqual(unreviewed.status, "UNADJUDICATED")
        self.assertTrue(any("unverified" in reason for reason in unreviewed.reasons))
        unmapped = report.claim("M-C06")
        self.assertEqual(unmapped.status, "UNADJUDICATED")
        self.assertTrue(any("unmapped" in reason for reason in unmapped.reasons))
        for result in (unreviewed, unmapped):
            self.assertIsNone(result.effect)
            self.assertEqual(result.drug_adjudication, "UNADJUDICATED")

    def test_untestable_claim_reports_no_point_estimate(self) -> None:
        result = _fixture_report().claim("M-C03")
        self.assertEqual(result.status, "NOT_TESTABLE")
        self.assertIn("insufficient_altered_samples", result.reasons)
        self.assertIsNone(result.effect)
        self.assertEqual(result.samples.altered_observed, 2)
        self.assertLess(result.samples.altered_observed, validation.MIN_GROUP_SIZE)
        self.assertFalse(result.scope_testable)

    def test_effect_summaries_and_bootstrap_intervals(self) -> None:
        report = _fixture_report()
        for claim_id in ("M-C01", "M-C04", "M-C05"):
            effect = report.claim(claim_id).effect
            self.assertIsNotNone(effect)
            assert effect is not None
            self.assertEqual(effect.direction, "supports")
            self.assertGreater(effect.signed_effect, 0.0)
            self.assertGreater(effect.signed_effect_lower, 0.0)
            self.assertGreaterEqual(
                effect.signed_effect_upper, effect.signed_effect_lower,
            )
            self.assertLessEqual(
                effect.mean_difference_lower, effect.mean_difference_upper,
            )
            self.assertIsNotNone(effect.standardized_difference)
            self.assertIsNotNone(effect.odds_ratio)
            self.assertGreater(effect.odds_ratio, 1.0)
            self.assertIsNotNone(effect.auroc)
            self.assertGreater(effect.auroc, 0.5)
            self.assertIsNotNone(effect.auprc)
            self.assertIsNotNone(effect.auprc_baseline)
            self.assertGreaterEqual(effect.auprc_baseline, 0.0)
            self.assertLessEqual(effect.auprc_baseline, 1.0)
            self.assertIsNotNone(effect.binary_cut)
            self.assertEqual(
                effect.response_unit, stage_m.RESPONSE_UNIT,
            )
            self.assertEqual(effect.n_altered_observed,
                             report.claim(claim_id).samples.altered_observed)
        kras = report.claim("M-C05").effect
        self.assertIsNotNone(kras)
        assert kras is not None
        self.assertEqual(kras.expected_direction, "resistant")

    def test_sample_and_missing_accounting(self) -> None:
        for result in _fixture_report().results:
            samples = result.samples
            self.assertEqual(
                samples.altered_observed + samples.altered_missing,
                samples.altered_cell_lines,
            )
            self.assertEqual(
                samples.reference_observed + samples.reference_missing,
                samples.reference_cell_lines,
            )
            self.assertEqual(
                samples.drug_observed + samples.drug_missing, samples.drug_rows,
            )
            self.assertEqual(
                samples.altered_cell_lines + samples.reference_cell_lines
                + samples.annotation_missing,
                samples.total_cell_lines,
            )

    def test_tissue_scope_evaluation_is_reported(self) -> None:
        report = _fixture_report()
        kras = report.claim("M-C05")
        self.assertTrue(kras.scope_testable)
        self.assertIsNotNone(kras.scope_effect)
        assert kras.scope_effect is not None
        self.assertGreater(kras.scope_effect.signed_effect, 0.0)
        self.assertEqual(
            tuple(sorted(kras.scope_samples.scope)),
            ("colorectal", "lung", "ovary", "pancreas"),
        )
        braf = report.claim("M-C01")
        self.assertFalse(braf.scope_testable)
        self.assertIsNone(braf.scope_effect)
        self.assertIn("tissue_scope_not_estimable", braf.reasons)

    def test_confounding_and_confounder_claim(self) -> None:
        report = _fixture_report()
        for result in report.results:
            if result.claim.role == "confounder":
                self.assertIsNotNone(result.confounder)
                self.assertGreater(result.confounder.signals_detected, 0)
                self.assertEqual(
                    result.status, result.confounder.status,
                )
                continue
            if result.effect is None:
                self.assertIsNone(result.confounding)
                continue
            self.assertIsNotNone(result.confounding)
            assert result.confounding is not None
            self.assertIn(
                result.confounding.verdict,
                ("not_explained", "explained", "collinear_within_tissue_supported",
                 "not_estimable"),
            )
            self.assertEqual(
                result.confounding.confounded,
                result.confounding.verdict == "explained",
            )
            self.assertEqual(
                dict(result.confounding.reference_tissue_counts),
                dict(sorted(result.confounding.reference_tissue_counts)),
            )
        self.assertTrue(report.tissue_lineage_summary)

    def test_association_role_is_auxiliary_and_non_independent(self) -> None:
        report = _fixture_report()
        for result in report.results:
            self.assertEqual(result.association_role, validation.EVIDENCE_ROLE)
        self.assertEqual(
            report.policy["claim_association_role"], validation.EVIDENCE_ROLE,
        )
        self.assertEqual(
            report.policy["holdout_evidence"], validation.PARTIAL_EVIDENCE_LABEL,
        )


# ---------------------------------------------------------------------------
# Supported / contradicted / confounded custom adjudications


class CustomAdjudicationTests(unittest.TestCase):
    def test_contradicted_claim(self) -> None:
        dataset = spread_dataset(sensitive=False)
        report = validation.run_validation(
            dataset, config=FAST_CONFIG, predictor=RIDGE,
        )
        result = report.claim("M-C91")
        self.assertEqual(result.status, "CONTRADICTED")
        effect = result.effect
        self.assertIsNotNone(effect)
        assert effect is not None
        self.assertLess(effect.signed_effect, 0.0)
        self.assertLess(effect.signed_effect_upper, 0.0)
        self.assertEqual(effect.direction, "contradicts")

    def test_supported_claim_within_tissue_variation(self) -> None:
        dataset = spread_dataset(sensitive=True)
        report = validation.run_validation(
            dataset, config=FAST_CONFIG, predictor=RIDGE,
        )
        result = report.claim("M-C91")
        self.assertEqual(result.status, "SUPPORTED")
        self.assertIsNotNone(result.confounding)
        assert result.confounding is not None
        self.assertFalse(result.confounding.confounded)
        self.assertGreater(result.effect.signed_effect, 0.0)

    def test_fully_tissue_explained_claim_is_downgraded(self) -> None:
        dataset = confounded_dataset()
        report = validation.run_validation(
            dataset, config=FAST_CONFIG, predictor=RIDGE,
        )
        result = report.claim("M-C92")
        self.assertEqual(result.status, "NOT_TESTABLE")
        self.assertIn("tissue_baseline_explains_claim", result.reasons)
        self.assertIsNotNone(result.effect)
        self.assertIsNotNone(result.confounding)
        assert result.confounding is not None
        self.assertTrue(result.confounding.confounded)
        self.assertEqual(result.confounding.verdict, "explained")
        self.assertFalse(result.confounding.within_tissue_supportive)
        control = report.control("tissue_only_baseline")
        self.assertTrue(control.passed)
        self.assertEqual(control.false_support, 0)

    def test_insufficient_groups_are_not_testable(self) -> None:
        dataset = insufficient_dataset()
        report = validation.run_validation(
            dataset, config=FAST_CONFIG, predictor=RIDGE,
        )
        result = report.claim("M-C93")
        self.assertEqual(result.status, "NOT_TESTABLE")
        self.assertIn("insufficient_altered_samples", result.reasons)
        self.assertIsNone(result.effect)

    def test_no_tissue_signal_confounder_is_not_supported(self) -> None:
        dataset = no_tissue_signal_dataset()
        report = validation.run_validation(
            dataset, config=FAST_CONFIG, predictor=RIDGE,
        )
        result = report.claim("M-C94")
        self.assertEqual(result.claim.role, "confounder")
        self.assertIn(result.status, ("NOT_TESTABLE", "CONTRADICTED"))
        self.assertIsNotNone(result.confounder)
        assert result.confounder is not None
        self.assertEqual(result.confounder.signals_detected, 0)


class UnadjudicatedRunTests(unittest.TestCase):
    def test_absent_drug_claim_is_unadjudicated(self) -> None:
        table = claim_table([
            literature_claim("m_test_absent", compounds=("selumetinib",)),
        ])
        report = validation.run_validation(
            _dataset(), claim_table=table, config=FAST_CONFIG, predictor=RIDGE,
        )
        self.assertEqual(report.claim_source, validation.CLAIM_SOURCE_LITERATURE)
        self.assertIsNotNone(report.claim_table_digest)
        result = report.claim("m_test_absent")
        self.assertEqual(result.status, "UNADJUDICATED")
        self.assertIn("drug_absent_from_dataset", result.reasons)
        self.assertIsNone(result.resolved_drug)

    def test_unreviewed_claim_gate_on_committed_table(self) -> None:
        report = validation.run_synthetic_validation(
            claim_table=CLAIM_TABLE_FIXTURE, config=FAST_CONFIG, predictor=RIDGE,
        )
        for result in report.results:
            if result.claim.role == "confounder":
                continue
            self.assertEqual(result.status, "UNADJUDICATED")
            self.assertTrue(
                any("unverified" in reason for reason in result.reasons)
            )
        confounder = report.confounder_claim
        self.assertIsNotNone(confounder)
        assert confounder is not None
        self.assertEqual(confounder.status, "SUPPORTED")


# ---------------------------------------------------------------------------
# Negative controls


class NegativeControlTests(unittest.TestCase):
    def test_all_declared_controls_are_present_and_pass(self) -> None:
        report = _fixture_report()
        self.assertEqual(
            [control.control_id for control in report.negative_controls],
            list(validation.CONTROL_KINDS),
        )
        for control in report.negative_controls:
            self.assertTrue(control.passed, control.control_id)
            self.assertLessEqual(
                control.false_support, control.allowed_false_support,
            )
        self.assertTrue(
            report.control("shuffled_response").evaluations > 0,
        )
        self.assertTrue(
            report.control("mutation_permutation").evaluations > 0,
        )

    def test_tissue_only_baseline_records_downgrades(self) -> None:
        control = _fixture_report().control("tissue_only_baseline")
        self.assertEqual(control.false_support, 0)
        self.assertTrue(control.passed)
        self.assertTrue(any("downgraded_by_tissue" in note
                            for note in control.notes))

    def test_no_control_false_support_is_credited(self) -> None:
        report = _fixture_report()
        for control in report.negative_controls:
            if control.kind == "tissue_only_baseline":
                continue
            self.assertEqual(control.supported_rounds, control.false_support)
            self.assertLessEqual(
                control.false_support, control.allowed_false_support,
            )
            self.assertLessEqual(
                control.false_support_rate,
                control.allowed_false_support / control.evaluations + 1e-12,
            )


# ---------------------------------------------------------------------------
# Partial-data recovery


class PartialRecoveryTests(unittest.TestCase):
    def test_recovery_is_reported_separately_from_raw_association(self) -> None:
        partial = _fixture_report().partial
        self.assertTrue(partial.separate_from_raw_association)
        self.assertTrue(partial.uses_heldout_predictions)
        self.assertEqual(partial.label, validation.PARTIAL_EVIDENCE_LABEL)
        self.assertEqual(partial.training_label_source,
                         validation.TRAINING_LABEL_SOURCE)
        for record in partial.results:
            self.assertIn(record.status, validation.RECOVERY_STATUSES)
            self.assertIn(record.raw_status, validation.CLAIM_STATUSES)

    def test_recovered_claims_and_declared_views(self) -> None:
        partial = _fixture_report().partial
        recovered = partial.recovered_claim_ids()
        self.assertIn("M-C01", recovered)
        self.assertIn("M-C04", recovered)
        self.assertIn("M-C05", recovered)
        braf = [record for record in partial.results_for("M-C01")
                if record.view == "mutation"]
        self.assertEqual(braf[0].status, "RECOVERED_FROM_PARTIAL_DATA")
        self.assertTrue(braf[0].skill_beats_global_baseline)
        erbb2 = [record for record in partial.results_for("M-C04")
                 if record.view == "cn"]
        self.assertEqual(erbb2[0].status, "RECOVERED_FROM_PARTIAL_DATA")
        kras = [record for record in partial.results_for("M-C05")
                if record.view == "mutation"]
        self.assertEqual(kras[0].status, "RECOVERED_FROM_PARTIAL_DATA")
        egfr = partial.results_for("M-C03")
        self.assertTrue(all(record.status == "NOT_TESTABLE" for record in egfr))

    def test_predictions_are_holdout_only(self) -> None:
        dataset = _dataset()
        fit = validation.fit_partial_data(dataset, config=FAST_CONFIG,
                                          predictor=RIDGE)
        self.assertEqual(fit.predictor_id, RIDGE.predictor_id)
        self.assertTrue(fit.uses_heldout_predictions)
        split = stage_m.group_splits(
            dataset, scheme="kfold", n_folds=FAST_CONFIG.n_folds,
            seed=FAST_CONFIG.seed, stratify_tissue=True,
        )
        fold = split.fold(0)
        holdout = set(fold.holdout_cell_lines)
        changed_rows = tuple(
            stage_m.DrugResponseRecord(
                cell_line=record.cell_line, drug=record.drug,
                response_value=(
                    record.response_value + 5.0
                    if record.cell_line in holdout and record.response_value is not None
                    else record.response_value
                ),
                unit=record.unit,
            )
            for record in dataset.drug_response
        )
        changed = stage_m.MultiOmicsDataset(**{
            **{
                field: getattr(dataset, field)
                for field in (
                    "schema", "fixture_id", "version", "source_kind", "cell_lines",
                    "rna", "mutations", "cn", "claims", "response_unit",
                    "response_direction", "license_id", "license_uri",
                    "attribution", "network_access", "rppa_included",
                    "fixture_manifest_digest",
                )
            },
            "drug_response": changed_rows,
        })
        changed_fit = validation.fit_partial_data(
            changed, config=FAST_CONFIG, predictor=RIDGE,
        )
        for view in validation.MODEL_VIEWS:
            for drug, per_line in fit.predictions[view].items():
                for model_id, prediction in per_line.items():
                    if model_id in holdout:
                        self.assertAlmostEqual(
                            changed_fit.prediction(view, drug, model_id),
                            prediction, places=12,
                            msg=f"fold-0 prediction leaked the held-out label "
                                f"for {view}/{drug}/{model_id}",
                        )

    def test_default_predictor_uses_stage_m3_when_available(self) -> None:
        from importlib.util import find_spec

        if find_spec("cytoweave.stage_m_model") is None:  # pragma: no cover
            self.skipTest("Stage M-3 is not available")
        predictor = validation.default_predictor(CONFIG)
        self.assertIsInstance(predictor, validation.StageM3Predictor)
        self.assertEqual(predictor.predictor_id, validation.DEFAULT_M3_PREDICTOR_ID)
        report = validation.run_synthetic_validation(config=FAST_CONFIG)
        self.assertEqual(report.partial.predictor_id, validation.DEFAULT_M3_PREDICTOR_ID)
        self.assertTrue(report.partial.uses_heldout_predictions)
        self.assertTrue(report.partial.recovered_claim_ids())


# ---------------------------------------------------------------------------
# Frozen report, determinism, boundaries and readiness


class ReportContractTests(unittest.TestCase):
    def test_report_is_frozen_and_json_serialisable(self) -> None:
        report = _fixture_report()
        with self.assertRaises(FrozenInstanceError):
            report.claim_count = 5  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.claim("M-C01").status = "SUPPORTED"  # type: ignore[misc]
        payload = report.to_dict()
        decoded = json.loads(json.dumps(payload))
        self.assertEqual(decoded["report_digest"], report.digest)
        self.assertEqual(decoded["schema"], validation.VALIDATION_SCHEMA)

    def test_digest_replay_and_determinism(self) -> None:
        first = validation.run_synthetic_validation(
            config=FAST_CONFIG, predictor=RIDGE,
        )
        second = validation.run_synthetic_validation(
            config=FAST_CONFIG, predictor=RIDGE,
        )
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(
            json.dumps(first.to_dict(), sort_keys=True),
            json.dumps(second.to_dict(), sort_keys=True),
        )
        payload = first.to_dict()
        recorded = payload.pop("report_digest")
        self.assertEqual(stable_digest(payload), recorded)
        self.assertEqual(recorded, first.digest)

    def test_config_digest_binds_the_seed_and_budget(self) -> None:
        self.assertNotEqual(
            validation.ValidationConfig(seed=1).digest,
            validation.ValidationConfig(seed=2).digest,
        )
        self.assertNotEqual(
            validation.ValidationConfig(n_bootstrap=100).digest,
            validation.ValidationConfig(n_bootstrap=200).digest,
        )
        with self.assertRaises(ContractError):
            validation.ValidationConfig(n_bootstrap=10)

    def test_claim_set_is_frozen_without_an_addition_parameter(self) -> None:
        parameters = inspect.signature(validation.run_validation).parameters
        self.assertNotIn("claims", parameters)
        report = _fixture_report()
        self.assertEqual(
            report.preregistered_claim_ids, report.evaluated_claim_ids,
        )
        self.assertEqual(
            tuple(result.claim.claim_id for result in report.results),
            report.preregistered_claim_ids,
        )
        self.assertTrue(report.policy["post_hoc_additions_forbidden"])

    def test_readiness_boundaries(self) -> None:
        report = _fixture_report()
        self.assertTrue(report.validation_ready)
        self.assertTrue(report.readiness.validation_ready)
        self.assertTrue(report.readiness.predict_ready)
        self.assertFalse(report.readiness.causal_claim_ready)
        self.assertFalse(report.readiness.mechanism_claim_ready)
        self.assertFalse(report.readiness.absolute_claim_ready)
        self.assertFalse(report.readiness.network_used)
        self.assertTrue(report.readiness.local_real_data_optional)
        self.assertTrue(report.readiness.claim_review_gate_enforced)
        self.assertEqual(report.dataset_source_kind, "synthetic")

    def test_run_validation_rejects_wrong_input_types(self) -> None:
        with self.assertRaises(ContractError):
            validation.run_validation(object())  # type: ignore[arg-type]
        with self.assertRaises(ContractError):
            validation.run_validation(
                _dataset(), claim_table=42,  # type: ignore[arg-type]
                config=FAST_CONFIG, predictor=RIDGE,
            )
        with self.assertRaises(ContractError):
            validation.run_validation(
                _dataset(), config="budget",  # type: ignore[arg-type]
                predictor=RIDGE,
            )

    def test_local_real_data_requires_acknowledgement_and_a_lock(self) -> None:
        with self.assertRaises(ContractError):
            validation.run_local_validation(
                DATA_FIXTURE, license_acknowledged=False,
            )
        with self.assertRaises(ContractError):
            validation.run_local_validation(
                DATA_FIXTURE, license_acknowledged=True,
            )


class NoNetworkAndPackageBoundaryTests(unittest.TestCase):
    def test_module_imports_no_network_package(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(
                    alias.name.split(".")[0] for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        leaked = imported & set(validation.FORBIDDEN_NETWORK_MODULES)
        self.assertEqual(leaked, set())
        self.assertNotIn("__import__", MODULE_PATH.read_text(encoding="utf-8"))

    def test_report_payload_carries_no_path_or_url(self) -> None:
        payload = json.dumps(_fixture_report().to_dict(), sort_keys=True)
        for marker in ("/Users/", "tests/fixtures", "file://", "http://",
                       "https://"):
            self.assertNotIn(marker, payload)

    def test_no_network_call_counter_or_global_state(self) -> None:
        report = _fixture_report()
        self.assertFalse(report.readiness.network_used)
        self.assertFalse(report.policy["network_used"])
        self.assertEqual(report.partial.training_label_source,
                         validation.TRAINING_LABEL_SOURCE)


# ---------------------------------------------------------------------------
# Verifier contract


class VerifierContractTests(unittest.TestCase):
    def test_verifier_synthetic_smoke_passes(self) -> None:
        module = verifier_module()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = module.main(["--synthetic-smoke"])
        self.assertEqual(code, module.EXIT_OK)
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["exit_code"], module.EXIT_OK)
        check_ids = [check["check_id"] for check in summary["checks"]]
        self.assertEqual(
            check_ids,
            ["CLAIM_STATUSES", "NEGATIVE_CONTROLS", "PARTIAL_RECOVERY",
             "CONFOUNDING", "REVIEW_GATE", "DIGEST_REPLAY", "BOUNDARIES"],
        )

    def test_verifier_requires_the_synthetic_smoke_flag(self) -> None:
        module = verifier_module()
        with self.assertRaises(SystemExit):
            module.main([])
        self.assertEqual(module.EXIT_SCHEMA, 2)
        self.assertEqual(module.EXIT_EXPECTATION, 3)

    def test_verifier_bad_claim_table_is_a_schema_failure(self) -> None:
        module = verifier_module()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = module.main([
                "--synthetic-smoke",
                "--claim-table", str(ROOT / "tests" / "fixtures" / "missing.json"),
            ])
        self.assertEqual(code, module.EXIT_SCHEMA)
        self.assertEqual(json.loads(buffer.getvalue())["status"], "FAIL")

    def test_verifier_expectation_failure_exits_three(self) -> None:
        module = verifier_module()
        broken = dict(module.EXPECTED_STATUSES)
        broken["M-C01"] = "CONTRADICTED"
        buffer = io.StringIO()
        with mock.patch.object(module, "EXPECTED_STATUSES", broken), \
                contextlib.redirect_stdout(buffer):
            code = module.main(["--synthetic-smoke"])
        self.assertEqual(code, module.EXIT_EXPECTATION)
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary["status"], "FAIL")
        self.assertEqual(summary["exit_code"], module.EXIT_EXPECTATION)

    def test_verifier_writes_a_json_report(self) -> None:
        module = verifier_module()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "stage-m4.json"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = module.main(["--synthetic-smoke", "--json", str(output)])
            self.assertEqual(code, module.EXIT_OK)
            summary = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertFalse(summary["network_used"])
            self.assertFalse(summary["real_data"])
            self.assertTrue(summary["synthetic_only"])


if __name__ == "__main__":
    unittest.main()
