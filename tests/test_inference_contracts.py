"""Acceptance tests for the Stage-G G0 inference contracts.

The contracts are declaration-only: these tests prove the request/readiness
gates reject un-fixed gauges, non-physical time and unsupported capabilities,
and that a fit report cannot claim an accepted or identifiable outcome without
the matching readiness evidence.  No optimizer or solver is executed.
"""

import math
import unittest
from dataclasses import FrozenInstanceError

import cytoweave as cw
from cytoweave import inference_contracts as ic
from cytoweave.errors import FrozenMap


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def contract_code(case, callable_, *args, **kwargs):
    with case.assertRaises(cw.ContractError) as raised:
        callable_(*args, **kwargs)
    errors = raised.exception.report.errors
    case.assertTrue(errors)
    return errors[0].code


def fixed_gauge(nuisance="response_scale", value=1.0):
    return ic.GaugeFixing(
        nuisance_ref=nuisance,
        kind="fixed_value",
        value=value,
        reason="declared reference condition",
    )


def calibrated_gauge(nuisance="response_scale"):
    return ic.GaugeFixing(
        nuisance_ref=nuisance,
        kind="external_calibration",
        value=2.5,
        unit="nM",
        evidence={"sha256": SHA_A, "uri": "calibration.csv"},
        reason="spike-in calibration curve",
    )


def make_request(**overrides):
    values = {
        "request_id": "fit-001",
        "problem_digest": SHA_A,
        "data_digest": SHA_B,
        "parameter_order": ("k_syn", "k_deg"),
        "n_effective_observations": 24,
        "time_kind": "physical_time",
        "observation_scale": "relative",
        "likelihood_ref": "lognormal",
        "likelihood_contributions": ("condition-a", "condition-b"),
        "response_nuisance_ref": "response_scale",
        "gauge_fixings": (fixed_gauge(),),
        "hard_constraint_refs": ("conservation",),
        "claims": ("relative_shape", "time_constant"),
    }
    values.update(overrides)
    return ic.FitRequest(**values)


def evidence(evidence_id, status="PASS", digest=SHA_C, reason=""):
    return ic.EvidenceReference(
        evidence_id=evidence_id,
        status=status,
        digest=digest if status == "PASS" else None,
        reason=reason,
    )


def ready_request():
    return make_request()


def ready_fit_readiness():
    return ic.assess_fit_readiness(ready_request())


def ready_identify_readiness(request=None):
    request = request if request is not None else ready_request()
    return ic.assess_identify_readiness(
        request,
        rank_report=evidence("rank"),
        profile_report=evidence("profile"),
        holdout_report=evidence("holdout"),
        local_rank=request.n_trainable_parameters,
        n_null_directions=0,
        condition_number=12.5,
    )


class StageGErrorCatalogTests(unittest.TestCase):
    def test_extension_catalog_is_versioned_and_adds_gauge_codes(self):
        catalog = ic.INFERENCE_ERROR_CATALOG
        self.assertEqual(catalog.version, "1.2.0")
        self.assertTrue(set(ic.BASE_ERROR_CODES) <= set(catalog.codes))
        self.assertTrue(set(ic.BASE_WARNING_CODES) <= set(catalog.codes))
        for code in ic.STAGE_G_ERROR_CODES:
            self.assertIn(code, catalog)
        self.assertEqual(ic.STAGE_G_ERROR_CODES, ("E-GAUGE-001", "E-GAUGE-002"))
        self.assertEqual(len(catalog.codes), len(set(catalog.codes)))
        # The catalog tracks the new base branch code as well as the gauge set.
        self.assertIn("E-BRANCH-001", catalog)

    def test_new_codes_are_not_silently_reused_for_existing_errors(self):
        catalog = ic.INFERENCE_ERROR_CATALOG
        self.assertNotIn("E-GAUGE-001", cw.DEFAULT_ERROR_CATALOG.codes)
        self.assertEqual(cw.DEFAULT_ERROR_CATALOG.version, "1.1.0")
        self.assertIn("E-TIME-001", catalog)

    def test_registry_is_owned_by_errors_and_reexported_here(self):
        # The registry must live in ``errors.py`` so that it cannot depend on
        # this module; these are the same objects, not a second definition.
        from cytoweave import errors as ec

        self.assertIs(ic.INFERENCE_ERROR_CATALOG, ec.INFERENCE_ERROR_CATALOG)
        self.assertIs(ic.STAGE_G_ERROR_CODES, ec.STAGE_G_ERROR_CODES)
        self.assertFalse(set(ic.STAGE_G_ERROR_CODES) & set(ec.DEFAULT_ERROR_CATALOG.codes))


class GaugeFixingContractTests(unittest.TestCase):
    def test_fixed_value_is_relative_and_immutable(self):
        gauge = fixed_gauge()
        self.assertIs(gauge.kind, ic.GaugeKind.FIXED_VALUE)
        self.assertFalse(gauge.absolute)
        self.assertTrue(gauge.fixed)
        self.assertEqual(len(gauge.digest), 64)
        with self.assertRaises(FrozenInstanceError):
            gauge.value = 2.0
        self.assertIsInstance(gauge.evidence, FrozenMap)

    def test_fixed_value_requires_a_finite_positive_value(self):
        for value in (None, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                code = contract_code(
                    self, ic.GaugeFixing,
                    nuisance_ref="response_scale", kind="fixed_value", value=value,
                )
                self.assertEqual(code, "E-GAUGE-001")

    def test_external_calibration_requires_digest_bound_evidence(self):
        code = contract_code(
            self, ic.GaugeFixing,
            nuisance_ref="response_scale", kind="external_calibration",
            value=2.5, unit="nM", evidence={"uri": "calibration.csv"},
        )
        self.assertEqual(code, "E-GAUGE-001")

    def test_external_calibration_requires_an_absolute_unit(self):
        code = contract_code(
            self, ic.GaugeFixing,
            nuisance_ref="response_scale", kind="external_calibration",
            value=2.5, evidence={"sha256": SHA_A},
        )
        self.assertEqual(code, "E-GAUGE-001")

    def test_external_calibration_is_the_only_absolute_kind(self):
        gauge = calibrated_gauge()
        self.assertTrue(gauge.absolute)
        self.assertEqual(gauge.unit, "nM")
        reference = ic.GaugeFixing(
            nuisance_ref="response_scale", kind="reference_condition",
            reason="normalise to untreated control",
        )
        self.assertFalse(reference.absolute)
        self.assertIsNone(reference.value)


class FitRequestContractTests(unittest.TestCase):
    def test_valid_request_has_deterministic_digest_and_parameter_count(self):
        first = make_request()
        second = make_request()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(len(first.digest), 64)
        self.assertEqual(first.n_trainable_parameters, 2)
        self.assertEqual(first.claims, ("relative_shape", "time_constant"))

    def test_request_is_immutable(self):
        request = make_request()
        with self.assertRaises(FrozenInstanceError):
            request.likelihood_ref = "left_censored_lognormal"
        self.assertIsInstance(request.inference_spec, FrozenMap)
        self.assertIsInstance(request.evidence, FrozenMap)

    def test_bad_digests_are_schema_errors(self):
        for field in ("problem_digest", "data_digest"):
            with self.subTest(field=field):
                code = contract_code(self, make_request, **{field: "not-a-digest"})
                self.assertEqual(code, "E-SCHEMA-001")

    def test_duplicate_parameter_order_is_rejected(self):
        code = contract_code(self, make_request, parameter_order=("k_syn", "k_syn"))
        self.assertEqual(code, "E-SCHEMA-001")

    def test_duplicate_likelihood_contributions_are_rejected(self):
        code = contract_code(
            self, make_request,
            likelihood_contributions=("condition-a", "condition-a"),
        )
        self.assertEqual(code, "E-SCHEMA-001")

    def test_conflicting_gauge_fixings_are_rejected(self):
        code = contract_code(
            self, make_request,
            gauge_fixings=(fixed_gauge(value=1.0), fixed_gauge(value=2.0)),
        )
        self.assertEqual(code, "E-GAUGE-002")

    def test_hard_and_soft_constraint_overlap_is_rejected(self):
        code = contract_code(
            self, make_request,
            soft_constraint_refs=("conservation",),
        )
        self.assertEqual(code, "E-SCHEMA-001")

    def test_unknown_time_kind_is_a_schema_error(self):
        code = contract_code(self, make_request, time_kind="event_order")
        self.assertEqual(code, "E-SCHEMA-001")


class FitReadinessTests(unittest.TestCase):
    def test_physical_time_with_fixed_gauge_is_fit_ready(self):
        request = make_request()
        report = ic.assess_fit_readiness(request)
        self.assertIs(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.fit_ready)
        self.assertTrue(report.ok)
        self.assertTrue(report.gauge_fixed)
        self.assertEqual(report.validation.errors, ())
        self.assertEqual(report.request_digest, request.digest)
        self.assertIn("absolute_concentration", report.disabled_claims)
        self.assertIn("unique_mechanism", report.disabled_claims)
        check_ids = {item.check_id for item in report.checks}
        self.assertIn("time_semantics", check_ids)
        self.assertIn("gauge_fixing", check_ids)
        self.assertIn("observations_sufficiency", check_ids)
        self.assertEqual(len(report.digest), 64)

    def test_readiness_digest_is_deterministic(self):
        self.assertEqual(
            ic.assess_fit_readiness(make_request()).digest,
            ic.assess_fit_readiness(make_request()).digest,
        )

    def test_untimed_and_pseudotime_requests_fail_with_time_code(self):
        for time_kind in ("pseudotime", "untimed", "ordinal", "snapshot"):
            with self.subTest(time_kind=time_kind):
                report = ic.assess_fit_readiness(make_request(time_kind=time_kind))
                self.assertIs(report.status, cw.TestStatus.FAIL)
                self.assertFalse(report.fit_ready)
                self.assertIn("E-TIME-001", report.blocker_codes)
                self.assertIn("time_semantics", report.failed_checks)

    def test_relative_scale_without_gauge_fails_with_gauge_code(self):
        report = ic.assess_fit_readiness(
            make_request(response_nuisance_ref=None, gauge_fixings=())
        )
        self.assertFalse(report.fit_ready)
        self.assertFalse(report.gauge_fixed)
        self.assertIn("E-GAUGE-001", report.blocker_codes)
        self.assertIn("gauge_fixing", report.failed_checks)

    def test_gauge_for_another_nuisance_does_not_fix_the_response_scale(self):
        report = ic.assess_fit_readiness(
            make_request(gauge_fixings=(fixed_gauge(nuisance="detection_limit"),))
        )
        self.assertFalse(report.fit_ready)
        self.assertIn("E-GAUGE-001", report.blocker_codes)

    def test_known_synthetic_scale_needs_no_gauge(self):
        report = ic.assess_fit_readiness(make_request(
            observation_scale="synthetic_known",
            response_nuisance_ref=None,
            gauge_fixings=(),
        ))
        self.assertTrue(report.fit_ready)
        self.assertTrue(report.gauge_fixed)
        self.assertIs(report.status, cw.TestStatus.PASS)

    def test_calibrated_absolute_scale_requires_calibration_evidence(self):
        unbacked = ic.assess_fit_readiness(
            make_request(observation_scale="calibrated_absolute")
        )
        self.assertFalse(unbacked.fit_ready)
        self.assertIn("E-GAUGE-001", unbacked.blocker_codes)
        self.assertIn("calibration_evidence", unbacked.failed_checks)

    def test_calibrated_absolute_scale_is_declared_but_absolute_claims_stay_disabled(self):
        request = make_request(
            observation_scale="calibrated_absolute",
            calibration_digest=SHA_C,
        )
        report = ic.assess_fit_readiness(request)
        self.assertTrue(report.fit_ready)
        self.assertIn("absolute_concentration", report.disabled_claims)
        blocked = ic.assess_fit_readiness(request.updated(claims=("absolute_concentration",)))
        self.assertIn("E-CLAIM-001", blocked.blocker_codes)

    def test_insufficient_effective_observations_are_not_testable_not_pass(self):
        report = ic.assess_fit_readiness(make_request(n_effective_observations=2))
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(report.fit_ready)
        self.assertTrue(report.validation.ok)
        self.assertIn("observations_sufficiency", report.failed_checks)

    def test_unsupported_backend_and_likelihood_are_capability_errors(self):
        for overrides in ({"backend": "CME"}, {"likelihood_ref": "ssa_path_likelihood"}):
            with self.subTest(overrides=overrides):
                report = ic.assess_fit_readiness(make_request(**overrides))
                self.assertFalse(report.fit_ready)
                self.assertIn("E-CAP-001", report.blocker_codes)

    def test_unsupported_soft_term_is_a_capability_error(self):
        report = ic.assess_fit_readiness(make_request(
            soft_constraint_refs=("prior_mass",),
            soft_differentiable=False,
        ))
        self.assertFalse(report.fit_ready)
        self.assertIn("E-CAP-001", report.blocker_codes)

    def test_disabled_claim_request_is_a_claim_error(self):
        for claim in ("absolute_rate", "flux", "protein_activity", "unique_mechanism"):
            with self.subTest(claim=claim):
                report = ic.assess_fit_readiness(make_request(claims=(claim,)))
                self.assertFalse(report.fit_ready)
                self.assertIn("E-CLAIM-001", report.blocker_codes)


class EvidenceReferenceTests(unittest.TestCase):
    def test_pass_evidence_requires_a_digest(self):
        code = contract_code(
            self, ic.EvidenceReference,
            evidence_id="rank", status="PASS", digest=None,
        )
        self.assertEqual(code, "E-REF-001")

    def test_non_pass_evidence_requires_an_explicit_reason(self):
        code = contract_code(
            self, ic.EvidenceReference,
            evidence_id="rank", status="NOT_TESTABLE", reason="",
        )
        self.assertEqual(code, "E-SCHEMA-001")

    def test_non_pass_evidence_with_reason_is_constructible(self):
        reference = evidence("profile", status="NOT_TESTABLE", reason="flat profile")
        self.assertIs(reference.status, cw.TestStatus.NOT_TESTABLE)


class IdentifyReadinessTests(unittest.TestCase):
    def test_missing_rank_profile_and_holdout_evidence_is_not_testable(self):
        report = ic.assess_identify_readiness(make_request())
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(report.identify_ready)
        self.assertIn("rank_report", report.failed_checks)
        self.assertIn("profile_report", report.failed_checks)
        self.assertIn("holdout_report", report.failed_checks)
        self.assertIn("global_identifiability", report.disabled_claims)

    def test_full_digest_bound_evidence_is_identify_ready(self):
        request = make_request()
        report = ready_identify_readiness(request)
        self.assertIs(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.identify_ready)
        self.assertEqual(report.local_rank, 2)
        self.assertEqual(report.n_null_directions, 0)
        self.assertEqual(report.condition_number, 12.5)
        self.assertEqual(report.request_digest, request.digest)
        self.assertEqual(len(report.digest), 64)

    def test_rank_deficiency_is_not_testable(self):
        request = make_request()
        report = ic.assess_identify_readiness(
            request,
            rank_report=evidence("rank"),
            profile_report=evidence("profile"),
            holdout_report=evidence("holdout"),
            local_rank=1,
            n_null_directions=1,
        )
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertFalse(report.identify_ready)
        self.assertIn("local_rank", report.failed_checks)

    def test_insufficient_observations_block_identification(self):
        request = make_request(n_effective_observations=2)
        report = ready_identify_readiness(request)
        self.assertFalse(report.identify_ready)
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)

    def test_failed_evidence_report_blocks_identification(self):
        request = make_request()
        report = ic.assess_identify_readiness(
            request,
            rank_report=evidence("rank"),
            profile_report=evidence("profile", status="FAIL", reason="not covered"),
            holdout_report=evidence("holdout"),
            local_rank=2,
            n_null_directions=0,
        )
        self.assertIs(report.status, cw.TestStatus.FAIL)
        self.assertFalse(report.identify_ready)

    def test_untimed_request_blocks_identification_through_fit_gate(self):
        report = ready_identify_readiness(make_request(time_kind="pseudotime"))
        self.assertFalse(report.identify_ready)
        self.assertIn("E-TIME-001", report.blocker_codes)

    def test_fit_readiness_from_another_request_is_rejected(self):
        other = make_request(request_id="fit-002", data_digest=SHA_C)
        readiness = ic.assess_fit_readiness(other)
        code = contract_code(
            self, ic.assess_identify_readiness, make_request(), fit_readiness=readiness,
        )
        self.assertEqual(code, "E-REF-001")

    def test_rank_larger_than_parameter_count_is_a_schema_error(self):
        code = contract_code(
            self, ic.assess_identify_readiness, make_request(), local_rank=3,
        )
        self.assertEqual(code, "E-SCHEMA-001")


class FitReportTests(unittest.TestCase):
    def optimum_report(self, **overrides):
        request = make_request()
        values = {
            "request_digest": request.digest,
            "parameter_order": request.parameter_order,
            "status": "OPTIMUM",
            "readiness": ic.assess_fit_readiness(request),
            "parameter_estimates": {
                "k_syn": {"value": 0.5, "unit": "1/s"},
                "k_deg": {"value": 0.1, "unit": "1/s"},
            },
            "hard_constraint_status": "PASS",
            "objective": {"total": 12.5, "terms": ("conditional_likelihood",)},
            "claims": ("relative_shape",),
        }
        values.update(overrides)
        return ic.FitReport(**values)

    def test_accepted_optimum_is_constructible_and_deterministic(self):
        first = self.optimum_report()
        second = self.optimum_report()
        self.assertIs(first.status, ic.FitStatus.OPTIMUM)
        self.assertTrue(first.fit_ready)
        self.assertEqual(first.digest, second.digest)
        self.assertIsInstance(first.parameter_estimates, FrozenMap)
        self.assertIsInstance(first.objective, FrozenMap)
        self.assertIn("absolute_concentration", first.disabled_claims)

    def test_accepted_status_requires_fit_readiness(self):
        request = make_request(time_kind="pseudotime")
        code = contract_code(
            self, self.optimum_report,
            request_digest=request.digest,
            readiness=ic.assess_fit_readiness(request),
        )
        self.assertEqual(code, "E-CLAIM-001")

    def test_identifiable_status_requires_identification_gate(self):
        code = contract_code(self, self.optimum_report, status="IDENTIFIABLE")
        self.assertEqual(code, "E-CLAIM-001")

    def test_identifiable_status_with_ready_identification_is_constructible(self):
        request = make_request()
        report = ic.FitReport(
            request_digest=request.digest,
            parameter_order=request.parameter_order,
            status="IDENTIFIABLE",
            readiness=ic.assess_fit_readiness(request),
            identification=ready_identify_readiness(request),
            parameter_estimates={"k_syn": {"value": 0.5}, "k_deg": {"value": 0.1}},
        )
        self.assertIs(report.status, ic.FitStatus.IDENTIFIABLE)
        self.assertTrue(report.identify_ready)

    def test_not_testable_report_cannot_carry_point_estimates(self):
        code = contract_code(
            self, self.optimum_report, status="NOT_TESTABLE",
        )
        self.assertEqual(code, "E-CLAIM-001")

    def test_hard_constraint_violation_cannot_hide_under_an_optimum(self):
        code = contract_code(self, self.optimum_report, hard_constraint_status="FAIL")
        self.assertEqual(code, "E-STATE-001")

    def test_disabled_claims_are_rejected(self):
        for claim in ("absolute_concentration", "absolute_rate", "protein_activity"):
            with self.subTest(claim=claim):
                code = contract_code(self, self.optimum_report, claims=(claim,))
                self.assertEqual(code, "E-CLAIM-001")

    def test_readiness_request_digest_must_match(self):
        code = contract_code(self, self.optimum_report, request_digest=SHA_C)
        self.assertEqual(code, "E-REF-001")

    def test_estimate_for_undeclared_parameter_is_a_schema_error(self):
        code = contract_code(
            self, self.optimum_report,
            parameter_estimates={"k_syn": {"value": 0.5}, "k_other": {"value": 1.0}},
        )
        self.assertEqual(code, "E-SCHEMA-001")

    def test_accepted_status_requires_estimates(self):
        code = contract_code(self, self.optimum_report, parameter_estimates={})
        self.assertEqual(code, "E-SCHEMA-001")


class StageBCompatibilityTests(unittest.TestCase):
    def test_legacy_fit_entry_point_is_not_replaced(self):
        from cytoweave import inference

        self.assertIs(cw.fit, inference.fit)
        self.assertFalse(hasattr(ic, "fit"))

    def test_module_surface_is_declaration_only(self):
        for name in (
            "FitRequest",
            "FitReadinessReport",
            "IdentifyReadinessReport",
            "FitReport",
            "GaugeFixing",
            "GaugeKind",
            "FitStatus",
            "ReadinessCheck",
            "EvidenceReference",
            "assess_fit_readiness",
            "assess_identify_readiness",
            "INFERENCE_ERROR_CATALOG",
        ):
            with self.subTest(name=name):
                self.assertIn(name, ic.__all__)
                self.assertTrue(hasattr(ic, name), name)
        self.assertNotIn("fit", ic.__all__)


class G0SemanticsTests(unittest.TestCase):
    def test_contracts_do_not_open_absolute_claims(self):
        report = ready_fit_readiness()
        self.assertTrue(report.validation.ok)
        self.assertIn("absolute_concentration", report.disabled_claims)
        self.assertIn("absolute_rate", report.disabled_claims)
        self.assertIn("protein_activity", report.disabled_claims)
        identification = ready_identify_readiness()
        self.assertIn("global_identifiability", identification.disabled_claims)

    def test_numeric_fields_are_finite(self):
        report = ready_identify_readiness()
        self.assertTrue(math.isfinite(report.condition_number))
        self.assertIsInstance(report.local_rank, int)


if __name__ == "__main__":
    unittest.main()
