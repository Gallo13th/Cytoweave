"""Tests for the claim-level evidence gate (unfreeze item B)."""

import json
import unittest

import cytoweave as cw

from cytoweave.claims import (
    CLAIM_STATUSES,
    EVIDENCE_NAMES,
    EVIDENCE_VOCABULARY,
    STATUS_ALLOW,
    STATUS_LIMIT,
    STATUS_NOT_TESTABLE,
    ClaimDecision,
    ClaimGateReport,
    ClaimPolicy,
    ClaimRequest,
    evidence_from_count_binding,
    evidence_from_intensity_binding,
    validate_claims,
)
from cytoweave.errors import ContractError


UNTIMED = {"kind": "untimed", "values_ref": None, "unit": None, "origin": None}
COUNT_DATASET = {"uri": "file:///counts.npz", "sha256": "a" * 64, "media_type": "application/x-npz"}
INTENSITY_DATASET = {
    "uri": "file:///intensities.npz",
    "sha256": "b" * 64,
    "media_type": "application/x-npz",
}

EXPECTED_VOCABULARY = {
    "time_role",
    "calibration",
    "boundary",
    "identifiability",
    "mapping_version",
    "dataset_digest",
    "mechanism_mapping",
    "replicate_design",
    "count_likelihood",
    "intensity_calibration",
    "context_match",
}


def _count_model():
    return cw.ModelSpec(
        entities=(cw.EntitySpec("cell", "cell_type"),),
        variables=(
            cw.VariableSpec("X", "cell", "state", "core", (), (), "molecule", "nonnegative_integer"),
        ),
        parameters=(cw.ParameterSpec("q", "1", "unit_interval", bounds=(0, 1)),),
        channels=(
            cw.ReactionSpec("birth", {}, {"X": 1}, {"type": "registered", "version": "1"}),
        ),
        state_order=("X",),
        channel_order=("birth",),
    )


def make_count_binding(family="binomial", time=None):
    """Build a real (synthetic) count DataBinding through the public binders."""

    if family == "binomial":
        kernel = cw.binomial_thinning_kernel("obs", ("X",), "q", observed_axes=("cell", "gene"))
        likelihood = {
            "family": "binomial",
            "support": "nonnegative_integer",
            "form": "conditional",
            "parameter_refs": {"q": "q"},
            "independence_assumptions": ("state_element",),
        }
        operator_type = "thinning"
    elif family == "poisson":
        kernel = cw.poisson_count_kernel("obs", ("X",), scale=1.0, observed_axes=("cell", "gene"))
        likelihood = {
            "family": "poisson",
            "support": "nonnegative_integer",
            "form": "conditional",
            "independence_assumptions": ("state_element",),
        }
        operator_type = "mean_count"
    else:  # pragma: no cover - test helper contract
        raise ValueError(f"unsupported count family {family!r}")
    model = cw.bind_observation(_count_model(), kernel)
    problem = cw.ProblemSpec(
        model=model,
        parameter_bindings={"q": 0.25},
        initial=cw.StateInitial({"X": 2}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )
    spec = cw.ObservationSpec(
        spec_version="1.0.0",
        observation_id="obs",
        modality="scrna_seq",
        dataset_ref=dict(COUNT_DATASET),
        entity_map={"map_version": "synthetic-count-map-1", "entities": ()},
        observed_variables=(
            {
                "name": "Y",
                "values_ref": "values",
                "data_type": "integer",
                "support": "nonnegative_integer",
                "unit": "molecule",
                "semantics": "UMI_count",
                "axes": ("cell", "gene"),
            },
        ),
        state={
            "dynamic_layers": ("CME",),
            "variables": (
                {
                    "state_id": "X",
                    "entity_id": "cell",
                    "semantics": "molecule_count",
                    "unit": "molecule",
                    "support": "nonnegative_integer",
                    "volume_ref": None,
                },
            ),
        },
        coordinates={
            "cell_key": "cell",
            "sample_key": "sample",
            "entity_axis": "gene",
            "time": UNTIMED if time is None else dict(time),
        },
        design={
            "context_key": "context",
            "batch_key": "batch",
            "sample_manifest_ref": "synthetic-count-manifest-1",
        },
        observation_operator={
            "kernel_ref": "obs",
            "operator_type": operator_type,
            "expression_ref": "synthetic:1.0",
            "parameters": {},
            "map_from_state_to_observation": "declared identity mapping",
        },
        likelihood=likelihood,
        intended_claims=("distribution_fit",),
        identifiability={
            "assumptions": ("known_q", "synthetic_data_only"),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": ("absolute_molecule_number", "unique_dynamics"),
        },
        validation={
            "compile_policy_ref": "synthetic-policy",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64"},
            "model_digest": model.model_digest,
        },
    )
    return cw.attach_observation_data(problem, spec)


def make_intensity_binding():
    """Build a real (synthetic) intensity DataBinding through the public binders."""

    model = cw.ModelSpec(
        entities=(cw.EntitySpec("cell", "cell_type"),),
        variables=(
            cw.VariableSpec("C", "cell", "state", "intensity_core", (), (), "mM", "nonnegative_real"),
        ),
        parameters=(),
        channels=(
            cw.ReactionSpec("production", {}, {"C": 1}, {"type": "registered", "version": "1"}),
        ),
        state_order=("C",),
        channel_order=("production",),
    )
    kernel = cw.lognormal_intensity_kernel(
        "intensity_obs", ("C",), 2.0, 0.1, observed_axes=("sample",)
    )
    model = cw.bind_observation(model, kernel)
    problem = cw.ProblemSpec(
        model=model,
        parameter_bindings={},
        initial=cw.StateInitial({"C": 1.0}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )
    spec = cw.ObservationSpec(
        spec_version="1.0.0",
        observation_id="intensity_obs",
        modality="proteomics",
        dataset_ref=dict(INTENSITY_DATASET),
        entity_map={"map_version": "synthetic-intensity-map-1", "entities": ()},
        observed_variables=(
            {
                "name": "I",
                "values_ref": "values",
                "data_type": "float",
                "support": "positive_real",
                "unit": "1",
                "semantics": "protein_abundance",
                "axes": ("sample",),
            },
        ),
        state={
            "dynamic_layers": ("ODE",),
            "variables": (
                {
                    "state_id": "C",
                    "entity_id": "C",
                    "semantics": "continuous_concentration_latent_state",
                    "unit": "mM",
                    "support": "nonnegative_real",
                    "volume_ref": None,
                },
            ),
            "physical_decoder_ref": None,
        },
        coordinates={"sample_key": "sample", "entity_axis": "analyte", "time": dict(UNTIMED)},
        design={
            "context_key": "context",
            "batch_key": "batch",
            "sample_manifest_ref": "synthetic-intensity-manifest-1",
        },
        observation_operator={
            "kernel_ref": "intensity_obs",
            "operator_type": "instrument_response",
            "expression_ref": "lognormal_intensity_response:1.0",
            "parameters": {"response_scale": 2.0, "sigma": 0.1},
            "map_from_state_to_observation": "declared response hypothesis",
        },
        likelihood={
            "family": "lognormal",
            "support": "positive_real",
            "parameter_refs": {"sigma": "sigma"},
            "independence_assumptions": ("state_element",),
        },
        intended_claims=("intensity_distribution_fit",),
        identifiability={
            "assumptions": ("declared_instrument_response_hypothesis",),
            "identifiable_parameter_refs": (),
            "nonidentifiable_claims": ("absolute_concentration",),
        },
        validation={
            "compile_policy_ref": "synthetic-policy",
            "runtime_tests": (),
            "random_seed_policy": {"algorithm": "PCG64"},
            "model_digest": model.model_digest,
        },
    )
    return cw.attach_observation_data(problem, spec)


def _codes(caught):
    return {item.code for item in caught.exception.report.errors}


class EvidenceVocabularyTests(unittest.TestCase):
    def test_vocabulary_is_the_closed_documented_set(self):
        self.assertEqual(set(EVIDENCE_VOCABULARY), EXPECTED_VOCABULARY)
        self.assertEqual(EVIDENCE_NAMES, tuple(sorted(EXPECTED_VOCABULARY)))
        for name, description in EVIDENCE_VOCABULARY.items():
            with self.subTest(name=name):
                self.assertIsInstance(description, str)
                self.assertTrue(description.strip())

    def test_status_vocabulary_is_explicit(self):
        self.assertEqual(CLAIM_STATUSES, (STATUS_ALLOW, STATUS_LIMIT, STATUS_NOT_TESTABLE))


class ValidateClaimsTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {
            "time_role": True,
            "calibration": True,
            "dataset_digest": True,
            "count_likelihood": True,
        }

    def test_all_required_evidence_allows(self):
        request = ClaimRequest(
            "distribution_fit",
            ("calibration", "dataset_digest", "count_likelihood", "time_role"),
            ("distribution_fit",),
        )
        report = validate_claims([request], self.evidence)
        self.assertTrue(report.ok)
        self.assertEqual(report.blocking_claims, ())
        decision = report.decisions[0]
        self.assertEqual(decision.status, STATUS_ALLOW)
        self.assertEqual(decision.missing_evidence, ())
        self.assertEqual(decision.blocking_scope, "")
        self.assertIn("required evidence satisfied", decision.reasons[0])

    def test_no_required_evidence_is_vacuously_allowed(self):
        report = validate_claims([ClaimRequest("schema_only", ())], {})
        self.assertTrue(report.ok)
        self.assertEqual(report.decisions[0].status, STATUS_ALLOW)
        self.assertIn("no evidence is required", report.decisions[0].reasons[0])

    def test_missing_evidence_is_not_testable(self):
        request = ClaimRequest("distribution_fit", ("boundary", "calibration"), ("distribution_fit",))
        report = validate_claims([request], self.evidence)
        self.assertFalse(report.ok)
        self.assertEqual(report.blocking_claims, ("distribution_fit",))
        decision = report.decisions[0]
        self.assertEqual(decision.status, STATUS_NOT_TESTABLE)
        self.assertEqual(decision.missing_evidence, ("boundary",))
        self.assertEqual(decision.blocking_scope, "claim")
        self.assertIn("missing required evidence: boundary", decision.reasons[0])
        self.assertIn("never ALLOW", decision.reasons[1])

    def test_false_evidence_is_not_satisfied(self):
        request = ClaimRequest("distribution_fit", ("calibration",), ("distribution_fit",))
        report = validate_claims([request], {"calibration": False})
        self.assertEqual(report.decisions[0].status, STATUS_NOT_TESTABLE)
        self.assertEqual(report.decisions[0].missing_evidence, ("calibration",))

    def test_descriptive_policy_limits_missing_evidence(self):
        request = ClaimRequest("distribution_fit", ("boundary", "calibration"), ("distribution_fit",))
        policy = ClaimPolicy(descriptive_claims=frozenset({"distribution_fit"}))
        report = validate_claims([request], self.evidence, policy)
        self.assertFalse(report.ok)
        decision = report.decisions[0]
        self.assertEqual(decision.status, STATUS_LIMIT)
        self.assertEqual(decision.missing_evidence, ("boundary",))
        self.assertIn("descriptive-only policy", decision.reasons[1])

    def test_descriptive_policy_can_match_intended_claims(self):
        request = ClaimRequest("fit_block", ("boundary",), ("distribution_fit",))
        policy = ClaimPolicy(descriptive_claims=frozenset({"distribution_fit"}))
        report = validate_claims([request], self.evidence, policy)
        self.assertEqual(report.decisions[0].status, STATUS_LIMIT)

    def test_partial_descriptive_coverage_stays_not_testable(self):
        request = ClaimRequest(
            "fit_block", ("boundary",), ("distribution_fit", "absolute_rate")
        )
        policy = ClaimPolicy(descriptive_claims=frozenset({"distribution_fit"}))
        report = validate_claims([request], self.evidence, policy)
        self.assertEqual(report.decisions[0].status, STATUS_NOT_TESTABLE)

    def test_contradiction_limits_even_with_complete_evidence(self):
        request = ClaimRequest(
            "distribution_fit",
            ("calibration",),
            ("distribution_fit", "absolute_molecule_number"),
        )
        policy = ClaimPolicy(nonidentifiable_claims=frozenset({"absolute_molecule_number"}))
        report = validate_claims([request], self.evidence, policy)
        self.assertFalse(report.ok)
        decision = report.decisions[0]
        self.assertEqual(decision.status, STATUS_LIMIT)
        self.assertEqual(decision.missing_evidence, ())
        self.assertEqual(decision.claim_ids, ("absolute_molecule_number",))
        self.assertIn("declared nonidentifiable claim(s)", decision.reasons[0])
        self.assertIn("absolute_molecule_number", decision.reasons[0])

    def test_contradiction_wins_over_missing_evidence(self):
        request = ClaimRequest(
            "distribution_fit", ("boundary",), ("distribution_fit", "absolute_molecule_number")
        )
        policy = ClaimPolicy(nonidentifiable_claims=frozenset({"absolute_molecule_number"}))
        report = validate_claims([request], self.evidence, policy)
        decision = report.decisions[0]
        self.assertEqual(decision.status, STATUS_LIMIT)
        self.assertEqual(decision.missing_evidence, ("boundary",))
        self.assertIn("missing required evidence: boundary", decision.reasons[-1])

    def test_policy_mapping_is_accepted(self):
        request = ClaimRequest("fit_block", ("boundary",), ("distribution_fit",))
        report = validate_claims(
            [request], self.evidence, {"descriptive_claims": ("fit_block",)}
        )
        self.assertEqual(report.decisions[0].status, STATUS_LIMIT)

    def test_unknown_policy_field_is_a_schema_error(self):
        with self.assertRaises(ContractError) as caught:
            validate_claims([ClaimRequest("c", ())], {}, {"descriptive": ("c",)})
        self.assertEqual(_codes(caught), {"E-SCHEMA-001"})

    def test_unknown_required_evidence_raises_e_claim_001(self):
        with self.assertRaises(ContractError) as caught:
            validate_claims([ClaimRequest("c", ("mechanism_proof",))], {})
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})
        diagnostic = caught.exception.report.errors[0]
        self.assertEqual(diagnostic.stage.value, "claim")
        self.assertIn("mechanism_proof", repr(diagnostic.actual))

    def test_unknown_evidence_key_raises_e_claim_001(self):
        with self.assertRaises(ContractError) as caught:
            validate_claims([ClaimRequest("c", ())], {"mystery_gate": True})
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})

    def test_non_boolean_evidence_is_rejected(self):
        with self.assertRaises(ContractError) as caught:
            validate_claims([ClaimRequest("c", ("calibration",))], {"calibration": 1})
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})

    def test_duplicate_claim_ids_are_rejected(self):
        requests = [ClaimRequest("same", ()), ClaimRequest("same", ())]
        with self.assertRaises(ContractError) as caught:
            validate_claims(requests, {})
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})

    def test_non_claim_request_is_a_schema_error(self):
        with self.assertRaises(ContractError) as caught:
            validate_claims([{"claim_id": "c"}], {})
        self.assertEqual(_codes(caught), {"E-SCHEMA-001"})

    def test_decisions_are_sorted_and_deterministic(self):
        requests = [
            ClaimRequest("zeta", ("calibration",), ("distribution_fit",)),
            ClaimRequest("alpha", ("boundary",), ("absolute_rate",)),
            ClaimRequest("mu", ("boundary", "calibration"), ("distribution_fit",)),
        ]
        first = validate_claims(requests, {"calibration": True})
        second = validate_claims(list(reversed(requests)), {"calibration": True})
        self.assertEqual(
            tuple(item.claim_id for item in first.decisions), ("alpha", "mu", "zeta")
        )
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(
            tuple(item.status for item in first.decisions),
            (STATUS_NOT_TESTABLE, STATUS_NOT_TESTABLE, STATUS_ALLOW),
        )
        self.assertEqual(first.blocking_claims, ("alpha", "mu"))
        self.assertFalse(first.ok)

    def test_to_dict_is_json_safe(self):
        requests = [
            ClaimRequest("b", ("boundary",), ("distribution_fit",)),
            ClaimRequest("a", ("calibration",), ("distribution_fit",)),
        ]
        report = validate_claims(requests, {"calibration": True})
        payload = report.to_dict()
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded), payload)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["blocking_claims"], ["b"])
        self.assertEqual(payload["counts"]["ALLOW"], 1)
        self.assertEqual(payload["counts"]["NOT_TESTABLE"], 1)
        self.assertEqual(
            set(payload["decisions"][0]),
            {"claim_id", "status", "reasons", "missing_evidence", "blocking_scope", "claim_ids"},
        )

    def test_empty_request_set_is_vacuously_ok(self):
        report = validate_claims([], {})
        self.assertTrue(report.ok)
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.blocking_claims, ())

    def test_validate_claims_does_not_mutate_its_inputs(self):
        evidence = {"calibration": True}
        requests = [ClaimRequest("c", ("calibration",), ("distribution_fit",))]
        validate_claims(requests, evidence)
        self.assertEqual(evidence, {"calibration": True})
        self.assertEqual(requests[0].required_evidence, ("calibration",))

    def test_report_rejects_inconsistent_fields(self):
        decision = ClaimDecision("c", STATUS_NOT_TESTABLE, missing_evidence=("boundary",))
        with self.assertRaises(ValueError):
            ClaimGateReport(decisions=(decision,), ok=True, blocking_claims=())
        with self.assertRaises(ValueError):
            ClaimGateReport(decisions=(decision,), ok=False, blocking_claims=("other",))
        with self.assertRaises(ValueError):
            ClaimDecision("c", STATUS_ALLOW, missing_evidence=("boundary",))
        with self.assertRaises(ValueError):
            ClaimDecision("c", "PASS")

    def test_request_normalizes_names_and_freezes_scope(self):
        request = ClaimRequest(
            "Distribution Fit", ("CALIBRATION",), ("Distribution_Fit",), scope={"modality": "scrna_seq"}
        )
        self.assertEqual(request.claim_id, "distribution_fit")
        self.assertEqual(request.required_evidence, ("calibration",))
        self.assertEqual(request.intended_claims, ("distribution_fit",))
        self.assertEqual(request.scope["modality"], "scrna_seq")
        with self.assertRaises(TypeError):
            request.scope["modality"] = "other"


class CountBindingEvidenceTests(unittest.TestCase):
    def test_adapter_projects_only_declared_count_evidence(self):
        evidence = evidence_from_count_binding(make_count_binding())
        self.assertEqual(
            evidence,
            {
                "boundary": True,
                "calibration": True,
                "context_match": True,
                "count_likelihood": True,
                "dataset_digest": True,
                "identifiability": True,
                "mapping_version": True,
                "time_role": True,
            },
        )

    def test_adapter_evidence_allows_only_its_declared_claim(self):
        evidence = evidence_from_count_binding(make_count_binding())
        request = ClaimRequest("fit", tuple(evidence), ("distribution_fit",))
        self.assertTrue(validate_claims([request], evidence).ok)
        strict = ClaimRequest(
            "fit", tuple(sorted(evidence)) + ("mechanism_mapping",), ("distribution_fit",)
        )
        report = validate_claims([strict], evidence)
        self.assertEqual(report.decisions[0].status, STATUS_NOT_TESTABLE)
        self.assertEqual(report.decisions[0].missing_evidence, ("mechanism_mapping",))

    def test_poisson_binding_declares_calibration_and_count_likelihood(self):
        evidence = evidence_from_count_binding(make_count_binding(family="poisson"))
        self.assertTrue(evidence["calibration"])
        self.assertTrue(evidence["count_likelihood"])

    def test_absent_time_declaration_is_not_claimed(self):
        binding = make_count_binding()
        spec = binding.observation_spec
        without_time = spec.updated(
            coordinates={key: value for key, value in spec.coordinates.items() if key != "time"}
        )
        no_time_binding = cw.attach_observation_data(binding.problem, without_time)
        evidence = evidence_from_count_binding(no_time_binding)
        self.assertNotIn("time_role", evidence)
        report = validate_claims([ClaimRequest("fit", ("time_role",), ("distribution_fit",))], evidence)
        self.assertEqual(report.decisions[0].status, STATUS_NOT_TESTABLE)

    def test_adapter_is_read_only(self):
        binding = make_count_binding()
        before = (binding.problem_digest, binding.observation_spec_digest, binding.model_digest)
        evidence_from_count_binding(binding)
        after = (binding.problem_digest, binding.observation_spec_digest, binding.model_digest)
        self.assertEqual(before, after)

    def test_adapter_rejects_intensity_binding(self):
        with self.assertRaises(ContractError) as caught:
            evidence_from_count_binding(make_intensity_binding())
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})

    def test_adapter_rejects_non_binding(self):
        with self.assertRaises(ContractError) as caught:
            evidence_from_count_binding(object())
        self.assertEqual(_codes(caught), {"E-SCHEMA-001"})


class IntensityBindingEvidenceTests(unittest.TestCase):
    def test_adapter_projects_only_declared_intensity_evidence(self):
        evidence = evidence_from_intensity_binding(make_intensity_binding())
        self.assertEqual(
            evidence,
            {
                "boundary": True,
                "context_match": True,
                "dataset_digest": True,
                "identifiability": True,
                "intensity_calibration": True,
                "mapping_version": True,
                "time_role": True,
            },
        )

    def test_count_likelihood_is_not_claimed_for_intensity_data(self):
        evidence = evidence_from_intensity_binding(make_intensity_binding())
        request = ClaimRequest(
            "intensity_fit",
            ("count_likelihood", "intensity_calibration"),
            ("intensity_distribution_fit",),
        )
        report = validate_claims([request], evidence)
        self.assertEqual(report.decisions[0].status, STATUS_NOT_TESTABLE)
        self.assertEqual(report.decisions[0].missing_evidence, ("count_likelihood",))
        allowed = ClaimRequest("intensity_fit", tuple(evidence), ("intensity_distribution_fit",))
        self.assertTrue(validate_claims([allowed], evidence).ok)

    def test_adapter_rejects_count_binding(self):
        with self.assertRaises(ContractError) as caught:
            evidence_from_intensity_binding(make_count_binding())
        self.assertEqual(_codes(caught), {"E-CLAIM-001"})

    def test_adapter_rejects_non_binding(self):
        with self.assertRaises(ContractError) as caught:
            evidence_from_intensity_binding(object())
        self.assertEqual(_codes(caught), {"E-SCHEMA-001"})


if __name__ == "__main__":
    unittest.main()
