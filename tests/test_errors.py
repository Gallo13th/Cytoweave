import unittest
from collections.abc import Mapping

from cytoweave.errors import (
    BASE_ERROR_CODES,
    CompileStatus,
    ContractError,
    DEFAULT_ERROR_CATALOG,
    Diagnostic,
    FrozenMap,
    INFERENCE_ERROR_CATALOG,
    LEGACY_ERROR_ALIASES,
    REGISTERED_ERROR_CODES,
    SOURCE_ERROR_CATALOG,
    SOURCE_ERROR_CODES,
    STAGE_G_ERROR_CODES,
    Severity,
    TestStatus,
    ValidationReport,
    canonical_error_code,
    contract_error,
)


def diagnostic(code="E-SCHEMA-001", severity="ERROR", stage="schema", path="/x"):
    return Diagnostic(
        code=code,
        severity=severity,
        stage=stage,
        path=path,
        object_ref=("variable", "x"),
        expected={"valid": [1, 2]},
        actual={"invalid": [3]},
        blocking_scope="schema" if severity == "ERROR" else None,
        claim_ids=("claim.b", "claim.a"),
        remedy="fix it",
    )


class ErrorContractTests(unittest.TestCase):
    def test_catalog_is_versioned_and_covers_required_codes(self):
        self.assertEqual(DEFAULT_ERROR_CATALOG.version, "1.1.0")
        required = {
            "E-CAP-001", "E-EVENT-001", "E-REF-001", "E-NUM-001",
            "E-CLAIM-001", "E-NOTATION-001", "E-UNIT-002",
            "E-APPROX-001", "E-STATE-001", "E-BRANCH-001", "E-SERIAL-001",
        }
        self.assertTrue(required.issubset(DEFAULT_ERROR_CATALOG.codes))
        self.assertEqual(len(BASE_ERROR_CODES), len(set(BASE_ERROR_CODES)))

    def test_catalog_versions_track_membership(self):
        # NX-1: the base catalog gained E-BRANCH-001, the inference catalog
        # tracks that base and adds the gauge codes, and the source catalog
        # gains the canonical entity-mapping/evidence code.
        # H-1: the source catalog gained the Stage-H structure-validation codes.
        self.assertEqual(SOURCE_ERROR_CATALOG.version, "1.4.0")
        self.assertEqual(INFERENCE_ERROR_CATALOG.version, "1.2.0")
        self.assertIn("E-BRANCH-001", DEFAULT_ERROR_CATALOG)
        self.assertIn("E-SOURCE-004", SOURCE_ERROR_CATALOG)
        self.assertIn("E-KINETICS-001", SOURCE_ERROR_CATALOG)
        for code in (
            "E-DIRECTION-001", "E-COMPARTMENT-001", "E-STOICH-001",
            "E-REGULATION-001", "E-EVIDENCE-001",
        ):
            self.assertIn(code, SOURCE_ERROR_CATALOG)
            self.assertIn(code, REGISTERED_ERROR_CODES)
        self.assertEqual(
            INFERENCE_ERROR_CATALOG.codes,
            DEFAULT_ERROR_CATALOG.codes + STAGE_G_ERROR_CODES,
        )
        for catalog in (DEFAULT_ERROR_CATALOG, INFERENCE_ERROR_CATALOG, SOURCE_ERROR_CATALOG):
            self.assertEqual(len(catalog.codes), len(set(catalog.codes)))

    def test_base_catalog_is_disjoint_from_extension_catalogs(self):
        base = set(DEFAULT_ERROR_CATALOG.codes)
        self.assertFalse(base & set(STAGE_G_ERROR_CODES))
        self.assertFalse(base & set(SOURCE_ERROR_CODES))
        self.assertNotIn("E-GAUGE-001", DEFAULT_ERROR_CATALOG)
        self.assertNotIn("E-SOURCE-003", DEFAULT_ERROR_CATALOG)
        self.assertNotIn("E-SOURCE-004", DEFAULT_ERROR_CATALOG)

    def test_registered_codes_are_the_catalog_union(self):
        union = (
            set(DEFAULT_ERROR_CATALOG.codes)
            | set(INFERENCE_ERROR_CATALOG.codes)
            | set(SOURCE_ERROR_CATALOG.codes)
        )
        self.assertIsInstance(REGISTERED_ERROR_CODES, frozenset)
        self.assertEqual(REGISTERED_ERROR_CODES, frozenset(union))
        # Warning codes are registered diagnostics too: the base catalog carries
        # both severities and there is no separate warning registry.
        self.assertIn("W-NUM-001", REGISTERED_ERROR_CODES)
        self.assertIn("E-SOURCE-004", REGISTERED_ERROR_CODES)
        self.assertIn("E-GAUGE-002", REGISTERED_ERROR_CODES)

    def test_alias_registry_targets_are_registered_and_acyclic(self):
        for alias, canonical in LEGACY_ERROR_ALIASES.items():
            with self.subTest(alias=alias):
                self.assertNotEqual(alias, canonical)  # no self-map
                self.assertIn(canonical, REGISTERED_ERROR_CODES)
                # One-hop table: a canonical target is never itself an alias
                # key, so canonicalization cannot chain or cycle.
                self.assertNotIn(canonical, LEGACY_ERROR_ALIASES)
                self.assertEqual(canonical_error_code(canonical), canonical)
        # The historical multi-segment entity-mapping spelling is frozen as an
        # alias of the canonical source code; both spellings route identically.
        self.assertEqual(LEGACY_ERROR_ALIASES["E-ENTITY-MAP-001"], "E-SOURCE-004")
        self.assertEqual(canonical_error_code("E-ENTITY-MAP-001"), "E-SOURCE-004")

    def test_legacy_spellings_are_accepted_without_rewriting(self):
        for legacy, canonical in (
            ("E-ENTITY-MAP-001", "E-SOURCE-004"),
            ("E-SOURCE-CONFLICT", "E-SOURCE-003"),
        ):
            with self.subTest(legacy=legacy):
                item = diagnostic(code=legacy)
                self.assertEqual(item.code, legacy)
                self.assertEqual(canonical_error_code(item.code), canonical)
        canonical_item = diagnostic(code="E-SOURCE-004")
        self.assertEqual(canonical_item.code, "E-SOURCE-004")
        report = ValidationReport((
            diagnostic(code="E-ENTITY-MAP-001", path="/a"),
            diagnostic(code="E-SOURCE-004", path="/b"),
        ))
        self.assertEqual(
            {canonical_error_code(item.code) for item in report.errors},
            {"E-SOURCE-004"},
        )

    def test_unregistered_codes_are_rejected_at_construction(self):
        dynamic = "E-" + "FAKE" + "-999"
        for code in ("E-FAKE-999", dynamic, "W-FAKE-999", "E-ENTITY-MAP-999"):
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, "unregistered diagnostic code"):
                    diagnostic(code=code)
        # ``contract_error`` cannot bypass construction-time validation either.
        with self.assertRaises(ValueError):
            contract_error("E-FAKE-999", "/x", "registered code", "unknown code")

    def test_branch_code_registered_while_state_code_is_retained(self):
        # RP-3: algebraic/DAE branch ambiguity has its own registered code so
        # routing no longer confuses it with ordinary state-domain errors.
        self.assertIn("E-BRANCH-001", BASE_ERROR_CODES)
        self.assertIn("E-BRANCH-001", DEFAULT_ERROR_CATALOG)
        self.assertIn("E-STATE-001", DEFAULT_ERROR_CATALOG)
        self.assertNotEqual(
            canonical_error_code("E-BRANCH-001"), canonical_error_code("E-STATE-001")
        )

    def test_extension_catalogs_are_owned_by_errors_and_reexported(self):
        # The registry lives in ``errors`` so that it has no reverse import;
        # owner modules re-export the identical objects and names.
        import cytoweave.inference_contracts as inference_contracts
        import cytoweave.pathway_source as pathway_source

        self.assertIs(inference_contracts.INFERENCE_ERROR_CATALOG, INFERENCE_ERROR_CATALOG)
        self.assertIs(inference_contracts.STAGE_G_ERROR_CODES, STAGE_G_ERROR_CODES)
        self.assertIs(pathway_source.SOURCE_ERROR_CATALOG, SOURCE_ERROR_CATALOG)
        self.assertIs(pathway_source.SOURCE_ERROR_CODES, SOURCE_ERROR_CODES)

    def test_legacy_alias_canonicalizes_both_spellings(self):
        # The alias registry is for routing/reporting only: it never rewrites
        # an emitted diagnostic or a published output.
        self.assertIsInstance(LEGACY_ERROR_ALIASES, Mapping)
        self.assertEqual(LEGACY_ERROR_ALIASES["E-SOURCE-CONFLICT"], "E-SOURCE-003")
        self.assertEqual(canonical_error_code("E-SOURCE-CONFLICT"), "E-SOURCE-003")
        self.assertEqual(canonical_error_code("E-SOURCE-003"), "E-SOURCE-003")
        self.assertEqual(
            canonical_error_code(canonical_error_code("E-SOURCE-CONFLICT")),
            "E-SOURCE-003",
        )
        self.assertEqual(canonical_error_code("E-ENTITY-MAP-001"), "E-SOURCE-004")
        self.assertEqual(
            canonical_error_code("E-ENTITY-MAP-001"),
            canonical_error_code("E-SOURCE-004"),
        )
        # Unrelated codes are returned unchanged, including canonical warnings.
        for code in ("E-NUM-001", "W-MAP-001", "E-STATE-001"):
            self.assertEqual(canonical_error_code(code), code)
        with self.assertRaises(TypeError):
            canonical_error_code(None)
        with self.assertRaises(TypeError):
            LEGACY_ERROR_ALIASES["E-SOURCE-CONFLICT"] = "E-SOURCE-003"

    def test_report_sorts_by_stage_path_and_code(self):
        late = diagnostic(path="/z", stage="run")
        second = diagnostic(code="E-UNIT-001", path="/a", stage="model")
        first = diagnostic(code="E-SCHEMA-001", path="/a", stage="model")
        report = ValidationReport((late, second, first))
        self.assertEqual(report.diagnostics, (first, second, late))
        self.assertFalse(report.ok)
        self.assertEqual(len(report.errors), 3)
        self.assertEqual(report.compile_status, CompileStatus.REJECTED)

    def test_warning_does_not_become_success_evidence(self):
        report = ValidationReport((diagnostic(code="W-NUM-001", severity="WARNING"),))
        self.assertTrue(report.ok)
        self.assertEqual(len(report.warnings), 1)
        self.assertEqual(report.compile_status, CompileStatus.COMPILED_WITH_WARNINGS)
        self.assertEqual(TestStatus.NOT_TESTABLE.value, "NOT_TESTABLE")

    def test_merge_returns_new_sorted_report(self):
        left = ValidationReport((diagnostic(path="/b"),))
        right = ValidationReport((diagnostic(path="/a"),))
        merged = left.merge(right)
        self.assertEqual([item.path for item in merged.diagnostics], ["/a", "/b"])
        self.assertEqual(len(left.diagnostics), 1)
        self.assertEqual(len(right.diagnostics), 1)
        self.assertEqual(ValidationReport.combine([left, right]).diagnostics, merged.diagnostics)

    def test_diagnostic_payload_is_deeply_immutable(self):
        expected = {"nested": [1, 2]}
        item = diagnostic()
        object.__setattr__(item, "expected", expected)  # Bypass only to construct input below.
        item = Diagnostic(
            item.code, item.severity, item.stage, item.path, item.object_ref,
            expected, item.actual, item.blocking_scope, item.claim_ids, item.remedy,
        )
        expected["nested"].append(3)
        self.assertEqual(item.expected["nested"], (1, 2))
        self.assertIsInstance(item.expected, FrozenMap)
        with self.assertRaises(AttributeError):
            item.path = "/other"
        with self.assertRaises((AttributeError, TypeError)):
            item.expected["nested"] = ()

    def test_contract_error_helper_constructs_without_raising(self):
        error = contract_error(
            "E-UNIT-001", "/variables/x/unit", "1/s", "unknown",
            object_ref=("variable", "x"), claim_ids=("c1",), remedy="Declare a unit.",
        )
        self.assertIsInstance(error, ContractError)
        self.assertEqual(error.report.errors[0].code, "E-UNIT-001")
        self.assertEqual(error.report.errors[0].blocking_scope.value, "schema")
        self.assertEqual(error.report.errors[0].claim_ids, ("c1",))
        with self.assertRaises(ContractError) as caught:
            raise error
        self.assertIs(caught.exception.report, error.report)

    def test_raise_on_error_only_raises_for_errors(self):
        ValidationReport().raise_on_error()
        with self.assertRaises(ContractError):
            ValidationReport((diagnostic(),)).raise_on_error()


if __name__ == "__main__":
    unittest.main()
