import unittest

from cytoweave.errors import (
    BASE_ERROR_CODES,
    CompileStatus,
    ContractError,
    DEFAULT_ERROR_CATALOG,
    Diagnostic,
    FrozenMap,
    Severity,
    TestStatus,
    ValidationReport,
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
        self.assertEqual(DEFAULT_ERROR_CATALOG.version, "1.0.0")
        required = {
            "E-CAP-001", "E-EVENT-001", "E-REF-001", "E-NUM-001",
            "E-CLAIM-001", "E-NOTATION-001", "E-UNIT-002",
            "E-APPROX-001", "E-STATE-001", "E-SERIAL-001",
        }
        self.assertTrue(required.issubset(DEFAULT_ERROR_CATALOG.codes))
        self.assertEqual(len(BASE_ERROR_CODES), len(set(BASE_ERROR_CODES)))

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
