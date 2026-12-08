"""Regression tests for the shared ``contract_fail`` diagnostic constructor.

RF-9 replaced the identical local ``def _fail(...)`` helpers with a
``functools.partial(contract_fail, stage=<module default>)`` binding.  These
tests pin the emitted diagnostic (code, path, stage, blocking scope, remedy) so
call sites stay behaviourally unchanged, and pin the default stages of the
modules whose ``_fail`` was left local because its signature or blocking scope
differs.
"""

from __future__ import annotations

import functools
import importlib
import typing
import unittest

import numpy as np

from cytoweave.errors import (
    BlockingScope,
    ContractError,
    DiagnosticStage,
    contract_fail,
)

#: Modules whose identical ``_fail`` bodies were folded onto ``contract_fail``.
CONSOLIDATED: tuple[tuple[str, str], ...] = (
    ("cross_scale", "schema"),
    ("data", "fit"),
    ("feasibility", "fit"),
    ("inference", "fit"),
    ("inference_contracts", "fit"),
    ("interventions", "compile"),
    ("pathway_assembly", "compile"),
    ("retrospective", "fit"),
    ("rhea_source", "compile"),
    ("serialization", "problem"),
    ("stage_g1_manifest", "compile"),
    ("stage_g_real_data", "compile"),
    ("stage_g_rhea", "compile"),
)

#: Modules intentionally left alone: their ``_fail`` differs (path-first
#: signature, a ``code`` default, a conditional blocking scope, or an
#: ``origin`` remapping) and cannot be reproduced by a partial binding alone.
UNTOUCHED: tuple[tuple[str, str, str], ...] = (
    # (module, default stage, default blocking scope)
    ("cache", "run", "run"),
    ("constraints", "fit", "fit"),
    ("intensity_omics", "fit", "fit"),
    ("intensity_source", "schema", "schema"),
    ("lifecycle", "model", "model"),
    ("observation", "run", "run"),
    ("omics", "model", "model"),
    ("pathway_omics", "model", "model"),
    ("pathway_source", "compile", "compile"),
    ("rates", "schema", "model"),
    ("reaction", "run", "run"),
    ("real_joint_omics", "fit", "fit"),
    ("transcriptome_source", "schema", "schema"),
)


def _fail_for(module_name: str):
    return importlib.import_module(f"cytoweave.{module_name}")._fail


def _raised_diagnostic(constructor, *args, **kwargs):
    try:
        constructor(*args, **kwargs)
    except ContractError as error:
        return error.report.diagnostics[0]
    raise AssertionError(f"{constructor!r} did not raise ContractError")


def _assert_diagnostic(
    test: unittest.TestCase,
    diagnostic,
    *,
    code: str,
    path: str,
    stage: str,
    blocking_scope: str,
    remedy: str,
) -> None:
    test.assertEqual(diagnostic.code, code)
    test.assertEqual(diagnostic.path, path)
    test.assertEqual(diagnostic.stage, DiagnosticStage(stage))
    test.assertEqual(diagnostic.blocking_scope, BlockingScope(blocking_scope))
    test.assertEqual(diagnostic.remedy, remedy)


class ContractFailHelperTests(unittest.TestCase):
    def test_helper_is_exported(self) -> None:
        from cytoweave import errors

        self.assertIn("contract_fail", errors.__all__)

    def test_helper_is_a_noreturn_raiser(self) -> None:
        hints = typing.get_type_hints(contract_fail)
        self.assertIs(hints["return"], typing.NoReturn)

    def test_helper_requires_stage(self) -> None:
        with self.assertRaises(TypeError):
            contract_fail("E-SCHEMA-001", "/x", "expected", "actual")  # type: ignore[call-arg]

    def test_helper_blocking_scope_follows_stage(self) -> None:
        for stage in ("schema", "model", "compile", "run", "fit"):
            with self.subTest(stage=stage):
                diagnostic = _raised_diagnostic(
                    contract_fail, "E-SCHEMA-001", "/x", "expected", "actual", stage=stage,
                )
                _assert_diagnostic(
                    self, diagnostic,
                    code="E-SCHEMA-001", path="/x", stage=stage,
                    blocking_scope=stage, remedy="",
                )

    def test_helper_forwards_object_ref_and_claim_ids(self) -> None:
        diagnostic = _raised_diagnostic(
            contract_fail,
            "E-SCHEMA-001",
            "/x",
            "expected",
            "actual",
            stage="run",
            object_ref=("variable", "x"),
            claim_ids=("claim.a", "claim.b"),
        )
        self.assertEqual(diagnostic.object_ref, ("variable", "x"))
        self.assertEqual(diagnostic.claim_ids, ("claim.a", "claim.b"))


class ConsolidatedFailTests(unittest.TestCase):
    def test_bindings_use_the_shared_constructor(self) -> None:
        for module_name, stage in CONSOLIDATED:
            with self.subTest(module=module_name):
                fail = _fail_for(module_name)
                self.assertIsInstance(fail, functools.partial)
                self.assertIs(fail.func, contract_fail)
                self.assertEqual(fail.keywords["stage"], DiagnosticStage(stage))

    def test_default_diagnostic_is_unchanged(self) -> None:
        for module_name, stage in CONSOLIDATED:
            with self.subTest(module=module_name):
                # Positional call shape used by every existing call site.
                diagnostic = _raised_diagnostic(
                    _fail_for(module_name), "E-SCHEMA-001", "/field", "valid", "invalid",
                )
                _assert_diagnostic(
                    self, diagnostic,
                    code="E-SCHEMA-001", path="/field", stage=stage,
                    blocking_scope=stage, remedy="",
                )

    def test_stage_and_remedy_overrides_are_preserved(self) -> None:
        for module_name, _stage in CONSOLIDATED:
            with self.subTest(module=module_name):
                diagnostic = _raised_diagnostic(
                    _fail_for(module_name),
                    "E-NUM-001",
                    "/number",
                    "a finite number",
                    "nan",
                    stage="run",
                    remedy="Use a finite value.",
                )
                _assert_diagnostic(
                    self, diagnostic,
                    code="E-NUM-001", path="/number", stage="run",
                    blocking_scope="run", remedy="Use a finite value.",
                )

    def test_data_module_fail_callable_protocol_still_works(self) -> None:
        from cytoweave._omics_checks import validate_missing_reasons

        diagnostic = _raised_diagnostic(
            validate_missing_reasons,
            {},
            np.array([True]),
            fail=_fail_for("data"),
        )
        _assert_diagnostic(
            self, diagnostic,
            code="E-SCHEMA-001", path="/missing_reason", stage="fit",
            blocking_scope="fit", remedy="",
        )


class UntouchedFailTests(unittest.TestCase):
    """The differing ``_fail`` helpers keep their own defaults."""

    def test_default_stages_are_unchanged(self) -> None:
        for module_name, stage, blocking_scope in UNTOUCHED:
            with self.subTest(module=module_name):
                diagnostic = _raised_diagnostic(
                    _fail_for(module_name),
                    code="E-SCHEMA-001",
                    path="/field",
                    expected="valid",
                    actual="invalid",
                )
                _assert_diagnostic(
                    self, diagnostic,
                    code="E-SCHEMA-001", path="/field", stage=stage,
                    blocking_scope=blocking_scope, remedy="",
                )

    def test_conditional_blocking_scope_is_preserved(self) -> None:
        # ``rates`` reports schema failures against the model scope, not schema.
        diagnostic = _raised_diagnostic(
            _fail_for("rates"),
            code="E-SCHEMA-001",
            path="/field",
            expected="valid",
            actual="invalid",
        )
        self.assertEqual(diagnostic.stage, DiagnosticStage.SCHEMA)
        self.assertEqual(diagnostic.blocking_scope, BlockingScope.MODEL)


if __name__ == "__main__":
    unittest.main()
