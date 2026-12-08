"""NX-3 / unfreeze-E numeric float-conversion boundary tests.

Every case enters through a public constructor/function or a real callback, so
the refactored boundary is exercised where a user actually reaches it.  Per
entry point the categories are: an unrepresentable huge integer (both signs),
``bool``, ``NaN``, ``+/-Inf``, valid boundary values, and (for the normal-value
regression) ordinary inputs that must behave exactly as before.  The
unfreeze-E array cases additionally cover array/grid arguments (10**400, NaN,
+/-Inf, bool, valid boundaries) whose conversion used to overflow inside
``np.asarray(..., dtype=float)``.

The only private functions touched directly here are
``specs._representable_float`` (its delegation to the shared kernel) and the
``_numeric`` scalar/array kernels themselves; all are validated through public
validators as well.
"""

from __future__ import annotations

from fractions import Fraction
import unittest

import numpy as np

import cytoweave as cw
from cytoweave import (
    analysis,
    constraints,
    feasibility,
    observation,
    retrospective,
    spatial,
    specs,
)
from cytoweave._numeric import (
    float_or_none,
    representable_array,
    representable_float,
    representable_scalar_or_array,
)
from cytoweave.data import CountDataset, DataReadinessReport
from cytoweave.feasibility import FeasibilityReport
from cytoweave.intensity_data import IntensityDataset


HUGE = 10**400
UNREPRESENTABLE_SCALARS = (
    HUGE,
    -HUGE,
    True,
    False,
    float("nan"),
    float("inf"),
    -float("inf"),
)
KERNEL_STATES = ("X",)


def contract_code_paths(exc: cw.ContractError) -> set[tuple[str, str]]:
    """Collect ``(code, path)`` for every diagnostic in a rejected call."""

    return {(item.code, item.path) for item in exc.report.errors}


def assert_rejected_at(testcase: unittest.TestCase, code: str, path: str, function) -> None:
    """Assert ``function()`` raises ``ContractError`` at ``(code, path)``."""

    with testcase.assertRaises(cw.ContractError) as caught:
        function()
    paths = contract_code_paths(caught.exception)
    testcase.assertIn((code, path), paths, f"expected {(code, path)}, got {sorted(paths)}")


def constant(value):
    """Return a callable that always returns ``value`` (callback result probe)."""

    return lambda parameters: value


def readiness_report() -> DataReadinessReport:
    return DataReadinessReport(
        observation_binding_ready=True,
        simulation_ready=False,
        fit_ready=False,
        identify_ready=False,
        time_kind="untimed",
        n_time_slices=None,
        scope="scalar-boundary test fixture",
        disabled_claims=(),
    )


def count_dataset() -> CountDataset:
    values = np.asarray([[1, 2], [3, 4]], dtype=np.int64)
    return CountDataset(
        observation_id="scalar_count",
        values=values,
        axes=("cell", "gene"),
        unit="molecule",
        semantics="count",
        missing_mask=np.zeros(values.shape, dtype=bool),
        missing_reasons=(),
        coordinates={"cell": ("c0", "c1"), "gene": ("g0", "g1")},
        state_refs=KERNEL_STATES,
        dataset_ref={"sha256": "scalar-boundary"},
        file_sha256="scalar-boundary",
        time={"kind": "untimed"},
        design={},
        model_summary={},
        observation_spec_summary={"observation_spec_digest": "scalar-boundary"},
        kernel_summary={},
        descriptive_statistics={"n_valid": 4, "n_missing": 0},
        readiness=readiness_report(),
    )


def intensity_dataset() -> IntensityDataset:
    values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    return IntensityDataset(
        observation_id="scalar_intensity",
        values=values,
        axes=("sample", "protein"),
        unit="1",
        semantics="protein_intensity",
        missing_mask=np.zeros(values.shape, dtype=bool),
        missing_reasons=(),
        coordinates={"sample": ("s0", "s1"), "protein": ("p0", "p1")},
        state_refs=KERNEL_STATES,
        dataset_ref={"sha256": "scalar-boundary"},
        file_sha256="scalar-boundary",
        time={"kind": "untimed"},
        design={},
        model_summary={},
        observation_spec_summary={"observation_spec_digest": "scalar-boundary"},
        kernel_summary={},
        descriptive_statistics={"n_valid": 4, "n_missing": 0},
        readiness=readiness_report(),
    )


class SharedNumericBoundaryTests(unittest.TestCase):
    """Pure conversion kernel and the ``specs`` delegation contract."""

    def test_representable_float_rejects_non_convertible_scalars(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                self.assertIsNone(representable_float(value))
        for value in (None, "1.0", 1 + 0j, [1.0], np.asarray([1.0])):
            with self.subTest(value=value):
                self.assertIsNone(representable_float(value))

    def test_representable_float_accepts_valid_boundaries(self):
        cases = {
            0: 0.0,
            1: 1.0,
            -1: -1.0,
            2.5: 2.5,
            1e-300: 1e-300,
            1e300: 1e300,
            np.float64(2.5): 2.5,
            np.int64(3): 3.0,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(representable_float(value), expected)
        # Huge integers are rejected, never truncated to the largest float.
        self.assertIsNone(representable_float(HUGE))
        self.assertEqual(representable_float(10**308), 1e308)

    def test_specs_representable_float_delegates_without_change(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                self.assertIsNone(specs._representable_float(value))
        for value, expected in ((2.5, 2.5), (0, 0.0), (1e300, 1e300)):
            with self.subTest(value=value):
                self.assertEqual(specs._representable_float(value), expected)

    def test_specs_public_validation_keeps_reporting_huge_integers(self):
        problem = cw.birth_death_problem()
        bindings = dict(problem.parameter_bindings)
        bindings["k_birth"] = HUGE
        report = cw.validate_problem(problem.updated(parameter_bindings=bindings))
        self.assertFalse(report.ok)
        self.assertIn(
            ("E-NUM-001", "/parameter_bindings/k_birth"),
            {(item.code, item.path) for item in report.diagnostics},
        )
        # Normal-value regression: an ordinary declaration still validates.
        self.assertTrue(cw.validate_problem(problem).ok)


class FeasibilityScalarBoundaryTests(unittest.TestCase):
    """Declared solver scalars and user callback results (``feasibility.py``)."""

    def solve(self, *, objective=1.0, hard_constraints=(), solver_spec=None, bounds=None):
        return feasibility.solve_feasible_parameters(
            None,
            parameter_refs=("a",),
            bounds={"a": (0.0, 1.0)} if bounds is None else bounds,
            objective_spec={"kind": "bounded_callable", "objective": constant(objective)},
            hard_constraints=hard_constraints,
            solver_spec=solver_spec,
        )

    def test_declared_solver_scalars_use_the_numeric_rejection_path(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/solver_spec/ftol",
                    lambda value=value: self.solve(objective=0.0, solver_spec={"ftol": value}),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/solver_spec/feasibility_tolerance",
                    lambda value=value: self.solve(
                        objective=0.0, solver_spec={"feasibility_tolerance": value},
                    ),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/bounds/a/0",
                    lambda value=value: self.solve(
                        objective=0.0, bounds={"a": (value, 1.0)},
                    ),
                )

    def test_callback_objective_boundaries_return_unresolved_report(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                report = self.solve(objective=value)
                self.assertIs(report.status, cw.TestStatus.NUMERICALLY_UNRESOLVED)
                self.assertIn("/objective_spec/objective", report.convergence["message"])

    def test_callback_residual_boundaries_are_reported_at_its_path(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/hard_constraints/hard_constraint_0/residual",
                    lambda value=value: self.solve(hard_constraints=[constant(value)]),
                )

    def test_callback_residual_during_search_returns_unresolved_report(self):
        calls = {"count": 0}

        def residual(parameters):
            calls["count"] += 1
            return 1.0 if calls["count"] == 1 else HUGE

        report = self.solve(hard_constraints=[residual])
        self.assertIs(report.status, cw.TestStatus.NUMERICALLY_UNRESOLVED)
        self.assertEqual(report.convergence["phase"], "optimization")
        self.assertIn("/hard_constraints/hard_constraint_0/residual", report.convergence["message"])

    def test_normal_scalars_still_converge_and_accept_residuals(self):
        report = self.solve(
            objective=0.25,
            hard_constraints=[constant(2.0)],
            solver_spec={"ftol": 1e-9, "feasibility_tolerance": 1e-6},
        )
        self.assertIs(report.status, cw.TestStatus.PASS)
        self.assertTrue(report.feasible)
        self.assertTrue(report.hard_constraints["hard_constraint_0"]["satisfied"])


class ObservationScalarBoundaryTests(unittest.TestCase):
    """Positive values, probabilities, and scale normalisation (``observation.py``)."""

    def test_poisson_scale_rejects_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-OBS-002", "/mean_mapping",
                    lambda value=value: cw.poisson_count_kernel("p", KERNEL_STATES, scale=value),
                )

    def test_lognormal_scale_noise_and_limit_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/response_scale",
                    lambda value=value: cw.lognormal_intensity_kernel("l", KERNEL_STATES, value, 0.3),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/sigma",
                    lambda value=value: cw.lognormal_intensity_kernel("l", KERNEL_STATES, 1.0, value),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/detection_limit",
                    lambda value=value: cw.lognormal_intensity_kernel(
                        "l", KERNEL_STATES, 1.0, 0.3, detection_limit=value,
                    ),
                )

    def test_binomial_probability_rejects_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-OBS-002", "/q",
                    lambda value=value: cw.binomial_thinning_kernel("b", KERNEL_STATES, value),
                )

    def test_valid_boundary_scalars_still_build_exact_kernels(self):
        poisson = cw.poisson_count_kernel("p", KERNEL_STATES, scale=1e-300)
        self.assertEqual(poisson.operator_ref["scale"], 1e-300)
        binomial = cw.binomial_thinning_kernel("b", KERNEL_STATES, 1.0)
        self.assertEqual(binomial.operator_ref["q"], 1.0)
        tiny_q = cw.binomial_thinning_kernel("b2", KERNEL_STATES, 1e-300)
        self.assertEqual(tiny_q.operator_ref["q"], 1e-300)
        lognormal = cw.lognormal_intensity_kernel(
            "l", KERNEL_STATES, 1e300, 1e-300, detection_limit=1e-300,
        )
        self.assertEqual(lognormal.operator_ref["response_scale"], 1e300)
        self.assertEqual(lognormal.operator_ref["sigma"], 1e-300)
        self.assertEqual(lognormal.operator_ref["detection_limit"], 1e-300)


class ConstraintScalarBoundaryTests(unittest.TestCase):
    """Weights, tolerances, and regularizer terms (``constraints.py``)."""

    @staticmethod
    def tolerance_report(tolerance):
        # A zero structural operator isolates the tolerance: every residual entry
        # is exactly zero, so a valid tolerance is the only thing being checked.
        model = cw.birth_death_model().updated(constraints=(
            constraints.linear_conservation("lc", [[0.0]], hardness="SOFT", weight=1.0, tolerance=tolerance),
        ))
        result = {
            "kind": "ode",
            "times": (0.0, 1.0),
            "states": ((1.0,), (1.0,)),
            "derivatives": ((0.0,), (0.0,)),
        }
        return constraints.evaluate_constraints(model, result).residuals[0]

    def test_soft_weight_rejects_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/weight",
                    lambda value=value: constraints.positivity("p", hardness="SOFT", weight=value),
                )

    def test_tolerance_uses_the_declared_value_error_path(self):
        for value in (HUGE, -HUGE, True, False, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                block = self.tolerance_report(value)
                self.assertIs(block.status, cw.TestStatus.NOT_TESTABLE)
                self.assertIn("tolerances must be finite and non-negative", block.metadata["reason"])
        for value in ({"atol": HUGE}, {"rtol": -HUGE}, {"absolute": True}, {"relative": float("nan")}):
            with self.subTest(value=value):
                block = self.tolerance_report(value)
                self.assertIs(block.status, cw.TestStatus.NOT_TESTABLE)
                self.assertIn("tolerances must be finite and non-negative", block.metadata["reason"])

    def test_regularizer_value_and_weight_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/regularizers/r",
                    lambda value=value: constraints.objective(
                        constraints.ConstraintReport(),
                        regularizers={"r": {"value": value, "weight": 1.0}},
                    ),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/regularizers/r",
                    lambda value=value: constraints.objective(
                        constraints.ConstraintReport(),
                        regularizers={"r": {"value": 1.0, "weight": value}},
                    ),
                )

    def test_valid_boundary_values_still_evaluate(self):
        zero = constraints.positivity("p", hardness="SOFT", weight=1e-300)
        self.assertEqual(zero.semantics["weight"], 1e-300)
        for tolerance in (0.0, 1e-300, {"atol": 0.0, "rtol": 1e-9}):
            with self.subTest(tolerance=tolerance):
                block = self.tolerance_report(tolerance)
                self.assertIs(block.status, cw.TestStatus.PASS)
        reduced = constraints.objective(
            constraints.ConstraintReport(),
            regularizers={"r": {"value": 2.0, "weight": 0.5}, "zero": {"value": 4.0, "weight": 0.0}},
        )
        self.assertEqual(reduced.regularizer_terms["r"], 1.0)
        self.assertEqual(reduced.regularizer_terms["zero"], 0.0)


class InferenceScalarBoundaryTests(unittest.TestCase):
    """Optimizer tolerances and predictive-check levels (``inference.py``)."""

    @classmethod
    def setUpClass(cls):
        base = cw.birth_death_problem(
            k_birth=8.0,
            k_death=2.0,
            x0=12,
            time_span=(0.0, 1.0),
            output_grid=np.linspace(0.0, 1.0, 6),
        )
        model = base.model.updated(parameters=tuple(
            item.updated(trainable=True) for item in base.model.parameters
        ))
        kernel = cw.poisson_count_kernel(
            "scalar_counts", KERNEL_STATES, scale=20.0, observed_axes=("time",),
        )
        model = cw.bind_observation(model, kernel)
        problem = base.updated(model=model)
        simulation = cw.simulate(cw.compile(problem, "ODE"), rng=20261202)
        sample = cw.observe(kernel, simulation, None, 20261203)
        data = {
            "kernel_ref": kernel.id,
            "values": sample.values,
            "axes": sample.axes,
            "unit": sample.unit,
            "missing_mask": sample.missing_mask,
            "times": tuple(problem.output_grid),
        }
        cls.fit_result = cw.fit(
            problem, data, ("k_birth", "k_death"), {"maxiter": 2},
        )
        cls.problem = problem
        cls.fit_data = data
        cls.check_spec = {
            "statistics": ("mean",),
            "replicates": 1,
            "seed": 7,
            "alpha": 0.5,
            "interval": 0.95,
        }

    def test_optimizer_tolerance_rejects_unrepresentable(self):
        problem = cw.birth_death_problem()
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/inference_spec/ftol",
                    lambda value=value: cw.fit(
                        problem, {}, ("k_birth",), {"ftol": value},
                    ),
                )

    def test_predictive_alpha_and_interval_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/checks/alpha",
                    lambda value=value: cw.posterior_predictive_check(
                        self.fit_result, {**self.check_spec, "alpha": value},
                    ),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/checks/interval",
                    lambda value=value: cw.posterior_predictive_check(
                        self.fit_result, {**self.check_spec, "interval": value},
                    ),
                )

    def test_valid_levels_and_fit_are_unchanged(self):
        self.assertIsInstance(self.fit_result, cw.FitResult)
        self.assertTrue(
            all(np.isfinite(value) for value in self.fit_result.fitted_parameters.values())
        )
        report = cw.posterior_predictive_check(
            self.fit_result, {**self.check_spec, "alpha": 1e-300, "interval": 1.0 - 1e-16},
        )
        self.assertEqual(len(report.checks), 1)
        self.assertEqual(report.checks[0].alpha, 1e-300)
        self.assertEqual(len(report.checks[0].interval), 2)

    def fit_with_times(self, times):
        return cw.fit(
            self.problem, dict(self.fit_data, times=times),
            ("k_birth", "k_death"), {"maxiter": 2},
        )

    def test_data_time_array_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                times = (value,) + self.fit_data["times"][1:]
                assert_rejected_at(
                    self, "E-NUM-001", "/data/times",
                    lambda times=times: self.fit_with_times(times),
                )

    def test_data_time_array_nonfinite_and_bool_keep_existing_path(self):
        # ``False`` becomes 0.0, which equals this grid's first time, so ``True``
        # is the bool value that exercises the alignment path here.
        for value in (float("nan"), float("inf"), -float("inf"), True):
            with self.subTest(value=value):
                times = (value,) + self.fit_data["times"][1:]
                assert_rejected_at(
                    self, "E-TIME-002", "/data/times",
                    lambda times=times: self.fit_with_times(times),
                )

    def test_valid_time_grid_still_fits(self):
        result = self.fit_with_times(tuple(self.problem.output_grid))
        self.assertIsInstance(result, cw.FitResult)


class OmicsScalarBoundaryTests(unittest.TestCase):
    """Soft weights for count and intensity statistic blocks."""

    def test_omics_soft_weight_rejects_unrepresentable(self):
        dataset = count_dataset()
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/weight",
                    lambda value=value: cw.omics_statistics(
                        "o", dataset, "mean", hardness="SOFT", reduce_axes=("cell",), weight=value,
                    ),
                )

    def test_intensity_soft_weight_rejects_unrepresentable(self):
        dataset = intensity_dataset()
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/weight",
                    lambda value=value: cw.intensity_statistics(
                        "i", dataset, "mean", hardness="SOFT", reduce_axes=("sample",), weight=value,
                    ),
                )

    def test_valid_soft_weights_are_still_stored(self):
        count_spec = cw.omics_statistics(
            "o", count_dataset(), "mean", hardness="SOFT", reduce_axes=("cell",), weight=1e-300,
        )
        self.assertEqual(count_spec.semantics["weight"], 1e-300)
        intensity_spec = cw.intensity_statistics(
            "i", intensity_dataset(), "mean", hardness="SOFT", reduce_axes=("sample",), weight=2.0,
        )
        self.assertEqual(intensity_spec.semantics["weight"], 2.0)


class PathwayCalibrationScalarBoundaryTests(unittest.TestCase):
    """Calibration response scales (``pathway_omics.py``)."""

    @staticmethod
    def calibration(value):
        return cw.ObservationCalibration(
            "calibration",
            "1",
            KERNEL_STATES,
            "molecule",
            "molecule",
            "1",
            {"X": value},
            {"source": "scalar-boundary test"},
        )

    def test_response_scale_rejects_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/response_scales/X",
                    lambda value=value: self.calibration(value),
                )

    def test_valid_response_scale_is_unchanged(self):
        calibration = self.calibration(1e-300)
        self.assertEqual(calibration.response_scales["X"], 1e-300)


class AnalysisScalarBoundaryTests(unittest.TestCase):
    """Root-search tolerances (``analysis.py``)."""

    @classmethod
    def setUpClass(cls):
        cls.compiled = cw.compile(cw.birth_death_problem(), "ODE")

    def test_positive_tolerances_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/residual_atol",
                    lambda value=value: analysis.equilibria(
                        self.compiled, None, [{"X": 1.0}], residual_atol=value,
                    ),
                )
                assert_rejected_at(
                    self, "E-NUM-001", "/merge_atol",
                    lambda value=value: analysis.equilibria(
                        self.compiled, None, [{"X": 1.0}], merge_atol=value,
                    ),
                )

    def test_valid_tolerances_still_find_the_root(self):
        roots = analysis.equilibria(
            self.compiled, None, [{"X": 1.0}], residual_atol=1e-300, merge_atol=1e-300,
        )
        self.assertEqual(len(roots.equilibria), 1)
        self.assertAlmostEqual(float(roots.equilibria[0].values[0]), 4.0, places=6)

    @staticmethod
    def continuation(values):
        return analysis.bifurcation_scan(
            AnalysisScalarBoundaryTests.compiled, "k_birth",
            {"values": values, "initial_guesses": ({"X": 1.0},)},
        )

    def test_continuation_grid_rejects_unrepresentable_values(self):
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/continuation_spec/values",
                    lambda value=value: self.continuation((value,)),
                )

    def test_continuation_grid_nonfinite_and_bool_keep_existing_paths(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-TIME-002", "/continuation_spec/values",
                    lambda value=value: self.continuation((value,)),
                )
        # The legacy NumPy conversion of bools to 0/1 is preserved.
        scan = self.continuation((False, True))
        np.testing.assert_array_equal(scan.parameter_values, (0.0, 1.0))

    def test_valid_boundary_continuation_grid_scans(self):
        scan = self.continuation((0.5, 1.5))
        self.assertEqual(tuple(scan.parameter_values), (0.5, 1.5))
        self.assertEqual(len(scan.points), 2)

    def test_equilibrium_guess_array_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/x",
                    lambda value=value: analysis.equilibria(
                        self.compiled, None, [{"X": value}],
                    ),
                )
        assert_rejected_at(
            self, "E-STATE-001", "/x",
            lambda: analysis.equilibria(self.compiled, None, [{"X": float("nan")}]),
        )


class SpatialScalarBoundaryTests(unittest.TestCase):
    """Boundary-condition scalars (``spatial.py``)."""

    @staticmethod
    def compile_with(left):
        boundary = {"left": left, "right": {"kind": "neumann", "value": 0.0}}
        return cw.compile(cw.diffusion_field_problem(boundary=boundary), "RD_PDE")

    def test_dirichlet_and_neumann_values_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-SCHEMA-001", "/boundary/left/value",
                    lambda value=value: self.compile_with({"kind": "dirichlet", "value": value}),
                )

    def test_robin_coefficients_reject_unrepresentable(self):
        for value in UNREPRESENTABLE_SCALARS:
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-SCHEMA-001", "/boundary/left/h",
                    lambda value=value: self.compile_with(
                        {"kind": "robin", "h": value, "external": 1.0},
                    ),
                )
                assert_rejected_at(
                    self, "E-SCHEMA-001", "/boundary/left/external",
                    lambda value=value: self.compile_with(
                        {"kind": "robin", "h": 0.3, "external": value},
                    ),
                )

    def test_negative_robin_coefficient_keeps_its_range_diagnostic(self):
        assert_rejected_at(
            self, "E-NUM-001", "/boundary/left/h",
            lambda: self.compile_with({"kind": "robin", "h": -1.0, "external": 1.0}),
        )

    def test_valid_boundary_values_still_compile(self):
        periodic = cw.diffusion_field_problem(profile="periodic_sine")
        self.assertIsNotNone(cw.compile(periodic, "RD_PDE"))
        robin = self.compile_with({"kind": "robin", "h": 1e-300, "external": 1e-300})
        self.assertIsNotNone(robin)

    def test_diffusion_scalar_and_array_reject_unrepresentable(self):
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-UNIT-002", "/boundary/diffusion",
                    lambda value=value: cw.compile(
                        cw.diffusion_field_problem(diffusion=value), "RD_PDE",
                    ),
                )
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-UNIT-002", "/boundary/diffusion",
                    lambda value=value: cw.compile(
                        cw.diffusion_field_problem(diffusion=value), "RD_PDE",
                    ),
                )
        assert_rejected_at(
            self, "E-UNIT-002", "/boundary/diffusion",
            lambda: cw.compile(cw.diffusion_field_problem(diffusion=[HUGE]), "RD_PDE"),
        )

    def test_grid_coordinate_array_rejects_unrepresentable(self):
        base = cw.diffusion_field_problem()
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                grid = dict(base.initial.grid)
                grid["coordinates"] = (0.0, value, 2.0)
                problem = base.updated(initial=specs.FieldInitial(values=base.initial.values, grid=grid))
                assert_rejected_at(
                    self, "E-SPACE-001", "/initial/grid/coordinates",
                    lambda problem=problem: cw.compile(problem, "RD_PDE"),
                )
        grid = dict(base.initial.grid)
        grid["coordinates"] = (0.0, float("nan"), 2.0)
        problem = base.updated(initial=specs.FieldInitial(values=base.initial.values, grid=grid))
        assert_rejected_at(
            self, "E-SPACE-001", "/initial/grid/coordinates",
            lambda: cw.compile(problem, "RD_PDE"),
        )

    def test_valid_boundary_diffusion_still_compiles(self):
        compiled = cw.compile(cw.diffusion_field_problem(diffusion=1e-300), "RD_PDE")
        self.assertEqual(compiled.problem.boundary["diffusion"]["U"], 1e-300)

    def test_runtime_field_array_rejects_unrepresentable(self):
        compiled = cw.compile(cw.diffusion_field_problem(), "RD_PDE")
        spaces = len(compiled.problem.initial.grid["coordinates"])
        for field in ({"U": [HUGE] * spaces}, [HUGE] * spaces):
            with self.subTest(field_type=type(field).__name__):
                assert_rejected_at(
                    self, "E-SPACE-001", "/field",
                    lambda field=field: spatial.field_evolution(compiled, field, t=0.0),
                )
        assert_rejected_at(
            self, "E-SPACE-001", "/field",
            lambda: spatial.boundary_residual(
                compiled, {"U": [float("nan")] * spaces}, t=0.0,
            ),
        )

    def test_runtime_evaluation_time_rejects_unrepresentable(self):
        compiled = cw.compile(cw.diffusion_field_problem(), "RD_PDE")
        field = compiled.problem.initial.values
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/t",
                    lambda value=value: spatial.field_evolution(compiled, field, t=value),
                )
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/t",
                    lambda value=value: spatial.boundary_residual(compiled, field, t=value),
                )
        # Ordinary evaluations are unchanged.
        result = spatial.field_evolution(compiled, field, t=1e-300)
        spaces = len(compiled.problem.initial.grid["coordinates"])
        self.assertEqual(result.shape, (spaces, 1))


class ArrayNumericKernelTests(unittest.TestCase):
    """The array-capable conversion kernels themselves (``_numeric``)."""

    def test_representable_array_masks_unrepresentable_and_nonfinite(self):
        mask = representable_array([[1.0, -2], [float("nan"), HUGE]])
        self.assertEqual(mask.shape, (2, 2))
        self.assertEqual(mask.tolist(), [[True, True], [False, False]])
        self.assertTrue(np.all(representable_array([1e-300, 1e300])))
        self.assertFalse(np.any(representable_array([HUGE, -HUGE])))

    def test_representable_array_preserves_legacy_and_strict_whitelists(self):
        # Default: the legacy NumPy conversion of bools to 0/1 is preserved.
        self.assertTrue(np.all(representable_array([True, False])))
        self.assertFalse(np.any(representable_array([True, False], reject_bool=True)))
        # Non-finite values are rejected by default but can be deferred.
        self.assertFalse(np.any(representable_array([float("nan"), float("inf")])))
        self.assertTrue(
            np.all(representable_array([float("nan"), float("inf")], allow_non_finite=True))
        )

    def test_representable_array_returns_none_for_scalar_like_values(self):
        for value in (1.0, np.float64(2.5), None, "1.0", {"a": 1}, np.asarray(2.5)):
            with self.subTest(value=value):
                self.assertIsNone(representable_array(value))

    def test_representable_array_preserves_numeric_dtypes_and_shapes(self):
        for array in (
            np.asarray([1, 2], dtype=np.int64),
            np.asarray([[1.0], [np.nan]], dtype=np.float64),
            np.asarray([np.int64(1), np.float64(2.0)], dtype=object),
        ):
            with self.subTest(dtype=array.dtype):
                mask = representable_array(array)
                self.assertEqual(mask.shape, array.shape)
                self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(
            representable_array(np.asarray([np.int64(1), np.float64(2.0)], dtype=object)).all(),
            True,
        )
        self.assertFalse(representable_array(np.asarray([HUGE], dtype=object)).any())

    def test_representable_array_marks_uninspectable_input_unrepresentable(self):
        mask = representable_array(([1.0], [2.0, 3.0]))
        self.assertIsNotNone(mask)
        self.assertFalse(np.all(mask))

    def test_representable_scalar_or_array_dispatch(self):
        self.assertIs(representable_scalar_or_array(1e-300), True)
        self.assertIs(representable_scalar_or_array(HUGE), False)
        self.assertIs(representable_scalar_or_array(float("nan")), False)
        mask = representable_scalar_or_array([1.0, HUGE])
        self.assertEqual(mask.tolist(), [True, False])

    def test_float_or_none_keeps_the_legacy_float_whitelist(self):
        self.assertEqual(float_or_none(True), 1.0)
        self.assertEqual(float_or_none("1.5"), 1.5)
        self.assertEqual(float_or_none(10**308), 1e308)
        for value in (HUGE, -HUGE, float("nan"), float("inf"), None, object()):
            with self.subTest(value=value):
                self.assertIsNone(float_or_none(value))


class RetrospectiveArrayBoundaryTests(unittest.TestCase):
    """Fixed-shape and observation arrays (``retrospective.py``)."""

    def test_series_time_array_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/times_h",
                    lambda value=value: retrospective.ObservationSeries(
                        "analyte", (value, 2.0), (1.0, 2.0),
                    ),
                )

    def test_series_time_array_bool_keeps_its_time_diagnostic(self):
        for value in (True, False):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-TIME-001", "/times_h",
                    lambda value=value: retrospective.ObservationSeries(
                        "analyte", (value, 2.0), (1.0, 2.0),
                    ),
                )

    def test_series_value_array_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE, float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/values",
                    lambda value=value: retrospective.ObservationSeries(
                        "analyte", (0.0, 1.0), (value, 2.0),
                    ),
                )

    def test_fixed_shape_scalar_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE, float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/log_slope_per_h",
                    lambda value=value: retrospective.TrajectoryShape("shape", value),
                )
        assert_rejected_at(
            self, "E-NUM-001", "/training_abs_log_tolerance",
            lambda: retrospective.RetrospectiveConfig(training_abs_log_tolerance=HUGE),
        )

    def test_valid_boundary_series_is_unchanged(self):
        series = retrospective.ObservationSeries(
            "analyte", (0.0, 1e-300), (1e-300, 1e300),
        )
        self.assertEqual(series.times_h, (0.0, 1e-300))
        self.assertEqual(series.values, (1e-300, 1e300))


class ObservationArrayBoundaryTests(unittest.TestCase):
    """Raw intensity arrays and parameter arrays (``observation.py``)."""

    @classmethod
    def setUpClass(cls):
        base = cw.birth_death_problem(x0=12, output_grid=np.linspace(0.0, 1.0, 6))
        cls.simulation = cw.simulate(cw.compile(base, "SSA"), rng=20261205)
        cls.q_kernel = cw.binomial_thinning_kernel(
            "array_q", KERNEL_STATES, {"parameter_ref": "q"}, observed_axes=("time",),
        )
        cls.counts = {
            "values": np.ones(6, dtype=np.int64),
            "axes": ("time",),
            "missing_mask": np.zeros(6, dtype=bool),
            "unit": "molecule",
        }

    def test_intensity_observation_array_rejects_unrepresentable(self):
        for values in (
            [HUGE, 1.0], [-HUGE, 1.0], np.asarray([HUGE, 1.0], dtype=object),
        ):
            with self.subTest(values=values):
                assert_rejected_at(
                    self, "E-NUM-001", "/observed_data/values",
                    lambda values=values: observation.validate_intensity_observation(
                        values, [False, False],
                    ),
                )

    def test_intensity_observation_array_nonfinite_and_bool_paths(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-OBS-001", "/observed_data/values",
                    lambda value=value: observation.validate_intensity_observation(
                        [value, 1.0], [False, False],
                    ),
                )
        # The legacy conversion of bools to 0/1 is preserved for this surface.
        reasons = observation.validate_intensity_observation([True, 2.0], [False, False])
        self.assertEqual(tuple(reasons), ("", ""))

    def test_valid_boundary_and_masked_intensities_validate(self):
        reasons = observation.validate_intensity_observation([1e-300, 1e300], [False, False])
        self.assertEqual(tuple(reasons), ("", ""))
        masked = observation.validate_intensity_observation(
            [float("nan"), 1.0], [True, False], "missing",
        )
        self.assertEqual(tuple(masked), ("missing", ""))

    def test_binomial_parameter_array_rejects_unrepresentable(self):
        for q in (
            {"value": HUGE, "unit": "1"},
            {"value": HUGE},
            [0.5, HUGE],
        ):
            with self.subTest(q=q):
                data = dict(self.counts, observation_context={"parameters": {"q": q}})
                assert_rejected_at(
                    self, "E-OBS-002", "/q",
                    lambda data=data: observation.log_prob(
                        self.q_kernel, data, self.simulation,
                    ),
                )

    def test_valid_parameter_array_still_logs(self):
        data = dict(self.counts, observation_context={"parameters": {"q": 0.5}})
        result = observation.log_prob(self.q_kernel, data, self.simulation)
        self.assertTrue(np.isfinite(result.total))


class OmicsArrayBoundaryTests(unittest.TestCase):
    """Per-element scale arrays for statistic blocks (``omics``/``intensity_omics``)."""

    def test_count_scale_array_rejects_unrepresentable(self):
        dataset = count_dataset()
        for scale in (HUGE, [HUGE, 1.0], [-HUGE, 1.0], [float("nan"), 1.0], float("nan")):
            with self.subTest(scale=scale):
                assert_rejected_at(
                    self, "E-NUM-001", "/scale",
                    lambda scale=scale: cw.omics_statistics(
                        "o", dataset, "mean", hardness="SOFT",
                        reduce_axes=("cell",), weight=1.0, scale=scale,
                    ),
                )

    def test_intensity_scale_array_rejects_unrepresentable(self):
        dataset = intensity_dataset()
        for scale in (HUGE, [HUGE, 1.0], [float("inf"), 1.0]):
            with self.subTest(scale=scale):
                assert_rejected_at(
                    self, "E-NUM-001", "/scale",
                    lambda scale=scale: cw.intensity_statistics(
                        "i", dataset, "mean", hardness="SOFT",
                        reduce_axes=("sample",), weight=1.0, scale=scale,
                    ),
                )

    def test_valid_boundary_scale_arrays_are_still_stored(self):
        count_spec = cw.omics_statistics(
            "o", count_dataset(), "mean", hardness="SOFT",
            reduce_axes=("cell",), weight=1.0, scale=[1e-300, 1e300],
        )
        self.assertEqual(tuple(count_spec.semantics["scale"]), (1e-300, 1e300))
        intensity_spec = cw.intensity_statistics(
            "i", intensity_dataset(), "mean", hardness="SOFT",
            reduce_axes=("sample",), weight=1.0, scale=True,
        )
        self.assertEqual(intensity_spec.semantics["scale"], 1.0)


class FeasibilityArrayBoundaryTests(unittest.TestCase):
    """Observation time arrays for the feasibility objective (``feasibility.py``)."""

    @classmethod
    def setUpClass(cls):
        grid = np.linspace(0.0, 2.0, 8)
        base = cw.birth_death_problem(
            k_birth=8.0, k_death=2.0, x0=12.0, time_span=(0.0, 2.0), output_grid=grid,
        )
        model = base.model.updated(parameters=tuple(
            item.updated(trainable=True) for item in base.model.parameters
        ))
        kernel = cw.poisson_count_kernel(
            "feasibility_array_counts", KERNEL_STATES, scale=20.0, observed_axes=("time",),
        )
        model = cw.bind_observation(model, kernel)
        truth_problem = base.updated(model=model)
        simulation = cw.simulate(cw.compile(truth_problem, "ODE"))
        sample = cw.observe(kernel, simulation, None, 20261204)
        cls.problem = truth_problem.updated(
            parameter_bindings={"k_birth": 4.0, "k_death": 1.0},
        )
        cls.data = {
            "kernel_ref": kernel.id,
            "values": sample.values,
            "axes": sample.axes,
            "unit": sample.unit,
            "missing_mask": sample.missing_mask,
            "times": tuple(grid),
        }

    def solve(self, data):
        return feasibility.solve_feasible_parameters(
            self.problem, data, ("k_birth", "k_death"), None,
            {"kind": "synthetic_count"}, solver_spec={"maxiter": 2},
        )

    def test_times_array_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE):
            with self.subTest(value=value):
                data = dict(self.data, times=(value,) + self.data["times"][1:])
                assert_rejected_at(
                    self, "E-NUM-001", "/observations/times",
                    lambda data=data: self.solve(data),
                )

    def test_times_array_nonfinite_and_bool_keep_existing_path(self):
        # ``False`` becomes 0.0, which equals this grid's first time, so ``True``
        # is the bool value that exercises the alignment path here.
        for value in (float("nan"), float("inf"), True):
            with self.subTest(value=value):
                data = dict(self.data, times=(value,) + self.data["times"][1:])
                assert_rejected_at(
                    self, "E-TIME-002", "/observations/times",
                    lambda data=data: self.solve(data),
                )

    def test_valid_times_grid_keeps_the_report_path(self):
        report = self.solve(self.data)
        self.assertIsInstance(report, FeasibilityReport)


class BackendsArrayBoundaryTests(unittest.TestCase):
    """Runtime state/time arrays for the continuous evaluators (``backends.py``)."""

    @classmethod
    def setUpClass(cls):
        cls.compiled = cw.compile(cw.birth_death_problem(), "ODE")

    def test_state_array_rejects_unrepresentable(self):
        for x in ([HUGE], [-HUGE], np.asarray([HUGE], dtype=object)):
            for evaluator in (cw.drift, cw.drift_jacobian):
                with self.subTest(x=x, evaluator=evaluator.__name__):
                    assert_rejected_at(
                        self, "E-NUM-001", "/x",
                        lambda x=x, evaluator=evaluator: evaluator(
                            self.compiled, x, 0.0,
                        ),
                    )
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-STATE-001", "/x",
                    lambda value=value: cw.drift(self.compiled, [value], 0.0),
                )

    def test_runtime_time_rejects_unrepresentable(self):
        for value in (HUGE, -HUGE, float("nan")):
            with self.subTest(value=value):
                assert_rejected_at(
                    self, "E-NUM-001", "/t",
                    lambda value=value: cw.drift(self.compiled, [1.0], value),
                )

    def test_solver_option_arrays_use_the_existing_solver_path(self):
        problem = cw.birth_death_problem()
        for solver, path in (
            ({"rtol": HUGE}, "/solver/rtol"),
            ({"atol": [HUGE]}, "/solver/atol"),
            ({"max_step": HUGE}, "/solver/max_step"),
            ({"method": "RK45", "rtol": float("nan")}, "/solver/rtol"),
        ):
            with self.subTest(solver=solver):
                with self.assertRaises(cw.ContractError) as caught:
                    cw.compile(problem, "ODE", solver)
                self.assertIn(
                    ("E-NUM-001", path),
                    {(item.code, item.path) for item in caught.exception.report.errors},
                )

    def test_valid_boundary_state_and_time_still_evaluate(self):
        self.assertTrue(np.all(np.isfinite(cw.drift(self.compiled, [1e-300], 0.0))))
        self.assertTrue(np.all(np.isfinite(cw.drift(self.compiled, [1.0], 1e300))))
        # The legacy conversion of bools to 0/1 is preserved for runtime arrays.
        self.assertTrue(np.all(np.isfinite(cw.drift(self.compiled, [True], 0.0))))


class SpecsArrayBoundaryTests(unittest.TestCase):
    """Frozen array leaves reach ``specs`` validation elementwise (``specs.py``)."""

    @staticmethod
    def diagnostic_pairs(report):
        return {(item.code, item.path) for item in report.diagnostics}

    def test_binding_array_leaves_report_each_overflow(self):
        problem = cw.birth_death_problem()
        for value in (HUGE, -HUGE, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                bindings = dict(problem.parameter_bindings)
                bindings["k_birth"] = [value, 1.0]
                report = cw.validate_problem(problem.updated(parameter_bindings=bindings))
                self.assertFalse(report.ok)
                self.assertIn(
                    ("E-NUM-001", "/parameter_bindings/k_birth/0"),
                    self.diagnostic_pairs(report),
                )

    def test_nested_numpy_array_binding_is_frozen_and_validated(self):
        problem = cw.birth_death_problem()
        bindings = dict(problem.parameter_bindings)
        bindings["k_birth"] = np.asarray([HUGE, 1.0], dtype=object)
        report = cw.validate_problem(problem.updated(parameter_bindings=bindings))
        self.assertIn(
            ("E-NUM-001", "/parameter_bindings/k_birth/0"),
            self.diagnostic_pairs(report),
        )

    def test_initial_array_leaf_reports_overflow(self):
        problem = cw.birth_death_problem()
        for value in (HUGE, -HUGE, float("nan"), float("inf")):
            with self.subTest(value=value):
                report = cw.validate_problem(
                    problem.updated(initial=specs.StateInitial([value])),
                )
                self.assertFalse(report.ok)
                self.assertIn(("E-NUM-001", "/initial/x0"), self.diagnostic_pairs(report))

    def test_valid_initial_array_still_validates(self):
        problem = cw.birth_death_problem()
        report = cw.validate_problem(problem.updated(initial=specs.StateInitial([12.0])))
        self.assertTrue(report.ok)

    def test_codec_reports_unrepresentable_real_without_overflow(self):
        for value in (Fraction(HUGE, 1), Fraction(-HUGE, 1)):
            with self.subTest(value=value):
                with self.assertRaises(cw.ContractError) as caught:
                    cw.canonical_json({"value": value})
                self.assertIn(
                    "E-SERIAL-001",
                    {item.code for item in caught.exception.report.errors},
                )


class PathwayAssemblyArrayBoundaryTests(unittest.TestCase):
    """Unrepresentable constraint tolerances never leak through assembly."""

    @staticmethod
    def plan_with_tolerance(tolerance):
        from cytoweave.pathway_e1_examples import expression_metabolic_plan

        plan = expression_metabolic_plan()
        module = next(
            item for item in plan.modules if item.module_id == "metabolic_conversion"
        )
        constraint = next(
            item for item in module.model.constraints if item.id == "catalytic_conservation"
        )
        model = module.model.updated(constraints=tuple(
            item.updated(tolerance=tolerance) if item.id == constraint.id else item
            for item in module.model.constraints
        ))
        bad_module = module.updated(model=model)
        return plan.updated(modules=tuple(
            bad_module if item.module_id == module.module_id else item
            for item in plan.modules
        ))

    def test_unrepresentable_tolerance_is_a_contract_error_not_an_overflow(self):
        for value in (HUGE, -HUGE, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(cw.ContractError):
                    cw.assemble_pathways(self.plan_with_tolerance(value))

    def test_valid_tolerance_still_assembles(self):
        result = cw.assemble_pathways(self.plan_with_tolerance(1e-12))
        self.assertIsNotNone(result.model)


if __name__ == "__main__":
    unittest.main()
