import unittest

import numpy as np

from cytoweave.constraints import (
    ConstraintReport,
    ConstraintResidual,
    cme_residual,
    evaluate_constraints,
    linear_conservation,
    moment_statistics,
    objective,
    ode_residual,
    positivity,
    probability_normalization,
    steady_flux_balance,
)
from cytoweave.errors import ContractError, TestStatus
from cytoweave.examples import birth_death_model, birth_death_problem
from cytoweave.rates import mass_action
from cytoweave.specs import (
    EntitySpec, Hardness, ModelBlock, ModelSpec, ParameterSpec, ReactionSpec, VariableSpec,
)


def residual(name, hardness, values=(0.0,), status="PASS", **changes):
    values = tuple(values)
    arguments = dict(
        constraint_id=name,
        axes=("residual",),
        unit="1",
        values=values,
        mask=(True,) * len(values),
        scale=1.0,
        status=status,
        scope="test scope",
        hardness=hardness,
        kind="custom",
        weight=2.0 if hardness == "SOFT" else None,
        tolerance=0.0,
    )
    arguments.update(changes)
    return ConstraintResidual(**arguments)


class ObjectiveRoutingTests(unittest.TestCase):
    def test_hard_soft_test_are_strictly_separated(self):
        report = ConstraintReport((
            residual("hard", "HARD", values=(100.0,)),
            residual("soft", "SOFT", values=(2.0, 4.0), scale=2.0),
            residual("test", "TEST", values=(1000.0,)),
        ))
        result = objective(
            report,
            likelihood={"log_prob": 3.0},
            regularizers={"named_l1": {"value": 2.0, "weight": 0.5}},
        )
        self.assertEqual(result.soft_terms["soft"], 10.0)
        self.assertEqual(result.likelihood_term, -3.0)
        self.assertEqual(result.regularizer_terms["named_l1"], 1.0)
        self.assertEqual(result.total, 8.0)
        self.assertNotIn("hard", result.soft_terms)
        self.assertNotIn("test", result.soft_terms)

    def test_log_prob_is_subtracted_once(self):
        report = ConstraintReport()
        self.assertEqual(objective(report, likelihood=4.0).total, -4.0)
        self.assertEqual(objective(report, likelihood=4.0, regularizers={"r": 2.0}).total, -2.0)

    def test_failed_or_untestable_hard_invalidates_objective(self):
        for status in ("FAIL", "NOT_TESTABLE", "NUMERICALLY_UNRESOLVED"):
            with self.subTest(status=status), self.assertRaises(ContractError):
                objective(ConstraintReport((residual("hard", "HARD", status=status),)))

    def test_duplicate_contributions_and_all_masked_soft_are_rejected(self):
        with self.assertRaises(ContractError):
            ConstraintReport((residual("a", "SOFT"), residual("a", "SOFT")))
        masked = residual("soft", "SOFT", mask=(False,))
        with self.assertRaises(ContractError):
            objective(ConstraintReport((masked,)))


class ConstraintEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.model = birth_death_model()
        self.problem = birth_death_problem()

    def test_missing_data_is_not_a_zero_pass(self):
        model = self.model.updated(constraints=(
            probability_normalization("norm", hardness="SOFT", weight=1.0),
            ode_residual("ode", hardness="SOFT", weight=1.0),
            moment_statistics("moments", hardness="TEST"),
        ))
        report = evaluate_constraints(model, {})
        self.assertTrue(all(item.status is TestStatus.NOT_TESTABLE for item in report.residuals))
        reduced = objective(report)
        self.assertEqual(reduced.total, 0.0)
        self.assertEqual(len(reduced.soft_terms), 0)

    def test_ode_residual_uses_reaction_math_without_backend(self):
        model = self.model.updated(constraints=(
            ode_residual("ode", hardness="SOFT", weight=1.0),
        ))
        result = {
            "kind": "ode",
            "times": (0.0, 1.0),
            "states": ((1.0,), (2.0,)),
            "derivatives": ((1.5,), (1.0,)),
        }
        block = evaluate_constraints(self.problem.updated(model=model), result).residuals[0]
        self.assertEqual(block.status, TestStatus.PASS)
        np.testing.assert_allclose(block.values, np.zeros((2, 1)))

    def test_linear_conservation_requires_cs_and_trajectory(self):
        conversion = ModelSpec(
            blocks=(ModelBlock("core", variables=("A", "B"), contributions=("forward", "reverse")),),
            entities=(EntitySpec("A", "species"), EntitySpec("B", "species")),
            variables=(
                VariableSpec("A", "A", "state", "core", (), (), "molecule", "nonnegative_integer"),
                VariableSpec("B", "B", "state", "core", (), (), "molecule", "nonnegative_integer"),
            ),
            parameters=(ParameterSpec("k", "1/s", "nonnegative"),),
            channels=(
                ReactionSpec("forward", {"A": 1}, {"B": 1}, mass_action("af", {"A": 1}, "k")),
                ReactionSpec("reverse", {"B": 1}, {"A": 1}, mass_action("ar", {"B": 1}, "k")),
            ),
            state_order=("A", "B"), channel_order=("forward", "reverse"),
            constraints=(linear_conservation(
                "cx", ((1.0, 1.0),), hardness="HARD", provenance="closed test trajectory",
            ),),
        )
        passing = {"times": (0.0, 1.0), "states": ((2.0, 3.0), (3.0, 2.0))}
        report = evaluate_constraints(conversion, passing)
        self.assertEqual(report.residuals[0].status, TestStatus.PASS)
        self.assertIn("not a universal", report.residuals[0].metadata["guarantee_scope"])

        failing = {"times": (0.0, 1.0), "states": ((2.0, 3.0), (3.0, 3.0))}
        report = evaluate_constraints(conversion, failing)
        self.assertEqual(report.residuals[0].status, TestStatus.FAIL)
        self.assertFalse(report.valid)
        missing = evaluate_constraints(conversion, {})
        self.assertEqual(missing.residuals[0].status, TestStatus.NOT_TESTABLE)

        # A constant trajectory alone cannot erase a non-zero CS structure residual.
        nonconserving = self.model.updated(constraints=(
            linear_conservation("bad_cx", ((1.0,),), hardness="HARD"),
        ))
        constant = {"times": (0.0, 1.0), "states": ((2.0,), (2.0,))}
        report = evaluate_constraints(self.problem.updated(model=nonconserving), constant)
        self.assertEqual(report.residuals[0].status, TestStatus.FAIL)

    def test_positivity_probability_and_steady_flux(self):
        model = self.model.updated(constraints=(
            positivity("positive", hardness="HARD"),
            probability_normalization("norm", hardness="SOFT", weight=1.0),
            steady_flux_balance("flux", S=((1.0, -1.0),), hardness="SOFT", weight=1.0),
        ))
        result = {
            "times": (0.0,), "states": ((1.0,),), "propensities": ((2.0, 0.5),),
            "probabilities": (0.25, 0.75), "measure": "discrete_probability",
            "fluxes": (2.0, 2.0),
        }
        report = evaluate_constraints(self.problem.updated(model=model), result)
        self.assertEqual([item.status for item in report.residuals], [TestStatus.PASS] * 3)
        self.assertTrue(report.valid)

    def test_cme_residual_on_closed_two_state_chain(self):
        chain = ModelSpec(
            blocks=(ModelBlock("core", variables=("A", "B"), contributions=("forward", "reverse")),),
            entities=(EntitySpec("A", "species"), EntitySpec("B", "species")),
            variables=(
                VariableSpec("A", "A", "state", "core", (), (), "molecule", "nonnegative_integer"),
                VariableSpec("B", "B", "state", "core", (), (), "molecule", "nonnegative_integer"),
            ),
            parameters=(ParameterSpec("k", "1/s", "nonnegative"),),
            channels=(
                ReactionSpec("forward", {"A": 1}, {"B": 1}, mass_action("af", {"A": 1}, "k")),
                ReactionSpec("reverse", {"B": 1}, {"A": 1}, mass_action("ar", {"B": 1}, "k")),
            ),
            state_order=("A", "B"), channel_order=("forward", "reverse"),
            constraints=(cme_residual("cme", hardness="SOFT", weight=1.0),),
        )
        compiled = {"model": chain, "parameter_bindings": {"k": 1.0}}
        result = {
            "times": (0.0,), "support": ((1, 0), (0, 1)),
            "probabilities": ((0.5, 0.5),), "dPdt": ((0.0, 0.0),),
        }
        block = evaluate_constraints(compiled, result).residuals[0]
        self.assertEqual(block.status, TestStatus.PASS)
        np.testing.assert_allclose(block.values, np.zeros((1, 2)))
        failed = evaluate_constraints(compiled, {**result, "dPdt": ((1.0, 0.0),)}).residuals[0]
        self.assertEqual(failed.status, TestStatus.FAIL)

        unit_compiled = {"model": chain, "parameter_bindings": {"k": {"value": 60.0, "unit": "1/min"}}}
        unit_block = evaluate_constraints(unit_compiled, result).residuals[0]
        self.assertEqual(unit_block.status, TestStatus.PASS)
        np.testing.assert_allclose(unit_block.values, block.values)

    def test_hardness_does_not_come_from_constructor_name(self):
        self.assertIs(ode_residual("hard_ode", hardness="HARD").hardness, Hardness.HARD)
        self.assertIs(positivity("soft_positive", hardness="SOFT", weight=1.0).hardness, Hardness.SOFT)
        self.assertIs(moment_statistics("test_moment", hardness="TEST").hardness, Hardness.TEST)
        with self.assertRaises(ContractError):
            positivity("missing", hardness=None)


if __name__ == "__main__":
    unittest.main()
