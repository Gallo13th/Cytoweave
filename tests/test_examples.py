import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.examples import self_repressing_gene_model, self_repressing_gene_problem
from cytoweave.rates import evaluate
from cytoweave.specs import validate_model, validate_problem


class SelfRepressingGeneTests(unittest.TestCase):
    def setUp(self):
        self.model = self_repressing_gene_model()
        self.problem = self_repressing_gene_problem()
        self.parameters = dict(self.problem.parameter_bindings)

    def test_declaration_is_valid_and_has_four_channels(self):
        self.assertTrue(validate_model(self.model).ok)
        self.assertEqual(self.model.state_order, ("M", "P"))
        self.assertEqual(self.model.channel_order, ("R1", "R2", "R3", "R4"))
        S = np.zeros((2, 4), dtype=int)
        for column, channel in enumerate(self.model.channels):
            for name, coefficient in channel.products.items():
                S[self.model.state_order.index(name), column] += coefficient
            for name, coefficient in channel.reactants.items():
                S[self.model.state_order.index(name), column] -= coefficient
        np.testing.assert_array_equal(S, ((1, -1, 0, 0), (0, 0, 1, -1)))

    def propensities(self, M, P, *, continuous=False):
        state = {"M": M, "P": P}
        return np.array([
            evaluate(channel.rate_dag, state, self.parameters, continuous=continuous)
            for channel in self.model.channels
        ])

    def test_propensities_and_hill_endpoints(self):
        np.testing.assert_allclose(self.propensities(2, 0), (10.0, 2.0, 2.0, 0.0))
        np.testing.assert_allclose(self.propensities(2, 20), (5.0, 2.0, 2.0, 2.0))
        self.assertEqual(self.propensities(0, 0)[0], 10.0)
        self.assertEqual(self.propensities(0, 10**300)[0], 0.0)
        np.testing.assert_allclose(self.propensities(0, 0)[1:], (0.0, 0.0, 0.0))

    def test_continuous_extension_has_the_same_declared_equations(self):
        np.testing.assert_allclose(self.propensities(2.0, 20.0, continuous=True), (5.0, 2.0, 2.0, 2.0))
        with self.assertRaises(ContractError):
            self.propensities(0.5, 0)

    def test_equivalent_rate_units_produce_the_same_public_ode_trajectory(self):
        from cytoweave.backends import compile, simulate

        converted = self_repressing_gene_problem({
            name: {"value": float(self.parameters[name]) * 60.0, "unit": "1/min"}
            for name in ("km", "gamma_m", "kp", "gamma_p")
        })
        numeric_result = simulate(compile(self.problem, "ODE"))
        converted_result = simulate(compile(converted, "ODE"))
        np.testing.assert_allclose(numeric_result.states, converted_result.states, rtol=0.0, atol=1e-11)

    def test_default_problem_is_demo_only_and_immutable(self):
        self.assertTrue(validate_problem(self.problem).ok)
        self.assertEqual(self.problem.context["data_role"], "demonstration_only")
        self.assertFalse(self.problem.context["is_experimental_data"])
        self.assertEqual(self.problem.output_grid[0], 0.0)
        self.assertEqual(self.problem.output_grid[-1], 10.0)
        with self.assertRaises(FrozenInstanceError):
            self.problem.context = {}
        with self.assertRaises((AttributeError, TypeError)):
            self.problem.parameter_bindings["km"] = 0.0


if __name__ == "__main__":
    unittest.main()
