"""Acceptance tests for the pure-data rate DAG (including planned AIVC properties)."""

import math
import unittest

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.rates import (
    RateDAG,
    RateNode,
    add,
    constant,
    div,
    evaluate,
    hill_activate,
    hill_activate_node,
    hill_repress,
    hill_repress_node,
    input,
    jacobian,
    log,
    mass_action,
    michaelis_menten,
    mul,
    parameter,
    pow,
    scale_rate_law,
    state,
)


class TestMassAction(unittest.TestCase):
    """PT-MASS-ACTION: exact combinatorial counts and explicit extensions."""

    def test_two_a_to_b_uses_combinations(self):
        dag = mass_action("a", {"A": 2}, "c")
        self.assertEqual(
            [evaluate(dag, {"A": count}, {"c": 3.0}) for count in (0, 1, 2)],
            [0.0, 0.0, 3.0],
        )
        self.assertEqual(evaluate(dag, {"A": np.int64(3)}, {"c": np.float64(2)}), 6.0)
        self.assertEqual(dag.output_node.metadata["rate_constant_semantics"], "exact_combinatorial")

    def test_mixed_reactants_and_zero_order(self):
        dag = mass_action("a", {"A": 2, "B": 1}, "c")
        self.assertEqual(evaluate(dag, {"A": 3, "B": 4}, {"c": 2}), 24.0)
        birth = mass_action("birth", {}, "k")
        self.assertEqual(evaluate(birth, {}, {"k": 0.7}), 0.7)

    def test_count_domain_and_missing_references_fail(self):
        dag = mass_action("a", {"A": 2}, "c")
        for bad_count in (-1, 0.5, np.nan, np.inf):
            with self.subTest(count=bad_count), self.assertRaises(ContractError):
                evaluate(dag, {"A": bad_count}, {"c": 1.0})
        with self.assertRaises(ContractError):
            evaluate(dag, {}, {"c": 1.0})
        with self.assertRaises(ContractError):
            evaluate(dag, {"A": 2}, {})
        with self.assertRaises(ContractError):
            evaluate(dag, {"A": 2}, {"c": -1.0})

    def test_continuous_extension_is_power_law_with_factorial(self):
        exact = mass_action("a", {"A": 2}, "c")
        self.assertEqual(evaluate(exact, {"A": 3.0}, {"c": 2.0}, continuous=True), 9.0)
        # This is deliberately not comb(1.5, 2), nor c*x**2.
        self.assertEqual(evaluate(exact, {"A": 1.5}, {"c": 2.0}, continuous=True), 2.25)
        self.assertIn("c_power = c_combinatorial", exact.output_node.metadata["continuous_constant_rule"])

        power = mass_action("a_power", {"x": 2}, "c_tilde", form="power_law")
        self.assertEqual(evaluate(power, {"x": 1.5}, {"c_tilde": 2.0}, continuous=True), 4.5)
        self.assertEqual(power.output_node.metadata["rate_constant_semantics"], "power_law")
        with self.assertRaises(ContractError):
            evaluate(power, {"x": 1.5}, {"c_tilde": 2.0})

    def test_discrete_mass_action_is_not_differentiated(self):
        dag = mass_action("a", {"A": 2}, "c")
        with self.assertRaises(ContractError):
            jacobian(dag, {"A": 2}, {"c": 3.0}, ["A"])
        derivative = jacobian(dag, {"A": 3.0}, {"c": 2.0}, ["A", "c"], continuous=True)
        np.testing.assert_allclose(derivative, [6.0, 4.5])

        power = mass_action("a_power", {"x": 2}, "c_tilde", form="power_law")
        power_derivative = jacobian(power, {"x": 3.0}, {"c_tilde": 2.0}, ["x", "c_tilde"], continuous=True)
        np.testing.assert_allclose(power_derivative, [12.0, 9.0])

        count_identity = RateDAG((state("X", domain="count"),), "X")
        with self.assertRaises(ContractError):
            jacobian(count_identity, {"X": 2}, {}, ["X"])


class TestHillFunctions(unittest.TestCase):
    """PT-HILL-ENDPOINTS: endpoints, monotonicity and parameter domains."""

    def test_activation_and_repression_endpoints(self):
        K, n, V = 2.0, 3.0, 8.0
        self.assertEqual(hill_activate(0, K, n, V), 0.0)
        self.assertEqual(hill_repress(0, K, n, V), V)
        self.assertEqual(hill_activate(K, K, n, V), V / 2)
        self.assertEqual(hill_repress(K, K, n, V), V / 2)
        self.assertAlmostEqual(hill_activate(1e300, K, n, V), V)
        self.assertEqual(hill_repress(1e300, K, n, V), 0.0)

    def test_monotonic_directions(self):
        grid = np.linspace(0, 5, 101)
        activated = np.array([hill_activate(x, 1.2, 2.0, 4.0) for x in grid])
        repressed = np.array([hill_repress(x, 1.2, 2.0, 4.0) for x in grid])
        self.assertTrue(np.all(np.diff(activated) >= 0))
        self.assertTrue(np.all(np.diff(repressed) <= 0))
        self.assertEqual(hill_activate(0, 1, 2, 0), 0)
        self.assertEqual(hill_repress(10, 1, 2, 0), 0)

    def test_michaelis_menten_is_coefficient_one_hill(self):
        self.assertEqual(michaelis_menten(0, 2, 7), 0)
        self.assertEqual(michaelis_menten(2, 2, 7), 3.5)
        self.assertAlmostEqual(michaelis_menten(1e300, 2, 7), 7)

    def test_invalid_parameters_and_nonfinite_values_fail(self):
        invalid_calls = (
            lambda: hill_activate(-1, 1, 2, 1),
            lambda: hill_activate(1, 0, 2, 1),
            lambda: hill_activate(1, 1, 0, 1),
            lambda: hill_activate(1, 1, 2, -1),
            lambda: hill_repress(np.inf, 1, 2, 1),
            lambda: michaelis_menten(np.nan, 1, 1),
        )
        for call in invalid_calls:
            with self.subTest(call=call), self.assertRaises(ContractError):
                call()


class TestRateDAG(unittest.TestCase):
    def test_duplicate_dangling_and_cycle_are_rejected(self):
        with self.assertRaises(ContractError):
            RateDAG((constant("x", 1), constant("x", 2)), "x")
        with self.assertRaises(ContractError):
            RateDAG((add("a", "missing"),), "a")
        with self.assertRaises(ContractError):
            RateDAG((add("a", "b"), add("b", "a")), "a")
        with self.assertRaises(ContractError):
            RateDAG((constant("x", 1),), "missing")

    def test_nonconstant_power_exponent_is_rejected(self):
        nodes = (state("x"), state("p"), RateNode("out", "pow", dependencies=("x", "p")))
        with self.assertRaises(ContractError):
            RateDAG(nodes, "out")

    def test_serialization_round_trip_and_immutability(self):
        dag = mass_action("a", {"A": 2}, "c", metadata={"source": "PT-MASS-ACTION"})
        clone = RateDAG.from_json(dag.to_json())
        self.assertEqual(clone, dag)
        self.assertEqual(clone.digest, dag.digest)
        self.assertEqual(clone.output_node.unit, "1/time")
        with self.assertRaises(TypeError):
            dag.output_node.params["rate_constant"] = "other"

    def test_environments_are_not_guessed_by_name(self):
        dag = RateDAG((state("s", "u"), input("i", "u"), add("out", "s", "i")), "out")
        self.assertEqual(evaluate(dag, {"u": 2}, {}, inputs={"u": 3}), 5)
        with self.assertRaises(ContractError):
            evaluate(dag, {"u": 2}, {})
        with self.assertRaises(ContractError):
            evaluate(dag, {}, {}, inputs={"u": 3})

    def test_invalid_math_domains_and_overflow_fail(self):
        divide = RateDAG((constant("a", 1), constant("b", 0), div("out", "a", "b")), "out")
        logarithm = RateDAG((constant("a", 0), log("out", "a")), "out")
        for dag in (divide, logarithm):
            with self.subTest(output=dag.output), self.assertRaises(ContractError):
                evaluate(dag, {}, {})
        hill = RateDAG(
            (state("x", domain="nonnegative"), hill_activate_node("out", "x", "K", "n", "V")),
            "out",
        )
        with self.assertRaises(ContractError):
            evaluate(hill, {"x": 1}, {"K": -1, "n": 2, "V": 1})


class TestJacobian(unittest.TestCase):
    def test_analytic_derivatives_match_finite_differences(self):
        nodes = (
            state("x", domain="nonnegative"),
            state("y", domain="positive"),
            pow("x2", "x", 2),
            mul("quadratic", "x2", "y"),
            log("log_y", "y"),
            hill_activate_node("regulation", "x", "K", "n", "V"),
            add("out", "quadratic", "log_y", "regulation"),
        )
        dag = RateDAG(nodes, "out")
        state_value = {"x": 0.8, "y": 1.7}
        parameters = {"K": 1.3, "n": 2.2, "V": 4.2}
        order = ["x", "y", "parameter:K", "parameter:n", "parameter:V"]
        actual = jacobian(dag, state_value, parameters, order)

        expected = []
        step = 1e-5
        for variable in order:
            kind, name = variable.split(":", 1) if ":" in variable else ("state", variable)
            plus_state = dict(state_value)
            minus_state = dict(state_value)
            plus_parameters = dict(parameters)
            minus_parameters = dict(parameters)
            if kind == "state":
                plus_state[name] += step
                minus_state[name] -= step
            else:
                plus_parameters[name] += step
                minus_parameters[name] -= step
            plus = evaluate(dag, plus_state, plus_parameters)
            minus = evaluate(dag, minus_state, minus_parameters)
            expected.append((plus - minus) / (2 * step))
        np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-7)

    def test_variable_order_and_ambiguity(self):
        dag = RateDAG((state("x"), parameter("p", "x"), add("out", "x", "p")), "out")
        with self.assertRaises(ContractError):
            jacobian(dag, {"x": 1}, {"x": 2}, ["x"])
        result = jacobian(dag, {"x": 1}, {"x": 2}, ["parameter:x", "state:x"])
        np.testing.assert_array_equal(result, [1.0, 1.0])
        with self.assertRaises(ContractError):
            jacobian(dag, {"x": 1}, {"x": 2}, ["state:x", "state:x"])

    def test_hill_origin_derivative_and_singular_case(self):
        nodes = (state("x", domain="nonnegative"), hill_repress_node("out", "x", 2.0, 1.0, 6.0))
        dag = RateDAG(nodes, "out")
        np.testing.assert_allclose(jacobian(dag, {"x": 0}, {}, ["x"]), [-3.0])
        singular = RateDAG(
            (state("x", domain="nonnegative"), hill_activate_node("out", "x", 2.0, 0.5, 6.0)),
            "out",
        )
        with self.assertRaises(ContractError):
            jacobian(singular, {"x": 0}, {}, ["x"])


class TestVolumeScaling(unittest.TestCase):
    def test_second_order_parameter_map_and_continuous_scaling(self):
        original = mass_action("a", {"A": 2}, "c")
        scaled = scale_rate_law(original, 4.0, {"c": "c_at_omega"})
        record = scaled.metadata["volume_scaling"]
        self.assertEqual(record["reaction_order"], 2)
        self.assertEqual(record["exponent"], -1)
        self.assertEqual(record["factor"], 0.25)
        self.assertEqual(scaled.metadata["parent_digest"], original.digest)
        self.assertEqual(scaled.output_node.params["rate_constant"], "c_at_omega")

        original_value = evaluate(original, {"A": 3.0}, {"c": 8.0}, continuous=True)
        scaled_value = evaluate(scaled, {"A": 12.0}, {"c_at_omega": 2.0}, continuous=True)
        self.assertEqual(scaled_value, 4.0 * original_value)
        self.assertNotEqual(scaled.digest, original.digest)

    def test_zero_first_and_second_order_factors(self):
        for order, expected_factor in ((0, 5.0), (1, 1.0), (2, 0.2)):
            with self.subTest(order=order):
                reactants = {} if order == 0 else {"A": order}
                dag = mass_action("a", reactants, "c")
                scaled = scale_rate_law(dag, 5.0, {"c": "c_scaled"})
                self.assertEqual(scaled.metadata["volume_scaling"]["factor"], expected_factor)

    def test_power_law_constant_semantics_remain_distinct(self):
        power = mass_action("a", {"x": 2}, "c_tilde", form="power_law")
        scaled = scale_rate_law(power, 10.0, {"c_tilde": "c_tilde_omega"})
        self.assertEqual(scaled.metadata["volume_scaling"]["rate_constant_semantics"], "power_law")
        self.assertIn("declared independently", scaled.metadata["volume_scaling"]["continuous_constant_rule"])

    def test_invalid_or_unsupported_scaling_is_rejected(self):
        dag = mass_action("a", {"A": 2}, "c")
        for omega in (0, -1, np.inf):
            with self.subTest(omega=omega), self.assertRaises(ContractError):
                scale_rate_law(dag, omega, {"c": "c_scaled"})
        with self.assertRaises(ContractError):
            scale_rate_law(dag, 2.0, {})
        with self.assertRaises(ContractError):
            scale_rate_law(dag, 2.0, {"other": "c_scaled"})
        hill = RateDAG(
            (state("x", domain="nonnegative"), hill_activate_node("out", "x", 1.0, 2.0, 1.0)),
            "out",
        )
        with self.assertRaises(ContractError):
            scale_rate_law(hill, 2.0, {})


if __name__ == "__main__":
    unittest.main()
