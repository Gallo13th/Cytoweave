"""Acceptance tests for the shared AIVC reaction mathematics core."""

import math
import unittest

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.rates import RateDAG, constant, exp, state
from cytoweave.reaction import (
    box_muller,
    brownian_increment,
    check_linear_conserved_directions,
    cme_boundary_outflow,
    cme_residual,
    cme_test_function_pairing,
    diffusion_generator_apply,
    drift_jacobian,
    flow_generator_apply,
    jump_generator_apply,
    mass_action_channels,
    propensities,
    propensity_jacobian,
    reaction_diffusion,
    reaction_drift,
    reaction_noise_matrix,
    state_change_matrix,
    stratonovich_to_ito,
)
from cytoweave.specs import (
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    RegulationSpec,
    VariableSpec,
)


def variable(name):
    return VariableSpec(
        id=name,
        entity_id="cell",
        role="state",
        owner="core",
        axes=(),
        shape=(),
        unit="molecule",
        domain="nonnegative_integer",
    )


def make_model(state_order, channels, parameter_names=()):
    return ModelSpec(
        variables=tuple(variable(name) for name in state_order),
        parameters=tuple(ParameterSpec(name, "1/s", "nonnegative") for name in parameter_names),
        channels=tuple(channels),
        state_order=tuple(state_order),
        channel_order=tuple(channel.id for channel in channels),
    )


def mass_action_model(state_order, definitions, parameter_names, *, form="combinatorial"):
    channels = mass_action_channels(definitions, form=form)
    return make_model(state_order, channels, parameter_names)


def birth_death_model():
    return mass_action_model(
        ("X",),
        (
            {"id": "birth", "reactants": {}, "products": {"X": 1}, "rate_constant": "k"},
            {"id": "death", "reactants": {"X": 1}, "products": {}, "rate_constant": "gamma"},
        ),
        ("k", "gamma"),
    )


class StoichiometryTests(unittest.TestCase):
    """PT-REACTION-STOICHIOMETRY and explicit channel capabilities."""

    def test_water_synthesis_and_atom_directions(self):
        model = mass_action_model(
            ("H2", "O2", "H2O"),
            ({
                "id": "water",
                "reactants": {"H2": 2, "O2": 1},
                "products": {"H2O": 2},
                "rate_constant": "k",
            },),
            ("k",),
        )
        matrix = state_change_matrix(model)
        self.assertEqual(matrix.dtype, np.dtype(np.int64))
        np.testing.assert_array_equal(matrix, [[-2], [-1], [2]])
        # Rows count H and O atoms; this checks reaction directions only.
        atoms = np.asarray([[2, 0, 2], [0, 2, 1]], dtype=float)
        np.testing.assert_array_equal(atoms @ matrix, np.zeros((2, 1)))
        np.testing.assert_array_equal(check_linear_conserved_directions(model, atoms), [True, True])
        np.testing.assert_array_equal(
            check_linear_conserved_directions(model, np.asarray([[1.0, 0.0, 0.0]])), [False],
        )

    def test_non_reaction_channel_is_an_explicit_capability_error(self):
        reaction = mass_action_channels(({
            "id": "birth", "reactants": {}, "products": {"X": 1}, "rate_constant": "k",
        },))[0]
        regulation = RegulationSpec("reg", "X", "birth", "rate", {"op": "identity"})
        model = ModelSpec(
            variables=(variable("X"),), channels=(reaction, regulation),
            state_order=("X",), channel_order=("birth", "reg"),
        )
        with self.assertRaises(ContractError) as caught:
            state_change_matrix(model)
        self.assertIn("E-CAP-001", {item.code for item in caught.exception.report.errors})


class PropensityTests(unittest.TestCase):
    """PT-MASS-ACTION and continuous derivative semantics."""

    def setUp(self):
        self.model = mass_action_model(
            ("A", "B"),
            ({"id": "dimer", "reactants": {"A": 2}, "products": {"B": 1}, "rate_constant": "c"},),
            ("c",),
        )

    def test_two_a_to_b_at_zero_one_two(self):
        actual = [propensities(self.model, {"A": count, "B": 0}, {"c": 3.0}, 0.0)[0] for count in (0, 1, 2)]
        self.assertEqual(actual, [0.0, 0.0, 3.0])

    def test_mapping_order_is_explicit_and_bad_axes_or_states_fail(self):
        expected = propensities(self.model, (2, 0), {"c": 3.0}, 0.0)
        actual = propensities(self.model, {"B": 0, "A": 2}, {"c": 3.0}, 0.0)
        np.testing.assert_array_equal(actual, expected)
        for bad in ((-1, 0), (0.5, 0), (np.nan, 0), (2,), (2, 0, 0)):
            with self.subTest(x=bad), self.assertRaises(ContractError):
                propensities(self.model, bad, {"c": 3.0}, 0.0)
        with self.assertRaises(ContractError):
            propensities(self.model, {"A": 2}, {"c": 3.0}, 0.0)

    def test_negative_and_nonfinite_rates_are_not_masked(self):
        negative_dag = RateDAG((constant("rate", -1.0),), "rate")
        negative = ReactionSpec("bad", {"X": 1}, {}, negative_dag)
        model = make_model(("X",), (negative,))
        with self.assertRaises(ContractError) as caught:
            propensities(model, (0,), {}, 0.0)
        self.assertIn("E-STATE-001", {item.code for item in caught.exception.report.errors})

        overflow_dag = RateDAG((state("X", domain="count"), exp("out", "X")), "out")
        overflow = ReactionSpec("overflow", {}, {"X": 1}, overflow_dag)
        overflow_model = make_model(("X",), (overflow,))
        with self.assertRaises(ContractError) as caught:
            propensities(overflow_model, (10000,), {}, 0.0)
        self.assertIn("E-NUM-001", {item.code for item in caught.exception.report.errors})

    def test_continuous_extension_jacobian_and_drift_jacobian(self):
        derivatives = propensity_jacobian(self.model, (3.0, 0.0), {"c": 3.0}, 0.0)
        self.assertEqual(derivatives.shape, (1, 2))
        np.testing.assert_allclose(derivatives, [[9.0, 0.0]])
        drift_derivatives = drift_jacobian(self.model, (3.0, 0.0), {"c": 3.0}, 0.0)
        self.assertEqual(drift_derivatives.shape, (2, 2))
        np.testing.assert_allclose(drift_derivatives, [[-18.0, 0.0], [9.0, 0.0]])
        with self.assertRaises(ContractError):
            propensity_jacobian(self.model, (3, 0), {"c": 3.0}, 0.0, continuous=False)

    def test_illegal_successor_has_zero_intensity_even_for_positive_raw_rate(self):
        raw = RateDAG((constant("rate", 2.0),), "rate")
        channel = ReactionSpec("death", {"X": 1}, {}, raw)
        model = make_model(("X",), (channel,))
        np.testing.assert_array_equal(propensities(model, (0,), {}, 0.0), [0.0])


class GeneratorTests(unittest.TestCase):
    """Jump, flow and diffusion generators, including PT-ITO-FORMULA."""

    def test_illegal_successor_is_never_passed_to_phi(self):
        raw = RateDAG((constant("rate", 2.0),), "rate")
        model = make_model(("X",), (ReactionSpec("death", {"X": 1}, {}, raw),))
        visited = []

        def phi(x):
            visited.append(tuple(x))
            if x[0] < 0:
                raise AssertionError("illegal successor accessed")
            return x[0] ** 2

        self.assertEqual(jump_generator_apply(model, phi, (0,), {}, 0.0), 0.0)
        self.assertEqual(visited, [(0.0,)])

    def test_constant_test_function_annihilates_all_three_generators(self):
        model = birth_death_model()
        self.assertEqual(jump_generator_apply(model, lambda x: 7.0, (2,), {"k": 2, "gamma": 1}, 0.0), 0.0)
        self.assertEqual(flow_generator_apply((1.0, -2.0), (0.0, 0.0)), 0.0)
        self.assertEqual(diffusion_generator_apply(((1.0, 2.0), (0.0, 3.0)), ((0.0, 0.0), (0.0, 0.0))), 0.0)

    def test_flow_diffusion_and_scalar_ito_formula(self):
        self.assertEqual(flow_generator_apply((1.0, 2.0), (3.0, 4.0)), 11.0)
        noise = np.asarray([[1.0, 0.0], [0.0, 2.0]])
        hessian = np.diag([2.0, 4.0])
        self.assertEqual(diffusion_generator_apply(noise, hessian), 9.0)

        # phi=log(x), b=x and G=x: L phi = 1 - 1/2.
        x = 2.0
        flow = flow_generator_apply((x,), (1.0 / x,))
        diffusion = diffusion_generator_apply(((x,),), ((-1.0 / x**2,),))
        self.assertAlmostEqual(flow + diffusion, 0.5)
        with self.assertRaises(ContractError):
            flow_generator_apply((1.0,), (1.0, 2.0))
        with self.assertRaises(ContractError):
            diffusion_generator_apply(((1.0,),), ((0.0, 0.0),))


class CLETests(unittest.TestCase):
    """PT-CLE-DOMAIN: all coefficients come from the same (S, a)."""

    def test_drift_noise_and_diffusion_share_reaction_core(self):
        model = mass_action_model(
            ("A", "B"),
            ({"id": "dimer", "reactants": {"A": 2}, "products": {"B": 1}, "rate_constant": "c"},),
            ("c",),
        )
        matrix = state_change_matrix(model)
        intensity = propensities(model, (3.0, 0.0), {"c": 3.0}, 0.0, continuous=True)
        self.assertEqual(intensity[0], 13.5)
        drift = reaction_drift(model, (3.0, 0.0), {"c": 3.0}, 0.0)
        noise = reaction_noise_matrix(model, (3.0, 0.0), {"c": 3.0}, 0.0)
        diffusion = reaction_diffusion(model, (3.0, 0.0), {"c": 3.0}, 0.0)
        np.testing.assert_allclose(drift, matrix @ intensity)
        np.testing.assert_allclose(noise, matrix * np.sqrt(intensity)[None, :])
        np.testing.assert_allclose(diffusion, noise @ noise.T)
        np.testing.assert_allclose(diffusion, 13.5 * np.asarray([[4.0, -2.0], [-2.0, 1.0]]))
        self.assertNotEqual(diffusion[0, 0], 0.5 * (noise @ noise.T)[0, 0])

    def test_stratonovich_simple_example_and_tensor_axes(self):
        converted = stratonovich_to_ito((0.0,), ((2.0,),), (((1.0,),),))
        np.testing.assert_allclose(converted, [1.0])
        with self.assertRaises(ContractError):
            stratonovich_to_ito((0.0,), ((2.0,),), ((1.0,),))


class CMETests(unittest.TestCase):
    """PT-CME-STRUCTURE and birth-death stationary Poisson structure."""

    def test_birth_death_stationary_poisson_and_explicit_truncation_outflow(self):
        model = birth_death_model()
        k, gamma = 2.0, 1.0
        maximum = 30
        states = tuple((count,) for count in range(maximum + 1))
        mean = k / gamma
        probabilities = np.asarray([math.exp(-mean) * mean**n / math.factorial(n) for n in range(maximum + 1)])
        residual = cme_residual(model, states, probabilities, {"k": k, "gamma": gamma}, 0.0)
        np.testing.assert_allclose(residual[:-1], 0.0, atol=2e-15, rtol=0.0)
        expected_outflow = k * probabilities[-1]
        self.assertAlmostEqual(residual[-1], -expected_outflow)
        self.assertAlmostEqual(cme_boundary_outflow(model, states, probabilities, {"k": k, "gamma": gamma}, 0.0), expected_outflow)
        self.assertAlmostEqual(float(np.sum(residual)), -expected_outflow)

    def test_zero_increment_event_cancels_exactly(self):
        model = mass_action_model(
            ("X",),
            ({"id": "self", "reactants": {"X": 1}, "products": {"X": 1}, "rate_constant": "k"},),
            ("k",),
        )
        residual = cme_residual(model, ((0,), (1,), (2,)), (0.2, 0.3, 0.5), {"k": 3.0}, 0.0)
        np.testing.assert_array_equal(residual, np.zeros(3))
        self.assertEqual(jump_generator_apply(model, lambda x: 5.0, (2,), {"k": 3.0}, 0.0), 0.0)

    def test_two_state_chain_matches_exact_evolution(self):
        model = mass_action_model(
            ("A", "B"),
            (
                {"id": "ab", "reactants": {"A": 1}, "products": {"B": 1}, "rate_constant": "k_ab"},
                {"id": "ba", "reactants": {"B": 1}, "products": {"A": 1}, "rate_constant": "k_ba"},
            ),
            ("k_ab", "k_ba"),
        )
        states = ((1, 0), (0, 1))
        t = 0.4
        k_ab, k_ba = 2.0, 1.0
        decay = math.exp(-(k_ab + k_ba) * t)
        probabilities = np.asarray([1.0 / 3.0 + 2.0 * decay / 3.0, 2.0 * (1.0 - decay) / 3.0])
        expected = np.asarray([-2.0 * decay, 2.0 * decay])
        theta = {"k_ab": k_ab, "k_ba": k_ba}
        residual = cme_residual(model, states, probabilities, theta, t)
        np.testing.assert_allclose(residual, expected, atol=1e-14)
        self.assertAlmostEqual(float(np.sum(residual)), 0.0)
        self.assertEqual(cme_boundary_outflow(model, states, probabilities, theta, t), 0.0)

        generator, adjoint = cme_test_function_pairing(
            model, states, probabilities, lambda x: x[0] + 2.0 * x[1], theta, t,
        )
        self.assertAlmostEqual(generator, adjoint)
        self.assertAlmostEqual(generator, expected[1])

    def test_pairing_does_not_hide_open_boundary(self):
        model = mass_action_model(
            ("X",),
            ({"id": "birth", "reactants": {}, "products": {"X": 1}, "rate_constant": "k"},),
            ("k",),
        )
        generator, adjoint = cme_test_function_pairing(
            model, ((0,),), (1.0,), lambda x: x[0], {"k": 2.0}, 0.0,
        )
        self.assertEqual(generator, 2.0)
        self.assertEqual(adjoint, 0.0)
        self.assertEqual(cme_boundary_outflow(model, ((0,),), (1.0,), {"k": 2.0}, 0.0), 2.0)

    def test_probability_axis_and_state_uniqueness_are_checked(self):
        model = birth_death_model()
        theta = {"k": 2.0, "gamma": 1.0}
        with self.assertRaises(ContractError):
            cme_residual(model, ((0,), (0,)), (0.5, 0.5), theta, 0.0)
        with self.assertRaises(ContractError):
            cme_residual(model, ((0,), (1,)), (1.0,), theta, 0.0)
        with self.assertRaises(ContractError):
            cme_residual(model, ((0,),), (-1.0,), theta, 0.0)


class RandomAndConstructorTests(unittest.TestCase):
    """PT-BROWNIAN-RNG and the deliberately small channel constructor."""

    def test_brownian_zero_dt_does_not_consume_rng_and_seed_replays(self):
        first = np.random.default_rng(12345)
        second = np.random.default_rng(12345)
        np.testing.assert_array_equal(brownian_increment(0.0, first, K=3), np.zeros(3))
        np.testing.assert_array_equal(brownian_increment(0.25, first, K=3), brownian_increment(0.25, second, K=3))
        np.testing.assert_array_equal(
            brownian_increment(0.25, np.random.default_rng(99), K=2),
            brownian_increment(0.25, np.random.default_rng(99), K=2),
        )
        with self.assertRaises(ContractError):
            brownian_increment(-0.1, np.random.default_rng(1))
        with self.assertRaises(ContractError):
            brownian_increment(1.0, np.random.default_rng(1), K=0)

    def test_box_muller_factor_two_and_increment_variance(self):
        z0, z1 = box_muller(math.exp(-0.5), 0.0)
        self.assertAlmostEqual(z0, 1.0)
        self.assertAlmostEqual(z1, 0.0)
        increments = brownian_increment(0.25, np.random.default_rng(2024), K=20000)
        self.assertLess(abs(float(np.mean(increments))), 0.01)
        self.assertLess(abs(float(np.var(increments)) - 0.25), 0.01)
        with self.assertRaises(ContractError):
            box_muller(0.0, 0.0)

    def test_mass_action_constructor_preserves_order_and_rejects_bad_definitions(self):
        definitions = (
            {"id": "r0", "reactants": {}, "products": {"X": 1}, "rate_constant": "k0"},
            {"id": "r1", "reactants": {"X": 1}, "products": {}, "rate_constant": "k1"},
        )
        channels = mass_action_channels(definitions)
        self.assertEqual(tuple(channel.id for channel in channels), ("r0", "r1"))
        self.assertTrue(all(isinstance(channel, ReactionSpec) for channel in channels))
        model = make_model(("X",), channels, ("k0", "k1"))
        np.testing.assert_array_equal(state_change_matrix(model), [[1, -1]])
        with self.assertRaises(ContractError):
            mass_action_channels(({"id": "bad", "reactants": {}},))
        with self.assertRaises(ContractError):
            mass_action_channels((definitions[0], definitions[0]))


if __name__ == "__main__":
    unittest.main()
