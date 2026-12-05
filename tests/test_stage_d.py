"""Stage-D spatial, population, density-residual and reduction tests."""

import unittest

import numpy as np

import cytoweave as cw


class ReactionDiffusionTests(unittest.TestCase):
    def test_neumann_mode_decays_and_conserves_total_mass(self):
        problem = cw.diffusion_field_problem()
        compiled = cw.compile(problem, "RD_PDE", {"rtol": 1e-10, "atol": 1e-12})
        result = cw.simulate(compiled, rng=1)
        self.assertIsInstance(result, cw.RDResult)
        exact = 2.0 + np.cos(np.pi * result.space) * np.exp(-0.05 * np.pi**2 * result.time[-1])
        np.testing.assert_allclose(result.states[-1, :, 0], exact, rtol=0.0, atol=8e-5)
        np.testing.assert_allclose(result.mass[:, 0], result.mass[0, 0], rtol=0.0, atol=2e-11)
        self.assertLess(float(np.max(np.abs(result.mass_balance_residual))), 1e-10)
        np.testing.assert_allclose(result.boundary_fluxes, 0.0, atol=1e-14)
        self.assertEqual(result.axes, ("time", "space", "state"))
        self.assertIn("not stochastic", result.discretization["spatial_diffusion_semantics"])

    def test_dirichlet_outward_flux_reduces_mass_with_discrete_balance(self):
        problem = cw.diffusion_field_problem(profile="dirichlet_sine")
        result = cw.simulate(cw.compile(problem, "RD_PDE"), rng=1)
        self.assertLess(result.mass[-1, 0], result.mass[0, 0])
        self.assertTrue(np.all(result.boundary_fluxes[:, :, 0] >= -1e-12))
        self.assertLess(float(np.max(np.abs(result.mass_balance_residual))), 1e-9)
        expected = np.sin(np.pi * result.space) * np.exp(-0.05 * np.pi**2 * result.time[-1])
        np.testing.assert_allclose(result.states[-1, :, 0], expected, rtol=0.0, atol=2e-4)

    def test_periodic_mode_has_paired_boundary_not_fictitious_zero_flux(self):
        problem = cw.diffusion_field_problem(profile="periodic_sine")
        result = cw.simulate(cw.compile(problem, "RD_PDE"), rng=1)
        self.assertEqual(result.boundary_axis, ())
        self.assertEqual(result.boundary_fluxes.shape, (len(result.time), 0, 1))
        np.testing.assert_allclose(result.mass[:, 0], 0.0, atol=1e-11)
        expected = np.sin(2.0 * np.pi * result.space) * np.exp(-0.05 * 4.0 * np.pi**2 * result.time[-1])
        np.testing.assert_allclose(result.states[-1, :, 0], expected, rtol=0.0, atol=4e-4)

    def test_robin_boundary_and_reaction_mass_balance(self):
        boundary = {
            "left": {"kind": "robin", "h": 0.3, "external": 1.0},
            "right": {"kind": "robin", "h": 0.3, "external": 1.0},
        }
        robin = cw.diffusion_field_problem(boundary=boundary)
        robin_result = cw.simulate(cw.compile(robin, "RD_PDE"), rng=1)
        self.assertLess(float(np.max(np.abs(robin_result.mass_balance_residual))), 1e-9)

        problem = cw.reaction_diffusion_problem()
        constraint = cw.boundary_flux("boundary_mass", hardness="HARD")
        model = cw.add_constraint(problem.model, constraint)
        problem = problem.updated(model=model)
        compiled = cw.compile(problem, "RD_PDE", {"rtol": 1e-10, "atol": 1e-12})
        result = cw.simulate(compiled, rng=1)
        time = result.time
        initial_mass = result.mass[0, 0]
        expected_mass = initial_mass * np.exp(-0.4 * time) + 0.3 / 0.4 * (1.0 - np.exp(-0.4 * time))
        np.testing.assert_allclose(result.mass[:, 0], expected_mass, rtol=0.0, atol=2e-9)
        report = cw.evaluate_constraints(compiled, result)
        self.assertTrue(report.valid)
        self.assertIs(report.status, cw.TestStatus.PASS)

    def test_missing_boundary_evidence_is_not_testable(self):
        problem = cw.reaction_diffusion_problem()
        model = cw.add_constraint(problem.model, cw.boundary_flux("boundary_mass", hardness="TEST"))
        compiled = cw.compile(problem.updated(model=model), "RD_PDE")
        report = cw.evaluate_constraints(compiled, {})
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)


class PopulationOperatorTests(unittest.TestCase):
    def setUp(self):
        self.support = np.linspace(0.0, 1.0, 5)
        self.weights = np.full(5, 0.25)
        # Each parent produces two daughters distributed over two child cells.
        division = np.zeros((5, 5))
        for index in range(5):
            division[index, index - 1 if index > 0 else index + 1] = 4.0
            division[index, index] = 4.0
        self.kernel = cw.PopulationKernel(
            self.support, self.weights,
            birth_rate=np.linspace(0.1, 0.3, 5),
            death_rate=np.linspace(0.02, 0.06, 5),
            division_kernel=division,
            local_net_source=np.linspace(-0.01, 0.02, 5),
        )
        self.n = np.linspace(0.5, 1.5, 5)
        self.phi = np.linspace(-0.2, 0.8, 5)

    def test_weighted_adjoint_identity_includes_local_and_nonlocal_terms(self):
        residual = cw.weighted_adjoint_pairing(self.n, self.phi, self.kernel)
        self.assertAlmostEqual(residual, 0.0, places=13)
        forward = cw.nonlocal_generator_apply(self.n, self.kernel)
        adjoint = cw.nonlocal_adjoint_apply(self.phi, self.kernel)
        left = np.sum(self.weights * self.phi * forward.values)
        right = np.sum(self.weights * self.n * adjoint)
        self.assertAlmostEqual(float(left - right), 0.0, places=13)
        np.testing.assert_allclose(self.kernel.daughters_per_division, 2.0)
        self.assertEqual(forward.measure, "number_density_rate")

    def test_non_uniform_weights_keep_the_weighted_adjoint_identity(self):
        kernel = cw.PopulationKernel(
            support=np.array([0.0, 1.0]),
            integration_weights=np.array([1.0, 2.0]),
            birth_rate=np.array([1.0, 0.0]),
            death_rate=np.zeros(2),
            division_kernel=np.array([[0.0, 1.0], [0.0, 0.0]]),
            local_net_source=0.0,
        )
        n = np.array([1.0, 0.0])
        phi = np.array([0.0, 1.0])

        self.assertAlmostEqual(cw.weighted_adjoint_pairing(n, phi, kernel), 0.0, places=13)
        forward = cw.nonlocal_generator_apply(n, kernel)
        adjoint = cw.nonlocal_adjoint_apply(phi, kernel)
        self.assertAlmostEqual(
            float(np.sum(kernel.integration_weights * phi * forward.values)
                  - np.sum(kernel.integration_weights * n * adjoint)),
            0.0, places=13,
        )

    def test_non_uniform_total_budget_uses_parent_weighted_daughters(self):
        kernel = cw.PopulationKernel(
            support=np.array([0.0, 1.0]),
            integration_weights=np.array([1.0, 2.0]),
            birth_rate=np.array([1.0, 0.0]),
            death_rate=np.zeros(2),
            division_kernel=np.array([[0.0, 1.0], [0.0, 0.0]]),
            local_net_source=0.0,
        )
        n = np.array([1.0, 0.0])
        forward = cw.nonlocal_generator_apply(n, kernel)
        daughter_source = (
            forward.values
            + (kernel.birth_rate + kernel.death_rate) * n
            - kernel.local_net_source * n
        )
        mass_source = float(kernel.integration_weights @ daughter_source)
        expected = float(np.sum(
            kernel.integration_weights * kernel.birth_rate * n * kernel.daughters_per_division
        ))
        self.assertAlmostEqual(mass_source, expected, places=13)

    def test_random_non_uniform_grid_pairing_vanishes(self):
        generator = np.random.default_rng(20261204)
        for _ in range(5):
            size = 6
            weights = generator.uniform(0.5, 2.0, size)
            kernel = cw.PopulationKernel(
                support=np.linspace(0.0, 1.0, size),
                integration_weights=weights,
                birth_rate=generator.uniform(0.1, 0.5, size),
                death_rate=generator.uniform(0.0, 0.2, size),
                division_kernel=generator.uniform(0.0, 1.0, (size, size)),
                local_net_source=generator.uniform(-0.05, 0.05, size),
            )
            n = generator.uniform(0.1, 1.5, size)
            phi = generator.uniform(-1.0, 1.0, size)
            self.assertAlmostEqual(cw.weighted_adjoint_pairing(n, phi, kernel), 0.0, places=11)

    def test_number_density_and_normalized_probability_are_distinct(self):
        density = cw.PopulationDensity(self.n, self.support, self.weights, "number_density")
        probability = cw.normalize_population_density(density, self.kernel)
        self.assertEqual(probability.measure, "probability_density")
        self.assertAlmostEqual(probability.mass, 1.0, places=14)
        self.assertAlmostEqual(density.mass, 1.25, places=14)
        self.assertEqual(probability.metadata["original_mass"], density.mass)


class FPEResidualTests(unittest.TestCase):
    def test_quadratic_density_checks_diffusion_factor_one_half(self):
        grid = np.linspace(-1.0, 1.0, 41)
        density = np.repeat((1.0 + grid**2)[None, :], 2, axis=0)
        zeros = np.zeros_like(density)
        evidence = {
            "density": density,
            "grid": grid,
            "time_derivatives": np.full_like(density, 2.0),
            "drift": zeros,
            "diffusion": np.full_like(density, 2.0),
            "source_rate": zeros,
            "nonlocal_rate": zeros,
            "measure": "number_density",
        }
        problem = cw.birth_death_problem()
        model = cw.add_constraint(problem.model, cw.fpe_number_density_residual("fpe_n", hardness="TEST"))
        report = cw.evaluate_constraints(problem.updated(model=model), evidence)
        self.assertIs(report.status, cw.TestStatus.PASS)
        self.assertLess(float(np.max(np.abs(report.residuals[0].values))), 1e-11)

        probability = dict(evidence, measure="probability_density", probability_mode="conservative")
        model = cw.add_constraint(problem.model, cw.fpe_probability_residual("fpe_p", hardness="TEST"))
        report = cw.evaluate_constraints(problem.updated(model=model), probability)
        self.assertIs(report.status, cw.TestStatus.PASS)

    def test_snapshot_without_time_derivative_is_not_testable(self):
        grid = np.linspace(0.0, 1.0, 5)
        density = np.ones((1, 5))
        evidence = {
            "density": density, "grid": grid, "measure": "probability_density",
            "probability_mode": "conservative", "drift": np.zeros_like(density),
            "diffusion": np.ones_like(density), "source_rate": np.zeros_like(density),
            "nonlocal_rate": np.zeros_like(density),
        }
        problem = cw.birth_death_problem()
        model = cw.add_constraint(problem.model, cw.fpe_probability_residual("fpe_p", hardness="TEST"))
        report = cw.evaluate_constraints(problem.updated(model=model), evidence)
        self.assertIs(report.status, cw.TestStatus.NOT_TESTABLE)
        self.assertEqual(len(report.residuals[0].values), 0)


class ReductionTests(unittest.TestCase):
    def test_affine_decoder_tangent_and_covariance(self):
        decoder = cw.LinearDecoder(
            "affine", "1.0.0", np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 0.5]]),
            np.array([1.0, 2.0, 3.0]), ("X", "Y", "Z"), ("u", "v"),
            ("1", "1", "1"), ("1", "1"),
        )
        latent = np.array([0.5, -0.2])
        np.testing.assert_allclose(cw.decode_latent(decoder, latent), decoder.matrix @ latent + decoder.offset)
        np.testing.assert_allclose(cw.project_tangent(decoder, latent), decoder.matrix @ latent)
        covariance = np.array([[2.0, 0.3], [0.3, 1.0]])
        np.testing.assert_allclose(
            cw.transform_covariance(decoder, covariance),
            decoder.matrix @ covariance @ decoder.matrix.T,
        )
        self.assertFalse(decoder.matrix.flags.writeable)
        with self.assertRaises(cw.ContractError):
            cw.project_tangent(None, latent)

    def test_graph_decoder_is_versioned_and_not_physical_time(self):
        adjacency = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        decoder = cw.graph_spectral_decoder(
            adjacency, node_axis=("a", "b", "c", "d"), latent_axis=("z1", "z2"),
            decoder_id="path-graph", version="1.0.0",
        )
        self.assertEqual(decoder.matrix.shape, (4, 2))
        self.assertEqual(decoder.decode(np.zeros(2)).shape, (4,))
        self.assertFalse(decoder.metadata["physical_time_calibrated"])
        self.assertIn("representation only", decoder.metadata["scope"])


if __name__ == "__main__":
    unittest.main()
