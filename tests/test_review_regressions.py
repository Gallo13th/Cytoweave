"""Regression tests for the eight blocking findings of the five-stage review.

Each test reproduces the *exact* counterexample written in
``audit/five_stage_project_review.md`` and asserts the reviewed behaviour.  The
test names carry the review numbering (A1, A2, B1, C1, D1, E1, E2, E3F) so the
audit response can cite them.

All eight tests failed on ``11886ac`` (the reviewed baseline) and pass after the
fix commit; ``audit/five_stage_review_response.md`` records the verification.
"""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.pathway_e3_examples import M_REF
from cytoweave.real_joint_omics import inject_real_joint_omics_constraints
from tests.test_backends import birth_death_problem
from tests.test_stage_b import PARAMETER_ORDER, count_data, synthetic_fit_problem


ROOT = Path(__file__).resolve().parents[1]


class ReviewRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="review-regression-", dir=ROOT / "working")
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    # ------------------------------------------------------------------ A1
    def test_A1_unit_bearing_binding_keeps_the_declared_scale(self):
        """Review A1: 60 1/min against a declared 1/s parameter must act as 1."""

        declared = birth_death_problem(
            x0=0, k=1.0, gamma=0.0, time_span=(0.0, 1.0), output_grid=(0.0, 1.0),
        )
        supplied = birth_death_problem(
            x0=0, k={"value": 60.0, "unit": "1/min"}, gamma=0.0,
            time_span=(0.0, 1.0), output_grid=(0.0, 1.0),
        )
        compiled = cw.compile(supplied, "ODE")
        self.assertAlmostEqual(float(cw.drift(compiled, np.array([0.0]), 0.0)[0]), 1.0, places=12)
        result = cw.simulate(compiled)
        self.assertAlmostEqual(float(result.states[-1, 0]), 1.0, places=6)
        np.testing.assert_allclose(
            result.states, cw.simulate(cw.compile(declared, "ODE")).states, rtol=1e-9, atol=1e-9,
        )

    # ------------------------------------------------------------------ A2
    def test_A2_scheduled_event_executes_exactly_once(self):
        """Review A2: [3,4,4] at origin 1e12 must be [2,3,3]."""

        directive = cw.InterventionDirective(
            stage="event",
            spec_ref="review-a2",
            resolved_targets=(("variable", "X"),),
            operator="add",
            value=1,
            unit="molecule",
            time=1.0e12 + 0.5,
            order=0,
        )
        problem = birth_death_problem(
            x0=2, k=0.0, gamma=0.0,
            time_span=(1.0e12, 1.0e12 + 2.0),
            output_grid=(1.0e12, 1.0e12 + 0.5, 1.0e12 + 2.0),
            scheduled_events=(cw.ScheduledEvent(directive),),
        )
        result = cw.simulate(cw.compile(problem, "ODE"))
        np.testing.assert_allclose(result.states[:, 0], [2.0, 3.0, 3.0])
        self.assertEqual(len(result.event_log), 1)

    # ------------------------------------------------------------------ B1
    def test_B1_unit_bearing_trainable_binding_does_not_raise_a_raw_error(self):
        """Review B1: fit must not raise a raw NumPy ValueError."""

        truth_problem, kernel = synthetic_fit_problem()
        truth = cw.simulate(cw.compile(truth_problem, "ODE"), rng=20261202)
        sample = cw.observe(kernel, truth, None, 20261203)
        data = count_data(truth_problem, sample, kernel.id)
        initial = truth_problem.updated(parameter_bindings={
            "k_birth": {"value": 4.0, "unit": "1/s"}, "k_death": 1.0,
        })
        cw.validate_problem(initial).raise_on_error()

        result = cw.fit(
            initial, data, PARAMETER_ORDER,
            {"backend": "ODE", "optimizer": "L-BFGS-B", "maxiter": 5},
        )
        self.assertIsInstance(result, cw.FitResult)

    # ------------------------------------------------------------------ C1
    def test_C1_multi_root_algebraic_branch_stays_continuous(self):
        """Review C1: z must be [2,2.25,2.75,3,3.5,4], not [2,2.25,1.75,2,2.5,3]."""

        residual = cw.RateDAG(
            (
                cw.state("X", domain="nonnegative", unit="1"),
                cw.state("Z", domain="nonnegative", unit="1"),
                cw.sub("diff", "Z", "X", unit="1"),
                cw.constant("one", 1.0, unit="1"),
                cw.constant("two", 2.0, unit="1"),
                cw.sub("c1", "diff", "one", unit="1"),
                cw.sub("c2", "diff", "two", unit="1"),
                cw.mul("g", "c1", "c2", unit="1"),
            ),
            "g",
            metadata={"formula": "(z-x-1)(z-x-2)"},
        )
        rate = cw.RateDAG((cw.constant("rate", 1.0, unit="1/s"),), "rate", metadata={"formula": "1"})
        model = cw.ModelSpec(
            blocks=(cw.ModelBlock("multi_root", variables=("X", "Z"), contributions=("growth",), constraints=("algebraic",)),),
            entities=(cw.EntitySpec("system", "synthetic_system"),),
            variables=(
                cw.VariableSpec("X", "system", "state", "multi_root", (), (), "1", "nonnegative_real"),
                cw.VariableSpec("Z", "system", "algebraic", "multi_root", (), (), "1", "nonnegative_real"),
            ),
            parameters=(),
            channels=(cw.ReactionSpec("growth", {}, {"X": 1}, rate),),
            constraints=(cw.algebraic_balance("algebraic", {"Z": residual}, hardness="HARD"),),
            state_order=("X",),
            channel_order=("growth",),
            provenance=({"source": "review C1 probe", "version": "1"},),
        )
        problem = cw.bind_problem(
            model, {}, cw.DAEInitial(x0={"X": 0.0}, z0={"Z": 2.0}),
            (0.0, 2.0), {}, {},
            {"data_role": "analytical_demonstration", "is_experimental_data": False},
            (), (), (0.0, 0.25, 0.75, 1.0, 1.5, 2.0),
        )
        result = cw.simulate(cw.compile(problem, "DAE", {"rtol": 1e-10, "atol": 1e-12}), rng=20261204)
        np.testing.assert_allclose(
            result.algebraic_states[:, 0], [2.0, 2.25, 2.75, 3.0, 3.5, 4.0], rtol=0.0, atol=1e-8,
        )

    # ------------------------------------------------------------------ D1
    def test_D1_non_uniform_weighted_adjoint_pairing_vanishes(self):
        """Review D1: pairing must be 0 (pre-fix forward side was 4, adjoint 2)."""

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

        forward = cw.nonlocal_generator_apply(n, kernel).values
        adjoint = cw.nonlocal_adjoint_apply(phi, kernel)
        forward_side = float(np.sum(kernel.integration_weights * phi * forward))
        adjoint_side = float(np.sum(kernel.integration_weights * n * adjoint))

        self.assertAlmostEqual(forward_side, 2.0, places=13)
        self.assertAlmostEqual(adjoint_side, 2.0, places=13)
        self.assertAlmostEqual(cw.weighted_adjoint_pairing(n, phi, kernel), 0.0, places=13)

    # ------------------------------------------------------------------ E1
    def test_E1_calibration_converts_the_response_product_to_the_output_unit(self):
        """Review E1: 1 mM x 1 count/uM must be 1000 count, not 1 count."""

        kernel = cw.poisson_count_kernel("review-e1", (M_REF,), observed_axes=("sample", "entity"))
        simulation = {
            "states": {M_REF: np.asarray([[1.0]])},
            "axes": ("sample", "entity"),
            "coordinates": {"sample": ("s1",), "entity": ("M",)},
            "units": {M_REF: "mM"},
        }
        calibration = cw.ObservationCalibration(
            "review-e1", "1", (M_REF,), "mM", "molecule", "molecule/uM",
            {M_REF: 1.0}, {"evidence_level": "declared_hypothesis"},
        )
        calibrated = cw.calibrate_observation_simulation(calibration, kernel, simulation)
        self.assertAlmostEqual(float(calibrated["states"][M_REF][0, 0]), 1000.0, places=9)

    # ------------------------------------------------------------------ E2
    def test_E2_stale_cached_likelihood_cannot_replace_the_current_one(self):
        """Review E2: a Poisson zero-count log-prob of -1 must not stand in for -2."""

        kernel = cw.poisson_count_kernel("review-e2", ("X",), observed_axes=("cell", "entity"))
        observed = {
            "values": np.asarray([[0]]), "axes": ("cell", "entity"), "unit": "molecule",
            "missing_mask": np.zeros((1, 1), dtype=bool),
        }

        def simulation(mean: float):
            return {
                "states": {"X": np.asarray([[mean]])},
                "axes": ("cell", "entity"),
                "coordinates": {"cell": ("c1",), "entity": ("E",)},
                "units": {"X": "molecule"},
            }

        self.assertAlmostEqual(cw.log_prob(kernel, observed, simulation(1.0)).total, -1.0, places=12)
        self.assertAlmostEqual(cw.log_prob(kernel, observed, simulation(2.0)).total, -2.0, places=12)

        case = cw.synthetic_joint_omics_case(self.directory / "e2")
        bundle = case.bundle
        modality_bundle = bundle.bundles["transcriptomics"]
        calibration = bundle.calibrations["transcriptomics"]
        doubled = dict(case.simulations["transcriptomics"])
        doubled["states"] = {
            ref: value * 2.0 for ref, value in case.simulations["transcriptomics"]["states"].items()
        }
        stale = cw.log_prob(
            modality_bundle.binding.kernel,
            modality_bundle.dataset,
            cw.calibrate_observation_simulation(calibration, modality_bundle.binding.kernel, doubled),
        )
        with self.assertRaises(cw.ContractError) as caught:
            cw.evaluate_joint_omics_constraints(
                bundle,
                simulations={"transcriptomics": case.simulations["transcriptomics"]},
                likelihoods={"transcriptomics": stale},
            )
        self.assertIn("E-REF-001", {item.code for item in caught.exception.report.errors})

    # ----------------------------------------------------------------- E3/F
    def test_E3F_hand_filled_context_label_cannot_override_the_problem(self):
        """Review E3/F: relabelling both inputs must not succeed."""

        case = cw.pbmc_joint_case(self.directory / "e3")
        relabelled = tuple(
            replace(item, context_id="unrelated-context") for item in case.inputs
        )
        with self.assertRaises(cw.ContractError) as caught:
            inject_real_joint_omics_constraints(relabelled)
        self.assertIn("E-CONTEXT-001", {item.code for item in caught.exception.report.errors})


if __name__ == "__main__":
    unittest.main()
