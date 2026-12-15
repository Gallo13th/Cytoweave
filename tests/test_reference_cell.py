"""Independent checks for the analytic, numerical and observation layers."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import binom, poisson

from cytoweave import ContractError
from cytoweave import reference_cell as ref


class ReferenceCellTests(unittest.TestCase):
    def test_exact_count_law_and_fourth_moment(self):
        for t in ref.GRID:
            p = np.exp(-0.5*t)
            mass = np.convolve(binom.pmf(np.arange(13), 12, p),
                               poisson.pmf(np.arange(100), 16*(1-p)))
            x = np.arange(mass.size)
            m = x @ mass
            v = (x-m)**2 @ mass
            np.testing.assert_allclose(ref.moments(t), (m, v, (x-m)**4 @ mass - v*v),
                                       rtol=1e-12, atol=1e-12)
        self.assertFalse(ref.ssa_check(np.full((128, 3), 99))["passed"])

    def test_coupled_noise_is_scaled_once_and_exit_is_final(self):
        dw = np.zeros((3, 2, 2))
        dw[0, 1, 0] = .5
        dw[1, 1, 1] = .5
        dw[2, 0, 0] = -10
        dw[2, 1, 0] = 100
        x = ref.cle_terminal(dw)
        np.testing.assert_allclose(x[:2], [13.75 + .5*np.sqrt(8), 13.75 - .5*np.sqrt(6.5)])
        self.assertTrue(np.isnan(x[2]))
        with patch.object(ref, "cle_terminal", return_value=np.array([2., np.nan])):
            rows, _ = ref.coupled_cle(2, 123)
        for row in rows:
            self.assertEqual(row["exit_rate"], .5)
            self.assertIsNone(row["rms_vs_coarser"])
            self.assertIsNone(row["sample_mean"])

    def test_discretization_and_third_moment(self):
        exact = ref.moments(1)[:2]
        errors = np.abs(np.array([ref.em_moments(n) for n in (8, 16, 32)]) - exact)
        self.assertTrue(np.all(np.diff(errors, axis=0) < 0))
        from scipy.integrate import quad
        gap = quad(lambda s: np.exp(-1.5*(1-s)) * (8-.5*ref.moments(s)[0]), 0., 1.)[0]
        self.assertAlmostEqual(ref.formal_third_gap(), gap)

    def test_calibration_uses_training_totals(self):
        f = ref.predict(np.array([2, 8]), np.array([2, 3]), 14, 10)
        self.assertEqual(f, dict(q_hat=.5, treated_prediction=5., unchanged_baseline=7.))
        for x, y in [([0], [0]), ([1], [2]), ([1], [-1]), ([1], [1, 1])]:
            with self.assertRaises(ValueError):
                ref.predict(np.array(x), np.array(y), 14, 10)

    def test_intervention_preserves_model(self):
        p = ref.reference_problem()
        treated = ref.intervene(p, 4.)
        self.assertEqual(p.model_digest, treated.model_digest)
        self.assertEqual(p.parameter_bindings["k_death"], treated.parameter_bindings["k_death"])
        self.assertEqual(ref.intervene(treated, 8.).problem_digest, p.problem_digest)
        with self.assertRaises(ContractError):
            ref.intervene(p, 8.)

    def test_quick_end_to_end(self):
        report = ref.run()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["status"], "PASS", report["checks"])
        self.assertEqual(report["causal_refusal"], "E-CLAIM-001")
        self.assertEqual(report["nonlinear"], dict(mean_drift=6, drift_at_mean=5))
        self.assertNotEqual(report["train_digest"], report["holdout_digest"])
        self.assertLess(report["prediction_error"], report["baseline_error"])
        self.assertEqual(report["hard_checked_trajectories"], 260)
