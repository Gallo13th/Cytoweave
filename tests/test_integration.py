"""Cross-module acceptance tests for the stage-A vertical slice."""

import unittest

import numpy as np

import cytoweave
from cytoweave import (
    ContractError,
    InterventionDirective,
    ObservationSpec,
    StateInitial,
    apply_structural_intervention,
    bind_observation,
    binomial_thinning_kernel,
    birth_death_problem,
    compile,
    log_prob,
    observe,
    self_repressing_gene_model,
    self_repressing_gene_problem,
    simulate,
    state_change_matrix,
    validate_model,
)


DATASET = {"uri": "file:///synthetic-counts.npy", "sha256": "0" * 64, "media_type": "application/x-npy"}


def observation_record(observation_id="umi"):
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality="scrna_seq",
        dataset_ref=DATASET,
        entity_map={"map_version": "1", "entities": ()},
        observed_variables=({
            "name": "Y", "values_ref": "Y", "data_type": "integer",
            "support": "nonnegative_integer", "unit": "molecule", "axes": ("time",),
        },),
        state={
            "dynamic_layers": ("CME",),
            "variables": ({
                "state_id": "X", "entity_id": "X", "semantics": "molecule_count",
                "unit": "molecule", "support": "nonnegative_integer", "volume_ref": None,
            },),
        },
        coordinates={"sample_key": "sample", "entity_axis": "X"},
        design={"context_key": "context", "batch_key": "batch", "sample_manifest_ref": "manifest"},
        observation_operator={"kernel_ref": observation_id},
        likelihood={"family": "binomial", "support": "nonnegative_integer"},
        intended_claims=("distribution_fit",),
        identifiability={"assumptions": (), "nonidentifiable_claims": ("absolute_molecule_number",)},
        validation={},
    )


class PublicIntegrationTests(unittest.TestCase):
    def test_public_entry_point_and_reaction_digest(self):
        model = self_repressing_gene_model()
        self.assertEqual(cytoweave.__version__, "0.1.0")
        self.assertEqual(len(model.model_digest), 64)
        np.testing.assert_array_equal(
            state_change_matrix(model),
            np.array([[1, -1, 0, 0], [0, 0, 1, -1]]),
        )
        directive = InterventionDirective(
            "structure", "knockdown", (("channel", "R1"),), "scale_rate", value=0.25,
        )
        intervened = apply_structural_intervention(model, directive)
        self.assertNotEqual(intervened.model_digest, model.model_digest)
        self.assertIs(intervened.channels[1], model.channels[1])

    def test_kernel_and_data_dual_identity_is_valid(self):
        problem = birth_death_problem()
        kernel = binomial_thinning_kernel("umi", ("X",), 0.5, observed_axes=("time",))
        model = bind_observation(problem.model, kernel)
        model = bind_observation(model, observation_record())
        report = validate_model(model)
        self.assertTrue(report.ok, report.diagnostics)
        self.assertEqual(len(model.observations), 2)
        self.assertEqual(model.observations[0].id, model.observations[1].observation_id)

    def test_declare_compile_simulate_observe_and_score(self):
        problem = birth_death_problem(x0=4, output_grid=(0.0, 0.25, 0.5))
        kernel = binomial_thinning_kernel("umi", ("X",), 0.5, observed_axes=("time",))
        model = bind_observation(problem.model, kernel)
        rebound = problem.updated(model=model)
        compiled = compile(rebound, "SSA")
        trajectory = simulate(compiled, rng=20261203)
        sample = observe(kernel, trajectory, {}, rng=17)
        likelihood = log_prob(kernel, sample, trajectory)
        self.assertEqual(sample.values.shape, (3,))
        self.assertEqual(sample.axes, ("time",))
        self.assertEqual(likelihood.n_valid, 3)
        self.assertTrue(np.isfinite(likelihood.total))
        self.assertTrue(np.all(sample.values <= trajectory.states[:, 0]))
        self.assertFalse(sample.values.flags.writeable)

    def test_self_repression_compiles_to_all_stage_a_backends(self):
        problem = self_repressing_gene_problem(
            time_span=(0.0, 0.2), output_grid=(0.0, 0.1, 0.2),
        )
        ode = simulate(compile(problem, "ODE"))
        ssa = simulate(compile(problem, "SSA"), rng=9)
        cle = simulate(compile(problem, "CLE", {"dt": 0.0001, "max_steps": 10000}), rng=9)
        self.assertEqual(ode.states.shape, (3, 2))
        self.assertEqual(ssa.states.shape, (3, 2))
        self.assertTrue(np.all(ssa.states >= 0))
        self.assertTrue(np.all(ssa.states == np.floor(ssa.states)))
        # Ordinary CLE has no strict non-negativity guarantee.  Both a complete
        # trajectory and an explicitly diagnosed prefix are valid outcomes; the
        # forbidden behaviour would be silent clipping or relabelling as success.
        if hasattr(cle, "reason"):
            self.assertEqual(type(cle).__name__, "IncompleteResult")
            self.assertIn("E-STATE-001", {item.code for item in cle.diagnostics})

    def test_propensity_units_are_parseable_and_checked_at_compile(self):
        self.assertTrue(cytoweave.compatible(cytoweave.parse_unit("1/time"), "1/s"))
        problem = birth_death_problem()
        bad_rate = cytoweave.mass_action("bad_birth", {}, "k_birth", unit="1")
        bad_model = problem.model.updated(channels=(
            problem.model.channels[0].updated(rate_dag=bad_rate), problem.model.channels[1],
        ))
        report = cytoweave.validate_compilation(problem.updated(model=bad_model), "ODE")
        self.assertFalse(report.ok)
        self.assertIn("E-UNIT-001", {item.code for item in report.errors})

    def test_simulate_has_no_ad_hoc_initial_or_intervention_argument(self):
        compiled = compile(birth_death_problem(), "ODE")
        with self.assertRaises(TypeError):
            simulate(compiled, initial=StateInitial({"X": 100}))
        with self.assertRaises(TypeError):
            simulate(compiled, intervention=object())


if __name__ == "__main__":
    unittest.main()
