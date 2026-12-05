import math
import unittest

import numpy as np

from cytoweave.errors import ContractError
from cytoweave.observation import (
    DataBinding,
    attach_observation_data,
    bind_observation,
    binomial_thinning_kernel,
    log_prob,
    observe,
)
from cytoweave.specs import (
    EntitySpec,
    ModelSpec,
    ObservationSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
)


DATASET = {"uri": "file:///counts.npy", "sha256": "a" * 64, "media_type": "application/x-npy"}


def make_model(domain="nonnegative_integer"):
    return ModelSpec(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(
            VariableSpec(
                "X", "cell", "state", "core", (), (), "molecule", domain,
            ),
        ),
        parameters=(ParameterSpec("q", "1", "unit_interval", bounds=(0, 1)),),
        channels=(
            ReactionSpec("birth", {}, {"X": 1}, {"type": "registered", "version": "1"}),
        ),
        state_order=("X",),
        channel_order=("birth",),
    )


def make_problem(model):
    return ProblemSpec(
        model=model,
        parameter_bindings={"q": 0.25},
        initial=StateInitial({"X": 2}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0),
    )


def make_spec(model_digest=None, observation_id="obs"):
    validation = {"compile_policy_ref": "policy", "runtime_tests": (), "random_seed_policy": {"algorithm": "PCG64"}}
    if model_digest is not None:
        validation["model_digest"] = model_digest
    return ObservationSpec(
        spec_version="1.0.0",
        observation_id=observation_id,
        modality="scrna_seq",
        dataset_ref=DATASET,
        entity_map={"map_version": "1", "entities": ()},
        observed_variables=(
            {
                "name": "Y",
                "values_ref": "Y",
                "data_type": "integer",
                "support": "nonnegative_integer",
                "unit": "molecule",
                "semantics": "UMI_count",
                "axes": (),
            },
        ),
        state={
            "dynamic_layers": ("CME",),
            "variables": (
                {
                    "state_id": "X",
                    "entity_id": "cell",
                    "semantics": "molecule_count",
                    "unit": "molecule",
                    "support": "nonnegative_integer",
                    "volume_ref": None,
                },
            ),
        },
        coordinates={"sample_key": "sample", "entity_axis": "gene"},
        design={"context_key": "context", "batch_key": "batch", "sample_manifest_ref": "manifest"},
        observation_operator={
            "kernel_ref": observation_id,
            "operator_type": "thinning",
            "expression_ref": "binomial_thinning:1.0",
            "parameters": {"capture_efficiency": "q"},
            "map_from_state_to_observation": "identity_before_thinning",
        },
        likelihood={
            "family": "binomial",
            "support": "nonnegative_integer",
            "dispersion_semantics": "technical_capture",
            "parameter_refs": {"q": "q"},
            "independence_assumptions": ("state_element",),
        },
        intended_claims=("distribution_fit",),
        identifiability={"assumptions": ("known_q",), "identifiable_parameter_refs": (), "nonidentifiable_claims": ("absolute_molecule_number",)},
        validation=validation,
    )


class ThinningKernelTests(unittest.TestCase):
    def test_constructor_rejects_invalid_q_and_continuous_state(self):
        for q in (0, -0.1, 1.1, float("nan"), True):
            with self.subTest(q=q), self.assertRaises(ContractError):
                binomial_thinning_kernel("obs", ("X",), q)
        with self.assertRaises(ContractError):
            binomial_thinning_kernel("obs", ("X",), 0.2, state_domains={"X": "continuous"})
        with self.assertRaises(ContractError):
            bind_observation(make_model(domain="nonnegative"), binomial_thinning_kernel("obs", ("X",), 0.2))

    def test_binding_discriminates_kernel_and_data_without_changing_reactions(self):
        model = make_model()
        kernel = binomial_thinning_kernel("obs", ("X",), "q")
        with_kernel = bind_observation(model, kernel)
        self.assertIs(with_kernel.channels[0], model.channels[0])
        self.assertEqual(with_kernel.variables, model.variables)
        with_data = bind_observation(with_kernel, make_spec())
        self.assertIs(with_data.channels[0], model.channels[0])
        self.assertIs(with_data.observations[0], kernel)
        self.assertIsInstance(with_data.observations[1], ObservationSpec)
        with self.assertRaises(ContractError):
            bind_observation(model, make_spec())
        with self.assertRaises(ContractError):
            bind_observation(with_kernel, make_spec(observation_id="other"))


class ObserveTests(unittest.TestCase):
    def test_large_sample_conditional_mean_variance_and_replay(self):
        kernel = binomial_thinning_kernel("obs", ("X",), 0.25, observed_axes=("cell",))
        physical = np.full(20_000, 80, dtype=np.int64)
        simulation = {
            "states": {"X": physical},
            "axes": ("cell",),
            "units": {"X": "molecule"},
            "model_digest": "model-v1",
            "problem_digest": "problem-v1",
        }
        sample = observe(kernel, simulation, {}, np.random.SeedSequence(2026))
        replay = observe(kernel, simulation, {}, 2026)
        self.assertAlmostEqual(float(sample.values.mean()), 20.0, delta=0.25)
        self.assertAlmostEqual(float(sample.values.var()), 15.0, delta=0.8)
        np.testing.assert_array_equal(sample.values, replay.values)
        self.assertEqual(sample.axes, ("cell",))
        self.assertEqual(sample.unit, "molecule")
        self.assertFalse(sample.values.flags.writeable)
        self.assertFalse(sample.missing_mask.flags.writeable)
        self.assertEqual(sample.simulation_summary["model_digest"], "model-v1")
        self.assertEqual(sample.rng_record["stream"], "observation")
        np.testing.assert_array_equal(physical, np.full(20_000, 80))
        with self.assertRaises(ValueError):
            sample.values[0] = 0

    def test_noninteger_latent_state_is_rejected(self):
        kernel = binomial_thinning_kernel("obs", ("X",), 0.5)
        simulation = {"states": {"X": np.array(2.5)}, "axes": (), "units": {"X": "molecule"}}
        with self.assertRaises(ContractError):
            observe(kernel, simulation, {}, 1)

    def test_bound_parameter_is_explicitly_required(self):
        kernel = binomial_thinning_kernel("obs", ("X",), "q")
        simulation = {"states": {"X": np.array(4)}, "axes": (), "units": {"X": "molecule"}}
        sample = observe(kernel, simulation, {"parameters": {"q": {"value": 0.5, "unit": "1"}}}, 2)
        self.assertTrue(0 <= int(sample.values) <= 4)
        with self.assertRaises(ContractError):
            observe(kernel, simulation, {}, 2)
        with self.assertRaises(ContractError):
            observe(kernel, simulation, {"parameters": {"q": 1.2}}, 2)


class LogProbTests(unittest.TestCase):
    def setUp(self):
        self.kernel = binomial_thinning_kernel("obs", ("X",), 0.5)
        self.simulation = {"states": {"X": np.array(2)}, "axes": (), "units": {"X": "molecule"}}

    def test_conditional_binomial_value_and_groups(self):
        result = log_prob(
            self.kernel,
            {"values": np.array(1), "axes": (), "unit": "molecule"},
            self.simulation,
        )
        self.assertAlmostEqual(result.total, math.log(0.5))
        self.assertEqual(result.n_valid, 1)
        self.assertEqual(result.group_indices, ((),))
        self.assertFalse(result.values.flags.writeable)

    def test_illegal_observations_are_errors_not_zero_probability(self):
        for observed in (0.5, -1, 3):
            with self.subTest(observed=observed), self.assertRaises(ContractError):
                log_prob(self.kernel, {"values": np.array(observed), "axes": (), "unit": "molecule"}, self.simulation)

    def test_mathematical_zero_has_runtime_inf_and_serialization_tag(self):
        certain = binomial_thinning_kernel("certain", ("X",), 1.0)
        result = log_prob(certain, {"values": np.array(1), "axes": (), "unit": "molecule"}, self.simulation)
        self.assertEqual(result.total, -math.inf)
        self.assertEqual(result.serialized_total, {"tag": "neg_infinity"})
        self.assertEqual(result.to_dict()["total"], {"tag": "neg_infinity"})

    def test_mask_reduces_valid_groups_without_using_nan(self):
        kernel = binomial_thinning_kernel("obs", ("X",), 0.5, observed_axes=("cell",))
        simulation = {"states": {"X": np.array([5, 5, 5])}, "axes": ("cell",), "units": {"X": "molecule"}}
        result = log_prob(
            kernel,
            {
                "values": np.array([1, 0, 3]),
                "axes": ("cell",),
                "unit": "molecule",
                "missing_mask": np.array([False, True, False]),
            },
            simulation,
        )
        self.assertEqual(result.n_valid, 2)
        self.assertEqual(result.group_indices, ((0,), (2,)))
        self.assertAlmostEqual(result.total, float(result.values.sum()))

    def test_axis_unit_and_simulation_summary_mismatch_are_rejected(self):
        with self.assertRaises(ContractError):
            log_prob(self.kernel, {"values": np.array([1]), "axes": ("cell",), "unit": "molecule"}, self.simulation)
        sample = observe(self.kernel, self.simulation, {}, 7)
        changed = dict(self.simulation, simulation_digest="another-simulation")
        with self.assertRaises(ContractError):
            log_prob(self.kernel, sample, changed)


class DataBindingTests(unittest.TestCase):
    def test_attachment_does_not_modify_model_or_problem(self):
        model = bind_observation(make_model(), binomial_thinning_kernel("obs", ("X",), "q"))
        problem = make_problem(model)
        digest = model.model_digest
        problem_digest = problem.problem_digest
        binding = attach_observation_data(problem, make_spec(model_digest=digest))
        self.assertIsInstance(binding, DataBinding)
        self.assertIs(binding.problem, problem)
        self.assertEqual(binding.model_digest, digest)
        self.assertEqual(model.model_digest, digest)
        self.assertEqual(problem.problem_digest, problem_digest)
        with self.assertRaises(ContractError):
            attach_observation_data(problem, make_spec(model_digest="wrong"))
        bad = make_spec().updated(dataset_ref={"uri": "counts", "sha256": "bad", "media_type": "application/x-npy"})
        with self.assertRaises(ContractError):
            attach_observation_data(problem, bad)

    def test_legacy_fields_require_canonical_equality(self):
        model = bind_observation(make_model(), binomial_thinning_kernel("obs", ("X",), "q"))
        problem = make_problem(model)
        spec = make_spec()
        legacy = dict(spec.__dict__)
        legacy["id"] = legacy.pop("observation_id")
        state = dict(legacy["state"])
        legacy["state_variables"] = state.pop("variables")
        legacy["state"] = state
        binding = attach_observation_data(problem, legacy)
        self.assertEqual(binding.observation_id, "obs")
        conflicting = dict(legacy)
        conflicting["state_variables"] = ()
        with self.assertRaises(ContractError):
            attach_observation_data(problem, conflicting)


if __name__ == "__main__":
    unittest.main()
