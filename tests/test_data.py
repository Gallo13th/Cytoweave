import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

import cytoweave as cw


ROOT = Path(__file__).resolve().parents[1]
UNTIMED = {"kind": "untimed", "values_ref": None, "unit": None, "origin": None}


def default_arrays(state_refs=("X",), observed_axes=("cell", "gene")):
    axes = (("state_ref",) if len(state_refs) > 1 else ()) + tuple(observed_axes)
    sizes = {"state_ref": len(state_refs), "cell": 4, "gene": 1, "time": 2}
    shape = tuple(sizes[axis] for axis in axes)
    arrays = {
        "values": (np.arange(np.prod(shape)).reshape(shape) % 5).astype(np.int64),
        "axes": np.asarray(axes),
        "missing_mask": np.zeros(shape, dtype=bool),
        "unit": np.asarray("molecule"),
        "semantics": np.asarray("UMI_count"),
    }
    for axis, size in zip(axes, shape):
        if axis == "state_ref":
            coordinate = np.asarray(state_refs)
        elif axis == "time":
            coordinate = np.linspace(0.0, 1.0, size)
        elif axis == "gene":
            coordinate = np.asarray(["X"] * size)
        else:
            coordinate = np.asarray([f"{axis}_{index}" for index in range(size)])
        arrays[f"coordinate__{axis}"] = coordinate
    return arrays


class CountDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="count-data-", dir=ROOT / "working")
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def path(self, name="counts.npz"):
        return self.directory / name

    def make_binding(
        self,
        path,
        *,
        arrays=None,
        state_refs=("X",),
        observed_axes=("cell", "gene"),
        time=None,
        intended_claims=("distribution_fit",),
        nonidentifiable_claims=("unique_dynamics", "absolute_molecule_number"),
        latent=False,
        physical_decoder_ref=None,
        digest_override=None,
        design_changes=None,
    ):
        arrays = default_arrays(state_refs, observed_axes) if arrays is None else arrays
        np.savez(path, **arrays)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model = cw.ModelSpec(
            entities=(cw.EntitySpec("cell", "cell_type"),),
            variables=tuple(
                cw.VariableSpec(ref, "cell", "state", "core", (), (), "molecule", "nonnegative_integer")
                for ref in state_refs
            ),
            parameters=(cw.ParameterSpec("q", "1", "unit_interval", bounds=(0, 1)),),
            channels=(cw.ReactionSpec("birth", {}, {state_refs[0]: 1}, {"type": "registered", "version": "1"}),),
            state_order=tuple(state_refs),
            channel_order=("birth",),
        )
        kernel = cw.binomial_thinning_kernel(
            "obs", state_refs, "q", observed_axes=observed_axes,
        )
        model = cw.bind_observation(model, kernel)
        problem = cw.ProblemSpec(
            model=model,
            parameter_bindings={"q": 0.25},
            initial=cw.StateInitial({ref: 10 for ref in state_refs}),
            time_span=(0.0, 1.0),
            boundary={},
            inputs={},
            context={},
            scheduled_events=(),
            approximations=(),
            output_grid=(0.0, 1.0),
        )
        design = {
            "context_key": "context",
            "batch_key": "batch",
            "sample_manifest_ref": "synthetic-manifest",
        }
        design.update(design_changes or {})
        spec = cw.ObservationSpec(
            spec_version="1.0.0",
            observation_id="obs",
            modality="scrna_seq",
            dataset_ref={
                "uri": path.resolve().as_uri(),
                "sha256": digest_override or digest,
                "media_type": "application/x-npz",
            },
            entity_map={
                "map_version": "synthetic-1",
                "entities": tuple(
                    {"entity_id": ref, "entity_type": "gene", "compartment": None, "external_ids": {}}
                    for ref in state_refs
                ),
            },
            observed_variables=(
                {
                    "name": "Y",
                    "values_ref": "values",
                    "data_type": "integer",
                    "support": "nonnegative_integer",
                    "unit": "molecule",
                    "semantics": "UMI_count",
                    "axes": tuple(observed_axes),
                },
            ),
            state={
                "dynamic_layers": ("CME", "LATENT_COUPLED") if latent else ("CME",),
                "variables": tuple(
                    {
                        "state_id": ref,
                        "entity_id": "cell",
                        "semantics": "molecule_count",
                        "unit": "molecule",
                        "support": "nonnegative_integer",
                        "volume_ref": None,
                    }
                    for ref in state_refs
                ),
                "physical_decoder_ref": physical_decoder_ref,
            },
            coordinates={
                "cell_key": "cell",
                "sample_key": "sample",
                "entity_axis": "gene",
                "time": UNTIMED if time is None else time,
            },
            design=design,
            observation_operator={
                "kernel_ref": "obs",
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
            intended_claims=tuple(intended_claims),
            identifiability={
                "assumptions": ("known_q", "synthetic_data_only"),
                "identifiable_parameter_refs": (),
                "nonidentifiable_claims": tuple(nonidentifiable_claims),
            },
            validation={
                "compile_policy_ref": "synthetic-policy",
                "runtime_tests": (),
                "random_seed_policy": {"algorithm": "PCG64"},
                "model_digest": model.model_digest,
            },
        )
        return cw.attach_observation_data(problem, spec)

    def assert_error_code(self, code, binding, path):
        with self.assertRaises(cw.ContractError) as caught:
            cw.load_count_data(binding, path)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception

    def test_loads_synthetic_counts_digest_coordinates_and_readonly_arrays(self):
        path = self.path()
        arrays = default_arrays()
        arrays["values"] = np.asarray([[0], [1], [2], [5]], dtype=np.int64)
        arrays["missing_mask"] = np.asarray([[False], [False], [True], [False]])
        arrays["missing_reason"] = np.asarray("synthetic dropout annotation")
        binding = self.make_binding(path, arrays=arrays)

        dataset = cw.load_count_data(binding, path)
        self.assertIsInstance(dataset, cw.CountDataset)
        self.assertEqual(dataset.axes, ("cell", "gene"))
        self.assertEqual(dataset.coordinates["gene"], ("X",))
        self.assertEqual(dataset.file_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(dataset.n_valid, 3)
        self.assertEqual(dataset.n_missing, 1)
        self.assertEqual(dataset.missing_reasons, ("synthetic dropout annotation",))
        self.assertAlmostEqual(dataset.descriptive_statistics["mean"], 2.0)
        self.assertAlmostEqual(dataset.descriptive_statistics["variance"], 14.0 / 3.0)
        self.assertAlmostEqual(dataset.descriptive_statistics["zero_proportion"], 1.0 / 3.0)
        self.assertFalse(dataset.values.flags.writeable)
        self.assertFalse(dataset.missing_mask.flags.writeable)
        with self.assertRaises(ValueError):
            dataset.values[0, 0] = 9
        with self.assertRaises(TypeError):
            dataset.coordinates["gene"] = ("other",)

    def test_readiness_is_observation_binding_only(self):
        path = self.path()
        binding = self.make_binding(path)
        dataset = cw.load_count_data(binding, path)
        readiness = dataset.readiness
        self.assertTrue(readiness.observation_binding_ready)
        self.assertTrue(readiness.ok)
        self.assertFalse(readiness.simulation_ready)
        self.assertFalse(readiness.fit_ready)
        self.assertFalse(readiness.identify_ready)
        self.assertEqual(readiness.scope, "observation_binding_only")
        self.assertIn("unique_dynamics_identification", readiness.disabled_claims)
        self.assertEqual(dataset.descriptive_statistics["evidence_scope"], "descriptive_only_not_dynamics_validation")

    def test_multistate_state_axis_requires_exact_order(self):
        path = self.path()
        arrays = default_arrays(("X", "Y"))
        binding = self.make_binding(path, arrays=arrays, state_refs=("X", "Y"))
        dataset = cw.load_count_data(binding, path)
        self.assertEqual(dataset.axes, ("state_ref", "cell", "gene"))
        self.assertEqual(dataset.coordinates["state_ref"], ("X", "Y"))
        self.assertEqual(dataset.values.shape, (2, 4, 1))

        swapped = dict(arrays)
        swapped["coordinate__state_ref"] = np.asarray(["Y", "X"])
        binding = self.make_binding(self.path("swapped.npz"), arrays=swapped, state_refs=("X", "Y"))
        self.assert_error_code("E-REF-001", binding, self.path("swapped.npz"))

    def test_digest_mismatch_is_rejected_before_loading(self):
        path = self.path()
        binding = self.make_binding(path, digest_override="0" * 64)
        error = self.assert_error_code("E-REF-001", binding, path)
        self.assertEqual(error.report.errors[0].path, "/dataset_ref/sha256")

    def test_float_negative_and_boolean_counts_are_rejected(self):
        for name, values in (
            ("float", np.asarray([[0.0], [1.0], [2.0], [3.0]])),
            ("negative", np.asarray([[0], [1], [-2], [3]], dtype=np.int64)),
            ("boolean", np.asarray([[False], [True], [True], [False]])),
        ):
            with self.subTest(name=name):
                path = self.path(f"{name}.npz")
                arrays = default_arrays()
                arrays["values"] = values
                binding = self.make_binding(path, arrays=arrays)
                self.assert_error_code("E-OBS-001", binding, path)

    def test_transposed_axes_and_bad_coordinate_lengths_are_rejected(self):
        path = self.path("transposed.npz")
        arrays = default_arrays()
        arrays["values"] = arrays["values"].T.copy()
        arrays["missing_mask"] = arrays["missing_mask"].T.copy()
        arrays["axes"] = np.asarray(["gene", "cell"])
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-OBS-001", binding, path)

        path = self.path("coordinate.npz")
        arrays = default_arrays()
        arrays["coordinate__cell"] = np.asarray(["only_one"])
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-SCHEMA-001", binding, path)

    def test_duplicate_coordinate_ids_are_rejected(self):
        path = self.path()
        arrays = default_arrays()
        arrays["coordinate__cell"] = np.asarray(["same", "same", "cell_2", "cell_3"])
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-SCHEMA-001", binding, path)

    def test_missing_mask_and_reasons_are_explicit(self):
        for name, change, code in (
            ("absent", {"missing_mask": None}, "E-SCHEMA-001"),
            ("not_boolean", {"missing_mask": np.zeros((4, 1), dtype=np.int64)}, "E-OBS-001"),
            (
                "reason_absent",
                {"missing_mask": np.asarray([[False], [True], [False], [False]])},
                "E-SCHEMA-001",
            ),
            (
                "reason_empty",
                {
                    "missing_mask": np.asarray([[False], [True], [False], [False]]),
                    "missing_reason": np.asarray(""),
                },
                "E-SCHEMA-001",
            ),
        ):
            with self.subTest(name=name):
                path = self.path(f"{name}.npz")
                arrays = default_arrays()
                for key, value in change.items():
                    if value is None:
                        arrays.pop(key)
                    else:
                        arrays[key] = value
                binding = self.make_binding(path, arrays=arrays)
                self.assert_error_code(code, binding, path)

    def test_object_arrays_and_pickle_dependencies_are_rejected(self):
        path = self.path()
        arrays = default_arrays()
        arrays["unsafe_metadata"] = np.asarray([{"not": "safe"}], dtype=object)
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-SCHEMA-001", binding, path)

    def test_unit_and_semantics_must_match_raw_count_kernel(self):
        path = self.path("unit.npz")
        arrays = default_arrays()
        arrays["unit"] = np.asarray("1")
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-UNIT-001", binding, path)

        path = self.path("semantics.npz")
        arrays = default_arrays()
        arrays["semantics"] = np.asarray("normalized_expression")
        binding = self.make_binding(path, arrays=arrays)
        self.assert_error_code("E-OBS-001", binding, path)

    def test_nonphysical_time_rejects_absolute_and_unique_dynamics_claims(self):
        for claim in ("absolute_rate", "unique_drift", "unique_dynamics"):
            with self.subTest(claim=claim):
                path = self.path(f"{claim}.npz")
                binding = self.make_binding(
                    path,
                    intended_claims=(claim,),
                    nonidentifiable_claims=("absolute_molecule_number",),
                )
                self.assert_error_code("E-TIME-001", binding, path)

    def test_single_snapshot_rejects_unique_dynamics_and_trajectory_claims(self):
        path = self.path("dynamics.npz")
        arrays = default_arrays(observed_axes=("time", "cell", "gene"))
        arrays["values"] = arrays["values"][:1].copy()
        arrays["missing_mask"] = arrays["missing_mask"][:1].copy()
        arrays["coordinate__time"] = np.asarray([0.0])
        binding = self.make_binding(
            path,
            arrays=arrays,
            observed_axes=("time", "cell", "gene"),
            time={"kind": "physical", "values_ref": "time", "unit": "hour", "origin": "start"},
            intended_claims=("unique_dynamics",),
            nonidentifiable_claims=("absolute_molecule_number",),
        )
        self.assert_error_code("E-CLAIM-001", binding, path)

        path = self.path("trajectory.npz")
        binding = self.make_binding(
            path,
            intended_claims=("individual_trajectory",),
            nonidentifiable_claims=("absolute_molecule_number",),
        )
        self.assert_error_code("E-TIME-002", binding, path)

    def test_claim_and_nonidentifiable_claim_cannot_overlap(self):
        path = self.path()
        binding = self.make_binding(
            path,
            intended_claims=("distribution_fit",),
            nonidentifiable_claims=("distribution_fit",),
        )
        self.assert_error_code("E-CLAIM-001", binding, path)

    def test_physical_time_coordinates_are_explicit_but_do_not_enable_fit(self):
        path = self.path()
        arrays = default_arrays(observed_axes=("time", "cell", "gene"))
        time = {"kind": "physical", "values_ref": "time", "unit": "hour", "origin": "synthetic_start"}
        binding = self.make_binding(
            path,
            arrays=arrays,
            observed_axes=("time", "cell", "gene"),
            time=time,
            intended_claims=("drift",),
            nonidentifiable_claims=("unique_drift",),
        )
        dataset = cw.load_count_data(binding, path)
        self.assertEqual(dataset.time["kind"], "physical")
        self.assertEqual(dataset.readiness.n_time_slices, 2)
        self.assertFalse(dataset.readiness.fit_ready)

    def test_physical_time_requires_unit_origin_and_coordinate(self):
        path = self.path()
        arrays = default_arrays(observed_axes=("time", "cell", "gene"))
        binding = self.make_binding(
            path,
            arrays=arrays,
            observed_axes=("time", "cell", "gene"),
            time={"kind": "physical", "values_ref": "time", "unit": None, "origin": "start"},
        )
        self.assert_error_code("E-SCHEMA-001", binding, path)

    def test_latent_coupling_requires_physical_decoder(self):
        path = self.path()
        binding = self.make_binding(path, latent=True)
        self.assert_error_code("E-LATENT-001", binding, path)

        path = self.path("decoded.npz")
        binding = self.make_binding(path, latent=True, physical_decoder_ref="synthetic-decoder-v1")
        self.assertEqual(cw.load_count_data(binding, path).observation_id, "obs")

    def test_design_manifest_declarations_are_required(self):
        path = self.path()
        binding = self.make_binding(path, design_changes={"sample_manifest_ref": ""})
        self.assert_error_code("E-SCHEMA-001", binding, path)

    def test_validation_returns_report_and_valid_case_is_empty(self):
        valid_path = self.path("valid.npz")
        valid_binding = self.make_binding(valid_path)
        self.assertTrue(cw.validate_count_data(valid_binding, valid_path).ok)
        self.assertEqual(cw.validate_count_data(valid_binding, valid_path).diagnostics, ())

        invalid_path = self.path("invalid.npz")
        arrays = default_arrays()
        arrays["values"] = arrays["values"].astype(float)
        invalid_binding = self.make_binding(invalid_path, arrays=arrays)
        report = cw.validate_count_data(invalid_binding, invalid_path)
        self.assertFalse(report.ok)
        self.assertEqual(report.errors[0].code, "E-OBS-001")

    def test_loading_does_not_modify_binding_model_problem_or_spec(self):
        path = self.path()
        binding = self.make_binding(path)
        model_digest = binding.problem.model.model_digest
        problem_digest = binding.problem_digest
        spec_digest = binding.observation_spec_digest
        dataset_ref = dict(binding.dataset_ref)
        cw.load_count_data(binding, path)
        self.assertEqual(binding.problem.model.model_digest, model_digest)
        self.assertEqual(binding.problem_digest, problem_digest)
        self.assertEqual(binding.observation_spec_digest, spec_digest)
        self.assertEqual(dict(binding.dataset_ref), dataset_ref)

    def test_loaded_dataset_plugs_into_conditional_log_prob(self):
        path = self.path()
        arrays = default_arrays()
        arrays["values"] = np.asarray([[0], [1], [2], [5]], dtype=np.int64)
        arrays["missing_mask"] = np.asarray([[False], [False], [True], [False]])
        arrays["missing_reason"] = np.asarray("synthetic QC exclusion")
        binding = self.make_binding(path, arrays=arrays)
        dataset = cw.load_count_data(binding, path)
        simulation = {
            "states": {"X": np.full((4, 1), 10, dtype=np.int64)},
            "axes": ("cell", "gene"),
            "units": {"X": "molecule"},
            "parameter_bindings": {"q": 0.25},
        }
        result = cw.log_prob(binding.kernel, dataset, simulation)
        self.assertEqual(result.n_valid, 3)
        self.assertEqual(result.observation_id, "obs")
        self.assertEqual(dataset.kernel_summary["kernel_digest"], cw.stable_digest(binding.kernel))

    def test_binding_type_is_checked(self):
        path = self.path()
        binding = self.make_binding(path)
        with self.assertRaises(cw.ContractError) as caught:
            cw.load_count_data(binding.observation_spec, path)
        self.assertEqual(caught.exception.report.errors[0].code, "E-SCHEMA-001")


if __name__ == "__main__":
    unittest.main()
