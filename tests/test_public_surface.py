"""Frozen snapshot of the promised ``cytoweave`` public surface (RF-1).

This test is a refactoring guard: it records the *approved* root exports and
the signatures of the core entry points so later internal refactors cannot
silently rename, drop or re-signature them.  It is intentionally curated by
module family instead of snapshotting ``cw.__all__`` wholesale, because the
root ``__all__`` is auto-generated from package globals and also exposes
submodule attributes that are not a public promise.

Extra exports are allowed: the snapshot is a lower bound (``subset``
semantics), not an exact set.  If a refactor needs to remove or re-signature
one of the frozen names, that is a deliberate API decision and this test must
be updated together with it.
"""

from __future__ import annotations

import inspect
import unittest

import cytoweave as cw


# Curated public names, grouped by the module family that owns them.  Stage and
# example helpers are deliberately excluded: they are not part of the core
# contract frozen here.  Keep names in the explicit order they are reviewed.
PUBLIC_SURFACE: dict[str, tuple[str, ...]] = {
    "specs": (
        "ApproximationPolicy",
        "ApproximationRecord",
        "BackendCapability",
        "Capability",
        "ConstraintSpec",
        "ConstraintStage",
        "DAEInitial",
        "DensityInitial",
        "DirectiveStage",
        "EntitySpec",
        "FieldInitial",
        "FrozenSpec",
        "Hardness",
        "HistoryInitial",
        "InterventionDirective",
        "InterventionSpec",
        "JointInitial",
        "ModelBlock",
        "ModelSpec",
        "ObservationKernel",
        "ObservationSpec",
        "ParameterSpec",
        "ProblemSpec",
        "ReactionSpec",
        "RegulationSpec",
        "ScheduledEvent",
        "StateInitial",
        "UnknownTermSpec",
        "VariableSpec",
        "canonical_json",
        "stable_digest",
        "validate_model",
        "validate_problem",
    ),
    "rates": (
        "RateDAG",
        "RateNode",
        "add",
        "constant",
        "context",
        "div",
        "evaluate_rate",
        "exp",
        "hill_activate",
        "hill_activate_node",
        "hill_repress",
        "hill_repress_node",
        "input",
        "log",
        "mass_action",
        "mass_action_node",
        "michaelis_menten",
        "michaelis_menten_node",
        "mul",
        "neg",
        "parameter",
        "pow",
        "scale",
        "scale_rate_law",
        "state",
        "sub",
    ),
    "reaction": (
        "box_muller",
        "brownian_increment",
        "check_linear_conserved_directions",
        "cme_boundary_outflow",
        "cme_residual",
        "cme_test_function_pairing",
        "diffusion_generator_apply",
        "flow_generator_apply",
        "jump_generator_apply",
        "mass_action_channels",
        "propensities",
        "propensity_jacobian",
        "propensity_parameter_jacobian",
        "reaction_diffusion",
        "reaction_drift",
        "reaction_drift_jacobian",
        "reaction_noise_matrix",
        "state_change_matrix",
        "stratonovich_to_ito",
    ),
    "backends": (
        "UNDETERMINED_UNIT",
        "CompiledProblem",
        "EnsembleResult",
        "IncompleteResult",
        "SensitivityResult",
        "SimulationResult",
        "StateOutputSemantics",
        "backend_capability",
        "cle_capability",
        "compile",
        "compile_problem",
        "dde_capability",
        "diffusion",
        "drift",
        "drift_jacobian",
        "noise_matrix",
        "ode_capability",
        "simulate",
        "ssa_capability",
        "validate_compilation",
    ),
    "lifecycle": (
        "add_constraint",
        "bind_problem",
        "compose",
    ),
    "constraints": (
        "ConstraintReport",
        "ConstraintResidual",
        "ObjectiveReport",
        "boundary_flux",
        "cme_residual_constraint",
        "evaluate_constraints",
        "fpe_number_density_residual",
        "fpe_probability_residual",
        "linear_conservation",
        "moment_statistics",
        "objective",
        "ode_residual",
        "positivity",
        "probability_normalization",
        "steady_flux_balance",
    ),
    "observation": (
        "DataBinding",
        "IntensitySample",
        "LogProb",
        "ObservationSample",
        "attach_observation_data",
        "bind_observation",
        "binomial_thinning_kernel",
        "log_prob",
        "lognormal_intensity_kernel",
        "negative_binomial_count_kernel",
        "observe",
        "observe_intensity",
        "poisson_count_kernel",
    ),
    "inference": (
        "FitResult",
        "PosteriorPredictiveReport",
        "PredictiveCheck",
        "fit",
        "posterior_predictive_check",
    ),
    "data": (
        "CountDataset",
        "DataReadinessReport",
        "INTENSITY_SEMANTICS",
        "IntensityDataset",
        "load_count_data",
        "load_intensity_data",
        "validate_count_data",
        "validate_intensity_data",
    ),
    "serialization": (
        "DECLARATION_KINDS",
        "SAFE_INTEGER_LIMIT",
        "SCHEMA_VERSION",
        "SUPPORTED_KINDS",
        "decode_declaration",
        "decode_envelope",
        "decode_rate_dag_payload",
        "decode_rate_dag_text",
        "encode_declaration",
        "encode_envelope",
    ),
    "identity": (
        "PROFILE",
        "SUPPORTED_PROFILES",
        "semantic_digest",
        "semantic_form",
    ),
    "claims": (
        "CLAIM_REPORT_VERSION",
        "CLAIM_STATUSES",
        "DEFAULT_CLAIM_POLICY",
        "EVIDENCE_NAMES",
        "EVIDENCE_VOCABULARY",
        "EVIDENCE_VOCABULARY_VERSION",
        "STATUS_ALLOW",
        "STATUS_LIMIT",
        "STATUS_NOT_TESTABLE",
        "ClaimDecision",
        "ClaimGateReport",
        "ClaimPolicy",
        "ClaimRequest",
        "evidence_from_count_binding",
        "evidence_from_intensity_binding",
        "validate_claims",
    ),
    "cache": ("CompileCache",),
    "lifecycle_state": (
        "TRANSITIONS",
        "Action",
        "LifecycleState",
        "describe",
        "ensure_transition",
        "reachable_states",
        "transition_table",
    ),
}

# Core result/report records that cross module families and must stay
# importable from the package root even though they are produced elsewhere.
RESULT_REPORT_TYPES: tuple[str, ...] = (
    "Diagnostic",
    "ValidationReport",
    "DAEResult",
    "RDResult",
    "EquilibriumSet",
    "StabilityReport",
    "CrossScalePoint",
    "ConsistencyReport",
    "OmicsEvaluation",
    "IntensityOmicsEvaluation",
    "JointOmicsEvaluation",
)


# Signatures of the documented core entry points, pinned as exact
# ``inspect.signature`` strings (annotations are stringified by the modules'
# ``from __future__ import annotations``, so the reprs below are stable).
SIGNATURE_SNAPSHOT: dict[str, str] = {
    "compile": "(problem: 'ProblemSpec', backend: 'Any', solver: 'Any' = None, precision: 'str' = 'float64') -> 'CompiledProblem'",
    "simulate": "(compiled: 'CompiledProblem', rng: 'Any' = None, ensemble_size: 'int | None' = None, sensitivities: 'bool | Sequence[str]' = False) -> 'SimulationResult | SensitivityResult | EnsembleResult | IncompleteResult'",
    "bind_problem": "(model: 'ModelSpec', parameter_bindings: 'Mapping[str, Any]', initial: 'InitialCondition', time_span: 'tuple[float, float]', boundary: 'Any', inputs: 'Any', context: 'Any', scheduled_events: 'Sequence[Any]', approximations: 'Sequence[Any]', output_grid: 'Sequence[float]') -> 'ProblemSpec'",
    "compose": "(blocks: 'Sequence[ModelSpec]', port_bindings: 'Sequence[Any]' = (), renames: 'Mapping[Any, Any] | None' = None, on_conflict: 'str' = 'error') -> 'ModelSpec'",
    "fit": "(problem: 'ProblemSpec', data: 'Mapping[str, Any]', parameters: 'Sequence[str]', inference_spec: 'Mapping[str, Any]') -> 'FitResult'",
    "log_prob": "(kernel: 'ObservationKernel', observed_data: 'Any', simulation: 'Any') -> 'LogProb'",
    "evaluate_constraints": "(compiled: 'Any', result: 'Any', data: 'Any' = None) -> 'ConstraintReport'",
    "objective": "(constraint_report: 'ConstraintReport', likelihood: 'Any' = None, regularizers: 'Any' = None) -> 'ObjectiveReport'",
    "validate_claims": "(requests: 'Iterable[ClaimRequest]', evidence: 'Mapping[str, bool]', policy: 'ClaimPolicy | Mapping[str, Any] | None' = None) -> 'ClaimGateReport'",
    "encode_declaration": "(value: 'ModelSpec | ProblemSpec') -> 'str'",
    "decode_declaration": "(text: 'str') -> 'ModelSpec | ProblemSpec'",
    "semantic_digest": "(spec: 'ModelSpec | ProblemSpec', profile: 'str' = 'semantic-v1') -> 'str'",
    "ensure_transition": "(state: 'LifecycleState', action: 'Action') -> 'LifecycleState'",
    "bind_observation": "(model: 'ModelSpec', kernel_or_observation_spec: 'ObservationKernel | ObservationSpec | Mapping[str, Any]') -> 'ModelSpec'",
}


def all_snapshot_names() -> tuple[str, ...]:
    """Return every frozen name, preserving the reviewed group order."""
    names: list[str] = []
    for family in PUBLIC_SURFACE.values():
        names.extend(family)
    names.extend(RESULT_REPORT_TYPES)
    return tuple(names)


class PublicSurfaceSnapshotTests(unittest.TestCase):
    """The curated core surface must stay importable from ``cytoweave``."""

    def test_snapshot_has_no_duplicate_names(self):
        names = all_snapshot_names()
        self.assertEqual(len(names), len(set(names)), "snapshot contains duplicate names")

    def test_snapshot_names_are_present_on_package(self):
        missing = [name for name in all_snapshot_names() if not hasattr(cw, name)]
        self.assertEqual(missing, [], f"public surface names missing from cytoweave: {missing}")

    def test_snapshot_names_are_exported_in_all(self):
        exported = set(cw.__all__)
        missing = [name for name in all_snapshot_names() if name not in exported]
        self.assertEqual(
            missing,
            [],
            f"public surface names no longer exported in cw.__all__: {missing}",
        )

    def test_snapshot_names_are_not_module_attributes(self):
        # The root __all__ also contains submodule attributes bound by imports;
        # those are implementation details, never part of the frozen surface.
        modules = [
            name
            for name in all_snapshot_names()
            if inspect.ismodule(getattr(cw, name, None))
        ]
        self.assertEqual(modules, [], f"module attributes must not be frozen: {modules}")


class CoreSignatureTests(unittest.TestCase):
    """Core entry points may not change signature without an API decision."""

    def test_frozen_signatures_match(self):
        for name, expected in SIGNATURE_SNAPSHOT.items():
            with self.subTest(name=name):
                target = getattr(cw, name)
                self.assertTrue(callable(target), f"cw.{name} is not callable")
                self.assertEqual(str(inspect.signature(target)), expected)

    def test_signature_snapshot_targets_exist(self):
        missing = [name for name in SIGNATURE_SNAPSHOT if not hasattr(cw, name)]
        self.assertEqual(missing, [], f"signature entries missing from cytoweave: {missing}")


class VersionTests(unittest.TestCase):
    """Version stays a string."""

    def test_version_is_a_string(self):
        self.assertIsInstance(cw.__version__, str)
        self.assertTrue(cw.__version__.strip(), "cw.__version__ must not be empty")


if __name__ == "__main__":
    unittest.main()
