import math
import re
import unittest
from unittest.mock import patch

from cytoweave.backends import compile as compile_problem
from cytoweave.backends import simulate
from cytoweave.errors import ContractError, ValidationReport
from cytoweave.identity import (
    PROFILE,
    SUPPORTED_PROFILES,
    semantic_digest,
    semantic_form,
)
from cytoweave.rates import RateDAG, RateNode, mass_action
from cytoweave.specs import (
    ApproximationRecord,
    ConstraintSpec,
    EntitySpec,
    InterventionDirective,
    InterventionSpec,
    ModelSpec,
    ObservationKernel,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
    binding_value_in_declared_unit,
    stable_digest,
    validate_model,
    validate_problem,
)

_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Declaration builders (small but fully valid declarations)


def variable(name="X", **changes):
    values = dict(
        id=name,
        entity_id="cell",
        role="state",
        owner="core",
        axes=(),
        shape=(),
        unit="molecule",
        domain="nonnegative_integer",
        coordinates=None,
    )
    values.update(changes)
    return VariableSpec(**values)


def reaction(name="birth", reactants=None, products=None, **changes):
    values = dict(
        id=name,
        reactants={} if reactants is None else reactants,
        products={"X": 1} if products is None else products,
        rate_dag={"type": "registered", "operator": "constant", "version": "1"},
    )
    values.update(changes)
    return ReactionSpec(**values)


def parameter(name="k", unit="1/s", **changes):
    values = dict(id=name, unit=unit, domain="nonnegative", bounds=None)
    values.update(changes)
    return ParameterSpec(**values)


def kernel(obs_id="obs", state_refs=("X",)):
    return ObservationKernel(
        obs_id,
        tuple(state_refs),
        (),
        "count",
        "nonnegative_integer",
        {"operator": "identity", "version": "1"},
        {"family": "poisson"},
        {"design": "declared"},
    )


def intervention(intervention_id="int-a"):
    return InterventionSpec(
        spec_version="1.0.0",
        intervention_id=intervention_id,
        kind="perturbation",
        targets=(),
        mechanism={},
        exposure={},
        efficacy={},
        context={},
        combination={},
        intended_claims=(),
        nonidentifiable_claims=(),
    )


def constraint(constraint_id="c-a"):
    return ConstraintSpec(
        id=constraint_id,
        kind="positivity",
        scope=("X",),
        stage="COMPILE",
        requires=(),
        semantics="x>=0",
        tolerance=0,
        provenance="structural certificate",
        hardness="HARD",
    )


def approximation(
    approximation_id="approx-a",
    volume=None,
    units=None,
    source_level="ODE",
    target_level="CLE",
    **changes,
):
    """Build a record that stays valid under the cross-layer approximation gates.

    A volume scale changes state semantics, so it must declare its state mapping;
    ODE -> CLE both map to the continuous level and need no mapping on their own.
    """

    values = dict(
        id=approximation_id,
        source_model="synthetic",
        source_level=source_level,
        target_level=target_level,
        assumptions=("large_count",),
        dropped_terms=("higher_order_jump_moments",),
        validity_domain={"finite_time": True},
        tolerance={"weak": 0.05},
        scaling={"state": "x=X/Omega"} if volume is not None else None,
        volume=volume,
        units=units,
    )
    values.update(changes)
    return ApproximationRecord(**values)


def model(**changes):
    values = dict(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(variable(),),
        parameters=(parameter(),),
        channels=(reaction(),),
        state_order=("X",),
        channel_order=("birth",),
    )
    values.update(changes)
    return ModelSpec(**values)


def problem(m=None, **changes):
    values = dict(
        model=model() if m is None else m,
        parameter_bindings={"k": 1.0},
        initial=StateInitial({"X": 2}),
        time_span=(0.0, 2.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0, 2.0),
    )
    values.update(changes)
    return ProblemSpec(**values)


def rich_model():
    return model(
        entities=(EntitySpec("cell", "cell_type"), EntitySpec("gene", "gene")),
        variables=(variable(),),
        parameters=(parameter("k"), parameter("d")),
        channels=(
            reaction("birth"),
            reaction("death", reactants={"X": 1}, products={}),
        ),
        observations=(kernel("obs-a"), kernel("obs-b")),
        interventions=(intervention("int-a"), intervention("int-b")),
        constraints=(constraint("c-a"), constraint("c-b")),
        state_order=("X",),
        channel_order=("birth", "death"),
    )


def two_state_model(state_order=("X", "Y"), channel_order=("birth",)):
    return model(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(variable("X"), variable("Y")),
        parameters=(parameter("k"),),
        channels=(reaction("birth", products={"X": 1}),),
        state_order=state_order,
        channel_order=channel_order,
    )


def two_state_problem(**changes):
    values = dict(
        model=two_state_model(),
        parameter_bindings={"k": 1.0},
        initial=StateInitial({"X": 2, "Y": 3}),
        time_span=(0.0, 2.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0, 2.0),
    )
    values.update(changes)
    return ProblemSpec(**values)


def set_event(target, value, time=1.0, order=0, unit=None):
    directive = InterventionDirective(
        stage="event",
        spec_ref="intervention-record",
        resolved_targets=(("variable", target),),
        operator="set",
        value=value,
        unit=unit,
        time=time,
        order=order,
    )
    return ScheduledEvent(directive)


def scaled_record(approximation_id, volume=10.0, units=None):
    """A compilable count->concentration approximation record."""

    values = {
        "units": {"X": "molecule/L"} if units is None else units,
    }
    return approximation(approximation_id, volume=volume, **values)


def compilable_problem(approximations=(), **changes):
    """A birth-death problem that compiles on the continuous backends.

    ``test_identity.problem`` keeps a registered-operator rate descriptor for
    identity-only tests; this builder uses explicit mass-action DAGs so the
    compiled output projection can be compared as well.
    """

    compilable_model = model(
        parameters=(parameter("k"), parameter("gamma")),
        channels=(
            reaction("birth", rate_dag=mass_action("birth_rate", {}, "k")),
            reaction(
                "death", reactants={"X": 1}, products={},
                rate_dag=mass_action("death_rate", {"X": 1}, "gamma"),
            ),
        ),
        state_order=("X",),
        channel_order=("birth", "death"),
    )
    values = dict(
        model=compilable_model,
        parameter_bindings={"k": 2.0, "gamma": 0.5},
        initial=StateInitial({"X": 2}),
        time_span=(0.0, 1.0),
        boundary={},
        inputs={},
        context={},
        scheduled_events=(),
        approximations=approximations,
        output_grid=(0.0, 0.1, 1.0),
    )
    values.update(changes)
    return ProblemSpec(**values)


def error_codes(error):
    return {item.code for item in error.report.errors}


# ---------------------------------------------------------------------------
# Unit projection and parameter binding identity


class SemanticBindingTests(unittest.TestCase):
    def test_equivalent_bindings_share_semantic_not_raw_digest(self):
        # 60 1/min, 1 s^-1 and 1 1/s are the same physical value for a parameter
        # declared in 1/s; the declared unit must be the projection anchor.
        minutes = problem(parameter_bindings={"k": {"value": 60.0, "unit": "1/min"}})
        inverse_seconds = problem(parameter_bindings={"k": {"value": 1.0, "unit": "s^-1"}})
        per_second = problem(parameter_bindings={"k": {"value": 1.0, "unit": "1/s"}})
        plain = problem(parameter_bindings={"k": 1.0})
        for candidate in (minutes, inverse_seconds, per_second, plain):
            self.assertTrue(validate_problem(candidate).ok)
        semantic = semantic_digest(minutes)
        self.assertEqual(semantic, semantic_digest(inverse_seconds))
        self.assertEqual(semantic, semantic_digest(per_second))
        self.assertEqual(semantic, semantic_digest(plain))
        self.assertEqual(minutes.model_digest, inverse_seconds.model_digest)
        raw = {candidate.problem_digest for candidate in (minutes, inverse_seconds, per_second, plain)}
        self.assertEqual(len(raw), 4)

    def test_unit_spelling_aliases_in_declared_fields_collapse(self):
        alias_a = model(parameters=(parameter("k", unit="1/s"),))
        alias_b = model(parameters=(parameter("k", unit="s^-1"),))
        count_a = model(variables=(variable(unit="molecule"),))
        count_b = model(variables=(variable(unit="count"),))
        for candidate in (alias_a, alias_b, count_a, count_b):
            self.assertTrue(validate_model(candidate).ok)
        self.assertEqual(semantic_digest(alias_a), semantic_digest(alias_b))
        self.assertNotEqual(alias_a.model_digest, alias_b.model_digest)
        self.assertEqual(semantic_digest(count_a), semantic_digest(count_b))
        self.assertNotEqual(count_a.model_digest, count_b.model_digest)

    def test_approximation_unit_map_is_projected(self):
        unit_a = approximation("same", volume=10.0, units={"X": "molecule"})
        unit_b = approximation("same", volume=10.0, units={"X": "count"})
        first = problem(approximations=(unit_a,))
        second = problem(approximations=(unit_b,))
        self.assertTrue(validate_problem(first).ok)
        self.assertTrue(validate_problem(second).ok)
        self.assertEqual(semantic_digest(first), semantic_digest(second))
        self.assertNotEqual(first.problem_digest, second.problem_digest)

    def test_declared_unit_change_with_unchanged_binding_stays_distinct(self):
        # 1/s and 1/min are compatible, but a declaration that only changes the
        # declared unit keeps a different physical value.  The projection must
        # not collapse it by re-reading the raw number.
        per_second = problem(model(parameters=(parameter("k", unit="1/s"),)))
        per_minute = problem(model(parameters=(parameter("k", unit="1/min"),)))
        self.assertTrue(validate_problem(per_second).ok)
        self.assertTrue(validate_problem(per_minute).ok)
        self.assertNotEqual(semantic_digest(per_second), semantic_digest(per_minute))

    def test_different_scale_or_parameter_value_changes_identity(self):
        baseline = problem()
        larger_value = problem(parameter_bindings={"k": 2.0})
        scaled_binding = problem(parameter_bindings={"k": {"value": 60.0, "unit": "1/min"}})
        self.assertNotEqual(semantic_digest(baseline), semantic_digest(larger_value))
        self.assertEqual(semantic_digest(baseline), semantic_digest(scaled_binding))
        volume_a = problem(approximations=(approximation("same", volume=10.0),))
        volume_b = problem(approximations=(approximation("same", volume=20.0),))
        self.assertTrue(validate_problem(volume_a).ok)
        self.assertTrue(validate_problem(volume_b).ok)
        self.assertNotEqual(semantic_digest(volume_a), semantic_digest(volume_b))

    def test_numeric_leaves_normalize_int_float_and_negative_zero(self):
        integer_initial = problem(initial=StateInitial({"X": 2}))
        float_initial = problem(initial=StateInitial({"X": 2.0}))
        self.assertTrue(validate_problem(integer_initial).ok)
        self.assertTrue(validate_problem(float_initial).ok)
        self.assertEqual(semantic_digest(integer_initial), semantic_digest(float_initial))
        self.assertNotEqual(integer_initial.problem_digest, float_initial.problem_digest)

        positive_zero = problem(output_grid=(0.0, 1.0, 2.0))
        negative_zero = problem(output_grid=(-0.0, 1.0, 2.0))
        self.assertTrue(validate_problem(negative_zero).ok)
        self.assertEqual(semantic_digest(positive_zero), semantic_digest(negative_zero))
        self.assertNotEqual(positive_zero.problem_digest, negative_zero.problem_digest)

        # Numeric normalisation never crosses the string/number boundary.
        string_metadata = model(entities=(EntitySpec("cell", "cell_type", metadata={"v": "1"}),))
        number_metadata = model(entities=(EntitySpec("cell", "cell_type", metadata={"v": 1}),))
        self.assertNotEqual(semantic_digest(string_metadata), semantic_digest(number_metadata))

    def test_metadata_and_provenance_are_included_not_dropped(self):
        first = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": ["declared"]}),),
            provenance=({"version": 1},),
        )
        second = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": ["inferred"]}),),
            provenance=({"version": 1},),
        )
        self.assertTrue(validate_model(first).ok)
        self.assertTrue(validate_model(second).ok)
        self.assertNotEqual(first.model_digest, second.model_digest)
        self.assertNotEqual(semantic_digest(first), semantic_digest(second))

        # Mapping key order is not semantic, but metadata array order is.
        reordered_keys = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"b": 2, "a": 1}),),
            provenance=({"version": 1},),
        )
        same_keys = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"a": 1, "b": 2}),),
            provenance=({"version": 1},),
        )
        self.assertEqual(semantic_digest(reordered_keys), semantic_digest(same_keys))
        reordered_array = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": ["a", "b"]}),),
            provenance=({"version": 1},),
        )
        swapped_array = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": ["b", "a"]}),),
            provenance=({"version": 1},),
        )
        self.assertNotEqual(semantic_digest(reordered_array), semantic_digest(swapped_array))

    def test_nonfinite_and_unsafe_numbers_are_rejected(self):
        nan_metadata = model(entities=(EntitySpec("cell", "cell_type", metadata={"bad": math.nan}),))
        self.assertTrue(validate_model(nan_metadata).ok)  # metadata is outside validation
        with self.assertRaises(ContractError) as context:
            semantic_digest(nan_metadata)
        self.assertIn("E-SERIAL-001", error_codes(context.exception))

        huge_metadata = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"big": 2**53}),)
        )
        with self.assertRaises(ContractError) as context:
            semantic_digest(huge_metadata)
        self.assertIn("E-SERIAL-001", error_codes(context.exception))


# ---------------------------------------------------------------------------
# Frozen semantic-v1 boundaries (documented, not defects to "fix" inside v1)


class FrozenV1BoundaryTests(unittest.TestCase):
    """Pin the confirmed boundaries of the semantic-v1 projection.

    These tests intentionally assert an *asymmetry*: the digest is a projection,
    not a proof of execution equivalence.  A future v2 projection may change
    them, but v1 must stay byte-stable for the inputs recorded here.
    """

    def test_event_60_seconds_vs_one_minute_distinct_v1(self):
        # A variable declared in seconds; the runtime converts an event quantity
        # to the target's declared unit before writing it
        # (``backends._apply_events`` -> ``binding_value_in_declared_unit``), so
        # ``60 s`` and ``1 min`` execute identically.  semantic-v1 does not
        # normalise event directives, so their digests stay distinct.  This is
        # the frozen v1 boundary; do not "fix" it here.
        declared_model = model(
            variables=(variable("X", unit="s", domain="nonnegative_real"),),
        )
        seconds = problem(declared_model, scheduled_events=(set_event("X", 60, unit="s"),))
        minutes = problem(declared_model, scheduled_events=(set_event("X", 1, unit="min"),))
        for candidate in (seconds, minutes):
            self.assertTrue(validate_problem(candidate).ok)

        target = declared_model.variables[0]
        seconds_value = binding_value_in_declared_unit(target, {"value": 60, "unit": "s"})
        minutes_value = binding_value_in_declared_unit(target, {"value": 1, "unit": "min"})
        self.assertEqual(seconds_value, 60.0)
        self.assertEqual(seconds_value, minutes_value)

        self.assertNotEqual(semantic_digest(seconds), semantic_digest(minutes))
        self.assertNotEqual(seconds.problem_digest, minutes.problem_digest)

    def test_rate_node_unit_spelling_preserved(self):
        # ``RateNode.unit`` is opaque annotation data for semantic identity, so
        # same-unit spelling aliases do not collapse there.
        per_second = model(channels=(reaction(rate_dag=RateDAG(
            (RateNode(id="rate", op="constant", params={"value": 1.0}, unit="1/s"),),
            "rate",
        )),))
        inverse_second = model(channels=(reaction(rate_dag=RateDAG(
            (RateNode(id="rate", op="constant", params={"value": 1.0}, unit="s^-1"),),
            "rate",
        )),))
        for candidate in (per_second, inverse_second):
            self.assertTrue(validate_model(candidate).ok)
        self.assertNotEqual(semantic_digest(per_second), semantic_digest(inverse_second))

        # Unit-like RateDAG metadata is preserved verbatim too.
        annotated = model(channels=(reaction(rate_dag=RateDAG(
            (RateNode(id="rate", op="constant", params={"value": 1.0},
                      metadata={"unit": "1/s"}),),
            "rate",
        )),))
        annotated_alias = model(channels=(reaction(rate_dag=RateDAG(
            (RateNode(id="rate", op="constant", params={"value": 1.0},
                      metadata={"unit": "s^-1"}),),
            "rate",
        )),))
        self.assertTrue(validate_model(annotated).ok)
        self.assertNotEqual(semantic_digest(annotated), semantic_digest(annotated_alias))

        # Contrast: the same spelling difference on a declared ParameterSpec
        # unit is a real unit expression and collapses to one projection.
        declared_alias_a = model(parameters=(parameter("k", unit="1/s"),))
        declared_alias_b = model(parameters=(parameter("k", unit="s^-1"),))
        self.assertTrue(validate_model(declared_alias_a).ok)
        self.assertTrue(validate_model(declared_alias_b).ok)
        self.assertEqual(
            semantic_digest(declared_alias_a), semantic_digest(declared_alias_b)
        )
        self.assertNotEqual(declared_alias_a.model_digest, declared_alias_b.model_digest)

    def test_metadata_change_not_erased(self):
        baseline = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": "declared"}),),
            provenance=({"pipeline": "manual"},),
        )
        changed_metadata = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": "inferred"}),),
            provenance=({"pipeline": "manual"},),
        )
        changed_provenance = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"source": "declared"}),),
            provenance=({"pipeline": "generated"},),
        )
        for candidate in (baseline, changed_metadata, changed_provenance):
            self.assertTrue(validate_model(candidate).ok)
        self.assertNotEqual(semantic_digest(baseline), semantic_digest(changed_metadata))
        self.assertNotEqual(semantic_digest(baseline), semantic_digest(changed_provenance))

        # Unit-like strings in metadata are data, not unit expressions: the
        # projection must not canonicalise them.
        spelled_a = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"unit": "1/s"}),)
        )
        spelled_b = model(
            entities=(EntitySpec("cell", "cell_type", metadata={"unit": "s^-1"}),)
        )
        self.assertEqual(spelled_a.provenance, spelled_b.provenance)
        self.assertNotEqual(semantic_digest(spelled_a), semantic_digest(spelled_b))

    def test_declared_scale_distinct_with_same_numeric_binding(self):
        # The same raw numeric binding under two declared scales is two different
        # physical declarations; the declared unit is part of the projection.
        per_second = problem(model(parameters=(parameter("k", unit="1/s"),)))
        per_minute = problem(model(parameters=(parameter("k", unit="1/min"),)))
        for candidate in (per_second, per_minute):
            self.assertTrue(validate_problem(candidate).ok)
        self.assertEqual(
            per_second.parameter_bindings["k"], per_minute.parameter_bindings["k"]
        )
        self.assertNotEqual(semantic_digest(per_second), semantic_digest(per_minute))


# ---------------------------------------------------------------------------
# Collection sorting versus semantic declaration order


class SemanticOrderTests(unittest.TestCase):
    def test_field_local_set_permutation_is_invariant(self):
        base = rich_model()
        self.assertTrue(validate_model(base).ok)
        base_digest = semantic_digest(base)
        for name in (
            "entities",
            "parameters",
            "channels",
            "observations",
            "interventions",
            "constraints",
        ):
            with self.subTest(collection=name):
                permuted = base.updated(**{name: tuple(reversed(getattr(base, name)))})
                self.assertTrue(validate_model(permuted).ok)
                self.assertEqual(base_digest, semantic_digest(permuted))
                # The raw, spelling-sensitive digest keeps declaration order.
                self.assertNotEqual(base.model_digest, permuted.model_digest)

    def test_approximation_permutation_is_invariant(self):
        first = problem(approximations=(approximation("a-one"), approximation("a-two")))
        second = problem(approximations=(approximation("a-two"), approximation("a-one")))
        self.assertTrue(validate_problem(first).ok)
        self.assertTrue(validate_problem(second).ok)
        self.assertEqual(semantic_digest(first), semantic_digest(second))
        self.assertNotEqual(first.problem_digest, second.problem_digest)

    def test_multi_record_ordering_keeps_compiled_output_labels(self):
        # Two records with the same volume and state/output mapping declared in
        # a different order: semantic identity sorts them by ID, while the
        # backend consumes declaration order.  Only the derived label tuple is
        # canonicalised, so the full projection must be equal even though the
        # declaration tuple keeps the caller's order.
        first = compilable_problem(approximations=(
            scaled_record("order-a"), scaled_record("order-b"),
        ))
        second = compilable_problem(approximations=(
            scaled_record("order-b"), scaled_record("order-a"),
        ))
        for candidate in (first, second):
            self.assertTrue(validate_problem(candidate).ok)
        self.assertEqual(semantic_digest(first), semantic_digest(second))
        self.assertNotEqual(first.problem_digest, second.problem_digest)

        first_compiled = compile_problem(first, "CLE", {"dt": 0.1})
        second_compiled = compile_problem(second, "CLE", {"dt": 0.1})
        self.assertEqual(
            len(first_compiled.output_semantics), len(second_compiled.output_semantics)
        )
        self.assertEqual(
            first_compiled.output_semantics, second_compiled.output_semantics
        )
        self.assertEqual(
            first_compiled.output_semantics[0].approximation_ids,
            ("order-a", "order-b"),
        )
        self.assertEqual(
            [record.id for record in first_compiled.approximations],
            ["order-a", "order-b"],
        )
        self.assertEqual(
            [record.id for record in second_compiled.approximations],
            ["order-b", "order-a"],
        )

        first_result = simulate(first_compiled, rng=0)
        second_result = simulate(second_compiled, rng=0)
        self.assertEqual(first_result.units, second_result.units)
        self.assertEqual(first_result.validity_domain, second_result.validity_domain)
        self.assertEqual(
            first_result.output_semantics, second_result.output_semantics
        )

    def test_permuted_scaled_records_share_derived_warning_payload(self):
        # NX-4: the W-MAP-001 ``actual`` payload exposes the same derived label
        # tuple, so permuting declarations changes neither the label nor the
        # warning that reports it.
        def undetermined(record_id):
            return approximation(record_id, volume=10.0)

        first = compilable_problem(approximations=(
            undetermined("order-a"), undetermined("order-b"),
        ))
        second = compilable_problem(approximations=(
            undetermined("order-b"), undetermined("order-a"),
        ))
        for candidate in (first, second):
            self.assertTrue(validate_problem(candidate).ok)
        self.assertEqual(semantic_digest(first), semantic_digest(second))
        self.assertNotEqual(first.problem_digest, second.problem_digest)

        first_compiled = compile_problem(first, "CLE", {"dt": 0.1})
        second_compiled = compile_problem(second, "CLE", {"dt": 0.1})
        self.assertEqual(
            first_compiled.output_semantics, second_compiled.output_semantics
        )

        def wmap_diagnostics(compiled):
            result = simulate(compiled, rng=0)
            return [
                item for item in result.diagnostics if item.code == "W-MAP-001"
            ]

        first_warnings = wmap_diagnostics(first_compiled)
        second_warnings = wmap_diagnostics(second_compiled)
        self.assertTrue(first_warnings)
        self.assertEqual(
            [item.actual for item in first_warnings],
            [item.actual for item in second_warnings],
        )
        self.assertEqual(
            first_warnings[0].actual["approximation_ids"],
            ("order-a", "order-b"),
        )

    def test_axis_and_channel_order_remain_significant(self):
        forward = two_state_model(state_order=("X", "Y"))
        reversed_axes = two_state_model(state_order=("Y", "X"))
        self.assertTrue(validate_model(forward).ok)
        self.assertTrue(validate_model(reversed_axes).ok)
        self.assertNotEqual(semantic_digest(forward), semantic_digest(reversed_axes))

        two_channels = (
            reaction("birth"),
            reaction("death", reactants={"X": 1}, products={}),
        )
        natural = model(channels=two_channels, channel_order=("birth", "death"))
        reversed_channels = model(channels=two_channels, channel_order=("death", "birth"))
        self.assertTrue(validate_model(natural).ok)
        self.assertTrue(validate_model(reversed_channels).ok)
        self.assertNotEqual(semantic_digest(natural), semantic_digest(reversed_channels))

    def test_event_order_remains_significant(self):
        # Same writes at the same instant, applied in a different total order.
        x_then_y = two_state_problem(
            scheduled_events=(set_event("X", 1, order=0), set_event("Y", 2, order=1))
        )
        y_then_x = two_state_problem(
            scheduled_events=(set_event("Y", 2, order=0), set_event("X", 1, order=1))
        )
        self.assertTrue(validate_problem(x_then_y).ok)
        self.assertTrue(validate_problem(y_then_x).ok)
        self.assertNotEqual(semantic_digest(x_then_y), semantic_digest(y_then_x))

    def test_different_valid_grids_differ_and_invalid_permutation_is_rejected(self):
        coarse = problem(output_grid=(0.0, 1.0, 2.0))
        fine = problem(output_grid=(0.0, 0.5, 2.0))
        self.assertTrue(validate_problem(coarse).ok)
        self.assertTrue(validate_problem(fine).ok)
        self.assertNotEqual(semantic_digest(coarse), semantic_digest(fine))

        # An out-of-order grid is rejected rather than mapped to another legal
        # identity (the projection never repairs a declaration).
        shuffled = problem(output_grid=(0.0, 2.0, 1.0))
        self.assertFalse(validate_problem(shuffled).ok)
        with self.assertRaises(ContractError) as context:
            semantic_digest(shuffled)
        self.assertIn("E-TIME-001", error_codes(context.exception))

    def test_unlisted_collections_keep_declared_order(self):
        # Variables/blocks are not INV-51 set fields, so their declared order is
        # preserved instead of silently normalised.
        forward = two_state_model()
        reordered = forward.updated(variables=(variable("Y"), variable("X")))
        self.assertTrue(validate_model(reordered).ok)
        self.assertEqual(forward.state_order, reordered.state_order)
        self.assertNotEqual(semantic_digest(forward), semantic_digest(reordered))


# ---------------------------------------------------------------------------
# Validation, profile and digest contract


class SemanticContractTests(unittest.TestCase):
    def test_digest_is_lowercase_sha256_and_matches_the_public_form(self):
        candidate = problem()
        digest = semantic_digest(candidate)
        self.assertRegex(digest, _HEX_SHA256)
        self.assertEqual(digest, semantic_digest(candidate))
        form = semantic_form(candidate)
        self.assertEqual(digest, stable_digest(form))
        self.assertEqual(form["profile"], PROFILE)
        self.assertEqual(form["kind"], "ProblemSpec")
        self.assertEqual(semantic_form(candidate.model)["kind"], "ModelSpec")

    def test_profile_participates_in_the_hashed_structure(self):
        candidate = problem()
        form = semantic_form(candidate)
        self.assertIn("profile", form)
        altered = dict(form, profile="semantic-v0")
        self.assertNotEqual(stable_digest(altered), semantic_digest(candidate))
        with self.assertRaises(ContractError) as context:
            semantic_digest(candidate, profile="semantic-v2")
        self.assertIn("E-SCHEMA-001", error_codes(context.exception))

    def test_supported_profiles_are_declared(self):
        self.assertIn(PROFILE, SUPPORTED_PROFILES)
        self.assertEqual(PROFILE, "semantic-v1")

    def test_invalid_specs_raise_contract_error_with_report(self):
        bad_model = model(channel_order=())
        self.assertFalse(validate_model(bad_model).ok)
        with self.assertRaises(ContractError) as context:
            semantic_digest(bad_model)
        report = context.exception.report
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})

        bad_problem = problem(parameter_bindings={})
        self.assertFalse(validate_problem(bad_problem).ok)
        with self.assertRaises(ContractError) as context:
            semantic_digest(bad_problem)
        self.assertFalse(context.exception.report.ok)

    def test_unsupported_types_are_rejected(self):
        for value in ({"not": "a spec"}, None, 3, object()):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(ContractError) as context:
                    semantic_digest(value)
                self.assertIn("E-SCHEMA-001", error_codes(context.exception))

    def test_duplicate_approximation_ids_are_rejected(self):
        duplicate = problem(
            approximations=(approximation("same-id"), approximation("same-id"))
        )
        # End-to-end: the declaration is rejected before any semantic identity is
        # produced (validation now reports duplicate approximation IDs itself).
        with self.assertRaises(ContractError) as context:
            semantic_digest(duplicate)
        self.assertFalse(context.exception.report.ok)

        # Projection-level guard required by the task contract: if validation
        # ever stops reporting duplicate approximation IDs, the projection must
        # reject (E-SCHEMA-001) rather than sorting an ambiguous collection.
        with patch("cytoweave.identity.validate_problem", return_value=ValidationReport(())):
            with self.assertRaises(ContractError) as context:
                semantic_digest(duplicate)
        self.assertEqual(error_codes(context.exception), {"E-SCHEMA-001"})
        paths = {item.path for item in context.exception.report.errors}
        self.assertIn("/approximations", paths)

    def test_raw_digests_are_not_modified_or_consulted(self):
        candidate = problem()
        raw_model = candidate.model_digest
        raw_problem = candidate.problem_digest
        first = semantic_digest(candidate)
        second = semantic_digest(candidate)
        self.assertEqual(first, second)
        self.assertEqual(candidate.model_digest, raw_model)
        self.assertEqual(candidate.problem_digest, raw_problem)


if __name__ == "__main__":
    unittest.main()
