import unittest
from dataclasses import FrozenInstanceError

from cytoweave.errors import ContractError, FrozenMap
from cytoweave.specs import (
    ApproximationRecord,
    BackendCapability,
    Capability,
    ConstraintSpec,
    DAEInitial,
    DensityInitial,
    EntitySpec,
    FieldInitial,
    Hardness,
    HistoryInitial,
    InterventionDirective,
    JointInitial,
    ModelBlock,
    ModelSpec,
    ObservationKernel,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    RegulationSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
    canonical_json,
    stable_digest,
    validate_model,
    validate_problem,
)
from cytoweave.units import Unit, UnitParseError, compatible, parse_unit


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


def reaction(name="birth", **changes):
    values = dict(
        id=name,
        reactants={},
        products={"X": 1},
        rate_dag={"type": "registered", "operator": "constant", "version": "1"},
    )
    values.update(changes)
    return ReactionSpec(**values)


def model(**changes):
    values = dict(
        entities=(EntitySpec("cell", "cell_type", metadata={"source": ["declared"]}),),
        variables=(variable(),),
        parameters=(ParameterSpec("k", "1/s", "nonnegative", bounds=(0, None)),),
        channels=(reaction(),),
        state_order=("X",),
        channel_order=("birth",),
    )
    values.update(changes)
    return ModelSpec(**values)


def problem(m=None, **changes):
    values = dict(
        model=m or model(),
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


def event(target="X", time=1.0, order=0, operator="set"):
    directive = InterventionDirective(
        stage="event",
        spec_ref="intervention-record",
        resolved_targets=(("variable" if target == "X" else "parameter", target),),
        operator=operator,
        value=1,
        unit="molecule" if target == "X" else "1/s",
        time=time,
        order=order,
    )
    return ScheduledEvent(directive)


class UnitTests(unittest.TestCase):
    def test_dimensionless_and_count_ratio(self):
        self.assertTrue(parse_unit("1").is_dimensionless)
        self.assertTrue(parse_unit("count/molecule").is_dimensionless)

    def test_power_product_division_and_aliases(self):
        speed = parse_unit("m/s")
        self.assertTrue(speed.compatible_with("m*s^-1"))
        self.assertTrue(parse_unit("min").compatible_with("s"))
        self.assertAlmostEqual(parse_unit("h").conversion_factor_to("min"), 60)
        self.assertEqual((parse_unit("m") / (parse_unit("s") ** 1)).dimensions, speed.dimensions)
        self.assertTrue(parse_unit("mol/L").compatible_with("mM"))
        self.assertTrue(parse_unit("count/mL").compatible_with("molecule/m^3"))

    def test_count_and_concentration_are_not_implicitly_convertible(self):
        self.assertFalse(compatible("count", "count/mL"))
        with self.assertRaises(ValueError):
            parse_unit("count").conversion_factor_to("mM")

    def test_unknown_units_are_rejected_not_guessed(self):
        for expression in ("", "flurbo", "m//s", "m^", "2/s"):
            with self.subTest(expression=expression), self.assertRaises(UnitParseError):
                parse_unit(expression)


class ImmutableSpecTests(unittest.TestCase):
    def test_nested_containers_are_copied_and_frozen(self):
        metadata = {"nested": [1, {"x": 2}]}
        stoichiometry = {"X": 1}
        entity = EntitySpec("cell", "cell_type", metadata=metadata)
        channel = reaction(reactants=stoichiometry, products={})
        metadata["nested"].append(3)
        stoichiometry["X"] = 99
        self.assertEqual(entity.metadata["nested"], (1, FrozenMap({"x": 2})))
        self.assertEqual(channel.reactants["X"], 1)
        self.assertIsInstance(channel.reactants, FrozenMap)
        with self.assertRaises(FrozenInstanceError):
            entity.kind = "gene"
        with self.assertRaises((AttributeError, TypeError)):
            entity.metadata["new"] = 1

    def test_functional_update_returns_new_object(self):
        original = model()
        updated = original.updated(provenance=({"version": 2},))
        self.assertIsNot(original, updated)
        self.assertEqual(original.provenance, ())
        self.assertEqual(updated.provenance[0]["version"], 2)
        self.assertNotEqual(original.model_digest, updated.model_digest)

    def test_missing_or_invalid_hardness_fails_at_construction(self):
        arguments = dict(
            id="c", kind="positivity", scope=("X",), stage="COMPILE",
            requires=(), semantics="x>=0", tolerance=0, provenance="structural",
        )
        with self.assertRaises(TypeError):
            ConstraintSpec(**arguments)
        with self.assertRaises(ContractError):
            ConstraintSpec(**arguments, hardness="sometimes")
        constraint = ConstraintSpec(**arguments, hardness="HARD")
        self.assertIs(constraint.hardness, Hardness.HARD)
        self.assertTrue(validate_model(model(constraints=(constraint,))).ok)

    def test_digest_is_deterministic_and_rejects_nonfinite_or_opaque_values(self):
        self.assertEqual(stable_digest({"b": [2, 1], "a": 1}), stable_digest({"a": 1, "b": [2, 1]}))
        self.assertIn('"__type__":"StateInitial"', canonical_json(StateInitial({"X": 1})))
        with self.assertRaises(ContractError):
            stable_digest({"bad": float("nan")})
        with self.assertRaises(ContractError):
            stable_digest({"bad": lambda: None})


class ModelValidationTests(unittest.TestCase):
    def test_minimal_model_is_valid(self):
        self.assertTrue(validate_model(model()).ok)

    def test_duplicate_ids_and_dangling_references(self):
        duplicate = model(entities=(EntitySpec("cell", "cell"), EntitySpec("cell", "gene")))
        report = validate_model(duplicate)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})

        dangling = model(
            variables=(variable(entity_id="missing"),),
            channels=(reaction(reactants={"ghost": 1}),),
        )
        paths = {item.path for item in validate_model(dangling).errors}
        self.assertIn("/variables/0/entity_id", paths)
        self.assertIn("/channels/0/reactants", paths)

    def test_shape_axes_coordinates_and_units_are_checked(self):
        bad = variable(axes=("cell",), shape=(2, 3), unit="mystery")
        report = validate_model(model(variables=(bad,)))
        codes = {item.code for item in report.errors}
        self.assertIn("E-SCHEMA-001", codes)
        self.assertIn("E-UNIT-001", codes)

        bad_coordinates = variable(
            axes=("cell",), shape=(2,), coordinates={"cell": ("c1",)}
        )
        report = validate_model(model(variables=(bad_coordinates,)))
        self.assertFalse(report.ok)

    def test_reaction_stoichiometry_must_be_nonnegative_integer(self):
        report = validate_model(model(channels=(reaction(reactants={"X": 0.5}),)))
        self.assertIn("E-STATE-001", {item.code for item in report.errors})
        report = validate_model(model(channels=(reaction(reactants={"X": -1}),)))
        self.assertFalse(report.ok)

    def test_regulation_and_observation_references(self):
        regulation = RegulationSpec("reg", "missing", "birth", "rate", {"op": "hill"})
        report = validate_model(model(channels=(reaction(), regulation), channel_order=("birth", "reg")))
        self.assertFalse(report.ok)

        kernel = ObservationKernel(
            "obs", ("missing",), ("cell",), "count", "nonnegative_integer",
            {"operator": "identity", "version": "1"}, {"family": "poisson"}, {},
        )
        report = validate_model(model(observations=(kernel,)))
        self.assertFalse(report.ok)

    def test_block_ownership_is_unique_and_consistent(self):
        blocks = (
            ModelBlock("core", variables=("X",)),
            ModelBlock("other", variables=("X",)),
        )
        report = validate_model(model(blocks=blocks))
        self.assertFalse(report.ok)
        report = validate_model(model(blocks=(ModelBlock("core", variables=()),)))
        self.assertFalse(report.ok)

    def test_channel_order_must_cover_channels_without_duplicates(self):
        report = validate_model(model(channel_order=("birth", "birth")))
        self.assertFalse(report.ok)
        report = validate_model(model(channel_order=()))
        self.assertFalse(report.ok)


class ProblemValidationTests(unittest.TestCase):
    def test_valid_problem_and_complete_parameter_binding(self):
        self.assertTrue(validate_problem(problem()).ok)
        self.assertFalse(validate_problem(problem(parameter_bindings={})).ok)
        self.assertFalse(validate_problem(problem(parameter_bindings={"k": 1, "extra": 2})).ok)
        self.assertFalse(validate_problem(problem(parameter_bindings={"k": float("nan")})).ok)
        self.assertFalse(validate_problem(
            problem(parameter_bindings={"k": {"value": 1, "unit": "molecule"}})
        ).ok)

    def test_ssa_point_initial_matches_labels_order_domain_and_shape(self):
        self.assertTrue(validate_problem(problem(initial=StateInitial((3,)))).ok)
        self.assertFalse(validate_problem(problem(initial=StateInitial({"wrong": 2}))).ok)
        self.assertFalse(validate_problem(problem(initial=StateInitial({"X": 2.5}))).ok)
        self.assertFalse(validate_problem(problem(initial=StateInitial({"X": -1}))).ok)
        self.assertFalse(validate_problem(problem(initial=StateInitial(()))).ok)
        self.assertFalse(validate_problem(problem(initial=FieldInitial((2,), grid=(0,)))).ok)

    def test_dde_requires_history_not_point_state(self):
        delayed = model(channels=(reaction(delay=0.5),))
        report = validate_problem(problem(delayed, initial=StateInitial({"X": 2})))
        self.assertIn("E-CAP-001", {item.code for item in report.errors})
        history = HistoryInitial(
            phi={"start": -0.5, "end": 0.0, "values": {"X": 2}},
            event_memory0={},
        )
        self.assertTrue(validate_problem(problem(delayed, initial=history)).ok)

    def test_dae_initial_discriminator_and_labels(self):
        algebraic_model = model(
            variables=(variable(), variable("Z", role="algebraic", unit="1", domain="real")),
            state_order=("X",),
        )
        self.assertFalse(validate_problem(problem(algebraic_model)).ok)
        initial = DAEInitial(x0={"X": 2}, z0={"Z": 0.0})
        self.assertTrue(validate_problem(problem(algebraic_model, initial=initial)).ok)
        self.assertFalse(validate_problem(problem(
            algebraic_model, initial=DAEInitial(x0={"X": 2}, z0={"wrong": 0.0})
        )).ok)

    def test_density_and_joint_initial_labels_are_not_conflated(self):
        density = DensityInitial(values=(1.0,), support=((0,),), measure="discrete_probability")
        self.assertTrue(validate_problem(problem(initial=density)).ok)
        joint = JointInitial({"unknown_block": StateInitial({"X": 2})})
        self.assertFalse(validate_problem(problem(initial=joint)).ok)

    def test_time_span_and_strict_output_grid(self):
        self.assertFalse(validate_problem(problem(time_span=(0, 0))).ok)
        # Malformed user values produce a report rather than a Python error.
        self.assertFalse(validate_problem(problem(time_span=(0, "end"))).ok)
        self.assertFalse(validate_problem(problem(output_grid=(0, 1, 1))).ok)
        self.assertFalse(validate_problem(problem(output_grid=(0, 2, 1))).ok)
        self.assertFalse(validate_problem(problem(output_grid=(0, 3))).ok)
        self.assertFalse(validate_problem(problem(output_grid=(0, float("inf")))).ok)
        self.assertFalse(validate_problem(problem(output_grid=(0, "later"))).ok)

    def test_same_time_event_conflicts_and_explicit_total_order(self):
        conflicting = (event(order=0), event(order=0))
        report = validate_problem(problem(scheduled_events=conflicting))
        self.assertIn("E-EVENT-001", {item.code for item in report.errors})

        ordered = (event(order=0), event(order=1))
        self.assertTrue(validate_problem(problem(scheduled_events=ordered)).ok)

        unsorted = (event(order=1), event(order=0))
        self.assertFalse(validate_problem(problem(scheduled_events=unsorted)).ok)

    def test_several_ordered_events_at_multiple_times_do_not_crash_the_validator(self):
        # Regression: the same-time write table was indexed with global event
        # indices, so any later time group shorter than the first raised
        # IndexError instead of returning a ValidationReport.
        events = tuple(
            event(time=time, order=order)
            for time, orders in ((0.25, (0, 1, 2)), (0.5, (0, 1)))
            for order in orders
        )
        report = validate_problem(problem(scheduled_events=events))
        self.assertTrue(report.ok, [item.code for item in report.errors])

    def test_event_target_time_and_unit_are_checked(self):
        self.assertFalse(validate_problem(problem(scheduled_events=(event(time=3),))).ok)
        bad_unit = InterventionDirective(
            stage="event", spec_ref="i", resolved_targets=("X",), operator="set",
            value=1, unit="1/s", time=1, order=0,
        )
        self.assertFalse(validate_problem(problem(scheduled_events=(ScheduledEvent(bad_unit),))).ok)
        dangling = InterventionDirective(
            stage="event", spec_ref="i", resolved_targets=("ghost",), operator="set",
            value=1, unit="1", time=1, order=0,
        )
        self.assertFalse(validate_problem(problem(scheduled_events=(ScheduledEvent(dangling),))).ok)

    def test_model_and_problem_digests_are_separate(self):
        first = problem()
        second = problem(parameter_bindings={"k": 2.0})
        self.assertEqual(first.model_digest, second.model_digest)
        self.assertEqual(first.parent_digest, first.model_digest)
        self.assertNotEqual(first.problem_digest, second.problem_digest)
        changed_model = model(provenance=({"revision": 2},))
        third = problem(changed_model)
        self.assertNotEqual(first.model_digest, third.model_digest)
        self.assertNotEqual(first.problem_digest, third.problem_digest)


class BackendContractTests(unittest.TestCase):
    def test_capabilities_use_explicit_enums(self):
        capability = BackendCapability(
            "SSA", "1", ("molecule_count",), "unsupported", "native", "native",
            "unsupported", "unsupported", "unsupported", "native", "unsupported",
            "unsupported", (), "unsupported", None, "forbid",
        )
        self.assertIs(capability.supports_history, Capability.UNSUPPORTED)
        self.assertIs(capability.supports_exact_jump, Capability.NATIVE)
        with self.assertRaises(ContractError):
            capability.updated(supports_events="perhaps")


def bounded_model():
    return model(parameters=(ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, 10.0)),))


def approximation(**changes):
    values = dict(
        id="count_to_concentration", source_model="birth_death_count",
        source_level="CME", target_level="CLE",
        assumptions=("large_count", "smooth_continuous_extension"),
        dropped_terms=("higher_order_jump_moments",),
        validity_domain={"finite_time": True}, tolerance={"weak": 0.05},
        scaling={"state": "x=X/Omega"}, rate_parameter_map={},
        units={"X": "molecule/L"}, volume=10.0,
    )
    values.update(changes)
    return ApproximationRecord(**values)


class ValidatorTotalityTests(unittest.TestCase):
    """WP-1: every validator entry returns a report for malformed input."""

    def test_bad_model_in_problem_returns_report(self):
        report = validate_problem(problem().updated(model=object()))
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})

    def test_malformed_nested_model_collections_return_report(self):
        bad_model = model().updated(variables=object())
        self.assertFalse(validate_model(bad_model).ok)
        bad_problem = problem(bad_model)
        report = validate_problem(bad_problem)
        self.assertFalse(report.ok)
        self.assertIn("/variables", {item.path for item in report.errors})

    def test_malformed_parameter_bounds_return_report(self):
        bad = model(parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds="0,10"),
        ))
        report = validate_problem(problem(bad))
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})

    def test_bad_approximation_units_return_report(self):
        for bad_record in (
            approximation(units="molecule/L"),
            approximation(units={"X": "not_a_unit"}),
            approximation(units={"X": 3}),
        ):
            with self.subTest(units=getattr(bad_record, "units", None)):
                report = validate_problem(problem(approximations=(bad_record,)))
                self.assertFalse(report.ok)
                self.assertTrue(
                    {"E-SCHEMA-001", "E-UNIT-001"} & {item.code for item in report.errors}
                )

    def test_bad_approximation_records_return_report(self):
        for bad_record in (
            object(),
            approximation(volume=float("nan")),
            approximation(volume=True),
            approximation(scaling="x=X/Omega"),
        ):
            with self.subTest(record=type(bad_record).__name__):
                report = validate_problem(problem(approximations=(bad_record,)))
                self.assertFalse(report.ok)
                self.assertTrue(
                    {"E-APPROX-001", "E-SCHEMA-001"} & {item.code for item in report.errors}
                )

    def test_claimed_density_without_mapping_is_rejected(self):
        report = validate_problem(problem(approximations=(
            approximation(target_level="density", scaling=None),
        )))
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})

    def test_contradictory_scaled_unit_declarations_are_rejected(self):
        # Equal Omega values do not reconcile two different output units.
        records = (
            approximation(units={"X": "molecule/L"}),
            approximation(id="second", units={"X": "molecule"}),
        )
        report = validate_problem(problem(approximations=records))
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})

        # A density claim whose declared unit is just a proportional scale is
        # contradictory as well.
        report = validate_problem(problem(approximations=(
            approximation(target_level="density", units={"X": "molecule"}),
        )))
        self.assertFalse(report.ok)
        self.assertIn("E-UNIT-001", {item.code for item in report.errors})


class NumericBoundaryTotalityTests(unittest.TestCase):
    """RP-1: unrepresentable numbers are diagnostics, never Python exceptions."""

    def test_huge_volume_returns_report(self):
        record = approximation(volume=10**400)
        report = validate_problem(problem(approximations=(record,)))
        self.assertFalse(report.ok)
        errors = [item for item in report.errors if item.code == "E-APPROX-001"]
        self.assertIn("/approximations/0/volume", [item.path for item in errors])

    def test_huge_binding_returns_report_at_leaf_pointer(self):
        report = validate_problem(problem(parameter_bindings={"k": 10**400}))
        self.assertFalse(report.ok)
        self.assertIn("E-NUM-001", {item.code for item in report.errors})
        self.assertIn("/parameter_bindings/k", {item.path for item in report.errors})

        array = validate_problem(
            problem(bounded_model(), parameter_bindings={"k": [1.0, 10**400]})
        )
        self.assertFalse(array.ok)
        self.assertIn("/parameter_bindings/k/1", {item.path for item in array.errors})

    def test_huge_initial_span_grid_and_event_time_return_reports(self):
        cases = {
            "initial": problem(initial=StateInitial({"X": 10**400})),
            "span": problem(time_span=(0.0, 10**400)),
            "grid": problem(output_grid=(0.0, 10**400)),
            "event": problem(scheduled_events=(event(time=10**400),)),
        }
        for name, candidate in cases.items():
            with self.subTest(name=name):
                report = validate_problem(candidate)
                self.assertFalse(report.ok)
                self.assertIn("E-NUM-001", {item.code for item in report.errors})

    def test_huge_parameter_bound_returns_report(self):
        bounded = bounded_model().updated(parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0.0, 10**400)),
        ))
        report = validate_problem(problem(bounded))
        self.assertFalse(report.ok)
        self.assertIn("E-NUM-001", {item.code for item in report.errors})


class ApproximationLevelClaimTests(unittest.TestCase):
    """RP-1: a same-scale relabel is not a physical-volume claim."""

    @staticmethod
    def relabel(**changes):
        values = dict(
            source_level="ODE", target_level="CLE",
            assumptions=("fixed_step_continuous_extension",),
            dropped_terms=("intrinsic_jump_noise",),
            validity_domain={"finite_time": True}, tolerance={"weak": 0.05},
            scaling=None, volume=None, units=None,
        )
        values.update(changes)
        return approximation(**values)

    def test_same_scale_approximation_without_omega_is_accepted(self):
        report = validate_problem(problem(approximations=(self.relabel(),)))
        self.assertTrue(report.ok, [item.code for item in report.errors])

    def test_same_scale_relabel_still_needs_assumptions_and_validity(self):
        for name, record in (
            ("assumptions", self.relabel(assumptions=())),
            ("validity_domain", self.relabel(validity_domain=None)),
        ):
            with self.subTest(missing=name):
                report = validate_problem(problem(approximations=(record,)))
                self.assertFalse(report.ok)
                self.assertIn(
                    f"/approximations/0/{name}", {item.path for item in report.errors},
                )
                self.assertIn("E-APPROX-001", {item.code for item in report.errors})

    def test_count_to_continuous_claim_requires_omega_and_mapping(self):
        # Positive control: the same count -> continuous claim with Omega and a
        # declared state mapping is accepted.
        self.assertTrue(validate_problem(problem(approximations=(approximation(),))).ok)

        no_volume = validate_problem(problem(approximations=(approximation(volume=None, scaling=None),)))
        self.assertFalse(no_volume.ok)
        self.assertIn("/approximations/0/volume", {item.path for item in no_volume.errors})
        self.assertIn("E-APPROX-001", {item.code for item in no_volume.errors})

        no_mapping = validate_problem(problem(approximations=(approximation(scaling=None),)))
        self.assertFalse(no_mapping.ok)
        self.assertIn("/approximations/0/scaling", {item.path for item in no_mapping.errors})

    def test_density_claim_requires_mapping_and_mapped_unit(self):
        # Positive control: an explicit concentration/density unit with a mapping.
        density = approximation(target_level="density")
        report = validate_problem(problem(approximations=(density,)))
        self.assertTrue(report.ok, [item.code for item in report.errors])

        no_mapping = validate_problem(problem(approximations=(
            approximation(target_level="density", scaling=None),
        )))
        self.assertFalse(no_mapping.ok)
        self.assertIn("E-APPROX-001", {item.code for item in no_mapping.errors})

        no_unit = validate_problem(problem(approximations=(
            approximation(target_level="density", units=None),
        )))
        self.assertFalse(no_unit.ok)
        self.assertIn("E-APPROX-001", {item.code for item in no_unit.errors})


class ArrayBindingBoundsTests(unittest.TestCase):
    """WP-1: array bindings are converted to the declared unit, then bounded."""

    def test_array_bounds_checked_elementwise(self):
        report = validate_problem(problem(bounded_model(), parameter_bindings={"k": [1.0, 100.0]}))
        self.assertFalse(report.ok)
        errors = [item for item in report.errors if item.code == "E-STATE-001"]
        self.assertEqual([item.path for item in errors], ["/parameter_bindings/k/1"])

    def test_array_bounds_after_unit_conversion_reports_leaf_path(self):
        # 600 1/min == 10 1/s: the inclusive upper endpoint after conversion.
        endpoint = problem(
            bounded_model(), parameter_bindings={"k": {"value": [60.0, 600.0], "unit": "1/min"}},
        )
        self.assertTrue(validate_problem(endpoint).ok)
        over = problem(
            bounded_model(), parameter_bindings={"k": {"value": [60.0, 1200.0], "unit": "1/min"}},
        )
        report = validate_problem(over)
        self.assertFalse(report.ok)
        errors = [item for item in report.errors if item.code == "E-STATE-001"]
        self.assertEqual([item.path for item in errors], ["/parameter_bindings/k/1"])
        self.assertAlmostEqual(float(errors[0].actual), 20.0)

    def test_array_bounds_allow_endpoints(self):
        report = validate_problem(problem(bounded_model(), parameter_bindings={"k": [0.0, 10.0]}))
        self.assertTrue(report.ok, [item.code for item in report.errors])

    def test_nonfinite_bool_and_complex_leaves_are_rejected(self):
        cases = {
            (1.0, float("nan")): "/parameter_bindings/k/1",
            (1.0, float("inf")): "/parameter_bindings/k/1",
            (1.0, True): "/parameter_bindings/k/1",
            (1.0, 1 + 0j): "/parameter_bindings/k/1",
        }
        for values, path in cases.items():
            with self.subTest(values=values):
                report = validate_problem(
                    problem(bounded_model(), parameter_bindings={"k": list(values)})
                )
                self.assertFalse(report.ok)
                self.assertIn("E-NUM-001", {item.code for item in report.errors})
                self.assertIn(path, {item.path for item in report.errors})

    def test_ragged_binding_is_rejected_without_crashing(self):
        report = validate_problem(
            problem(bounded_model(), parameter_bindings={"k": [[1.0], [2.0, 3.0]]})
        )
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})


if __name__ == "__main__":
    unittest.main()
