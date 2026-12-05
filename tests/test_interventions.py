import unittest

from cytoweave.errors import ContractError
from cytoweave.interventions import (
    apply_problem_override,
    apply_structural_intervention,
    scheduled_event,
)
from cytoweave.rates import RateDAG, evaluate, mass_action
from cytoweave.specs import (
    DirectiveStage,
    EntitySpec,
    InterventionDirective,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
)


def make_model():
    birth = mass_action("birth_rate", {}, "k")
    degradation = mass_action("degradation_rate", {"X": 1}, "d")
    return ModelSpec(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(VariableSpec("X", "cell", "state", "core", (), (), "molecule", "nonnegative_integer"),),
        parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0, None)),
            ParameterSpec("d", "1/s", "nonnegative", bounds=(0, None)),
        ),
        channels=(
            ReactionSpec("birth", {}, {"X": 1}, birth),
            ReactionSpec("degradation", {"X": 1}, {}, degradation),
        ),
        state_order=("X",),
        channel_order=("birth", "degradation"),
    )


def directive(stage, operator, targets, value=None, unit=None, time=None, order=None):
    return InterventionDirective(
        stage=stage,
        spec_ref="record-1",
        resolved_targets=targets,
        operator=operator,
        value=value,
        unit=unit,
        time=time,
        order=order,
    )


def make_problem(model=None):
    return ProblemSpec(
        model=model or make_model(),
        parameter_bindings={"k": 2.0, "d": 0.5},
        initial=StateInitial({"X": 3}),
        time_span=(0.0, 2.0),
        boundary={},
        inputs={"u": 1.0},
        context={},
        scheduled_events=(),
        approximations=(),
        output_grid=(0.0, 1.0, 2.0),
    )


class StructuralInterventionTests(unittest.TestCase):
    def test_zero_channel_changes_exactly_one_reaction(self):
        model = make_model()
        updated = apply_structural_intervention(
            model,
            directive("structure", "zero_channel", (("reaction", "birth"),)),
        )
        self.assertIsInstance(updated, ModelSpec)
        self.assertIsInstance(updated.channels[0].rate_dag, RateDAG)
        self.assertEqual(evaluate(updated.channels[0].rate_dag, {"X": 3}, {"k": 2.0, "d": 0.5}), 0.0)
        self.assertIs(updated.channels[1], model.channels[1])
        self.assertEqual(updated.variables, model.variables)
        self.assertTrue(all(new is old for new, old in zip(updated.variables, model.variables)))
        self.assertTrue(all(new is old for new, old in zip(updated.parameters, model.parameters)))
        self.assertTrue(all(new is old for new, old in zip(updated.observations, model.observations)))
        self.assertEqual(updated.channel_order, model.channel_order)
        record = updated.provenance[-1]
        self.assertEqual(record["parent_model_digest"], model.model_digest)
        self.assertEqual(len(record["changes"]), 1)
        self.assertEqual(record["changes"][0]["channel_id"], "birth")

    def test_scale_has_correct_propensity_semantics_and_aliases(self):
        model = make_model()
        for operator in ("scale_rate", "scale"):
            with self.subTest(operator=operator):
                updated = apply_structural_intervention(
                    model,
                    directive("structure", operator, (("reaction", "degradation"),), value=0.25, unit="1"),
                )
                dag = updated.channels[1].rate_dag
                self.assertEqual(evaluate(dag, {"X": 4}, {"k": 2.0, "d": 0.8}), 0.8)
                self.assertIs(updated.channels[0], model.channels[0])

    def test_unmapped_target_only_observation_and_wrong_stage_are_rejected(self):
        model = make_model()
        invalid = (
            directive("structure", "zero_channel", (("reaction", "missing"),)),
            directive("structure", "zero_channel", (("target_only", "birth"),)),
            directive("structure", "zero_channel", (("observation", "birth"),)),
            directive("override", "zero_channel", (("reaction", "birth"),)),
            directive("structure", "set_initial", (("reaction", "birth"),), value=0),
        )
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ContractError):
                apply_structural_intervention(model, item)
        with self.assertRaises(ContractError):
            apply_structural_intervention(
                model, directive("structure", "scale_rate", (("reaction", "birth"),), value=-0.1)
            )


class ProblemOverrideTests(unittest.TestCase):
    def test_parameter_override_preserves_model_and_changes_problem_digest(self):
        problem = make_problem()
        updated = apply_problem_override(
            problem,
            directive("override", "set_param", (("parameter", "k"),), value=4.0, unit="1/s"),
        )
        self.assertIs(updated.model, problem.model)
        self.assertEqual(updated.model_digest, problem.model_digest)
        self.assertNotEqual(updated.problem_digest, problem.problem_digest)
        self.assertEqual(updated.parameter_bindings["k"]["value"], 4.0)
        self.assertEqual(problem.parameter_bindings["k"], 2.0)

    def test_parameter_overrides_with_equivalent_units_have_identical_dynamics(self):
        import numpy as np
        from cytoweave.backends import compile, simulate

        numeric = make_problem()
        per_minute = numeric.updated(parameter_bindings={
            "k": {"value": 120.0, "unit": "1/min"},
            "d": {"value": 30.0, "unit": "1/min"},
        })
        numeric_updated = apply_problem_override(
            numeric, directive("override", "set_param", (("parameter", "k"),), value=4.0, unit="1/s"),
        )
        minute_updated = apply_problem_override(
            per_minute, directive("override", "set_param", (("parameter", "k"),), value=240.0, unit="1/min"),
        )
        first = simulate(compile(numeric_updated, "ODE"))
        second = simulate(compile(minute_updated, "ODE"))
        np.testing.assert_allclose(first.states, second.states, rtol=0.0, atol=1e-12)

    def test_initial_and_input_overrides_revalidate(self):
        problem = make_problem()
        initial = apply_problem_override(
            problem, directive("override", "set_initial", (("variable", "X"),), value=7, unit="molecule")
        )
        self.assertEqual(initial.initial.x0["X"], 7)
        inputs = apply_problem_override(
            problem, directive("override", "set_input", (("input", "u"),), value=3.0)
        )
        self.assertEqual(inputs.inputs["u"], 3.0)
        self.assertIs(inputs.model, problem.model)
        with self.assertRaises(ContractError):
            apply_problem_override(
                problem, directive("override", "set_initial", (("variable", "X"),), value=2.5)
            )

    def test_structure_cannot_enter_override_and_targets_stay_typed(self):
        problem = make_problem()
        invalid = (
            directive("structure", "set_param", (("parameter", "k"),), value=1.0),
            directive("override", "zero_channel", (("parameter", "k"),), value=0),
            directive("override", "set_param", (("variable", "X"),), value=1.0),
            directive("override", "set_input", (("observation", "u"),), value=1.0),
            directive("override", "set_param", (("target_only", "k"),), value=1.0),
        )
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ContractError):
                apply_problem_override(problem, item)


class ScheduledEventTests(unittest.TestCase):
    def test_event_requires_explicit_time_order_and_does_not_execute(self):
        definition = directive(
            "event", "set", (("variable", "X"),), value=5, unit="molecule", time=1.0, order=2
        )
        event = scheduled_event(definition)
        self.assertIsInstance(event, ScheduledEvent)
        self.assertIs(event.directive.stage, DirectiveStage.EVENT)
        self.assertEqual((event.time, event.order), (1.0, 2))
        self.assertEqual(event.directive.value, 5)

    def test_missing_order_or_non_event_stage_is_rejected(self):
        with self.assertRaises(ContractError):
            scheduled_event(directive("event", "set", (("variable", "X"),), value=5, time=1.0))
        with self.assertRaises(ContractError):
            scheduled_event(directive("override", "set", (("variable", "X"),), value=5, time=1.0, order=0))


if __name__ == "__main__":
    unittest.main()
