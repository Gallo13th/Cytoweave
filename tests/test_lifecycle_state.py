"""Tests for the centralized lifecycle state machine and its precondition guards.

The machine is defined by ``docs/design/constraint-system.md`` §3.5.1: compose /
validate a ``ModelSpec``, apply ``stage=structure`` directives, bind a
``ProblemSpec``, apply ``stage=override`` directives, compile, then simulate.
Everything else is a forbidden transition carrying ``E-STATE-001``.
"""

import json
import unittest
from unittest import mock

from cytoweave.errors import ContractError
from cytoweave.interventions import apply_problem_override, apply_structural_intervention
from cytoweave.lifecycle import bind_problem, compose
from cytoweave.lifecycle_state import (
    TRANSITIONS,
    Action,
    LifecycleState,
    describe,
    ensure_transition,
    reachable_states,
    transition_table,
)
from cytoweave.rates import mass_action
from cytoweave.specs import (
    EntitySpec,
    InterventionDirective,
    ModelSpec,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
    validate_model,
    validate_problem,
)


# ---------------------------------------------------------------------------
# Minimal valid declarations shared by the guard-integration tests.
# ---------------------------------------------------------------------------


def make_model() -> ModelSpec:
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


def make_problem(model: ModelSpec | None = None) -> ProblemSpec:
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


def directive(stage, operator, targets, value=None, unit=None):
    return InterventionDirective(
        stage=stage,
        spec_ref="record-1",
        resolved_targets=targets,
        operator=operator,
        value=value,
        unit=unit,
    )


#: Transitions forbidden by the lifecycle contract, each with a readable reason.
FORBIDDEN = (
    (LifecycleState.BOUND, Action.APPLY_STRUCTURE, "structure after bind"),
    (LifecycleState.OVERRIDE_APPLIED, Action.APPLY_STRUCTURE, "structure after override"),
    (LifecycleState.COMPILED, Action.APPLY_STRUCTURE, "structure after compile"),
    (LifecycleState.COMPILED, Action.APPLY_OVERRIDE, "override after compile"),
    (LifecycleState.MODEL_VALIDATED, Action.COMPILE, "compile before bind"),
    (LifecycleState.DECLARED, Action.COMPILE, "compile before validate"),
    (LifecycleState.BOUND, Action.SIMULATE, "simulate before compile"),
    (LifecycleState.MODEL_VALIDATED, Action.SIMULATE, "simulate before bind"),
    (LifecycleState.DECLARED, Action.BIND_PROBLEM, "bind before validate"),
    (LifecycleState.DECLARED, Action.APPLY_OVERRIDE, "override before bind"),
    (LifecycleState.MODEL_VALIDATED, Action.APPLY_OVERRIDE, "override before bind"),
    (LifecycleState.COMPILED, Action.COMPILE, "double compile"),
    (LifecycleState.COMPILED, Action.BIND_PROBLEM, "bind after compile"),
)


class EnumContractTests(unittest.TestCase):
    def test_state_and_action_values_are_lowercase_strings(self):
        self.assertEqual(
            [state.value for state in LifecycleState],
            [
                "declared",
                "model_validated",
                "bound",
                "override_applied",
                "compiled",
                "simulated",
                "rejected",
            ],
        )
        self.assertEqual(
            [action.value for action in Action],
            [
                "compose",
                "validate_model",
                "apply_structure",
                "bind_problem",
                "apply_override",
                "validate_problem",
                "compile",
                "simulate",
                "reject",
            ],
        )
        self.assertTrue(all(isinstance(member, str) for member in LifecycleState))
        self.assertTrue(all(isinstance(member, str) for member in Action))


class AllowedTransitionTests(unittest.TestCase):
    def test_every_table_entry_is_returned(self):
        for state, transitions in TRANSITIONS.items():
            for action, expected in transitions.items():
                with self.subTest(state=state, action=action):
                    result = ensure_transition(state, action)
                    self.assertIsInstance(result, LifecycleState)
                    self.assertIs(result, expected)

    def test_documented_pipeline_advances_one_level_at_a_time(self):
        state = LifecycleState.DECLARED
        pipeline = (
            (Action.COMPOSE, LifecycleState.DECLARED),
            (Action.VALIDATE_MODEL, LifecycleState.MODEL_VALIDATED),
            (Action.APPLY_STRUCTURE, LifecycleState.MODEL_VALIDATED),
            (Action.VALIDATE_MODEL, LifecycleState.MODEL_VALIDATED),
            (Action.BIND_PROBLEM, LifecycleState.BOUND),
            (Action.APPLY_OVERRIDE, LifecycleState.OVERRIDE_APPLIED),
            (Action.VALIDATE_PROBLEM, LifecycleState.OVERRIDE_APPLIED),
            (Action.COMPILE, LifecycleState.COMPILED),
            (Action.SIMULATE, LifecycleState.SIMULATED),
        )
        for action, expected in pipeline:
            with self.subTest(action=action):
                state = ensure_transition(state, action)
                self.assertIs(state, expected)
        self.assertEqual(TRANSITIONS[LifecycleState.SIMULATED], {})

    def test_revalidation_and_repeated_override_are_identity_transitions(self):
        self.assertIs(
            ensure_transition(LifecycleState.MODEL_VALIDATED, Action.VALIDATE_MODEL),
            LifecycleState.MODEL_VALIDATED,
        )
        self.assertIs(
            ensure_transition(LifecycleState.BOUND, Action.VALIDATE_PROBLEM),
            LifecycleState.BOUND,
        )
        self.assertIs(
            ensure_transition(LifecycleState.OVERRIDE_APPLIED, Action.VALIDATE_PROBLEM),
            LifecycleState.OVERRIDE_APPLIED,
        )
        # Combined overrides are composed operators, so a second override stays
        # in the override-applied state instead of reopening the bound state.
        self.assertIs(
            ensure_transition(LifecycleState.OVERRIDE_APPLIED, Action.APPLY_OVERRIDE),
            LifecycleState.OVERRIDE_APPLIED,
        )


class ForbiddenTransitionTests(unittest.TestCase):
    def test_forbidden_transitions_raise_estate001_at_lifecycle(self):
        for state, action, reason in FORBIDDEN:
            with self.subTest(reason=reason, state=state, action=action):
                with self.assertRaises(ContractError) as caught:
                    ensure_transition(state, action)
                report = caught.exception.report
                self.assertEqual(len(report.errors), 1)
                diagnostic = report.errors[0]
                self.assertEqual(diagnostic.code, "E-STATE-001")
                self.assertEqual(diagnostic.path, "/lifecycle")
                self.assertEqual(diagnostic.actual, action.value)
                allowed = tuple(item.value for item in TRANSITIONS[state])
                self.assertEqual(diagnostic.expected, f"one of the actions {allowed}")
                self.assertTrue(diagnostic.remedy)
                self.assertIsNotNone(diagnostic.blocking_scope)

    def test_forbidden_transition_has_no_next_state(self):
        for state, action, _ in FORBIDDEN:
            with self.subTest(state=state, action=action):
                self.assertNotIn(action, TRANSITIONS[state])

    def test_terminal_states_reject_every_action(self):
        for state in (LifecycleState.SIMULATED, LifecycleState.REJECTED):
            for action in Action:
                with self.subTest(state=state, action=action):
                    with self.assertRaises(ContractError) as caught:
                        ensure_transition(state, action)
                    diagnostic = caught.exception.report.errors[0]
                    self.assertEqual(diagnostic.code, "E-STATE-001")
                    self.assertEqual(diagnostic.path, "/lifecycle")
                    self.assertIn("terminal", diagnostic.remedy)

    def test_guard_failure_does_not_mutate_the_table(self):
        snapshot = {state: dict(transitions) for state, transitions in TRANSITIONS.items()}
        for state, action, _ in FORBIDDEN:
            with self.assertRaises(ContractError):
                ensure_transition(state, action)
        self.assertEqual(
            {state: dict(transitions) for state, transitions in TRANSITIONS.items()},
            snapshot,
        )


class ArgumentValidationTests(unittest.TestCase):
    def test_unknown_state_argument_is_rejected(self):
        with self.assertRaises(ContractError) as caught:
            ensure_transition("declared", Action.COMPOSE)
        diagnostic = caught.exception.report.errors[0]
        self.assertEqual(diagnostic.code, "E-STATE-001")
        self.assertEqual(diagnostic.path, "/lifecycle/state")

    def test_unknown_action_argument_is_rejected(self):
        with self.assertRaises(ContractError) as caught:
            ensure_transition(LifecycleState.DECLARED, "compose")
        diagnostic = caught.exception.report.errors[0]
        self.assertEqual(diagnostic.code, "E-STATE-001")
        self.assertEqual(diagnostic.path, "/lifecycle/action")

    def test_other_enum_types_are_not_accepted(self):
        with self.assertRaises(ContractError):
            ensure_transition(Action.COMPOSE, Action.COMPOSE)
        with self.assertRaises(ContractError):
            ensure_transition(LifecycleState.DECLARED, LifecycleState.DECLARED)


class TransitionTableTests(unittest.TestCase):
    def test_table_is_complete_and_matches_the_transition_mapping(self):
        rows = transition_table()
        expected = {
            (state, action): next_state
            for state, transitions in TRANSITIONS.items()
            for action, next_state in transitions.items()
        }
        self.assertEqual(
            len(rows),
            sum(len(transitions) for transitions in TRANSITIONS.values()),
        )
        observed = {}
        for row in rows:
            self.assertEqual(list(row), ["state", "action", "next_state"])
            self.assertTrue(all(isinstance(value, str) for value in row.values()))
            state = LifecycleState(row["state"])
            action = Action(row["action"])
            self.assertNotIn((state, action), observed)
            observed[(state, action)] = LifecycleState(row["next_state"])
        self.assertEqual(observed, expected)

    def test_every_non_terminal_state_and_action_is_represented(self):
        rows = transition_table()
        non_terminal = {
            state for state, transitions in TRANSITIONS.items() if transitions
        }
        self.assertEqual({LifecycleState(row["state"]) for row in rows}, non_terminal)
        self.assertEqual({Action(row["action"]) for row in rows}, set(Action))
        # Terminal states have no outgoing transition, so they own no rows; the
        # absence is intentional and tested explicitly.
        terminal = set(LifecycleState) - non_terminal
        self.assertEqual(terminal, {LifecycleState.SIMULATED, LifecycleState.REJECTED})
        self.assertFalse(terminal & {LifecycleState(row["state"]) for row in rows})

    def test_order_is_deterministic_and_canonical(self):
        first = transition_table()
        self.assertEqual(first, transition_table())
        self.assertIsInstance(first, tuple)
        state_order = {state: index for index, state in enumerate(LifecycleState)}
        action_order = {action: index for index, action in enumerate(Action)}
        keys = [(state_order[LifecycleState(row["state"])], action_order[Action(row["action"])]) for row in first]
        self.assertEqual(keys, sorted(keys))

    def test_table_is_json_serializable_and_round_trips(self):
        rows = transition_table()
        encoded = json.dumps(rows)
        self.assertEqual(json.loads(encoded), [dict(row) for row in rows])
        self.assertEqual(describe(), rows)

    def test_every_state_has_a_declared_row_set(self):
        empty = {
            state for state, transitions in TRANSITIONS.items() if not transitions
        }
        self.assertEqual(empty, {LifecycleState.SIMULATED, LifecycleState.REJECTED})
        for state, transitions in TRANSITIONS.items():
            self.assertIsInstance(transitions, dict)


class ReachableStateTests(unittest.TestCase):
    def test_declared_reaches_every_state_in_canonical_order(self):
        self.assertEqual(reachable_states(LifecycleState.DECLARED), tuple(LifecycleState))

    def test_terminal_states_reach_only_themselves(self):
        self.assertEqual(
            reachable_states(LifecycleState.SIMULATED), (LifecycleState.SIMULATED,)
        )
        self.assertEqual(
            reachable_states(LifecycleState.REJECTED), (LifecycleState.REJECTED,)
        )

    def test_bound_closure_excludes_only_earlier_states(self):
        self.assertEqual(
            reachable_states(LifecycleState.BOUND),
            (
                LifecycleState.BOUND,
                LifecycleState.OVERRIDE_APPLIED,
                LifecycleState.COMPILED,
                LifecycleState.SIMULATED,
                LifecycleState.REJECTED,
            ),
        )

    def test_model_validated_cannot_reach_a_freshly_declared_state(self):
        self.assertNotIn(LifecycleState.DECLARED, reachable_states(LifecycleState.MODEL_VALIDATED))

    def test_unknown_state_argument_is_rejected(self):
        with self.assertRaises(ContractError) as caught:
            reachable_states("declared")
        self.assertEqual(caught.exception.report.errors[0].path, "/lifecycle/state")


class GuardWiringTests(unittest.TestCase):
    """The precondition guards live in the existing entry points, not new APIs."""

    def test_compose_guards_the_declared_compose_precondition(self):
        with mock.patch("cytoweave.lifecycle.ensure_transition") as guard:
            result = compose((make_model(),))
        guard.assert_called_once_with(LifecycleState.DECLARED, Action.COMPOSE)
        self.assertIsInstance(result, ModelSpec)

    def test_bind_problem_guards_the_model_validated_precondition(self):
        with mock.patch("cytoweave.lifecycle.ensure_transition") as guard:
            result = bind_problem(
                make_model(), {"k": 2.0, "d": 0.5}, StateInitial({"X": 3}),
                (0.0, 2.0), {}, {"u": 1.0}, {}, (), (), (0.0, 1.0, 2.0),
            )
        guard.assert_called_once_with(LifecycleState.MODEL_VALIDATED, Action.BIND_PROBLEM)
        self.assertIsInstance(result, ProblemSpec)

    def test_structural_intervention_guards_the_model_validated_precondition(self):
        directive_ = directive("structure", "zero_channel", (("reaction", "birth"),))
        with mock.patch("cytoweave.interventions.ensure_transition") as guard:
            result = apply_structural_intervention(make_model(), directive_)
        guard.assert_called_once_with(
            LifecycleState.MODEL_VALIDATED, Action.APPLY_STRUCTURE
        )
        self.assertIsInstance(result, ModelSpec)

    def test_problem_override_guards_the_bound_precondition(self):
        directive_ = directive("override", "set_param", (("parameter", "k"),), value=4.0, unit="1/s")
        with mock.patch("cytoweave.interventions.ensure_transition") as guard:
            result = apply_problem_override(make_problem(), directive_)
        guard.assert_called_once_with(LifecycleState.BOUND, Action.APPLY_OVERRIDE)
        self.assertIsInstance(result, ProblemSpec)

    def test_guards_do_not_change_composed_or_bound_digests(self):
        model = make_model()
        composed = compose((model,))
        bound = bind_problem(
            model, {"k": 2.0, "d": 0.5}, StateInitial({"X": 3}),
            (0.0, 2.0), {}, {"u": 1.0}, {}, (), (), (0.0, 1.0, 2.0),
        )
        with mock.patch("cytoweave.lifecycle.ensure_transition", return_value=LifecycleState.DECLARED):
            patched_composed = compose((model,))
        with mock.patch(
            "cytoweave.lifecycle.ensure_transition", return_value=LifecycleState.BOUND
        ):
            patched_bound = bind_problem(
                model, {"k": 2.0, "d": 0.5}, StateInitial({"X": 3}),
                (0.0, 2.0), {}, {"u": 1.0}, {}, (), (), (0.0, 1.0, 2.0),
            )
        self.assertEqual(patched_composed.model_digest, composed.model_digest)
        self.assertEqual(patched_bound.problem_digest, bound.problem_digest)

    def test_guards_do_not_change_intervention_digests(self):
        structural = directive("structure", "zero_channel", (("reaction", "birth"),))
        override = directive("override", "set_param", (("parameter", "k"),), value=4.0, unit="1/s")
        model = make_model()
        problem = make_problem()
        normal_model = apply_structural_intervention(model, structural)
        normal_problem = apply_problem_override(problem, override)
        with mock.patch(
            "cytoweave.interventions.ensure_transition", return_value=LifecycleState.MODEL_VALIDATED
        ):
            patched_model = apply_structural_intervention(model, structural)
        with mock.patch(
            "cytoweave.interventions.ensure_transition", return_value=LifecycleState.OVERRIDE_APPLIED
        ):
            patched_problem = apply_problem_override(problem, override)
        self.assertEqual(patched_model.model_digest, normal_model.model_digest)
        self.assertEqual(patched_problem.problem_digest, normal_problem.problem_digest)

    def test_existing_diagnostics_are_not_preempted_by_the_guard(self):
        with self.assertRaises(ContractError) as caught:
            compose(())
        self.assertEqual(caught.exception.report.errors[0].path, "/blocks")

        with self.assertRaises(ContractError) as caught:
            apply_structural_intervention(
                make_model(),
                directive("override", "zero_channel", (("reaction", "birth"),)),
            )
        self.assertEqual(caught.exception.report.errors[0].code, "E-INT-001")

        with self.assertRaises(ContractError) as caught:
            apply_problem_override(
                make_problem(),
                directive("structure", "set_param", (("parameter", "k"),), value=1.0),
            )
        self.assertEqual(caught.exception.report.errors[0].code, "E-INT-001")

        with self.assertRaises(ContractError) as caught:
            apply_structural_intervention("not-a-model", directive("structure", "zero_channel", (("reaction", "birth"),)))
        self.assertEqual(caught.exception.report.errors[0].code, "E-SCHEMA-001")

        with self.assertRaises(ContractError) as caught:
            bind_problem(
                make_model(), {"unknown": 2.0}, StateInitial({"X": 3}),
                (0.0, 2.0), {}, {}, {}, (), (), (0.0, 1.0, 2.0),
            )
        self.assertFalse(
            any(item.path == "/lifecycle" for item in caught.exception.report.errors)
        )


class EndToEndLifecycleTests(unittest.TestCase):
    def test_valid_compose_structure_bind_override_sequence_still_works(self):
        composed = compose((make_model(),))
        self.assertTrue(validate_model(composed).ok)

        structured = apply_structural_intervention(
            composed, directive("structure", "zero_channel", (("reaction", "birth"),))
        )
        self.assertTrue(validate_model(structured).ok)

        bound = bind_problem(
            structured, {"k": 2.0, "d": 0.5}, StateInitial({"X": 3}),
            (0.0, 2.0), {}, {"u": 1.0}, {}, (), (), (0.0, 1.0, 2.0),
        )
        self.assertTrue(validate_problem(bound).ok)

        overridden = apply_problem_override(
            bound, directive("override", "set_param", (("parameter", "k"),), value=4.0, unit="1/s")
        )
        self.assertTrue(validate_problem(overridden).ok)
        self.assertIs(overridden.model, bound.model)
        self.assertEqual(overridden.model_digest, bound.model_digest)
        self.assertNotEqual(overridden.problem_digest, bound.problem_digest)


if __name__ == "__main__":
    unittest.main()
