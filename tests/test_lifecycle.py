import unittest
from dataclasses import FrozenInstanceError

from cytoweave.errors import ContractError
from cytoweave.lifecycle import add_constraint, bind_problem, compose
from cytoweave.specs import (
    ConstraintSpec,
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    StateInitial,
    VariableSpec,
    validate_model,
    validate_problem,
)


def complete_model(block="core", variable="X", parameter="k", channel="birth", entity="cell"):
    return ModelSpec(
        blocks=(ModelBlock(block, variables=(variable,), contributions=(channel,)),),
        entities=(EntitySpec(entity, "cell"),),
        variables=(VariableSpec(
            variable, entity, "state", block, (), (), "molecule", "nonnegative_integer",
        ),),
        parameters=(ParameterSpec(parameter, "1/s", "nonnegative", bounds=(0, None)),),
        channels=(ReactionSpec(
            channel, {}, {variable: 1},
            {"type": "registered", "operator": "constant", "version": "1"},
        ),),
        state_order=(variable,),
        channel_order=(channel,),
    )


class ComposeTests(unittest.TestCase):
    def test_same_ids_are_rejected_even_when_declarations_are_equal(self):
        with self.assertRaises(ContractError):
            compose((complete_model(), complete_model()))

    def test_id_only_block_cannot_be_invented_into_a_model(self):
        with self.assertRaises(ContractError):
            compose((ModelBlock("empty"),))

    def test_explicit_typed_rename_precedes_merge(self):
        # A flat rename is global and therefore cannot disambiguate two identical
        # sources; distinct declarations exercise the typed contract directly.
        left = complete_model(block="left", variable="X", parameter="k", channel="birth", entity="left_cell")
        right = complete_model(block="right", variable="Y", parameter="q", channel="growth", entity="right_cell")
        merged = compose((left, right))
        self.assertEqual(merged.state_order, ("X", "Y"))
        self.assertEqual(merged.channel_order, ("birth", "growth"))
        self.assertEqual(len(merged.provenance), 2)
        self.assertTrue(validate_model(merged).ok)

        renamed = complete_model()
        changed = compose((renamed,), renames={"variable:X": "Z"})
        self.assertEqual(changed.state_order, ("Z",))
        self.assertEqual(changed.blocks[0].variables, ("Z",))
        self.assertEqual(changed.channels[0].products["Z"], 1)

    def test_source_scoped_renames_disambiguate_identical_copies(self):
        renamed = compose(
            (complete_model(), complete_model()),
            renames={1: {
                "blocks": {"core": "second"},
                "entities": {"cell": "second_cell"},
                "variables": {"X": "X2"},
                "parameters": {"k": "k2"},
                "channels": {"birth": "birth2"},
            }},
        )
        self.assertEqual(renamed.state_order, ("X", "X2"))
        self.assertEqual(renamed.channel_order, ("birth", "birth2"))
        self.assertEqual(renamed.variables[1].owner, "second")
        self.assertTrue(validate_model(renamed).ok)

    def test_unknown_rename_and_unsupported_conflict_policy_fail(self):
        with self.assertRaises(ContractError):
            compose((complete_model(),), renames={"ghost": "new"})
        with self.assertRaises(ContractError):
            compose((complete_model(),), on_conflict="merge")

    def test_port_units_axes_and_domain_are_checked(self):
        left = complete_model(block="left", entity="left_cell")
        right = complete_model(block="right", variable="Y", parameter="q", channel="growth", entity="right_cell")
        left = left.updated(blocks=(left.blocks[0].updated(ports=({"id": "out", "variable": "X"},)),))
        right = right.updated(blocks=(right.blocks[0].updated(ports=({"id": "inp", "variable": "Y"},)),))
        merged = compose((left, right), port_bindings=(("left:out", "right:inp"),))
        self.assertEqual(len(merged.port_bindings), 1)

        bad_right = right.updated(variables=(right.variables[0].updated(unit="1/s"),))
        with self.assertRaises(ContractError):
            compose((left, bad_right), port_bindings=(("left:out", "right:inp"),))


class BindingTests(unittest.TestCase):
    def test_add_constraint_and_bind_problem_return_new_immutable_objects(self):
        model = complete_model()
        constraint = ConstraintSpec(
            "positive", "positivity", ("X",), "TRAJECTORY", (), "x>=0", 0.0,
            "declared count domain", hardness="HARD",
        )
        augmented = add_constraint(model, constraint)
        self.assertIsNot(model, augmented)
        self.assertEqual(model.constraints, ())
        with self.assertRaises(FrozenInstanceError):
            augmented.state_order = ()
        with self.assertRaises(ContractError):
            add_constraint(augmented, constraint)

        problem = bind_problem(
            augmented, {"k": 1.0}, StateInitial({"X": 1}), (0.0, 1.0),
            {}, {}, {}, (), (), (0.0, 1.0),
        )
        self.assertTrue(validate_problem(problem).ok)
        self.assertIs(problem.model, augmented)
        self.assertEqual(augmented.model_digest, problem.parent_digest)
        with self.assertRaises(FrozenInstanceError):
            problem.time_span = (0.0, 2.0)

    def test_incomplete_or_invalid_binding_raises_contract_error(self):
        model = complete_model()
        common = dict(
            model=model, initial=StateInitial({"X": 1}), time_span=(0.0, 1.0),
            boundary={}, inputs={}, context={}, scheduled_events=(), approximations=(),
            output_grid=(0.0, 1.0),
        )
        with self.assertRaises(ContractError):
            bind_problem(parameter_bindings={}, **common)
        with self.assertRaises(ContractError):
            bind_problem(parameter_bindings={"k": 1.0, "unknown": 2.0}, **common)
        with self.assertRaises(ContractError):
            bind_problem(parameter_bindings={"k": 1.0}, **{**common, "initial": StateInitial({"X": -1})})


if __name__ == "__main__":
    unittest.main()
