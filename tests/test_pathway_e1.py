import unittest

import numpy as np

import cytoweave as cw
from cytoweave.pathway import (
    ClosureSpec,
    PortRef,
    RequirementSpec,
    TestStatus,
    derive_assembly,
    plan_assembly,
)
from cytoweave.pathway_e1_examples import (
    boundary_driven_plan,
    boundary_parameters,
    expression_metabolic_plan,
    external_enzyme_approximation,
    external_enzyme_closure,
    full_parameters,
)


FULL_STATES = (
    "gene_expression:M",
    "gene_expression:E",
    "metabolic_conversion:A",
    "metabolic_conversion:B",
)
FULL_CHANNELS = (
    "gene_expression:transcription",
    "gene_expression:mrna_decay",
    "gene_expression:translation",
    "gene_expression:enzyme_decay",
    "metabolic_conversion:catalysis",
    "metabolic_conversion:uptake_A",
    "metabolic_conversion:clearance_B",
)


class E1ContractCase(unittest.TestCase):
    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception


class ContinuousAssemblyTests(E1ContractCase):
    def test_full_model_axes_single_enzyme_owner_and_expected_drift(self):
        result = cw.assemble_pathways(expression_metabolic_plan())
        model = result.model

        self.assertIsInstance(result, cw.AssemblyResult)
        self.assertEqual(model.state_order, FULL_STATES)
        self.assertEqual(model.channel_order, FULL_CHANNELS)
        self.assertTrue(cw.validate_model(model).ok)
        self.assertEqual(
            [item.id for item in model.variables],
            list(FULL_STATES),
        )
        self.assertNotIn("metabolic_conversion:E_in", model.state_order)
        self.assertEqual(
            result.report.state_ownership["gene_expression:E"],
            "gene_expression:expression_core",
        )
        catalysis = next(
            item for item in model.channels if item.id == "metabolic_conversion:catalysis"
        )
        enzyme_node = next(item for item in catalysis.rate_dag.nodes if item.id == "E_in")
        self.assertEqual(enzyme_node.op, "state")
        self.assertEqual(enzyme_node.params["name"], "gene_expression:E")

        drift = cw.reaction_drift(
            model, (0.5, 2.0, 3.0, 1.0), full_parameters(), 0.0,
        )
        np.testing.assert_allclose(drift, (0.35, 0.0, 0.34, 0.16), atol=1e-14)
        self.assertEqual(
            result.report.certificate_statuses["metabolic_conversion:catalytic_conservation"],
            TestStatus.PASS,
        )
        self.assertEqual(
            result.report.certificate_statuses["gene_expression:positive_ME"],
            TestStatus.NOT_TESTABLE,
        )
        self.assertTrue(result.report.readiness["model_ready"])
        self.assertFalse(result.report.simulate_ready)
        self.assertFalse(result.report.fit_ready)
        self.assertFalse(result.report.identify_ready)

    def test_same_plan_replays_identical_axes_digest_and_canonical_json(self):
        first = cw.assemble_pathways(expression_metabolic_plan())
        second = cw.assemble_pathways(expression_metabolic_plan())

        self.assertEqual(first.model.state_order, second.model.state_order)
        self.assertEqual(first.model.channel_order, second.model.channel_order)
        self.assertEqual(first.model.model_digest, second.model.model_digest)
        self.assertEqual(first.report.model_digest, first.model.model_digest)
        self.assertEqual(cw.canonical_json(first.model), cw.canonical_json(second.model))
        self.assertEqual(cw.canonical_json(first.plan), cw.canonical_json(second.plan))

    def test_boundary_derivation_is_pure_and_uses_explicit_input(self):
        parent = expression_metabolic_plan()
        parent_json = cw.canonical_json(parent)
        child = boundary_driven_plan(parent)
        result = cw.assemble_pathways(child, parent_plan=parent)

        self.assertEqual(result.model.state_order, FULL_STATES[2:])
        self.assertEqual(result.model.channel_order, FULL_CHANNELS[4:])
        self.assertEqual(child.parent_plan_digest, parent.plan_digest)
        self.assertEqual(result.report.parent_plan_digest, parent.plan_digest)
        self.assertEqual(cw.canonical_json(parent), parent_json)
        self.assertEqual(child.focus.pathway_refs, ({"id": "metabolic_conversion"},))
        self.assertEqual(child.port_bindings, ())
        self.assertIn("external-enzyme-boundary", result.report.approximations)
        self.assertIn("gene_expression:E", result.report.removed["variables"])
        self.assertNotEqual(result.model.model_digest, cw.assemble_pathways(parent).model.model_digest)
        self.assertTrue(all(
            item.certificate_ref == "revalidation_required"
            for item in child.constraint_dispositions
        ))

        catalysis = result.model.channels[0]
        enzyme_node = next(item for item in catalysis.rate_dag.nodes if item.id == "E_in")
        self.assertEqual(enzyme_node.op, "input")
        self.assertEqual(enzyme_node.params["name"], "E_ext")
        self.assertEqual(enzyme_node.metadata["closure_id"], "close-enzyme-external")
        drift = cw.reaction_drift(
            result.model, (3.0, 1.0), boundary_parameters(), 0.0, u={"E_ext": 1.5},
        )
        np.testing.assert_allclose(drift, (0.43, 0.07), atol=1e-14)
        with self.assertRaises(cw.ContractError):
            cw.reaction_drift(result.model, (3.0, 1.0), boundary_parameters(), 0.0)

    def test_variant_derivation_removes_exchange_and_preserves_parent(self):
        parent = expression_metabolic_plan()
        child = derive_assembly(
            parent,
            selection_delta={"variants": {"metabolic_conversion": "closed_no_exchange"}},
            approximation_delta=(cw.ApproximationRecord(
                id="closed-no-exchange",
                source_model="metabolic_conversion:1.0.0",
                source_level="open ODE",
                target_level="catalysis-only ODE",
                assumptions=("exchange processes removed for the declared variant",),
                dropped_terms=("u_A", "u_B"),
                validity_domain="synthetic contract only",
                tolerance="not estimated",
            ),),
        )
        result = cw.assemble_pathways(child, parent_plan=parent)

        self.assertNotEqual(child.plan_digest, parent.plan_digest)
        self.assertNotEqual(result.model.model_digest, cw.assemble_pathways(parent).model.model_digest)
        self.assertEqual(result.model.channel_order, FULL_CHANNELS[:5])
        self.assertIn("metabolic_conversion:uptake_A", result.report.removed["channels"])
        self.assertIn("metabolic_conversion:clearance_B", result.report.removed["channels"])
        self.assertIn("closed-no-exchange", result.report.approximations)
        np.testing.assert_allclose(
            cw.reaction_drift(result.model, (0.5, 2.0, 3.0, 1.0), full_parameters(), 0.0),
            (0.35, 0.0, -0.36, 0.36),
            atol=1e-14,
        )


class RevalidationAndRejectionTests(E1ContractCase):
    def test_changed_stoichiometry_cannot_reuse_conservation_certificate(self):
        parent = expression_metabolic_plan()
        metabolism = next(
            item for item in parent.modules if item.module_id == "metabolic_conversion"
        )
        catalysis = metabolism.model.channels[0]
        invalid_catalysis = catalysis.updated(products={"B": 2})
        invalid_metabolism = metabolism.updated(model=metabolism.model.updated(
            channels=(invalid_catalysis,) + metabolism.model.channels[1:],
        ))
        invalid_plan = parent.updated(modules=tuple(
            invalid_metabolism if item.module_id == metabolism.module_id else item
            for item in parent.modules
        ))

        error = self.assertContractCode("E-CONSERV-001", cw.assemble_pathways, invalid_plan)
        diagnostic = next(
            item for item in error.report.errors if item.code == "E-CONSERV-001"
        )
        self.assertEqual(
            diagnostic.actual["constraint_id"],
            "metabolic_conversion:catalytic_conservation",
        )

    def test_unknown_context_blocks_model_assembly(self):
        parent = expression_metabolic_plan()
        expression = next(item for item in parent.modules if item.module_id == "gene_expression")
        requirement = RequirementSpec(
            "known-cell", "context", "cell_type_ref", {"id": "a_different_cell"},
            ("gene_expression-synthetic-evidence",),
        )
        modules = tuple(
            expression.updated(requirements=(requirement,))
            if item.module_id == expression.module_id else item
            for item in parent.modules
        )
        unknown_plan = plan_assembly(
            modules=modules,
            context=parent.context.updated(cell_type_ref={"status": "unknown", "reason": "not assayed"}),
            focus=parent.focus,
            selections=parent.selections,
            port_bindings=parent.port_bindings,
            plan_id=parent.plan_id,
        )
        self.assertContractCode("E-CONTEXT-001", cw.assemble_pathways, unknown_plan)

    def test_unsupported_algebraic_closure_is_not_silently_ignored(self):
        parent = expression_metabolic_plan()
        closure = external_enzyme_closure().updated(mode="algebraic")
        child = derive_assembly(
            parent,
            selection_delta={"remove": ("gene_expression",)},
            closure_delta=(closure,),
            approximation_delta=(external_enzyme_approximation(),),
        )
        self.assertContractCode("E-CAP-001", cw.assemble_pathways, child)

    def test_unbound_optional_state_port_leaves_no_dangling_reference(self):
        parent = expression_metabolic_plan()
        metabolism = next(item for item in parent.modules if item.module_id == "metabolic_conversion")
        ports = tuple(
            item.updated(closure="optional") if item.port_id == "E_accept" else item
            for item in metabolism.ports
        )
        modules = tuple(
            metabolism.updated(ports=ports) if item.module_id == metabolism.module_id else item
            for item in parent.modules
        )
        open_plan = plan_assembly(
            modules=modules,
            context=parent.context,
            focus=parent.focus,
            selections=parent.selections,
            port_bindings=(),
            plan_id=parent.plan_id,
        )
        self.assertContractCode("E-REF-001", cw.assemble_pathways, open_plan)

    def test_fixed_parameter_closure_becomes_a_constant_rate_node(self):
        parent = expression_metabolic_plan()
        closure = ClosureSpec(
            "close-enzyme-fixed",
            PortRef("metabolic_conversion", "E_accept", "1.0.0"),
            "fixed_parameter",
            {"value": 1.5, "version": "synthetic-1"},
            "mM",
            approximation_ref="external-enzyme-boundary",
        )
        child = derive_assembly(
            parent,
            selection_delta={"remove": ("gene_expression",)},
            closure_delta=(closure,),
            approximation_delta=(external_enzyme_approximation(),),
        )
        result = cw.assemble_pathways(child, parent_plan=parent)
        enzyme_node = next(item for item in result.model.channels[0].rate_dag.nodes if item.id == "E_in")
        self.assertEqual(enzyme_node.op, "constant")
        self.assertEqual(enzyme_node.params["value"], 1.5)
        np.testing.assert_allclose(
            cw.reaction_drift(result.model, (3.0, 1.0), boundary_parameters(), 0.0),
            (0.43, 0.07),
            atol=1e-14,
        )


if __name__ == "__main__":
    unittest.main()
