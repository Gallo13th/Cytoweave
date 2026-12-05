"""Stage E multi-instance module contracts (E0 declarations and E1 assembly).

A module may be instantiated several times only when every instance owns a
distinct global ID namespace and every reference addresses one instance
explicitly.  Nothing is inferred from equal names or from selection order.
"""

import unittest

import cytoweave as cw
from cytoweave.pathway import (
    ModuleSelection,
    PortBinding,
    PortRef,
    TestStatus,
    derive_assembly,
    plan_assembly,
    validate_assembly,
)
from cytoweave.pathway_e1_examples import (
    expression_module,
    expression_metabolic_plan,
    instance_enzyme_binding,
    metabolic_module,
    synthetic_context,
    two_instance_parameters,
    two_instance_plan,
)
from cytoweave.pathway import FocusSpec


# Selection order is gene_alpha, gene_beta, pathway_alpha, pathway_beta.
INSTANCE_STATES = (
    "gene_alpha:M", "gene_alpha:E",
    "gene_beta:M", "gene_beta:E",
    "pathway_alpha:A", "pathway_alpha:B",
    "pathway_beta:A", "pathway_beta:B",
)


def two_instance_focus() -> FocusSpec:
    return FocusSpec(
        "synthetic-two-instance-response",
        pathway_refs=({"id": "gene_expression"}, {"id": "metabolic_conversion"}),
        dynamic_layers=("ODE",),
        time_regime="transient",
        space_regime="well_mixed",
        intended_claims=("claim.synthetic_metabolic_response",),
    )


class InstanceContractCase(unittest.TestCase):
    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, {item.code for item in caught.exception.report.errors})
        return caught.exception


class InstanceDeclarationTests(InstanceContractCase):
    def test_two_instances_of_one_module_validate_and_replay_deterministically(self):
        plan = two_instance_plan()

        self.assertTrue(validate_assembly(plan).ok)
        self.assertEqual(len(plan.selections), 4)
        self.assertEqual(
            [item.namespace for item in plan.selections],
            ["gene_alpha", "gene_beta", "pathway_alpha", "pathway_beta"],
        )
        self.assertEqual(plan.plan_digest, two_instance_plan().plan_digest)

    def test_one_library_snapshot_may_back_several_instances(self):
        plan = plan_assembly(
            modules=(expression_module(),),
            context=synthetic_context(),
            focus=FocusSpec(
                "synthetic-expression-only",
                pathway_refs=({"id": "gene_expression"},),
                dynamic_layers=("ODE",),
                time_regime="transient",
                space_regime="well_mixed",
            ),
            selections=(
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_beta"),
            ),
            plan_id="single-snapshot-instances",
        )

        self.assertTrue(validate_assembly(plan).ok)
        self.assertEqual(len(plan.modules), 2)

    def test_repeated_instance_key_is_rejected(self):
        error = self.assertContractCode(
            "E-REF-001", plan_assembly,
            modules=(expression_module(),),
            context=synthetic_context(),
            focus=two_instance_focus(),
            selections=(
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
            ),
            plan_id="duplicate-instance",
        )
        self.assertTrue(
            any("instance_id" in item.expected for item in error.report.errors),
            error.report.errors,
        )

    def test_instance_namespace_may_not_collide_with_another_module(self):
        self.assertContractCode(
            "E-REF-001", plan_assembly,
            modules=(expression_module(), metabolic_module()),
            context=synthetic_context(),
            focus=two_instance_focus(),
            selections=(
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
                ModuleSelection("metabolic_conversion", "1.0.0", "base", "gene_alpha"),
            ),
            plan_id="namespace-collision",
        )

    def test_port_reference_without_instance_id_is_rejected_when_ambiguous(self):
        error = self.assertContractCode(
            "E-REF-001", plan_assembly,
            modules=(expression_module(), metabolic_module()),
            context=synthetic_context(),
            focus=two_instance_focus(),
            selections=(
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_beta"),
                ModuleSelection("metabolic_conversion", "1.0.0", "base", "pathway_alpha"),
                ModuleSelection("metabolic_conversion", "1.0.0", "base", "pathway_beta"),
            ),
            port_bindings=(
                PortBinding(
                    "bind-ambiguous",
                    PortRef("gene_expression", "E_out", "1.0.0"),
                    PortRef("metabolic_conversion", "E_accept", "1.0.0", "pathway_alpha"),
                ),
            ),
            plan_id="ambiguous-port-ref",
        )
        self.assertTrue(
            any("instance_id" in str(item.path) for item in error.report.errors),
            error.report.errors,
        )

    def test_unselected_library_snapshot_is_rejected(self):
        plan = two_instance_plan().updated(
            modules=two_instance_plan().modules + (expression_module().updated(module_version="2.0.0"),),
        )
        report = validate_assembly(plan)
        self.assertIn("E-REF-001", {item.code for item in report.errors})

    def test_default_single_instance_namespace_stays_the_module_id(self):
        plan = expression_metabolic_plan()
        self.assertEqual(
            [item.namespace for item in plan.selections],
            ["gene_expression", "metabolic_conversion"],
        )
        self.assertTrue(validate_assembly(plan).ok)


class InstanceAssemblyTests(InstanceContractCase):
    def test_instances_own_disjoint_namespaces_states_and_channels(self):
        result = cw.assemble_pathways(two_instance_plan())
        model = result.model

        self.assertTrue(cw.validate_model(model).ok)
        self.assertEqual(model.state_order, INSTANCE_STATES)
        self.assertEqual(len(set(model.state_order)), len(model.state_order))
        self.assertEqual(len(model.channel_order), len(set(model.channel_order)))
        self.assertEqual(
            result.report.state_ownership["pathway_beta:A"],
            "pathway_beta:metabolic_core",
        )
        self.assertEqual(
            [item.id for item in model.parameters if item.id.endswith(":kcat")],
            ["pathway_alpha:kcat", "pathway_beta:kcat"],
        )

    def test_each_instance_reads_its_own_provider_state(self):
        model = cw.assemble_pathways(two_instance_plan()).model
        providers = {}
        for channel in model.channels:
            if not channel.id.endswith(":catalysis"):
                continue
            node = next(item for item in channel.rate_dag.nodes if item.id == "E_in")
            providers[channel.id] = node.params["name"]

        self.assertEqual(providers, {
            "pathway_alpha:catalysis": "gene_alpha:E",
            "pathway_beta:catalysis": "gene_beta:E",
        })

    def test_constraints_and_certificates_are_per_instance(self):
        result = cw.assemble_pathways(two_instance_plan())
        identifiers = [item.id for item in result.model.constraints]

        self.assertEqual(identifiers, [
            "gene_alpha:positive_ME",
            "gene_beta:positive_ME",
            "pathway_alpha:positive_AB",
            "pathway_alpha:catalytic_conservation",
            "pathway_beta:positive_AB",
            "pathway_beta:catalytic_conservation",
        ])
        self.assertEqual(
            result.report.certificate_statuses["pathway_alpha:catalytic_conservation"],
            TestStatus.PASS,
        )
        self.assertEqual(
            result.report.certificate_statuses["pathway_beta:catalytic_conservation"],
            TestStatus.PASS,
        )
        check = next(
            item for item in result.report.checks if item.check_id == "PE-CONSERVATION-REVALIDATION"
        )
        self.assertEqual(check.status, TestStatus.PASS)

    def test_open_ports_are_instance_qualified_and_gates_stay_closed(self):
        report = cw.assemble_pathways(two_instance_plan()).report

        self.assertEqual(report.open_ports, (
            "metabolic_conversion@1.0.0#pathway_alpha:A_exchange",
            "metabolic_conversion@1.0.0#pathway_alpha:B_exchange",
            "metabolic_conversion@1.0.0#pathway_beta:A_exchange",
            "metabolic_conversion@1.0.0#pathway_beta:B_exchange",
        ))
        self.assertTrue(report.readiness["model_ready"])
        self.assertFalse(report.readiness["simulate_ready"])
        self.assertFalse(report.readiness["fit_ready"])
        self.assertFalse(report.readiness["identify_ready"])

    def test_assembled_model_replays_deterministically(self):
        first = cw.assemble_pathways(two_instance_plan()).model.model_digest
        second = cw.assemble_pathways(two_instance_plan()).model.model_digest
        self.assertEqual(first, second)

    def test_two_providers_cannot_close_one_acceptor(self):
        self.assertContractCode(
            "E-REF-001", plan_assembly,
            modules=(expression_module(), metabolic_module()),
            context=synthetic_context(),
            focus=two_instance_focus(),
            selections=(
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_alpha"),
                ModuleSelection("gene_expression", "1.0.0", "base", "gene_beta"),
                ModuleSelection("metabolic_conversion", "1.0.0", "base", "pathway_alpha"),
            ),
            port_bindings=(
                instance_enzyme_binding("gene_alpha", "pathway_alpha"),
                instance_enzyme_binding("gene_beta", "pathway_alpha"),
            ),
            plan_id="shared-acceptor",
        )

    def test_declared_parameters_cover_every_instance(self):
        model = cw.assemble_pathways(two_instance_plan()).model
        self.assertTrue(
            {item.id for item in model.parameters} <= set(two_instance_parameters()),
        )


class InstanceDerivationTests(InstanceContractCase):
    def test_added_instance_gets_its_own_namespace_and_dispositions(self):
        parent = two_instance_plan()
        derived = derive_assembly(
            parent,
            selection_delta={
                "add_instances": (
                    ModuleSelection("gene_expression", "1.0.0", "base", "gene_gamma"),
                ),
            },
        )

        self.assertTrue(validate_assembly(derived).ok)
        self.assertIn("gene_gamma", [item.namespace for item in derived.selections])
        self.assertIn(
            "gene_gamma:positive_ME",
            [item.constraint_id for item in derived.constraint_dispositions],
        )
        self.assertEqual(derived.parent_plan_digest, parent.plan_digest)
        self.assertIn("gene_gamma:M", cw.assemble_pathways(derived).model.state_order)

    def test_removing_one_instance_drops_only_its_binding(self):
        parent = two_instance_plan()
        derived = derive_assembly(
            parent, selection_delta={"remove": ("metabolic_conversion#pathway_beta",)},
        )

        self.assertTrue(validate_assembly(derived).ok)
        self.assertEqual(
            [item.namespace for item in derived.selections],
            ["gene_alpha", "gene_beta", "pathway_alpha"],
        )
        self.assertEqual(
            [item.binding_id for item in derived.port_bindings],
            ["bind-enzyme-gene_alpha-pathway_alpha"],
        )
        assembled = cw.assemble_pathways(derived).model
        self.assertIn("gene_beta:M", assembled.state_order)
        self.assertNotIn("pathway_beta:A", assembled.state_order)

    def test_removing_a_provider_instance_leaves_its_partner_open_and_is_rejected(self):
        self.assertContractCode(
            "E-REF-001", derive_assembly, two_instance_plan(),
            selection_delta={"remove": ("gene_expression#gene_beta",)},
        )

    def test_added_instance_requires_an_explicit_instance_id(self):
        self.assertContractCode(
            "E-REF-001", derive_assembly, two_instance_plan(),
            selection_delta={"add_instances": (ModuleSelection("gene_expression", "1.0.0"),)},
        )

    def test_added_instance_requires_a_library_module_version(self):
        self.assertContractCode(
            "E-REF-001", derive_assembly, two_instance_plan(),
            selection_delta={
                "add_instances": (
                    ModuleSelection("gene_expression", "9.9.9", "base", "gene_gamma"),
                ),
            },
        )

    def test_removed_instance_must_exist(self):
        self.assertContractCode(
            "E-REF-001", derive_assembly, two_instance_plan(),
            selection_delta={"remove": ("gene_expression#gene_missing",)},
        )

    def test_unknown_delta_key_is_rejected(self):
        self.assertContractCode(
            "E-CAP-001", derive_assembly, two_instance_plan(),
            selection_delta={"clone": ("gene_expression",)},
        )


if __name__ == "__main__":
    unittest.main()
