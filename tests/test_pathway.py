import json
import unittest
from dataclasses import FrozenInstanceError

import cytoweave
from cytoweave.errors import ContractError, FrozenMap
from cytoweave.pathway import (
    ClosureSpec,
    ConstraintDisposition,
    ConstraintDispositionRecord,
    ContextProfile,
    EvidenceRecord,
    FocusSpec,
    ModuleSelection,
    ModuleVariantSpec,
    PathwayModuleSpec,
    PortBinding,
    PortRef,
    PortSpec,
    RequirementSpec,
    RequirementStatus,
    UnitConversionSpec,
    assemble_pathways,
    build_assembly_report,
    derive_assembly,
    plan_assembly,
    unknown_ref,
    validate_assembly,
    validate_pathway_module,
)
from cytoweave.specs import (
    ApproximationRecord,
    ConstraintSpec,
    EntitySpec,
    ModelBlock,
    ModelSpec,
    ParameterSpec,
    ReactionSpec,
    VariableSpec,
    canonical_json,
    stable_digest,
)


def ref(name):
    return {"id": name}


def evidence(evidence_id="synthetic-evidence"):
    return EvidenceRecord(
        evidence_id=evidence_id,
        source="synthetic Stage E contract",
        version="1",
        evidence_level="synthetic",
        statement="Executable declaration test only; not biological evidence.",
    )


def positivity(variable_id):
    return ConstraintSpec(
        id=f"positive_{variable_id}",
        kind="positivity",
        scope={"variables": (variable_id,)},
        stage="TRAJECTORY",
        requires=("trajectory",),
        semantics={"variables": (variable_id,)},
        tolerance=0.0,
        provenance="declared non-negative synthetic domain",
        hardness="HARD",
    )


def variable(variable_id, owner, role="state", unit="mM", domain="nonnegative_real", axes=(), shape=()):
    return VariableSpec(
        id=variable_id,
        entity_id=variable_id,
        role=role,
        owner=owner,
        axes=axes,
        shape=shape,
        unit=unit,
        domain=domain,
        coordinates={axis: tuple(f"coordinate-{i}" for i in range(size)) for axis, size in zip(axes, shape)},
    )


def reaction(reaction_id, variable_id):
    return ReactionSpec(
        id=reaction_id,
        reactants={variable_id: 1},
        products={},
        rate_dag={"type": "registered", "operator": "mass_action", "version": "1"},
        evidence="synthetic reaction declaration",
    )


def model(owner, state_id, external_id=None, external_role="external", external_unit="mM",
          external_domain="nonnegative_real", external_axes=(), external_shape=()):
    variables = [variable(state_id, owner)]
    state_order = [state_id]
    if external_id is not None:
        variables.append(variable(
            external_id, owner, external_role, external_unit, external_domain,
            external_axes, external_shape,
        ))
        if external_role in {"state", "dynamic"}:
            state_order.append(external_id)
    return ModelSpec(
        blocks=(ModelBlock(owner, variables=tuple(item.id for item in variables), contributions=(f"decay_{state_id}",), constraints=(f"positive_{state_id}",)),),
        entities=tuple(EntitySpec(
            item.id, "protein" if item.id.startswith("E") else "metabolite",
            compartment="cytosol", metadata={"external_ids": {"synthetic": item.id}},
        ) for item in variables),
        variables=tuple(variables),
        parameters=(ParameterSpec("k", "1/s", "nonnegative", bounds=(0, None)),),
        channels=(reaction(f"decay_{state_id}", state_id),),
        constraints=(positivity(state_id),),
        state_order=tuple(state_order),
        channel_order=(f"decay_{state_id}",),
    )


def port(port_id, role, owner, variable_id="E", unit="mM", domain="nonnegative_real",
         axes=(), shape=(), time="physical", space=None, closure="required"):
    return PortSpec(
        port_id=port_id,
        role=role,
        semantics="state",
        variable_refs=(variable_id,),
        axes=axes,
        shape=shape,
        unit=unit,
        domain=domain,
        owner=owner,
        time_semantics=time,
        space_semantics=space or {"kind": "well_mixed", "compartment": "cytosol"},
        closure=closure,
    )


def pathway(module_id, owner, state_id, *, ports=(), requirements=(), variants=(), with_evidence=True,
            external_id=None, external_role="external", external_unit="mM",
            external_domain="nonnegative_real", external_axes=(), external_shape=()):
    return PathwayModuleSpec(
        spec_version="1.0",
        module_id=module_id,
        module_version="1.0.0",
        kind="metabolism",
        model=model(
            owner, state_id, external_id, external_role, external_unit,
            external_domain, external_axes, external_shape,
        ),
        ports=ports,
        requirements=requirements,
        variants=variants,
        entity_map_ref={"version": "synthetic-entities-v1", "map_id": module_id},
        evidence=(evidence(),) if with_evidence else (),
        validation={"status": "synthetic_contract", "checks": ("model", "ports")},
        provenance=({"provenance_id": f"{module_id}-source", "source": "synthetic", "version": "1"},),
    )


def expression_module():
    return pathway(
        "expression", "expression_block", "E",
        ports=(port("E_out", "provider", "expression_block"),),
    )


def metabolic_module(**changes):
    external_keys = {
        "external_role", "external_unit", "external_domain", "external_axes", "external_shape",
    }
    external = {key: value for key, value in changes.items() if key in external_keys}
    port_changes = {key: value for key, value in changes.items() if key not in external_keys}
    return pathway(
        "metabolism", "metabolic_block", "A", external_id="E_in",
        ports=(port("E_accept", "acceptor", "metabolic_block", "E_in", **port_changes),),
        **external,
    )


def context(cell="cell_known", tissue="tissue_a"):
    return ContextProfile(
        context_id=f"context-{cell}-{tissue}",
        organism_ref=ref("organism"),
        cell_type_ref=ref(cell) if cell != "unknown" else unknown_ref("cell annotation is not yet curated"),
        tissue_ref=ref(tissue),
        developmental_stage_ref=unknown_ref("developmental stage is not relevant to this synthetic contract"),
        disease_state_ref=ref("healthy"),
        culture_condition_ref=ref("defined_medium"),
        compartments=(ref("cytosol"),),
        evidence_refs=(ref("synthetic-evidence"),),
        provenance=({"provenance_id": "context-source", "source": "synthetic", "version": "1"},),
    )


def focus(**changes):
    values = dict(
        focus_id="metabolic-focus",
        pathway_refs=(ref("expression"), ref("metabolism")),
        dynamic_layers=("ODE",),
        time_regime="transient",
        space_regime="well_mixed",
        intended_claims=("claim.metabolic_response",),
    )
    values.update(changes)
    return FocusSpec(**values)


def selections():
    return (
        ModuleSelection("expression", "1.0.0"),
        ModuleSelection("metabolism", "1.0.0"),
    )


def binding(**changes):
    values = dict(
        binding_id="bind-E",
        source=PortRef("expression", "E_out", "1.0.0"),
        target=PortRef("metabolism", "E_accept", "1.0.0"),
    )
    values.update(changes)
    return PortBinding(**values)


def basic_plan(**kwargs):
    values = dict(
        modules=(expression_module(), metabolic_module()),
        context=context(),
        focus=focus(),
        selections=selections(),
        port_bindings=(binding(),),
    )
    values.update(kwargs)
    return plan_assembly(**values)


def approximation(approximation_id="freeze-E"):
    return ApproximationRecord(
        id=approximation_id,
        source_model="synthetic dynamic expression",
        source_level="ODE",
        target_level="boundary-driven ODE",
        assumptions=("enzyme is an externally specified input",),
        dropped_terms=("transcription and translation dynamics",),
        validity_domain="contract demonstration only",
        tolerance="not estimated",
    )


class PathwayModuleTests(unittest.TestCase):
    def test_valid_module_is_immutable_serializable_and_versioned(self):
        module = expression_module()
        self.assertTrue(validate_pathway_module(module).ok)
        self.assertEqual(module.variant().module_digest, module.module_digest)
        self.assertEqual(module.to_json(), canonical_json(module))
        self.assertEqual(json.loads(module.to_json())["module_id"], "expression")
        self.assertEqual(module.to_dict()["__type__"], "PathwayModuleSpec")
        self.assertEqual(module.module_digest, stable_digest(module))
        self.assertIsInstance(module.entity_map_ref, FrozenMap)
        with self.assertRaises(FrozenInstanceError):
            module.module_id = "changed"
        with self.assertRaises((AttributeError, TypeError)):
            module.entity_map_ref["version"] = "mutable"

    def test_missing_evidence_entity_map_and_validation_metadata_are_rejected(self):
        module = expression_module().updated(evidence=(), entity_map_ref={}, validation=None)
        report = validate_pathway_module(module)
        self.assertFalse(report.ok)
        paths = {item.path for item in report.errors}
        self.assertIn("/evidence", paths)
        self.assertIn("/entity_map_ref", paths)
        self.assertIn("/validation", paths)

    def test_underlying_model_units_ownership_and_references_are_not_bypassed(self):
        bad = expression_module()
        bad = bad.updated(model=bad.model.updated(
            variables=(bad.model.variables[0].updated(unit="unknown_unit"),),
        ))
        self.assertIn("E-UNIT-001", {item.code for item in validate_pathway_module(bad).errors})
        dangling = expression_module().updated(ports=(port("bad", "provider", "expression_block", "ghost"),))
        self.assertIn("E-REF-001", {item.code for item in validate_pathway_module(dangling).errors})

    def test_context_references_require_known_ids_or_explicit_unknown_reason(self):
        report = validate_assembly(basic_plan().updated(context=context().updated(cell_type_ref=None)))
        self.assertIn("E-REF-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            unknown_ref("")
        self.assertEqual(unknown_ref("not curated")["status"], "unknown")

    def test_variant_declaration_is_validated_and_base_id_is_reserved(self):
        base = expression_module()
        variant = ModuleVariantSpec("reduced", base.model, base.ports)
        module = base.updated(variants=(variant,))
        self.assertTrue(validate_pathway_module(module).ok)
        self.assertIs(module.variant("reduced").model, variant.model)
        reserved = ModuleVariantSpec("base", base.model, base.ports)
        self.assertFalse(validate_pathway_module(base.updated(variants=(reserved,))).ok)
        with self.assertRaises(ContractError):
            base.variant("missing")


class AssemblyValidationTests(unittest.TestCase):
    def test_valid_plan_has_deterministic_digest_lineage_and_constraints(self):
        first = basic_plan()
        second = basic_plan()
        self.assertEqual(first.plan_digest, second.plan_digest)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertTrue(validate_assembly(first).ok)
        self.assertEqual(len(first.constraint_dispositions), 2)
        self.assertTrue(all(item.status is ConstraintDisposition.INHERITED for item in first.constraint_dispositions))
        report = build_assembly_report(first)
        self.assertEqual(report.plan_digest, first.plan_digest)
        self.assertEqual(report.open_ports, ())
        self.assertEqual(report.model_digest, None)
        self.assertFalse(report.simulate_ready)
        self.assertFalse(report.fit_ready)
        self.assertFalse(report.identify_ready)
        self.assertIn("metabolism:positive_A", report.invalidated_certificates)
        self.assertEqual(report.state_ownership["expression:E"], "expression:expression_block")

    def test_context_changes_plan_digest_without_hidden_rate_conditionals(self):
        first = basic_plan()
        second = basic_plan(context=context(tissue="tissue_b"))
        self.assertNotEqual(first.context.context_digest, second.context.context_digest)
        self.assertNotEqual(first.plan_digest, second.plan_digest)
        self.assertEqual(first.selections, second.selections)
        self.assertEqual(first.modules, second.modules)

    def test_missing_module_version_or_variant_is_rejected(self):
        with self.assertRaises(ContractError):
            basic_plan(selections=(ModuleSelection("expression", "missing"),))
        with self.assertRaises(ContractError):
            basic_plan(selections=(ModuleSelection("expression", "1.0.0", "missing"),))

    def test_dangling_focus_entity_and_reaction_references_are_rejected(self):
        with self.assertRaises(ContractError):
            basic_plan(focus=focus(pathway_refs=(ref("ghost"),)))
        with self.assertRaises(ContractError):
            basic_plan(focus=focus(entity_refs=(ref("ghost"),)))
        with self.assertRaises(ContractError):
            basic_plan(focus=focus(reaction_refs=(ref("ghost"),)))
        with self.assertRaises(ContractError):
            basic_plan(focus=focus(pathway_refs=(ref("expression"),)))
        plan = basic_plan(focus=focus(
            entity_refs=(ref("expression:E"),),
            reaction_refs=(ref("metabolism:decay_A"),),
        ))
        self.assertTrue(validate_assembly(plan).ok)

    def test_malformed_context_and_focus_return_diagnostics_not_attribute_errors(self):
        plan = basic_plan()
        self.assertFalse(validate_assembly(plan.updated(context=None)).ok)
        self.assertFalse(validate_assembly(plan.updated(focus=None)).ok)
        self.assertFalse(validate_assembly(plan.updated(modules=(object(),))).ok)

    def test_unknown_context_remains_unknown_and_blocks_claims(self):
        requirement = RequirementSpec(
            "known-cell", "context", "cell_type_ref", ref("cell_known"), (evidence().evidence_id,),
        )
        expression = expression_module().updated(requirements=(requirement,))
        plan = basic_plan(modules=(expression, metabolic_module()), context=context(cell="unknown"))
        report = validate_assembly(plan)
        self.assertTrue(report.ok)
        self.assertIn("W-CONTEXT-001", {item.code for item in report.warnings})
        evaluation = plan.requirement_evaluations[0]
        self.assertIs(evaluation.status, RequirementStatus.UNKNOWN)
        self.assertEqual(evaluation.blocked_claims, ("claim.metabolic_response",))
        summary = build_assembly_report(plan)
        self.assertFalse(summary.readiness["plan_ready"])
        self.assertEqual(summary.affected_claims, ("claim.metabolic_response",))

    def test_conflicting_required_context_is_an_error_not_a_warning(self):
        requirement = RequirementSpec("known-cell", "context", "cell_type_ref", ref("cell_known"))
        expression = expression_module().updated(requirements=(requirement,))
        with self.assertRaises(ContractError) as caught:
            basic_plan(modules=(expression, metabolic_module()), context=context(cell="other_cell"))
        self.assertIn("E-CONTEXT-001", {item.code for item in caught.exception.report.errors})

    def test_premise_requires_positive_context_evidence(self):
        requirement = RequirementSpec(
            "premise", "premise", "documented_regulation", True, ("synthetic-evidence",),
        )
        expression = expression_module().updated(requirements=(requirement,))
        satisfied = basic_plan(modules=(expression, metabolic_module()))
        self.assertIs(satisfied.requirement_evaluations[0].status, RequirementStatus.SATISFIED)
        unknown = basic_plan(
            modules=(expression, metabolic_module()),
            context=context().updated(evidence_refs=()),
        )
        self.assertIs(unknown.requirement_evaluations[0].status, RequirementStatus.UNKNOWN)


class PortCompatibilityTests(unittest.TestCase):
    def test_unit_scale_requires_explicit_verified_converter(self):
        metabolic = metabolic_module(external_unit="uM", unit="uM")
        with self.assertRaises(ContractError) as caught:
            basic_plan(modules=(expression_module(), metabolic))
        self.assertIn("E-UNIT-002", {item.code for item in caught.exception.report.errors})
        converter = UnitConversionSpec("mM-to-uM", "mM", "uM", 1000.0, "1")
        plan = basic_plan(
            modules=(expression_module(), metabolic),
            port_bindings=(binding(unit_converter=converter),),
        )
        self.assertTrue(validate_assembly(plan).ok)
        self.assertEqual(build_assembly_report(plan).unit_conversions, ("mM-to-uM",))
        bad_converter = converter.updated(factor=1.0)
        invalid = plan.updated(port_bindings=(binding(unit_converter=bad_converter),))
        self.assertIn("E-UNIT-002", {item.code for item in validate_assembly(invalid).errors})

    def test_count_and_concentration_cannot_be_joined_by_a_number(self):
        metabolic = metabolic_module(
            external_unit="molecule", external_domain="nonnegative_integer",
            unit="molecule", domain="nonnegative_integer",
        )
        converter = UnitConversionSpec("invalid", "mM", "molecule", 1.0, "1")
        plan = basic_plan().updated(
            modules=(expression_module(), metabolic),
            port_bindings=(binding(unit_converter=converter),),
        )
        codes = {item.code for item in validate_assembly(plan).errors}
        self.assertIn("E-UNIT-002", codes)
        self.assertIn("E-SCHEMA-001", codes)

    def test_axes_domain_time_and_space_must_match_exactly(self):
        cases = (
            dict(external_axes=("cell",), external_shape=(2,), axes=("cell",), shape=(2,)),
            dict(external_domain="real", domain="real"),
            dict(time="scaled"),
            dict(space={"kind": "explicit_space", "grid": "different"}),
        )
        for changes in cases:
            with self.subTest(changes=changes):
                plan = basic_plan().updated(modules=(expression_module(), metabolic_module(**changes)))
                self.assertFalse(validate_assembly(plan).ok)

    def test_dynamic_acceptor_would_create_second_owner_and_is_rejected(self):
        metabolic = metabolic_module(external_role="state")
        plan = basic_plan().updated(modules=(expression_module(), metabolic))
        report = validate_assembly(plan)
        self.assertIn("E-STATE-001", {item.code for item in report.errors})
        self.assertFalse(build_assembly_report(plan).simulate_ready)

    def test_duplicate_incoming_bindings_and_binding_closure_conflict_are_rejected(self):
        duplicate = binding(binding_id="bind-E-duplicate")
        plan = basic_plan().updated(port_bindings=(binding(), duplicate))
        self.assertFalse(validate_assembly(plan).ok)
        closure = ClosureSpec(
            "close-E", PortRef("metabolism", "E_accept", "1.0.0"),
            "external_input", ref("E_external"), "mM",
        )
        plan = basic_plan().updated(closures=(closure,))
        self.assertIn("E-REF-001", {item.code for item in validate_assembly(plan).errors})
        version_free = binding(target=PortRef("metabolism", "E_accept"))
        plan = basic_plan().updated(port_bindings=(version_free,))
        report = validate_assembly(plan)
        self.assertFalse(report.ok)
        self.assertIn("/port_bindings/0/target/module_version", {item.path for item in report.errors})


class ClosureAndConstraintTests(unittest.TestCase):
    def test_required_open_port_is_localized_and_explicit_closure_resolves_it(self):
        with self.assertRaises(ContractError) as caught:
            basic_plan(port_bindings=())
        self.assertTrue(any("metabolism" in str(item.actual) for item in caught.exception.report.errors))
        closure = ClosureSpec(
            "close-E", PortRef("metabolism", "E_accept", "1.0.0"),
            "external_input", {"input_id": "E_external", "version": "1"}, "mM",
            evidence_refs=(ref("input-evidence"),),
        )
        plan = basic_plan(port_bindings=(), closures=(closure,))
        self.assertTrue(validate_assembly(plan).ok)
        self.assertEqual(build_assembly_report(plan).closures["metabolism@1.0.0:E_accept"], "external_input")

    def test_optional_port_may_remain_visible_but_forbidden_port_cannot_bind(self):
        optional = metabolic_module(closure="optional")
        plan = basic_plan(modules=(expression_module(), optional), port_bindings=())
        self.assertTrue(validate_assembly(plan).ok)
        self.assertEqual(build_assembly_report(plan).open_ports, ("metabolism@1.0.0:E_accept",))
        forbidden = metabolic_module(closure="forbidden")
        invalid = basic_plan().updated(modules=(expression_module(), forbidden))
        self.assertFalse(validate_assembly(invalid).ok)

    def test_structural_closures_require_approximations_and_zero_flux_requires_evidence(self):
        target = PortRef("metabolism", "E_accept", "1.0.0")
        frozen = ClosureSpec("freeze-E", target, "frozen_state", 1.0, "mM")
        with self.assertRaises(ContractError) as caught:
            basic_plan(port_bindings=(), closures=(frozen,))
        self.assertIn("E-APPROX-001", {item.code for item in caught.exception.report.errors})
        plan = basic_plan(
            port_bindings=(), closures=(frozen.updated(approximation_ref="freeze-E"),),
            approximations=(approximation(),),
        )
        self.assertTrue(validate_assembly(plan).ok)
        zero_flux = ClosureSpec("zero-E", target, "zero_flux", unit="mM")
        with self.assertRaises(ContractError):
            basic_plan(port_bindings=(), closures=(zero_flux,))
        steady = ClosureSpec("steady-E", target, "steady_state", ref("E_balance"), "mM")
        with self.assertRaises(ContractError):
            basic_plan(port_bindings=(), closures=(steady,))

    def test_constraint_dispositions_preserve_hardness_and_require_explicit_details(self):
        plan = basic_plan()
        original = plan.constraint_dispositions[0]
        changed = original.updated(hardness="SOFT")
        invalid = plan.updated(constraint_dispositions=(changed,) + plan.constraint_dispositions[1:])
        self.assertIn("E-SCHEMA-001", {item.code for item in validate_assembly(invalid).errors})
        rescoped = original.updated(status="RESCOPED", scope_map={"E": "expression:E"})
        valid = plan.updated(constraint_dispositions=(rescoped,) + plan.constraint_dispositions[1:])
        self.assertTrue(validate_assembly(valid).ok)
        excluded = original.updated(status="EXCLUDED")
        invalid = plan.updated(constraint_dispositions=(excluded,) + plan.constraint_dispositions[1:])
        self.assertFalse(validate_assembly(invalid).ok)
        replaced = original.updated(status="REPLACED", replacement_id="positive_E_v2")
        invalid = plan.updated(constraint_dispositions=(replaced,) + plan.constraint_dispositions[1:])
        self.assertFalse(validate_assembly(invalid).ok)
        replacement = expression_module().model.constraints[0].updated(
            id="positive_E_v2", provenance={"version": "2", "evidence": "synthetic replacement"},
        )
        replaced = replaced.updated(replacement=replacement)
        valid = plan.updated(constraint_dispositions=(replaced,) + plan.constraint_dispositions[1:])
        self.assertTrue(validate_assembly(valid).ok)
        wrong_hardness = replaced.updated(replacement=replacement.updated(hardness="SOFT"))
        invalid = plan.updated(constraint_dispositions=(wrong_hardness,) + plan.constraint_dispositions[1:])
        self.assertFalse(validate_assembly(invalid).ok)

    def test_selected_variant_requires_registered_approximation_and_preserves_parent_digest(self):
        base = expression_module()
        variant_model = base.model.updated(provenance=({"structure": "external-E"},))
        variant = ModuleVariantSpec("external-E", variant_model, base.ports, approximation_ref="freeze-E")
        expression = base.updated(variants=(variant,))
        selected = (ModuleSelection("expression", "1.0.0", "external-E"), selections()[1])
        with self.assertRaises(ContractError):
            basic_plan(modules=(expression, metabolic_module()), selections=selected)
        parent = basic_plan(modules=(expression, metabolic_module()))
        child = basic_plan(
            modules=(expression, metabolic_module()), selections=selected,
            approximations=(approximation(),), parent_plan_digest=parent.plan_digest,
        )
        self.assertEqual(child.parent_plan_digest, parent.plan_digest)
        self.assertNotEqual(child.plan_digest, parent.plan_digest)
        self.assertEqual(build_assembly_report(child, parent).parent_plan_digest, parent.plan_digest)


class StageBoundaryTests(unittest.TestCase):
    def test_public_e1_entry_points_return_real_models_and_derived_plans(self):
        from cytoweave.pathway_e1_examples import expression_metabolic_plan

        plan = expression_metabolic_plan()
        result = assemble_pathways(plan)
        child = derive_assembly(plan)
        self.assertIsInstance(result, cytoweave.AssemblyResult)
        self.assertEqual(result.plan, plan)
        self.assertIsNotNone(result.report.model_digest)
        self.assertIsInstance(child, cytoweave.AssemblyPlan)
        self.assertEqual(child.parent_plan_digest, plan.plan_digest)
        self.assertNotEqual(child.plan_digest, plan.plan_digest)


if __name__ == "__main__":
    unittest.main()
