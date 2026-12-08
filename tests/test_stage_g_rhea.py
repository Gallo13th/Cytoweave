"""Stage G1 Rhea four-state buffered ODE contract tests.

The tests pin four things: the Rhea structure mapping, the explicit buffered
cofactors, the independent synthetic kinetic overlays, and the preregistered
pyrimidine-conservation check.  No test asserts a biological rate, flux,
concentration or parameter estimate.
"""

from dataclasses import replace
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import cytoweave as cw
from cytoweave import stage_g_rhea as g1


FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "rhea_dme_metabolite_pathways"
SNAPSHOT = FIXTURE / "snapshot.json"
DIGEST = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()

STATE_ORDER = ("UMP", "UDP", "UTP", "UDP_glucose")
NAMESPACE = g1.G1_MODULE_ID


def qualified(*local_ids: str) -> tuple[str, ...]:
    return tuple(f"{NAMESPACE}:{item}" for item in local_ids)


def contract_codes(error: cw.ContractError) -> set[str]:
    return {item.code for item in error.report.errors}


class G1Case(unittest.TestCase):
    def assertContractCode(self, code, function, *args, **kwargs):
        with self.assertRaises(cw.ContractError) as caught:
            function(*args, **kwargs)
        self.assertIn(code, contract_codes(caught.exception))
        return caught.exception


class RheaStructureSliceTests(G1Case):
    @classmethod
    def setUpClass(cls):
        cls.projection = g1.load_g1_rhea_projection()
        cls.module = g1.g1_buffered_module(cls.projection)

    def test_projection_is_pinned_structure_and_enzyme_evidence_only(self):
        projection = self.projection
        self.assertEqual(projection.release, "2026_04")
        self.assertEqual(projection.snapshot_digest, g1.G1_SNAPSHOT_DIGEST)
        self.assertEqual(
            tuple(item.reaction_id for item in projection.reactions),
            ("RHEA:19890", "RHEA:24401", "RHEA:25099"),
        )
        self.assertEqual(
            projection.mapped_analytes, ("UMP", "UDP- glucose", "UTP", "UDP"),
        )
        self.assertEqual(
            projection.unmapped_analytes, ("GABA", "β-Alanine", "Xanthine", "Valine"),
        )
        for reaction in projection.reactions:
            self.assertEqual(len(reaction.enzymes), 1)
            self.assertEqual(reaction.enzymes[0].taxon_id, 7227)
            self.assertEqual(reaction.enzymes[0].catalyzed_reaction_id, reaction.master_id)
        self.assertTrue(projection.readiness["structure_ready"])
        self.assertTrue(projection.readiness["observation_mapping_ready"])
        for gate in ("simulation_ready", "fit_ready", "identify_ready"):
            self.assertFalse(projection.readiness[gate])

    def test_module_has_four_dynamic_states_and_three_rhea_channels(self):
        model = self.module.model
        self.assertEqual(model.state_order, STATE_ORDER)
        self.assertEqual(
            model.channel_order,
            ("UTP_to_UDP_glucose", "UMP_to_UDP", "UDP_to_UTP"),
        )
        channels = {item.id: item for item in model.channels}
        self.assertEqual(dict(channels["UTP_to_UDP_glucose"].reactants), {"UTP": 1})
        self.assertEqual(dict(channels["UTP_to_UDP_glucose"].products), {"UDP_glucose": 1})
        self.assertEqual(dict(channels["UMP_to_UDP"].reactants), {"UMP": 1})
        self.assertEqual(dict(channels["UMP_to_UDP"].products), {"UDP": 1})
        self.assertEqual(dict(channels["UDP_to_UTP"].reactants), {"UDP": 1})
        self.assertEqual(dict(channels["UDP_to_UTP"].products), {"UTP": 1})
        self.assertEqual(cw.validate_pathway_module(self.module).ok, True)

    def test_channel_evidence_retains_rhea_identity_without_kinetic_parameters(self):
        channels = {item.id: item for item in self.module.model.channels}
        transfer = channels["UTP_to_UDP_glucose"]
        evidence = transfer.evidence
        self.assertEqual(evidence["source"], "Rhea")
        self.assertEqual(evidence["reaction_id"], "RHEA:19890")
        self.assertEqual(evidence["master_id"], "RHEA:19889")
        self.assertEqual(evidence["rate_source"], "independent_synthetic_overlay")
        self.assertEqual(evidence["database_kinetic_parameters"], ())
        self.assertIn("glucose 1-phosphate", evidence["equation"])
        self.assertEqual(
            tuple(enzyme["accession"] for enzyme in evidence["enzymes"]), ("Q9VSW2",),
        )
        for reaction_id, accession in (
            ("UMP_to_UDP", "Q9VBI2"), ("UDP_to_UTP", "Q9VY27"),
        ):
            self.assertEqual(
                channels[reaction_id].evidence["enzymes"][0]["accession"], accession,
            )

    def test_entities_keep_exact_chebi_identities(self):
        entities = {item.id: item for item in self.module.model.entities}
        expected = {
            "UMP": "CHEBI:57865",
            "UDP": "CHEBI:58223",
            "UTP": "CHEBI:46398",
            "UDP_glucose": "CHEBI:58885",
        }
        for state_id, chebi in expected.items():
            entity = entities[state_id]
            self.assertEqual(entity.kind, "metabolite")
            self.assertEqual(entity.metadata["external_ids"]["chebi"], chebi)
            self.assertEqual(entity.metadata["slice_role"], "dynamic_state")

    def test_replay_digests_are_deterministic(self):
        first = g1.g1_assembly(self.projection)
        second = g1.g1_assembly(self.projection)
        self.assertEqual(first.module_digest, second.module_digest)
        self.assertEqual(first.plan_digest, second.plan_digest)
        self.assertEqual(first.model_digest, second.model_digest)
        self.assertEqual(
            first.module.entity_map_ref["projection_digest"],
            self.projection.projection_digest,
        )
        self.assertEqual(
            first.module.entity_map_ref["snapshot_digest"], g1.G1_SNAPSHOT_DIGEST,
        )

    def test_pinned_bytes_cannot_change_under_g1(self):
        with tempfile.TemporaryDirectory(prefix="g1-rhea-") as temporary:
            target = Path(temporary) / FIXTURE.name
            shutil.copytree(FIXTURE, target)
            changed = target / "snapshot.json"
            changed.write_bytes(changed.read_bytes() + b"\n")
            self.assertContractCode(
                "E-SOURCE-001", g1.load_g1_rhea_projection, changed,
            )

    def test_default_fixture_path_is_the_contract_fixture(self):
        self.assertEqual(g1.default_g1_rhea_snapshot_path(), SNAPSHOT)
        self.assertEqual(DIGEST, g1.G1_SNAPSHOT_DIGEST)


class BufferedSpeciesTests(G1Case):
    @classmethod
    def setUpClass(cls):
        cls.projection = g1.load_g1_rhea_projection()
        cls.species = g1.g1_buffered_species(cls.projection)
        cls.module = g1.g1_buffered_module(cls.projection)
        cls.slice = g1.g1_assembly(cls.projection)

    def test_exactly_five_explicit_buffered_species(self):
        self.assertEqual(
            tuple(item.species_id for item in self.species),
            ("ATP", "ADP", "glucose_1_phosphate", "diphosphate", "proton"),
        )
        self.assertEqual(
            tuple(item.chebi_id for item in self.species),
            (
                "CHEBI:30616", "CHEBI:456216", "CHEBI:58601",
                "CHEBI:33019", "CHEBI:15378",
            ),
        )
        by_id = {item.species_id: item for item in self.species}
        self.assertEqual(by_id["ATP"].reaction_ids, ("RHEA:24401", "RHEA:25099"))
        self.assertEqual(by_id["ATP"].reaction_roles, ("RHEA:24401:reactant", "RHEA:25099:reactant"))
        self.assertEqual(by_id["ADP"].reaction_roles, ("RHEA:24401:product", "RHEA:25099:product"))
        self.assertEqual(by_id["glucose_1_phosphate"].reaction_ids, ("RHEA:19890",))
        self.assertEqual(by_id["diphosphate"].reaction_roles, ("RHEA:19890:product",))
        self.assertEqual(by_id["proton"].reaction_roles, ("RHEA:19890:reactant",))
        for item in self.species:
            self.assertEqual(item.unit, "1")
            self.assertTrue(all(value == 1 for value in item.coefficients.values()))

    def test_buffers_are_declared_external_variables_not_dynamic_states(self):
        variables = {item.id: item for item in self.module.model.variables}
        self.assertEqual(tuple(self.module.model.state_order), STATE_ORDER)
        for item in self.species:
            self.assertIn(item.species_id, variables)
            self.assertEqual(variables[item.species_id].role, "external")
            self.assertNotIn(item.species_id, self.module.model.state_order)
            self.assertEqual(variables[item.species_id].unit, "1")
            self.assertEqual(variables[item.species_id].domain, "nonnegative_real")

    def test_each_buffer_has_a_required_port_and_fixed_parameter_closure(self):
        ports = {item.port_id: item for item in self.module.ports}
        closures = {item.closure_id: item for item in self.slice.plan.closures}
        approximations = {item.id: item for item in self.slice.approximations}
        self.assertEqual(len(ports), len(self.species))
        self.assertEqual(len(closures), len(self.species))
        self.assertEqual(len(approximations), len(self.species))
        for item in self.species:
            port = ports[f"buffer-{item.species_id}"]
            self.assertEqual(port.role.value, "acceptor")
            self.assertEqual(port.semantics.value, "state")
            self.assertEqual(port.closure.value, "required")
            self.assertEqual(port.variable_refs, (item.species_id,))
            closure = closures[f"close-buffer-{item.species_id}"]
            self.assertEqual(closure.mode.value, "fixed_parameter")
            self.assertEqual(closure.approximation_ref, item.approximation_id)
            self.assertEqual(closure.value_or_input_ref["value"], 1.0)
            record = approximations[item.approximation_id]
            self.assertEqual(tuple(record.dropped_terms), (f"d[{item.species_id}]/dt",))
            self.assertIn("synthetic", record.validity_domain)
            self.assertIn(item.chebi_id, record.assumptions[0])

    def test_assembled_ode_keeps_reactant_buffers_as_named_constants(self):
        model = self.slice.model
        self.assertEqual(model.state_order, qualified(*STATE_ORDER))
        for item in self.species:
            self.assertNotIn(f"{NAMESPACE}:{item.species_id}", model.state_order)
        channels = {item.id: item for item in model.channels}
        transfer = channels[f"{NAMESPACE}:UTP_to_UDP_glucose"]
        constants = {
            node.id: node for node in transfer.rate_dag.nodes if node.op == "constant"
        }
        self.assertEqual(set(constants), {"proton", "glucose_1_phosphate"})
        for node in constants.values():
            self.assertEqual(node.params["value"], 1.0)
            self.assertIn("closure_id", node.metadata)
        for channel_id in ("UMP_to_UDP", "UDP_to_UTP"):
            channel = channels[f"{NAMESPACE}:{channel_id}"]
            atp = [node for node in channel.rate_dag.nodes if node.id == "ATP"]
            self.assertEqual(len(atp), 1)
            self.assertEqual(atp[0].op, "constant")
            self.assertEqual(atp[0].params["value"], 1.0)
        closure_ids = {binding["closure_id"] for binding in model.port_bindings}
        self.assertEqual(
            closure_ids,
            {f"close-buffer-{item.species_id}" for item in self.species},
        )
        self.assertEqual(
            tuple(self.slice.assembly.report.approximations),
            tuple(f"fixed-buffer-{item.species_id}" for item in self.species),
        )
        self.assertEqual(self.slice.assembly.report.open_ports, ())

    def test_custom_buffer_levels_change_constants_not_structure(self):
        levels = dict(g1.declared_buffer_levels())
        levels["ATP"] = 2.5
        custom = g1.g1_assembly(self.projection, buffer_levels=levels)
        self.assertEqual(custom.model.state_order, self.slice.model.state_order)
        self.assertEqual(custom.model.channel_order, self.slice.model.channel_order)
        self.assertNotEqual(custom.model_digest, self.slice.model_digest)
        closure = next(
            item for item in custom.model.port_bindings if item["closure_id"] == "close-buffer-ATP"
        )
        self.assertEqual(closure["value_or_input_ref"]["value"], 2.5)
        channel = next(
            item for item in custom.model.channels if item.id.endswith("UMP_to_UDP")
        )
        atp = next(node for node in channel.rate_dag.nodes if node.id == "ATP")
        self.assertEqual(atp.params["value"], 2.5)

    def test_negative_or_incomplete_buffer_levels_are_rejected(self):
        negative = dict(g1.declared_buffer_levels())
        negative["ATP"] = -0.5
        self.assertContractCode(
            "E-STATE-001", g1.g1_assembly, self.projection, buffer_levels=negative,
        )
        incomplete = dict(g1.declared_buffer_levels())
        del incomplete["diphosphate"]
        self.assertContractCode(
            "E-SCHEMA-001", g1.g1_assembly, self.projection, buffer_levels=incomplete,
        )

    def test_missing_buffer_closure_or_approximation_is_blocked(self):
        module = self.module
        approximations = g1.g1_buffer_approximations(self.species)
        closures = g1.g1_buffer_closures(self.species)
        selection = (cw.ModuleSelection(module.module_id, module.module_version),)
        self.assertContractCode(
            "E-REF-001", cw.plan_assembly,
            modules=(module,),
            context=g1.g1_context(self.projection),
            focus=g1.g1_focus(self.projection),
            selections=selection,
            closures=closures[:-1],
            approximations=approximations,
        )
        stripped = (replace(closures[0], approximation_ref=None),) + closures[1:]
        self.assertContractCode(
            "E-APPROX-001", cw.plan_assembly,
            modules=(module,),
            context=g1.g1_context(self.projection),
            focus=g1.g1_focus(self.projection),
            selections=selection,
            closures=stripped,
            approximations=approximations,
        )


class KineticOverlayTests(G1Case):
    @classmethod
    def setUpClass(cls):
        cls.projection = g1.load_g1_rhea_projection()
        cls.slice = g1.g1_assembly(cls.projection)
        cls.overlays = g1.g1_kinetic_overlays(cls.projection)

    def test_one_independent_synthetic_overlay_per_selected_reaction(self):
        self.assertEqual(len(self.overlays), len(self.projection.reactions))
        self.assertEqual(
            tuple(item.reaction_id for item in self.overlays),
            tuple(item.reaction_id for item in self.projection.reactions),
        )
        self.assertEqual(len({item.overlay_id for item in self.overlays}), 3)
        parameter_ids = {
            item.parameters[0].id for item in self.overlays
        }
        self.assertEqual(len(parameter_ids), 3)
        for overlay in self.overlays:
            self.assertEqual(overlay.evidence.evidence_level, "synthetic_kinetic_assumption")
            self.assertIn("no kcat", overlay.evidence.statement)
            self.assertIn("No biological kinetic validity", overlay.assumption)
            parameter = overlay.parameters[0]
            self.assertFalse(parameter.trainable)
            self.assertIsNone(parameter.prior)
            self.assertEqual(parameter.bounds, (0.0, None))
            self.assertEqual(parameter.unit, "1/s")

    def test_overlays_use_only_reactants_and_declared_parameters(self):
        for overlay in self.overlays:
            dag = overlay.rate_dag
            self.assertEqual(
                {node.op for node in dag.nodes} - {"state", "parameter", "mul"}, set(),
            )
            output = dag.output_node
            self.assertEqual(output.op, "mul")
            self.assertEqual(output.unit, "1/s")
            state_names = {
                node.params["name"] for node in dag.nodes if node.op == "state"
            }
            parameter_names = {
                node.params["name"] for node in dag.nodes if node.op == "parameter"
            }
            self.assertEqual(parameter_names, {overlay.parameters[0].id})
            reaction = next(
                item for item in self.projection.reactions
                if item.reaction_id == overlay.reaction_id
            )
            mapped = self.projection.canonical_by_chebi
            expected = set()
            for participant in reaction.reactants:
                if participant.chebi_id in mapped:
                    expected.add(dict(g1.G1_STATE_IDS)[mapped[participant.chebi_id]])
                else:
                    expected.add(dict(g1.G1_BUFFER_IDS)[participant.chebi_id])
            self.assertEqual(state_names, expected)
            self.assertEqual(output.dependencies[0], overlay.parameters[0].id)

    def test_database_contributes_no_default_rate(self):
        self.assertContractCode("E-REF-001", g1.g1_problem, self.slice)
        bindings = dict(g1.declared_rate_bindings(self.slice))
        self.assertEqual(
            set(bindings), {item.id for item in self.slice.model.parameters},
        )
        for parameter in self.slice.model.parameters:
            local = parameter.id.rsplit(":", 1)[-1]
            self.assertEqual(bindings[parameter.id], g1.G1_DECLARED_RATE_VALUES[local])
        self.assertEqual(
            self.slice.module.validation["database_kinetic_parameters"], (),
        )
        self.assertTrue(any("no kcat" in item.statement for item in self.slice.module.evidence))
        partial = dict(bindings)
        partial.pop(next(iter(partial)))
        self.assertContractCode(
            "E-SCHEMA-001", g1.g1_problem, self.slice, rate_bindings=partial,
        )

    def test_overlay_coverage_duplicates_and_versions_are_gated(self):
        self.assertContractCode(
            "E-REF-001", g1.validate_g1_kinetic_overlays,
            self.projection, self.overlays[:-1],
        )
        self.assertContractCode(
            "E-SOURCE-003", g1.validate_g1_kinetic_overlays,
            self.projection, (self.overlays[0],) + self.overlays,
        )
        self.assertContractCode(
            "E-SOURCE-002", g1.validate_g1_kinetic_overlays,
            self.projection, (replace(self.overlays[0], reaction_version="other"),) + self.overlays[1:],
        )

    def test_numeric_rate_constant_is_rejected(self):
        numeric = cw.RateDAG((cw.constant("k", 1.0, unit="1/s"),), "k")
        bad = (replace(self.overlays[0], rate_dag=numeric),) + self.overlays[1:]
        self.assertContractCode(
            "E-CAP-001", g1.validate_g1_kinetic_overlays, self.projection, bad,
        )


class ConservationTests(G1Case):
    @classmethod
    def setUpClass(cls):
        cls.projection = g1.load_g1_rhea_projection()
        cls.slice = g1.g1_assembly(cls.projection)
        cls.demo = g1.run_g1_rhea_demonstration()

    def test_declared_pyrimidine_certificate_is_structurally_exact(self):
        self.assertEqual(g1.g1_conservation_matrix(self.projection), ((1.0, 1.0, 1.0, 1.0),))
        constraint = next(
            item for item in self.slice.model.constraints
            if item.kind == "linear_conservation"
        )
        self.assertEqual(constraint.hardness.value, "HARD")
        self.assertEqual(
            tuple(tuple(row) for row in constraint.semantics["C"]), ((1.0, 1.0, 1.0, 1.0),),
        )
        self.assertEqual(
            dict(constraint.tolerance), dict(g1.G1_CONSERVATION_TOLERANCE),
        )
        self.assertEqual(
            self.slice.assembly.report.certificate_statuses[
                f"{NAMESPACE}:pyrimidine_conservation"
            ],
            cw.TestStatus.PASS,
        )
        check = next(
            item for item in self.slice.assembly.report.checks
            if item.check_id == "PE-CONSERVATION-REVALIDATION"
        )
        self.assertEqual(check.status, cw.TestStatus.PASS)

    def test_nonconserving_stoichiometry_is_blocked(self):
        records = list(self.projection.reactions)
        changed_products = tuple(
            replace(participant, coefficient=2)
            if participant.chebi_id == "CHEBI:58223"
            else participant
            for participant in records[1].products
        )
        changed = replace(self.projection, reactions=(
            records[0],
            replace(records[1], products=changed_products),
            records[2],
        ))
        self.assertContractCode("E-CONSERV-001", g1.g1_conservation_matrix, changed)
        self.assertContractCode("E-CONSERV-001", g1.g1_assembly, changed)

    def test_simulated_drift_stays_within_preregistered_tolerance(self):
        check = self.demo.check
        self.assertEqual(check.constraint_id, f"{NAMESPACE}:pyrimidine_conservation")
        self.assertIs(check.status, cw.TestStatus.PASS)
        self.assertTrue(check.passed)
        self.assertIs(check.constraint_status, cw.TestStatus.PASS)
        self.assertIs(check.positivity_status, cw.TestStatus.PASS)
        self.assertTrue(check.hard_report_valid)
        self.assertEqual(check.structural_max, 0.0)
        self.assertLessEqual(check.max_absolute_drift, g1.G1_CONSERVATION_MAX_DRIFT)
        self.assertLessEqual(check.max_relative_drift, 1.0e-9)
        self.assertAlmostEqual(check.initial_total, check.terminal_total, places=12)
        self.assertEqual(check.n_times, g1.G1_DEFAULT_OUTPUT_SLICES)
        self.assertEqual(len(check.trajectory_totals), g1.G1_DEFAULT_OUTPUT_SLICES)
        np.testing.assert_allclose(
            check.trajectory_totals, check.initial_total, rtol=0.0, atol=1e-9,
        )

    def test_drift_above_tolerance_is_a_failure_not_a_penalty(self):
        compiled = cw.compile(self.demo.problem, "ODE")
        drifting = {
            "times": (0.0, 1.0),
            "states": ((1.0, 0.1, 0.1, 0.0), (0.5, 0.1, 0.1, 0.1)),
        }
        check = g1.g1_conservation_check(compiled, drifting)
        self.assertIs(check.status, cw.TestStatus.FAIL)
        self.assertFalse(check.passed)
        self.assertIs(check.constraint_status, cw.TestStatus.FAIL)
        self.assertGreater(check.max_absolute_drift, check.allowed_drift)
        self.assertAlmostEqual(check.max_absolute_drift, 0.4, places=12)

    def test_invalid_drift_tolerance_is_rejected(self):
        compiled = cw.compile(self.demo.problem, "ODE")
        for value in (0.0, -1.0, float("nan")):
            with self.subTest(value=value), self.assertRaises(cw.ContractError):
                g1.g1_conservation_check(compiled, self.demo.result, allowed_drift=value)


class DemonstrationTests(G1Case):
    @classmethod
    def setUpClass(cls):
        cls.demo = g1.run_g1_rhea_demonstration()

    def test_four_state_ode_runs_and_conserves_total_pyrimidine(self):
        result = self.demo.result
        self.assertEqual(result.states.shape, (g1.G1_DEFAULT_OUTPUT_SLICES, 4))
        self.assertEqual(tuple(result.state_axis), qualified(*STATE_ORDER))
        self.assertAlmostEqual(float(result.time[0]), 0.0, places=12)
        self.assertAlmostEqual(
            float(result.time[-1]), g1.G1_DEFAULT_TIME_SPAN[1], places=12,
        )
        self.assertGreaterEqual(float(np.min(result.states)), 0.0)
        total = np.sum(result.states, axis=1)
        np.testing.assert_allclose(total, total[0], rtol=0.0, atol=1e-9)
        start = result.states[0]
        terminal = result.states[-1]
        self.assertLess(terminal[0], start[0])          # UMP is consumed
        self.assertGreater(terminal[3], start[3])       # UDP-glucose accumulates
        self.assertGreater(terminal[3], 0.99 * float(total[0]))
        self.assertLess(terminal[0], 0.01 * float(total[0]))

    def test_rate_bindings_are_arbitrary_declared_demonstration_values(self):
        self.assertEqual(
            self.demo.rate_binding_role, "arbitrary_declared_demonstration",
        )
        self.assertEqual(
            dict(self.demo.rate_bindings),
            dict(g1.declared_rate_bindings(self.demo.slice)),
        )
        self.assertFalse(self.demo.problem.context["real_kinetics_claimed"])
        self.assertEqual(
            self.demo.problem.context["data_role"], "synthetic_structural_demonstration",
        )
        provenance = self.demo.slice.module.model.provenance[0]
        self.assertEqual(provenance["database_kinetic_parameters"], ())
        self.assertEqual(provenance["rate_source"], "independent_synthetic_overlays")
        self.assertFalse(provenance["real_kinetics_claimed"])
        self.assertFalse(provenance["calibrated"])
        self.assertEqual(
            self.demo.slice.assembly.model.provenance[0]["operation"], "assemble_pathways",
        )
        self.assertEqual(self.demo.problem.scheduled_events, ())
        self.assertEqual(self.demo.problem.boundary, {})
        self.assertEqual(self.demo.problem.inputs, {})
        self.assertEqual(self.demo.problem.model.observations, ())
        self.assertEqual(self.demo.problem.model.interventions, ())

    def test_readiness_keeps_real_kinetics_fit_and_identify_closed(self):
        readiness = dict(self.demo.readiness)
        for flag in ("structure_ready", "observation_mapping_ready", "kinetic_overlay_complete",
                     "buffered_species_explicit", "conservation_structural", "ode_assembled",
                     "synthetic_ode_executable", "synthetic_ode_executed",
                     "conservation_demonstrated"):
            self.assertTrue(readiness[flag], flag)
        for flag in ("simulation_ready", "fit_ready", "identify_ready", "real_kinetics_claimed"):
            self.assertFalse(readiness[flag], flag)
        self.assertEqual(self.demo.declared_claims, g1.G1_DECLARED_CLAIMS)
        self.assertEqual(self.demo.disabled_claims, g1.G1_DISABLED_CLAIMS)

    def test_custom_initial_condition_and_time_span_replay(self):
        custom = g1.run_g1_rhea_demonstration(
            initial={"UMP": 0.5, "UDP": 0.2, "UTP": 0.3, "UDP_glucose": 0.0},
            time_span=(0.0, 10.0),
            output_grid=tuple(np.linspace(0.0, 10.0, 21)),
        )
        self.assertEqual(custom.result.states.shape, (21, 4))
        self.assertAlmostEqual(custom.check.initial_total, 1.0, places=12)
        self.assertTrue(custom.check.passed)
        np.testing.assert_allclose(
            np.sum(custom.result.states, axis=1), 1.0, rtol=0.0, atol=1e-9,
        )
        replay = g1.run_g1_rhea_demonstration()
        self.assertEqual(replay.check.trajectory_totals, self.demo.check.trajectory_totals)
        np.testing.assert_array_equal(replay.result.states, self.demo.result.states)

    def test_problem_declaration_gates_initial_values(self):
        bindings = g1.declared_rate_bindings(self.demo.slice)
        self.assertContractCode(
            "E-SCHEMA-001", g1.g1_problem, self.demo.slice,
            rate_bindings=bindings, initial={"UMP": 1.0},
        )
        self.assertContractCode(
            "E-SCHEMA-001", g1.g1_problem, self.demo.slice,
            rate_bindings=bindings,
            initial={"UMP": 1.0, "UDP": 0.1, "UTP": 0.1, "UDP_glucose": 0.0, "ATP": 1.0},
        )
        self.assertContractCode(
            "E-STATE-001", g1.g1_problem, self.demo.slice,
            rate_bindings=bindings,
            initial={"UMP": 1.0, "UDP": -0.1, "UTP": 0.1, "UDP_glucose": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
