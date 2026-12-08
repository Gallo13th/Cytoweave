"""Acceptance tests for immutable compilation and reaction-derived backends."""

from dataclasses import FrozenInstanceError, replace
import unittest

import numpy as np

from cytoweave.backends import (
    CompiledProblem,
    EnsembleResult,
    IncompleteResult,
    SensitivityResult,
    SimulationResult,
    UNDETERMINED_UNIT,
    backend_capability,
    compile,
    diffusion,
    drift,
    drift_jacobian,
    noise_matrix,
    simulate,
    validate_compilation,
)
from cytoweave.errors import ContractError
from cytoweave.examples import delayed_decay_problem
from cytoweave.specs import Capability, validate_problem
from cytoweave.rates import RateDAG, RateNode, mass_action
from cytoweave.stage_d_examples import diffusion_field_problem
from cytoweave.specs import (
    ApproximationRecord,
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


def birth_death_problem(
    *, x0=2, k=2.0, gamma=0.5, time_span=(0.0, 2.0),
    output_grid=(0.0, 0.5, 1.0, 2.0), approximations=(), scheduled_events=(),
):
    model = ModelSpec(
        entities=(EntitySpec("cell", "cell_type"),),
        variables=(VariableSpec(
            "X", "cell", "state", "core", (), (), "molecule", "nonnegative_integer",
        ),),
        parameters=(
            ParameterSpec("k", "1/s", "nonnegative", bounds=(0, None)),
            ParameterSpec("gamma", "1/s", "nonnegative", bounds=(0, None)),
        ),
        channels=(
            ReactionSpec("birth", {}, {"X": 1}, mass_action("birth_rate", {}, "k")),
            ReactionSpec("death", {"X": 1}, {}, mass_action("death_rate", {"X": 1}, "gamma")),
        ),
        state_order=("X",), channel_order=("birth", "death"),
    )
    return ProblemSpec(
        model=model, parameter_bindings={"k": k, "gamma": gamma},
        initial=StateInitial({"X": x0}), time_span=time_span, boundary={}, inputs={}, context={},
        scheduled_events=scheduled_events, approximations=approximations, output_grid=output_grid,
    )


def volume_record(omega=10.0):
    return ApproximationRecord(
        id="count_to_concentration", source_model="birth_death_count", source_level="CME",
        target_level="CLE", assumptions=("large_count", "smooth_continuous_extension"),
        dropped_terms=("higher_order_jump_moments",), validity_domain={"finite_time": True},
        tolerance={"weak": 0.05}, scaling={"state": "x=X/Omega"},
        rate_parameter_map={}, volume=omega,
    )


class CapabilityAndCompilationTests(unittest.TestCase):
    def test_machine_readable_capabilities(self):
        ode = backend_capability("ODE")
        ssa = backend_capability("SSA")
        cle = backend_capability("CLE")
        self.assertEqual(ode.supports_exact_jump.value, "unsupported")
        self.assertEqual(ssa.supports_exact_jump.value, "native")
        self.assertEqual(ssa.supports_time_dependent_rates.value, "unsupported")
        self.assertEqual(cle.supports_ito.value, "native")
        self.assertEqual(cle.supports_sensitivity.value, "unsupported")

    def test_unsupported_semantic_backends_are_rejected(self):
        problem = birth_death_problem()
        for backend in ("DAE", "CME", "FPE", "PDE", "SDE"):
            with self.subTest(backend=backend):
                report = validate_compilation(problem, backend)
                self.assertFalse(report.ok)
                self.assertIn("E-CAP-001", {item.code for item in report.errors})
                with self.assertRaises(ContractError):
                    compile(problem, backend)

    def test_time_dependent_ssa_is_rejected(self):
        problem = birth_death_problem()
        time_dag = RateDAG((RateNode("physical_time", "time"),), "physical_time")
        model = problem.model.updated(channels=(
            problem.model.channels[0].updated(rate_dag=time_dag), problem.model.channels[1],
        ))
        timed = problem.updated(model=model)
        report = validate_compilation(timed, "SSA")
        self.assertFalse(report.ok)
        self.assertTrue(any(item.code == "E-CAP-001" and "time" in item.path for item in report.errors))
        with self.assertRaises(ContractError):
            compile(timed, "SSA")

    def test_cle_output_grid_must_match_fixed_step(self):
        problem = birth_death_problem(time_span=(0.0, 1.0), output_grid=(0.0, 0.25, 1.0))
        report = validate_compilation(problem, "CLE", {"dt": 0.1})
        self.assertFalse(report.ok)
        self.assertIn("E-TIME-002", {item.code for item in report.errors})

    def test_compilation_revalidates_problem_and_bindings(self):
        # ProblemSpec is immutable, so a missing binding is made through its
        # functional update rather than by mutating a valid compiled object.
        problem = birth_death_problem()
        bad = problem.updated(parameter_bindings={"k": 2.0})
        self.assertFalse(validate_compilation(bad, "ODE").ok)
        with self.assertRaises(ContractError):
            compile(bad, "ODE")


class ODEAndSharedCoreTests(unittest.TestCase):
    def test_birth_death_ode_matches_analytic_solution(self):
        problem = birth_death_problem()
        result = simulate(compile(problem, "ODE"))
        self.assertIsInstance(result, SimulationResult)
        t = result.time
        expected = 4.0 + (2.0 - 4.0) * np.exp(-0.5 * t)
        np.testing.assert_allclose(result.states[:, 0], expected, rtol=2e-6, atol=2e-7)
        self.assertEqual(result.kind, "trajectory")
        self.assertEqual(result.axes, ("time", "state"))

    def test_ode_cle_drift_and_diffusion_share_one_reaction_core(self):
        problem = birth_death_problem(time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 1.0))
        ode = compile(problem, "ODE")
        cle = compile(problem, "CLE", {"dt": 0.1})
        x = np.array([4.0])
        np.testing.assert_allclose(drift(ode, x, 0.0), drift(cle, x, 0.0))
        np.testing.assert_allclose(drift(ode, x, 0.0), [0.0])
        np.testing.assert_allclose(drift_jacobian(ode, x, 0.0), [[-0.5]])
        g = noise_matrix(cle, x, 0.0)
        np.testing.assert_allclose(g, [[np.sqrt(2.0), -np.sqrt(2.0)]])
        # D_qv = S diag(a) S.T = GG.T, with no extra FPE factor of one half.
        np.testing.assert_allclose(diffusion(cle, x, 0.0), [[4.0]])
        np.testing.assert_allclose(diffusion(cle, x, 0.0), g @ g.T)

    def test_volume_scaling_uses_a_omega_x_and_divides_g_by_omega(self):
        problem = birth_death_problem(
            time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 1.0),
            approximations=(volume_record(10.0),),
        )
        cle = compile(problem, "CLE", {"dt": 0.1})
        x = np.array([0.4])  # X = Omega*x = 4
        np.testing.assert_allclose(drift(cle, x, 0.0), [0.0])
        np.testing.assert_allclose(noise_matrix(cle, x, 0.0), [[np.sqrt(2.0) / 10.0, -np.sqrt(2.0) / 10.0]])
        np.testing.assert_allclose(diffusion(cle, x, 0.0), [[4.0 / 100.0]])
        np.testing.assert_allclose(drift_jacobian(cle, x, 0.0), [[-0.5]])

    def test_wrappers_reject_different_theta(self):
        compiled = compile(birth_death_problem(), "ODE")
        with self.assertRaises(ContractError):
            drift(compiled, [2.0], 0.0, theta={"k": 100.0, "gamma": 0.5})
        np.testing.assert_allclose(
            drift(compiled, [2.0], 0.0, theta={"k": 2.0, "gamma": 0.5}), [1.0],
        )


class SSATests(unittest.TestCase):
    def setUp(self):
        self.problem = birth_death_problem(time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 0.5, 1.0))
        self.compiled = compile(self.problem, "SSA")

    def test_ssa_is_integer_nonnegative_and_fixed_seed_replays(self):
        first = simulate(self.compiled, rng=12345)
        second = simulate(self.compiled, rng=12345)
        self.assertIsInstance(first, SimulationResult)
        self.assertTrue(np.issubdtype(first.states.dtype, np.integer))
        self.assertTrue(np.all(first.states >= 0))
        np.testing.assert_array_equal(first.states, second.states)
        self.assertEqual(first.event_log, second.event_log)
        self.assertEqual(first.rng_metadata["entropy"], 12345)
        self.assertEqual(first.rng_metadata["algorithm"], "PCG64")

    def test_absorbing_zero_total_propensity_remains_inactive(self):
        problem = birth_death_problem(x0=0, k=0.0, gamma=0.5)
        result = simulate(compile(problem, "SSA"), rng=4)
        np.testing.assert_array_equal(result.states[:, 0], np.zeros(len(problem.output_grid), dtype=int))

    def test_ensemble_members_use_replayable_spawned_substreams(self):
        first = simulate(self.compiled, rng=987, ensemble_size=4)
        second = simulate(self.compiled, rng=987, ensemble_size=4)
        self.assertIsInstance(first, EnsembleResult)
        self.assertEqual(first.states.shape, (4, 4, 1))
        self.assertEqual(first.member_ids, (0, 1, 2, 3))
        np.testing.assert_array_equal(first.states, second.states)
        self.assertEqual(first.rng_metadata["substreams"], second.rng_metadata["substreams"])
        for index, member in enumerate(first.members):
            self.assertEqual(member.rng_metadata["member_id"], index)
            self.assertEqual(member.rng_metadata["member_spawn_key"], (index,))

    def test_invalid_ensemble_and_sensitivities_are_rejected(self):
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ContractError):
                simulate(self.compiled, ensemble_size=size)
        with self.assertRaises(ContractError):
            simulate(self.compiled, sensitivities=True)


class CLEBoundaryTests(unittest.TestCase):
    def test_cle_domain_exit_is_not_silently_clipped(self):
        problem = birth_death_problem(
            x0=1, k=0.0, gamma=100.0, time_span=(0.0, 1.0), output_grid=(0.0, 1.0),
        )
        result = simulate(compile(problem, "CLE", {"dt": 1.0}), rng=0)
        self.assertIsInstance(result, IncompleteResult)
        self.assertEqual(result.kind, "incomplete")
        self.assertIn("E-STATE-001", {item.code for item in result.diagnostics})
        self.assertTrue(np.all(result.states >= 0))
        np.testing.assert_array_equal(result.states, [[1.0]])


class ImmutabilityAndSimulationInterfaceTests(unittest.TestCase):
    def test_compiled_recipe_and_result_arrays_are_immutable(self):
        compiled = compile(birth_death_problem(), "ODE")
        self.assertIsInstance(compiled, CompiledProblem)
        with self.assertRaises(FrozenInstanceError):
            compiled.backend = "SSA"
        with self.assertRaises((AttributeError, TypeError)):
            compiled.solver["rtol"] = 1.0
        with self.assertRaises(FrozenInstanceError):
            compiled.output_grid = (0.0,)
        result = simulate(compiled)
        self.assertFalse(result.time.flags.writeable)
        self.assertFalse(result.states.flags.writeable)
        with self.assertRaises(ValueError):
            result.states[0, 0] = 99
        with self.assertRaises(FrozenInstanceError):
            result.kind = "other"

    def test_simulate_accepts_no_temporary_initial_or_intervention(self):
        compiled = compile(birth_death_problem(), "ODE")
        with self.assertRaises(TypeError):
            simulate(compiled, x0=[100])
        with self.assertRaises(TypeError):
            simulate(compiled, intervention="zero_birth")
        with self.assertRaises(TypeError):
            simulate(compiled, theta={"k": 100.0})


if __name__ == "__main__":
    unittest.main()


class UnitBearingBindingTests(unittest.TestCase):
    """A unit-bearing binding must be converted to the declared parameter unit."""

    def test_unit_bearing_binding_matches_the_declared_unit(self):
        declared = birth_death_problem(
            x0=0, k=1.0, gamma=0.0, time_span=(0.0, 1.0), output_grid=(0.0, 0.5, 1.0),
        )
        supplied = birth_death_problem(
            x0=0, k={"value": 60.0, "unit": "1/min"}, gamma=0.0,
            time_span=(0.0, 1.0), output_grid=(0.0, 0.5, 1.0),
        )
        declared_compiled = compile(declared, "ODE")
        supplied_compiled = compile(supplied, "ODE")

        np.testing.assert_allclose(drift(supplied_compiled, np.array([0.0]), 0.0), [1.0])
        np.testing.assert_allclose(
            drift(supplied_compiled, np.array([0.0]), 0.0),
            drift(declared_compiled, np.array([0.0]), 0.0),
        )
        supplied_result = simulate(supplied_compiled)
        declared_result = simulate(declared_compiled)
        np.testing.assert_allclose(supplied_result.states, declared_result.states, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(supplied_result.states[-1, 0], 1.0, rtol=1e-6)

    def test_bounds_and_domain_use_the_converted_value(self):
        base = birth_death_problem(k=1.0, gamma=0.5)
        bounded = base.updated(model=base.model.updated(parameters=(
            base.model.parameters[0].updated(bounds=(0.0, 10.0)),
            base.model.parameters[1],
        )))
        inside = bounded.updated(parameter_bindings={"k": {"value": 600.0, "unit": "1/min"}, "gamma": 0.5})
        outside = bounded.updated(parameter_bindings={"k": {"value": 601.0, "unit": "1/min"}, "gamma": 0.5})

        self.assertTrue(validate_compilation(inside, "ODE").ok)
        report = validate_compilation(outside, "ODE")
        self.assertFalse(report.ok)
        self.assertIn("E-STATE-001", {item.code for item in report.errors})

    def test_incompatible_binding_unit_is_rejected(self):
        problem = birth_death_problem(k={"value": 1.0, "unit": "mM"}, gamma=0.5)
        report = validate_compilation(problem, "ODE")
        self.assertFalse(report.ok)
        self.assertIn("E-UNIT-001", {item.code for item in report.errors})


class ScheduledEventConsumptionTests(unittest.TestCase):
    """Each scheduled event ID must execute exactly once, at any time origin."""

    def _event_problem(self, origin: float):
        directive = InterventionDirective(
            stage="event",
            spec_ref="a2-single-event",
            resolved_targets=(("variable", "X"),),
            operator="add",
            value=1,
            unit="molecule",
            time=origin + 0.5,
            order=0,
        )
        return birth_death_problem(
            x0=2, k=0.0, gamma=0.0,
            time_span=(origin, origin + 2.0),
            output_grid=(origin, origin + 0.25, origin + 0.5, origin + 2.0),
            scheduled_events=(ScheduledEvent(directive),),
        )

    def test_event_executes_once_and_keeps_left_and_right_limits(self):
        for origin in (0.0, 1.0e12):
            with self.subTest(origin=origin):
                compiled = compile(self._event_problem(origin), "ODE")
                result = simulate(compiled)
                np.testing.assert_allclose(result.states[:, 0], [2.0, 2.0, 3.0, 3.0])
                self.assertEqual(len(result.event_log), 1)
                self.assertEqual(result.event_log[0]["event_index"], 0)

    def test_origin_shift_does_not_change_the_event_count(self):
        zero = simulate(compile(self._event_problem(0.0), "ODE"))
        shifted = simulate(compile(self._event_problem(1.0e12), "ODE"))
        self.assertEqual(len(zero.event_log), len(shifted.event_log))
        np.testing.assert_allclose(zero.states[:, 0], shifted.states[:, 0])


class CrossBackendScheduledEventTests(unittest.TestCase):
    """ODE, CLE and direct SSA share exact event-consumption semantics."""

    @staticmethod
    def event(spec_ref, target, operator, value, time, *, order=0, unit=None):
        return ScheduledEvent(InterventionDirective(
            stage="event", spec_ref=spec_ref, resolved_targets=(("variable", target),),
            operator=operator, value=value, unit=unit, time=time, order=order,
        ))

    def run_backend(self, problem, backend):
        solver = {"dt": 0.25} if backend == "CLE" else None
        return simulate(compile(problem, backend, solver), rng=19)

    def quiet_problem(self, events, *, output_grid=(0.0, 0.5, 1.0)):
        return birth_death_problem(
            x0=2, k=0.0, gamma=0.0, time_span=(0.0, 1.0),
            output_grid=output_grid, scheduled_events=events,
        )

    def test_same_time_events_apply_in_order_exactly_once_on_every_backend(self):
        events = (
            self.event("dose", "X", "add", 1, 0.5, order=0, unit="molecule"),
            self.event("double", "X", "scale", 2, 0.5, order=1),
        )
        for backend in ("ODE", "CLE", "SSA"):
            with self.subTest(backend=backend):
                result = self.run_backend(self.quiet_problem(events), backend)
                self.assertIsInstance(result, SimulationResult)
                np.testing.assert_array_equal(result.states[:, 0], [2, 6, 6])
                scheduled = [item for item in result.event_log if item["kind"] == "scheduled_event"]
                self.assertEqual([item["event_id"] for item in scheduled], ["dose", "double"])
                self.assertEqual(len({item["event_index"] for item in scheduled}), 2)
                self.assertEqual((scheduled[1]["left"], scheduled[1]["right"]), (3.0, 6.0))

    def test_initial_and_final_outputs_are_event_right_limits(self):
        events = (
            self.event("initial", "X", "add", 1, 0.0, unit="molecule"),
            self.event("final", "X", "scale", 3, 1.0),
        )
        for backend in ("ODE", "CLE", "SSA"):
            with self.subTest(backend=backend):
                result = self.run_backend(self.quiet_problem(events), backend)
                np.testing.assert_array_equal(result.states[:, 0], [3, 3, 9])
                self.assertEqual(len([item for item in result.event_log if item["kind"] == "scheduled_event"]), 2)

    def test_event_before_time_origin_is_rejected(self):
        problem = self.quiet_problem((self.event("early", "X", "add", 1, -0.5),))
        report = validate_compilation(problem, "SSA")
        self.assertFalse(report.ok)
        with self.assertRaises(ContractError):
            compile(problem, "SSA")

    def test_event_after_last_output_is_still_consumed(self):
        events = (self.event("late", "X", "add", 1, 0.75, unit="molecule"),)
        problem = self.quiet_problem(events, output_grid=(0.0, 0.5))
        for backend in ("ODE", "CLE", "SSA"):
            with self.subTest(backend=backend):
                result = self.run_backend(problem, backend)
                self.assertIsInstance(result, SimulationResult)
                np.testing.assert_array_equal(result.states[:, 0], [2, 2])
                scheduled = [item for item in result.event_log if item["kind"] == "scheduled_event"]
                self.assertEqual(len(scheduled), 1)
                self.assertEqual((scheduled[0]["time"], scheduled[0]["right"]), (0.75, 3.0))

    def test_ssa_rejects_fractional_event_right_limit(self):
        events = (self.event("fractional", "X", "add", 0.5, 0.5, unit="molecule"),)
        result = self.run_backend(self.quiet_problem(events), "SSA")
        self.assertIsInstance(result, IncompleteResult)
        self.assertIn("E-STATE-001", {item.code for item in result.diagnostics})

    def test_parameter_event_quantity_is_converted_to_declared_unit(self):
        events = (ScheduledEvent(InterventionDirective(
            stage="event", spec_ref="activate", resolved_targets=(("parameter", "k"),),
            operator="set", value=60.0, unit="1/min", time=0.5, order=0,
        )),)
        for backend in ("ODE", "CLE", "SSA"):
            with self.subTest(backend=backend):
                result = self.run_backend(self.quiet_problem(events), backend)
                scheduled = [item for item in result.event_log if item["kind"] == "scheduled_event"]
                self.assertEqual(len(scheduled), 1)
                self.assertAlmostEqual(scheduled[0]["right"], 1.0)

    def test_ssa_absorbing_state_reactivates_after_parameter_event(self):
        events = (ScheduledEvent(InterventionDirective(
            stage="event", spec_ref="activate", resolved_targets=(("parameter", "k"),),
            operator="set", value=1.0e3, unit="1/s", time=0.5, order=0,
        )),)
        problem = birth_death_problem(
            x0=0, k=0.0, gamma=0.0, time_span=(0.0, 1.0),
            output_grid=(0.0, 0.5, 1.0), scheduled_events=events,
        )
        result = self.run_backend(problem, "SSA")
        self.assertIsInstance(result, SimulationResult)
        np.testing.assert_array_equal(result.states[:2, 0], [0, 0])
        self.assertGreater(result.states[-1, 0], 0)
        reaction_times = [item["time"] for item in result.event_log if item["kind"] == "reaction"]
        self.assertTrue(reaction_times)
        self.assertGreaterEqual(min(reaction_times), 0.5)

    def test_ssa_declares_native_events_but_still_rejects_time_dag(self):
        self.assertIs(backend_capability("SSA").supports_events, Capability.NATIVE)
        problem = birth_death_problem()
        time_dag = RateDAG((RateNode("physical_time", "time"),), "physical_time")
        model = problem.model.updated(channels=(
            problem.model.channels[0].updated(rate_dag=time_dag), problem.model.channels[1],
        ))
        self.assertFalse(validate_compilation(problem.updated(model=model), "SSA").ok)


class DeclaredSolverSurfaceTests(unittest.TestCase):
    """Review boundary C: only the tested solver interface may be declared."""

    def test_dae_runs_every_declared_method_and_rejects_others(self):
        problem = birth_death_problem()
        from cytoweave.stage_c_examples import linear_dae_problem

        dae = linear_dae_problem(time_span=(0.0, 1.0), output_grid=tuple(index / 10 for index in range(11)))
        for method in ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"):
            with self.subTest(method=method):
                compiled = compile(dae, "DAE", {"method": method, "rtol": 1e-8, "atol": 1e-10})
                result = simulate(compiled, rng=1)
                self.assertIsInstance(result, SimulationResult)
                self.assertEqual(result.algebraic_states.shape, (11, 1))
        for method in ("Euler", "direct", "euler_maruyama", "adaptive"):
            with self.subTest(rejected=method):
                with self.assertRaises(ContractError) as caught:
                    compile(dae, "DAE", {"method": method})
                self.assertIn("E-CAP-001", {item.code for item in caught.exception.report.errors})

    def test_stochastic_backends_declare_only_their_single_method(self):
        problem = birth_death_problem(time_span=(0.0, 1.0), output_grid=(0.0, 0.5, 1.0))
        for backend, accepted, rejected in (
            ("SSA", "direct", ("RK45", "euler_maruyama")),
            ("CLE", "euler_maruyama", ("RK45", "direct")),
        ):
            with self.subTest(backend=backend):
                compile(problem, backend, {"method": accepted} if backend == "SSA" else {"method": accepted, "dt": 0.1})
                for method in rejected:
                    with self.assertRaises(ContractError):
                        compile(problem, backend, {"method": method, **({"dt": 0.1} if backend == "CLE" else {})})

    def test_capability_declaration_matches_enforced_run_modes(self):
        for backend in ("ODE", "DDE", "DAE", "RD_PDE", "SSA", "CLE"):
            capability = backend_capability(backend)
            self.assertEqual(capability.backend_id, backend)
        self.assertIs(backend_capability("DAE").supports_algebraic_init, Capability.NATIVE)
        self.assertIs(backend_capability("SSA").supports_exact_jump, Capability.NATIVE)
        self.assertIs(backend_capability("ODE").supports_exact_jump, Capability.UNSUPPORTED)


def concentration_record(omega=10.0, **changes):
    """An explicit count->concentration record with a mapped output unit."""

    values = {"units": {"X": "molecule/L"}}
    values.update(changes)
    return volume_record(omega).updated(**values)


def scaled_cle_problem(record, **changes):
    values = dict(
        time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 1.0),
        approximations=(record,),
    )
    values.update(changes)
    return birth_death_problem(**values)


class CrossLayerOutputSemanticsTests(unittest.TestCase):
    """WP-2: a result must say what it computes, including its scale."""

    def test_same_scale_ode_records_continuation(self):
        result = simulate(compile(birth_death_problem(), "ODE"), rng=1)
        semantics = result.output_semantics
        self.assertEqual(len(semantics), 1)
        item = semantics[0]
        self.assertEqual(item.state_id, "X")
        self.assertEqual(item.representation, "continuous_state")
        self.assertEqual(item.continuation, "continuous_extension")
        self.assertFalse(item.exact)
        self.assertIsNone(item.volume)
        self.assertEqual(item.approximation_ids, ())
        self.assertEqual(item.mapping, None)
        # The declared unit is kept, but an ODE trajectory is continuous, so the
        # discrete nonnegative-integer domain is no longer what was computed.
        self.assertEqual(result.units, ("molecule",))
        self.assertEqual(result.validity_domain, ("nonnegative_real",))

    def test_scaled_results_report_mapped_units_and_domain(self):
        record = concentration_record()
        result = simulate(compile(scaled_cle_problem(record), "CLE", {"dt": 0.1}), rng=0)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.units, ("molecule/L",))
        self.assertEqual(result.validity_domain, ("nonnegative_real",))
        item = result.output_semantics[0]
        self.assertEqual(item.representation, "concentration")
        self.assertTrue(item.unit_determined)
        self.assertEqual(item.continuation, "volume_scaled_extension")
        self.assertEqual(item.approximation_ids, ("count_to_concentration",))
        self.assertEqual(item.mapping, "x=X/Omega")
        self.assertEqual(item.volume, 10.0)
        self.assertNotIn("W-MAP-001", {diagnostic.code for diagnostic in result.diagnostics})

    def test_permuted_scaled_records_expose_same_sorted_labels(self):
        # NX-4: only the derived ``approximation_ids`` label is sorted; the
        # declaration tuple, numbers and a single-record projection are
        # unchanged.
        def record(record_id):
            return volume_record(10.0).updated(id=record_id)

        first_records = (record("order-a"), record("order-b"))
        second_records = (record("order-b"), record("order-a"))
        first = scaled_cle_problem(first_records[0], approximations=first_records)
        second = scaled_cle_problem(second_records[0], approximations=second_records)

        first_compiled = compile(first, "CLE", {"dt": 0.1})
        second_compiled = compile(second, "CLE", {"dt": 0.1})
        self.assertEqual(
            first_compiled.output_semantics, second_compiled.output_semantics
        )
        item = first_compiled.output_semantics[0]
        self.assertEqual(item.approximation_ids, ("order-a", "order-b"))
        # The declaration tuple itself is not reordered.
        self.assertEqual(
            [entry.id for entry in first_compiled.approximations],
            ["order-a", "order-b"],
        )
        self.assertEqual(
            [entry.id for entry in second_compiled.approximations],
            ["order-b", "order-a"],
        )

        first_result = simulate(first_compiled, rng=0)
        second_result = simulate(second_compiled, rng=0)
        self.assertEqual(
            first_result.output_semantics, second_result.output_semantics
        )
        np.testing.assert_array_equal(first_result.states, second_result.states)
        first_warnings = [
            entry for entry in first_result.diagnostics if entry.code == "W-MAP-001"
        ]
        second_warnings = [
            entry for entry in second_result.diagnostics if entry.code == "W-MAP-001"
        ]
        self.assertEqual(len(first_warnings), 1)
        self.assertEqual(
            [entry.actual for entry in first_warnings],
            [entry.actual for entry in second_warnings],
        )
        self.assertEqual(
            first_warnings[0].actual["approximation_ids"], ("order-a", "order-b")
        )

        # A normal single-record projection keeps its expected fields.
        single_result = simulate(
            compile(scaled_cle_problem(concentration_record()), "CLE", {"dt": 0.1}),
            rng=0,
        )
        single_item = single_result.output_semantics[0]
        self.assertEqual(single_item.state_id, "X")
        self.assertEqual(single_item.representation, "concentration")
        self.assertEqual(single_item.unit, "molecule/L")
        self.assertTrue(single_item.unit_determined)
        self.assertEqual(single_item.continuation, "volume_scaled_extension")
        self.assertEqual(single_item.approximation_ids, ("count_to_concentration",))
        self.assertEqual(single_item.mapping, "x=X/Omega")
        self.assertEqual(single_item.volume, 10.0)
        self.assertEqual([entry.code for entry in single_result.diagnostics], [])

    def test_undetermined_scaled_unit_is_explicit_not_declared_count_unit(self):
        problem = scaled_cle_problem(volume_record(10.0))
        report = validate_compilation(problem, "CLE", {"dt": 0.1})
        self.assertTrue(report.ok)
        self.assertIn("W-MAP-001", {item.code for item in report.warnings})
        result = simulate(compile(problem, "CLE", {"dt": 0.1}), rng=0)
        self.assertEqual(result.units, (UNDETERMINED_UNIT,))
        self.assertEqual(result.validity_domain, ("nonnegative_real",))
        item = result.output_semantics[0]
        self.assertFalse(item.unit_determined)
        self.assertEqual(item.representation, "scaled_continuous")
        self.assertNotIn("molecule", result.units)
        self.assertIn("W-MAP-001", {diagnostic.code for diagnostic in result.diagnostics})

    def test_incomplete_result_preserves_output_semantics(self):
        problem = scaled_cle_problem(concentration_record())
        successful = simulate(compile(problem, "CLE", {"dt": 0.1}), rng=0)
        truncated = simulate(compile(problem, "CLE", {"dt": 0.1, "max_steps": 1}), rng=0)
        self.assertIsInstance(truncated, IncompleteResult)
        self.assertLess(len(truncated.time), len(successful.time))
        for name in ("units", "validity_domain", "output_semantics"):
            self.assertEqual(getattr(truncated, name), getattr(successful, name))
        self.assertEqual(truncated.units, ("molecule/L",))
        self.assertEqual(truncated.output_semantics[0].representation, "concentration")
        self.assertIn("E-NUM-001", {item.code for item in truncated.diagnostics})

    def test_exact_ssa_rejects_scaling_approximations(self):
        problem = scaled_cle_problem(concentration_record())
        report = validate_compilation(problem, "SSA")
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            compile(problem, "SSA")
        exact = simulate(compile(birth_death_problem(), "SSA"), rng=3)
        item = exact.output_semantics[0]
        self.assertEqual(item.representation, "count")
        self.assertTrue(item.exact)
        self.assertEqual(item.continuation, "exact")
        self.assertEqual(exact.units, ("molecule",))
        self.assertEqual(exact.validity_domain, ("nonnegative_integer",))

    def test_claimed_density_without_mapping_is_rejected(self):
        # A semantic level change without the explicit Omega state mapping.
        no_mapping = concentration_record(target_level="density", scaling=None)
        report = validate_compilation(scaled_cle_problem(no_mapping), "CLE", {"dt": 0.1})
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            compile(scaled_cle_problem(no_mapping), "CLE", {"dt": 0.1})

        # A density claim with a scale but no declared output unit is also
        # contradictory: the target unit cannot be inferred from Omega.
        no_units = concentration_record(target_level="density", units=None)
        report = validate_compilation(scaled_cle_problem(no_units), "CLE", {"dt": 0.1})
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            compile(scaled_cle_problem(no_units), "CLE", {"dt": 0.1})

    def test_bad_model_in_problem_returns_report_from_compilation(self):
        bad = birth_death_problem().updated(model=object())
        report = validate_compilation(bad, "ODE")
        self.assertFalse(report.ok)
        self.assertIn("E-SCHEMA-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            compile(bad, "ODE")

    def test_bad_approximation_records_return_report_from_compilation(self):
        for bad_record in (object(), volume_record(10.0).updated(units="molecule/L")):
            with self.subTest(record=type(bad_record).__name__):
                problem = birth_death_problem(approximations=(bad_record,))
                report = validate_compilation(problem, "CLE", {"dt": 0.1})
                self.assertFalse(report.ok)
                self.assertTrue(
                    {"E-APPROX-001", "E-SCHEMA-001"} & {item.code for item in report.errors}
                )
                with self.assertRaises(ContractError):
                    compile(problem, "CLE", {"dt": 0.1})


    def test_volume_mapping_is_rejected_on_backends_without_it(self):
        from cytoweave.stage_c_examples import linear_dae_problem

        dae = linear_dae_problem(
            time_span=(0.0, 1.0), output_grid=tuple(index / 10 for index in range(11)),
        )
        scaled = dae.updated(approximations=(volume_record(10.0),))
        report = validate_compilation(scaled, "DAE")
        self.assertFalse(report.ok)
        self.assertIn("E-APPROX-001", {item.code for item in report.errors})
        with self.assertRaises(ContractError):
            compile(scaled, "DAE")
        self.assertTrue(validate_compilation(dae, "DAE").ok)


class ValidatorBoundaryAndResultIdempotencyTests(unittest.TestCase):
    """RP-1: unrepresentable input yields reports; result warnings stay unique."""

    def test_huge_volume_returns_report_from_problem_and_compilation(self):
        problem = birth_death_problem(approximations=(volume_record(10**400),))
        problem_report = validate_problem(problem)
        self.assertFalse(problem_report.ok)
        self.assertIn(
            "/approximations/0/volume",
            {item.path for item in problem_report.errors if item.code == "E-APPROX-001"},
        )
        compilation_report = validate_compilation(problem, "CLE", {"dt": 0.1})
        self.assertFalse(compilation_report.ok)
        self.assertIn(
            "/approximations/0/volume",
            {item.path for item in compilation_report.errors if item.code == "E-APPROX-001"},
        )
        with self.assertRaises(ContractError) as caught:
            compile(problem, "CLE", {"dt": 0.1})
        self.assertIn(
            "E-APPROX-001", {item.code for item in caught.exception.report.diagnostics},
        )

    def test_same_scale_relabel_compiles_without_omega(self):
        record = ApproximationRecord(
            id="ode_to_cle", source_model="birth_death_ode",
            source_level="ODE", target_level="CLE",
            assumptions=("fixed_step_continuous_extension",),
            dropped_terms=("intrinsic_jump_noise",),
            validity_domain={"finite_time": True}, tolerance={"weak": 0.05},
            scaling=None, volume=None, units=None,
        )
        problem = birth_death_problem(
            time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 1.0),
            approximations=(record,),
        )
        report = validate_compilation(problem, "CLE", {"dt": 0.1})
        self.assertTrue(report.ok, [item.code for item in report.errors])
        result = simulate(compile(problem, "CLE", {"dt": 0.1}), rng=0)
        self.assertEqual(result.units, ("molecule",))
        self.assertEqual(result.validity_domain, ("nonnegative_real",))
        self.assertEqual([item.code for item in result.diagnostics], [])

    @staticmethod
    def _keys(value):
        return [(item.code, item.stage, item.path) for item in value.diagnostics]

    def test_result_warning_idempotent_after_replace(self):
        compiled = compile(scaled_cle_problem(volume_record(10.0)), "CLE", {"dt": 0.1})
        result = simulate(compiled, rng=0)
        self.assertEqual([item.code for item in result.diagnostics], ["W-MAP-001"])
        replaced = replace(result)
        self.assertEqual(self._keys(replaced), self._keys(result))

        truncated = simulate(
            compile(scaled_cle_problem(volume_record(10.0)), "CLE", {"dt": 0.1, "max_steps": 1}),
            rng=0,
        )
        self.assertIsInstance(truncated, IncompleteResult)
        # Original failure diagnostics keep their order; the semantic warning is
        # appended once and is not re-appended when the result is reconstructed.
        self.assertEqual(
            [item.code for item in truncated.diagnostics], ["E-NUM-001", "W-MAP-001"],
        )
        self.assertEqual(self._keys(replace(truncated)), self._keys(truncated))

        ensemble = simulate(compiled, rng=0, ensemble_size=2)
        self.assertIsInstance(ensemble, EnsembleResult)
        self.assertEqual([item.code for item in ensemble.diagnostics], ["W-MAP-001"])
        self.assertEqual(self._keys(replace(ensemble)), self._keys(ensemble))
        for member in ensemble.members:
            self.assertEqual([item.code for item in member.diagnostics], ["W-MAP-001"])
            self.assertEqual(self._keys(replace(member)), self._keys(member))

    def test_cross_backend_controls_keep_semantics_and_numbers(self):
        # DDE: continuous extension of a declared count domain with real numbers
        # unchanged by the validator/result-diagnostic repairs.
        delayed = simulate(
            compile(delayed_decay_problem(), "DDE", {"rtol": 1e-10, "atol": 1e-12}),
            rng=20261203,
        )
        self.assertIsInstance(delayed, SimulationResult)
        self.assertEqual(delayed.state_axis, ("X",))
        self.assertEqual(delayed.units, ("molecule",))
        self.assertEqual(delayed.validity_domain, ("nonnegative_real",))
        self.assertEqual([item.code for item in delayed.diagnostics], [])
        np.testing.assert_allclose(
            delayed.states[:, 0],
            [4.0, 3.75, 3.5, 3.2578125, 3.0312499999999996],
            rtol=0.0, atol=1e-9,
        )

        # RD_PDE: finite-volume field with the declared dimensionless state unit.
        field = simulate(
            compile(diffusion_field_problem(), "RD_PDE", {"rtol": 1e-10, "atol": 1e-12}),
            rng=1,
        )
        self.assertEqual(field.axes, ("time", "space", "state"))
        self.assertEqual(field.state_axis, ("U",))
        self.assertEqual(field.units, ("1",))
        self.assertEqual(field.validity_domain, ("real",))
        self.assertEqual([item.code for item in field.diagnostics], [])
        np.testing.assert_allclose(
            field.states[0, 0, 0], 2.999807240482065, rtol=0.0, atol=1e-9,
        )
        np.testing.assert_allclose(
            field.states[-1, 0, 0], 2.9058549009136745, rtol=0.0, atol=1e-9,
        )
        np.testing.assert_allclose(
            field.states[-1, -1, 0], 1.0941450990918546, rtol=0.0, atol=1e-9,
        )

        # Forward sensitivities keep the state projection and parameter order.
        base = birth_death_problem(
            x0=12, k=8.0, gamma=2.0, time_span=(0.0, 2.0),
            output_grid=tuple(np.linspace(0.0, 2.0, 41)),
        )
        trainable = base.model.updated(parameters=tuple(
            item.updated(trainable=True) for item in base.model.parameters
        ))
        sensitivity = simulate(compile(base.updated(model=trainable), "ODE"), sensitivities=True)
        self.assertIsInstance(sensitivity, SensitivityResult)
        self.assertEqual(sensitivity.state_axis, ("X",))
        self.assertEqual(sensitivity.units, ("molecule",))
        self.assertEqual(sensitivity.validity_domain, ("nonnegative_real",))
        self.assertEqual(sensitivity.parameter_axis, ("k", "gamma"))
        self.assertEqual([item.code for item in sensitivity.diagnostics], [])
        np.testing.assert_allclose(
            sensitivity.states[-1, 0], 4.146525160001054, rtol=0.0, atol=1e-9,
        )
        np.testing.assert_allclose(
            sensitivity.sensitivities[-1, 0, :],
            [0.49084217749993414, -2.2564188751365104],
            rtol=0.0, atol=1e-9,
        )
