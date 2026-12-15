"""Mechanism-policy v1, including paths that do not call compile()."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cytoweave as cw
from cytoweave.cache import CompileCache
from cytoweave.claims import ClaimRequest, validate_claims, validate_mechanism_claims
from cytoweave.errors import ContractError
from cytoweave.inference import fit
from cytoweave.reaction import state_change_matrix
from cytoweave.serialization import decode_declaration, encode_declaration


def component(name, role, *deps):
    return dict(id=name, role=role, source="synthetic-law-v1", kind="explicit", depends_on=deps)


def declaration():
    return dict(version="1", capabilities=["simulate"], claims=["synthetic_simulation"],
                components=[component("birth", "dynamics", "k_birth"),
                            component("death", "dynamics", "k_death"),
                            component("k_birth", "parameter"), component("k_death", "parameter")])


def problem(policy):
    p = cw.birth_death_problem()
    return replace(p, model=replace(p.model, provenance=({"mechanism_policy": policy},)))


class MechanismTests(unittest.TestCase):
    def rejected(self, fn, *args, **kwargs):
        with self.assertRaises(ContractError) as caught:
            fn(*args, **kwargs)
        self.assertIn("E-CLAIM-001", [e.code for e in caught.exception.report.errors])

    def test_legacy_replay_and_policy_round_trip(self):
        legacy = cw.birth_death_problem()
        self.assertEqual(legacy.problem_digest,
                         "21616bc3fee2d1873517512ab3c5205bd8c1f78f40fdf13aa5b2e44ce71a0fd5")
        p = problem(declaration())
        self.assertNotEqual(p.problem_digest, legacy.problem_digest)
        decoded = decode_declaration(encode_declaration(p))
        self.assertEqual(decoded.problem_digest, p.problem_digest)
        for backend in ("ODE", "SSA"):
            original = cw.simulate(cw.compile(legacy, backend), rng=10)
            replay = cw.simulate(cw.compile(decoded, backend), rng=10)
            np.testing.assert_array_equal(original.states, replay.states)

    def test_invalid_policy_across_entry_points(self):
        policy = declaration()
        policy["components"][0]["kind"] = "frozen_nn"
        policy["components"][0]["review"] = {}
        p = problem(policy)
        self.assertFalse(cw.validate_model(p.model, strict=False).ok)
        self.rejected(cw.compile, p, "ODE")
        self.rejected(decode_declaration, encode_declaration(p))
        self.rejected(state_change_matrix, p.model)
        forged = replace(cw.compile(problem(declaration()), "ODE"), problem=p)
        self.rejected(cw.simulate, forged)

    def test_cache_revalidates_policy_on_read(self):
        with TemporaryDirectory() as tmp:
            cache = CompileCache(tmp)
            compiled = cw.compile(problem(declaration()), "ODE")
            key = cache.put(compiled)
            self.assertEqual(cache.get(key).digest, compiled.digest)
            file = Path(tmp) / (key + ".json")
            doc = json.loads(file.read_text())
            doc["payload"]["problem"] = doc["payload"]["problem"].replace(
                "synthetic_simulation", "causal_identification")
            file.write_text(json.dumps(doc))
            self.rejected(cache.get, key)

    def test_graph_schema_and_channel_links(self):
        for patch in (dict(version=1), dict(claims=["causal"]), dict(capabilities=["fit"]),
                      dict(extra=True), dict(components=[])):
            self.rejected(cw.compile, problem({**declaration(), **patch}), "ODE")
        for patch in (dict(id="death"), dict(role="solver"), dict(source=" "),
                      dict(depends_on=["missing"]), dict(depends_on=["k_death"]),
                      dict(depends_on=["k_birth", "k_birth"]), dict(kind="nn")):
            policy = declaration()
            policy["components"][0].update(patch)
            self.rejected(cw.compile, problem(policy), "ODE")
        policy = declaration()
        policy["components"][2]["depends_on"] = ["birth"]
        self.rejected(cw.compile, problem(policy), "ODE")

    def test_indirect_neural_dependency_and_unverified_review(self):
        policy = declaration()
        review = dict(weights_digest="a"*64, benchmark_digest="b"*64, baseline_failed=True,
                      independent_pass=True, hard_pass=True)
        policy["components"].extend([
            dict(component("encoder", "representation"), kind="frozen_nn", review=review),
            component("bridge", "representation", "encoder")])
        policy["components"][2]["depends_on"] = ["bridge"]
        with self.assertRaisesRegex(ContractError, "depends on a neural"):
            cw.compile(problem(policy), "ODE")
        policy["components"][2]["depends_on"] = []
        self.rejected(cw.compile, problem(policy), "ODE")
        review["baseline_failed"] = 1
        with self.assertRaisesRegex(ContractError, "baseline_failed"):
            cw.compile(problem(policy), "ODE")

    def test_claims_and_fit(self):
        p = problem(declaration())
        requests = [ClaimRequest("synthetic_simulation", ("time_role",))]
        self.rejected(validate_claims, requests, {})
        self.rejected(validate_mechanism_claims, cw.birth_death_problem(), requests, {})
        self.assertFalse(validate_mechanism_claims(p, requests, {}).ok)
        self.assertTrue(validate_mechanism_claims(p, requests, {"time_role": True}).ok)
        self.rejected(validate_mechanism_claims, p, [ClaimRequest("causality", ())], {})
        self.rejected(fit, p, {}, (), {})
        self.rejected(cw.compile, replace(p, context={"is_experimental_data": True}), "ODE")
        self.rejected(cw.compile, replace(p, inputs={"fn": lambda: 1}), "ODE")

    def test_hill_and_mass_action_references(self):
        from cytoweave.mechanism import declare_explicit_simulation

        original = cw.self_repressing_gene_problem()
        sources = {c.id: "self-repression fixture" for c in
                   (*original.model.channels, *original.model.parameters)}
        p = declare_explicit_simulation(original, sources=sources)
        components = p.model.provenance[-1]["mechanism_policy"]["components"]
        self.assertEqual(set(components[0]["depends_on"]), {"K", "n", "km"})
        np.testing.assert_array_equal(cw.simulate(cw.compile(p, "ODE")).states,
                                      cw.simulate(cw.compile(original, "ODE")).states)
        self.rejected(declare_explicit_simulation, original, sources={})
        self.rejected(declare_explicit_simulation, p, sources=sources)

    def test_specialized_entries_and_duplicate_policy(self):
        from cytoweave.dae import simulate_dae
        from cytoweave.spatial import simulate_rd

        p = problem(declaration())
        bad = replace(p, model=replace(p.model, provenance=p.model.provenance * 2))
        forged = replace(cw.compile(p, "ODE"), problem=bad)
        for fn in (simulate_dae, simulate_rd):
            self.rejected(fn, forged, {})
        self.rejected(cw.compile, bad, "SSA")

    def test_serializable_callback_cannot_masquerade_as_data(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Operator:
            name: str = "feature"

            def __call__(self):
                raise AssertionError("callback must never run")

        p = problem(declaration())
        self.rejected(cw.compile, replace(p, inputs={"nested": [Operator()]}), "ODE")

    def test_unknown_term_cannot_replace_a_reaction(self):
        p = problem(declaration())
        unknown = cw.UnknownTermSpec("birth", {"kind": "projected_residual"}, ("X",),
                                     ("X",), "1", topology_mask={"X": True})
        model = replace(p.model, channels=(unknown, p.model.channels[1]))
        self.rejected(cw.compile, replace(p, model=model), "ODE")
