"""Acceptance tests for the opt-in content-addressed compile cache (unfreeze C)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import cytoweave
from cytoweave import cache as cache_module
from cytoweave.backends import BACKEND_VERSION, CompiledProblem, compile, simulate
from cytoweave.cache import CACHE_KEY_KIND, CACHE_KIND, CACHE_SCHEMA_VERSION, CompileCache
from cytoweave.errors import ContractError
from cytoweave.examples import delayed_decay_problem
from cytoweave.rates import mass_action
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
    canonical_json,
    stable_digest,
)


# ---------------------------------------------------------------------------
# Self-contained pure-data fixtures (no cross-test-module imports)
# ---------------------------------------------------------------------------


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


def event_problem():
    directive = InterventionDirective(
        stage="event",
        spec_ref="dose",
        resolved_targets=(("variable", "X"),),
        operator="add",
        value=1,
        unit="molecule",
        time=0.5,
        order=0,
    )
    return birth_death_problem(
        x0=2, k=0.0, gamma=0.0,
        time_span=(0.0, 1.0), output_grid=(0.0, 0.25, 0.5, 1.0),
        scheduled_events=(ScheduledEvent(directive),),
    )


def concentration_record():
    return ApproximationRecord(
        id="count_to_concentration",
        source_model="birth_death_count",
        source_level="CME",
        target_level="CLE",
        assumptions=("large_count", "smooth_continuous_extension"),
        dropped_terms=("higher_order_jump_moments",),
        validity_domain={"finite_time": True},
        tolerance={"weak": 0.05},
        scaling={"state": "x=X/Omega"},
        rate_parameter_map={},
        volume=10.0,
        units={"X": "molecule/L"},
    )


def scaled_cle_problem():
    return birth_death_problem(
        time_span=(0.0, 1.0), output_grid=(0.0, 0.1, 1.0),
        approximations=(concentration_record(),),
    )


@dataclass(frozen=True)
class _CustomOperator:
    """A compiled-product value that is data but outside the cache whitelist."""

    name: str
    scale: float = 1.0


# ---------------------------------------------------------------------------
# Entry-file helpers
# ---------------------------------------------------------------------------

_TEMP_NAME = ".cytoweave-cache-test"


def _entry_path(cache: CompileCache, key: str):
    return cache.directory / f"{key}.json"


def _read_entry_text(cache: CompileCache, key: str) -> str:
    return _entry_path(cache, key).read_text(encoding="utf-8")


def _read_entry(cache: CompileCache, key: str) -> dict:
    return json.loads(_read_entry_text(cache, key))


def _write_entry(cache: CompileCache, key: str, document: dict) -> None:
    text = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    _entry_path(cache, key).write_text(text, encoding="utf-8")


def _write_entry_text(cache: CompileCache, key: str, text: str) -> None:
    _entry_path(cache, key).write_text(text, encoding="utf-8")


def _entry_files(cache: CompileCache) -> list[str]:
    return sorted(os.listdir(cache.directory))


class _CacheTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = self._temporary.name
        self.cache = CompileCache(self.directory)

    def assertContractError(self, action, code: str, path: str, *, origin_suffix: str | None = None):
        with self.assertRaises(ContractError) as caught:
            action()
        errors = caught.exception.report.errors
        self.assertTrue(errors, "ContractError must carry at least one error diagnostic")
        self.assertEqual(errors[0].code, code)
        self.assertEqual(errors[0].path, path)
        if origin_suffix is not None:
            self.assertTrue(str(errors[0].object_ref).endswith(origin_suffix))
        return caught.exception

    def compiled(self) -> CompiledProblem:
        return compile(birth_death_problem(), "ODE")

    def put(self) -> tuple[CompiledProblem, str]:
        compiled = self.compiled()
        return compiled, self.cache.put(compiled)


# ---------------------------------------------------------------------------
# Round trip and recipe fidelity
# ---------------------------------------------------------------------------


class CacheRoundTripTests(_CacheTestCase):
    def test_put_returns_content_addressed_key_and_get_restores_recipe(self):
        compiled, key = self.put()
        self.assertEqual(_entry_files(self.cache), [f"{key}.json"])
        expected_key = stable_digest({
            "kind": CACHE_KEY_KIND,
            "resolver_version": self.cache.resolver_version,
            "compiled_digest": compiled.digest,
        })
        self.assertEqual(key, expected_key)

        restored = self.cache.get(key)
        self.assertIsInstance(restored, CompiledProblem)
        self.assertEqual(restored.digest, compiled.digest)
        self.assertEqual(restored.problem_digest, compiled.problem_digest)
        self.assertEqual(restored.model_digest, compiled.model_digest)
        self.assertEqual(restored.parent_digest, compiled.parent_digest)
        self.assertEqual(restored.backend, compiled.backend)
        self.assertEqual(restored.version, compiled.version)
        self.assertEqual(restored.precision, compiled.precision)
        self.assertEqual(restored.solver, compiled.solver)
        self.assertEqual(restored.output_grid, compiled.output_grid)
        self.assertEqual(restored.event_plan, compiled.event_plan)
        self.assertEqual(restored.approximations, compiled.approximations)
        self.assertEqual(restored.capability_fingerprint, compiled.capability_fingerprint)
        self.assertEqual(restored.capability, compiled.capability)
        self.assertEqual(restored.output_semantics, compiled.output_semantics)
        self.assertEqual(canonical_json(restored.problem), canonical_json(compiled.problem))

    def test_fresh_cache_instance_on_same_directory_restores_and_simulates(self):
        compiled, key = self.put()
        # A second instance is a separate process-like reader: only the file is shared.
        reopened = CompileCache(self.directory)
        self.assertIsNotNone(reopened.get(key))
        restored = reopened.get(key)
        original_result = simulate(compiled)
        restored_result = simulate(restored)
        np.testing.assert_array_equal(original_result.time, restored_result.time)
        np.testing.assert_array_equal(original_result.states, restored_result.states)
        self.assertEqual(original_result.units, restored_result.units)
        self.assertEqual(original_result.axes, restored_result.axes)
        self.assertEqual(original_result.event_log, restored_result.event_log)

    def test_scheduled_event_recipe_roundtrips_and_simulates_identically(self):
        compiled = compile(event_problem(), "ODE")
        key = self.cache.put(compiled)
        restored = self.cache.get(key)
        self.assertEqual(restored.event_plan, compiled.event_plan)
        original_result = simulate(compiled)
        restored_result = simulate(restored)
        np.testing.assert_array_equal(original_result.states, restored_result.states)
        self.assertEqual(original_result.event_log, restored_result.event_log)
        np.testing.assert_allclose(original_result.states[:, 0], [2.0, 2.0, 3.0, 3.0])

    def test_approximation_recipe_roundtrips_and_simulates_identically(self):
        compiled = compile(scaled_cle_problem(), "CLE", {"dt": 0.1})
        key = self.cache.put(compiled)
        restored = CompileCache(self.directory).get(key)
        self.assertEqual(restored.approximations, compiled.approximations)
        self.assertEqual(restored.output_semantics, compiled.output_semantics)
        original_result = simulate(compiled, rng=7)
        restored_result = simulate(restored, rng=7)
        np.testing.assert_array_equal(original_result.states, restored_result.states)
        self.assertEqual(original_result.units, restored_result.units)

    def test_history_initial_recipe_roundtrips(self):
        compiled = compile(delayed_decay_problem(), "DDE")
        key = self.cache.put(compiled)
        restored = self.cache.get(key)
        self.assertEqual(restored.digest, compiled.digest)
        np.testing.assert_array_equal(simulate(compiled).states, simulate(restored).states)

    def test_put_is_idempotent_and_keeps_one_entry(self):
        compiled = self.compiled()
        first = self.cache.put(compiled)
        first_text = _read_entry_text(self.cache, first)
        second = self.cache.put(compiled)
        self.assertEqual(first, second)
        self.assertEqual(_entry_files(self.cache), [f"{first}.json"])
        self.assertEqual(_read_entry_text(self.cache, first), first_text)
        self.assertEqual(len(self.cache.manifest()), 1)

    def test_entry_is_strict_json_envelope(self):
        compiled, key = self.put()
        document = _read_entry(self.cache, key)
        self.assertEqual(set(document), {"schema_version", "kind", "payload"})
        self.assertEqual(document["schema_version"], CACHE_SCHEMA_VERSION)
        self.assertEqual(document["kind"], CACHE_KIND)
        payload = document["payload"]
        self.assertEqual(set(payload), {
            "approximations", "backend", "backend_version", "cache_key",
            "capability_fingerprint", "compiled_digest", "created_by_version",
            "event_plan", "model_digest", "output_grid", "parent_digest",
            "precision", "problem", "problem_digest", "resolver_version", "solver",
        })
        self.assertEqual(payload["cache_key"], key)
        self.assertEqual(payload["compiled_digest"], compiled.digest)
        self.assertEqual(payload["problem_digest"], compiled.problem_digest)
        self.assertEqual(payload["model_digest"], compiled.model_digest)
        self.assertEqual(payload["parent_digest"], compiled.parent_digest)
        self.assertEqual(payload["backend"], "ODE")
        self.assertEqual(payload["backend_version"], BACKEND_VERSION)
        self.assertEqual(payload["precision"], "float64")
        self.assertEqual(payload["resolver_version"], "1")
        self.assertEqual(payload["created_by_version"], cytoweave.__version__)
        self.assertEqual(payload["output_grid"], [0.0, 0.5, 1.0, 2.0])
        self.assertIsInstance(payload["problem"], str)
        self.assertEqual(json.loads(payload["problem"])["__type__"], "ProblemSpec")

    def test_manifest_is_deterministic_and_sorted(self):
        _, first_key = self.put()
        other = compile(scaled_cle_problem(), "CLE", {"dt": 0.1})
        second_key = self.cache.put(other)
        first_manifest = self.cache.manifest()
        self.assertEqual(first_manifest, self.cache.manifest())
        self.assertEqual(first_manifest, CompileCache(self.directory).manifest())
        self.assertEqual([row["cache_key"] for row in first_manifest], sorted([first_key, second_key]))
        self.assertEqual(len(first_manifest), 2)
        for row in first_manifest:
            self.assertEqual(set(row), {
                "cache_key", "compiled_digest", "problem_digest", "model_digest",
                "parent_digest", "backend", "backend_version", "precision",
                "output_grid", "capability_fingerprint", "created_by_version",
                "resolver_version",
            })
            json.dumps(row)  # every manifest row is JSON-safe

    def test_cache_instances_are_independent(self):
        compiled = self.compiled()
        key = self.cache.put(compiled)
        with tempfile.TemporaryDirectory() as other_directory:
            other = CompileCache(other_directory)
            self.assertIsNone(other.get(key))
            self.assertEqual(other.manifest(), ())
            self.assertEqual(os.listdir(other_directory), [])
            other_key = other.put(compiled)
        self.assertEqual(key, other_key)

    def test_different_resolver_versions_do_not_cross_read(self):
        compiled = self.compiled()
        key = self.cache.put(compiled)
        other = CompileCache(self.directory, resolver_version="2")
        self.assertContractError(
            lambda: other.get(key), "E-REF-001", "/payload/resolver_version",
            origin_suffix=f"{key}.json",
        )
        other_key = other.put(compiled)
        self.assertNotEqual(key, other_key)
        self.assertIsNotNone(other.get(other_key))
        self.assertIsNotNone(self.cache.get(key))

    def test_get_missing_entry_returns_none(self):
        self.assertIsNone(self.cache.get("0" * 64))
        _, key = self.put()
        os.remove(_entry_path(self.cache, key))
        self.assertIsNone(self.cache.get(key))

    def test_get_rejects_malformed_key(self):
        self.assertContractError(lambda: self.cache.get("../escape"), "E-REF-001", "/cache_key")
        self.assertContractError(lambda: self.cache.get("A" * 64), "E-REF-001", "/cache_key")
        self.assertContractError(lambda: self.cache.get("a" * 63), "E-REF-001", "/cache_key")
        with self.assertRaises(TypeError):
            self.cache.get(None)  # type: ignore[arg-type]

    def test_stale_key_for_a_different_compiled_problem_returns_none(self):
        other_compiled = compile(birth_death_problem(k=3.0), "ODE")
        with tempfile.TemporaryDirectory() as other_directory:
            stale_key = CompileCache(other_directory).put(other_compiled)
        self.assertIsNone(self.cache.get(stale_key))


# ---------------------------------------------------------------------------
# Opt-in and no code execution
# ---------------------------------------------------------------------------


class CacheOptInTests(_CacheTestCase):
    def test_constructor_requires_an_explicit_directory(self):
        with self.assertRaises(TypeError):
            CompileCache()  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            CompileCache("")
        with self.assertRaises(ValueError):
            CompileCache(self.directory, resolver_version="")
        with tempfile.TemporaryDirectory() as directory:
            created = CompileCache(os.path.join(directory, "nested", "cache"))
            self.assertTrue(created.directory.is_dir())

    def test_compile_and_simulate_do_not_write_the_cache(self):
        compiled = compile(birth_death_problem(), "ODE")
        simulate(compiled, rng=0)
        simulate(compiled, rng=0, ensemble_size=2)
        self.assertEqual(os.listdir(self.directory), [])
        self.assertEqual(self.cache.manifest(), ())

    def test_no_module_level_singleton_or_default_directory(self):
        instances = [
            value for value in vars(cache_module).values() if isinstance(value, CompileCache)
        ]
        self.assertEqual(instances, [])
        self.assertFalse(hasattr(cache_module, "default_cache"))

    def test_recipe_with_non_pure_data_is_rejected_without_writing(self):
        base = birth_death_problem()
        problem = replace(base, model=replace(base.model, provenance=(_CustomOperator("op"),)))
        compiled = compile(problem, "ODE")  # the scientific object itself stays usable
        self.assertIsNotNone(simulate(compiled))
        self.assertContractError(
            lambda: self.cache.put(compiled),
            "E-SERIAL-001",
            "/payload/problem/model/provenance/0",
        )
        self.assertEqual(os.listdir(self.directory), [])

    def test_module_never_deserializes_native_code(self):
        import ast

        source = Path(cache_module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertFalse(imported & {"pickle", "importlib", "marshal", "yaml", "shelve", "subprocess"})
        self.assertFalse(imported & {"claims", "identity"})
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertFalse(called & {"eval", "exec", "__import__"})
        # Cached values are stored as canonical JSON text and decoded from data.
        self.assertIn("json.loads", source)
        self.assertIn("RateDAG.from_dict", source)


# ---------------------------------------------------------------------------
# Corruption, tampering and version rejection
# ---------------------------------------------------------------------------


class CacheCorruptionTests(_CacheTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.original_compiled, self.key = self.put()

    def _restore_good_entry(self) -> None:
        self.cache.put(self.original_compiled)

    def _tamper_document(self, mutate) -> None:
        document = _read_entry(self.cache, self.key)
        mutate(document)
        _write_entry(self.cache, self.key, document)

    def test_truncated_entry_reports_serial_error(self):
        text = _read_entry_text(self.cache, self.key)
        _write_entry_text(self.cache, self.key, text[: len(text) // 2])
        self.assertContractError(
            lambda: self.cache.get(self.key), "E-SERIAL-001", "",
            origin_suffix=f"{self.key}.json",
        )

    def test_invalid_utf8_entry_rejected(self):
        _entry_path(self.cache, self.key).write_bytes(b"\xff\xfe{\x00")
        self.assertContractError(
            lambda: self.cache.get(self.key), "E-SERIAL-001", "",
            origin_suffix=f"{self.key}.json",
        )

    def test_duplicate_json_key_rejected(self):
        text = _read_entry_text(self.cache, self.key)
        patched = text.replace(
            '{"kind":"CompiledProblemCacheEntry"',
            '{"kind":"CompiledProblemCacheEntry","kind":"CompiledProblemCacheEntry"',
            1,
        )
        _write_entry_text(self.cache, self.key, patched)
        self.assertContractError(lambda: self.cache.get(self.key), "E-SERIAL-001", "/kind")

    def test_wrong_schema_version_rejected(self):
        self._tamper_document(lambda document: document.__setitem__("schema_version", "2.0.0"))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/schema_version")

    def test_unknown_entry_kind_rejected(self):
        self._tamper_document(lambda document: document.__setitem__("kind", "ProblemCacheEntry"))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/kind")

    def test_unknown_payload_field_rejected(self):
        self._tamper_document(lambda document: document["payload"].__setitem__("extra", 1))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/extra")

    def test_missing_payload_field_rejected(self):
        self._tamper_document(lambda document: document["payload"].pop("problem"))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/problem")

    def test_cache_key_mismatch_rejected(self):
        def mutate(document):
            document["payload"]["cache_key"] = "1" * 64

        self._tamper_document(mutate)
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/cache_key")

    def test_renamed_file_no_longer_matches_its_recorded_key(self):
        other_key = "2" * 64
        os.rename(_entry_path(self.cache, self.key), _entry_path(self.cache, other_key))
        self.assertContractError(lambda: self.cache.get(other_key), "E-REF-001", "/payload/cache_key")

    def test_compiled_digest_tamper_rejected(self):
        document = _read_entry(self.cache, self.key)
        payload = document["payload"]
        payload["compiled_digest"] = "a" * 64
        fake_key = stable_digest({
            "kind": CACHE_KEY_KIND,
            "resolver_version": payload["resolver_version"],
            "compiled_digest": payload["compiled_digest"],
        })
        payload["cache_key"] = fake_key
        _write_entry(self.cache, fake_key, document)
        self.assertContractError(lambda: self.cache.get(fake_key), "E-REF-001", "/payload/compiled_digest")

    def test_problem_payload_tamper_rejected(self):
        def mutate(document):
            problem_text = document["payload"]["problem"]
            assert '"k":2.0' in problem_text
            document["payload"]["problem"] = problem_text.replace('"k":2.0', '"k":3.0', 1)

        self._tamper_document(mutate)
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/problem")

    def test_duplicate_key_inside_stored_canonical_json_rejected(self):
        def mutate(document):
            problem_text = document["payload"]["problem"]
            assert '{"__type__":"ProblemSpec"' in problem_text
            document["payload"]["problem"] = problem_text.replace(
                '{"__type__":"ProblemSpec"',
                '{"__type__":"ProblemSpec","__type__":"ProblemSpec"',
                1,
            )

        self._tamper_document(mutate)
        self.assertContractError(
            lambda: self.cache.get(self.key), "E-SERIAL-001", "/payload/problem/__type__",
        )

    def test_unknown_type_tag_rejected_without_execution(self):
        def mutate(document):
            document["payload"]["problem"] = document["payload"]["problem"].replace(
                '"__type__":"ProblemSpec"', '"__type__":"os.system"', 1,
            )

        self._tamper_document(mutate)
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/problem")

    def test_event_plan_and_output_grid_must_agree_with_problem(self):
        event_compiled = compile(event_problem(), "ODE")
        event_key = self.cache.put(event_compiled)
        document = _read_entry(self.cache, event_key)
        document["payload"]["event_plan"] = "[]"
        _write_entry(self.cache, event_key, document)
        self.assertContractError(lambda: self.cache.get(event_key), "E-REF-001", "/payload/event_plan")

        self.cache.put(event_compiled)
        document = _read_entry(self.cache, event_key)
        document["payload"]["output_grid"] = [0.0]
        _write_entry(self.cache, event_key, document)
        self.assertContractError(lambda: self.cache.get(event_key), "E-REF-001", "/payload/output_grid")

    def test_backend_version_and_backend_rejected_when_unsupported(self):
        self._tamper_document(lambda document: document["payload"].__setitem__("backend_version", "0.0.0"))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/backend_version")

        self._restore_good_entry()
        self._tamper_document(lambda document: document["payload"].__setitem__("backend", "CME"))
        self.assertContractError(lambda: self.cache.get(self.key), "E-REF-001", "/payload/backend")

    def test_capability_fingerprint_tamper_rejected(self):
        self._tamper_document(
            lambda document: document["payload"].__setitem__("capability_fingerprint", "b" * 64)
        )
        self.assertContractError(
            lambda: self.cache.get(self.key), "E-REF-001", "/payload/capability_fingerprint",
        )

    def test_manifest_reports_corrupt_entries_instead_of_skipping_them(self):
        text = _read_entry_text(self.cache, self.key)
        _write_entry_text(self.cache, self.key, text[: len(text) // 2])
        self.assertContractError(lambda: self.cache.manifest(), "E-SERIAL-001", "")


# ---------------------------------------------------------------------------
# Atomic publication
# ---------------------------------------------------------------------------


class CacheAtomicityTests(_CacheTestCase):
    def test_successful_put_leaves_no_temporary_files(self):
        _, key = self.put()
        names = _entry_files(self.cache)
        self.assertEqual(names, [f"{key}.json"])
        self.assertFalse([name for name in names if "tmp" in name.lower()])
        self.assertFalse([name for name in names if name.startswith(".")])

    def test_temporary_file_is_created_in_the_cache_directory(self):
        real_mkstemp = tempfile.mkstemp
        observed: list[str] = []

        def recording_mkstemp(*args, **kwargs):
            observed.append(kwargs.get("dir"))
            return real_mkstemp(*args, **kwargs)

        with mock.patch("cytoweave.cache.tempfile.mkstemp", side_effect=recording_mkstemp):
            self.cache.put(self.compiled())
        self.assertEqual(observed, [str(self.cache.directory)])

    def test_failed_replace_cleans_temp_file_and_writes_nothing(self):
        with mock.patch("cytoweave.cache.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.cache.put(self.compiled())
        self.assertEqual(os.listdir(self.directory), [])
        self.assertEqual(self.cache.manifest(), ())

    def test_failed_fsync_cleans_temp_file(self):
        with mock.patch("cytoweave.cache.os.fsync", side_effect=OSError("io error")):
            with self.assertRaises(OSError):
                self.cache.put(self.compiled())
        self.assertEqual(os.listdir(self.directory), [])

    def test_failed_put_keeps_a_previous_complete_entry(self):
        compiled, key = self.put()
        original_text = _read_entry_text(self.cache, key)
        with mock.patch("cytoweave.cache.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.cache.put(compiled)
        self.assertEqual(_entry_files(self.cache), [f"{key}.json"])
        self.assertEqual(_read_entry_text(self.cache, key), original_text)
        self.assertIsNotNone(self.cache.get(key))

    def test_non_entry_files_are_ignored_by_manifest_and_get(self):
        (self.cache.directory / f"{_TEMP_NAME}.tmp").write_text("junk", encoding="utf-8")
        (self.cache.directory / "notes.txt").write_text("notes", encoding="utf-8")
        self.assertEqual(self.cache.manifest(), ())
        self.assertIsNone(self.cache.get("3" * 64))
        _, key = self.put()
        self.assertEqual(len(self.cache.manifest()), 1)
        self.assertIsNotNone(self.cache.get(key))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
