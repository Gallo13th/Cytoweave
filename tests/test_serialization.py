"""Acceptance tests for the strict v1 exchange envelope (WP-4).

The tests pair positive round-trips with the lossy-input regressions the plan
calls out: duplicate nested keys, unknown fields, unknown operators and
versions, non-finite numbers, unsafe integers and non-NFC/invalid unicode must
be *reported*, not silently dropped.  Legacy bare ``RateDAG`` text keeps
working through ``RateDAG.from_json`` via the same strict reader.
"""

import json
import unittest

from cytoweave.errors import BlockingScope, ContractError, DiagnosticStage, Severity
from cytoweave.rates import (
    RateDAG,
    RateNode,
    add,
    constant,
    evaluate,
    hill_activate_node,
    mass_action,
    parameter,
    state,
)
from cytoweave.serialization import (
    DECLARATION_KINDS,
    SAFE_INTEGER_LIMIT,
    SCHEMA_VERSION,
    decode_declaration,
    decode_envelope,
    decode_rate_dag_payload,
    decode_rate_dag_text,
    encode_declaration,
    encode_envelope,
)
from cytoweave.specs import (
    ApproximationRecord,
    ConstraintSpec,
    EntitySpec,
    InterventionDirective,
    ModelBlock,
    ModelSpec,
    ObservationKernel,
    ParameterSpec,
    ProblemSpec,
    ReactionSpec,
    RegulationSpec,
    ScheduledEvent,
    StateInitial,
    VariableSpec,
    canonical_json,
    stable_digest,
    validate_model,
    validate_problem,
)


# ---------------------------------------------------------------------------
# Raw-text helpers.  A Python dict cannot carry duplicate keys, so the lossy
# cases are built as JSON text exactly as an external producer would emit it.


def _node(**overrides):
    record = {
        "id": "a",
        "op": "constant",
        "params": {"value": 1.0},
        "dependencies": [],
        "unit": None,
        "metadata": {},
    }
    record.update(overrides)
    return record


def _payload(nodes=None, output="a", **overrides):
    record = {
        "kind": "RateDAG",
        "nodes": [_node()] if nodes is None else nodes,
        "output": output,
        "metadata": {},
    }
    record.update(overrides)
    return record


def _document(payload=None, *, version=SCHEMA_VERSION, kind="RateDAG", **extra):
    document = {
        "schema_version": version,
        "kind": kind,
        "payload": _payload() if payload is None else payload,
    }
    document.update(extra)
    return document


def _envelope_text(**kwargs):
    return json.dumps(_document(**kwargs), ensure_ascii=False, separators=(",", ":"))


def _raw_node(*, params='{"value":1.0}', metadata="{}", extra=""):
    return (
        '{"id":"a","op":"constant","params":'
        + params
        + ',"dependencies":[],"unit":null,"metadata":'
        + metadata
        + extra
        + "}"
    )


def _raw_payload(*, nodes=None, metadata="{}", extra=""):
    return (
        '{"kind":"RateDAG","nodes":['
        + (_raw_node() if nodes is None else nodes)
        + '],"output":"a","metadata":'
        + metadata
        + extra
        + "}"
    )


def _raw_envelope(payload):
    return '{"schema_version":"1.0.0","kind":"RateDAG","payload":' + payload + "}"


def _report_text(testcase, text, decoder=decode_envelope):
    with testcase.assertRaises(ContractError) as capture:
        decoder(text)
    return capture.exception.report


class StrictEnvelopeAssertions(unittest.TestCase):
    """Shared assertion helpers for the diagnostics contract."""

    def assert_diagnostic(self, report, *, code, path):
        self.assertFalse(report.ok)
        self.assertTrue(report.errors)
        first = report.errors[0]
        self.assertEqual(first.code, code)
        self.assertEqual(first.path, path)
        self.assertIs(first.severity, Severity.ERROR)
        self.assertIs(first.stage, DiagnosticStage.PROBLEM)
        self.assertIs(first.blocking_scope, BlockingScope.PROBLEM)
        for diagnostic in report.diagnostics:
            self.assertTrue(diagnostic.path == "" or diagnostic.path.startswith("/"))
        return first

    def assert_rejected(self, text, *, code, path, decoder=decode_envelope):
        return self.assert_diagnostic(_report_text(self, text, decoder), code=code, path=path)


class EnvelopeRoundTripTests(StrictEnvelopeAssertions):
    def test_rate_dag_envelope_roundtrip_preserves_evaluation_and_digest(self):
        dag = RateDAG(
            (
                state("x", domain="nonnegative", unit="1"),
                parameter("K", unit="1"),
                constant("offset", -0.5),
                hill_activate_node("regulated", "x", "K", 2.5, 4.0),
                add("rate", "regulated", "offset"),
            ),
            "rate",
            metadata={
                "source": "synthetic-wp4",
                "labels": ["a", "b"],
                "flags": [True, False, None],
                "nested": {"version": 3, "unit": "1/s"},
                "标签": "速率",
            },
        )

        text = encode_envelope(dag)
        clone = decode_envelope(text)

        self.assertIsInstance(clone, RateDAG)
        self.assertEqual(clone, dag)
        self.assertEqual(clone.to_dict(), dag.to_dict())
        self.assertEqual(stable_digest(clone), stable_digest(dag))
        self.assertEqual(clone.digest, dag.digest)
        for x_value, k_value in ((0.0, 1.3), (0.5, 1.3), (2.0, 0.7)):
            self.assertEqual(
                evaluate(clone, {"x": x_value}, {"K": k_value}),
                evaluate(dag, {"x": x_value}, {"K": k_value}),
            )

        # The encoding is deterministic and the envelope is exactly 3 fields.
        self.assertEqual(encode_envelope(clone), text)
        document = json.loads(text)
        self.assertEqual(sorted(document), ["kind", "payload", "schema_version"])
        self.assertEqual(document["schema_version"], "1.0.0")
        self.assertEqual(document["kind"], "RateDAG")
        self.assertEqual(sorted(document["payload"]), ["kind", "metadata", "nodes", "output"])

    def test_mass_action_roundtrip_keeps_exact_discrete_semantics(self):
        dag = mass_action("a", {"A": 2}, "c", metadata={"case": "exact-combinatorial"})
        clone = decode_envelope(encode_envelope(dag))
        self.assertEqual(clone, dag)
        self.assertEqual(stable_digest(clone), stable_digest(dag))
        for count in (0, 1, 2, 3):
            self.assertEqual(
                evaluate(clone, {"A": count}, {"c": 3.0}),
                evaluate(dag, {"A": count}, {"c": 3.0}),
            )

    def test_metadata_custom_keys_accept_strict_json_values(self):
        metadata = {
            "user": {"keys": [1, 2.5, "x", None, True]},
            "": "",
            "float": 1.25,
            "note": "not a __type__ tag",
        }
        dag = RateDAG(
            (constant("out", 2.0, metadata={"leaf": {"status": "known"}}),),
            "out",
            metadata=metadata,
        )
        clone = decode_envelope(encode_envelope(dag))
        self.assertEqual(clone.metadata.to_dict(), metadata)
        self.assertEqual(clone.output_node.metadata, dag.output_node.metadata)

    def test_minimal_hand_written_envelope_is_accepted(self):
        dag = decode_envelope(_raw_envelope(_raw_payload()))
        self.assertEqual(dag.output, "a")
        self.assertIsNone(dag.output_node.unit)
        self.assertEqual(dag.node_ids, ("a",))
        self.assertEqual(decode_rate_dag_text(dag.to_json()), dag)


class DuplicateAndUnknownFieldTests(StrictEnvelopeAssertions):
    def test_duplicate_nested_key_is_not_last_wins(self):
        # Duplicate inside node metadata.
        self.assert_rejected(
            _raw_envelope(_raw_payload(metadata='{"k":1,"k":2}')),
            code="E-SERIAL-001",
            path="/payload/metadata/k",
        )
        # Duplicate inside operator params.
        self.assert_rejected(
            _raw_envelope(_raw_payload(nodes=_raw_node(params='{"value":1.0,"value":2.0}'))),
            code="E-SERIAL-001",
            path="/payload/nodes/0/params/value",
        )
        # Duplicate at the envelope top level.
        raw = (
            '{"schema_version":"1.0.0","schema_version":"1.0.0",'
            + _raw_envelope(_raw_payload())[1:]
        )
        self.assert_rejected(raw, code="E-SERIAL-001", path="/schema_version")

    def test_unknown_envelope_dag_and_node_fields_are_rejected(self):
        extra_envelope = json.dumps(
            {**_document(), "provenance": "external"},
            separators=(",", ":"),
        )
        self.assert_rejected(extra_envelope, code="E-SCHEMA-001", path="/provenance")

        extra_dag = _envelope_text(payload=_payload(compiled={"backend": "ODE"}))
        self.assert_rejected(extra_dag, code="E-SCHEMA-001", path="/payload/compiled")

        extra_node = _envelope_text(payload=_payload(nodes=[_node(executable="os.system")]))
        self.assert_rejected(extra_node, code="E-SCHEMA-001", path="/payload/nodes/0/executable")

    def test_reflective_type_tag_is_rejected(self):
        self.assert_rejected(
            _envelope_text(payload=_payload(metadata={"__type__": "RateDAG"})),
            code="E-SCHEMA-001",
            path="/payload/metadata/__type__",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(params={"value": 1.0, "__type__": "RateDAG"})])),
            code="E-SCHEMA-001",
            path="/payload/nodes/0/params/__type__",
        )

    def test_unknown_operator_is_rejected(self):
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(op="exec")])),
            code="E-CAP-001",
            path="/payload/nodes/0/op",
        )

    def test_payload_kind_mismatch_is_rejected(self):
        self.assert_rejected(
            _envelope_text(payload=_payload(kind="ModelSpec")),
            code="E-SCHEMA-001",
            path="/payload/kind",
        )


class StructureReuseTests(StrictEnvelopeAssertions):
    def test_decoding_reuses_rate_dag_structure_validation(self):
        dangling = _payload(
            nodes=[_node(id="a", op="add", params={}, dependencies=["missing"])],
            output="a",
        )
        self.assert_rejected(
            _envelope_text(payload=dangling),
            code="E-REF-001",
            path="/payload/nodes/a/dependencies",
        )

        cycle = _payload(
            nodes=[
                _node(id="a", op="neg", params={}, dependencies=["b"]),
                _node(id="b", op="neg", params={}, dependencies=["a"]),
            ],
            output="a",
        )
        cycle_error = self.assert_diagnostic(
            _report_text(self, _envelope_text(payload=cycle)),
            code="E-REF-001",
            path="/payload/nodes",
        )
        self.assertIn("acyclic", str(cycle_error.expected))

    def test_payload_and_node_records_require_objects(self):
        self.assert_rejected(
            _envelope_text(payload=[1, 2, 3]),
            code="E-SCHEMA-001",
            path="/payload",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[42])),
            code="E-SCHEMA-001",
            path="/payload/nodes/0",
        )


class VersionAndKindTests(StrictEnvelopeAssertions):
    def test_unknown_version_and_kind_rejected(self):
        self.assert_rejected(
            _envelope_text(version="2.0.0"),
            code="E-SCHEMA-001",
            path="/schema_version",
        )
        # ``ModelSpec`` is a registered kind now; use a genuinely unknown one.
        self.assert_rejected(
            _envelope_text(kind="CompiledProblem"),
            code="E-SCHEMA-001",
            path="/kind",
        )
        self.assert_rejected(
            _envelope_text(version=None),
            code="E-SCHEMA-001",
            path="/schema_version",
        )
        document = _document()
        del document["kind"]
        self.assert_rejected(
            json.dumps(document, separators=(",", ":")),
            code="E-SCHEMA-001",
            path="/kind",
        )

    def test_malformed_json_and_non_object_roots_are_rejected(self):
        self.assert_rejected("{", code="E-SERIAL-001", path="")
        self.assert_rejected("[]", code="E-SCHEMA-001", path="")
        self.assert_rejected('"text"', code="E-SCHEMA-001", path="")
        self.assert_rejected("", code="E-SERIAL-001", path="")
        self.assert_diagnostic(_report_text(self, 42), code="E-SERIAL-001", path="")
        self.assertEqual(decode_envelope(encode_envelope(constant_dag()).encode("utf-8")), constant_dag())


def constant_dag():
    return RateDAG((constant("out", 1.0),), "out")


class MissingAndNonStrictPayloadTests(StrictEnvelopeAssertions):
    def test_missing_required_fields_are_rejected(self):
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[], output="a", metadata={})).replace(
                '"nodes":[],', ""
            ),
            code="E-SCHEMA-001",
            path="/payload/nodes",
        )
        payload_without_output = {"kind": "RateDAG", "nodes": [_node()]}
        self.assert_rejected(
            _envelope_text(payload=payload_without_output),
            code="E-SCHEMA-001",
            path="/payload/output",
        )
        node_without_id = {key: value for key, value in _node().items() if key != "id"}
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[node_without_id])),
            code="E-SCHEMA-001",
            path="/payload/nodes/0/id",
        )
        node_without_op = {key: value for key, value in _node().items() if key != "op"}
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[node_without_op])),
            code="E-SCHEMA-001",
            path="/payload/nodes/0/op",
        )

    def test_null_does_not_satisfy_required_fields(self):
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(id=None)])),
            code="E-SERIAL-001",
            path="/payload/nodes/0/id",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(op=None)])),
            code="E-SERIAL-001",
            path="/payload/nodes/0/op",
        )
        self.assert_rejected(
            _envelope_text(payload={"kind": "RateDAG", "nodes": [_node()], "output": None}),
            code="E-SERIAL-001",
            path="/payload/output",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(dependencies=None)])),
            code="E-SCHEMA-001",
            path="/payload/nodes/0/dependencies",
        )

    def test_nonfinite_numbers_are_rejected(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token):
                self.assert_rejected(
                    _raw_envelope(_raw_payload(nodes=_raw_node(params='{"value":' + token + "}"))),
                    code="E-NUM-001",
                    path="/payload/nodes/0/params/value",
                )
        self.assert_rejected(
            _raw_envelope(_raw_payload(metadata='{"k":Infinity}')),
            code="E-NUM-001",
            path="/payload/metadata/k",
        )

    def test_unsafe_integers_and_non_nfc_strings_are_rejected(self):
        self.assert_rejected(
            _raw_envelope(_raw_payload(nodes=_raw_node(params='{"value":9007199254740992}'))),
            code="E-SERIAL-001",
            path="/payload/nodes/0/params/value",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(nodes=[_node(id="e\u0301")])),
            code="E-SERIAL-001",
            path="/payload/nodes/0/id",
        )
        self.assert_rejected(
            _envelope_text(payload=_payload(metadata={"note": "e\u0301"})),
            code="E-SERIAL-001",
            path="/payload/metadata/note",
        )
        # Escaped lone surrogate: JSON accepts the escape, strict reading does not.
        self.assert_rejected(
            _raw_envelope(_raw_payload(nodes=_raw_node().replace('"id":"a"', '"id":"\\ud800"'))),
            code="E-SERIAL-001",
            path="/payload/nodes/0/id",
        )


class EncodeRejectionTests(StrictEnvelopeAssertions):
    def _encode_report(self, value):
        with self.assertRaises(ContractError) as capture:
            encode_envelope(value)
        return capture.exception.report

    def assert_encode_rejected(self, value, *, code, path):
        return self.assert_diagnostic(self._encode_report(value), code=code, path=path)

    def test_encode_rejects_unsafe_values_and_reflective_content(self):
        big = RateDAG((constant("out", 1.0),), "out", metadata={"big": SAFE_INTEGER_LIMIT + 1})
        self.assert_encode_rejected(
            big,
            code="E-SERIAL-001",
            path="/payload/metadata/big",
        )
        non_nfc = RateDAG((constant("out", 1.0),), "out", metadata={"note": "e\u0301"})
        self.assert_encode_rejected(
            non_nfc,
            code="E-SERIAL-001",
            path="/payload/metadata/note",
        )
        reflective = RateDAG((constant("out", 1.0),), "out", metadata={"__type__": "RateDAG"})
        self.assert_encode_rejected(
            reflective,
            code="E-SCHEMA-001",
            path="/payload/metadata/__type__",
        )

    def test_encode_rejects_values_outside_the_supported_kind_table(self):
        self.assert_encode_rejected(
            {"kind": "RateDAG"},
            code="E-SCHEMA-001",
            path="",
        )


class LegacyBareReaderTests(StrictEnvelopeAssertions):
    def test_legacy_bare_dag_uses_strict_reader(self):
        dag = mass_action("a", {"A": 2}, "c", metadata={"legacy": True})
        text = dag.to_json()

        self.assertEqual(RateDAG.from_json(text), dag)
        self.assertEqual(RateDAG.from_json(text.encode("utf-8")), dag)
        self.assertEqual(decode_rate_dag_text(text), dag)
        self.assertEqual(stable_digest(RateDAG.from_json(text)), stable_digest(dag))

        # Pre-envelope text may omit the optional ``kind`` field (legacy default).
        record = dag.to_dict()
        del record["kind"]
        self.assertEqual(RateDAG.from_json(json.dumps(record, ensure_ascii=False)), dag)

    def test_legacy_bare_rejects_lossy_text(self):
        # Unknown node field would previously have been silently dropped.
        self.assert_rejected(
            _raw_payload(nodes=_raw_node(extra=',"written_by":"other"')),
            code="E-SCHEMA-001",
            path="/nodes/0/written_by",
            decoder=decode_rate_dag_text,
        )
        # Duplicate keys.
        self.assert_rejected(
            _raw_payload(nodes=_raw_node(metadata='{"k":1,"k":2}')),
            code="E-SERIAL-001",
            path="/nodes/0/metadata/k",
            decoder=decode_rate_dag_text,
        )
        # Non-finite constants.
        self.assert_rejected(
            _raw_payload(nodes=_raw_node(params='{"value":NaN}')),
            code="E-NUM-001",
            path="/nodes/0/params/value",
            decoder=decode_rate_dag_text,
        )
        # The bare reader does not accept a v1 envelope; use decode_envelope.
        envelope = encode_envelope(constant_dag())
        with self.assertRaises(ContractError):
            RateDAG.from_json(envelope)


class DictAndTextStrictnessTests(StrictEnvelopeAssertions):
    """RP-3: the mapping and text entry points share one strict validator.

    ``RateDAG.from_dict`` is no longer the lenient sibling of
    ``RateDAG.from_json``: a misspelled field must fail on both paths with the
    same registered code and JSON-Pointer path.  The only text-only checks are
    duplicate raw keys and non-finite JSON tokens, which a materialized
    mapping cannot carry.
    """

    def _report(self, decoder, value):
        with self.assertRaises(ContractError) as capture:
            decoder(value)
        return capture.exception.report

    def assert_same_rejection(self, payload, *, code, path):
        """Assert dict and JSON reject ``payload`` identically."""

        mapping_report = self._report(RateDAG.from_dict, payload)
        text_report = self._report(
            RateDAG.from_json, json.dumps(payload, ensure_ascii=False)
        )
        for report in (mapping_report, text_report):
            self.assert_diagnostic(report, code=code, path=path)
        self.assertEqual(
            [(item.code, item.path) for item in mapping_report.diagnostics],
            [(item.code, item.path) for item in text_report.diagnostics],
            "dict and JSON must report the same diagnostics",
        )
        return mapping_report, text_report

    def test_dict_and_json_reject_same_unknown_pointer(self):
        # Top-level DAG field; '~' and '/' must be JSON-Pointer escaped.
        top = _payload()
        top["extra/~"] = 1
        self.assert_same_rejection(top, code="E-SCHEMA-001", path="/extra~1~0")
        top = _payload()
        top["a/b~c"] = 1
        self.assert_same_rejection(top, code="E-SCHEMA-001", path="/a~1b~0c")

        # Node-level unknown field.
        node = _node()
        node["extra/~"] = 1
        self.assert_same_rejection(
            _payload(nodes=[node]), code="E-SCHEMA-001", path="/nodes/0/extra~1~0"
        )
        self.assert_same_rejection(
            _payload(nodes=[_node(written_by="other")]),
            code="E-SCHEMA-001",
            path="/nodes/0/written_by",
        )

        # The v1 envelope prefixes the identical pointer with /payload.
        envelope_report = self._report(
            decode_envelope,
            _envelope_text(payload=_payload(nodes=[_node(executable="os.system")])),
        )
        self.assert_diagnostic(
            envelope_report, code="E-SCHEMA-001", path="/payload/nodes/0/executable"
        )

    def test_dict_and_json_reject_same_lossy_values(self):
        # Unsafe integer inside node params.
        self.assert_same_rejection(
            _payload(nodes=[_node(params={"value": SAFE_INTEGER_LIMIT + 1})]),
            code="E-SERIAL-001",
            path="/nodes/0/params/value",
        )
        # Non-finite floats in user metadata (code: E-NUM-001).
        for token in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(token=repr(token)):
                self.assert_same_rejection(
                    _payload(metadata={"k": token}),
                    code="E-NUM-001",
                    path="/metadata/k",
                )
        # Non-NFC values and keys (code: E-SERIAL-001).
        self.assert_same_rejection(
            _payload(metadata={"note": "e\u0301"}),
            code="E-SERIAL-001",
            path="/metadata/note",
        )
        self.assert_same_rejection(
            _payload(metadata={"e\u0301": 1}),
            code="E-SERIAL-001",
            path="/metadata/e\u0301",
        )
        # Reflective type tag (code: E-SCHEMA-001).
        self.assert_same_rejection(
            _payload(metadata={"__type__": "RateDAG"}),
            code="E-SCHEMA-001",
            path="/metadata/__type__",
        )

    def test_dict_rejects_non_json_values_text_cannot_represent(self):
        report = self._report(RateDAG.from_dict, _payload(metadata={"k": object()}))
        self.assert_diagnostic(report, code="E-SERIAL-001", path="/metadata/k")

    def test_legacy_valid_json_and_dict_still_roundtrip(self):
        dag = RateDAG(
            (
                state("x", domain="nonnegative", unit="1"),
                parameter("K", unit="1"),
                constant("offset", -0.5),
                hill_activate_node("regulated", "x", "K", 2.5, 4.0),
                add("rate", "regulated", "offset"),
            ),
            "rate",
            metadata={"source": "synthetic-rp3", "nested": {"version": 3}, "标签": "速率"},
        )
        legacy = dag.to_dict()
        clones = (
            RateDAG.from_dict(legacy),
            RateDAG.from_json(dag.to_json()),
            decode_rate_dag_payload(legacy),
        )
        for clone in clones:
            self.assertEqual(clone, dag)
            self.assertEqual(clone.to_dict(), legacy)
            self.assertEqual(clone.digest, dag.digest)
            self.assertEqual(stable_digest(clone), stable_digest(dag))
            for x_value, k_value in ((0.0, 1.3), (0.5, 1.3), (2.0, 0.7)):
                self.assertEqual(
                    evaluate(clone, {"x": x_value}, {"K": k_value}),
                    evaluate(dag, {"x": x_value}, {"K": k_value}),
                )

        # Legacy optional ``kind`` field and Python tuples in place of JSON
        # arrays remain accepted by the mapping entry point.
        without_kind = dag.to_dict()
        del without_kind["kind"]
        self.assertEqual(RateDAG.from_dict(without_kind), dag)
        tuple_record = dag.to_dict()
        tuple_record["nodes"] = tuple(dict(node) for node in tuple_record["nodes"])
        self.assertEqual(RateDAG.from_dict(tuple_record), dag)

    def test_duplicate_raw_text_keys_rejected_before_materialization(self):
        self.assert_rejected(
            _raw_payload(metadata='{"k":1,"k":2}'),
            code="E-SERIAL-001",
            path="/metadata/k",
            decoder=RateDAG.from_json,
        )
        self.assert_rejected(
            _raw_payload(nodes=_raw_node(params='{"value":1.0,"value":2.0}')),
            code="E-SERIAL-001",
            path="/nodes/0/params/value",
            decoder=RateDAG.from_json,
        )
        # A parsed mapping can no longer carry the duplicate; strict dict
        # decoding accepts the unambiguous record instead of guessing.
        record = json.loads(_raw_payload(metadata='{"k":1}'))
        record["metadata"]["k"] = 2
        self.assertEqual(
            RateDAG.from_dict(record),
            RateDAG.from_json(_raw_payload(metadata='{"k":2}')),
        )

    def test_lenient_mapping_reader_is_retired(self):
        payload = _payload(compiled={"backend": "ODE"})
        payload["nodes"][0]["executable"] = "os.system"

        with self.assertRaises(ContractError) as capture:
            RateDAG.from_dict(payload)
        self.assertEqual(capture.exception.report.errors[0].code, "E-SCHEMA-001")

        # The former ``strict=False`` escape hatch no longer exists: the
        # mapping entry point is strict-only and rejects the extra keyword
        # instead of silently dropping unknown fields.
        with self.assertRaises(TypeError):
            RateDAG.from_dict(payload, strict=False)


class RateNodeStrictDefaultTests(StrictEnvelopeAssertions):
    """NX-2: the public ``RateNode.from_dict`` reader is strict by default.

    It reuses the DAG payload reader's strict tree prechecks and the same node
    record reader, but reports JSON-Pointer paths relative to the node root.
    The deprecated ``strict=False`` node escape hatch keeps the pre-2026-12
    lenient behaviour; the ``RateDAG`` mapping entry point is strict-only and
    no longer accepts a ``strict`` keyword.
    """

    def _node_report(self, record, **kwargs):
        with self.assertRaises(ContractError) as capture:
            RateNode.from_dict(record, **kwargs)
        return capture.exception.report

    def _dag_report(self, payload):
        with self.assertRaises(ContractError) as capture:
            RateDAG.from_dict(payload)
        return capture.exception.report

    def assert_node_rejected(self, record, *, code, path):
        return self.assert_diagnostic(self._node_report(record), code=code, path=path)

    def test_valid_node_records_roundtrip(self):
        nodes = (
            RateNode("physical_time", "time"),
            constant("out", 2.5, unit="1/s", metadata={"source": "nx2"}),
            mass_action(
                "rate", {"A": 2}, "c", metadata={"case": "exact-combinatorial"}
            ).output_node,
            hill_activate_node("regulated", "x", "K", 2.5, 4.0),
            add("total", "a", "b"),
        )
        for node in nodes:
            with self.subTest(node=node.id):
                clone = RateNode.from_dict(node.to_dict())
                self.assertEqual(clone, node)
                self.assertEqual(clone.to_dict(), node.to_dict())

        # Optional fields may be omitted, and Python tuples stand in for the
        # JSON arrays emitted by ``to_dict``.
        self.assertEqual(RateNode.from_dict({"id": "t", "op": "time"}), RateNode("t", "time"))
        self.assertEqual(
            RateNode.from_dict({"id": "total", "op": "add", "dependencies": ("a", "b")}),
            add("total", "a", "b"),
        )
        # A JSON-safe integer boundary value remains accepted.
        boundary = RateNode.from_dict(
            {"id": "k", "op": "constant", "params": {"value": SAFE_INTEGER_LIMIT}}
        )
        self.assertEqual(boundary.params["value"], SAFE_INTEGER_LIMIT)

    def test_does_not_invent_or_validate_dag_structure(self):
        # Resolving dependencies and fabricating a DAG/output are RateDAG
        # invariants; the node reader only reads the node record.
        node = RateNode.from_dict({"id": "out", "op": "add", "dependencies": ["missing"]})
        self.assertIsInstance(node, RateNode)
        self.assertEqual(node.dependencies, ("missing",))
        # A full DAG record is not a node record: no node envelope is invented.
        with self.assertRaises(ContractError) as capture:
            RateNode.from_dict(constant_dag().to_dict())
        first = capture.exception.report.errors[0]
        self.assertEqual(first.code, "E-SCHEMA-001")
        self.assertEqual(first.path, "/kind")

    def test_unknown_and_required_fields_are_rejected_at_node_root(self):
        self.assert_node_rejected(
            {"id": "a", "op": "time", "typo": 1},
            code="E-SCHEMA-001",
            path="/typo",
        )
        # JSON-Pointer escaping is applied from the node root too.
        self.assert_node_rejected(
            {"id": "a", "op": "time", "a/b~c": 1},
            code="E-SCHEMA-001",
            path="/a~1b~0c",
        )
        self.assert_node_rejected({"op": "time"}, code="E-SCHEMA-001", path="/id")
        self.assert_node_rejected({"id": "a"}, code="E-SCHEMA-001", path="/op")
        self.assert_node_rejected({"id": "a", "op": "constant"}, code="E-SERIAL-001", path="/params/value")

    def test_non_nfc_strings_and_keys_are_rejected_at_node_root(self):
        self.assert_node_rejected({"id": "e\u0301", "op": "time"}, code="E-SERIAL-001", path="/id")
        self.assert_node_rejected({"id": "a", "op": "time", "unit": "e\u0301"}, code="E-SERIAL-001", path="/unit")
        self.assert_node_rejected(
            {"id": "a", "op": "constant", "params": {"value": 1.0}, "metadata": {"note": "e\u0301"}},
            code="E-SERIAL-001",
            path="/metadata/note",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": {"e\u0301": 1}},
            code="E-SERIAL-001",
            path="/metadata/e\u0301",
        )

    def test_unsafe_integers_and_nonfinite_numbers_are_rejected(self):
        self.assert_node_rejected(
            {"id": "a", "op": "constant", "params": {"value": SAFE_INTEGER_LIMIT + 1}},
            code="E-SERIAL-001",
            path="/params/value",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": {"k": SAFE_INTEGER_LIMIT + 1}},
            code="E-SERIAL-001",
            path="/metadata/k",
        )
        for token in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(token=repr(token)):
                self.assert_node_rejected(
                    {"id": "a", "op": "constant", "params": {"value": token}},
                    code="E-NUM-001",
                    path="/params/value",
                )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": {"k": float("nan")}},
            code="E-NUM-001",
            path="/metadata/k",
        )
        # Native objects are not JSON data and never reach construction.
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": {"k": object()}},
            code="E-SERIAL-001",
            path="/metadata/k",
        )

    def test_reflective_type_tag_is_rejected_at_node_root(self):
        self.assert_node_rejected(
            {"id": "a", "op": "constant", "params": {"value": 1.0, "__type__": "RateNode"}},
            code="E-SCHEMA-001",
            path="/params/__type__",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": {"__type__": "RateNode"}},
            code="E-SCHEMA-001",
            path="/metadata/__type__",
        )

    def test_dependency_and_field_types_are_rejected(self):
        self.assert_node_rejected(
            {"id": "a", "op": "add", "dependencies": [1]},
            code="E-SCHEMA-001",
            path="/dependencies/0",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "add", "dependencies": "x"},
            code="E-SCHEMA-001",
            path="/dependencies",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "params": []},
            code="E-SCHEMA-001",
            path="/params",
        )
        self.assert_node_rejected(
            {"id": "a", "op": "time", "metadata": []},
            code="E-SCHEMA-001",
            path="/metadata",
        )
        self.assert_node_rejected(42, code="E-SCHEMA-001", path="")

    def test_semantic_diagnostics_keep_node_root_pointers(self):
        # Construction errors raised inside ``__post_init__`` are re-rooted at
        # the node root instead of leaking ``/id``-style prefixes.
        self.assert_node_rejected({"id": "a", "op": "exec"}, code="E-CAP-001", path="/op")
        self.assert_node_rejected(
            {"id": "a", "op": "neg", "dependencies": ["a", "b"]},
            code="E-REF-001",
            path="/dependencies",
        )

    def test_nested_dag_diagnostics_prefix_the_node_root(self):
        # The node reader is shared, so the DAG decoder only adds the
        # ``/nodes/<index>`` prefix and keeps code and field pointer.
        record = _node(written_by="other")
        node_report = self._node_report(record)
        self.assert_diagnostic(node_report, code="E-SCHEMA-001", path="/written_by")
        dag_report = self._dag_report(_payload(nodes=[record]))
        self.assert_diagnostic(dag_report, code="E-SCHEMA-001", path="/nodes/0/written_by")
        self.assertEqual(
            [(item.code, item.path) for item in dag_report.diagnostics],
            [("E-SCHEMA-001", "/nodes/0/written_by")],
        )

    def test_node_escape_hatch_remains_but_dag_kwarg_is_rejected(self):
        record = {"id": "a", "op": "time", "typo": 1}
        with self.assertRaises(ContractError):
            RateNode.from_dict(record)
        lenient = RateNode.from_dict(record, strict=False)
        self.assertEqual(lenient, RateNode("a", "time"))
        self.assertEqual(lenient.to_dict(), RateNode("a", "time").to_dict())

        # The DAG mapping path is strict-only: the former lenient keyword is
        # no longer accepted at all.
        payload = _payload()
        payload["nodes"][0]["executable"] = "os.system"
        with self.assertRaises(TypeError):
            RateDAG.from_dict(payload, strict=False)


# ---------------------------------------------------------------------------
# Declaration envelope (unfreeze F: ModelSpec / ProblemSpec v1 slice)
#
# The declaration payload is the canonical ``__type__``-tagged spec structure.
# These fixtures exercise the real reachable shape: a RateDAG-bearing reaction
# channel, a regulation channel, a HARD constraint, an observation kernel, and
# a problem with a point initial condition, ordered events and a volume/unit
# approximation record.


def model_fixture():
    """A valid ModelSpec with a RateDAG channel, constraint and observation kernel."""

    return ModelSpec(
        blocks=(
            ModelBlock(
                "core",
                variables=("X",),
                contributions=("birth", "death"),
                constraints=("mass_balance",),
            ),
        ),
        entities=(EntitySpec("X", "species", name="X", metadata={"source": ["declared"]}),),
        variables=(VariableSpec("X", "X", "state", "core", (), (), "molecule", "nonnegative_integer"),),
        parameters=(
            ParameterSpec("k_birth", "1/s", "nonnegative", bounds=(0.0, None)),
            ParameterSpec("k_death", "1/s", "nonnegative"),
        ),
        channels=(
            ReactionSpec(
                "birth",
                {},
                {"X": 1},
                mass_action("birth_rate", {}, "k_birth"),
                evidence={"source": "declared"},
            ),
            ReactionSpec("death", {"X": 1}, {}, mass_action("death_rate", {"X": 1}, "k_death")),
            RegulationSpec("feedback", "X", "birth", "birth_rate", {"kind": "hill"}),
        ),
        observations=(
            ObservationKernel(
                "count",
                ("X",),
                ("time",),
                "molecule",
                "nonnegative",
                {"kind": "identity"},
                {"kind": "poisson"},
                {"design": "declared"},
            ),
        ),
        interventions=(
            InterventionDirective(
                stage="structure",
                spec_ref="structure-record",
                resolved_targets=(("channel", "birth"),),
                operator="set",
            ),
        ),
        constraints=(
            ConstraintSpec(
                "mass_balance",
                "conservation",
                {"state": "X"},
                "TRAJECTORY",
                (),
                {"rule": "dX = birth - death"},
                {"abs": 1e-9},
                {"certificate": "declared"},
                "HARD",
            ),
        ),
        state_order=("X",),
        channel_order=("birth", "death", "feedback"),
    )


def approximation_fixture(record_id, source_level="count"):
    return ApproximationRecord(
        record_id,
        "birth-death",
        source_level,
        "concentration",
        assumptions=("large_count",),
        dropped_terms=(),
        validity_domain={"t": True},
        tolerance={"w": 0.1},
        scaling={"state": "x=X/Omega"},
        units={"X": "molecule/L"},
        volume=20.0,
    )


def problem_fixture(model=None):
    """A valid ProblemSpec with a point initial, ordered events and approximations."""

    def event(spec_ref, value, time, order):
        directive = InterventionDirective(
            stage="event",
            spec_ref=spec_ref,
            resolved_targets=(("variable", "X"),),
            operator="set",
            value=value,
            unit="molecule",
            time=time,
            order=order,
        )
        return ScheduledEvent(directive)

    return ProblemSpec(
        model=model_fixture() if model is None else model,
        parameter_bindings={"k_birth": 2.0, "k_death": 0.5},
        initial=StateInitial({"X": 2}),
        time_span=(0.0, 2.0),
        boundary={"kind": "none"},
        inputs={},
        context={"data_role": "demonstration_only"},
        scheduled_events=(
            event("event-record-0", 3, 0.5, 0),
            event("event-record-1", 4, 1.0, 1),
        ),
        # Declared order is deliberately not sorted by ID: arrays keep it.
        approximations=(
            approximation_fixture("zeta_scale"),
            approximation_fixture("alpha_scale"),
        ),
        output_grid=(0.0, 1.0, 2.0),
    )


def declaration_document(spec):
    return json.loads(encode_declaration(spec))


def declaration_text(document):
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))


def mutated_declaration(spec, mutate):
    document = declaration_document(spec)
    mutate(document["payload"])
    return declaration_text(document)


class DeclarationRoundTripTests(StrictEnvelopeAssertions):
    def test_model_spec_roundtrip_preserves_canonical_json_digest_and_validation(self):
        model = model_fixture()
        self.assertTrue(validate_model(model).ok)

        text = encode_declaration(model)
        clone = decode_declaration(text)

        self.assertIsInstance(clone, ModelSpec)
        self.assertEqual(clone, model)
        self.assertEqual(canonical_json(clone), canonical_json(model))
        self.assertEqual(stable_digest(clone), stable_digest(model))
        self.assertEqual(clone.model_digest, model.model_digest)
        self.assertTrue(validate_model(clone).ok)
        self.assertEqual(encode_declaration(clone), text)

        # The RateDAG channel is rebuilt as a RateDAG, not left as a plain dict.
        rate_dag = clone.channels[0].rate_dag
        self.assertIsInstance(rate_dag, RateDAG)
        self.assertEqual(rate_dag.to_dict(), model.channels[0].rate_dag.to_dict())
        self.assertEqual(rate_dag.digest, model.channels[0].rate_dag.digest)
        self.assertIsInstance(clone.observations[0], ObservationKernel)
        self.assertEqual(clone.observations[0].state_refs, ("X",))
        self.assertEqual(clone.constraints[0].hardness.value, "HARD")

        document = json.loads(text)
        self.assertEqual(sorted(document), ["kind", "payload", "schema_version"])
        self.assertEqual(document["schema_version"], SCHEMA_VERSION)
        self.assertEqual(document["kind"], "ModelSpec")
        payload = document["payload"]
        self.assertEqual(payload["__type__"], "ModelSpec")
        self.assertEqual(payload["entities"][0]["__type__"], "EntitySpec")
        # A nested RateDAG keeps its public record shape (kind/nodes/output),
        # never an invented __type__ tag.
        self.assertEqual(payload["channels"][0]["rate_dag"]["kind"], "RateDAG")
        self.assertNotIn("__type__", payload["channels"][0]["rate_dag"])

    def test_problem_spec_roundtrip_preserves_order_approximations_and_digest(self):
        problem = problem_fixture()
        self.assertTrue(validate_problem(problem).ok)

        text = encode_declaration(problem)
        clone = decode_declaration(text)

        self.assertIsInstance(clone, ProblemSpec)
        self.assertEqual(clone, problem)
        self.assertEqual(canonical_json(clone), canonical_json(problem))
        self.assertEqual(clone.problem_digest, problem.problem_digest)
        self.assertEqual(clone.model_digest, problem.model_digest)
        self.assertEqual(clone.parent_digest, problem.parent_digest)
        self.assertTrue(validate_problem(clone).ok)
        self.assertEqual(encode_declaration(clone), text)
        self.assertEqual(clone.output_grid, (0.0, 1.0, 2.0))

        # The initial-condition variant survives as the same discriminated type.
        self.assertIsInstance(clone.initial, StateInitial)
        self.assertEqual(dict(clone.initial.x0), {"X": 2})

        # Ordered events: time and explicit order keep their declared sequence.
        self.assertEqual(
            [(item.time, item.order) for item in clone.scheduled_events],
            [(0.5, 0), (1.0, 1)],
        )
        self.assertEqual(
            [item.directive.spec_ref for item in clone.scheduled_events],
            ["event-record-0", "event-record-1"],
        )

        # Arrays are not sorted: declared approximation order is preserved.
        self.assertEqual(
            [item.id for item in clone.approximations],
            ["zeta_scale", "alpha_scale"],
        )
        approximation = clone.approximations[0]
        self.assertEqual(dict(approximation.units), {"X": "molecule/L"})
        self.assertEqual(approximation.volume, 20.0)
        self.assertEqual(dict(approximation.scaling), {"state": "x=X/Omega"})
        self.assertEqual(dict(approximation.tolerance), {"w": 0.1})
        self.assertEqual(dict(approximation.validity_domain), {"t": True})

    def test_minimal_hand_written_declaration_uses_dataclass_defaults(self):
        raw = declaration_text(
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "ModelSpec",
                "payload": {"__type__": "ModelSpec"},
            }
        )
        clone = decode_declaration(raw)
        self.assertIsInstance(clone, ModelSpec)
        self.assertEqual(clone, ModelSpec())
        self.assertTrue(validate_model(clone).ok)

    def test_envelope_dispatches_both_declaration_kinds(self):
        model = model_fixture()
        problem = problem_fixture(model)
        self.assertEqual(decode_envelope(encode_declaration(model)), model)
        self.assertEqual(decode_envelope(encode_declaration(problem)), problem)
        # ``decode_envelope`` keeps the RateDAG kind working.
        dag = constant_dag()
        self.assertEqual(decode_envelope(encode_envelope(dag)), dag)
        # ``decode_declaration`` only serves the declaration kinds.
        self.assert_rejected(
            encode_envelope(dag),
            code="E-SCHEMA-001",
            path="/kind",
            decoder=decode_declaration,
        )

    def test_encode_declaration_rejects_unsupported_values(self):
        def report(value):
            with self.assertRaises(ContractError) as capture:
                encode_declaration(value)
            return capture.exception.report

        for value in (constant_dag(), {"kind": "ModelSpec"}, 42, None):
            with self.subTest(value=type(value).__name__):
                self.assert_diagnostic(report(value), code="E-SCHEMA-001", path="")

        # ``encode_envelope`` keeps refusing the declaration kinds.
        with self.assertRaises(ContractError) as capture:
            encode_envelope(model_fixture())
        self.assert_diagnostic(capture.exception.report, code="E-SCHEMA-001", path="")

    def test_encode_rejects_a_type_tag_smuggled_through_user_data(self):
        model = ModelSpec(
            entities=(EntitySpec("X", "species", metadata={"__type__": "ShellSpec"}),)
        )
        with self.assertRaises(ContractError) as capture:
            encode_declaration(model)
        self.assert_diagnostic(
            capture.exception.report,
            code="E-SCHEMA-001",
            path="/payload/entities/0/metadata/__type__",
        )


class DeclarationNegativeTests(StrictEnvelopeAssertions):
    def _rejected(self, text, *, code, path):
        return self.assert_rejected(text, code=code, path=path, decoder=decode_declaration)

    def test_unknown_type_tag_and_unknown_kind_are_rejected(self):
        self._rejected(
            mutated_declaration(model_fixture(), lambda payload: payload.__setitem__("__type__", "ShellSpec")),
            code="E-SCHEMA-001",
            path="/payload/__type__",
        )
        # A nested unknown tag is rejected at its own pointer.
        def nest_unknown(payload):
            payload["entities"][0]["metadata"] = {"__type__": "Callable"}

        self._rejected(
            mutated_declaration(model_fixture(), nest_unknown),
            code="E-SCHEMA-001",
            path="/payload/entities/0/metadata/__type__",
        )
        document = declaration_document(model_fixture())
        document["kind"] = "CompiledProblem"
        self._rejected(declaration_text(document), code="E-SCHEMA-001", path="/kind")
        document = declaration_document(model_fixture())
        document["kind"] = "RateDAG"
        self._rejected(declaration_text(document), code="E-SCHEMA-001", path="/kind")

    def test_unknown_per_class_fields_are_rejected(self):
        self._rejected(
            mutated_declaration(
                model_fixture(), lambda payload: payload.__setitem__("compiled", {"backend": "ODE"})
            ),
            code="E-SCHEMA-001",
            path="/payload/compiled",
        )
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["entities"][0].__setitem__("executable", "os.system"),
            ),
            code="E-SCHEMA-001",
            path="/payload/entities/0/executable",
        )
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["parameters"][0].__setitem__("priorish", 1),
            ),
            code="E-SCHEMA-001",
            path="/payload/parameters/0/priorish",
        )

    def test_duplicate_keys_are_rejected_on_the_raw_text(self):
        text = encode_declaration(model_fixture())
        duplicate = text.replace(
            '"__type__":"ModelSpec"',
            '"__type__":"ModelSpec","__type__":"ModelSpec"',
            1,
        )
        self.assertNotEqual(duplicate, text)
        self._rejected(duplicate, code="E-SERIAL-001", path="/payload/__type__")

    def test_unsafe_integers_and_nonfinite_numbers_are_rejected(self):
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["variables"][0].__setitem__(
                    "shape", [SAFE_INTEGER_LIMIT + 1]
                ),
            ),
            code="E-SERIAL-001",
            path="/payload/variables/0/shape/0",
        )
        # ``json.dumps`` emits the raw ``NaN`` token; the strict reader rejects it.
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["parameters"][0].__setitem__(
                    "bounds", [float("nan"), None]
                ),
            ),
            code="E-NUM-001",
            path="/payload/parameters/0/bounds/0",
        )

    def test_non_nfc_text_and_non_object_payload_are_rejected(self):
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["entities"][0].__setitem__("id", "e\u0301"),
            ),
            code="E-SERIAL-001",
            path="/payload/entities/0/id",
        )
        self._rejected(
            mutated_declaration(model_fixture(), lambda payload: payload.__setitem__("__type__", 42)),
            code="E-SCHEMA-001",
            path="/payload/__type__",
        )
        document = declaration_document(model_fixture())
        document["payload"] = []
        self._rejected(declaration_text(document), code="E-SCHEMA-001", path="/payload")
        document = declaration_document(model_fixture())
        document["payload"] = {"kind": "ModelSpec"}
        self._rejected(declaration_text(document), code="E-SCHEMA-001", path="/payload")

    def test_wrong_version_is_rejected_without_migration(self):
        text = encode_declaration(model_fixture())
        for version in ("2.0.0", "0.9.0", ""):
            with self.subTest(version=version):
                self._rejected(
                    text.replace('"1.0.0"', json.dumps(version), 1),
                    code="E-SCHEMA-001",
                    path="/schema_version",
                )

    def test_kind_payload_mismatch_is_rejected(self):
        model_document = declaration_document(model_fixture())
        model_document["kind"] = "ProblemSpec"
        self._rejected(
            declaration_text(model_document),
            code="E-SCHEMA-001",
            path="/payload/__type__",
        )
        problem_document = declaration_document(problem_fixture())
        problem_document["kind"] = "ModelSpec"
        self._rejected(
            declaration_text(problem_document),
            code="E-SCHEMA-001",
            path="/payload/__type__",
        )

    def test_invalid_and_dangling_declarations_are_rejected_after_validation(self):
        # A dangling variable→entity reference is a model-level failure,
        # re-rooted under /payload instead of leaking the bare spec pointer.
        self._rejected(
            mutated_declaration(
                model_fixture(), lambda payload: payload.__setitem__("entities", [])
            ),
            code="E-SCHEMA-001",
            path="/payload/variables/0/entity_id",
        )
        # A reaction whose declared rate DAG is absent.
        self._rejected(
            mutated_declaration(
                model_fixture(),
                lambda payload: payload["channels"][0].__setitem__("rate_dag", None),
            ),
            code="E-SCHEMA-001",
            path="/payload/channels/0/rate_dag",
        )
        # A problem-level time-order failure is also rooted under /payload.
        self._rejected(
            mutated_declaration(
                problem_fixture(),
                lambda payload: payload.__setitem__("output_grid", [0.0, 2.0, 1.0]),
            ),
            code="E-TIME-001",
            path="/payload/output_grid/2",
        )


if __name__ == "__main__":
    unittest.main()
