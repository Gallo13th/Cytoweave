"""Stage M-1 source lock, synthetic fixture and literature-claim tests.

The tests pin the properties M-1 must guarantee from
``docs/design/stage-m-cell-state-multiomics.md`` §2/§3 and
``docs/data-sources.md``:

* the committed fixture is a deterministic metadata-only synthetic fixture with
  self-authored sample bytes, pinned digests and no real data;
* the strict source-lock schema v1 rejects missing/unknown fields, duplicate
  sources, non-human taxa, malformed digests, silently changed pinned facts,
  fabricated verified licenses, inconsistent unverified lists and policy
  downgrades;
* the six design §2 sources carry their fixed release/byte/counts/license
  metadata (DepMap 6,759,579,658 B, PRISM 1,010,555,140 B) while every SHA-256
  stays ``null`` until a download, and CCLE RPPA stays optional/excluded with a
  NOT-inherited, unverified license;
* the literature-claim table is frozen to the seven design §3 claims, denies
  post-hoc additions, requires ``UNADJUDICATED`` when a PRISM drug is absent,
  forbids drug substitution, flags the two mismatched brief-supplied PMIDs and
  refuses to score a verified claim whose citations are not all confirmed;
* tampered fixture/lock/claim-table bytes and manifest re-pins are caught, and
  byte drift exits with code 1 while schema refusal exits with code 2;
* no check path touches the network, the module has no top-level network
  imports, ``--probe`` is the only probe opt-in, is bounded and writes nothing;
* ``--download`` refuses the repository, requires an explicit local-only
  acknowledgement and verifies pinned bytes/SHA-256 before keeping a file;
  ``--build-lock`` re-pins a download receipt offline and deterministically.

All negative cases operate on throw-away copies; the committed fixture bytes are
never modified and no test touches the network.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "data" / "stage_m_sources.py"
FIXTURES = ROOT / "tests" / "fixtures" / "stage_m_sources"


def _load_tool_module():
    spec = importlib.util.spec_from_file_location("stage_m_sources_under_test", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage_m = _load_tool_module()


#: Pinned digests of the committed synthetic fixture.  A deliberate
#: regeneration must update these pins in the same change; a mismatch is a hard
#: failure, never a silent acceptance.
PINNED_DIGESTS = {
    "README.md": "8feca4d9b14e68867568fc61e0a06ef1e2d3bd7f5cb4012d4e42eaa0d9d23a06",
    "literature_claims.json": "faf94a5a81cfecfdfcf1c0b6ebceb6719bdc1e8c4e72e5174afc72f9e6951010",
    "manifest.json": "f836b105389c7f7fd56ad487fcfc9ae9849a9ad479c2a54bbfaf74d8fab2440f",
    "source_lock.json": "803045b9fcd465b76b3adbf5da3204a8e0abb269fb9f8558d820f0c36e26e6c7",
    "synthetic_depmap_expression_sample.tsv": "0e4116543b6ae538b60883b8ea0fed566ea476f625a9d948ff25f9b2a5df2729",
    "synthetic_depmap_mutation_sample.tsv": "ead6e76de14a616bdfc8da7b8d269c764fb3950f93407d11cff383f3381dfa33",
    "synthetic_lineage_sample.tsv": "8c045ce1ef4816ce0d456473af2781d778a13c443da18d1ffd07677684a81caf",
    "synthetic_prism_response_sample.tsv": "6b8d885d92988c654d2fb195c21a725322e04106c5bed3c9bfca1d615aae6c5b",
}

PINNED_MANIFEST = {
    "lock_sha256": "803045b9fcd465b76b3adbf5da3204a8e0abb269fb9f8558d820f0c36e26e6c7",
    "claim_table_sha256": "faf94a5a81cfecfdfcf1c0b6ebceb6719bdc1e8c4e72e5174afc72f9e6951010",
}

#: Real-data markers that must never leak into the committed synthetic samples.
REAL_DATA_MARKERS = (
    "ACH-0",
    "CCLE_expression.csv",
    "CCLE_gene_cn.csv",
    "CCLE_mutations.csv",
    "PRISM_Repurposing",
    "depmap.org",
    "figshare",
    "rldepmap",
    "A375",
    "MCF7",
    "SK-MEL",
    "HeLa",
    "dabrafenib",
    "vemurafenib",
    "trametinib",
    "crizotinib",
)

FORBIDDEN_NETWORK_MODULES = frozenset(
    {"socket", "ssl", "http", "urllib.request", "ftplib", "requests", "aiohttp"}
)


# ---------------------------------------------------------------------------
# Helpers


def _fixture_lock():
    return json.loads((FIXTURES / "source_lock.json").read_text(encoding="utf-8"))


def _fixture_claims():
    return json.loads((FIXTURES / "literature_claims.json").read_text(encoding="utf-8"))


def _json_roundtrip(payload):
    return json.loads(json.dumps(payload))


def _copy_fixture(directory: Path) -> Path:
    target = directory / "fixture"
    shutil.copytree(FIXTURES, target)
    return target


def _repin_manifest(directory: Path) -> None:
    """Recompute manifest digests after an intentional fixture mutation."""

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        raw = (directory / entry["path"]).read_bytes()
        entry["bytes"] = len(raw)
        entry["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["lock_sha256"] = hashlib.sha256((directory / "source_lock.json").read_bytes()).hexdigest()
    manifest["claim_table_sha256"] = hashlib.sha256(
        (directory / "literature_claims.json").read_bytes()
    ).hexdigest()
    manifest_path.write_bytes(stage_m.canonical_json_bytes(manifest))


def _expect_errors(testcase, payload, *codes, validator=None):
    validator = validator or stage_m.validate_source_lock
    with testcase.assertRaises(stage_m.SourceLockError) as raised:
        validator(payload)
    found = set(raised.exception.codes())
    if codes:
        testcase.assertTrue(
            found & set(codes),
            f"expected one of {sorted(codes)}, got {sorted(found)}: {raised.exception.diagnostics[:3]}",
        )
    return raised.exception


def _run_cli(argv):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = stage_m.main(list(argv))
    text = stream.getvalue()
    return code, text, json.loads(text) if text.strip().startswith("{") else None


class _FakeResponse:
    def __init__(self, *, status=200, body=b"", headers=None, url=None):
        self.status = status
        self.headers = dict(headers or {})
        self._body = body
        self._url = url
        self._offset = 0
        self.closed = False

    def read(self, amount=-1):
        if amount is None or amount < 0:
            chunk = self._body[self._offset :]
        else:
            chunk = self._body[self._offset : self._offset + amount]
        self._offset += len(chunk)
        return chunk

    def geturl(self):
        return self._url

    def close(self):
        self.closed = True


def _fake_opener(response, calls=None):
    def opener(request, timeout):
        if calls is not None:
            calls.append({"url": request.full_url, "method": request.get_method(), "timeout": timeout})
        return response

    return opener


def _fake_fetcher(data: bytes, *, calls=None, actual_url=None, fail=None):
    def fetcher(url, temp_path, timeout, max_bytes):
        if calls is not None:
            calls.append({"url": url, "path": Path(temp_path).name, "timeout": timeout, "max_bytes": max_bytes})
        if fail is not None:
            raise fail
        if len(data) > max_bytes:
            raise stage_m.DownloadFailure("injected size-cap failure")
        Path(temp_path).write_bytes(data)
        return {"status": 200, "actual_url": actual_url or url, "etag": None, "last_modified": None}

    return fetcher


def _downloadable_lock(data: bytes, *, source_id="depmap_rna_expression", wrong_sha=False, wrong_bytes=False):
    lock = _json_roundtrip(stage_m.declared_source_lock())
    for source in lock["sources"]:
        if source["source_id"] == source_id:
            source["download_urls"] = ["https://ndownloader.figshare.com/files/SYNTHETIC"]
            if wrong_bytes:
                source["bytes"] = len(data) + 1
            if wrong_sha:
                source["sha256"] = hashlib.sha256(b"not-the-downloaded-bytes").hexdigest()
    return lock


def _validated_declared():
    return stage_m.validate_source_lock(stage_m.declared_source_lock(), lock_kind="declared_template")


# ---------------------------------------------------------------------------
# Committed fixture


class FixtureTests(unittest.TestCase):
    def test_committed_fixture_digests_are_pinned(self):
        for name, expected in PINNED_DIGESTS.items():
            self.assertEqual(stage_m.sha256_bytes((FIXTURES / name).read_bytes()), expected, name)

    def test_fixture_members_are_flat_and_small(self):
        members = sorted(entry.name for entry in FIXTURES.iterdir())
        self.assertEqual(members, sorted(PINNED_DIGESTS))
        for member in FIXTURES.iterdir():
            self.assertTrue(member.is_file(), member.name)
            self.assertFalse(member.is_symlink(), member.name)
            self.assertLessEqual(member.stat().st_size, stage_m.MAX_FIXTURE_FILE_BYTES, member.name)

    def test_fixture_has_no_real_data_in_synthetic_samples(self):
        for member in FIXTURES.glob("*.tsv"):
            text = member.read_text(encoding="utf-8")
            self.assertIn("SYNTHETIC", text.upper(), member.name)
            self.assertIn("SYN-", text, member.name)
            for marker in REAL_DATA_MARKERS:
                self.assertNotIn(marker, text, f"{marker!r} leaked into {member.name}")

    def test_fixture_no_real_data_is_not_claimed_for_metadata(self):
        # Metadata (real releases, DOIs, PMIDs) is expected in the lock/claims;
        # the assertion is only that no raw data rows are present.
        for member in FIXTURES.glob("*.tsv"):
            rows = [line for line in member.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
            header = rows[0]
            for row in rows[1:]:
                self.assertEqual(len(row.split("\t")), len(header.split("\t")), member.name)

    def test_fixture_manifest_is_metadata_and_has_no_real_data(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], stage_m.SOURCE_FIXTURE_MANIFEST_SCHEMA)
        self.assertTrue(manifest["no_real_data"])
        self.assertFalse(manifest["network_used"])
        self.assertEqual(manifest["lock_sha256"], PINNED_MANIFEST["lock_sha256"])
        self.assertEqual(manifest["claim_table_sha256"], PINNED_MANIFEST["claim_table_sha256"])
        roles = {entry["role"] for entry in manifest["files"]}
        self.assertEqual(
            roles,
            {"documentation", "synthetic_source_bytes", "source_lock", "literature_claims"},
        )

    def test_check_fixture_is_offline_and_deterministic(self):
        first = stage_m.check_fixture()
        second = stage_m.check_fixture()
        self.assertEqual(first, second)
        self.assertTrue(first["ok"])
        self.assertEqual(first["mode"], "fixture")
        self.assertFalse(first["network_used"])
        self.assertFalse(first["writes_data"])
        self.assertEqual(first["lock_kind"], "synthetic_fixture")
        self.assertEqual(first["counts"], stage_m.PINNED_COUNTS)
        self.assertEqual(first["fixture"]["synthetic_byte_files"], 4)
        self.assertTrue(first["fixture"]["no_real_data"])
        self.assertEqual(first["availability_counts"], {"declared": 5, "not_attempted": 1, "synthetic": 4})
        self.assertEqual(first["license_status_counts"], {"unverified": 1, "verified": 9})
        self.assertEqual(first["source_count"], 10)

    def test_check_fixture_matches_the_generator_byte_for_byte(self):
        generated = stage_m.synthetic_fixture_files()
        on_disk = {entry.name: entry.read_bytes() for entry in FIXTURES.iterdir()}
        self.assertEqual(on_disk, generated)
        self.assertEqual(stage_m.check_fixture(), stage_m.check_fixture(FIXTURES))

    def test_check_report_contains_no_absolute_paths(self):
        for report in (stage_m.check_fixture(), stage_m.check_declared()):
            text = json.dumps(report, sort_keys=True)
            self.assertNotIn(str(ROOT), text)
            self.assertNotIn(str(Path.home()), text)

    def test_source_status_carries_the_pinned_design_facts(self):
        report = stage_m.check_fixture()
        by_id = {item["source_id"]: item for item in report["source_status"]}
        self.assertEqual(by_id["depmap_public_19q4_v3"]["bytes"], 6759579658)
        self.assertEqual(by_id["prism_repurposing_19q4_v4"]["bytes"], 1010555140)
        self.assertEqual(by_id["depmap_rna_expression"]["counts"], {"cell_lines": 1249, "genes": 19144})
        self.assertEqual(by_id["depmap_copy_number"]["counts"], {"cell_lines": 1682, "genes": 27639})
        self.assertEqual(by_id["depmap_mutation"]["counts"], {"cell_lines": 1666, "genes": 18798})
        self.assertEqual(by_id["prism_repurposing_19q4_v4"]["counts"], {"compounds": 1448, "models_max": 489})
        self.assertEqual(by_id["ccle_rppa_19q4"]["counts"], {"cell_lines": 899, "proteins": 214})
        # No declared SHA-256 is fabricated: only the self-authored samples are pinned.
        self.assertFalse(by_id["depmap_public_19q4_v3"]["sha256_pinned"])
        self.assertFalse(by_id["prism_repurposing_19q4_v4"]["sha256_pinned"])
        self.assertIn("sha256", by_id["depmap_public_19q4_v3"]["unverified"])
        self.assertTrue(by_id["synthetic_depmap_expression_sample"]["sha256_pinned"])

    def test_claim_report_carries_the_preregistered_claims(self):
        report = stage_m.check_fixture()["claims"]
        self.assertEqual(report["claim_count"], 7)
        self.assertEqual(report["table_id"], "stage_m_literature_claims_v1")
        claims = {item["claim_id"]: item for item in report["claim_status"]}
        self.assertEqual(claims["m_braf_v600e_braf_inhibitor"]["pmid"], "21639808")
        self.assertEqual(claims["m_braf_v600e_braf_inhibitor"]["direction"], "sensitive")
        self.assertEqual(claims["m_braf_v600e_mek_inhibitor"]["supporting_pmids"], ["21639808"])
        self.assertEqual(claims["m_egfr_activating_mutation_egfr_tki"]["pmid"], "15118073")
        self.assertEqual(claims["m_egfr_activating_mutation_egfr_tki"]["supporting_pmids"], ["15118113"])
        self.assertEqual(claims["m_erbb2_amplification_her2_inhibitor"]["pmid"], "11248153")
        self.assertEqual(claims["m_kras_mutation_mek_inhibitor_resistance"]["pmid"], "23714689")
        self.assertEqual(claims["m_kras_mutation_mek_inhibitor_resistance"]["direction"], "resistant")
        self.assertEqual(claims["m_alk_fusion_alk_inhibitor"]["pmid"], "20979469")
        self.assertEqual(claims["m_tissue_lineage_confounder"]["direction"], "confounded")
        self.assertIsNone(claims["m_tissue_lineage_confounder"]["drug"])
        self.assertEqual(report["counts"]["direction_sensitive"], 5)
        self.assertEqual(report["counts"]["citation_mismatches"], 2)
        mismatched = {item["claim_id"]: item for item in report["citation_mismatches"]}
        self.assertEqual(mismatched["m_egfr_activating_mutation_egfr_tki"]["verified_pmid"], "15118125")
        self.assertEqual(
            mismatched["m_kras_mutation_mek_inhibitor_resistance"]["verified_pmid"], "23934108"
        )

    def test_unadjudicated_policy_is_visible_in_the_report(self):
        claims = _fixture_claims()["claims"]
        for claim in claims:
            if claim["role"] == "confounder":
                self.assertIsNone(claim["drug_absent_policy"])
            else:
                self.assertEqual(claim["drug_absent_policy"], "UNADJUDICATED")
        report = stage_m.check_fixture()["claims"]
        self.assertEqual(report["drug_absent_policy"], ["UNADJUDICATED"])
        self.assertEqual(report["drug_mapping_status"], "unverified_until_prism_compound_list_loads")

    def test_write_fixture_regenerates_deterministically(self):
        with tempfile.TemporaryDirectory() as raw:
            target = Path(raw) / "fixture"
            files = stage_m.write_synthetic_fixture(target)
            self.assertEqual(files, stage_m.synthetic_fixture_files())
            self.assertEqual(stage_m.check_fixture(target)["fixture"]["managed_files_verified"], len(files) - 1)
            with self.assertRaises(stage_m.SourceLockError):
                stage_m.write_synthetic_fixture(target)
            stage_m.write_synthetic_fixture(target, force=True)
            self.assertEqual({entry.name for entry in target.iterdir()}, set(stage_m.synthetic_fixture_files()))

    def test_load_fixture_lock_binds_lock_claims_and_manifest(self):
        lock, claims, manifest = stage_m.load_fixture_lock(FIXTURES)
        self.assertEqual(lock["lock_kind"], "synthetic_fixture")
        self.assertEqual(manifest["claim_table_sha256"], stage_m.sha256_bytes(stage_m.canonical_json_bytes(claims)))
        self.assertEqual(lock["claim_table_sha256"], manifest["claim_table_sha256"])


# ---------------------------------------------------------------------------
# Strict source-lock schema v1


class SourceSchemaTests(unittest.TestCase):
    def test_valid_fixture_lock_passes(self):
        lock = stage_m.validate_source_lock(_fixture_lock(), lock_kind="synthetic_fixture")
        self.assertEqual(lock["lock_kind"], "synthetic_fixture")
        self.assertEqual(lock["schema"], stage_m.SOURCE_LOCK_SCHEMA)
        self.assertEqual(lock["schema_version"], 1)

    def test_declared_template_passes(self):
        lock = _validated_declared()
        self.assertEqual(lock["lock_kind"], "declared_template")
        self.assertEqual(lock["species_taxa"], [9606])
        self.assertEqual(lock["counts"], stage_m.PINNED_COUNTS)

    def test_missing_top_level_field(self):
        lock = _fixture_lock()
        del lock["policy"]
        _expect_errors(self, lock, "missing_field")

    def test_unknown_top_level_field(self):
        lock = _fixture_lock()
        lock["extra"] = {"fabricated": True}
        _expect_errors(self, lock, "unknown_field")

    def test_unknown_source_field(self):
        lock = _fixture_lock()
        lock["sources"][0]["fabricated_bytes"] = 1
        _expect_errors(self, lock, "unknown_field")

    def test_wrong_schema_tag_and_version(self):
        lock = _fixture_lock()
        lock["schema"] = "cytoweave.stage_m.source_lock/v2"
        _expect_errors(self, lock, "invalid_schema")
        lock = _fixture_lock()
        lock["schema_version"] = 2
        _expect_errors(self, lock, "invalid_schema")

    def test_wrong_design_authority(self):
        lock = _fixture_lock()
        lock["design_authority"] = "some/other/design.md"
        _expect_errors(self, lock, "invalid_value")

    def test_duplicate_source_id(self):
        lock = _fixture_lock()
        lock["sources"][1]["source_id"] = lock["sources"][0]["source_id"]
        _expect_errors(self, lock, "duplicate")

    def test_only_human_taxa_are_allowed(self):
        for taxa in ([9606, 10090], [10090], []):
            lock = _fixture_lock()
            lock["species_taxa"] = taxa
            _expect_errors(self, lock, "taxon_not_allowed")

    def test_missing_required_source_is_rejected(self):
        lock = _fixture_lock()
        lock["sources"] = [source for source in lock["sources"] if source["source_id"] != "ccle_rppa_19q4"]
        _expect_errors(self, lock, "missing_source")

    def test_undeclared_source_is_rejected(self):
        lock = _fixture_lock()
        extra = _json_roundtrip(lock["sources"][-1])
        extra["source_id"] = "some_other_release"
        lock["sources"].append(extra)
        _expect_errors(self, lock, "source_not_declared")

    def test_silently_changed_pinned_bytes_are_rejected(self):
        lock = _fixture_lock()
        lock["sources"][0]["bytes"] = 6759579658 - 1
        _expect_errors(self, lock, "pinned_fact_mismatch")

    def test_silently_changed_pinned_counts_are_rejected(self):
        lock = _fixture_lock()
        lock["counts"]["depmap_public_19q4_v3_bytes"] = 1
        _expect_errors(self, lock, "pinned_fact_mismatch")

    def test_silently_changed_matrix_shape_is_rejected(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["counts"] = {"cell_lines": 1249, "genes": 19143}
        _expect_errors(self, lock, "pinned_fact_mismatch")

    def test_silently_changed_license_is_rejected(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["license"]["id"] = "CC-BY-SA-4.0"
        _expect_errors(self, lock, "license_required", "pinned_fact_mismatch")

    def test_malformed_sha256_is_rejected(self):
        lock = _fixture_lock()
        lock["sources"][-1]["sha256"] = "ABC123"
        _expect_errors(self, lock, "invalid_value")

    def test_sha256_on_an_unverified_source_is_rejected(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["sha256"] = "0" * 64
        _expect_errors(self, lock, "sha256_unverified")

    def test_unverified_list_must_match_the_null_fields(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["unverified"] = []
        _expect_errors(self, lock, "unverified_mismatch")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["unverified"] = ["sha256", "bytes"]
        _expect_errors(self, lock, "unverified_mismatch")

    def test_fixture_file_binding_is_rejected_in_the_lock(self):
        lock = _fixture_lock()
        lock["sources"][-1]["fixture_file"] = "synthetic_depmap_expression_sample.tsv"
        _expect_errors(self, lock, "unknown_field")

    def test_synthetic_source_is_rejected_in_other_lock_kinds(self):
        lock = _fixture_lock()
        lock["lock_kind"] = "declared_template"
        _expect_errors(self, lock, "synthetic_source_forbidden")

    def test_count_semantics_are_required(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        del source["counts_semantics"]["genes"]
        _expect_errors(self, lock, "counts_semantics_required")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["counts"]["extra_count"] = 1
        _expect_errors(self, lock, "counts_semantics_required")

    def test_negative_and_boolean_counts_are_rejected(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["counts"]["genes"] = -1
        _expect_errors(self, lock, "invalid_value")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["counts"]["genes"] = True
        _expect_errors(self, lock, "invalid_value")

    def test_bundle_reference_must_exist_and_be_a_bundle(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["bundle_source_id"] = "does_not_exist"
        _expect_errors(self, lock, "invalid_value", "pinned_fact_mismatch")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_rna_expression")
        source["bundle_source_id"] = "prism_repurposing_19q4_v4"
        _expect_errors(self, lock, "pinned_fact_mismatch")

    def test_availability_contradictions(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["availability"]["http_status"] = 200
        _expect_errors(self, lock, "availability_contradiction")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "depmap_public_19q4_v3")
        source["availability"]["method"] = "HEAD"
        _expect_errors(self, lock, "availability_contradiction")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        source["availability"]["checked_at"] = "2026-12-11"
        _expect_errors(self, lock, "availability_contradiction")

    def test_synthetic_source_must_use_fixture_url_and_availability(self):
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"].startswith("synthetic_"))
        source["availability"]["status"] = "declared"
        source["availability"]["method"] = "DECLARED"
        _expect_errors(self, lock, "sha256_unverified", "invalid_value")
        lock = _fixture_lock()
        source = next(item for item in lock["sources"] if item["source_id"].startswith("synthetic_"))
        source["url"] = "https://example.com/fake"
        _expect_errors(self, lock, "invalid_value")

    def test_policy_invariants_cannot_be_downgraded(self):
        for flag in stage_m._POLICY_REQUIRED_TRUE:
            lock = _fixture_lock()
            lock["policy"][flag] = False
            _expect_errors(self, lock, "policy_violation")
        lock = _fixture_lock()
        lock["policy"]["network_default"] = True
        _expect_errors(self, lock, "policy_violation")

    def test_claim_table_digest_is_required(self):
        lock = _fixture_lock()
        lock["claim_table_sha256"] = None
        _expect_errors(self, lock, "invalid_value")

    def test_lock_kind_mismatch_is_rejected(self):
        with self.assertRaises(stage_m.SourceLockError):
            stage_m.validate_source_lock(_fixture_lock(), lock_kind="declared_template")


# ---------------------------------------------------------------------------
# Licenses


class LicenseTests(unittest.TestCase):
    def test_every_source_has_a_license_record(self):
        lock = _fixture_lock()
        for source in lock["sources"]:
            license_value = source["license"]
            self.assertIn(license_value["status"], stage_m.LICENSE_STATUSES)
            self.assertIn(license_value["redistribution"], stage_m.REDISTRIBUTION_STATES)
        stage_m.validate_source_lock(lock, lock_kind="synthetic_fixture")

    def test_depmap_and_prism_are_cc_by_4(self):
        lock = _validated_declared()
        for source_id in ("depmap_public_19q4_v3", "depmap_rna_expression", "depmap_copy_number", "depmap_mutation"):
            source = next(item for item in lock["sources"] if item["source_id"] == source_id)
            self.assertEqual(source["license"]["id"], "CC-BY-4.0")
            self.assertEqual(source["license"]["redistribution"], "allowed")
            self.assertIn("Broad Institute", source["license"]["attribution"])
        prism = next(item for item in lock["sources"] if item["source_id"] == "prism_repurposing_19q4_v4")
        self.assertEqual(prism["license"]["id"], "CC-BY-4.0")
        self.assertIn("PRISM", prism["license"]["attribution"])

    def test_rppa_license_is_not_inherited_and_stays_excluded(self):
        lock = _validated_declared()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        self.assertEqual(rppa["license"]["status"], "unverified")
        self.assertEqual(rppa["license"]["redistribution"], "unknown")
        self.assertIsNone(rppa["license"]["id"])
        self.assertIsNone(rppa["license"]["attribution"])
        self.assertTrue(rppa["optional"])
        self.assertTrue(rppa["excluded"])
        self.assertTrue(rppa["local_only"])
        self.assertIsNone(rppa["sha256"])
        self.assertIn("license", rppa["unverified"])

    def test_verified_license_requires_id_uri_attribution_and_basis(self):
        for field in ("id", "uri", "attribution", "basis"):
            lock = _fixture_lock()
            lock["sources"][0]["license"][field] = None
            _expect_errors(self, lock, "invalid_value", "license_required")
        lock = _fixture_lock()
        lock["sources"][0]["license"]["redistribution"] = "unknown"
        _expect_errors(self, lock, "license_required")

    def test_unknown_license_status_is_rejected(self):
        lock = _fixture_lock()
        lock["sources"][0]["license"]["status"] = "probably-fine"
        _expect_errors(self, lock, "invalid_value")

    def test_unverified_license_cannot_claim_redistribution(self):
        lock = _fixture_lock()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        rppa["license"]["redistribution"] = "allowed"
        _expect_errors(self, lock, "license_required")

    def test_unverified_license_forces_local_only(self):
        lock = _fixture_lock()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        rppa["local_only"] = False
        _expect_errors(self, lock, "policy_violation")

    def test_excluded_source_cannot_be_downloaded_or_pinned(self):
        lock = _fixture_lock()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        rppa["download_urls"] = ["https://figshare.com/files/x"]
        _expect_errors(self, lock, "policy_violation")
        lock = _fixture_lock()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        rppa["optional"] = False
        _expect_errors(self, lock, "policy_violation")

    def test_excluded_source_cannot_be_available(self):
        lock = _fixture_lock()
        rppa = next(item for item in lock["sources"] if item["source_id"] == "ccle_rppa_19q4")
        rppa["availability"] = {
            "status": "available",
            "method": "HEAD",
            "checked_at": "2026-12-11",
            "http_status": 200,
            "note": "pretend",
        }
        _expect_errors(self, lock, "policy_violation", "sha256_unverified")


# ---------------------------------------------------------------------------
# Literature-claim table


class ClaimTableTests(unittest.TestCase):
    def test_fixture_claim_table_is_valid_and_frozen(self):
        claims = _fixture_claims()
        stage_m.validate_claim_table(claims)
        self.assertEqual(claims["frozen_at"], stage_m.DECLARED_RETRIEVED_AT)
        self.assertEqual(claims["design_authority"], stage_m.DESIGN_AUTHORITY)
        self.assertEqual({claim["claim_id"] for claim in claims["claims"]}, set(stage_m.REQUIRED_CLAIMS))

    def test_all_required_pmids_are_present(self):
        text = json.dumps(_fixture_claims())
        for pmid in ("21639808", "15118073", "15118113", "11248153", "23714689", "20979469"):
            self.assertIn(pmid, text)
        claims = {claim["claim_id"]: claim for claim in _fixture_claims()["claims"]}
        self.assertEqual(claims["m_braf_v600e_braf_inhibitor"]["pmid"], "21639808")
        self.assertIn("21639808", claims["m_braf_v600e_mek_inhibitor"]["supporting_pmids"])

    def test_post_hoc_claim_is_rejected(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["claim_id"] = "m_discovered_after_fit"
        _expect_errors(self, claims, "claim_not_preregistered", validator=stage_m.validate_claim_table)

    def test_missing_claim_is_rejected(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"] = claims["claims"][:-1]
        _expect_errors(self, claims, "missing_claim", validator=stage_m.validate_claim_table)

    def test_duplicate_claim_id_is_rejected(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][1]["claim_id"] = claims["claims"][0]["claim_id"]
        _expect_errors(self, claims, "duplicate", validator=stage_m.validate_claim_table)

    def test_pinned_claim_facts_cannot_drift(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["pmid"] = "21639809"
        _expect_errors(self, claims, "pinned_fact_mismatch", validator=stage_m.validate_claim_table)
        claims = _json_roundtrip(_fixture_claims())
        mek = next(item for item in claims["claims"] if item["claim_id"] == "m_braf_v600e_mek_inhibitor")
        mek["supporting_pmids"] = []
        _expect_errors(self, claims, "pinned_fact_mismatch", validator=stage_m.validate_claim_table)

    def test_direction_role_contradictions_are_rejected(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["direction"] = "resistant"
        _expect_errors(self, claims, "pinned_fact_mismatch", validator=stage_m.validate_claim_table)
        claims = _json_roundtrip(_fixture_claims())
        confounder = next(item for item in claims["claims"] if item["role"] == "confounder")
        confounder["direction"] = "sensitive"
        _expect_errors(self, claims, "claim_direction_mismatch", validator=stage_m.validate_claim_table)

    def test_confounder_has_no_drug_and_no_pmid(self):
        claims = _json_roundtrip(_fixture_claims())
        confounder = next(item for item in claims["claims"] if item["role"] == "confounder")
        confounder["drug"] = "imatinib"
        _expect_errors(self, claims, "invalid_value", validator=stage_m.validate_claim_table)
        claims = _json_roundtrip(_fixture_claims())
        confounder = next(item for item in claims["claims"] if item["role"] == "confounder")
        confounder["pmid"] = "21639808"
        _expect_errors(self, claims, "invalid_value", validator=stage_m.validate_claim_table)

    def test_drug_claim_requires_unadjudicated_policy(self):
        for claim in _fixture_claims()["claims"]:
            if claim["role"] == "confounder":
                continue
            self.assertEqual(claim["drug_absent_policy"], "UNADJUDICATED")
            self.assertEqual(claim["drug_selection"], "first_available_listed_compound")
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["drug_absent_policy"] = None
        _expect_errors(self, claims, "unadjudicated_policy_required", validator=stage_m.validate_claim_table)

    def test_required_columns_come_from_the_stage_m_vocabulary(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["required_columns"].append("fabricated_column")
        _expect_errors(self, claims, "invalid_value", validator=stage_m.validate_claim_table)
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["required_columns"] = []
        _expect_errors(self, claims, "invalid_value", validator=stage_m.validate_claim_table)

    def test_count_drift_is_rejected(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["counts"]["claims"] = 6
        _expect_errors(self, claims, "counts_mismatch", validator=stage_m.validate_claim_table)

    def test_verified_claim_requires_confirmed_citations(self):
        claims = _json_roundtrip(_fixture_claims())
        egfr = next(item for item in claims["claims"] if item["claim_id"] == "m_egfr_activating_mutation_egfr_tki")
        egfr["status"] = "verified"
        _expect_errors(self, claims, "citation_check_required", validator=stage_m.validate_claim_table)
        # The tissue confounder has no citations and may be verified outright.
        claims = _json_roundtrip(_fixture_claims())
        confounder = next(item for item in claims["claims"] if item["role"] == "confounder")
        self.assertEqual(confounder["status"], "verified")

    def test_mismatched_citation_requires_a_different_verified_pmid(self):
        claims = _json_roundtrip(_fixture_claims())
        egfr = next(item for item in claims["claims"] if item["claim_id"] == "m_egfr_activating_mutation_egfr_tki")
        check = next(item for item in egfr["citation_checks"] if item["check"] == "mismatch")
        check["verified_pmid"] = "15118113"
        _expect_errors(self, claims, "citation_mismatch", validator=stage_m.validate_claim_table)

    def test_citation_check_must_reference_a_cited_pmid(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["claims"][0]["citation_checks"].append(
            {"pmid": "12345678", "check": "confirmed", "verified_pmid": "12345678", "note": "fabricated"}
        )
        _expect_errors(self, claims, "citation_not_cited", validator=stage_m.validate_claim_table)

    def test_claim_post_hoc_is_rejected_even_if_counts_change(self):
        claims = _json_roundtrip(_fixture_claims())
        extra = _json_roundtrip(claims["claims"][0])
        extra["claim_id"] = "m_extra_exploratory_claim"
        claims["claims"].append(extra)
        _expect_errors(self, claims, "claim_not_preregistered", validator=stage_m.validate_claim_table)

    def test_claim_table_policy_cannot_be_downgraded(self):
        for flag in stage_m._CLAIM_POLICY_REQUIRED_TRUE:
            claims = _json_roundtrip(_fixture_claims())
            claims["policy"][flag] = False
            _expect_errors(self, claims, "policy_violation", validator=stage_m.validate_claim_table)

    def test_claim_vocabularies_are_fixed(self):
        claims = _json_roundtrip(_fixture_claims())
        claims["vocabularies"]["direction"] = ["sensitive"]
        _expect_errors(self, claims, "invalid_value", validator=stage_m.validate_claim_table)

    def test_claim_table_payload_must_be_an_object(self):
        _expect_errors(self, [], "invalid_value", validator=stage_m.validate_claim_table)


class ClaimAdjudicationTests(unittest.TestCase):
    def _table(self):
        return stage_m.validate_claim_table(_fixture_claims())

    def test_drug_present_is_pending_review(self):
        result = stage_m.adjudicate_claims(self._table(), ["Trametinib", "Crizotinib"])
        by_id = {item["claim_id"]: item for item in result["claims"]}
        self.assertEqual(by_id["m_braf_v600e_mek_inhibitor"]["adjudication"], "PENDING_CLAIM_REVIEW")
        self.assertEqual(by_id["m_braf_v600e_mek_inhibitor"]["matched_prism_compounds"], ["trametinib"])
        self.assertEqual(by_id["m_alk_fusion_alk_inhibitor"]["adjudication"], "PENDING_CLAIM_REVIEW")
        self.assertEqual(by_id["m_tissue_lineage_confounder"]["adjudication"], "NOT_APPLICABLE")

    def test_absent_drug_is_unadjudicated_not_substituted(self):
        result = stage_m.adjudicate_claims(self._table(), ["vemurafenib"])
        by_id = {item["claim_id"]: item for item in result["claims"]}
        for claim_id in (
            "m_braf_v600e_mek_inhibitor",
            "m_egfr_activating_mutation_egfr_tki",
            "m_erbb2_amplification_her2_inhibitor",
            "m_kras_mutation_mek_inhibitor_resistance",
            "m_alk_fusion_alk_inhibitor",
        ):
            self.assertEqual(by_id[claim_id]["adjudication"], "UNADJUDICATED", claim_id)
            self.assertEqual(by_id[claim_id]["reason"], "drug_absent_from_prism", claim_id)
            self.assertEqual(by_id[claim_id]["matched_prism_compounds"], [], claim_id)
        self.assertTrue(result["no_drug_substitution"])
        self.assertEqual(result["counts"]["unadjudicated"], 5)
        self.assertEqual(result["counts"]["pending"], 1)
        self.assertEqual(result["counts"]["not_applicable"], 1)
        self.assertEqual(result["schema"], stage_m.CLAIM_ADJUDICATION_SCHEMA)

    def test_missing_listed_drugs_never_return_a_nearby_compound(self):
        result = stage_m.adjudicate_claims(self._table(), ["selumetinib", "dabrafenib"])
        by_id = {item["claim_id"]: item for item in result["claims"]}
        self.assertEqual(by_id["m_braf_v600e_braf_inhibitor"]["matched_prism_compounds"], ["dabrafenib"])
        self.assertEqual(by_id["m_braf_v600e_mek_inhibitor"]["matched_prism_compounds"], ["selumetinib"])
        self.assertEqual(by_id["m_kras_mutation_mek_inhibitor_resistance"]["adjudication"], "PENDING_CLAIM_REVIEW")

    def test_compound_matching_is_case_and_whitespace_insensitive(self):
        result = stage_m.adjudicate_claims(self._table(), ["  CRIZOTINIB "])
        by_id = {item["claim_id"]: item for item in result["claims"]}
        self.assertEqual(by_id["m_alk_fusion_alk_inhibitor"]["adjudication"], "PENDING_CLAIM_REVIEW")

    def test_empty_compound_list_is_rejected(self):
        for bad in ([], None, "crizotinib"):
            with self.assertRaises(stage_m.SourceLockError):
                stage_m.adjudicate_claims(self._table(), bad)

    def test_compound_names_must_be_strings(self):
        with self.assertRaises(stage_m.SourceLockError):
            stage_m.adjudicate_claim_drug(self._table()["claims"][0], [123])


# ---------------------------------------------------------------------------
# Tamper detection


class TamperTests(unittest.TestCase):
    def test_tampered_synthetic_bytes_are_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            target = directory / "synthetic_depmap_expression_sample.tsv"
            target.write_bytes(target.read_bytes() + b"SYN-CELL-5\tSYN-GENE-1\t9.99\n")
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)

    def test_tampered_readme_with_repinned_manifest_is_still_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            (directory / "README.md").write_text("# tampered\n", encoding="utf-8")
            _repin_manifest(directory)
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)
            self.assertIn("byte_mismatch", raised.exception.codes())

    def test_tampered_claim_table_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            claims = json.loads((directory / "literature_claims.json").read_text(encoding="utf-8"))
            claims["claims"][0]["notes"] = "rewritten after seeing the data"
            (directory / "literature_claims.json").write_bytes(stage_m.canonical_json_bytes(claims))
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)

    def test_tampered_lock_with_repinned_manifest_is_still_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            lock = json.loads((directory / "source_lock.json").read_text(encoding="utf-8"))
            lock["sources"][0]["notes"] = "rewritten"
            (directory / "source_lock.json").write_bytes(stage_m.canonical_json_bytes(lock))
            _repin_manifest(directory)
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)

    def test_manifest_digest_mismatch_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            manifest["claim_table_sha256"] = "0" * 64
            (directory / "manifest.json").write_bytes(stage_m.canonical_json_bytes(manifest))
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)

    def test_unexpected_fixture_member_is_caught(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = _copy_fixture(Path(raw))
            (directory / "extra.tsv").write_text("SYNTHETIC\n", encoding="utf-8")
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_fixture(directory)
            self.assertIn("manifest_mismatch", raised.exception.codes())

    def test_check_lock_file_detects_missing_lock(self):
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.check_lock_file(Path(raw) / "missing.json")
            self.assertIn("missing_file", raised.exception.codes())


# ---------------------------------------------------------------------------
# No network by default


class NoNetworkTests(unittest.TestCase):
    def test_module_has_no_top_level_network_imports(self):
        tree = ast.parse(TOOL_PATH.read_text(encoding="utf-8"))
        imports: set[str] = set()

        def walk(statements):
            for node in statements:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module)
                else:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt):
                            walk([child])

        walk(tree.body)
        self.assertEqual(imports & FORBIDDEN_NETWORK_MODULES, set())

    def test_check_path_never_calls_the_network_helpers(self):
        with mock.patch.object(stage_m, "_default_probe_opener", side_effect=AssertionError("network")), mock.patch.object(
            stage_m, "_default_fetch", side_effect=AssertionError("network")
        ):
            self.assertTrue(stage_m.check_fixture()["ok"])
            self.assertTrue(stage_m.check_declared()["ok"])

    def test_socket_connections_are_never_made_by_checks(self):
        original_socket = socket.socket

        def guarded(*args, **kwargs):
            raise AssertionError("a Stage M-1 check attempted a socket connection")

        with mock.patch.object(socket, "socket", side_effect=guarded):
            self.assertTrue(stage_m.check_fixture()["ok"])
            self.assertTrue(stage_m.check_declared()["ok"])
            report = stage_m.check_lock_file(FIXTURES / "source_lock.json")
            self.assertTrue(report["ok"])
            stage_m.adjudicate_claims(stage_m.validate_claim_table(_fixture_claims()), ["vemurafenib"])
        self.assertIs(socket.socket, original_socket)

    def test_check_requires_explicit_offline(self):
        code, _text, payload = _run_cli(["--check", "--fixture"])
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "offline_required")
        self.assertFalse(payload["network_used"])

    def test_cli_acceptance_command_is_offline(self):
        completed = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["network_used"])
        self.assertFalse(payload["writes_data"])
        self.assertEqual(payload["report"]["mode"], "fixture")

    def test_cli_check_is_byte_deterministic(self):
        first = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        second = subprocess.run(
            [sys.executable, str(TOOL_PATH), "--check", "--offline", "--fixture"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(first.returncode, 0)
        self.assertEqual(first.stdout, second.stdout)


# ---------------------------------------------------------------------------
# Probe (explicit opt-in, metadata only, bounded)


class ProbeTests(unittest.TestCase):
    URL = "https://figshare.com/articles/dataset/example/1"

    def test_probe_requires_explicit_opt_in(self):
        with self.assertRaises(stage_m.ProbeRefused):
            stage_m.probe_metadata(self.URL, allow_network=False)

    def test_probe_rejects_non_allowlisted_or_plain_http_urls(self):
        for url in (
            "https://example.com/x",
            "http://figshare.com/x",
            "ftp://figshare.com/x",
            "https://notfigshare.com/x",
        ):
            with self.assertRaises(stage_m.ProbeRefused):
                stage_m.probe_metadata(url, allow_network=True)

    def test_head_probe_records_metadata_and_writes_nothing(self):
        response = _FakeResponse(
            status=200,
            headers={
                "Content-Length": "1010555140",
                "ETag": 'W/"abc123"',
                "Last-Modified": "Thu, 22 Oct 2026 03:51:47 GMT",
            },
            url=self.URL,
        )
        calls = []
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            record = stage_m.probe_metadata(
                self.URL,
                allow_network=True,
                opener=_fake_opener(response, calls),
                clock=lambda: stage_m.datetime(2026, 12, 11, tzinfo=stage_m.timezone.utc),
            )
            self.assertEqual(calls[0]["method"], "HEAD")
            self.assertEqual(record["http_status"], 200)
            self.assertTrue(record["reachable"])
            self.assertEqual(record["content_length_bytes"], 1010555140)
            self.assertEqual(record["etag"], "abc123")
            self.assertEqual(record["last_modified"], "2026-10-22T03:51:47Z")
            self.assertEqual(record["checked_at"], "2026-12-11")
            self.assertEqual(list(directory.iterdir()), [])
        self.assertTrue(response.closed)

    def test_get_probe_is_size_capped_and_discards_the_body(self):
        response = _FakeResponse(status=200, body=b"x" * 4096, url=self.URL)
        with self.assertRaises(stage_m.ProbeFailure):
            stage_m.probe_metadata(
                self.URL, allow_network=True, method="GET", max_bytes=1024, opener=_fake_opener(response)
            )
        self.assertTrue(response.closed)
        response = _FakeResponse(status=200, headers={"Content-Length": "8192"}, body=b"x" * 8192, url=self.URL)
        with self.assertRaises(stage_m.ProbeFailure):
            stage_m.probe_metadata(
                self.URL, allow_network=True, method="GET", max_bytes=1024, opener=_fake_opener(response)
            )

    def test_probe_bounds_are_enforced(self):
        for kwargs in ({"timeout": 0}, {"timeout": 999}, {"max_bytes": 0}, {"max_bytes": 10**9}):
            with self.assertRaises(stage_m.ProbeRefused):
                stage_m.probe_metadata(self.URL, allow_network=True, **kwargs)

    def test_probe_transport_failure_is_reported(self):
        def failing_opener(request, timeout):
            raise OSError("no route to host")

        with self.assertRaises(stage_m.ProbeFailure):
            stage_m.probe_metadata(self.URL, allow_network=True, opener=failing_opener)

    def test_run_probe_never_writes_data(self):
        response = _FakeResponse(status=200, headers={"Content-Length": "10"}, url=self.URL)
        calls = []
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_m.run_probe(
                lambda: _validated_declared(),
                urls=[self.URL],
                source_ids=[],
                method="HEAD",
                timeout=5.0,
                max_bytes=1024,
                allow_network=True,
                opener=_fake_opener(response, calls),
            )
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_m.EXIT_OK)
        self.assertTrue(payload["network_used"])
        self.assertFalse(payload["writes_data"])
        self.assertEqual(payload["probe_count"], 1)

    def test_run_probe_requires_opt_in(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_m.run_probe(
                lambda: stage_m.declared_source_lock(),
                urls=[self.URL],
                source_ids=[],
                method="HEAD",
                timeout=5.0,
                max_bytes=1024,
                allow_network=False,
            )
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "network_opt_in_required")

    def test_probe_targets_exclude_the_excluded_rppa_source(self):
        lock = _validated_declared()
        labels = {target["label"] for target in stage_m._probe_targets(lock, [], [])}
        self.assertNotIn("ccle_rppa_19q4", labels)
        self.assertEqual(
            labels,
            {
                "depmap_public_19q4_v3",
                "depmap_rna_expression",
                "depmap_copy_number",
                "depmap_mutation",
                "prism_repurposing_19q4_v4",
            },
        )
        selected = stage_m._probe_targets(lock, [], ["ccle_rppa_19q4"])
        self.assertEqual(selected, [])

    def test_probe_unknown_source_is_refused(self):
        with self.assertRaises(stage_m.SourceLockError):
            stage_m._probe_targets(_validated_declared(), [], ["no_such_source"])

    def test_fixture_probe_targets_are_only_the_declared_metadata_urls(self):
        lock, _claims, _manifest = stage_m.load_fixture_lock(FIXTURES)
        labels = {target["label"] for target in stage_m._probe_targets(lock, [], [])}
        self.assertEqual(
            labels,
            {
                "depmap_public_19q4_v3",
                "depmap_rna_expression",
                "depmap_copy_number",
                "depmap_mutation",
                "prism_repurposing_19q4_v4",
            },
        )
        self.assertFalse(any(label.startswith("synthetic_") for label in labels))
        self.assertNotIn("ccle_rppa_19q4", labels)

    def test_probe_conflicts_with_offline(self):
        code, _text, payload = _run_cli(["--probe", "--offline", "--url", self.URL])
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_conflict")


# ---------------------------------------------------------------------------
# Download (explicit opt-in, repository refusal, digest verification)


class DownloadTests(unittest.TestCase):
    DATA = b"SYNTHETIC\tfake source bytes for download tests\n"

    def test_download_refuses_inside_repository(self):
        calls = []
        target = ROOT / "stage_m_should_never_exist"
        self.assertFalse(target.exists())
        try:
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.download_sources(
                    _downloadable_lock(self.DATA),
                    target,
                    source_ids=["depmap_rna_expression"],
                    fetcher=_fake_fetcher(self.DATA, calls=calls),
                )
        finally:
            self.assertFalse(target.exists())
        self.assertEqual(raised.exception.exit_code, stage_m.EXIT_REFUSED)
        self.assertIn("output_inside_repository", raised.exception.codes())
        self.assertEqual(calls, [])

    def test_download_cli_requires_local_only_ack(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = stage_m.main(["--download", "--output", str(Path(tempfile.gettempdir()) / "x")])
        payload = json.loads(stream.getvalue())
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "local_only_ack_required")

    def test_declared_lock_has_no_downloadable_file_urls(self):
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.download_sources(_validated_declared(), Path(raw) / "dl")
            self.assertIn("no_download_targets", raised.exception.codes())

    def test_download_writes_only_outside_repository_and_records_receipt(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            receipt = stage_m.download_sources(
                _downloadable_lock(self.DATA),
                output,
                source_ids=["depmap_rna_expression"],
                fetcher=_fake_fetcher(
                    self.DATA,
                    actual_url="https://ndownloader.figshare.com/files/SYNTHETIC",
                    calls=[],
                ),
                clock=lambda: stage_m.datetime(2026, 12, 11, tzinfo=stage_m.timezone.utc),
            )
            self.assertTrue(receipt["network_used"])
            self.assertTrue(receipt["writes_data"])
            self.assertTrue(receipt["local_only"])
            self.assertFalse(receipt["repository_paths_written"])
            self.assertEqual(receipt["retrieved_at"], "2026-12-11")
            record = receipt["files"][0]
            self.assertEqual(record["source_id"], "depmap_rna_expression")
            self.assertEqual(record["bytes"], len(self.DATA))
            self.assertEqual(record["sha256"], hashlib.sha256(self.DATA).hexdigest())
            self.assertEqual(record["license_id"], "CC-BY-4.0")
            self.assertFalse(record["path"].startswith("/"))
            self.assertEqual((output / record["path"]).read_bytes(), self.DATA)
            self.assertTrue((output / "download_receipt.json").is_file())
            stage_m._load_receipt(output)
            self.assertNotIn(str(ROOT), json.dumps(receipt))

    def test_download_byte_drift_is_a_hard_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.download_sources(
                    _downloadable_lock(self.DATA, wrong_bytes=True),
                    output,
                    source_ids=["depmap_rna_expression"],
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)
            self.assertIn("byte_mismatch", raised.exception.codes())
            self.assertEqual(list(output.glob("*.part")), [])

    def test_download_sha_drift_is_a_hard_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.download_sources(
                    _downloadable_lock(self.DATA, wrong_sha=True),
                    output,
                    source_ids=["depmap_rna_expression"],
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)
            self.assertIn("sha256_mismatch", raised.exception.codes())

    def test_download_size_cap_and_transport_failure(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            with self.assertRaises(stage_m.DownloadFailure):
                stage_m.download_sources(
                    _downloadable_lock(self.DATA),
                    output,
                    source_ids=["depmap_rna_expression"],
                    fetcher=_fake_fetcher(self.DATA),
                    max_file_bytes=len(self.DATA) - 1,
                )
            with self.assertRaises(stage_m.DownloadFailure):
                stage_m.download_sources(
                    _downloadable_lock(self.DATA),
                    output,
                    source_ids=["depmap_rna_expression"],
                    fetcher=_fake_fetcher(self.DATA, fail=OSError("network down")),
                )
            self.assertEqual(list(output.glob("*.part")), [])

    def test_download_cli_reports_drift_and_transport_exit_codes(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = stage_m.run_download(
                    _downloadable_lock(self.DATA, wrong_bytes=True),
                    output=output,
                    source_ids=["depmap_rna_expression"],
                    ack_local_only=True,
                    timeout=5.0,
                    max_file_bytes=1024 * 1024,
                    max_total_bytes=1024 * 1024,
                    fetcher=_fake_fetcher(self.DATA),
                )
            self.assertEqual(code, stage_m.EXIT_MISMATCH)
            self.assertEqual(json.loads(stream.getvalue())["error"], "byte_or_digest_mismatch")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = stage_m.run_download(
                    _downloadable_lock(self.DATA),
                    output=output,
                    source_ids=["depmap_rna_expression"],
                    ack_local_only=True,
                    timeout=5.0,
                    max_file_bytes=1024 * 1024,
                    max_total_bytes=1024 * 1024,
                    fetcher=_fake_fetcher(self.DATA, fail=OSError("boom")),
                )
            self.assertEqual(code, stage_m.EXIT_DOWNLOAD_FAILED)
            self.assertEqual(json.loads(stream.getvalue())["error"], "download_failed")

    def test_download_invalid_caps_are_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            with self.assertRaises(stage_m.SourceLockError):
                stage_m.download_sources(
                    _validated_declared(), output, fetcher=_fake_fetcher(self.DATA), max_file_bytes=0
                )
            with self.assertRaises(stage_m.SourceLockError):
                stage_m.download_sources(
                    _validated_declared(), output, fetcher=_fake_fetcher(self.DATA), max_total_bytes=0
                )


# ---------------------------------------------------------------------------
# Offline build from a local download receipt


class BuildLockTests(unittest.TestCase):
    DATA = b"SYNTHETIC\tfake source bytes for build tests\n"

    def _prepare(self, raw: Path):
        output = raw / "downloads"
        lock = _downloadable_lock(self.DATA)
        stage_m.download_sources(
            lock,
            output,
            source_ids=["depmap_rna_expression"],
            fetcher=_fake_fetcher(self.DATA),
            clock=lambda: stage_m.datetime(2026, 12, 11, tzinfo=stage_m.timezone.utc),
        )
        template_path = raw / "template.json"
        template_path.write_bytes(stage_m.canonical_json_bytes(lock))
        return output, template_path, lock

    def test_build_lock_repins_bytes_offline(self):
        with tempfile.TemporaryDirectory() as raw:
            output, template_path, template = self._prepare(Path(raw))
            built = stage_m.build_lock(template, output)
            self.assertEqual(built["lock_kind"], "locally_built")
            self.assertEqual(
                built["template_sha256"], hashlib.sha256(stage_m.canonical_json_bytes(template)).hexdigest()
            )
            source = next(item for item in built["sources"] if item["source_id"] == "depmap_rna_expression")
            self.assertEqual(source["bytes"], len(self.DATA))
            self.assertEqual(source["sha256"], hashlib.sha256(self.DATA).hexdigest())
            self.assertEqual(source["availability"]["method"], "GET")
            self.assertEqual(source["availability"]["checked_at"], "2026-12-11")
            self.assertEqual(source["unverified"], [])
            # Other declared sources keep their unverified SHA and facts.
            bundle = next(item for item in built["sources"] if item["source_id"] == "depmap_public_19q4_v3")
            self.assertEqual(bundle["bytes"], 6759579658)
            self.assertIsNone(bundle["sha256"])
            self.assertEqual(built["retrieved_at"], "2026-12-11")
            built_path = Path(raw) / "built_lock.json"
            stage_m.write_built_lock(template, output, built_path)
            self.assertTrue(built_path.is_file())
            self.assertTrue(stage_m.check_lock_file(built_path)["ok"])
            replay = stage_m.build_lock(template, output)
            self.assertEqual(stage_m.canonical_json_bytes(replay), stage_m.canonical_json_bytes(built))

    def test_build_lock_requires_a_valid_receipt(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "downloads"
            output.mkdir()
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.build_lock(stage_m.declared_source_lock(), output)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_REFUSED)
            self.assertIn("missing_file", raised.exception.codes())

    def test_build_lock_detects_tampered_download_file(self):
        with tempfile.TemporaryDirectory() as raw:
            output, _template_path, template = self._prepare(Path(raw))
            receipt = json.loads((output / "download_receipt.json").read_text(encoding="utf-8"))
            payload = output / receipt["files"][0]["path"]
            payload.write_bytes(self.DATA + b"tamper")
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.build_lock(template, output)
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_MISMATCH)

    def test_build_lock_refuses_in_repository_output_without_review_flag(self):
        with tempfile.TemporaryDirectory() as raw:
            output, _template_path, template = self._prepare(Path(raw))
            target = ROOT / "stage_m_built_lock_should_never_exist.json"
            self.assertFalse(target.exists())
            try:
                with self.assertRaises(stage_m.SourceLockError) as raised:
                    stage_m.write_built_lock(template, output, target)
            finally:
                self.assertFalse(target.exists())
            self.assertEqual(raised.exception.exit_code, stage_m.EXIT_REFUSED)
            self.assertIn("output_inside_repository", raised.exception.codes())

    def test_build_lock_cli_is_offline_and_deterministic(self):
        with tempfile.TemporaryDirectory() as raw:
            output, template_path, _template = self._prepare(Path(raw))
            built_path = Path(raw) / "built.json"
            first = subprocess.run(
                [
                    sys.executable,
                    str(TOOL_PATH),
                    "--build-lock",
                    "--template",
                    str(template_path),
                    "--download-dir",
                    str(output),
                    "--output",
                    str(built_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            payload = json.loads(first.stdout)
            self.assertFalse(payload["network_used"])
            self.assertTrue(payload["writes_data"])
            self.assertTrue(built_path.is_file())

    def test_write_template_and_validate_it(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "templates"
            summary = stage_m.write_declared_template(output)
            lock_path = output / "source_lock.template.json"
            claims_path = output / "literature_claims.template.json"
            self.assertTrue(lock_path.is_file())
            self.assertTrue(claims_path.is_file())
            self.assertEqual(summary["source_lock_sha256"], hashlib.sha256(stage_m.declared_lock_bytes()).hexdigest())
            report = stage_m.check_lock_file(lock_path, claims_path)
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "lock")
            code, _text, cli = _run_cli(
                ["--check", "--offline", "--lock", str(lock_path), "--claims", str(claims_path)]
            )
            self.assertEqual(code, stage_m.EXIT_OK)
            self.assertTrue(cli["ok"])

    def test_write_template_refuses_repository_by_default(self):
        target = ROOT / "stage_m_template_should_never_exist"
        self.assertFalse(target.exists())
        try:
            with self.assertRaises(stage_m.SourceLockError) as raised:
                stage_m.write_declared_template(target)
        finally:
            self.assertFalse(target.exists())
        self.assertIn("output_inside_repository", raised.exception.codes())


# ---------------------------------------------------------------------------
# Canonical form / summary digests


class CanonicalFormTests(unittest.TestCase):
    def test_canonical_json_is_stable_and_sorted(self):
        payload = {"b": 1, "a": [2, 1], "c": {"z": True, "y": None}}
        first = stage_m.canonical_json_bytes(payload)
        second = stage_m.canonical_json_bytes(dict(reversed(list(payload.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first, b'{"a":[2,1],"b":1,"c":{"y":null,"z":true}}')

    def test_declared_lock_and_claims_bytes_are_deterministic(self):
        self.assertEqual(stage_m.declared_lock_bytes(), stage_m.declared_lock_bytes())
        self.assertEqual(stage_m.declared_claim_bytes(), stage_m.declared_claim_bytes())
        lock = json.loads(stage_m.declared_lock_bytes())
        self.assertEqual(lock["lock_id"], "stage_m_sources_declared_v1")
        self.assertEqual(lock["claim_table_sha256"], hashlib.sha256(stage_m.declared_claim_bytes()).hexdigest())
        lock2 = stage_m.declared_source_lock()
        lock2["sources"][0]["notes"] = "mutated"
        self.assertNotEqual(stage_m.canonical_json_bytes(lock2), stage_m.declared_lock_bytes())

    def test_summary_digest_changes_with_content(self):
        lock = stage_m.declared_source_lock()
        before = stage_m.summarize_lock(lock)["lock_sha256"]
        lock["sources"][0]["notes"] = "changed"
        after = stage_m.summarize_lock(lock)["lock_sha256"]
        self.assertNotEqual(before, after)
        claims = _fixture_claims()
        before = stage_m.summarize_claims(claims)["claim_table_sha256"]
        claims["claims"][0]["notes"] = "changed"
        self.assertNotEqual(before, stage_m.summarize_claims(claims)["claim_table_sha256"])


# ---------------------------------------------------------------------------
# CLI surface


class CliTests(unittest.TestCase):
    def test_check_declared_and_fixture_modes(self):
        code, _text, payload = _run_cli(["--check", "--offline"])
        self.assertEqual(code, stage_m.EXIT_OK)
        self.assertEqual(payload["report"]["mode"], "declared")
        code, _text, payload = _run_cli(["--check", "--offline", "--fixture"])
        self.assertEqual(code, stage_m.EXIT_OK)
        self.assertEqual(payload["report"]["mode"], "fixture")

    def test_check_lock_mode_with_invalid_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            bad = Path(raw) / "bad.json"
            bad.write_text('{"schema": "wrong"}', encoding="utf-8")
            code, _text, payload = _run_cli(["--check", "--offline", "--lock", str(bad)])
            self.assertEqual(code, stage_m.EXIT_REFUSED)
            self.assertFalse(payload["ok"])
            self.assertIn("missing_field", payload["diagnostic_codes"])

    def test_fixture_and_lock_are_mutually_exclusive(self):
        code, _text, payload = _run_cli(
            ["--check", "--offline", "--fixture", "--lock", str(FIXTURES / "source_lock.json")]
        )
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_conflict")

    def test_claims_are_not_allowed_with_fixture(self):
        code, _text, payload = _run_cli(
            [
                "--check",
                "--offline",
                "--fixture",
                "--claims",
                str(FIXTURES / "literature_claims.json"),
            ]
        )
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_conflict")

    def test_write_fixture_cli_requires_force_for_non_empty_target(self):
        code, _text, payload = _run_cli(["--write-fixture", str(FIXTURES)])
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertFalse(payload["ok"])

    def test_write_template_cli_is_deterministic(self):
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "templates"
            code, _text, payload = _run_cli(["--write-template", str(output)])
            self.assertEqual(code, stage_m.EXIT_OK)
            self.assertTrue((output / "source_lock.template.json").is_file())
            self.assertTrue((output / "literature_claims.template.json").is_file())
            self.assertEqual(
                payload["source_lock_sha256"], hashlib.sha256(stage_m.declared_lock_bytes()).hexdigest()
            )
            self.assertEqual(
                payload["claim_table_sha256"], hashlib.sha256(stage_m.declared_claim_bytes()).hexdigest()
            )

    def test_mode_is_required(self):
        code, _text, payload = _run_cli([])
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_required")

    def test_multiple_modes_are_refused(self):
        code, _text, payload = _run_cli(
            ["--check", "--offline", "--probe", "--url", "https://figshare.com/x"]
        )
        self.assertEqual(code, stage_m.EXIT_REFUSED)
        self.assertEqual(payload["error"], "mode_required")


if __name__ == "__main__":
    unittest.main()
