from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cytoweave_real_data_pipeline", ROOT / "tools" / "data" / "real_data_pipeline.py",
)
pipeline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pipeline)
RHEA_SPEC = importlib.util.spec_from_file_location(
    "cytoweave_make_rhea_snapshot", ROOT / "tools" / "data" / "make_rhea_snapshot.py",
)
rhea_generator = importlib.util.module_from_spec(RHEA_SPEC)
assert RHEA_SPEC.loader is not None
RHEA_SPEC.loader.exec_module(rhea_generator)


class RealDataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = pipeline.load_catalog()
        self.fixtures = ROOT / "tests" / "fixtures"

    def test_catalog_matches_every_versioned_source_declaration(self) -> None:
        result = pipeline.validate_catalog_against_fixtures(self.catalog, self.fixtures)
        self.assertEqual(
            result,
            {"source_manifests_checked": 8, "control_replicate_fixtures_checked": 1},
        )
        managed = pipeline.managed_fixture_files(self.fixtures)
        self.assertTrue(managed)
        comparison = pipeline.compare_fixture_trees(self.fixtures, self.fixtures)
        self.assertEqual(comparison["fixture_groups"], len(pipeline.MANAGED_GROUPS))
        self.assertEqual(comparison["files"], len(managed))

    def test_full_rebuild_command_rebuilds_the_control_replicate_projection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "fixtures"
            output.mkdir()
            with mock.patch.object(pipeline.subprocess, "run") as run:
                pipeline.build_fixtures(root / "data", output)
        commands = [call.args[0] for call in run.call_args_list]
        rebuild = [
            command for command in commands
            if Path(command[1]).name == "verify_stage_g_replicates.py"
        ]
        expected = [
            sys.executable,
            str(ROOT / "tools" / "data" / "verify_stage_g_replicates.py"),
            "--write",
        ]
        self.assertEqual(rebuild, [expected])
        self.assertIn(pipeline.CONTROL_REPLICATES_FIXTURE, pipeline.MANAGED_GROUPS)

    def test_control_replicate_fixture_source_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixtures = Path(temporary) / "fixtures"
            shutil.copytree(self.fixtures, fixtures)
            path = fixtures / pipeline.CONTROL_REPLICATES_FIXTURE
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["source"]["sha256"] = "0" * 64
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(pipeline.PipelineError, "full-source identity"):
                pipeline.validate_catalog_against_fixtures(self.catalog, fixtures)

    def test_catalog_rejects_unsafe_paths_and_non_https_downloads(self) -> None:
        for path in ("../escape", "/absolute", ".", "a\\b"):
            with self.subTest(path=path), self.assertRaises(pipeline.PipelineError):
                pipeline.safe_relative_path(path)
        catalog = copy.deepcopy(self.catalog)
        catalog["sources"]["pbmc_1k_v3"]["download_url"] = "http://example.com/source.tar.gz"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "catalog.json"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            with self.assertRaisesRegex(pipeline.PipelineError, "HTTPS"):
                pipeline.load_catalog(path)

    def test_fetch_is_atomic_and_rejects_digest_drift(self) -> None:
        payload = b"real source bytes\n"
        source = {
            "path": "nested/source.bin",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "download_url": "https://example.com/source.bin",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(pipeline.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                result = pipeline.fetch_source("test", source, root, force=True)
            self.assertEqual(result["status"], "downloaded")
            self.assertEqual((root / source["path"]).read_bytes(), payload)

            bad_root = root / "bad"
            drifted = dict(source, sha256="0" * 64)
            with mock.patch.object(pipeline.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                with self.assertRaisesRegex(pipeline.PipelineError, "SHA-256"):
                    pipeline.fetch_source("test", drifted, bad_root, force=True)
            self.assertFalse((bad_root / source["path"]).exists())
            self.assertFalse((bad_root / (source["path"] + ".part")).exists())

    def test_connection_failure_uses_one_curl_fallback(self) -> None:
        payload = b"fallback source bytes\n"
        source = {
            "path": "source.bin",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "download_url": "https://example.com/source.bin",
        }

        def fake_curl(command, check):
            self.assertTrue(check)
            Path(command[command.index("--output") + 1]).write_bytes(payload)

        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(
                pipeline.urllib.request, "urlopen",
                side_effect=pipeline.urllib.error.URLError("connection reset"),
            ) as urlopen, mock.patch.object(pipeline.subprocess, "run", side_effect=fake_curl) as curl:
                result = pipeline.fetch_source("test", source, Path(temporary), force=True)
            self.assertEqual(result["transport"], "curl")
            urlopen.assert_called_once()
            curl.assert_called_once()

    @staticmethod
    def _write_10x_archive(path: Path, payloads: dict[str, bytes], duplicate: bool = False) -> dict:
        with tarfile.open(path, "w:gz") as archive:
            for name, payload in payloads.items():
                for _ in range(2 if duplicate and name.endswith("matrix.mtx.gz") else 1):
                    member = tarfile.TarInfo(name)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
        return {
            "path": "source/archive.tar.gz",
            "bytes": path.stat().st_size,
            "sha256": pipeline.sha256(path),
            "kind": "10x_tar_gz",
            "members": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
        }

    def test_safe_extract_rejects_duplicate_and_drifted_members(self) -> None:
        payloads = {
            "filtered_feature_bc_matrix/barcodes.tsv.gz": b"barcodes",
            "filtered_feature_bc_matrix/features.tsv.gz": b"features",
            "filtered_feature_bc_matrix/matrix.mtx.gz": b"matrix",
        }
        for mode in ("duplicate", "digest"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive = root / "source" / "archive.tar.gz"
                archive.parent.mkdir(parents=True)
                source = self._write_10x_archive(archive, payloads, duplicate=mode == "duplicate")
                if mode == "digest":
                    source["members"]["filtered_feature_bc_matrix/matrix.mtx.gz"] = "0" * 64
                with self.assertRaises(pipeline.PipelineError):
                    pipeline.extract_10x("source", source, root)
                self.assertFalse(list(root.rglob("*.part")))

    def test_compare_reports_missing_unexpected_and_mismatched_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = root / "expected"
            actual = root / "actual"
            shutil.copytree(self.fixtures, expected)
            shutil.copytree(self.fixtures, actual)
            changed = "plos_biology_metabolome_time_subset/intensities.tsv"
            removed = "reactome_mad1_release98.json"
            (actual / changed).write_text("drift\n", encoding="utf-8")
            (actual / removed).unlink()
            (actual / "unexpected.txt").write_text("unexpected\n", encoding="utf-8")
            with self.assertRaises(pipeline.PipelineError) as caught:
                pipeline.compare_fixture_trees(expected, actual)
            report = json.loads(str(caught.exception))
            self.assertEqual(report["missing"], [removed])
            self.assertEqual(report["unexpected"], ["unexpected.txt"])
            self.assertEqual(report["mismatched"], [changed])

    def test_rhea_license_normalization_removes_only_request_challenge(self) -> None:
        license_text = "Creative Commons Attribution 4.0 International (CC BY 4.0) License"

        def page(request_id: str) -> bytes:
            return (
                f"<html><p>{license_text}</p>"
                f"<script>(function(){{function c(){{var x=\"window.__CF$cv$params={{r:'{request_id}'}}\";}}}})();</script></body></html>"
            ).encode("utf-8")

        first = rhea_generator.normalize_rhea_license(page("first"))
        second = rhea_generator.normalize_rhea_license(page("second"))
        self.assertEqual(first, second)
        self.assertIn(license_text.encode("utf-8"), first)
        self.assertNotIn(b"Cloudflare", first)
        with self.assertRaisesRegex(ValueError, "license text is missing"):
            rhea_generator.normalize_rhea_license(b"<html>license removed</html>")

    def test_output_root_protection_blocks_destructive_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            fixtures = root / "fixtures"
            for target in (data, root, fixtures, fixtures / "rebuilt"):
                with self.subTest(target=target), self.assertRaises(pipeline.PipelineError):
                    pipeline.validate_output_root(target, fixtures, data)
            pipeline.validate_output_root(data / "rebuilt_fixtures", fixtures, data)

    def test_verify_file_checks_size_before_accepting_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source"
            path.write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(pipeline.verify_file(path, digest, 3)["bytes"], 3)
            with self.assertRaisesRegex(pipeline.PipelineError, "expected 4 bytes"):
                pipeline.verify_file(path, digest, 4)


if __name__ == "__main__":
    unittest.main()
