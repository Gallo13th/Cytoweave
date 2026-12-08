"""Packaging, export and documentation-environment invariants.

These tests cover the repository surface that the scientific tests do not:
the version contract between ``pyproject.toml`` and ``cytoweave.__version__``,
the retired ``aivc`` compatibility alias, the public ``__all__`` surface, the
declared license files, and the documentation link checker.  They never alter
scientific gates or read real-data fixtures.
"""

from __future__ import annotations

from importlib import metadata, import_module
from pathlib import Path
import re
import subprocess
import sys
import tomllib
import unittest
import pkgutil

import cytoweave as cw


ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


class ExportSurfaceTests(unittest.TestCase):
    def test_public_all_names_resolve(self):
        self.assertIsInstance(cw.__all__, list)
        missing = [name for name in cw.__all__ if not hasattr(cw, name)]
        self.assertEqual(missing, [])
        self.assertRegex(cw.__version__, VERSION_PATTERN)

    def test_every_submodule_imports(self):
        failures = []
        for info in pkgutil.iter_modules(cw.__path__):
            try:
                import_module(f"cytoweave.{info.name}")
            except Exception as error:  # noqa: BLE001 - report every failure at once
                failures.append(f"{info.name}: {type(error).__name__}: {error}")
        self.assertEqual(failures, [])

    def test_aivc_compatibility_alias_is_retired(self):
        # D2/RF-6: only ``cytoweave`` is a distributed package.  The source
        # tree check keeps ``src/aivc`` from being resurrected by accident.
        source_root = ROOT / "src"
        if not source_root.is_dir():
            self.skipTest("source tree layout is not available")
        self.assertFalse(
            (source_root / "aivc").exists(),
            "src/aivc must not exist: the compatibility alias was retired",
        )


class DistributionMetadataTests(unittest.TestCase):
    def test_installed_distribution_version_matches_module(self):
        try:
            installed = metadata.version("cytoweave")
        except metadata.PackageNotFoundError:
            self.skipTest("cytoweave is imported from the source tree, not an installed distribution")
        self.assertEqual(installed, cw.__version__)

    def test_pyproject_version_matches_module_version(self):
        pyproject = ROOT / "pyproject.toml"
        if not pyproject.is_file():
            self.skipTest("pyproject.toml is not available in this checkout layout")
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["name"], "cytoweave")
        self.assertEqual(project["version"], cw.__version__)

    def test_license_and_notice_are_declared_and_present(self):
        pyproject = ROOT / "pyproject.toml"
        if not pyproject.is_file():
            self.skipTest("pyproject.toml is not available in this checkout layout")
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        license_files = project.get("license-files")
        self.assertIsNotNone(license_files, "pyproject.toml must declare license-files")
        for name in ("LICENSE", "NOTICE"):
            self.assertIn(name, license_files)
            self.assertTrue((ROOT / name).is_file(), f"missing {name}")


class DocumentationEnvironmentTests(unittest.TestCase):
    def test_documentation_links_resolve(self):
        checker = ROOT / "tools" / "verify" / "check_docs_links.py"
        if not checker.is_file():
            self.skipTest("documentation checker is not available in this checkout layout")
        completed = subprocess.run(
            [sys.executable, str(checker)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=(completed.stdout or "") + (completed.stderr or ""),
        )

    def test_notebooks_are_indexed_in_readme(self):
        readme = ROOT / "README.md"
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        if not readme.is_file() or not notebooks:
            self.skipTest("README.md or notebooks/ is not available in this checkout layout")
        text = readme.read_text(encoding="utf-8")
        missing = [path.name for path in notebooks if path.name not in text]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
