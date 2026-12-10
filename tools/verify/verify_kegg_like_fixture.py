#!/usr/bin/env python3
"""Offline verifier for the CC0 KEGG-*like* synthetic fixture and adapter.

Checks, without any network access:

1. the committed ``manifest.json`` bytes and release match their pins (source drift);
2. every documented table byte/digest declaration matches the committed files;
3. the fixture is project-authored synthetic CC0 and claims no real KEGG data;
4. the adapter loads it and produces a structure-only module
   (``module_ready=true``, ``simulate_ready=false``, ``kinetic_overlay_required=true``);
5. the adapter module contains no network or bundle write-back code;
6. the committed fixture is byte-identical to a fresh deterministic rebuild.

Exit codes distinguish failure classes: 0 success, 2 schema failure, 3 source
drift, 4 mapping/adaptation conflict, 5 claim/readiness violation, 6 rebuild
mismatch.  Run from any checkout:

    PYTHONPATH=src python3 tools/verify/verify_kegg_like_fixture.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "kegg_like_cc0"
ADAPTER = ROOT / "src" / "cytoweave" / "kegg_source.py"
BUILDER = ROOT / "tools" / "data" / "make_kegg_like_fixture.py"
sys.path.insert(0, str(ROOT / "src"))

from cytoweave.kegg_source import (  # noqa: E402  (path bootstrap above)
    OPTIONAL_TABLES,
    REQUIRED_TABLES,
    SOURCE_LABELS,
    TABLE_SCHEMAS,
    adapt_kegg_snapshot,
    load_kegg_bundle,
)


#: Intentional drift gates: a fixture rebuild is a maintainer action and must
#: update these pins together with the reviewed fixture bytes.
PINNED_RELEASE = "kegg-like-cc0-2026.12"
PINNED_MANIFEST_SHA256 = "dec9af59a19a36072ee268ec1c47269f9953e2cfa56b433eac89e8201cc15632"
PINNED_MODULE_DIGEST = "fa87f489bc6ad3b580380aa45cbd4d58504405363f9b55ee5347056cd64c79d8"
PINNED_PROJECTION_DIGEST = "84c2f3051cb11c1e92298fd50b181f08401584f99a0e10e424eaa392b2409bd3"

REAL_KEGG_ID = re.compile(r"\b(?:[CGDR][0-9]{5}|(?:map|ko|[a-z]{3,4})[0-9]{5})\b")
FAILURES: list[tuple[str, str, str]] = []


def check(category: str, name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"PASS {name}")
        return
    FAILURES.append((category, name, detail))
    print(f"FAIL {name}{(': ' + detail) if detail else ''}")


def fail_exit_code() -> int:
    order = ("schema", "drift", "mapping", "claim", "rebuild")
    codes = {"schema": 2, "drift": 3, "mapping": 4, "claim": 5, "rebuild": 6}
    for category in order:
        if any(item[0] == category for item in FAILURES):
            return codes[category]
    return 0


def main() -> int:
    manifest_path = FIXTURE / "manifest.json"
    check("schema", "manifest.json exists", manifest_path.is_file())
    if not manifest_path.is_file():
        return fail_exit_code()
    manifest_bytes = manifest_path.read_bytes()
    actual_digest = hashlib.sha256(manifest_bytes).hexdigest()
    check(
        "drift", "manifest sha256 matches the reviewed pin",
        actual_digest == PINNED_MANIFEST_SHA256, actual_digest,
    )
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    check(
        "drift", "release matches the reviewed pin",
        manifest.get("release") == PINNED_RELEASE, str(manifest.get("release")),
    )
    check(
        "schema", "documented table set is exactly declared",
        set(manifest.get("files", {})) == set(REQUIRED_TABLES) | set(OPTIONAL_TABLES),
    )
    for alias, declaration in sorted(manifest.get("files", {}).items()):
        path = FIXTURE / alias
        check("drift", f"{alias} exists", path.is_file())
        if not path.is_file():
            continue
        raw = path.read_bytes()
        check("drift", f"{alias} sha256 matches the manifest", hashlib.sha256(raw).hexdigest() == declaration.get("sha256"))
        check("schema", f"{alias} byte size matches the manifest", len(raw) == declaration.get("bytes"))
        check(
            "schema", f"{alias} table schema is documented",
            declaration.get("schema") == TABLE_SCHEMAS[alias][0], str(declaration.get("schema")),
        )

    snapshot = load_kegg_bundle(FIXTURE, expected_release=PINNED_RELEASE, expected_digest=actual_digest)
    check("claim", "fixture is project-authored synthetic CC0", snapshot.bundle_kind == "synthetic_cc0")
    check("claim", "fixture explicitly declares no real KEGG data", snapshot.contains_real_kegg_data is False)
    check("claim", "fixture license is CC0-1.0", snapshot.license_id == "CC0-1.0")
    check("claim", "fixture does not impersonate a real organism", snapshot.taxon_id is None)
    check("schema", "all documented tables were parsed", tuple(sorted(snapshot.source_files)) == tuple(sorted(TABLE_SCHEMAS)))
    text_blobs = [manifest_bytes.decode("utf-8")]
    for alias in sorted(TABLE_SCHEMAS):
        text_blobs.append((FIXTURE / alias).read_text(encoding="utf-8"))
    leaked = sorted({match for text in text_blobs for match in REAL_KEGG_ID.findall(text)})
    check("claim", "fixture reuses no real KEGG identifier namespace", not leaked, repr(leaked))

    result = adapt_kegg_snapshot(
        snapshot,
        module_id="kegg_like_glycolysis_slice",
        module_version="1.0.0",
        variable_unit="mM",
    )
    report = result.report
    check("mapping", "fixture adapts without blocking conflicts", not report.blocking_conflicts,
          repr([item.code for item in report.blocking_conflicts]))
    check("claim", "module_ready is true (structure only)", report.module_ready and result.module is not None)
    check("claim", "simulate_ready is false", report.readiness["simulate_ready"] is False)
    check("claim", "assembly_ready is false before overlay binding", report.readiness["assembly_ready"] is False)
    check("claim", "kinetic_overlay_required marker is true", report.kinetic_overlay_required is True)
    if result.module is not None:
        check("claim", "module carries no inferred rate channels", result.module.model.channels == ())
        check("claim", "module carries no inferred parameters", result.module.model.parameters == ())
        check("claim", "module validation metadata is structure-only", result.module.validation.get("rate_laws") == "absent")
        check("claim", "module digest matches the reviewed pin",
              result.module.module_digest == PINNED_MODULE_DIGEST, str(result.module.module_digest))
        check("claim", "source label is the synthetic fixture label",
              report.source == SOURCE_LABELS["synthetic_cc0"], report.source)
    check("mapping", "records_read/adapted/excluded are the reviewed counts",
          (report.records_read, report.records_adapted, report.records_excluded) == (12, 9, 3),
          repr((report.records_read, report.records_adapted, report.records_excluded)))
    check("mapping", "exclusions are exactly one bystander compound and two evidence-only arcs",
          [item.record_type for item in report.exclusions] == ["compound", "regulation_arc", "regulation_arc"],
          repr([item.record_type for item in report.exclusions]))
    if result.projection is not None:
        check("mapping", "projection digest matches the reviewed pin",
              result.projection.projection_digest == PINNED_PROJECTION_DIGEST,
              str(result.projection.projection_digest))
        check("mapping", "projection covers three reactions and six exactly mapped compounds",
              len(result.projection.reactions) == 3 and len(result.projection.compounds) == 6)
        check("claim", "projection readiness keeps simulation closed",
              result.projection.readiness.get("structure_ready") is True
              and result.projection.readiness.get("simulate_ready") is False)

    adapter_source = ADAPTER.read_text(encoding="utf-8")
    for forbidden in ("urllib", "requests", "urllib3", "http.client", "socket", "urlopen", "ftplib"):
        check("claim", f"adapter has no {forbidden} network code", forbidden not in adapter_source)
    check("claim", "adapter has no bundle write-back code",
          ".write_bytes(" not in adapter_source and ".write_text(" not in adapter_source)

    with tempfile.TemporaryDirectory(prefix="kegg-verify-") as temporary:
        target = Path(temporary) / "rebuilt"
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, str(BUILDER), "--output", str(target)],
            cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
        )
        check("rebuild", "deterministic builder succeeds", completed.returncode == 0, completed.stderr[-400:])
        if completed.returncode == 0:
            committed = sorted(path.name for path in FIXTURE.iterdir())
            rebuilt = sorted(path.name for path in target.iterdir())
            check("rebuild", "rebuilt bundle has the same file set", committed == rebuilt, repr((committed, rebuilt)))
            mismatched = [
                name for name in committed
                if name in rebuilt and (FIXTURE / name).read_bytes() != (target / name).read_bytes()
            ]
            check("rebuild", "rebuilt bundle is byte-identical to the committed fixture", not mismatched, repr(mismatched))

    if FAILURES:
        print(json.dumps({"status": "FAIL", "failures": FAILURES}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({
            "status": "PASS",
            "fixture": str(FIXTURE.relative_to(ROOT)),
            "release": PINNED_RELEASE,
            "manifest_sha256": PINNED_MANIFEST_SHA256,
            "module_digest": PINNED_MODULE_DIGEST,
            "projection_digest": PINNED_PROJECTION_DIGEST,
        }, indent=2))
    return fail_exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
