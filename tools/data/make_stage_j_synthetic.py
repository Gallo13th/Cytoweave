"""Build or verify the self-authored, CC0 Stage J-3 synthetic panel fixture.

The fixture contains no real data, no third-party bytes and no network-derived
material.  It exists only to exercise the deterministic Stage J-3 mechanism
model and the future J-4 candidate-comparison layer locally and in offline CI.
Run from the repository root:

    PYTHONPATH=src python3 tools/data/make_stage_j_synthetic.py --check

``--check`` rebuilds the fixture in memory and compares it byte-for-byte with
the committed directory; it never writes and exits non-zero on any mismatch.
Without ``--check`` the canonical fixture directory is written; an existing
non-empty target needs an explicit ``--force`` maintainer rebuild.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = ROOT / "tests" / "fixtures" / "stage_j_synthetic"
sys.path.insert(0, str(ROOT / "src"))

from cytoweave.stage_j_model import (  # noqa: E402  (path bootstrap above)
    CHECK_REPORT_SCHEMA,
    FIXTURE_ID,
    check_fixture,
    default_fixture_dir,
    write_fixture,
)


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_TARGET)
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild in memory and verify the target byte-for-byte (never writes)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="allow overwriting an existing non-empty fixture directory",
    )
    arguments = parser.parse_args(argv)
    target = arguments.output
    if arguments.check:
        report = check_fixture(target)
        _print(dict(report))
        return 0 if report["status"] == "ok" else 1
    if target.exists() and any(target.iterdir()) and not arguments.force:
        raise SystemExit(
            f"refusing to overwrite existing non-empty fixture {target}; pass --force for an explicit rebuild"
        )
    digests = write_fixture(target)
    counts = check_fixture(target)["counts"]
    _print(
        {
            "schema": CHECK_REPORT_SCHEMA,
            "fixture_id": FIXTURE_ID,
            "status": "written",
            "fixture_dir": target.name,
            "files": len(digests),
            "digests": dict(digests),
            "counts": dict(counts),
            "default_target": str(default_fixture_dir().name),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
