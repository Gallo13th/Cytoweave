"""Internal byte-hash and provenance-string helpers for the real-source adapters.

The F0 transcriptome and F1 intensity adapters verify the same two things before
adapting data: the SHA-256 of one snapshot file, and a non-empty provenance
string in the snapshot manifest.  The mechanics (and their diagnostics) are
identical, so they live here instead of being copied into each adapter.

Each helper takes the calling module's own diagnostic constructor, so the
emitted code, path and remedy stay owned by the module that raised the error.
The module imports no CytoWeave module, which keeps it importable from any
source adapter without an import cycle.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
from pathlib import Path
from typing import Any, NoReturn


#: A diagnostic constructor supplied by the calling module (keyword-callable).
Fail = Callable[..., NoReturn]


def sha256_file(path: Path, *, fail: Fail) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``."""

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        fail("/snapshot", "readable snapshot files", str(path), code="E-REF-001", remedy=str(exc))


def require_text(mapping: Mapping[str, Any], key: str, path: str, *, fail: Fail) -> str:
    """Return the non-empty provenance string stored at ``key``."""

    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        fail(f"{path}/{key}", "a non-empty provenance string", value)
    return value
