"""Byte-deterministic NPZ writing for real-data adapters.

``numpy.savez`` stamps every zip entry with the current time, so two writes of
identical arrays produce different bytes and therefore different SHA-256 digests.
Real-data fixtures and their observation bindings must replay deterministically,
so the Stage F adapters write NPZ archives with a fixed entry timestamp and a
fixed entry order instead.
"""

from __future__ import annotations

from collections.abc import Mapping
import io
from pathlib import Path
from typing import Any
import zipfile

import numpy as np


_FIXED_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def save_deterministic_npz(path: str | Path, arrays: Mapping[str, Any]) -> None:
    """Write an uncompressed NPZ archive whose bytes depend only on its arrays."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=_FIXED_TIMESTAMP)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


__all__ = ["save_deterministic_npz"]
