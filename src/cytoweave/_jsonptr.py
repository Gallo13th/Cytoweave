"""Shared JSON Pointer helpers for diagnostic paths.

One RFC 6901 escaping rule is defined here so every module that builds a
``/a/b``-style diagnostic path escapes tokens identically (``~`` -> ``~0``
and ``/`` -> ``~1``) and joins paths consistently.

This module has no CytoWeave dependencies, which keeps it importable from any
layer without creating a cycle.
"""

from __future__ import annotations

from typing import Any


def pointer_token(value: Any) -> str:
    """Return one JSON Pointer reference token with RFC 6901 escaping applied."""

    return str(value).replace("~", "~0").replace("/", "~1")


def child_pointer(path: str, token: Any) -> str:
    """Return the pointer of ``token`` directly below ``path``."""

    return f"{path}/{pointer_token(token)}"


def join_pointer(prefix: str, path: str) -> str:
    """Return ``path`` re-rooted under ``prefix``.

    A relative diagnostic ``path`` is already slash-prefixed, so this is plain
    concatenation; either side being empty keeps the other side unchanged.
    """

    if not path:
        return prefix
    if not prefix:
        return path
    return prefix + path


__all__ = [
    "child_pointer",
    "join_pointer",
    "pointer_token",
]
