#!/usr/bin/env python3
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

_SETTING_LINE = "set_option backward.isDefEq.respectTransparency false\n"


def inject_transparency_option(lean_source: str, namespace: str) -> str:
    """在唯一且完全匹配的 namespace 行后插入透明度设置，保留其余内容。"""
    if not isinstance(lean_source, str):
        raise TypeError("lean_source must be a str")
    if not isinstance(namespace, str):
        raise TypeError("namespace must be a str")

    if (
        not namespace
        or "\n" in namespace
        or "\r" in namespace
        or _SETTING_LINE.strip() in lean_source
    ):
        raise ValueError("unexpected template")
    expected_line = f"namespace {namespace}"
    lines = lean_source.splitlines(keepends=True)
    matches = [
        i for i, line in enumerate(lines) if line.rstrip("\r\n") == expected_line
    ]

    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one exact line {expected_line!r}, "
            f"found {len(matches)}"
        )

    index = matches[0]
    prefix = "".join(lines[: index + 1])
    suffix = "".join(lines[index + 1 :])

    # 仅有 namespace 行且文件末尾无换行时，补一个分隔换行以形成独立设置行。
    if not prefix.endswith(("\n", "\r")):
        prefix += "\n"

    return prefix + _SETTING_LINE + suffix


def run_gym_compat(gym_checkout: str | os.PathLike[str]) -> int:
    gym_path = os.path.abspath(os.fspath(gym_checkout))
    if not (Path(gym_path) / "tests/test_lean_integration.py").is_file():
        raise NotADirectoryError(gym_path)

    previous_cwd = os.getcwd()
    try:
        os.chdir(gym_path)

        from unittest.mock import patch
        from crnt_gym.codegen import CompiledNetwork

        original_lean_file = CompiledNetwork.lean_file

        @functools.wraps(original_lean_file)
        def patched_lean_file(self, checks=(), include_header=True):
            lean_source = original_lean_file(
                self,
                checks=checks,
                include_header=include_header,
            )
            return inject_transparency_option(lean_source, self.namespace)

        with patch.object(
            CompiledNetwork,
            "lean_file",
            new=patched_lean_file,
        ):
            import pytest

            exit_code = pytest.main(
                ["-q", "--tb=short", "-ra", "-p", "no:cacheprovider", "tests"]
            )

        return int(exit_code)
    finally:
        os.chdir(previous_cwd)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print(
            "usage: run_gym_compat.py <gym-checkout>",
            file=sys.stderr,
        )
        return 2
    return run_gym_compat(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
