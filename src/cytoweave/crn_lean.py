# src/cytoweave/crn_lean.py
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from typing import Any

_NAMES = {"weakly_reversible", "deficiency_zero"}
_ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
_THEOREM_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*\Z")


def _validated_rows(
    projection: Any,
) -> tuple[int, list[tuple[tuple[int, ...], tuple[int, ...]]]]:
    states = getattr(projection, "states", None)
    if type(states) is not tuple or any(type(s) is not str for s in states):
        raise TypeError("states must be a tuple of str")
    sources = getattr(projection, "sources", None)
    targets = getattr(projection, "targets", None)
    if type(sources) is not tuple or type(targets) is not tuple:
        raise TypeError("sources and targets must be tuples")
    if not states or len(set(states)) != len(states):
        raise ValueError("empty or duplicate states")
    if len(sources) != len(targets):
        raise ValueError("sources and targets must have the same number of rows")
    n, rows = len(states), []
    for a, b in zip(sources, targets):
        if type(a) is not tuple or type(b) is not tuple or len(a) != n or len(b) != n:
            raise ValueError("reaction rows must match the species count")
        for value in a + b:
            if type(value) is not int:
                raise TypeError("multiplicities must be integers")
            if value < 0:
                raise ValueError("multiplicities must be nonnegative")
        rows.append((a, b))
    return n, rows


def _vec(values: tuple[int, ...]) -> str:
    return "#[" + ",".join(str(v) for v in values) + "]"


def _network(
    num_species: int, rows: list[tuple[tuple[int, ...], tuple[int, ...]]]
) -> str:
    reactions = ", ".join(
        f"{{source := {_vec(a)}, target := {_vec(b)}}}" for a, b in rows
    )
    return f"{{ numSpecies := {num_species}, reactions := #[{reactions}] }}"


def generate(projection: Any, name: str, truth: bool) -> tuple[str, str]:
    if type(name) is not str:
        raise TypeError("name must be a string")
    if name not in _NAMES:
        raise ValueError("unsupported theorem name")
    if type(truth) is not bool:
        raise TypeError("truth must be a bool")
    if name == "deficiency_zero" and not truth:
        raise ValueError("deficiency_zero only supports truth=True")

    num_species, rows = _validated_rows(projection)
    if name == "weakly_reversible":
        theorem, prop, tactic = (
            "wr",
            "d.toNetwork.WeaklyReversible",
            "by decide +kernel",
        )
        if not truth:
            prop = "¬ " + prop
    else:
        theorem = "dz"
        prop = "d.toNetwork.DeficiencyZero"
        tactic = "by crnt_deficiency_zero"

    theorem_id = f"Cytoweave.{theorem}"
    source = (
        "\n".join(
            [
                "import CRNT.Interop.NetworkData",
                "import CRNT.Decision.DirectedReachability",
                "import CRNT.Decision.DeficiencyZeroTactic",
                "open CRNT",
                "namespace Cytoweave",
                f"def d : NetworkData := {_network(num_species, rows)}",
                f"theorem {theorem} : {prop} := {tactic}",
                "end Cytoweave",
                f"#print axioms {theorem_id}",
            ]
        )
        + "\n"
    )
    return source, theorem_id


def _audit(stdout: str, theorem_id: str) -> tuple[str, ...] | None:
    lines = stdout.splitlines()
    if len(lines) != 1:
        return None
    pattern = (
        rf"'{re.escape(theorem_id)}' "
        rf"(?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)"
    )
    match = re.fullmatch(pattern, lines[0])
    if match is None:
        return None
    if match.group(1) is None:
        return ()
    axioms = [item.strip() for item in match.group(1).split(",")]
    if (
        not axioms
        or any(not item for item in axioms)
        or len(axioms) != len(set(axioms))
        or not set(axioms) <= _ALLOWED_AXIOMS
    ):
        return None
    return tuple(axioms)


def certify(projection, name, truth, project, timeout=60):
    source, theorem_id = generate(projection, name, truth)
    return _run_lean(source, theorem_id, project, timeout)


def _run_lean(
    source: str, theorem_id: str, project: Any, timeout: float
) -> tuple[str, tuple[str, ...]]:
    if type(source) is not str:
        raise TypeError("source must be a string")
    if type(theorem_id) is not str or _THEOREM_ID.fullmatch(theorem_id) is None:
        raise ValueError("invalid theorem_id")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a number")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")
    try:
        cwd = os.fspath(project)
    except TypeError as exc:
        raise TypeError("project must be path-like") from exc
    if not isinstance(cwd, str):
        raise TypeError("project must be a string path")

    path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".lean", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(source)
            path = handle.name
        try:
            proc = subprocess.run(
                ["lake", "env", "lean", path],
                cwd=cwd,
                timeout=timeout,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return "timeout", ()
        except OSError:
            return "missing", ()
        if proc.returncode != 0:
            return "compile_error", ()
        axioms = _audit(proc.stdout, theorem_id)
        if axioms is None:
            return "audit_failed", ()
        return "proved", axioms
    finally:
        if path is not None:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
