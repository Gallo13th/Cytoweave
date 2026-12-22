"""Audit two fixed Gym-generated theorems. No general model certification."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import re
from collections.abc import Sequence

_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_REC = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
)
_AX = {"propext", "Classical.choice", "Quot.sound"}


def check_axioms(stdout, names):
    if (
        not isinstance(stdout, str)
        or not isinstance(names, Sequence)
        or isinstance(names, (str, bytes))
    ):
        raise ValueError("bad arguments")
    ns = list(names)
    if not ns or any(not isinstance(n, str) or _ID.fullmatch(n) is None for n in ns):
        raise ValueError("bad names")
    if len(ns) != len(set(ns)):
        raise ValueError("duplicate names")
    expected, out = set(ns), {}
    for line in stdout.split("\n"):
        if line == "":
            continue
        m = _REC.fullmatch(line)
        if m is None:
            raise ValueError("bad line")
        name, body = m.group(1), m.group(2)
        if name not in expected or name in out:
            raise ValueError("unexpected or duplicate name")
        if body is None:
            axs = []
        else:
            axs = body.split(", ")
            if len(axs) != len(set(axs)) or any(a not in _AX for a in axs):
                raise ValueError("bad axioms")
            axs.sort()
        out[name] = axs
    if len(out) != len(ns):
        raise ValueError("missing declaration")
    return {n: out[n] for n in ns}


PREFIX = "import Mathlib.Tactic.DeriveFintype\nimport CRNT\n\nopen CRNT\n"
SLIM_IMPORTS = (
    "import CRNT.Decision.DeficiencyZeroTactic\n"
    "import CRNT.Decision.DirectedReachability\n"
)
ADAPT = "set_option backward.isDefEq.respectTransparency false\n"


def render(source: str, *, slim: bool, adapt: bool) -> str:
    if not source.startswith(PREFIX):
        raise ValueError("unreviewed template")
    tail = source[len(PREFIX) :]
    head = (
        "import Mathlib.Tactic.DeriveFintype\n"
        + (SLIM_IMPORTS if slim else "import CRNT\n")
        + "\nopen CRNT\n"
    )
    if adapt:
        head += ADAPT
    return head + tail


def inspect_run(
    proc: subprocess.CompletedProcess[str], names: list[str]
) -> dict[str, Any]:
    if proc.returncode != 0:
        return {"status": "lean_failed"}
    if proc.stderr:
        return {"status": "unexpected_stderr"}
    try:
        axioms = check_axioms(proc.stdout, names)
    except ValueError:
        return {"status": "audit_failed"}
    return {"status": "passed", "axioms": axioms}


NAMESPACE = "CRNT.Generated.Net"
THEOREMS = ["weakly_reversible_cert", "deficiency_zero_cert"]


def fixture_source():
    from crnt_gym import CRN, Reaction
    from crnt_gym.codegen import compile_network
    from crnt_gym.backend.lean import _CERTIFIABLE

    model = CRN(
        species=["A", "B"],
        reactions=[Reaction({"A": 1}, {"B": 1}), Reaction({"B": 1}, {"A": 1})],
    )
    lines = []
    for thm in THEOREMS:
        statement, tactic = _CERTIFIABLE[thm.removesuffix("_cert")]
        lines.extend(
            [f"theorem {thm} : {statement} := {tactic}", f"#print axioms {thm}"]
        )
    return compile_network(model, namespace=NAMESPACE).lean_file(lines)


FIXTURE_SHA256 = "e9ad4f5d665fab7b0aaffd0b0b76e4c184450ed922e1108a5dee0baee9f5e34d"


def verify_source(source):
    if hashlib.sha256(source.encode()).hexdigest() != FIXTURE_SHA256:
        raise ValueError("unreviewed network, statement or proof template")


def run_pair(project, *, slim):
    from crnt_gym.provenance import collect
    from crnt_gym.backend.lean import LeanBackend

    meta = collect(project)
    if (
        meta.crnt_lean_commit != "7386777488a41efd92e6abc2bccf889fb611660e"
        or meta.lean_version != "leanprover/lean4:v4.34.0"
    ):
        raise ValueError("unreviewed CRNT-Lean checkout")
    original = fixture_source()
    verify_source(original)
    names = [f"{NAMESPACE}.{t}" for t in THEOREMS]
    report = {
        "original_sha256": FIXTURE_SHA256,
        "imports": "minimal" if slim else "full",
        "commit": meta.crnt_lean_commit,
        "toolchain": meta.lean_version,
    }
    with tempfile.TemporaryDirectory() as temp:
        for key, adapt in [("baseline", False), ("adapted", True)]:
            path = Path(temp) / "GymPair.lean"
            source = render(original, slim=slim, adapt=adapt)
            path.write_bytes(source.encode())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            try:
                proc = subprocess.run(
                    ["lake", "env", "lean", str(path)],
                    cwd=project,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except subprocess.TimeoutExpired:
                report[key] = {"status": "timeout", "sha256": digest}
                continue
            result = inspect_run(proc, names)
            report[key] = result | {
                "sha256": digest,
                "exit": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
            if result["status"] == "passed":
                first = proc.stdout.strip().splitlines()[0]
                renamed = proc.stdout.replace(names[1], "Other.name")
                report[key]["gym_accepts_missing"] = LeanBackend._axioms_clean(first)
                report[key]["gym_accepts_renamed"] = LeanBackend._axioms_clean(renamed)
                for bad in (first, renamed):
                    try:
                        check_axioms(bad, names)
                    except ValueError:
                        continue
                    raise RuntimeError("negative control accepted")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--minimal-imports", action="store_true")
    args = parser.parse_args()
    report = run_pair(args.project.resolve(), slim=args.minimal_imports)
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(0 if report["adapted"]["status"] == "passed" else 1)
