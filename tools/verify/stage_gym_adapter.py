"""Stage a reviewable Gym source adaptation. Upstream tests are copied unchanged."""

from pathlib import Path
import argparse
import hashlib
import shutil
import inspect

from check_crnt_probe import validate_network

VERSION = "6ced89ff32a58661df96f47f1a9e5ee3e0373d25"


def stage(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    package = source / "crnt_gym"
    updates = {}
    for filename, digest, old, new in [
        (
            "../pyproject.toml",
            "664721593f3f865b79375bf37f995e919dd1deffec1c1efed16acb1922256508",
            'version = "0.0.1"',
            'version = "0.0.1+cytoweave.1"',
        ),
        (
            "backend/worker.py",
            "a31582aecebd9752a0e8722898fa7616079764140102872f90d1e019f5899cba",
            '_DEFAULT_REPL_BIN = _REPO_ROOT',
            'import os\n_DEFAULT_REPL_BIN = Path(os.environ["CYTOWEAVE_REPL"]) if "CYTOWEAVE_REPL" in os.environ else _REPO_ROOT',
        ),
        (
            "codegen.py",
            "975114a118b7bc2492b34608f99f25bdaea779af1c85a8b5239e6fa5caa56fb6",
            'parts.append(f"namespace {self.namespace}\\n")',
            'parts.append(f"namespace {self.namespace}\\nset_option backward.isDefEq.respectTransparency false\\n")',
        ),
        (
            "objectives.py",
            "14e3126f124746d4b8503cb165b68da1290b2f7d974e79897d9b3e24cd4d6017",
            "    return verdict_from_result(objective, result)",
            "    from .structural_witness import refine\n    raw = verdict_from_result(objective, result)\n    return raw if assumptions else refine(crn, result, raw)",
        ),
    ]:
        original = (package / filename).read_bytes()
        if (
            hashlib.sha256(original).hexdigest() != digest
            or original.decode().count(old) != 1
        ):
            raise ValueError(f"unexpected {filename} for {VERSION}")
        updates[filename] = original.decode().replace(old, new)
    shutil.copytree(
        source,
        dest,
        ignore=shutil.ignore_patterns(
            ".repl", ".git", "*.pyc", "__pycache__", ".pytest_cache"
        ),
    )
    for filename, text in updates.items():
        (dest / "crnt_gym" / filename).write_text(text)
    witness = Path(__file__).with_name("crnt_witness.py").read_text()
    (dest / "crnt_gym/structural_witness.py").write_text(
        witness.replace("from tools.verify.check_crnt_probe import validate_network",
                        inspect.getsource(validate_network))
    )
    (dest / ".repl").symlink_to((source / ".repl").resolve(), target_is_directory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    stage(args.source, args.dest)
