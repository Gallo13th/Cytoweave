"""Check dependency order and evidence references. Scientific approval is manual."""

from pathlib import Path
import csv
from graphlib import TopologicalSorter, CycleError
import re
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("id", "depends", "status", "owner", "scope", "acceptance", "evidence")
STATUS = {"TODO", "ACTIVE", "BLOCKED", "REVIEW", "DONE"}


def validate(rows, root):
    root = Path(root).resolve()
    if not root.is_dir() or not rows:
        raise ValueError("empty plan or missing root")
    tasks, deps = {}, {}
    for r in rows:
        if (
            not isinstance(r, dict)
            or set(r) != set(FIELDS)
            or not all(isinstance(v, str) for v in r.values())
        ):
            raise ValueError("malformed row")
        key = r["id"]
        if not re.fullmatch(r"[A-Z][A-Z0-9.-]*", key) or key in tasks:
            raise ValueError(f"invalid or duplicate id {key}")
        if r["status"] not in STATUS or r["owner"] not in {"FLASH", "LEAD"}:
            raise ValueError(f"{key} status/owner")
        if not r["scope"].strip() or not r["acceptance"].strip():
            raise ValueError(f"{key} missing scope or acceptance")
        ds = r["depends"].split(",") if r["depends"] else []
        if key in ds or len(set(ds)) != len(ds):
            raise ValueError(f"{key} invalid dependencies")
        ev = r["evidence"]
        if ev:
            p = (root / ev).resolve()
            if (
                Path(ev).is_absolute()
                or not p.is_relative_to(root)
                or not p.is_file()
                or not p.stat().st_size
            ):
                raise ValueError(f"{key} evidence must be a nonempty project file")
        elif r["status"] in {"REVIEW", "DONE"}:
            raise ValueError(f"{key} missing evidence")
        tasks[key], deps[key] = r, ds
    for k, ds in deps.items():
        if set(ds) - tasks.keys():
            raise ValueError(f"{k} unknown prerequisite")
    try:
        tuple(TopologicalSorter(deps).static_order())
    except CycleError as e:
        raise ValueError("dependency cycle") from e
    ready = []
    for k, r in tasks.items():
        satisfied = all(tasks[d]["status"] == "DONE" for d in deps[k])
        if r["status"] in {"ACTIVE", "REVIEW", "DONE"} and not satisfied:
            raise ValueError(f"{k} unmet prerequisite")
        if r["status"] == "TODO" and satisfied:
            ready.append(k)
    return sorted(ready)


ASSET_FIELDS = "id name priority mode scope source verification revision license toolchain build tests".split()


def validate_assets(assets):
    if len(assets) != 21:
        raise ValueError("expected 21 assets")
    ids = set()
    for a in assets:
        if (
            not isinstance(a, dict)
            or list(a) != ASSET_FIELDS
            or any(
                not isinstance(v, str) or not v.strip() or v != v.strip()
                for v in a.values()
            )
        ):
            raise ValueError("asset columns")
        ids.add(a["id"])
        u = urlparse(a["source"])
        if u.scheme != "https" or not u.hostname or u.username is not None:
            raise ValueError("asset source")
        status = a["verification"]
        if status not in {"CANDIDATE", "PINNED", "VERIFIED"}:
            raise ValueError("asset status")
        if status != "CANDIDATE" and any(
            a[c] == "-" for c in ("revision", "license", "toolchain")
        ):
            raise ValueError("incomplete pin")
        if a["revision"] != "-" and not re.fullmatch("[0-9a-f]{40}", a["revision"]):
            raise ValueError("asset revision")
        checks = {a["build"], a["tests"]}
        if not checks <= {"NOT_RUN", "FAIL", "PASS"} or (
            status == "VERIFIED" and checks != {"PASS"}
        ):
            raise ValueError("asset verification")
    if ids != {f"EXT-{i:02d}" for i in range(1, 22)}:
        raise ValueError("asset IDs")


def check_dependencies(rows, assets):
    status = {a["id"]: a["verification"] for a in assets}
    for task in rows:
        if task["status"] != "DONE":
            continue
        required = {
            "P2.1": ("EXT-07",),
            "P2.4": ("EXT-11", "EXT-12"),
            "P2.5": ("EXT-13",),
        }
        for key in required.get(task["id"], ()):
            if status.get(key) != "VERIFIED":
                raise ValueError(f"{task['id']} missing upstream evidence for {key}")
        if task["id"] in {"P0.4", "P1.1"}:
            allowed = {"VERIFIED"} if task["id"] == "P1.1" else {"PINNED", "VERIFIED"}
            for key in ("EXT-01", "EXT-02", "EXT-03"):
                if status.get(key) not in allowed:
                    raise ValueError(
                        f"{task['id']} missing upstream evidence for {key}"
                    )


def check():
    with (ROOT / "docs/design/aivc-tasks.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ready = validate(rows, ROOT)
    expected = {
        f"P{i}.{j}" for i, n in enumerate((4, 6, 6, 5, 5, 4)) for j in range(1, n + 1)
    }
    if {r["id"] for r in rows} != expected:
        raise ValueError("expected the 30 baseline tasks")
    with (ROOT / "docs/audit/external-asset-disposition.tsv").open(
        encoding="utf-8"
    ) as f:
        assets = list(csv.DictReader(f, delimiter="\t"))
    validate_assets(assets)
    check_dependencies(rows, assets)
    print(
        f"{sum(r['status']=='DONE' for r in rows)}/{len(rows)} done, {len(assets)} assets, ready={ready}"
    )


if __name__ == "__main__":
    check()
