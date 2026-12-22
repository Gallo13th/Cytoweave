"""Independent cross-environment audit. Exact archives; tolerance applies to replays only."""

from pathlib import Path
from .p3_legacy import original
import hashlib, tempfile, json, sys
import numpy as np


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def close(a, b, rtol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "nonfinite or shape",
    )
    diff = abs(a - b)
    cap = 100 * rtol * (0.01 + np.maximum(1, np.maximum(abs(a), abs(b))))
    require((diff <= cap).all(), "outside replay budget")
    return dict(
        changed=int((diff != 0).sum()),
        max_diff=float(diff.max(initial=0)),
        fraction_of_budget=float((diff / cap).max(initial=0)),
    )


def compare_table(a, b):
    rows = [v.decode().splitlines() for v in (a, b)]
    require(rows[0][0] == rows[1][0], "header")
    col = rows[0][0].split("\t").index("response_value")
    left, right = [], []
    for x, y in zip(rows[0][1:], rows[1][1:], strict=True):
        u, v = x.split("\t"), y.split("\t")
        if u[col] != v[col]:
            left.append(float(u.pop(col)))
            right.append(float(v.pop(col)))
        require(u == v, "J non-response field")
    return close(left, right, 1e-10)


def network(a, b):
    left, right = [], []
    for k, v in a["separability"]["ledger"].items():
        for name in ("max_abs_separation", "equivalence_class_separation"):
            if name in v and v[name] is not None:
                left.append(v.pop(name))
                right.append(b["separability"]["ledger"][k].pop(name))
    require(a == b, "K discrete content")
    return close(left, right, 1e-10)


def manifest(data):
    m = json.loads(data["manifest.json"])
    seen = set()
    for row in m["files"]:
        name = row["path"]
        digest = hashlib.sha256(data[name]).hexdigest()
        require(
            row["sha256"] == digest
            and len(data[name]) == row["bytes"]
            and name not in seen,
            name,
        )
        seen.add(name)
        if name in ("network.json", "observations.tsv"):
            row.pop("bytes")
            row.pop("sha256")
        if name == "network.json":
            require(m["bindings"].pop(name) == digest, name)
    require(seen == set(data) - {"manifest.json"}, "manifest membership")
    return m


def audit():
    from cytoweave import stage_i_benchmark as i, stage_j_model as j, stage_k_model as k

    result = {}
    src = original("stage_i_synthetic")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        i.write_fixture(d)
        # Both manifests independently validated, including all bound hashes.
        for path in (src, d):
            i.load_fixture(path)

        def meta(path):
            m = json.loads((path / "manifest.json").read_bytes())
            m.pop("generated_with")
            for row in m["datasets"].values():
                for key in ("sha256", "dataset_digest"):
                    row.pop(key)
            return m

        require(meta(src) == meta(d), "I metadata")
        for name in ("main.npz", "n0.npz", "n1.npz"):
            with (
                np.load(src / name, allow_pickle=False) as a,
                np.load(d / name, allow_pickle=False) as b,
            ):
                require(a.files == b.files, "members")
                for key in a.files:
                    x, y = a[key], b[key]
                    require(x.shape == y.shape and x.dtype == y.dtype, key)
                    if key == "value_intensity":
                        result[name] = close(x, y, 1e-9)
                    else:
                        require(x.tobytes() == y.tobytes(), key)
    for module, directory, field in [
        (j, "stage_j_synthetic", "observations.tsv"),
        (k, "stage_k_network", "network.json"),
    ]:
        files = {f.name: f.read_bytes() for f in original(directory).iterdir()}
        other = module.build_fixture_payload()
        require(
            set(files) == set(other) and manifest(files) == manifest(other), "manifest"
        )
        for f, data in files.items():
            if f == field:
                result[f] = (
                    compare_table(data, other[f])
                    if module is j
                    else network(json.loads(data), json.loads(other[f]))
                )
            elif f != "manifest.json":
                require(data == other[f], f)
    return result


def decisions(root):
    report = {}
    for stage in ["i", "j", "k", "k45"]:
        x, y = [
            json.loads((root / f"{env}-{stage}.json").read_bytes())["result"]
            for env in ("env", "replay")
        ]
        if stage in ("i", "j"):
            require(x[0] == x[1] and y[0] == y[1], stage)
        if stage == "i":
            require(
                {k: v[:2] for k, v in x[0].items()}
                == {
                    "main": ["DISCOVERED", "M1"],
                    "n0": ["NOT_TESTABLE", None],
                    "n1": ["NOT_TESTABLE", None],
                },
                stage,
            )
        if stage == "j":
            require(
                x[0][:2] == ["SUPPORTED_WITHIN_REGISTERED_CANDIDATES", "J-M1"], stage
            )
        report[stage] = dict(equal=x == y)
        if stage == "k":
            require(
                {k: v[:2] for k, v in x.items()}
                == {
                    "BK-RECOVERABLE": ["RECOVERED", "K-M7.TERM"],
                    "BK-NO-FEEDBACK": ["ABSTAIN", "K-M0"],
                    "BK-REVERSE-DIRECTION": ["WRONG_DIRECTION", "K-M5"],
                    "BK-WRONG-SIGN": ["WRONG_SIGN", "K-M0"],
                    "BK-EQUIVALENT-UNOBSERVED": ["ABSTAIN", "K-M0"],
                    "BK-EQUIVALENT-GAUGE": ["RECOVERED", "K-M7.TERM"],
                },
                stage,
            )
            require(x.keys() == y.keys() and len(x) == 6, stage)
            require(
                all(x[key][:3] == y[key][:3] for key in x), "short-run decision or rank"
            )
            report[stage]["unstable_checks"] = {
                key: [
                    test
                    for test in sorted(x[key][3].keys() | y[key][3].keys())
                    if x[key][3].get(test) != y[key][3].get(test)
                ]
                for key in x
                if x[key] != y[key]
            }
            report[stage]["usable_as_certificate"] = False
            short = x
            continue
        if stage == "k45":
            require(
                x.keys() == short.keys()
                and all(x[key][:2] == short[key][:2] for key in x),
                "budget changed verdict",
            )
        require(x == y, stage)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            dict(arrays=audit(), decisions=decisions(Path(sys.argv[1]))),
            allow_nan=False,
        )
    )
