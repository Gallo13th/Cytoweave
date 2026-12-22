"""Finite fixture probe for the CRNT protocol; it is not a proof."""

import copy
import json

CASES = (
    (
        "reversible",
        {
            "numSpecies": 2,
            "reactions": [
                {"source": [1, 0], "target": [0, 1]},
                {"source": [0, 1], "target": [1, 0]},
            ],
        },
        {
            "numComplexes": 2,
            "numLinkageClasses": 1,
            "stoichRank": 1,
            "deficiency": 0,
            "weaklyReversible": True,
        },
    ),
    (
        "irreversible",
        {"numSpecies": 2, "reactions": [{"source": [1, 0], "target": [0, 1]}]},
        {
            "numComplexes": 2,
            "numLinkageClasses": 1,
            "stoichRank": 1,
            "deficiency": 0,
            "weaklyReversible": False,
        },
    ),
    (
        "parallel_net",
        {
            "numSpecies": 2,
            "reactions": [
                {"source": [1, 0], "target": [0, 1]},
                {"source": [2, 0], "target": [1, 1]},
            ],
        },
        {
            "numComplexes": 4,
            "numLinkageClasses": 2,
            "stoichRank": 1,
            "deficiency": 1,
            "weaklyReversible": False,
        },
    ),
)


def validate_network(net):
    if type(net) is not dict or set(net) != {"numSpecies", "reactions"}:
        raise ValueError("network keys")
    n = net["numSpecies"]
    if type(n) is not int or n <= 0:
        raise ValueError("numSpecies")
    rs = net["reactions"]
    if type(rs) is not list:
        raise ValueError("reactions")
    for r in rs:
        if type(r) is not dict or set(r) != {"source", "target"}:
            raise ValueError("reaction keys")
        for key in ("source", "target"):
            v = r[key]
            if type(v) is not list or len(v) != n:
                raise ValueError("vector length")
            if any(type(x) is not int or x < 0 for x in v):
                raise ValueError("coefficient")


def probe(run, contract=14):
    if type(contract) is not int or contract != 14:
        raise ValueError("unreviewed Gym contract")
    cases = []
    for name, original, exp in CASES:
        net = copy.deepcopy(original)
        validate_network(net)
        try:
            got = run(net)
        except Exception as e:
            cases.append(
                {
                    "case": name,
                    "status": "run_failed",
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            continue
        if type(got) is not dict:
            cases.append(
                {"case": name, "status": "wrong_result", "error": "not a dict"}
            )
            continue
        try:
            json.dumps(got, allow_nan=False)
        except (TypeError, ValueError):
            cases.append({"case": name, "status": "wrong_result", "error": "not JSON"})
            continue
        version = got.get("version")
        if type(version) is not int or version not in (contract, 19):
            cases.append(
                {"case": name, "status": "protocol_mismatch", "version": version}
            )
            continue
        bad = []
        for key, want in (
            exp | {"numSpecies": 2, "numReactions": len(original["reactions"])}
        ).items():
            if key not in got:
                bad.append(f"{key}:missing")
            elif type(got[key]) is not type(want) or got[key] != want:
                bad.append(f"{key}:wrong")
        item = {"case": name, "status": "wrong_result" if bad else "ok"}
        if version != contract:
            # Diagnostic only. The Gym registry does not authorize v19.
            item.update(
                status="protocol_mismatch", version=version, fields_match=not bad
            )
        if bad:
            item["error"] = ",".join(bad)
        cases.append(item)
    return {
        "probe": "crnt",
        "proof": False,
        "ok": all(x["status"] == "ok" for x in cases),
        "cases": cases,
    }


def main():
    import argparse
    from pathlib import Path
    from crnt_gym.backend.analyze import AnalyzeRunner
    from crnt_gym.properties import CONTRACT_VERSION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    args.project = args.project.resolve()
    binary = args.project / ".lake/build/bin/analyze"
    if not binary.is_file():
        parser.error("build the analyze executable first")
    report = probe(AnalyzeRunner(args.project, bin_path=binary).run, CONTRACT_VERSION)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
