# tools/verify/exchange_petab.py
from __future__ import annotations

import csv
from pathlib import Path

PROBLEM_YAML = """format_version: 1
parameter_file: parameters.tsv
problems:
  - observable_files: [observables.tsv]
    condition_files: [conditions.tsv]
    measurement_files: [measurements.tsv]
    sbml_files: [model.xml]
"""


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        header = list(r.fieldnames or [])
        rows = list(r)
        _need(
            len(set(header)) == len(header)
            and all(None not in row and None not in row.values() for row in rows),
            "malformed table",
        )
        return header, rows


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def write_tables(folder: str | Path) -> None:
    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    (p / "problem.yaml").write_text(PROBLEM_YAML, encoding="utf-8")
    _write_tsv(p / "conditions.tsv", ["conditionId"], [["c0"]])
    _write_tsv(
        p / "observables.tsv",
        [
            "observableId",
            "observableName",
            "observableFormula",
            "noiseFormula",
            "noiseDistribution",
            "observableTransformation",
        ],
        [["obsB", "obsB", "B", "0.1", "normal", "lin"]],
    )
    _write_tsv(
        p / "measurements.tsv",
        ["observableId", "simulationConditionId", "measurement", "time"],
        [
            ["obsB", "c0", "0", "0"],
            ["obsB", "c0", "0.42", "1"],
            ["obsB", "c0", "0.46", "1"],
            ["obsB", "c0", "1.27", "4"],
        ],
    )
    _write_tsv(
        p / "parameters.tsv",
        [
            "parameterId",
            "parameterName",
            "parameterScale",
            "lowerBound",
            "upperBound",
            "estimate",
            "nominalValue",
        ],
        [["k", "k", "lin", "0.01", "2", "1", "0.25"]],
    )


def check_tables(folder: str | Path):
    p = Path(folder)
    import yaml

    manifest = yaml.safe_load((p / "problem.yaml").read_text(encoding="utf-8"))
    _need(
        manifest == yaml.safe_load(PROBLEM_YAML)
        and type(manifest["format_version"]) is int,
        "unreviewed PEtab manifest",
    )
    ch, cond = _read_tsv(p / "conditions.tsv")
    _need(
        set(ch) <= {"conditionId", "conditionName"}, "condition overrides not allowed"
    )
    _need(
        len(cond) == 1 and cond[0].get("conditionId") == "c0",
        "only condition c0 allowed",
    )

    oh, obs = _read_tsv(p / "observables.tsv")
    _need(
        set(oh)
        <= {
            "observableId",
            "observableName",
            "observableFormula",
            "noiseFormula",
            "noiseDistribution",
            "observableTransformation",
        },
        "bad observable columns/overrides",
    )
    _need(len(obs) == 1, "only obsB allowed")
    need = {
        "observableId": "obsB",
        "observableFormula": "B",
        "noiseFormula": "0.1",
        "noiseDistribution": "normal",
        "observableTransformation": "lin",
    }
    _need(all(obs[0].get(k) == v for k, v in need.items()), "observable/noise mismatch")

    ph, par = _read_tsv(p / "parameters.tsv")
    _need(
        set(ph)
        <= {
            "parameterId",
            "parameterName",
            "parameterScale",
            "lowerBound",
            "upperBound",
            "estimate",
            "nominalValue",
        },
        "bad parameter columns/overrides",
    )
    _need(len(par) == 1, "only shared parameter k allowed")
    need = {
        "parameterId": "k",
        "parameterScale": "lin",
        "lowerBound": "0.01",
        "upperBound": "2",
        "estimate": "1",
        "nominalValue": "0.25",
    }
    _need(all(par[0].get(k) == v for k, v in need.items()), "parameter k mismatch")

    mh, meas = _read_tsv(p / "measurements.tsv")
    _need(
        set(mh) == {"observableId", "simulationConditionId", "measurement", "time"},
        "measurement columns/overrides not allowed",
    )
    pairs: list[tuple[float, float]] = []
    for r in meas:
        _need(
            r["observableId"] == "obsB" and r["simulationConditionId"] == "c0",
            "bad measurement condition/observable",
        )
        pairs.append((float(r["time"]), float(r["measurement"])))

    _need(len(pairs) == 4, "expected 4 measurements")
    _need(sum(t == 1 for t, _ in pairs) == 2, "duplicate t=1 rows required")
    _need(all(t != 2 for t, _ in pairs), "t=2 must be absent")
    _need(
        sorted(pairs) == [(0.0, 0.0), (1.0, 0.42), (1.0, 0.46), (4.0, 1.27)],
        "measurement values mismatch",
    )
    from petab.v1 import Problem, lint_problem

    problem = Problem.from_yaml(str(p / "problem.yaml"))
    _need(not lint_problem(problem), "PEtab lint failed")
    loaded = sorted(
        zip(
            problem.measurement_df["time"],
            problem.measurement_df["measurement"],
            strict=True,
        )
    )
    _need(loaded == sorted(pairs), "measurement parsing changed rows")
    return loaded


def roundtrip(folder, output):
    """Exercise the upstream serializer, then recheck the complete fixed fixture."""
    from petab.v1 import Problem
    from tools.verify.exchange_sbml import check_model

    original = check_model(folder / "model.xml"), check_tables(folder)
    output.mkdir()
    Problem.from_yaml(str(folder / "problem.yaml")).to_files_generic(str(output))
    restored = check_model(output / "model.xml"), check_tables(output)
    _need(original == restored, "round-trip changed initial values or observations")
    return restored
