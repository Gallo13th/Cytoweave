"""Frozen reconstruction of the Boehm PEtab v1 example, with no refitting."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from .boehm_ode import simulate, readouts
from .boehm_metrics import metrics

REVISION = "49900951a5594a757ad5e651684c7f0a59272881"
CHECKSUMS = {
    "conditions.tsv": "523a28f32498f4dc0e4301692559c4d2f571f21d8e454270d22e91e0725b50b6",
    "measurements.tsv": "2cbea2fd6d595bc753c602f1fb7edc404d840b243983c279042a9f2996a6ca59",
    "model.xml": "90fc7f262efd9a2878e8ae0321cfdd66339b18e9573f4aba1469b6268d572ea2",
    "observables.tsv": "5e9a4692ce33e00b2ffb55b32b824e3ba19518546854fe0b4ffebd3f896f2429",
    "parameters.tsv": "5fad6c55cc5433289dee6997ef0da1e0ce5cbcfa39c37558135773855061f291",
    "problem.yaml": "16fd70a09e7ee100637e9ab9e2efcf46a3420e2de9569ebaacec041fe1755158",
    "simulations.tsv": "dd5b4342ac6fe565800ddc2df4084293d3fc793e65b451aee5ebec932a85f197",
    "visualizations.tsv": "61afd231f8b30dca8670948748f867df12bf33cba35f56e886b0962b8bbb5cdf",
}


def verify_files(folder):
    for name, expected in CHECKSUMS.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected source file: {name}")


def read_table(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def indexed(rows, column):
    values = {}
    for row in rows:
        name = row["observableId"]
        key = (name, float(row["time"]))
        if row["simulationConditionId"] != "model1_data1" or key in values:
            raise ValueError(f"ambiguous observation {key}")
        if column == "measurement" and row["noiseParameters"] != "sd_" + name:
            raise ValueError("unexpected noise binding")
        values[key] = float(row[column])
    return values


def replay(folder):
    import petab.v1 as pt

    verify_files(folder)
    if pt.lint_problem(pt.Problem.from_yaml(str(folder / "problem.yaml"))):
        raise ValueError("PEtab lint failed")
    p = {
        r["parameterId"]: float(r["nominalValue"])
        for r in read_table(folder, "parameters.tsv")
    }
    obs = indexed(read_table(folder, "measurements.tsv"), "measurement")
    times = sorted({t for name, t in obs})
    y = readouts(simulate(p, times), p["specC17"])
    y2 = readouts(simulate(p, times, "BDF"), p["specC17"])
    ref = indexed(read_table(folder, "simulations.tsv"), "simulation")
    if (
        len(times) != 16
        or set(obs) != set(ref)
        or set(obs) != {(n, t) for n in y for t in times}
    ):
        raise ValueError("incomplete time course")
    scores = {}
    rows = []
    for name, preds in y.items():
        measured = [obs[name, t] for t in times]
        published = [ref[name, t] for t in times]
        stats = metrics(measured, preds, published, p["sd_" + name])
        stats["solver_max_abs"] = float(np.max(np.abs(preds - y2[name])))
        if stats["solver_max_abs"] > 1e-5:
            raise ValueError("integration disagreement")
        scores[name] = stats
        for t, m, v, r in zip(times, measured, preds, published, strict=True):
            rows.append(
                dict(
                    observable=name,
                    time=t,
                    measurement=m,
                    reconstructed=float(v),
                    published=r,
                )
            )
    return dict(revision=REVISION, scope="in_sample_replay", scores=scores, rows=rows)


def plot_report(report, path):
    import matplotlib.pyplot as plt
    import numpy as np

    rows = report["rows"]
    observables = list(dict.fromkeys(r["observable"] for r in rows))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    shared_handles = None

    for ax, obs in zip(axes, observables):
        sub = [r for r in rows if r["observable"] == obs]
        sub_sorted = sorted(sub, key=lambda r: r["time"])
        times = [r["time"] for r in sub_sorted]
        recon = [r["reconstructed"] for r in sub_sorted]
        mt = [r["time"] for r in sub]
        mv = [r["measurement"] for r in sub]

        h_scatter = ax.scatter(
            mt, mv, s=27, color="#c04516", zorder=4, alpha=0.8, label="Measurement"
        )
        (h_line,) = ax.plot(
            times, recon, lw=1.8, color="#026780", label="Reconstructed"
        )
        h_mean = ax.axhline(
            np.mean(mv), color="#817769", ls="--", lw=1.2, label="Full-sample mean"
        )

        ax.set_title(str(obs))
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Relative readout (%)")
        ax.grid(alpha=0.25)
        if shared_handles is None:
            shared_handles = [h_scatter, h_line, h_mean]

    fig.suptitle("STAT5 | In-sample replay")
    fig.legend(
        handles=shared_handles,
        labels=[h.get_label() for h in shared_handles],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = replay(args.folder)
    if args.plot:
        plot_report(result, args.plot)
    print(json.dumps(result, allow_nan=False, indent=2))
