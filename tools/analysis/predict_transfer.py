"""Inspect fixed-catalog, out-of-training predictions as a tidy gene table."""

import argparse
from pathlib import Path
import csv
import sys

from cytoweave.catalog import predict_catalog

OUT = Path(__file__).resolve().parents[2] / "local-data/transfer"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", choices=["hepg2", "jurkat", "k562", "rpe1"])
    p.add_argument("operations", nargs="+")
    p.add_argument(
        "--selected",
        action="store_true",
        help="use exploratory training-LOO block selection",
    )
    args = p.parse_args()
    suffix = "_selected" if args.selected else ""
    r = predict_catalog(
        OUT / (args.context + suffix + "_model.npz"),
        args.operations,
        context=args.context,
        components=True,
    )
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "context",
            "op",
            "gene",
            "prediction",
            "intercept",
            *r["contributions"],
            "nonzero_blocks",
        ]
    )
    for i, op in enumerate(args.operations):
        active = ",".join(k for k, v in r["available"].items() if v[i])
        for j, g in enumerate(r["genes"]):
            writer.writerow(
                [
                    args.context,
                    op,
                    g,
                    r["response"][i, j],
                    r["intercept"][j],
                    *(v[i, j] for v in r["contributions"].values()),
                    active,
                ]
            )


if __name__ == "__main__":
    main()
