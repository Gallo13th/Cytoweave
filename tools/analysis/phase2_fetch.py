"""Acquire the public supplements and Arc H1 matrices; verify before publishing."""

import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import google_crc32c
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "local-data/phase2/raw"
BASE = "https://storage.googleapis.com/arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/"
MATRICES = {
    "Test": ("test", "1765905295402700", 11950739168, "JMP5RQ=="),
    "Training": ("train", "1765904883947296", 15482497461, "/Z0row=="),
    "Validation": ("validation", "1765905029341737", 6928967541, "EendZg=="),
}
CHUNK = 8 << 20


def matrix(tag, workers):
    folder, generation, size, expected = MATRICES[tag]
    path = RAW / f"adata_{tag}.h5ad"
    partial = path.with_suffix(".partial")
    flags = path.with_suffix(".progress")
    if not path.exists():
        done = (
            set(flags.read_text().split())
            if partial.exists() and flags.exists()
            else set()
        )
        fd = os.open(partial, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, size)

            def fetch(i):
                if str(i) in done:
                    return
                j = min(i + CHUNK, size) - 1
                for attempt in range(5):
                    try:
                        r = requests.get(
                            BASE + folder + "/" + path.name,
                            headers={"Range": f"bytes={i}-{j}"},
                            timeout=120,
                        )
                        r.raise_for_status()
                        if (
                            r.status_code != 206
                            or r.headers.get("content-range") != f"bytes {i}-{j}/{size}"
                            or r.headers.get("x-goog-generation") != generation
                            or len(r.content) != j - i + 1
                        ):
                            raise ValueError("unexpected version or range")
                        if os.pwrite(fd, r.content, i) != j - i + 1:
                            raise IOError("short write")
                        with flags.open("a") as f:
                            f.write(str(i) + "\n")
                        return
                    except requests.RequestException:
                        if attempt == 4:
                            raise
                        time.sleep(attempt + 1)

            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(fetch, range(0, size, CHUNK)))
        finally:
            os.close(fd)
    check = google_crc32c.Checksum()
    actual = path if path.exists() else partial
    with actual.open("rb") as f:
        for data in iter(lambda: f.read(CHUNK), b""):
            check.update(data)
    if (
        actual.stat().st_size != size
        or base64.b64encode(check.digest()).decode() != expected
    ):
        raise ValueError("matrix integrity failed")
    if actual != path:
        partial.rename(path)
    print(path, expected, flush=True)


def small(url, dest, expected):
    target = dest if dest.exists() else dest.with_suffix(dest.suffix + ".partial")
    if target != dest:
        with requests.get(url, timeout=200, stream=True) as r:
            r.raise_for_status()
            with target.open("wb") as f:
                for chunk in r.iter_content(CHUNK):
                    f.write(chunk)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(url)
    if target != dest:
        target.replace(dest)


def run(workers):
    (RAW / "time").mkdir(exist_ok=True, parents=True)
    with (ROOT / "docs/math/phase2-sources.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            remote = row["url"]
            if not remote.startswith(
                (
                    "https://ftp.ncbi.nlm.nih.gov/geo/",
                    "https://storage.googleapis.com/arc-institute-virtual-cell-atlas/",
                )
            ):
                raise ValueError(remote)
            dest = (
                RAW
                / ("time" if row["gsm"].startswith("GSM") else "")
                / Path(remote).name
            )
            small(remote, dest, row["sha256"])
    small(
        "https://api.figshare.com/v2/file/download/44477939",
        RAW / "norman.zip",
        "11c65bdd626129185b6e940aca83c26af584c709d5089bbbb6faa92cc7d6ae9b",
    )
    for tag in ["Validation", "Training"]:
        matrix(tag, workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    if args.test_only:
        RAW.mkdir(exist_ok=True, parents=True)
        small(
            BASE + "test/pert_counts_Test.csv",
            RAW / "pert_counts_Test.csv",
            "c4f0ba439d7c3121562ca1f79fa3854d8f96fc7c3de24dca23eb9e7c41c8923a",
        )
        matrix("Test", args.workers)
    else:
        run(args.workers)
