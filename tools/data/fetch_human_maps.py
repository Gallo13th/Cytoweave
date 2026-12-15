"""Explicit academic-only acquisition, local cache outside the wheel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
from threading import Lock
import time
from xml.etree import ElementTree as ET

gate = Lock()


def fetch(directory, endpoint):
    dest = directory/endpoint.replace("/", "_")
    if dest.exists():
        return
    with gate:
        proc = subprocess.Popen(["curl", "-fsS", "--compressed", "--max-time", "600",
                                 "https://rest.kegg.jp/"+endpoint], stdout=subprocess.PIPE)
        time.sleep(.52)
    data, _ = proc.communicate()
    if proc.returncode or not data:
        raise RuntimeError(endpoint)
    if endpoint.endswith("/kgml"):
        if ET.fromstring(data).get("name") != "path:"+endpoint.split("/")[1]:
            raise ValueError(endpoint)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--academic-use", action="store_true", required=True)
    root = Path(__file__).resolve().parents[2]/"local-data/knowledge/kegg"
    cli.parse_args()
    root.mkdir(parents=True, exist_ok=True)
    for source in ("info/pathway", "list/pathway/hsa", "link/pathway/hsa"):
        fetch(root, source)
    ids = [row.split("\t")[0] for row in (root/"list_pathway_hsa").read_text().splitlines()]
    if not ids or not all(re.fullmatch("hsa[0-9]{5}", i) for i in ids):
        raise ValueError("unexpected pathway list")
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {i:pool.submit(fetch, root, "get/"+i+"/kgml") for i in ids}
        failed = [i for i, job in jobs.items() if job.exception()]
    if failed:
        raise SystemExit(f"KGML unavailable: {failed}")
