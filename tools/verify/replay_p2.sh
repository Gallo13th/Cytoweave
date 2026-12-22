#!/usr/bin/env bash
# Provisioned research host only. Work in a fresh log directory.
set -euo pipefail
umask 077
cd "${1:?provide the remote deployment root}/p2"
here=$PWD
repo=$(realpath ../work)
out=$(mktemp -d "$here/replay.XXXXXXXX")
echo "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LEAN_NUM_THREADS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export PYTHONPATH="$repo" GIT_CONFIG_GLOBAL=/dev/null JULIA_DEPOT_PATH="$here/depot"
export PATH="$here/py/bin:$here/julia-1.11.7/bin:$here/../p1/lean-4.34.0-linux/bin:$PATH"
sha256sum -c protocol.sha
for f in Manifest.toml Project.toml; do cmp "$f" "$repo/tools/verify/p2_env/$f"; done
python -m pip check
python - <<'PY'
import sys
from pathlib import Path
import cytoweave.symbolic as s
import cytoweave.transfer_inference as t
from importlib.metadata import version
for m in (s,t):
    f=Path(m.__file__)
    assert f.is_relative_to(sys.prefix) and f.read_bytes()==(Path("../work/src/cytoweave")/f.name).read_bytes()
for line in Path("../work/tools/verify/p2_env/requirements.txt").read_text().splitlines():
    name,v=line.split("==")
    assert version(name)==v, name
PY
(
    cd ../upstream/crnt-lean-738*
    lake env lean "$repo/tools/verify/lean/Gauge.lean" >"$out/gauge.log"
    python - "$out/gauge.log" <<'PY'
import sys
from pathlib import Path
names="gauge_symmetry factor_unique anchor_gains counterexample_gains_2_1".split()
lines=Path(sys.argv[1]).read_text().splitlines()
assert [s for s in lines if "depends on axioms" in s]==[f"'{n}' depends on axioms: [propext, Classical.choice, Quot.sound]" for n in names]
PY
)
python -m pytest --import-mode=importlib -q "$repo"/tests/test_{symbolic,transfer_inference,estimability,boehm_ode}.py | tee "$out/tests.log"
python -m tools.verify.p2_symbolic >"$out/export.jl"
julia --project=. "$repo/tools/verify/identify.jl" >"$out/identify.log" 2>&1
julia --project=. "$out/export.jl" >"$out/export.log" 2>&1
python -m tools.verify.p2_boundary ../exchange/petab-benchmark-problems-49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1 >"$out/boundary.json"
python -m tools.verify.p2_inference "$out/inference.json"
echo PASS
