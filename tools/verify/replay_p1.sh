#!/usr/bin/env bash
# Run on the provisioned Linux host. Never install into the system environment.
set -euo pipefail
umask 077
root=$(cd "${1:?supply the remote deployment root}" && pwd)
cd "$root/work"
out=$(mktemp -d "$root/proof/p1-replay.XXXXXXXX")
echo "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LEAN_NUM_THREADS=2 GIT_CONFIG_GLOBAL=/dev/null
export BIOMD10_XML="$root/exchange/biomodels/mapk.xml"
export BOEHM_PETAB_V1="$root/exchange/petab-benchmark-problems-49900951a5594a757ad5e651684c7f0a59272881/problems/Boehm_JProteomeRes2014/v1"
export CYTOWEAVE_STAGE_L_REACTOME_DIR="$root/p1/reactome98"
export CRNT_LEAN_PATH="$root/upstream/crnt-lean-7386777488a41efd92e6abc2bccf889fb611660e"
export GRN_LEAN_PATH="$root/grn/replay"
export CYTOWEAVE_REPL="$root/upstream/crnt-gym-6ced89ff32a58661df96f47f1a9e5ee3e0373d25/.repl/.lake/build/bin/repl"
test -f "$BIOMD10_XML" && test -d "$BOEHM_PETAB_V1"
test -x "$CYTOWEAVE_REPL"
test -d "$CYTOWEAVE_STAGE_L_REACTOME_DIR"
runtime="$root/p1/runtime/bin/python"
export PATH="$root/p1/lean-4.34.0-linux/bin:$PATH"
"$runtime" -I -c 'import cytoweave.crn_evidence as e,sys;assert e.__file__.startswith(sys.prefix+"/");print(e.__file__)'
run_tests() {
    local log=$1
    shift
    "$@" | tee "$out/$log"
    if grep -Eq '[0-9]+ (skipped|xfailed|deselected)' "$out/$log"; then return 1; fi
}
run_tests wheel.log "$runtime" -I -m pytest --import-mode=importlib -q -ra tests/test_crn_*.py tests/test_crnt_witness.py tests/test_signed_graph.py tests/test_hill_sign.py tests/test_exchange_*.py tests/test_boehm_*.py tests/test_claims.py
"$runtime" -I tools/verify/mapk_replay.py "$BIOMD10_XML" >"$out/mapk.json"
(
    cd "$CRNT_LEAN_PATH"
    lake env lean "$root/work/tools/verify/lean/StructuralWitness.lean"
    cd "$root/upstream/crnt-gym-6ced89ff32a58661df96f47f1a9e5ee3e0373d25"
    run_tests gym.log "$root/p1/deployed/bin/python" -I -m pytest -q -ra
)
(
    export PATH="$root/grn/lean-4.31.0-linux/bin:$PATH"
    run_tests grn.log "$runtime" -I -m pytest --import-mode=importlib -q -ra tests/test_grn_certificate.py
    cd "$GRN_LEAN_PATH"
    "$root/env/bin/python" conformance/check.py | tee "$out/conformance.log"
)
(
    export LD_PRELOAD="$root/p1/sqlite/libsqlite3.so" PYTHONPATH=src:.
    "$root/env/bin/python" -c 'import sqlite3; assert sqlite3.sqlite_version=="3.46.0"'
    run_tests catalog.log "$root/env/bin/python" -m pytest -q -ra tests/test_stage_l*.py
)
echo "PASS"
