#!/usr/bin/env bash
# Provisioned P0/P1 environments and installed P3 wheel required.
set -euo pipefail
umask 077
cd "${1:?deployment root}/p3"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$(realpath ../work)" BIOMD10_XML="$(realpath ../exchange/biomodels/mapk.xml)"
out=$(mktemp -d "$PWD/replay.XXXXXXXX")
echo "$out"
sha256sum -c protocol.sha
for module in mechanism_{candidate,comparison,risk,screen} channel_edit; do
  cmp "../work/src/cytoweave/$module.py" runtime/lib/python*/site-packages/cytoweave/"$module.py"
done
runtime/bin/python -m pytest --import-mode=importlib -q ../work/tests/test_{channel_edit,mechanism_screen,mechanism_risk,p3,exchange_mapk}.py
runtime/bin/python -m tools.verify.p3_hidden "$BIOMD10_XML" >"$out/hidden.json"
export PYTHONPATH="$(realpath ../work/src):$PYTHONPATH"
pids=()
for e in env replay; do
  for s in i j k k45; do
    "../$e/bin/python" -m tools.verify.p3_legacy "$s" >"$out/$e-$s.json" 2>"$out/$e-$s.log" &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
for e in env replay; do
  "../$e/bin/python" -m tools.verify.p3_rebuild "$out" >"$out/$e-arrays.json"
done
echo PASS
