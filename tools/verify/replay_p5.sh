#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?deployment root}/p5"
export D="${D:-$HOME/aivc_data/system_cell_aivc/local-data}"
export PYTHONPATH="$PWD/wheel:$PWD/../work" OPENBLAS_NUM_THREADS=1
P=$(realpath ../env/bin)/python
ref=$PWD
sha256sum -c ../work/docs/audit/p5-pins.sha256
cmp network.json ../work/docs/audit/p5-network.json
for f in design_gain turnover_network paired_gap; do cmp wheel/cytoweave/$f.py ../work/src/cytoweave/$f.py; done
"$P" -m pytest -q ../work/tests/test_{design_gain,p5,paired_gap}.py
run=$(mktemp -d "$PWD/replay.XXXXXXXX")
echo "$run"
cd "$run"
ln -s "$ref/meta" .
"$P" -m tools.analysis.p5 freeze
cmp groups.csv "$ref/groups.csv"
"$P" - "$ref" <<'PY'
import json,sys
from pathlib import Path
a,b=[json.loads((d/'prediction.json').read_text()) for d in [Path.cwd(),Path(sys.argv[1])]]
for p in [a,b]:del p['timestamp']
if a!=b:raise ValueError("prediction drift")
PY
cp "$ref"/{prediction.json,lock.json,outcomes.json} .
ln -s "$ref"/GSM*tsv.gz .
"$P" -m tools.analysis.p5 score
cmp result.json "$ref/result.json"
"$P" -m tools.verify.p5_check
cmp network.json "$ref/network.json"
echo PASS
