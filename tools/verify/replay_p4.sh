#!/usr/bin/env bash
# Recompute in a new directory, keep original scores and downloads immutable.
set -euo pipefail
umask 077
cd "${1:?deployment root}/p4"
export D="${D:-$HOME/aivc_data/system_cell_aivc/local-data}"
export PYTHONPATH="$PWD/wheel:$PWD/../work" OPENBLAS_NUM_THREADS=1
P=$(realpath ../env/bin)/python
ref=$PWD
sha256sum -c ../work/docs/audit/p4-pins.sha256
cmp wheel/cytoweave/p4_score.py ../work/src/cytoweave/p4_score.py
"$P" -m pytest -q ../work/tests/test_p4*.py
run=$(mktemp -d "$PWD/replay.XXXXXXXX")
echo "$run"
cd "$run"
ln -s "$ref/raw" raw
cp "$ref/raw.json" .
"$P" -m tools.analysis.p4 freeze
for f in p120.csv p180.csv arms.csv fits.json; do cmp "$ref/$f" "$f"; done
"$P" -m tools.analysis.p4 score
"$P" -m tools.analysis.p4_report
"$P" -m tools.verify.p4_check
"$P" - "$ref" <<'PY'
import sys
from pathlib import Path
import pandas as pd
import json
for name in ['scores.csv','retro.csv','summary.csv']:
    pd.testing.assert_frame_equal(pd.read_csv(name),pd.read_csv(Path(sys.argv[1])/name),rtol=1e-10,atol=1e-12)
if json.load(open('audit.json'))['cases']!=json.load(open(Path(sys.argv[1])/'audit.json'))['cases']:
    raise ValueError('mechanism decision drift')
print("replay passed")
PY
