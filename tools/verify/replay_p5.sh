#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?deployment root}/p5"
export D="${D:-$HOME/aivc_data/system_cell_aivc/local-data}"
export PYTHONPATH="$PWD/wheel:$PWD/../work" OPENBLAS_NUM_THREADS=1
P=$(realpath ../env/bin)/python
ref=$PWD
work=$(realpath ../work)
echo "1cc3a25c26972106373d93188e0052b45be5c82e860f51aebe7f158d20a0350b  $work/docs/audit/p5-protocol.md" | sha256sum -c -
sha256sum -c ../work/docs/audit/p5-pins.sha256
cmp network.json ../work/docs/audit/p5-network.json
for f in design_gain turnover_network paired_gap; do cmp wheel/cytoweave/$f.py ../work/src/cytoweave/$f.py; done
"$P" -m pytest -q ../work/tests/test_{design_gain,p5,paired_gap}.py
run=$(mktemp -d "$PWD/replay.XXXXXXXX")
echo "$run"
cd "$run"
# Replay the original registration without overwriting the corrected publication.
mkdir -p tools/analysis docs/audit
cp "$work"/tools/analysis/{p4,p5}.py tools/analysis/
ln -s "$work/src" src
ln -s "$work/docs/audit/p5-prediction.json" docs/audit/
if [[ -f "$ref/protocol.c8e0340" ]]; then
  cp "$ref/protocol.c8e0340" docs/audit/p5-protocol.md
else
  git -C "$work" show c8e0340fc6eba43e3ca9274c105e94114c3390fd:docs/audit/p5-protocol.md >docs/audit/p5-protocol.md
fi
echo '8b57c234e0697dacb42f9d8a0de3a8ad8221878c94700ec352a622892d166e39  docs/audit/p5-protocol.md' | sha256sum -c -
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
cp "$ref"/{prediction.json,outcomes.json} .
# Relocate only the work tree paths. Keep every original content digest.
"$P" - "$ref" "$work" <<'PY'
import json, sys
from pathlib import Path
ref, work = map(Path, sys.argv[1:])
original = json.loads((ref / "lock.json").read_text())
lock = {str(Path.cwd() / Path(k).relative_to(work)) if Path(k).is_relative_to(work) else k: v
        for k, v in original.items()}
Path("lock.json").write_text(json.dumps(lock, indent=2))
PY
ln -s "$ref"/GSM*tsv.gz .
"$P" -m tools.analysis.p5 score
cmp result.json "$ref/result.json"
"$P" -m tools.verify.p5_check
cmp network.json "$ref/network.json"
echo PASS
