#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
python - "$root" "$d" <<'PY'
import sys
from pathlib import Path
import train
train.MODES = ("mid5",)
train.train(Path(sys.argv[1]), Path(sys.argv[2]) / "raw", 0)
PY
python experiments/curve_chain/prepare.py "$d" --scale
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/run" .)
q="$PWD/experiments/curve_chain"
cd "$d"
LINK295=inner ./run -test.run '^TestInner295$' -test.timeout=60m -test.v | tee inner.log
grep -q '^--- PASS: TestInner295 ' inner.log
LINK295=outer ./run -test.run '^TestTree295$' -test.timeout=60m -test.v | tee outer.log
grep -q '^--- PASS: TestTree295 ' outer.log
bash "$q/tree_compare.sh" "$d"
