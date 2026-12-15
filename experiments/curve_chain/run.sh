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
python experiments/curve_chain/prepare.py "$d"
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/verify" .)
q="$PWD/experiments/curve_chain"
cd "$d"
run_stage() {
    CHAIN292="$1" ./verify -test.run "^Test${2}292$" -test.timeout=60m -test.v | tee "$1.log"
    grep -q "^--- PASS: Test${2}292 " "$1.log"
}
run_stage inner Inner
run_stage outer Outer
run_stage bench Verify
python "$q/summary.py" | tee summary.txt
mkdir public
cp auth.json outer.vk outer.proof public/
(cd public && sha256sum auth.json outer.vk > pins)
sha256sum public/pins
bash "$q/verify.sh" public "$(sha256sum public/pins | cut -d' ' -f1)"
