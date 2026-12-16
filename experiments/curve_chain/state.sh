#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
q="$PWD/experiments/curve_chain"
python "$q/state_replay.py" "$root" "$d" | tee "$d/replay.log"
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/run" .)
cd "$d"
STATE210=inner ./run -test.run '^TestStateInner210$' -test.v -test.timeout=60m |tee inner.log
grep -q '^--- PASS: TestStateInner210 ' inner.log
bash "$q/state_outer.sh" "$d"
