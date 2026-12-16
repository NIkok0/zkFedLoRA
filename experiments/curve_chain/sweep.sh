#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cal=$(realpath "$3")
mkdir "$d/cal"
cp "$cal"/span{1,2,3,4,7}.log "$d/cal/"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
q="$PWD/experiments/curve_chain"
PYTHONPATH="$q:$PYTHONPATH" python -c 'import state_replay,sys;from pathlib import Path;state_replay.replay(Path(sys.argv[1]),Path(sys.argv[2]),8,27603)' "$root" "$d" |tee "$d/replay.log"
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/run" .)
cd "$d"
WINDOW2101=1 STATE210=inner ./run -test.run '^TestStateInner210$' -test.v -test.timeout=60m |tee inner.log
grep -q '^--- PASS: TestStateInner210 ' inner.log
mkdir public
for n in 3 1 5 2 6 4 7; do
    SWEEP2103=1 SPAN=$n GOMEMLIMIT=6200MiB ./run -test.run '^TestWindow2101$' -test.v -test.timeout=90m |tee "span$n.log"
    grep -q '^--- PASS: TestWindow2101 ' "span$n.log"
done
(cd public && sha256sum key{1..7}.vk s7_o0_r0.bin >pins)
sha256sum public/pins
bash "$q/verify_sweep.sh" public "$(sha256sum public/pins | cut -d' ' -f1)" |tee verify.log
bash "$q/probe_rank.sh" "$d"
python "$q/sweep_summary.py" . |tee summary.json
