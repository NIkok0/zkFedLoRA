#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 GOMEMLIMIT=6200MiB PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
q="$PWD/experiments/curve_chain"
export RANGE21013=1 OPEN21012=1
python "$q/range_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d"
./run -test.run '^TestPair21012$' -test.v -test.timeout=60m |tee pair.log
python "$q/recursion_profile.py" "$d"
bash "$q/recursion_sweep.sh" "$d"
bash "$q/recursion_reuse.sh" "$d"
python "$q/recursion_summary.py" "$d" |tee summary.json
