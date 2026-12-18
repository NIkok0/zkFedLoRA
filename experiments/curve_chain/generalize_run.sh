#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
mkdir "$d/seeds"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 GOMEMLIMIT=6200MiB PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
q="$PWD/experiments/curve_chain"
export RANGE21013=1 OPEN21012=1
bash "$q/generalize_core.sh" |tee "$d/core.log"
python "$q/range_replay.py" "$root" "$d" |tee "$d/replay.log"
python "$q/generalize_replay.py" "$root" "$d/seeds" |tee "$d/seeds/replay.log"
bash "$q/hetero_build.sh" "$d/new"
python "$q/msm_build.py" "$d/hash"
cd "$d"
./new -test.run '^TestPair21012$' -test.v -test.timeout=60m |tee pair.log
bash "$q/generalize_span.sh" "$d/hash" "$d" |tee span.log
FANOUT21019=1 ./new -test.run '^TestFanout21019$' -test.v |tee fan.log
bash "$q/generalize_boundary.sh" "$d"
python "$q/generalize_summary.py" "$d" |tee summary.json
