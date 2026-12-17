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
export OPEN21012=1
mkdir "$d/trial"
python "$q/open_replay.py" "$root" "$d/trial" |tee "$d/trial/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d/trial"
../run -test.run '^TestPair21012$' -test.v -test.timeout=60m |tee pair.log
VARIABLE21011=1 ../run -test.run '^TestRoute21011$' -test.v |tee route.log
../run -test.run '^TestShape21012$' -test.v -test.timeout=10m |tee shape.log
python "$q/open_profile.py" "$d/profile"
../profile -test.run '^TestShape21012$' -test.v |tee profile.log
bash "$q/open_outer.sh" "$d"
python "$q/open_summary.py" . |tee summary.json
