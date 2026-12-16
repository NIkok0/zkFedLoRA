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
python "$q/rank_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/rank_prove.sh" "$d"
bash "$q/verify_rank.sh" "$d/public" "$(sha256sum "$d/public/pins" |cut -d' ' -f1)" |tee "$d/verify.log"
python "$q/rank_summary.py" "$d" |tee "$d/summary.json"
