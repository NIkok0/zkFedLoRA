#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$(realpath "${1:?directory containing tiny-stories-1m}")
work=$(realpath -m "${2:?new private work directory}")
mkdir "$work"
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PYTHONPATH"
d=experiments/hierarchical_loop
pids=()
for i in 0 1 2; do
 python "$d/train.py" "$root" "$work" "$i" > "$work/$i.log" 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
python "$d/analyze.py" "$work"
