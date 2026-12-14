#!/usr/bin/env bash
# Fresh private directory containing panels.sh outputs and build.sh keys/helpers.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
d=$(realpath "$1")
p=experiments/hierarchical_proofs
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PYTHONPATH"
export GOMAXPROCS=8
for seed in 27601 27602 27603; do
    for panel in original confirmation; do
        dir="$d/$panel-$seed"
        for f in helper4 helper5 k4-5 k5-4 k5-5; do ln -s "$d/$f" "$dir/$f"; done
        echo "$panel $seed"
        python "$p/prove.py" "$dir" "$panel" "$seed"
        python "$p/audit.py" "$d" "$dir" "$dir"
    done
done
