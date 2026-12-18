#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$(realpath "$1")
d=$(realpath -m "$2")
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PYTHONPATH"
export GOMAXPROCS=8
mkdir -p "$d"
mkdir "$d/manifest"
cp experiments/results/tinystories_alignment_long_horizon/environment.json experiments/hierarchical_loop/confirmation/data_windows.csv "$d/manifest/"
for panel in original confirmation; do
    jobs=()
    for index in 0 1 2; do
        dir="$d/$panel-$((27601+index))"
        mkdir "$dir"
        python - "$root" "$dir" "$index" "$panel" > "$dir/train.log" 2>&1 <<'PY' &
import sys
from pathlib import Path
import train
train.MODES = ('mid5',)
manifest = Path(sys.argv[2]).parent/'manifest' if sys.argv[4]=='confirmation' else None
train.train(Path(sys.argv[1]), Path(sys.argv[2])/'raw', int(sys.argv[3]), manifest)
PY
        jobs+=($!)
    done
    for pid in "${jobs[@]}"; do wait "$pid"; done
done
