#!/usr/bin/env bash
# Same private directory layout as P2.8.2, using confirmation seed 27602.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
mkdir "$d/confirmation-27602" "$d/manifest" "$d/control"
ln -s "$d/confirmation-27602/raw" "$d/control/raw"
cp experiments/results/tinystories_alignment_long_horizon/environment.json experiments/hierarchical_loop/confirmation/data_windows.csv "$d/manifest/"
source experiments/hierarchical/env.sh
p=experiments/hierarchical_proofs
s=experiments/scheduler
export GOMAXPROCS=8 PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/$p:$PWD/experiments/flat_vs_tree:$PWD/experiments/parallel_tree:$PYTHONPATH"
python - "$root" "$d" <<'PY'
import sys
from pathlib import Path
import train
d = Path(sys.argv[2])
train.MODES = ('mid5',)
train.train(Path(sys.argv[1]), d/'confirmation-27602/raw', 1, d/'manifest')
PY
bash "$p/build.sh" "$d/control" setup
bash "$p/build.sh" "$d/control"
bash "$p/build.sh" "$d"
python "$s/dispatch.py" "$d" confirmation-27602 --memory-mib 4096 --controls
python "$s/verify.py" "$d/records" "$d" | tee "$d/live.csv"
