#!/usr/bin/env bash
# Repository root, CPU PyTorch environment, model root, fresh private work path.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
mkdir "$d/original-27601"
p=experiments/hierarchical_proofs
f=experiments/flat_vs_tree
q=experiments/parallel_tree
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/$p:$PWD/$f:$PYTHONPATH"
export GOMAXPROCS=8
python - "$root" "$d" <<'PY'
from pathlib import Path
import sys
import train
train.MODES = ('mid5',)
train.train(Path(sys.argv[1]), Path(sys.argv[2])/'original-27601/raw', 0)
PY
bash "$f/control.sh" "$d" setup
bash "$f/setup.sh" "$d"
python "$q/bench.py" "$d" prepare
python "$q/bench.py" "$d" tree1 tree2 tree4 flat
python "$q/verify_parallel.py" "$d/records" "$d" | tee "$d/summary.csv"
