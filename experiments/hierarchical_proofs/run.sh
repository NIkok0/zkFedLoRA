#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export GOMAXPROCS=${GOMAXPROCS:-8}
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PYTHONPATH"
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
p=experiments/hierarchical_proofs
python - "$root" "$d" <<'PY'
import sys
from pathlib import Path
import train
train.MODES = ('mid5',)
train.train(Path(sys.argv[1]), Path(sys.argv[2])/'raw', 0)
PY
bash "$p/build.sh" "$d" setup
bash "$p/build.sh" "$d"
python "$p/prove.py" "$d"
python "$p/audit.py" "$d" "$d" "$d"
