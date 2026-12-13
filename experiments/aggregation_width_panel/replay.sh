#!/usr/bin/env bash
# From repo root, supply a new work directory.
set -euo pipefail
umask 077
work=$(realpath -m "$1")
mkdir "$work"
dir=experiments/aggregation_width_panel
export GOMAXPROCS=8 OPENBLAS_NUM_THREADS=1
bash "$dir/build.sh" "$work"
GOMAXPROCS=3 GOMEMLIMIT=5GiB python "$dir/grid.py" "$work"
python -m zkfedlora.aggregation_width_panel "$work" prepare
bash "$dir/setup.sh" "$work"
bash "$dir/high_rank.sh" "$work"
python -m zkfedlora.aggregation_width_panel "$work" prove
python "$dir/collect.py" "$work"
python "$dir/recheck.py" "$work"
