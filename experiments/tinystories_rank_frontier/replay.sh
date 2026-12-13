#!/usr/bin/env bash
# From repo root, supply the private TinyStories audit archive and a new work directory.
set -euo pipefail
umask 077
root=$(realpath "$1")
work=$(realpath -m "$2")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1
dir=experiments/tinystories_rank_frontier
bash "$dir/build.sh" "$work/4-7" 4 7
bash "$dir/build.sh" "$work/8-6" 8 6
bash "$dir/build.sh" "$work/4-7-six" 4 7 6
python -m zkfedlora.tinystories_rank_frontier "$root" "$work"
python -m zkfedlora.tinystories_rank_coverage "$root" "$work/coverage.csv"
python -m zkfedlora.tinystories_rank_boundary_pair "$root" "$work"
python "$dir/collect.py" "$work" > "$work/summary.csv"
