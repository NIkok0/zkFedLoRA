#!/usr/bin/env bash
# Run from repo root with private archive, completed frontier workspace and fresh directory.
set -euo pipefail
umask 077
root=$(realpath "$1")
frontier=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1
bash experiments/tinystories_rank_frontier/build.sh "$work/4-7-nine" 4 7 9
python -m zkfedlora.tinystories_adaptive_sweep "$root" "$frontier/coverage.csv" "$work/extended.csv"
python -m zkfedlora.tinystories_rank_adaptive "$root" "$frontier" "$work"
bash experiments/tinystories_rank_frontier/build.sh "$work/4-7-ten" 4 7 10
python -m zkfedlora.tinystories_rank_ten "$root" "$work"
python experiments/tinystories_rank_adaptive/collect.py "$work" > "$work/summary.csv"
