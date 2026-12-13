#!/usr/bin/env bash
# From repository root. Supply the original mandatory archive/toolchain and a fresh work path.
set -euo pipefail
umask 077
root=$(realpath "$1")
work=$(realpath -m "$2")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1 ZKFED_ROUND_VERIFY_WORKERS=2
bash experiments/tinystories_rank_frontier/build.sh "$work/5-5" 5 5
python -m zkfedlora.tinystories_dynamic_loop "$root" "$work"
python -m zkfedlora.tinystories_dynamic_gate "$root" "$work"
python experiments/tinystories_dynamic_loop/collect.py "$work" > "$work/summary.csv"
