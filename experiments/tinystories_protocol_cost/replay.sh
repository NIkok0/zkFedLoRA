#!/usr/bin/env bash
# Run from the project root with the existing TinyStories toolchain, dynamic_loop
# workspace (including the 5-5 tool and setup), and a fresh output path.
set -euo pipefail
umask 077
root=$(realpath "$1")
loop=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1 ZKFED_ROUND_VERIFY_WORKERS=2
dir=experiments/tinystories_protocol_cost
"$root/minimum" setup-aggregation-error "$work/dense4" dense 4 5
"$loop/5-5/tool" setup-aggregation-error "$work/dense5" dense 4 5
bash experiments/tinystories_rank_frontier/build.sh "$work/short4" 4 5 2
bash experiments/tinystories_rank_frontier/build.sh "$work/short5" 5 5 1
python -m zkfedlora.tinystories_fixed8_protocol "$root" "$work"
python -m zkfedlora.tinystories_paired_cost "$root" "$loop" "$work"
python -m zkfedlora.tinystories_protocol_cost "$root" "$loop" "$work"
python "$dir/collect.py" "$work"
