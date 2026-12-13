#!/usr/bin/env bash
# Inputs: original toolchain, completed dynamic_loop workspace, new workspace.
set -euo pipefail
umask 077
root=$(realpath "$1")
loop=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1
dir=experiments/tinystories_dynamic_panel
pids=()
for i in 0 1 2 3; do
    python -m zkfedlora.tinystories_dynamic_panel "$root" "$work" "$i" 4 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
PYTHONPATH=. python "$dir/collect.py" "$work" --raw
python "$dir/bytes.py" "$loop" > "$work/bytes.csv"
bash experiments/tinystories_rank_frontier/build.sh "$work/5-4" 5 4
python -m zkfedlora.tinystories_rank_reduction "$root" "$work"
python -m zkfedlora.tinystories_reduced_consumer "$root" "$work"
PYTHONPATH=. python "$dir/check.py" "$work"
