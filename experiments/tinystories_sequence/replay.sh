#!/usr/bin/env bash
# From the repo root, pass a local TinyStories-1M model directory and a fresh work directory.
set -euo pipefail
umask 077
root=$(realpath -m "${2:?new work directory}")
mkdir "$root"
export TOKENIZERS_PARALLELISM=false GOMAXPROCS=8
python -m zkfedlora.tinystories_layout "$1" "$root" --sweep > "$root/input.csv"
(cd proof/opening && ZKFED_SEQUENCE_ROOT="$root" go test -timeout 30m -count=1 -v -run '^TestSequenceLayoutSweep$' .) > "$root/log"
python experiments/tinystories_sequence/cost.py > "$root/cost_grid.csv"
python experiments/tinystories_sequence/collect.py "$root/log" "$root"
