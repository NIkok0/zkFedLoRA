#!/usr/bin/env bash
# From repository root. Model directory includes TinyStoriesV2-GPT4-valid.txt.
set -euo pipefail
umask 077
root=$(realpath -m "${2:?new private directory}")
mkdir "$root"
export GOMAXPROCS=8 TOKENIZERS_PARALLELISM=false
python -m zkfedlora.tinystories_layout "$1" "$root" > "$root/loss.txt"
(cd proof && ZKFED_LAYOUT_ROOT="$root" go test -v -count=1 ./opening -run '^TestLayoutSweep$') > "$root/sweep.log"
for rank in 15 33; do
    bash experiments/tinystories_layout/linked.sh "$root" "$rank"
done
python experiments/tinystories_layout/collect.py "$root" "$root/sweep.log" > "$root/results.csv"
