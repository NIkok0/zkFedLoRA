#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
d=$(realpath "$1")
export GOMAXPROCS=8
bash experiments/hierarchical_proofs/build.sh "$d"
cd proof
for pair in 4-4 4-5 5-5; do
    r=${pair%-*}
    k=${pair#*-}
    go build -tags "zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank$r" -o "$d/agg$r" .
    "$d/agg$r" profile-aggregation-constraints adaptive 16 "$k"
    "$d/agg$r" setup-aggregation-error "$d/k$pair" dense 16 "$k"
done
