#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
work=${1:?absolute work directory}
mkdir -p "$work"
export GOMAXPROCS=8
go build -tags zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8 -o "$work/agg" .
for n in 8 16; do
 for mode in low-rank block-gram:8 block-gram:16 dense; do
  echo "Setup $n $mode"
  "$work/agg" setup-aggregation-error "$work/$n-$mode" "$mode" "$n"
 done
done
