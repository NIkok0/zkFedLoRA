#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=6 GOMEMLIMIT=5600MiB
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for r in 4 5;do
 go build -tags "zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_sequence8" -o "$work/agg" .
 for n in 2 4 8 16 32 64;do
  for out in 4 5;do
   if (( out < r )); then continue; fi
   "$work/agg" profile-aggregation-constraints adaptive "$n" "$out"
  done
 done
done
