#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8
go test -tags zkfed_width16,zkfed_rank4,zkfed_sequence8,zkfed_packed_statement -run '^Test(AdaptiveRegistry|AggregationSelector)$' -count=1 -v
for spec in 16:2:64 32:16:2; do
 IFS=: read -r d r c <<<"$spec"
 go test -tags "zkfed_width$d,zkfed_rank$r,zkfed_sequence8,zkfed_packed_statement" -count=1 -run "^TestAggregationErrorAtSignedRangeBoundary$/^$c$" -v
done
