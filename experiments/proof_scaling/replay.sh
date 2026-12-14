#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
logs=$(mktemp -d)
echo "Logs: $logs"
cd "$here/../../proof"
export GOMAXPROCS=8 SCALE_RUN=1
unset SCALE_CLIENTS SCALE_COMPILE_ONLY
tags=zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8
go test ./opening -run '^Test(ProjectionScale|WideBounds)$' -count=1 -timeout 60m -v | tee "$logs/matrix"
go test -tags "$tags" -run '^TestClientScale$' -count=1 -timeout 60m -v | tee "$logs/agg"
for w in 128 64; do
  GOMEMLIMIT=6500MiB go test -tags "zkfed_width$w,zkfed_rank4,zkfed_sequence8,zkfed_packed_statement,zkfed_reuse_statement,zkfed_pack_bridge_trace,zkfed_bridge_sponge" -count=1 -timeout 90m -run '^TestWidthScale$' -v | tee "$logs/full$w"
done
go test -tags "$tags" -run '^Test(GramCrossover|AggregationErrorAtSignedRangeBoundary)$' -count=1 -timeout 60m -v | tee "$logs/cross"
python3 "$here/analyze.py" "$logs"/*
