#!/usr/bin/env bash
# Run after measurements to avoid contention with timed trials.
set -euo pipefail
root=$(realpath "${1:?sweep work directory}")
export ZKFED_POLICY_GRID="$root/cost_grid.csv"
cd proof
go test ./opening -timeout 15m -count=1
tags=zkfed_width64,zkfed_layout,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
for n in 4 8 16 32 64; do
    d="$root/$n/5"
    go run ./cmd/layout -tokens "$n" 5 "$d" >"$d/overlay.json"
    go test -overlay="$d/overlay.json" -tags "$tags" . -run '^TestAdaptiveHeader$'
done
go run ./cmd/layout -bounded -tokens 64 5 "$d" >"$d/bounded.json"
go test -overlay="$d/bounded.json" -tags "$tags" . -run '^TestAdaptiveHeader$'
