#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8 CROSSOVER_RUN=1 GOMEMLIMIT=5600MiB
for shape in 32:4 32:8 32:2 64:8 64:4 64:2 64:16 128:16 128:8 128:4; do
 go test -tags "zkfed_width${shape%:*},zkfed_rank${shape#*:},zkfed_sequence8,zkfed_packed_statement" -count=1 -timeout 30m -run '^TestAdaptiveCrossover$' -v
done
