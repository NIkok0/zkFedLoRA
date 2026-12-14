#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8 BACKEND_RUN=1
for spec in 16:2 16:4 32:4 32:2 32:8; do
 go test -tags "zkfed_width${spec%:*},zkfed_rank${spec#*:},zkfed_sequence8,zkfed_packed_statement" -run '^TestBackendTiming$' -timeout 45m -count=1 -v
done
