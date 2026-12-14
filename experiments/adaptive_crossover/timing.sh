#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
GOMAXPROCS=8 TIMING_RUN=1 go test -tags zkfed_width32,zkfed_rank4,zkfed_sequence8,zkfed_packed_statement -count=1 -timeout 45m -run '^TestAdaptiveTiming$' -v
