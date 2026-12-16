#!/usr/bin/env bash
set -euo pipefail
export FFT_REGISTRY298
FFT_REGISTRY298=$(realpath "$1")
cd "$(dirname "$0")/../../proof"
for spec in 16:8 16:4 32:4 32:2 64:2; do
    go test -tags "zkfed_width${spec%:*},zkfed_rank${spec#*:},zkfed_sequence8,zkfed_packed_statement" -run '^TestFFTRegistry298$' -count=1 -v .
done
