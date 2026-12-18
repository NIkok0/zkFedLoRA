#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
for w in 64 128 256; do
    for r in 2 4 8 16; do
        CORE21019=1 go test -count=1 -tags "zkfed_width$w,zkfed_rank$r,zkfed_packed_statement,zkfed_sequence8" -timeout 30m -run '^TestCore21019$' -v .
    done
done
