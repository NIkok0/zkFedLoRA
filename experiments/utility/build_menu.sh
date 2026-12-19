#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath -m "${1:?output directory}")
mkdir -m 700 "$dest"
cd "$(dirname "$0")/../../proof"
for r in 6 4 5 8; do
  tags="zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go build -tags "$tags" -o "$dest/r$r" .
  "$dest/r$r" setup-aggregation-error "$dest/k$r" low-rank 4
done
