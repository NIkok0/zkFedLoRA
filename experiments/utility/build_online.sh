#!/usr/bin/env bash
set -euo pipefail
dest=$(realpath -m "${1:?output directory}")
mkdir -p "$dest"
cd "$(dirname "$0")/../../proof"
for r in 5 6; do
  tags="zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -c -tags "$tags" -o "$dest/worker$r" .
done
