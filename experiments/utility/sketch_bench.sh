#!/usr/bin/env bash
set -euo pipefail
SKETCH_DATA=$(realpath "${1:?all-round private fixture directory}")
export SKETCH_DATA
cd "$(dirname "$0")/../../proof"
for r in 5 6; do
  tags="zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -tags "$tags" -timeout 20m -count=1 -v -run '^TestSketch(Commitment|Bench)$' .
done
