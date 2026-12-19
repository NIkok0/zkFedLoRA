#!/usr/bin/env bash
set -euo pipefail
FUSED_DATA=$(realpath "${1:?all-round private fixtures}")
export FUSED_DATA
cd "$(dirname "$0")/../../proof"
python ../experiments/utility/range_profile.py "$FUSED_DATA"
for r in 5 6; do
  tags="zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -modfile="$FUSED_DATA/timed.mod" -tags "$tags" -timeout 30m -count=1 -v -run '^TestFusedBench$' . | tee "$FUSED_DATA/r$r.log"
done
