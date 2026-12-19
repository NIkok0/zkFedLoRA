#!/usr/bin/env bash
set -euo pipefail
export ACTIVATION_DATA=$(realpath "${1:?private fixture directory}")
cd "$(dirname "$0")/../../proof"
for rank in 5 6; do
  tags="zkfed_width64,zkfed_rank$rank,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  for panel in 0 1; do
    ACTIVATION_BATCH_ONLY=$panel go test -tags "$tags" -count=1 -v -run '^TestActivation(Gates|Bench)$' .
  done
done
