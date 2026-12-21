#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
for shape in '64 16' '128 4' '256 4' '512 4' '64 5' '64 6'; do
  read -r w r <<< "$shape"
  tags="zkfed_width$w,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -tags "$tags" -count=1 -timeout=10m -v -run '^Test(JointScaleGates|ActivationGates|SketchCommitment)$' .
done
