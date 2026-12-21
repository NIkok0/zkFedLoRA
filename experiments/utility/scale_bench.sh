#!/usr/bin/env bash
set -euo pipefail
SCALE_FOLDER=$(realpath -m "${1:?new output folder}")
mkdir -m 700 "$SCALE_FOLDER"
export SCALE_FOLDER
cd "$(dirname "$0")/../../proof"
for shape in '64 4 2 1' '64 8 8 0' '128 4 2 0' '64 4 16 0' '64 6 16 0'; do
  read -r w r SCALE_CLIENTS SCALE_ABLATE <<< "$shape"
  export SCALE_CLIENTS SCALE_ABLATE
  tags="zkfed_width$w,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -tags "$tags" -count=1 -timeout=20m -v -run '^TestJointScale$' .
done
