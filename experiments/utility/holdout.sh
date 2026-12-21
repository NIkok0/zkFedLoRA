#!/usr/bin/env bash
set -euo pipefail
SCALE_FOLDER=$(realpath -m "${1:?new output directory}")
mkdir -m 700 "$SCALE_FOLDER"
export SCALE_FOLDER SCALE_HOLDOUT=1 SCALE_ABLATE=0
cd "$(dirname "$0")/../../proof"
cp ../experiments/utility/holdout.json "$SCALE_FOLDER/protocol.json"
python -c 'import sys,json;[print(*s) for s in json.load(open(sys.argv[1]))["shapes"]]' "$SCALE_FOLDER/protocol.json" > "$SCALE_FOLDER/shapes"
while read -r w r SCALE_CLIENTS; do
  export SCALE_CLIENTS
  tags="zkfed_width$w,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -tags "$tags" -count=1 -timeout=20m -v -run '^TestJointScale$' .
done < "$SCALE_FOLDER/shapes"
