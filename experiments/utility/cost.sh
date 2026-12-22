#!/usr/bin/env bash
set -euo pipefail
COST_FOLDER=$(realpath -m "${1:?new output directory}")
mkdir -m 700 "$COST_FOLDER"
export COST_FOLDER
cd "$(dirname "$0")"
if [[ ${2:-cost} == relative || ${2:-cost} == live ]]; then
  python -c 'import json,sys
for s in json.load(open(sys.argv[1]))["shapes"]: print(*s)' "$2.json" > "$COST_FOLDER/shapes"
else
  python -c 'from cost import ALL
for s in ALL: print(*s)' > "$COST_FOLDER/shapes"
fi
cd ../../proof
while read -r w r SCALE_CLIENTS; do
  export SCALE_CLIENTS
  tags="zkfed_width$w,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge"
  go test -tags "$tags" -count=1 -run '^TestJointCost$' .
done < "$COST_FOLDER/shapes"
