#!/usr/bin/env bash
# From repository root. ROOT contains the private rank-nine audit archive and original keys.
set -euo pipefail
root=$(realpath "${1:?archive root}")
output=${2:?new csv path}
tags=zkfed_width64,zkfed_rank9,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
(
    cd proof
    go build -tags "$tags" -o "$root/pad9" .
    go build -tags "$tags,zkfed_split9" -o "$root/split9" .
)
if [[ ! -d "$root/split9keys" ]]; then
    "$root/split9" setup-projection "$root/split9keys" linked "$root/rank-lift-audit-8/base.json"
fi
python -m zkfedlora.tinystories_split9 "$root" "$output" 6
