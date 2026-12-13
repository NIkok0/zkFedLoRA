#!/usr/bin/env bash
# From repo root, use a private directory populated by tinystories_layout.py.
set -euo pipefail
root=$(realpath "${1:?private directory}")
rank=${2:?logical rank}
d="$root/$rank"
(
 cd proof
 go run ./cmd/layout -tokens "${3:-8}" "$rank" "$d" > "$d/overlay.json"
 go build -overlay="$d/overlay.json" -tags zkfed_width64,zkfed_layout,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge -o "$d/tool" .
)
"$d/tool" projection-statement "$d/context.bin" "$d/witness.json" "$d/statement.bin"
"$d/tool" setup-projection "$d/keys" linked "$d/base.json"
"$d/tool" prove-linked "$d/keys" "$d/statement.bin" "$d/witness.json" "$d/proof.bin"
"$d/tool" verify-linked "$d/keys/vk.bin" "$d/statement.bin" "$d/proof.bin"
