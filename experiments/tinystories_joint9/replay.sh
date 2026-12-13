#!/usr/bin/env bash
# Run from repository root with the private archive and both rank-nine key sets.
set -euo pipefail
root=$(realpath "${1:?archive root}")
output=${2:?new csv path}
tags=zkfed_width64,zkfed_rank9,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
(
    cd proof
    go build -tags "$tags,zkfed_split9" -o "$root/split9" .
    go build -tags "$tags,zkfed_split9,zkfed_joint9" -o "$root/joint9" .
    go build -tags "$tags,zkfed_joint9" -o "$root/pad_joint9" .
)
python -m zkfedlora.tinystories_split9 "$root" "$output" 6 --joint
# Single paired size control, excluded from resident timing statistics.
statement="$root/proof9/round-6/submissions/client-7/step-0/statement.bin"
witness="$root/proof9/private/round-6/client-7/step-0/witness.json"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/control.bin"; rmdir "$tmp"' EXIT
"$root/pad_joint9" prove-linked "$root/local9" "$statement" "$witness" "$tmp/control.bin"
"$root/pad_joint9" verify-linked "$root/local9/vk.bin" "$statement" "$tmp/control.bin"
