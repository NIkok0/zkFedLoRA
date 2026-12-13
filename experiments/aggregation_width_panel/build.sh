#!/usr/bin/env bash
set -euo pipefail
work=$(realpath "$1")
cd proof
for r in 4 5 8; do
  for w in 64 128 256 512; do
    tags=zkfed_width$w,zkfed_rank$r,zkfed_min_keep,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
    go build -tags "$tags" -o "$work/tool$w-$r" .
  done
done
