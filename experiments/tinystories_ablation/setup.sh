#!/usr/bin/env bash
# Run from the repository root with Go in PATH. Use a new private work directory.
set -euo pipefail
umask 077
export GOMAXPROCS=8
work=$(realpath -m "${1:?private directory}")
mkdir -p "$work"
cd proof
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
for r in 4 5; do
  go build -tags "$tags,zkfed_rank$r" -o "$work/tool$r" .
  "$work/tool$r" setup-linked "$work/legacy$r"
done
