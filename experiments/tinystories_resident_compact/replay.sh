#!/usr/bin/env bash
set -euo pipefail
umask 077
archive=$(realpath "${1:?pass archive root}")
work=$(realpath -m "${2:?pass new work directory}")
mkdir "$work"
export GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1 ZKFED_ROUND_VERIFY_WORKERS=1
cd "$(dirname "$0")"
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge,zkfed_compact
for r in 5 8; do
  (cd ../../proof && go build -tags "$tags,zkfed_rank$r" -o "$work/compact$r" .)
  "$work/compact$r" setup-linked "$work/keys$r"
  python run.py "$archive" "$work" "$r"
done
python cross_rank.py "$work"
python summarize.py "$work"
