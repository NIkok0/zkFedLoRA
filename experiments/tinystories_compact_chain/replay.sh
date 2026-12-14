#!/usr/bin/env bash
# Run from the repository root in the training environment. Use a new directory.
set -euo pipefail
umask 077
root=$(realpath "${1:?archive root required}")
work=$(realpath -m "${2:?fresh work directory required}")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
(cd proof && go build -tags "$tags,zkfed_rank4,zkfed_compact" -o "$work/compact4" .)
"$work/compact4" setup-linked "$work/keys4"
python -c 'import sys; from pathlib import Path; from zkfedlora.tinystories_compact_chain import configure; configure(*map(Path,sys.argv[1:]))' "$root" "$work"
cp "$work/domain.json" "$work/anchor.json"
python -m zkfedlora.tinystories_compact_chain "$root" "$work"
python -m zkfedlora.tinystories_compact_audit "$root" "$work" "$work/anchor.json"
python experiments/tinystories_compact_chain/collect.py "$work"
