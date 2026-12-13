#!/usr/bin/env bash
# From repo root. Requires the private rank-lift-audit-{4,8} archives, original
# local VKs, rank-lift-keys-{5,9}, min-keys and min8keys. Keep keys are fresh.
set -euo pipefail
umask 077
root=$(realpath "${1:?archive root}")
work=$(realpath -m "${2:?new work directory}")
mkdir "$work"
export OPENBLAS_NUM_THREADS=1 GOMAXPROCS=8 ZKFED_ROUND_REUSE_PARAMETERS=1
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
(
    cd proof
    for r in 4 8; do
        extra=""
        if [[ $r == 8 ]]; then extra=",zkfed_min_one"; fi
        go build -tags "$tags,zkfed_rank$r$extra" -o "$work/lift$r" .
        go build -tags "$tags,zkfed_rank$r,zkfed_min_keep,zkfed_min_one" -o "$work/keep$r" .
        "$work/keep$r" setup-minimum-rank "$work/keep$r-keys"
    done
)
python -m zkfedlora.tinystories_minimum_policy "$root" "$work" "$work/rows.csv"
python -m zkfedlora.tinystories_unnecessary_lift "$root" "$work" "$work/negative.csv"
