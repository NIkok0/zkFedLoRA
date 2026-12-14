#!/usr/bin/env bash
set -euo pipefail
umask 077
export ABLATION_ROOT=$(realpath "${1:?archive root}")
export ABLATION_WORK=$(realpath "${2:?setup directory}")
export GOMAXPROCS=8
cd "$(dirname "$0")"
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for r in 4 5; do
  (cd ../../proof && go test -tags "$tags,zkfed_rank$r" -run '^TestProjectionAblation$' -timeout 90m -count=1 -v) | tee -a "$log"
done
test "$(grep -c '^ROW,' "$log")" -eq 64
echo rank,round,client,step,position,mode,statement_sha256,matrix_bytes,groth16_bytes,bundle_bytes,linked_us,compact_us,arithmetic_us,prove_us,prove_cpu_us,verify_us > trials.csv
grep '^ROW,' "$log" | cut -d, -f2- >> trials.csv
python analyze.py
