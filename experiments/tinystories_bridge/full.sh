#!/usr/bin/env bash
set -euo pipefail
export COMPACT_FULL_ROOT="$(realpath "${1:?archive root required}")" GOMAXPROCS=8
cd "$(dirname "$0")"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
(cd ../../proof && go test -tags zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge -run '^TestCompactGroth16$' -count=1 -timeout 90m -v) | tee "$log"
echo rank,matrix,response,groth16,bundle,setup_ms,groth16_prove_ms,full_verify_us > full.csv
grep '^FULL,' "$log" | cut -d, -f2- >> full.csv
