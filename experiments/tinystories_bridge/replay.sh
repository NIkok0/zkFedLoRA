#!/usr/bin/env bash
set -euo pipefail
export BUNDLE_ROOT="$(realpath "${1:?archive root required}")" GOMAXPROCS=8
cd "$(dirname "$0")"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for r in 4 5 8; do
 (cd ../../proof && go test -tags zkfed_width64,zkfed_rank$r,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge -run '^TestCompactReplay$' -count=1 -timeout 45m -v) | tee -a "$log"
done
echo rank,trial,matrix,old_response,compact_response,old_constraints,compact_constraints,old_public,compact_public,old_verify_us,extra_prove_us,compact_verify_us > trials.csv
grep '^ROW,' "$log" | cut -d, -f2- >> trials.csv
python summarize.py
