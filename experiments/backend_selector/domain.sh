#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8 DOMAIN_RUN=1
for r in 2 4 8; do
 go test -tags "zkfed_width16,zkfed_rank$r,zkfed_sequence8,zkfed_packed_statement" -run '^TestDomainStress$' -timeout 30m -count=1 -v
done
