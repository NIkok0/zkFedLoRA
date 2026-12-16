#!/usr/bin/env bash
set -euo pipefail
umask 077
d=$(realpath "$1")
cd "$(dirname "$0")/../.."
# The original replay tests have rank-5-only fixtures. Use an isolated copy
# to expose their circuit types and run only the witness-free shape probe.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R proof "$tmp/"
cd "$tmp/proof"
for r in 4 8; do
    sed -i -E "1s/zkfed_rank[458]/zkfed_rank$r/" curve_*test.go
    PROBE2103=1 go test -count=1 -tags "zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank$r" \
        -run '^TestRankProbe2103$' -timeout 30m -v . |tee "$d/rank$r.log"
    grep -q '^--- PASS: TestRankProbe2103 ' "$d/rank$r.log"
done
