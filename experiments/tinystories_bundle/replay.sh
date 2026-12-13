#!/usr/bin/env bash
set -euo pipefail
export BUNDLE_ROOT="$(realpath "${1:?pass archive root}")"
export GOMAXPROCS=8
cd "$(dirname "$0")"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
(cd ../../proof && go test ./opening -run '^TestBundleTrial$' -count=1 -v) | tee "$log"
grep -E '^(rank,|[458],)' "$log" > trials.csv
python audit.py "$BUNDLE_ROOT"
python test_audit.py
