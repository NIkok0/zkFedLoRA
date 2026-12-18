#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
export OPEN21012=1 RANGE21013=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1 SWEEP21014=1
for count in 1 0 4 5 12; do
    for mode in profile clean; do
        MASK21014=$count "./$mode" -test.run '^TestWindow2101$' -test.v -test.timeout=10m >"$mode$count.log"
        grep -E '^(shape|digest|PASS)' "$mode$count.log"
    done
done
