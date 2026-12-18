#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
export OPEN21012=1 RANGE21013=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1 SWEEP21014=0
for count in 4 5 12; do
    MASK21014=$count ./reuse -test.run '^TestWindow2101$' -test.v -test.timeout=10m >"reuse$count.log"
    grep -E '^(shape|PASS)' "reuse$count.log"
done
SWEEP21014=1 MASK21014=5 ./detail -test.run '^TestWindow2101$' -test.v >detail5.log
SWEEP21014=1 MASK21014=5 ./reuse -test.run '^TestWindow2101$' -test.v >control5.log
