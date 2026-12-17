#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
export OPEN21012=1 RANGE21013=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1 SWEEP21014=1
compile_layout() {
    MASK21014=$1 MSM21017=$2 "./$3" -test.run '^TestWindow2101$' -test.v >"$4$1.log"
    grep '^shape' "$4$1.log"
}
compile_layout 5 0 plain baseline
compile_layout 5 0 hash hash
compile_layout 5 1 plain msm
for n in 5 6 7 8 9 10 11 12 4 3 2 1 0; do
    compile_layout "$n" 1 hash combined
done
