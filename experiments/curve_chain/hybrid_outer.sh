#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
export RANGE21013=1 OPEN21012=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3
unset MASK21014 SWEEP21014
window() {
    ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m
}
for i in {0..12}; do
    MASK21014=$i SWEEP21014=1 SHARED2107=1 window |tee "sweep$i.log"
done
chosen=$(python "$q/hybrid_summary.py" . --select)
for mode in full hybrid shared; do
    mkdir "$mode" public
    export SHARED2107=1
    unset MASK21014
    if [[ $mode == full ]]; then export SHARED2107=0; fi
    if [[ $mode == hybrid ]]; then export MASK21014=$chosen; fi
    window |tee "$mode/outer.log"
    (cd public && sha256sum key3.vk {2222,2444,4444,222224444444}_0.bin >pins)
    mv public "$mode/"
    bash "$q/verify_range.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
