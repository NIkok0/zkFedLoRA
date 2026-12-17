#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
export OPEN21012=1 RANGE21013=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1 SWEEP21014=0 MASK21014=5
for mode in combined baseline eight; do
    mkdir "$mode" public
    binary=hash
    export MSM21017=1
    if [[ $mode == eight ]]; then export MASK21014=8; fi
    if [[ $mode == baseline ]]; then binary=plain; export MSM21017=0; fi
    "./$binary" -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee "$mode/outer.log"
    (cd public && sha256sum key3.vk {2222,2444,4444,222224444444}_0.bin >pins)
    mv public "$mode/"
    bash "$q/verify_range.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
