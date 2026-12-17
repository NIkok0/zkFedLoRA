#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1/trial"
export OPEN21012=1 DYNAMIC2108=1 BUDGET2107=1
for mode in full shared; do
    mkdir "$mode" public
    shared=0
    if [[ $mode == shared ]]; then shared=1; fi
    SHARED2107=$shared OUTER2105=1 SPAN=3 ../run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee "$mode/outer.log"
    (cd public && sha256sum key3.vk {2222,2224,5222,222224222252}_0.bin >pins)
    mv public "$mode/"
    bash "$q/verify_open.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
