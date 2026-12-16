#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
for mode in padded native folded; do
    mkdir "$mode" public
    switch=0
    table=0
    if [[ $mode != padded ]]; then switch=1; fi
    if [[ $mode == folded ]]; then table=1; fi
    TABLE2106=$table OUTER2105=1 MENU2106=$switch SPAN=3 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee "$mode/outer.log"
    grep -q '^--- PASS: TestWindow2101 ' "$mode/outer.log"
    (cd public && sha256sum key3.vk {4444,8888,4455,4488,2458}_0.bin >pins)
    mv public "$mode/"
    sha256sum "$mode/public/pins"
    bash "$q/verify_hetero.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
python "$q/native_summary.py" . |tee summary.json
