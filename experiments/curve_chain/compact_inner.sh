#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
for mode in packed split; do
    mkdir "$mode"
    (
        cd "$mode"
        ln ../{2,3}-v_proj-*.{plan,private} .
        COMPACT296="$mode" ../inner -test.run '^TestInner296$' -test.v -test.timeout=60m | tee inner.log
        grep -q '^--- PASS: TestInner296 ' inner.log
    )
done
