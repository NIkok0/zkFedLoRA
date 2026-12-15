#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
for mode in split packed reference; do
    (
        if [[ "$mode" == reference ]]; then
            mkdir reference
            cd reference
            ln ../{2,3}-v_proj-*.{plan,private} .
            LINK295=inner ../run -test.run '^TestInner295$' -test.v -test.timeout=60m | tee inner.log
            grep -q '^--- PASS: TestInner295 ' inner.log
            export COMPACT296=""
        else
            cd "$mode"
            grep -q '^--- PASS: TestInner296 ' inner.log
            export COMPACT296="$mode"
        fi
        LINK295=outer ../run -test.run '^TestTree295$' -test.v -test.timeout=60m | tee outer.log
        grep -q '^--- PASS: TestTree295 ' outer.log
        mkdir public
        cp root.bin digest.vk digest.proof public/
        cd public
        sha256sum root.bin digest.vk > pins
        DIGEST294=verify ../../run -test.run '^TestVerify294$' -test.v | tee ../verify.log
        grep -q '^--- PASS: TestVerify294 ' ../verify.log
    )
done
cmp reference/public/root.bin split/public/root.bin
cmp reference/public/root.bin packed/public/root.bin
