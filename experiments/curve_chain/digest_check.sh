#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
for n in 4 8 16 32; do
    (
        cd "$n/public"
        cmp "../../replay/expected-$n.bin" root.bin
        DIGEST294=verify ../../check -test.run '^TestVerify294$' -test.v | tee ../verify.log
        grep -q '^--- PASS: TestVerify294 ' ../verify.log
    )
done
sweep_digest() {
    local name=$1
    shift
    for n in "$@"; do
        (
            cd "$n"
            SCALE293="$n" DIGEST294=bench ../check -test.run '^TestVerify294$' -test.v >"$name.log"
            grep -q '^--- PASS: TestVerify294 ' "$name.log"
        )
    done
}
sweep_digest forward 4 8 16 32
sweep_digest reverse 32 16 8 4
