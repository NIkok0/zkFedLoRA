#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
for n in 3 32 16 8 4 2 1; do
    (
        cd "$n"
        SCALE293="$n" CHAIN292=bench ../verify -test.run '^TestVerify292$' -test.timeout=60m -test.v >reverse.log
        grep -q '^--- PASS: TestVerify292 ' reverse.log
    )
done
