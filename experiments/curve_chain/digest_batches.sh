#!/usr/bin/env bash
set -euo pipefail
umask 077
old=$(realpath "$1")
cd "$2"
for n in 4 8 16 32; do
    mkdir "$n"
    (
        cd "$n"
        cp "$old/$n"/{auth.json,inner.vk,inner*.proof,outer.vk,outer.proof,outer.log} .
        SCALE293="$n" DIGEST294=prove ../verify -test.run '^TestDigest294$' -test.v -test.timeout=60m | tee digest.log
        grep -q '^--- PASS: TestDigest294 ' digest.log
        mkdir public
        cp root.bin digest.vk digest.proof public/
        (cd public && sha256sum root.bin digest.vk > pins)
    )
done
