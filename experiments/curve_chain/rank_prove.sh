#!/usr/bin/env bash
set -euo pipefail
umask 077
d=$(realpath "$1")
cd "$(dirname "$0")/../.."
export GOMAXPROCS=8 GOMEMLIMIT=6200MiB MATCH2104=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R proof "$tmp/"
cd "$tmp/proof"
mkdir "$d/public"
for r in 5 8 4; do
    sed -i -E "1s/zkfed_rank[458]/zkfed_rank$r/" curve_*test.go
    go test -c -tags "zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank$r" -o "$tmp/run" .
    (
        cd "$d/$r"
        mkdir public
        STATE210=inner "$tmp/run" -test.run '^TestStateInner210$' -test.v -test.timeout=60m |tee inner.log
        grep -q '^--- PASS: TestStateInner210 ' inner.log
        SPAN=3 "$tmp/run" -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee outer.log
        grep -q '^--- PASS: TestWindow2101 ' outer.log
        cp -R public "$d/public/$r"
    )
done
(cd "$d/public" && sha256sum {4,5,8}/{key3.vk,rep0.bin} >pins)
sha256sum "$d/public/pins"
