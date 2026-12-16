#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for r in 4 5 8; do
    mkdir "$work/$r"
    cp "$src/$r"/{key3.vk,rep{0,1,2}.{bin,proof}} "$work/$r/"
done
actual=$(cd "$work" && sha256sum {4,5,8}/{key3.vk,rep0.bin} | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'root/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
VERIFY2104=1 ./verify -test.run '^TestRankVerify2104$' -test.v | tee verify.log
grep -q '^--- PASS: TestRankVerify2104 ' verify.log
