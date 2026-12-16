#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/key{1,2,3,4,7}.vk "$src"/s[12347]_o[0-6]_r[012].{bin,proof} "$work/"
actual=$(cd "$work" && sha256sum key{1,2,3,4,7}.vk s7_o0_r0.bin | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'root/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
VERIFY2102=1 ./verify -test.run '^TestMixed2102$' -test.v | tee verify.log
grep -q '^--- PASS: TestMixed2102 ' verify.log
