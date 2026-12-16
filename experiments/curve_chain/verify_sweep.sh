#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/key{1..7}.vk "$src"/s[1-7]_o[0-6]_r0.{bin,proof} "$work/"
actual=$(cd "$work" && sha256sum key{1..7}.vk s7_o0_r0.bin | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'root/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
VERIFY2103=1 ./verify -test.run '^TestSweep2103$' -test.v | tee verify.log
grep -q '^--- PASS: TestSweep2103 ' verify.log
