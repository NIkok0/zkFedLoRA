#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/{key{1,2,4,7}.vk,{w{0..6},rollback,mono{2,4,7}}.{bin,proof}} "$work/"
actual=$(cd "$work" && sha256sum key{1,2,4,7}.vk mono{2,4,7}.bin | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'root/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
VERIFY2101=1 ./verify -test.run '^TestVerifyWindow2101$' -test.v | tee verify.log
grep -q '^--- PASS: TestVerifyWindow2101 ' verify.log
