#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/{root.bin,digest.vk,digest.proof} "$work/"
actual=$(cd "$work" && sha256sum root.bin digest.vk | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'root/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
DIGEST294=verify ./verify -test.run '^TestVerify294$' -test.v | tee verify.log
grep -q '^--- PASS: TestVerify294 ' verify.log
