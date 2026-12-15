#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/{auth.json,outer.vk,outer.proof} "$work/"
actual=$(cd "$work" && sha256sum auth.json outer.vk | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'authorization/key mismatch' >&2; exit 1; }
cd "$(dirname "$0")/../../proof"
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/verify" .
cd "$work"
SCALE293="${3:-}" CHAIN292=verify ./verify -test.run '^TestVerify292$' -test.v | tee verify.log
grep -q '^--- PASS: TestVerify292 ' verify.log
