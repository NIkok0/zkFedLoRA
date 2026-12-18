#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
pin=${2:?expected trusted pin}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
names=(222224444444_{27602..27606})
cp "$src"/key3.vk "$src"/222224444444_{27602..27606}_{0,1,2}.{bin,proof} "$work/"
actual=$(cd "$work" && sha256sum key3.vk "${names[@]/%/_0.bin}" | sha256sum | cut -d' ' -f1)
[[ $actual == "$pin" ]] || { echo 'pin mismatch' >&2; exit 1; }
bash "$(dirname "$0")/hetero_build.sh" "$work/verify"
cd "$work"
SEEDS21019=1 VERIFY2105=1 ./verify -test.run '^TestHeteroVerify2105$' -test.v |tee verify.log
grep -q '^--- PASS: TestHeteroVerify2105 ' verify.log
