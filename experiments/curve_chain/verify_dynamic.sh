#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/key3.vk "$src"/{245824582458,245845828245,245845822458,245845555554,245824584555}_{0,1,2}.{bin,proof} "$work/"
actual=$(cd "$work" && sha256sum key3.vk {245824582458,245845828245,245845822458,245845555554,245824584555}_0.bin | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'header/key mismatch' >&2; exit 1; }
bash "$(dirname "$0")/hetero_build.sh" "$work/verify"
cd "$work"
DYNAMIC2108=1 BUDGET2107=1 VERIFY2105=1 ./verify -test.run '^TestHeteroVerify2105$' -test.v |tee verify.log
grep -q '^--- PASS: TestHeteroVerify2105 ' verify.log
