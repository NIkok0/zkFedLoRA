#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
expected=${2:?supply trusted SHA256 of pins}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/key3.vk "$src"/{2222,2444,4444,2458,4488,8888,222224588888}_{0,1,2}.{bin,proof} "$work/"
actual=$(cd "$work" && sha256sum key3.vk {2222,2444,4444,2458,4488,8888,222224588888}_0.bin | sha256sum | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo 'header/key mismatch' >&2; exit 1; }
bash "$(dirname "$0")/hetero_build.sh" "$work/verify"
cd "$work"
VARIABLE21011=1 VERIFY2105=1 ./verify -test.run '^TestHeteroVerify2105$' -test.v |tee verify.log
grep -q '^--- PASS: TestHeteroVerify2105 ' verify.log
