#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1/seeds"
export RANGE21013=1 OPEN21012=1 SEEDS21019=1
../new -test.run '^TestPair21012$' -test.v -test.timeout=60m |tee pair.log
mkdir -p {8,9}/public
export BOUNDARY21019=1 MSM21017=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1
../hash -test.run '^TestBoundary21019$' -test.v -test.timeout=90m |tee boundary.log
for arm in 8 9; do
    (cd "$arm/public" && sha256sum key3.vk 222224444444_{27602..27606}_0.bin >pins)
    bash "$q/generalize_verify.sh" "$arm/public" "$(sha256sum "$arm/public/pins"|cut -d' ' -f1)" |tee "$arm/verify.log"
done
