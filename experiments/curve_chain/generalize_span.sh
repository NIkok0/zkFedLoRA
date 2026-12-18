#!/usr/bin/env bash
set -euo pipefail
bin=$(realpath "$1")
cd "$2"
# First fit bits at two and three frames. Hold out other spans and layouts.
for layout in 00 000 0 0000 000000 4 44 444 4444 444444 2 32 332 333 440 3322 432104; do
    MSM21017=1 FRAMES21019=$layout "$bin" -test.run '^TestSpan21019$' -test.v -test.timeout=10m
done
for layout in 0 00 000 0000 000000 332 333; do
    MSM21017=0 FRAMES21019=$layout "$bin" -test.run '^TestSpan21019$' -test.v -test.timeout=10m
done
