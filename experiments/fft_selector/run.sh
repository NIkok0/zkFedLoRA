#!/usr/bin/env bash
set -euo pipefail
umask 077
d=$(realpath -m "$1")
mkdir "$d"
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8 FFT_SELECTOR298=1
for spec in 16:8 16:4 32:4 32:2 64:2; do
    log="$d/${spec/:/-}.log"
    go test -tags "zkfed_width${spec%:*},zkfed_rank${spec#*:},zkfed_sequence8,zkfed_packed_statement" -run '^TestFFTSelector298$' -count=1 -timeout 60m -v . >"$log" 2>&1
    grep -q '^--- PASS: TestFFTSelector298 ' "$log"
done
python ../experiments/fft_selector/evaluate.py "$d"
bash ../experiments/fft_selector/registry.sh "$d" | tee "$d/registry.log"
