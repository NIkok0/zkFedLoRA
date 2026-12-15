#!/usr/bin/env bash
set -euo pipefail
umask 077
old=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
export GOMAXPROCS=8
q=experiments/curve_chain
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/verify" .)
ln "$d/verify" "$d/check"
bash "$q/anchor.sh" "$old" "$d"
bash "$q/digest_batches.sh" "$old" "$d"
bash "$q/digest_check.sh" "$d"
python "$q/digest.py" "$d" | tee "$d/digest.csv"
