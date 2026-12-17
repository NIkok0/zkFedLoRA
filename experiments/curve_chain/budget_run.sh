#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export GOMAXPROCS=8 GOMEMLIMIT=6200MiB PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
q="$PWD/experiments/curve_chain"
export BUDGET2107=1
python "$q/budget_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d"
INNER2105=1 ./run -test.run '^TestHeteroInner2105$' -test.v -test.timeout=60m |tee inner.log
grep -q '^--- PASS: TestHeteroInner2105 ' inner.log
for k in 2458 4582 8245 4555 5554; do
    (cd "$k" && NATIVE2106=$k ../run -test.run '^TestNative2106$' -test.v -test.timeout=60m |tee native.log)
    grep -q '^--- PASS: TestNative2106 ' "$k/native.log"
done
./run -test.run '^TestMenuArithmetic2106$' -test.v |tee arithmetic.log
grep -q '^--- PASS: TestMenuArithmetic2106 ' arithmetic.log
BOUND2106=1 ./run -test.run '^TestBoundary2106$' -test.v -test.timeout=30m |tee boundary.log
grep -q '^--- PASS: TestBoundary2106 ' boundary.log
bash "$q/budget_finish.sh" "$d"
