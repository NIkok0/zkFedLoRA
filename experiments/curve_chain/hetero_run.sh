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
python "$q/hetero_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d"
INNER2105=1 ./run -test.run '^TestHeteroInner2105$' -test.v -test.timeout=60m |tee inner.log
grep -q '^--- PASS: TestHeteroInner2105 ' inner.log
PADDING2105=1 ./run -test.run '^TestPadding2105$' -test.v |tee padding.log
grep -q '^--- PASS: TestPadding2105 ' padding.log
mkdir public
OUTER2105=1 SPAN=3 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee outer.log
grep -q '^--- PASS: TestWindow2101 ' outer.log
(cd public && sha256sum key3.vk {4444,8888,4455,4488,2458}_0.bin >pins)
sha256sum public/pins
bash "$q/verify_hetero.sh" public "$(sha256sum public/pins | cut -d' ' -f1)" |tee verify.log
python "$q/hetero_summary.py" . |tee summary.json
