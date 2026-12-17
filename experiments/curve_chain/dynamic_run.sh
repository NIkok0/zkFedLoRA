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
export BUDGET2107=1 DYNAMIC2108=1
python "$q/dynamic_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d"
INNER2105=1 ./run -test.run '^TestHeteroInner2105$' -test.v -test.timeout=60m |tee inner.log
./run -test.run '^TestBudget2107$' -test.v -test.timeout=60m |tee budget.log
mkdir shared public
SHARED2107=1 OUTER2105=1 SPAN=3 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee shared/outer.log
(cd public && sha256sum key3.vk {245824582458,245845828245,245845822458,245845555554,245824584555}_0.bin >pins)
mv public shared/
bash "$q/verify_dynamic.sh" shared/public "$(sha256sum shared/public/pins |cut -d' ' -f1)" |tee shared/verify.log
python "$q/dynamic_summary.py" . |tee summary.json
