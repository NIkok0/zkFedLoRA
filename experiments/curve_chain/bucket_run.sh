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
export VARIABLE21011=1
python "$q/bucket_replay.py" "$root" "$d" |tee "$d/replay.log"
bash "$q/hetero_build.sh" "$d/run"
cd "$d"
./run -test.run '^TestRoute21011$' -test.v -test.timeout=20m |tee route.log
INNER2105=1 ./run -test.run '^TestHeteroInner2105$' -test.v -test.timeout=60m |tee inner.log
./run -test.run '^TestBucket21011$' -test.v -test.timeout=60m |tee bucket.log
for mode in padded bucket; do
    mkdir "$mode" public
    use=0
    if [[ $mode == bucket ]]; then use=1; fi
    BUCKET21011=$use OUTER2105=1 SPAN=3 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee "$mode/outer.log"
    (cd public && sha256sum key3.vk {2222,2444,4444,2458,4488,8888,222224588888}_0.bin >pins)
    mv public "$mode/"
    bash "$q/verify_bucket.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
python "$q/bucket_summary.py" . |tee summary.json
