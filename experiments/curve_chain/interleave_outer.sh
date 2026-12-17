#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
export RANGE21013=1 OPEN21012=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3
mkdir -p {full,hybrid,shared}/public
python "$q/interleave_schedule.py" >schedule.txt
INTERLEAVE21015=1 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=90m |tee joint.log
for mode in full hybrid shared; do
    (cd "$mode/public" && sha256sum key3.vk {2222,2444,4444,222224444444}_0.bin >pins)
    bash "$q/verify_range.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
python "$q/interleave_summary.py" . |tee summary.json
