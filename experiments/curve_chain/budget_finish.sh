#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
export BUDGET2107=1
./run -test.run '^TestRouting2107$' -test.v |tee routing.log
./run -test.run '^TestBudget2107$' -test.v -test.timeout=60m |tee budget.log
grep -q '^--- PASS: TestBudget2107 ' budget.log
for mode in folded shared; do
    mkdir "$mode" public
    switch=0
    shared=0
    if [[ $mode == folded ]]; then switch=1; else shared=1; fi
    SHARED2107=$shared TABLE2106=$switch OUTER2105=1 MENU2106=$switch SPAN=3 ./run -test.run '^TestWindow2101$' -test.v -test.timeout=60m |tee "$mode/outer.log"
    grep -q '^--- PASS: TestWindow2101 ' "$mode/outer.log"
    (cd public && sha256sum key3.vk {2458,4582,8245,4555,5554}_0.bin >pins)
    mv public "$mode/"
    sha256sum "$mode/public/pins"
    bash "$q/verify_budget.sh" "$mode/public" "$(sha256sum "$mode/public/pins"|cut -d' ' -f1)" |tee "$mode/verify.log"
done
python "$q/budget_summary.py" . |tee summary.json
