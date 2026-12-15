#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$1"
grep -q '^--- PASS: TestInner292 ' inner.log
if (( $# == 1 )); then set -- "$1" 1 2 4 8 16 32 3; fi
for n in "${@:2}"; do
    case "$n" in 1|2|3|4|8|16|32) ;; *) exit 2 ;; esac
    mkdir "$n"
    (
        cd "$n"
        export SCALE293="$n"
        python - "$n" <<'PY'
import json
import sys
from pathlib import Path
auth = json.loads(Path('../auth.json').read_text())
if len(set(auth)) != 32 or len(auth) != 32:
    raise ValueError('expected 32 distinct authorizations')
Path('auth.json').write_text(json.dumps(auth[:int(sys.argv[1])], separators=(',', ':')))
PY
        ln ../inner.vk .
        for ((i=0; i<n; i++)); do ln "../inner$i.proof" .; done
        CHAIN292=outer ../verify -test.run '^TestOuter292$' -test.timeout=60m -test.v | tee outer.log
        grep -q '^--- PASS: TestOuter292 ' outer.log
        CHAIN292=bench ../verify -test.run '^TestVerify292$' -test.timeout=60m -test.v >bench.log
        grep -q '^--- PASS: TestVerify292 ' bench.log
        mkdir public
        cp auth.json outer.vk outer.proof public/
        cd public
        sha256sum auth.json outer.vk > pins
        CHAIN292=verify ../../verify -test.run '^TestVerify292$' -test.v | tee ../verify.log
        grep -q '^--- PASS: TestVerify292 ' ../verify.log
    )
done
