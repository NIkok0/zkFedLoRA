#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
grep -q '^--- PASS: TestTree295 ' outer.log
mkdir public baseline
cp root.bin digest.vk digest.proof public/
(cd public && sha256sum root.bin digest.vk > pins)
sha256sum public/pins
bash "$q/verify_digest.sh" public "$(sha256sum public/pins | cut -d' ' -f1)" | tee verify.log
(
    cd baseline
    cp ../{2,3}-v_proj-*.{plan,private} .
    export SCALE293=10
    CHAIN292=inner ../run -test.run '^TestInner292$' -test.timeout=60m -test.v | tee inner.log
    grep -q '^--- PASS: TestInner292 ' inner.log
    DIGEST294=prove ../run -test.run '^TestDigest294$' -test.timeout=60m -test.v | tee outer.log
    grep -q '^--- PASS: TestDigest294 ' outer.log
    cmp root.bin ../public/root.bin
    mkdir public
    cp root.bin digest.vk digest.proof public/
    (cd public && sha256sum root.bin digest.vk > pins)
    bash "$q/verify_digest.sh" public "$(sha256sum public/pins | cut -d' ' -f1)" | tee verify.log
)
python "$q/tree.py" . | tee summary.json
