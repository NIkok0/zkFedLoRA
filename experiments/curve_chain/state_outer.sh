#!/usr/bin/env bash
set -euo pipefail
umask 077
q=$(realpath "$(dirname "$0")")
cd "$1"
grep -q '^--- PASS: TestStateInner210 ' inner.log
STATE210=outer ./run -test.run '^TestTransition210$' -test.v -test.timeout=60m |tee outer.log
grep -q '^--- PASS: TestTransition210 ' outer.log
mkdir public
cp digest.vk digest.proof root.bin public/
(cd public && sha256sum root.bin digest.vk >pins)
sha256sum public/pins
bash "$q/verify_digest.sh" public "$(sha256sum public/pins | cut -d' ' -f1)" |tee verify.log
python "$q/state_summary.py" . |tee summary.json
