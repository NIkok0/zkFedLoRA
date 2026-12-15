#!/usr/bin/env bash
set -euo pipefail
umask 077
old=$(realpath "$1")
d=$(realpath "$2")
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PWD/experiments/hierarchical_loop:$PWD/experiments/hierarchical_proofs:$PYTHONPATH"
mkdir "$d/replay"
cp -r "$old/raw" "$old/auth.json" "$d/replay/"
python experiments/curve_chain/prepare.py "$d/replay" --scale
cd "$d/replay"
SCALE293=32 DIGEST294=anchor ../check -test.run '^TestAnchor294$' -test.v | tee ../anchor.log
grep -q '^--- PASS: TestAnchor294 ' ../anchor.log
