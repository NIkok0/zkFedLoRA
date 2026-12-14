#!/usr/bin/env bash
# Fresh tree control on the same host as Flat.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source experiments/hierarchical/env.sh
export PYTHONPATH="$PWD/experiments/hierarchical:$PYTHONPATH" GOMAXPROCS=8 HIERARCHY_RSS=1
d=$(realpath "$1")
t="$d/control"
p=experiments/hierarchical_proofs
case "$2" in
setup)
    mkdir "$t"
    ln -s "$d/original-27601/raw" "$t/raw"
    bash "$p/build.sh" "$t" setup
    bash "$p/build.sh" "$t" ;;
run)
    python "$p/prove.py" "$t" original 27601
    python "$p/audit.py" "$t" "$t" "$t" ;;
*) exit 2 ;;
esac
