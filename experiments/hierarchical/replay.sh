#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath "${1:?archive root containing p24 and tiny-stories-1m}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$(dirname "$0")/../.."
d=experiments/hierarchical
source "$d/env.sh"
python "$d/generate.py" "$root" "$work"
python "$d/numeric.py" "$root" "$work"
python "$d/fixture.py" "$work"
bash "$d/count.sh" > "$work/count.log"
(cd proof && GOMAXPROCS=8 TREE_FIXTURE="$work" go test -tags zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8 -count=1 -v -run '^TestHierarchyPilot$') | tee "$work/proof.log"
python "$d/report.py" "$work/count.log" "$work/proof.log"
(cd "$d" && python -m unittest test_results)
