#!/usr/bin/env bash
# Run from any directory. Never regenerate training data or keys here.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
case ${1:-tests} in
  tests)
    python -m unittest discover -s tests
    python -m unittest discover -s experiments/utility/boundary
    # Several experiments have identically named analyze/collect modules.
    for dir in experiments/*/; do
      if compgen -G "${dir}test_*.py" >/dev/null; then
        echo "Testing $dir"
        (cd "$dir" && python -m unittest discover -p 'test_*.py')
      fi
    done
    ;;
  proofs)
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    p=experiments/hierarchical_proofs
    f=experiments/flat_vs_tree
    q=experiments/parallel_tree
    export GOMAXPROCS="${GOMAXPROCS:-8}"
    export PYTHONPATH="$PWD/$p:$PWD/$f:$PWD"
    bash "$p/build.sh" "$work"
    python "$p/audit.py" "$work" "$p"
    python "$p/report.py" "$p/panels" "$work"
    python "$f/compare.py" "$work" "$f/results"
    python "$p/chain.py" "$work" "$f/results/control_bundle.json" "$(cat "$f/results/control_pin")"
    python "$q/verify_parallel.py" "$q/records" "$work" > "$work/summary.csv"
    diff -u "$q/summary.csv" "$work/summary.csv"
    cat "$work/summary.csv"
    ;;
  *) echo 'Usage: bash experiments/check.sh [tests|proofs]' >&2; exit 2 ;;
esac
