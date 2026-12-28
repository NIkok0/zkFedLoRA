#!/usr/bin/env bash
# Run from any directory. Never regenerate training data or keys here.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
case ${1:-tests} in
  tests)
    python -m unittest discover -s tests
    # Isolate similarly named modules. Nested studies use their own entry points.
    for dir in experiments/* experiments/utility/*; do
      compgen -G "$dir/test_*.py" >/dev/null || continue
      echo "Testing $dir"
      (
        case "$dir" in
          experiments/utility/reuse|experiments/utility/hybrid)
            export PYTHONPATH="$PYTHONPATH:$PWD/experiments/utility:$PWD/experiments/utility/variable:$PWD/experiments/utility/reuse" ;;
        esac
        cd "$dir"
        python -m unittest discover -p 'test_*.py'
      )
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
    # Verify archived P3 proofs without a model or a new trusted setup.
    v=experiments/utility/verified
    t=experiments/utility/transfer
    python "$v/build.py" "$work/worker333"
    python "$v/loop.py" "$work/worker333"
    python "$v/negative.py" "$work/worker333"
    python "$t/build.py" "$work/transfer"
    python "$t/paired.py" "$work/transfer" check
    ;;
  *) echo 'Usage: bash experiments/check.sh [tests|proofs]' >&2; exit 2 ;;
esac
