#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
q=experiments/recursive_tree
d=$(realpath -m "$1")
mkdir "$d"
export PYTHONPATH="$PWD/experiments/hierarchical_proofs" GOMAXPROCS=8 GOMEMLIMIT=6400MiB
python "$q/prepare.py" "$d"
bash "$q/build.sh" "$d"
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/tool" .)
(
 cd "$d"
 RECURSIVE_TREE=prove ./chunk -test.run '^TestRecursiveTree$' -test.timeout=90m -test.v | tee prove.log
 sha256sum outer.vk >outer.sha256
 RECURSIVE_TREE=bench ./tool -test.run '^TestTreeVerificationCost$' -test.v > bench.log
)
mkdir "$d/public"
cp "$d"/{outer.vk,outer.proof,outer.sha256,inner.vk,2-v_proj-*.plan} "$d/public/"
(cd "$d/public" && sha256sum -c outer.sha256 && RECURSIVE_TREE=verify ../tool -test.run '^TestRecursiveTree$' -test.v)
python "$q/summary.py" "$d"
