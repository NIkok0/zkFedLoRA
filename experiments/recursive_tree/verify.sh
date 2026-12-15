#!/usr/bin/env bash
# Reconstruct public inputs from the trusted checkout and pin the outer VK.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
evidence=$(realpath "$1")
pin=$2
[[ "$pin" =~ ^[0-9a-f]{64}$ ]] || exit 2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PYTHONPATH="$PWD/experiments/hierarchical_proofs"
python experiments/recursive_tree/prepare.py "$work"
mkdir "$work/public"
cp "$work"/{inner.vk,2-v_proj-*.plan} "$work/public/"
cp "$evidence"/{outer.vk,outer.proof} "$work/public/"
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$work/tool" .)
cd "$work/public"
printf '%s  outer.vk\n' "$pin" | sha256sum -c -
RECURSIVE_TREE=verify ../tool -test.run '^TestRecursiveTree$' -test.v
