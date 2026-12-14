#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
export BLOCK_ROOT=${1:?absolute work directory} GOMAXPROCS=8
go test -c -tags zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8 -o "$BLOCK_ROOT/worker"
for n in 8 16; do
 for rep in 1 2; do
  modes=(low-rank block-gram:8 block-gram:16 dense)
  if [[ $rep = 2 ]]; then modes=(dense block-gram:16 block-gram:8 low-rank); fi
  for mode in "${modes[@]}"; do
   BLOCK_N=$n BLOCK_REP=$rep BLOCK_MODE=$mode "$BLOCK_ROOT/worker" -test.run '^TestBlockWorker$' -test.v
  done
 done
done
