#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "${1:?pass the private compact chain archive directory}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$(dirname "$0")/../../proof"
export GOMAXPROCS=8
echo 'round,projection,rank,output_rank,clients,mode,bytes,plan_sha256,verified'
for rank in 4 5; do
 bin="$work/proof$rank"
 go build -tags "zkfed_width64,zkfed_rank$rank,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge" -o "$bin" .
 "$bin" setup-aggregation-error "$work/k$rank-5" block-gram:8 4 5 >&2
done
"$work/proof4" setup-aggregation-error "$work/k4-4" block-gram:8 4 4 >&2
for i in {1..8}; do
 for layer in v_proj out_proj; do
  rank=5; out=5
  if ((i==1)); then rank=4; fi
  if [[ $layer == out_proj ]]; then rank=4; out=4; fi
  bin="$work/proof$rank"
  src="$root/$layer/round-$i"
  plan="$src/aggregation-plan.json"
  proof="$work/$layer-$i.bin"
  "$bin" prove-aggregation-error "$work/k$rank-$out" "$plan" "$src/upper.json" "$proof" >&2
  "$bin" verify-aggregation-error "$work/k$rank-$out/vk.bin" "$src/result.json" "$plan" "$src/candidate.json" "$proof" >&2
  echo "$i,$layer,$rank,$out,4,block-gram:8,$(wc -c < "$proof"),$(sha256sum "$plan" |cut -d' ' -f1),1"
 done
done
