#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(realpath "$1")
for w in ${WIDTHS:-64 128 256}; do
  c=4
  if [[ "$w" == 64 ]]; then c=8; fi
  tool="$work/tool$w-4"
  for mode in dense low-rank minimum; do
    key="$work/keys-$w-$mode"
    if [[ "$mode" == minimum ]]; then
      "$tool" setup-minimum-rank "$key" "$c"
    else
      "$tool" setup-aggregation-error "$key" "$mode" "$c"
    fi
  done
done
