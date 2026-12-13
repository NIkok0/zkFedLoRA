#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(realpath "$1")
tool="$work/tool64-8"
for mode in dense low-rank; do
  key="$work/keys-64r8-$mode"
  if [[ -n ${ARCHIVED_R8:-} ]]; then
    ln -s "$(realpath "$ARCHIVED_R8/$mode-keys")" "$key"
  else
    "$tool" setup-aggregation-error "$key" "$mode" 8 8
  fi
done
"$tool" setup-minimum-rank "$work/keys-64r8-minimum" 8
