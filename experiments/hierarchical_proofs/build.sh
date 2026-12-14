#!/usr/bin/env bash
# Run from repository root with an absolute private work directory.
set -euo pipefail
umask 077
d=$(realpath "$1")
cd proof
printf 'package main\nconst minimumOutputRank = 4\n' > "$d/output.go"
python - "$d" <<'PY' > "$d/overlay.json"
import json, sys
from pathlib import Path
print(json.dumps({"Replace": {str(Path("minimum_output_lift.go").resolve()): sys.argv[1]+"/output.go"}}))
PY
for r in 5 4; do
    flags=(-tags "zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank$r" -overlay="$d/overlay.json")
    if [[ ${2:-} == setup ]]; then
        go build "${flags[@]}" -o "$d/agg$r" .
        for k in 5 4; do
            if [[ $r == 5 || $k == 5 ]]; then
                "$d/agg$r" setup-aggregation-error "$d/k$r-$k" low-rank 4 "$k"
            fi
        done
    else
        go test -c "${flags[@]}" -o "$d/helper$r" .
    fi
done
