#!/usr/bin/env bash
# Run from the repository root. Build one fixed output shape per key.
set -euo pipefail
umask 077
cd proof
d=$(realpath -m "$1")
r=$2
k=$3
[[ $r == 4 || $r == 8 ]] && [[ $k =~ ^([2-9]|1[0-6])$ ]] || exit 2
mkdir "$d"
printf 'package main\nconst minimumOutputRank = %s\n' "$k" > "$d/output.go"
python - "$d" <<'PY' > "$d/overlay.json"
from pathlib import Path
import json, sys
print(json.dumps({"Replace": {str(Path("minimum_output_lift.go").resolve()): str(Path(sys.argv[1])/"output.go")}}))
PY
tags=zkfed_width64,zkfed_packed_statement,zkfed_reuse_statement,zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge,zkfed_rank$r
if [[ ${4:-3} == 6 ]]; then tags="$tags,zkfed_min_six"; elif [[ ${4:-3} != 3 ]]; then exit 2; fi
go build -overlay="$d/overlay.json" -tags "$tags" -o "$d/tool" .
"$d/tool" setup-minimum-rank "$d/keys"
go test -overlay="$d/overlay.json" -tags "$tags" -run '^TestMinimumRank$' .
