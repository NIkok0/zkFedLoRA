#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../proof"
d=$(realpath "$1")
src=$(go list -m -f '{{.Dir}}' github.com/consensys/gnark)
cp -R "$src" "$d/gnark"
cp go.mod "$d/pilot.mod"
cp go.sum "$d/pilot.sum"
go mod edit -modfile="$d/pilot.mod" -replace="github.com/consensys/gnark=$d/gnark"
GOFLAGS="-modfile=$d/pilot.mod" python ../experiments/recursive_tree/chunk_setup.py "$d" > "$d/overlay.json"
go test -modfile="$d/pilot.mod" -overlay="$d/overlay.json" -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/chunk" .
