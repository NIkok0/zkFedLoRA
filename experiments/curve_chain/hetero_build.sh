#!/usr/bin/env bash
set -euo pipefail
umask 077
binary=$(realpath -m "$1")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R proof "$tmp/"
cd "$tmp/proof"
sed -i '1s/zkfed_rank5/zkfed_rank8/' curve_*test.go
go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank8 -o "$binary" .
