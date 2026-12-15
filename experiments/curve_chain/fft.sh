#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(realpath "$1")
d=$(realpath -m "$2")
mkdir "$d"
cd "$(dirname "$0")/../.."
q="$PWD/experiments/curve_chain"
export GOMAXPROCS=8
(cd proof && go test -c -tags zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank5 -o "$d/run" .)
cd "$d"
./run -test.run "^TestFold297$" -test.v | tee arithmetic.log
grep -q "^--- PASS: TestFold297 " arithmetic.log
export COMPACT296=split LINK295=outer FFT297_REPEAT=5
unset FFT297_EXPECT FFT297
run_shape() {
    local name=$1 pad=$2 expected=$3
    mkdir "$name"
    (
        cd "$name"
        cp "$src"/{*.private,*.plan,key*.vk,node*.pub,node*.proof} .
        FFT297="$pad" FFT297_EXPECT="$expected" ../run -test.run '^TestTree295$' -test.v -test.timeout=60m | tee outer.log
        grep -q '^--- PASS: TestTree295 ' outer.log
        cmp root.bin "$src/public/root.bin"
        mkdir public
        cp root.bin digest.vk digest.proof public/
        cd public
        sha256sum root.bin digest.vk >pins
        DIGEST294=verify ../../run -test.run '^TestVerify294$' -test.v |tee ../verify.log
        grep -q '^--- PASS: TestVerify294 ' ../verify.log
    )
}
run_shape folded 0 ""
n=$(awk '/^ablate false constraints /{print $4}' folded/outer.log)
(( n <= 262144 ))
run_shape high "$((262145-n))" 262145
run_shape low "$((262144-n))" 262144
run_shape generic "" ""
python "$q/fft.py" "$d" | tee summary.json
