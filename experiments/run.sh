#!/usr/bin/env bash
# P2.10.5–19. Paths are relative to the caller, including when outside the repo.
set -euo pipefail
umask 077
repo=$(realpath "$(dirname "$0")/..")
q=$repo/experiments/curve_chain
profiles=(hetero native budget dynamic adaptive ablation bucket open range hybrid interleave recursion msm route generalize)
usage() {
    echo "Usage: bash experiments/run.sh list | run PROFILE ROOT NEW_DIR | summary PROFILE DIR | verify PROFILE PUBLIC TRUSTED_PIN" >&2
    exit 2
}
if [[ $# == 1 && $1 == list ]]; then
    printf '%s\n' "${profiles[@]}"
    exit
fi
[[ $# -ge 3 ]] || usage
profile=$2
[[ -n $profile && $profile != *" "* && " ${profiles[*]} " == *" $profile "* ]] || usage
# Never let a previous experiment silently select another circuit.
for flag in $(compgen -e); do
    if [[ $flag =~ ^[A-Z_]+210[0-9]+$ ]]; then unset "$flag"; fi
done
case $profile in
    hetero|native) names=(4444 8888 4455 4488 2458) ;;
    budget) names=(2458 4582 8245 4555 5554); export BUDGET2107=1 ;;
    dynamic) names=(245824582458 245845828245 245845822458 245845555554 245824584555)
        export BUDGET2107=1 DYNAMIC2108=1 ;;
    adaptive) names=(fixed balanced random gradient spectral)
        export BUDGET2107=1 DYNAMIC2108=1 ADAPTIVE2109=1 ;;
    ablation) names=(spectral shuffle reverse balanced_random fixed)
        export BUDGET2107=1 DYNAMIC2108=1 ADAPTIVE2109=1 ABLATION21010=1 ;;
    bucket) names=(2222 2444 4444 2458 4488 8888 222224588888); export VARIABLE21011=1 ;;
    open) names=(2222 2224 5222 222224222252); export OPEN21012=1 ;;
    generalize) names=(222224444444_{27602..27606})
        if [[ $1 == verify ]]; then export SEEDS21019=1; else export RANGE21013=1 OPEN21012=1; fi ;;
    *) names=(2222 2444 4444 222224444444); export RANGE21013=1 OPEN21012=1 ;;
esac

run_test() {
    "${3:-$bin}" -test.run "^Test$1$" -test.v -test.timeout=90m | tee "$2"
    grep -q "^--- PASS: Test$1 " "$2" || { echo "Missing PASS for Test$1" >&2; exit 1; }
}
manifest() { sha256sum key3.vk "${names[@]/%/_0.bin}"; }
verify() (
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    cp "$1/key3.vk" "$work/"
    for k in "${names[@]}"; do cp "$1/${k}"_{0,1,2}.{bin,proof} "$work/"; done
    cd "$work"
    actual=$(manifest | sha256sum | cut -d' ' -f1)
    [[ $actual == "$2" ]] || { echo 'header/key mismatch' >&2; exit 1; }
    bash "$q/hetero_build.sh" "$work/verify"
    VERIFY2105=1 run_test HeteroVerify2105 verify.log ./verify
)
summary() {
    if [[ $profile == open && -d $1/trial ]]; then cd "$1/trial"; else cd "$1"; fi
    python "$q/${profile}_summary.py" .
}
case $1 in
    summary) [[ $# == 3 ]] || usage; summary "$3" ;;
    verify)
        [[ $# == 4 && $profile != recursion && $4 =~ ^[a-f0-9]{64}$ ]] || usage
        verify "$(realpath -e "$3")" "$4" ;;
    run)
        [[ $# == 4 && -d $3 && -n $4 ]] || usage
        root=$(realpath "$3")
        d=$(realpath -m "$4")
        mkdir "$d"
        cd "$repo"
        source experiments/hierarchical/env.sh
        export GOMAXPROCS=8 GOMEMLIMIT=6200MiB
        export PYTHONPATH="$repo/experiments/hierarchical:$repo/experiments/hierarchical_loop:$repo/experiments/hierarchical_proofs:$PYTHONPATH"
        source "$q/pipeline.sh"
        prepare
        prove
        summary . | tee summary.json ;;
    *) usage ;;
esac
