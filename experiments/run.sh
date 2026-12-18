#!/usr/bin/env bash
# P2.10.5–19. Paths are relative to the caller, including when outside the repo.
set -euo pipefail
umask 077
repo=$(realpath "$(dirname "$0")/..")
q=$repo/experiments/curve_chain
usage() {
    echo "Usage: bash experiments/run.sh paper OUT [--model-root ROOT] [--fresh] | list [core|diagnostic|history] | metrics PROFILE DIR ... | run PROFILE ROOT NEW_DIR | summary PROFILE DIR | verify PROFILE PUBLIC TRUSTED_PIN" >&2
    exit 2
}
if [[ ${1:-} == paper ]]; then
    shift
    export PYTHONPATH="$repo/experiments/hierarchical:$repo/experiments/hierarchical_loop:$repo/experiments/hierarchical_proofs:$repo"
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec python "$q/paper.py" "$@"
fi
if [[ ${1:-} == list ]]; then
    exec python "$q/profiles.py" "$@"
fi
[[ $# -ge 3 ]] || usage
case $1 in
    summary|metrics) exec python "$q/report.py" "$@" ;;
esac
profile=$2
config=$(python "$q/profiles.py" "$1" "$profile") || usage
# Never let a previous experiment silently select another circuit.
for flag in $(compgen -e); do
    if [[ $flag =~ ^[A-Z_]+210[0-9]+$ ]]; then unset "$flag"; fi
done
mapfile -t settings <<< "$config"
read -ra names <<< "${settings[0]}"
read -ra flags <<< "${settings[1]:-}"
for flag in "${flags[@]}"; do export "$flag=1"; done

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
case $1 in
    verify)
        [[ $# == 4 && $4 =~ ^[a-f0-9]{64}$ ]] || usage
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
        python "$q/report.py" summary "$profile" . | tee summary.json ;;
    *) usage ;;
esac
