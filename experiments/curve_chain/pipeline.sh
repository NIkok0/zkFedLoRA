# Sourced by experiments/run.sh. Keep replay inputs and output layout compatible
# with the archived profiles. Only selected arms generate distributable proofs.
replay() {
    python "$q/hetero_replay.py" "$1" "$root" "$2" "${@:3}" | tee "$2/replay.log"
}

prepare() {
    local seed folder
    bin=$d/run
    trial=$d
    case $profile in
        adaptive|ablation)
            for seed in 27602 27603 27604; do
                folder=$d
                if [[ $seed != 27602 ]]; then folder=$d/$seed; mkdir "$folder"; fi
                replay "$profile" "$folder" "$seed"
                if [[ $profile == ablation ]]; then
                    python "$q/mix_control.py" "$root" "$folder" "$seed" | tee "$folder/mix.log"
                fi
            done ;;
        open) trial=$d/trial; mkdir "$trial"; replay open "$trial" ;;
        generalize)
            mkdir "$d/seeds"
            bash "$q/generalize_core.sh" | tee "$d/core.log"
            replay range "$d"
            replay generalize "$d/seeds" ;;
        msm|route|range|hybrid|interleave|recursion)
            if [[ $profile == route ]]; then export GOMEMLIMIT=6800MiB; fi
            if [[ $profile == msm || $profile == route ]]; then bin=$d/plain; fi
            replay "$profile" "$d" ;;
        *) replay "$profile" "$d" ;;
    esac
    bash "$q/hetero_build.sh" "$bin"
    cd "$trial"
}

# Local consistency check. External consumers must obtain the pin independently.
seal() {
    (cd "$1/public" && manifest >pins)
    local pin
    pin=$(sha256sum "$1/public/pins" | cut -d' ' -f1)
    echo "$pin  $1/public/pins"
    bash "$repo/experiments/run.sh" verify "$profile" "$1/public" "$pin" | tee "$1/verify.log"
}

window() {
    mkdir public
    if [[ $1 != . ]]; then mkdir "$1"; fi
    OUTER2105=1 SPAN=3 run_test Window2101 "$1/outer.log" "${2:-$bin}"
    if [[ $1 != . ]]; then mv public "$1/"; fi
    seal "$1"
}

heterogeneous() {
    local k order=("${names[@]}")
    if [[ $profile == bucket ]]; then run_test Route21011 route.log; fi
    INNER2105=1 run_test HeteroInner2105 inner.log
    case $profile in
        hetero) PADDING2105=1 run_test Padding2105 padding.log; window . ;;
        bucket)
            run_test Bucket21011 bucket.log
            BUCKET21011=0 window padded
            BUCKET21011=1 window bucket ;;
        native|budget)
            if [[ $profile == native ]]; then order=(2458 4488 4455 8888 4444); fi
            for k in "${order[@]}"; do (cd "$k" && NATIVE2106=$k run_test Native2106 native.log); done
            run_test MenuArithmetic2106 arithmetic.log
            BOUND2106=1 run_test Boundary2106 boundary.log
            if [[ $profile == native ]]; then
                window padded
                MENU2106=1 window native
                TABLE2106=1 MENU2106=1 window folded
            else
                run_test Routing2107 routing.log
                run_test Budget2107 budget.log
                TABLE2106=1 MENU2106=1 window folded
                SHARED2107=1 window shared
            fi ;;
        *) run_test Budget2107 budget.log; SHARED2107=1 window shared ;;
    esac
}

joint() {
    local arm arms=(full hybrid shared)
    if [[ $profile == route ]]; then arms=(full hybrid spread shared); fi
    for arm in "${arms[@]}"; do mkdir -p "$arm/public"; done
    python "$q/${profile}_schedule.py" >schedule.txt
    if [[ $profile == route ]]; then
        ROUTE21018=1 INTERLEAVE21015=1 run_test Window2101 joint.log ./hash
    else
        INTERLEAVE21015=1 run_test Window2101 joint.log
    fi
    for arm in "${arms[@]}"; do seal "$arm"; done
}

boundary() {
    bash "$q/generalize_span.sh" "$d/hash" "$d" | tee span.log
    FANOUT21019=1 run_test Fanout21019 fan.log
    cd seeds
    export SEEDS21019=1
    run_test Pair21012 pair.log
    mkdir -p {8,9}/public
    export BOUNDARY21019=1 MSM21017=1 DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3 SHARED2107=1
    run_test Boundary21019 boundary.log ../hash
    seal 8
    seal 9
    cd "$d"
}

prove() {
    local i chosen
    case $profile in
        hetero|native|budget|dynamic|adaptive|ablation|bucket) heterogeneous; return ;;
        route) ROUTE21018=1 run_test Pair21012 pair.log ;;
        *) run_test Pair21012 pair.log ;;
    esac
    case $profile in
        msm|route|generalize) python "$q/optimization/msm_build.py" "$d/hash" ;;
    esac
    case $profile in
        recursion)
            python "$q/optimization/recursion_profile.py" "$d"
            bash "$q/optimization/recursion_sweep.sh" "$d"
            bash "$q/optimization/recursion_reuse.sh" "$d"
            return ;;
        generalize) boundary; return ;;
        open)
            VARIABLE21011=1 run_test Route21011 route.log
            run_test Shape21012 shape.log
            python "$q/optimization/open_profile.py" "$d/profile"
            run_test Shape21012 profile.log "$d/profile" ;;
        range|hybrid|interleave|route)
            run_test Signed21013 signed.log
            run_test RangeShapes21013 shapes.log ;;
    esac
    export DYNAMIC2108=1 BUDGET2107=1 OUTER2105=1 SPAN=3
    case $profile in
        open) SHARED2107=0 window full; SHARED2107=1 window shared ;;
        range) SHARED2107=1 window shared; SHARED2107=0 window full ;;
        interleave|route) joint ;;
        hybrid)
            for i in {0..12}; do
                MASK21014=$i SWEEP21014=1 SHARED2107=1 run_test Window2101 "sweep$i.log"
            done
            chosen=$(python "$q/hybrid_summary.py" . --select)
            SHARED2107=0 window full
            SHARED2107=1 MASK21014=$chosen window hybrid
            SHARED2107=1 window shared ;;
        msm)
            bash "$q/optimization/msm_sweep.sh" "$d"
            export SHARED2107=1 SWEEP21014=0
            MASK21014=5 MSM21017=1 window combined ./hash
            MASK21014=5 MSM21017=0 window baseline
            MASK21014=8 MSM21017=1 window eight ./hash ;;
    esac
}
