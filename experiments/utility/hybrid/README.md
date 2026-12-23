# P3.2.25 | Capacity routing with three resident workers

## Plan before timing

Use only the P3.2.24 traces at 46ee4bb for planning. One block is 12 federation
rounds (three independent four-round chains, seeds 34102, 34107, 34108).
Assume the required capacity must cover the largest observed rank at both
client counts. Start with four- and eleven-client high-capacity circuits.
Optionally allocate one extra slot to a smaller capacity at either count.
Use it if both input and output ranks fit. Score menus by total compile plus
setup charged once and the historical median Prove+Verify per shape times
the invocation counts. The design horizon is 20 blocks (240 rounds), also
report a horizon sweep. This is an assumed workload, not a training claim.

The planner chooses 9/10 at eleven clients on SVD traces and single capacity
9 on dual traces. Measure the former against single 10, and test the latter
against a forced 8/9 split at eleven clients as a negative control. Four-client
tasks always use high capacity. No changes to training or the two 0.002 limits.
One paired round stores four verified proof records. Reverse order across layers
and rounds. Use separate pools per trajectory family, at most three workers.
Same shapes share keys. Both deployments pay independently for shapes they need.

Primary deployment estimate uses identical costs (paired mean) for identical
shapes and measured per-arm costs for routed pairs. Also report raw pairs.
Show both compute-only startup (compile + setup) and measured first acquisition
(including key serialization and worker launch). Add prove and verify, exclude
SGD, transport and application costs. No repeated setup once all keys fit.
Report observed one-block costs separately from repeated-block projections.
Use per-seed and leave-one-out sensitivity. No claim of statistical significance.

## Replay

Use the P3.2.24 TinyStories environment, from repository root:

```sh
V=experiments/utility/variable
D=experiments/utility/hybrid
export PYTHONPATH="$PWD:$PWD/experiments/utility:$PWD/$V:$PWD/experiments/utility/reuse"
export GOMAXPROCS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python "$D/plan.py"
python "$D/test_hybrid.py"
python "$V/build.py" /tmp/p325-bin
python "$D/run_hybrid.py" "$MODEL_DIR" /tmp/p325-bin /tmp/p325-run
python "$D/results.py" /tmp/p325-run
```

Use a fresh directory for measurement. For recovery, copy completed round JSONs
into the run directory before restarting. The host replays training and checks
the saved logical and padded bindings. One writer only. Checkpoints are trusted
measurement logs with consistency hashes, not standalone proofs. Keys and
private witnesses are never exported. The host checks zero padding and active
rank. The circuit proves both aggregation bounds on authorized encoded factors.

## Completed run audit

From the repository root with the PYTHONPATH above, copy the 24 JSON files from
experiments/results/utility/hybrid to /tmp/p325-run and run results.py and then
`python "$D/recovery_audit.py" /tmp/p325-run`. No model or Go build is needed for
the statistics. recovery_audit.py uses the published session boundary after
34107-dual-1, checks key continuity within each session and reports cold starts
by session. Use this boundary only for the archived measurements. The deployment
model charges the first acquisition per shape. The later restart costs remain in
sessions.csv. setup_events counts the paired arm that triggered creation, not
the number of keys an independent deployment requires. Empty threshold entries
mean no finite crossover under the stated repeat model.
